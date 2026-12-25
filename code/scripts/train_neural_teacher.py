"""Train Sueca's multi-task neural teacher and export Rust inference weights."""

import argparse
import itertools
import math
import os
import struct
import tempfile
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


MAGIC = b"SUECADS1"
WEIGHTS_MAGIC = {1: b"SUECANN1", 2: b"SUECANN2"}
VALUE_OUTPUTS = {1: 2, 2: 4}
HEADER = struct.Struct("<8sIII")
RECORD_BYTES = 487
RECORD_DTYPE = np.dtype([
    ("seq_len", "u1"),
    ("history_cards", "u1", 39),
    ("history_seats", "u1", 39),
    ("current_trick_len", "u1"),
    ("current_trick_winner_rel", "u1"),
    ("trick_number", "u1"),
    ("trick_points", "u1"),
    ("own_score", "u1"),
    ("opp_score", "u1"),
    ("best_card", "u1"),
    ("final_own_points", "u1"),
    ("final_win", "u1"),
    ("voids_rel", "u1", 4),
    ("current_trick_cards", "u1", 3),
    ("hidden_owner", "u1", 40),
    ("ego_hand", "<u8"),
    ("played_mask", "<u8"),
    ("legal_mask", "<u8"),
    ("unseen_mask", "<u8"),
    ("q_points", "<f4", 40),
    ("q_win", "<f4", 40),
], align=False)
assert RECORD_DTYPE.itemsize == RECORD_BYTES

MASK_FIELDS = ("ego_hand", "played_mask", "legal_mask", "unseen_mask")
CARD_FIELDS = ("history_cards", "current_trick_cards", "best_card")
CARD_VECTOR_FIELDS = ("hidden_owner", "q_points", "q_win")
SUIT_PERMUTATIONS = np.array([(0, *order) for order in itertools.permutations((1, 2, 3))])
CARD_PERMUTATIONS = np.concatenate([
    (10 * SUIT_PERMUTATIONS[:, :, None] + np.arange(10)).reshape(6, 40),
    np.full((6, 1), 40),
], axis=1)
INVERSE_CARD_PERMUTATIONS = CARD_PERMUTATIONS[:, :40].argsort(axis=1)
CARD_SHIFTS = np.arange(40, dtype=np.uint64)
SUIT_SHIFTS = np.arange(4, dtype=np.uint8)
VOID_PERMUTATIONS = (
    (((np.arange(16)[:, None] >> SUIT_SHIFTS) & 1) << SUIT_PERMUTATIONS[:, None, :])
    .sum(axis=-1)
)
LOSS_NAMES = ("belief", "q_pts", "q_win", "policy", "value")
LOSS_WEIGHTS = (1.0, 10.0, 1.0, 0.5, 0.3)


def load_dataset(path: Path) -> np.memmap:
    with path.open("rb") as source:
        header = source.read(HEADER.size)
        if len(header) != HEADER.size:
            raise ValueError(f"{path}: truncated SUECADS1 header")
        magic, version, count, record_bytes = HEADER.unpack(header)
        if (magic, version, record_bytes) != (MAGIC, 1, RECORD_BYTES):
            raise ValueError(f"{path}: expected SUECADS1 v1 with {RECORD_BYTES}-byte records")
        if count == 0:
            raise ValueError(f"{path}: dataset is empty")
        expected_bytes = HEADER.size + count * RECORD_BYTES
        if os.fstat(source.fileno()).st_size != expected_bytes:
            raise ValueError(f"{path}: expected {expected_bytes} bytes for {count} records")
        return np.memmap(source, dtype=RECORD_DTYPE, mode="r", offset=HEADER.size, shape=(count,))


def mask_bits(masks: np.ndarray) -> np.ndarray:
    return ((masks[:, None] >> CARD_SHIFTS) & 1).astype(np.bool_)


def permute_suits(records: np.ndarray, permutation: int) -> np.ndarray:
    """Apply one of the six old-to-new suit mappings to an entire mini-batch."""
    cards = CARD_PERMUTATIONS[permutation]
    inverse = INVERSE_CARD_PERMUTATIONS[permutation]
    augmented = records.copy()
    for field in CARD_FIELDS:
        augmented[field] = cards[records[field]]
    for field in CARD_VECTOR_FIELDS:
        augmented[field] = records[field][:, inverse]
    # Ten adjacent bits belong to each suit. Move whole groups without unpacking cards.
    augmented_masks = {}
    for field in MASK_FIELDS:
        remapped = np.zeros(len(records), dtype=np.uint64)
        for old, new in enumerate(SUIT_PERMUTATIONS[permutation]):
            remapped |= ((records[field] >> np.uint64(10 * old)) & np.uint64(1023)) << np.uint64(10 * int(new))
        augmented_masks[field] = remapped
    for field, remapped in augmented_masks.items():
        augmented[field] = remapped
    augmented["voids_rel"] = VOID_PERMUTATIONS[permutation, records["voids_rel"]]
    return augmented


def encode_state_features(records: np.ndarray) -> np.ndarray:
    size = len(records)
    state = np.zeros((size, 188), dtype=np.float32)
    rows = np.arange(size)
    ego = mask_bits(records["ego_hand"])
    played = mask_bits(records["played_mask"])
    state[:, :40] = ego
    state[:, 40:80] = played
    state[:, 80:120] = mask_bits(records["legal_mask"])
    trick_cards = records["current_trick_cards"]
    trick_len = records["current_trick_len"]
    row, slot = np.nonzero((np.arange(3) < trick_len[:, None]) & (trick_cards < 40))
    state[row, 120 + trick_cards[row, slot]] = 1
    state[rows, 160 + trick_len] = 1
    winner = np.where(trick_len > 0, records["current_trick_winner_rel"], 4)
    state[rows, 164 + winner] = 1
    voids = (records["voids_rel"][:, 1:, None] >> SUIT_SHIFTS) & 1
    state[:, 169:181] = voids.reshape(size, 12)
    own = records["own_score"].astype(np.float32)
    opp = records["opp_score"].astype(np.float32)
    state[:, 181] = records["trick_number"] / 9.0
    state[:, 182] = records["trick_points"] / 44.0
    state[:, 183] = own / 120.0
    state[:, 184] = opp / 120.0
    state[:, 185] = (own - opp) / 120.0
    state[:, 186] = ego[:, :10].sum(axis=1) / 10.0
    state[:, 187] = (~(ego[:, :10] | played[:, :10])).sum(axis=1) / 10.0
    return state


class Batch(NamedTuple):
    cards: torch.Tensor
    seats: torch.Tensor
    lengths: torch.Tensor
    state: torch.Tensor
    unseen: torch.Tensor
    owners: torch.Tensor
    q_points: torch.Tensor
    q_win: torch.Tensor
    best_card: torch.Tensor
    final_win: torch.Tensor
    final_points: torch.Tensor
    final_outcome: torch.Tensor


def make_batch(records: np.ndarray, device: torch.device) -> Batch:
    # Trim the common trailing padding while retaining a valid GRU input for empty histories.
    steps = max(1, int(records["seq_len"].max()))
    points = records["final_own_points"]
    outcome = np.where(points > 60, 0, np.where(points == 60, 1, 2)).astype(np.int64)
    return Batch(*(torch.from_numpy(array).to(device) for array in (
        records["history_cards"][:, :steps].astype(np.int64),
        records["history_seats"][:, :steps].astype(np.int64),
        records["seq_len"].astype(np.int64),
        encode_state_features(records),
        mask_bits(records["unseen_mask"]),
        records["hidden_owner"].astype(np.int64) - 1,
        records["q_points"].astype(np.float32),
        records["q_win"].astype(np.float32),
        records["best_card"].astype(np.int64),
        records["final_win"].astype(np.float32),
        points.astype(np.float32) / 120.0,
        outcome,
    )))


class ResidualBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(256, 256)
        self.ln1 = nn.LayerNorm(256, eps=1e-5)
        self.fc2 = nn.Linear(256, 256)
        self.ln2 = nn.LayerNorm(256, eps=1e-5)

    def forward(self, x):
        y = F.gelu(self.ln1(self.fc1(x)), approximate="tanh")
        return F.gelu(x + self.ln2(self.fc2(y)), approximate="tanh")


class Predictions(NamedTuple):
    belief: torch.Tensor
    q_points: torch.Tensor
    q_win: torch.Tensor
    policy: torch.Tensor
    value: torch.Tensor


class SuecaMultiTaskNet(nn.Module):
    def __init__(self, arch_version: int = 2):
        super().__init__()
        self.arch_version = arch_version
        self.card_emb = nn.Embedding(41, 32, padding_idx=40)
        self.seat_emb = nn.Embedding(5, 8, padding_idx=4)
        self.pos_emb = nn.Embedding(4, 8)
        self.gru = nn.GRU(48, 128, num_layers=1, batch_first=True)
        self.in_linear = nn.Linear(316, 256)
        self.in_ln = nn.LayerNorm(256, eps=1e-5)
        self.blocks = nn.ModuleList(ResidualBlock() for _ in range(3))
        self.belief_head = nn.Linear(256, 120)
        self.q_pts_head = nn.Linear(256, 40)
        self.q_win_head = nn.Linear(256, 40)
        self.policy_head = nn.Linear(256, 40)
        self.value_head = nn.Linear(256, VALUE_OUTPUTS[arch_version])
        self.register_buffer("positions", torch.arange(39) % 4, persistent=False)

    def history_embedding(self, cards, seats):
        position = self.pos_emb(self.positions[:cards.shape[1]])
        return torch.cat([
            self.card_emb(cards),
            self.seat_emb(seats),
            position.expand(cards.shape[0], -1, -1),
        ], dim=-1)

    def encode_history(self, cards, seats, lengths):
        outputs, _ = self.gru(self.history_embedding(cards, seats))
        last_index = (lengths - 1).clamp_min(0).reshape(-1, 1, 1)
        history = outputs.gather(1, last_index.expand(-1, 1, 128)).squeeze(1)
        return history.masked_fill(lengths[:, None] == 0, 0.0)

    def forward(self, cards, seats, lengths, state):
        history = self.encode_history(cards, seats, lengths)
        z = F.gelu(self.in_ln(self.in_linear(torch.cat([history, state], dim=-1))),
                   approximate="tanh")
        for block in self.blocks:
            z = block(z)
        return Predictions(
            self.belief_head(z).reshape(-1, 40, 3),
            self.q_pts_head(z),
            self.q_win_head(z),
            self.policy_head(z).masked_fill(state[:, 80:120] == 0, -1e9),
            self.value_head(z),
        )


def loss_totals(pred: Predictions, batch: Batch):
    legal = batch.state[:, 80:120].bool()
    # Ignore the non-unseen owners before CE to keep all target indices in range.
    owner = batch.owners.masked_fill(~batch.unseen, 0)
    belief = F.cross_entropy(pred.belief.flatten(0, 1), owner.flatten(), reduction="none")
    q_points = F.smooth_l1_loss(pred.q_points, batch.q_points, beta=0.05, reduction="none")
    q_win = F.binary_cross_entropy_with_logits(pred.q_win, batch.q_win, reduction="none")
    policy = F.cross_entropy(pred.policy, batch.best_card, reduction="sum")
    if pred.value.shape[1] == VALUE_OUTPUTS[2]:
        outcome_loss = F.cross_entropy(pred.value[:, :3], batch.final_outcome, reduction="sum")
    else:
        outcome_loss = F.binary_cross_entropy_with_logits(
            pred.value[:, 0], batch.final_win, reduction="sum"
        )
    value = outcome_loss + F.smooth_l1_loss(pred.value[:, -1], batch.final_points, reduction="sum")
    sums = torch.stack([
        belief.reshape_as(owner).masked_fill(~batch.unseen, 0.0).sum(),
        q_points.masked_fill(~legal, 0.0).sum(),
        q_win.masked_fill(~legal, 0.0).sum(),
        policy,
        value,
    ])
    size = sums.new_tensor(len(owner))
    legal_count = legal.sum(dtype=torch.float32)
    counts = torch.stack([batch.unseen.sum(dtype=torch.float32), legal_count, legal_count, size, size])
    return sums, counts


def masked_beliefs(logits: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
    voids = state[:, 169:181].reshape(-1, 3, 4).transpose(1, 2)
    impossible = voids.repeat_interleave(10, dim=1).bool()
    return logits.masked_fill(impossible & ~impossible.all(dim=-1, keepdim=True), -1e9)


def hybrid_choice(points: torch.Tensor, win_prob: torch.Tensor, legal: torch.Tensor,
                  late: torch.Tensor) -> torch.Tensor:
    """Use card points through trick five, then strict-win probability with points as tiebreaker."""
    legal_win = win_prob.masked_fill(~legal, -torch.inf)
    best_win = legal_win.amax(dim=1, keepdim=True)
    candidates = legal & (~late | (legal_win == best_win))
    return points.masked_fill(~candidates, -torch.inf).argmax(dim=1)


METRIC_NAMES = (
    "belief_acc", "belief_void_acc", "q_pts_mae_points", "q_win_mae",
    "hybrid_match", "policy_match", "early_pts_regret", "late_win_regret",
)


def metric_totals(pred: Predictions, batch: Batch, counts: torch.Tensor):
    legal = batch.state[:, 80:120].bool()
    late = batch.state[:, 181:182] >= 5.0 / 9.0
    win_prob = pred.q_win.sigmoid()
    choice = hybrid_choice(pred.q_points, win_prob, legal, late)
    early = ~late.squeeze(1)
    late_regret = late.squeeze(1) & (batch.state[:, 181] <= 8.0 / 9.0)
    chosen = choice[:, None]
    # Card-point opportunity cost and late-phase win opportunity cost have distinct units.
    points_regret = (batch.q_points.masked_fill(~legal, -torch.inf).amax(dim=1)
                     - batch.q_points.gather(1, chosen).squeeze(1))
    win_regret = (batch.q_win.masked_fill(~legal, -torch.inf).amax(dim=1)
                  - batch.q_win.gather(1, chosen).squeeze(1))
    values = torch.stack([
        ((pred.belief.argmax(dim=-1) == batch.owners) & batch.unseen).sum(),
        ((masked_beliefs(pred.belief, batch.state).argmax(dim=-1) == batch.owners)
         & batch.unseen).sum(),
        (pred.q_points - batch.q_points).abs().masked_fill(~legal, 0.0).sum() * 120,
        (win_prob - batch.q_win).abs().masked_fill(~legal, 0.0).sum(),
        (choice == batch.best_card).sum(),
        (pred.policy.argmax(dim=1) == batch.best_card).sum(),
        points_regret.masked_fill(~early, 0.0).sum() * 120,
        win_regret.masked_fill(~late_regret, 0.0).sum(),
    ])
    denominators = torch.stack([
        counts[0], counts[0], counts[1], counts[1],
        counts[3], counts[3], early.sum(dtype=torch.float32), late_regret.sum(dtype=torch.float32),
    ])
    return values, denominators


def weight_tensors(model: SuecaMultiTaskNet) -> list[torch.Tensor]:
    tensors = [
        model.card_emb.weight[:40], model.seat_emb.weight[:4], model.pos_emb.weight,
        model.gru.weight_ih_l0, model.gru.weight_hh_l0, model.gru.bias_ih_l0, model.gru.bias_hh_l0,
    ]
    layers = [model.in_linear, model.in_ln]
    for block in model.blocks:
        layers.extend((block.fc1, block.ln1, block.fc2, block.ln2))
    layers.extend((model.belief_head, model.q_pts_head, model.q_win_head, model.policy_head,
                   model.value_head))
    for layer in layers:
        tensors.extend((layer.weight, layer.bias))
    return tensors


def export_weights(model: SuecaMultiTaskNet, path: Path) -> None:
    version = model.arch_version
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Keep the previous best export intact if writing the replacement fails.
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as target:
        temp_path = Path(target.name)
        try:
            target.write(WEIGHTS_MAGIC[version] + struct.pack("<I", version))
            for tensor in weight_tensors(model):
                target.write(tensor.detach().cpu().numpy().astype("<f4", copy=False).tobytes())
            target.close()
            temp_path.replace(path)
        finally:
            temp_path.unlink(missing_ok=True)


def pick_device(requested: str | None = None) -> torch.device:
    if requested:
        return torch.device(requested)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def run_epoch(
    model: SuecaMultiTaskNet,
    records: np.ndarray,
    batch_size: int,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    augment: bool,
    rng: np.random.Generator,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    n = len(records)
    order = rng.permutation(n) if training else np.arange(n)
    loss_acc = torch.zeros(len(LOSS_NAMES), device=device)
    count_acc = torch.zeros(len(LOSS_NAMES), device=device)
    metric_acc = torch.zeros(len(METRIC_NAMES), device=device)
    metric_den = torch.zeros(len(METRIC_NAMES), device=device)
    weights = torch.tensor(LOSS_WEIGHTS, device=device)

    ctx = torch.enable_grad() if training else torch.no_grad()
    with ctx:
        for start in range(0, n, batch_size):
            idx = order[start : start + batch_size]
            chunk = np.array(records[idx], copy=True)
            if augment:
                perm = int(rng.integers(0, 6))
                if perm != 0:
                    chunk = permute_suits(chunk, perm)
            batch = make_batch(chunk, device)
            pred = model(batch.cards, batch.seats, batch.lengths, batch.state)
            sums, counts = loss_totals(pred, batch)
            means = sums / counts.clamp_min(1.0)
            total_loss = (means * weights).sum()
            if training:
                optimizer.zero_grad(set_to_none=True)
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            loss_acc += sums.detach()
            count_acc += counts.detach()
            m_val, m_den = metric_totals(pred, batch, counts)
            metric_acc += m_val.detach()
            metric_den += m_den.detach()

    loss_means = (loss_acc / count_acc.clamp_min(1.0)).cpu().tolist()
    metric_means = (metric_acc / metric_den.clamp_min(1.0)).cpu().tolist()
    out = {f"loss_{name}": val for name, val in zip(LOSS_NAMES, loss_means)}
    out["loss_total"] = sum(w * v for w, v in zip(LOSS_WEIGHTS, loss_means))
    out.update(dict(zip(METRIC_NAMES, metric_means)))
    return out


def format_stats(prefix: str, stats: dict[str, float]) -> str:
    return (
        f"{prefix} total={stats['loss_total']:.4f} "
        f"belief_ce={stats['loss_belief']:.4f} (unif={math.log(3):.4f}) "
        f"belief_acc={100*stats['belief_acc']:.2f}% void_acc={100*stats['belief_void_acc']:.2f}% "
        f"q_pts_mae={stats['q_pts_mae_points']:.2f}pts q_win_mae={stats['q_win_mae']:.4f} "
        f"hybrid_match={100*stats['hybrid_match']:.2f}% policy_match={100*stats['policy_match']:.2f}% "
        f"early_pts_regret={stats['early_pts_regret']:.3f}pts "
        f"late_win_regret={100*stats['late_win_regret']:.2f}pp"
    )


def expected_weight_bytes(arch_version: int) -> int:
    floats = (
        40 * 32 + 4 * 8 + 4 * 8
        + 384 * 48 + 384 * 128 + 384 + 384
        + 256 * 316 + 256 + 256 + 256
        + 3 * (2 * (256 * 256 + 256 + 256 + 256))
        + 120 * 256 + 120
        + 40 * 256 + 40
        + 40 * 256 + 40
        + 40 * 256 + 40
        + VALUE_OUTPUTS[arch_version] * (256 + 1)
    )
    return 12 + floats * 4


def self_test() -> None:
    assert RECORD_DTYPE.itemsize == RECORD_BYTES == 487
    torch.manual_seed(7)
    rng = np.random.default_rng(7)
    device = pick_device()

    records = np.zeros(8, dtype=RECORD_DTYPE)
    for i in range(8):
        seq_len = 0 if i == 0 else (25 if i == 1 else i * 3)
        records[i]["seq_len"] = seq_len
        records[i]["history_cards"][:] = 40
        records[i]["history_seats"][:] = 4
        used = rng.choice(40, size=seq_len + 5, replace=False)
        records[i]["history_cards"][:seq_len] = used[:seq_len]
        records[i]["history_seats"][:seq_len] = rng.integers(0, 4, size=seq_len)
        ego_cards = used[seq_len:]
        ego_mask = np.uint64(0)
        for c in ego_cards:
            ego_mask |= np.uint64(1) << np.uint64(c)
        played_mask = np.uint64(0)
        for c in used[:seq_len]:
            played_mask |= np.uint64(1) << np.uint64(c)
        unseen_mask = (np.uint64(1) << np.uint64(40)) - np.uint64(1)
        unseen_mask &= ~(ego_mask | played_mask)
        records[i]["ego_hand"] = ego_mask
        records[i]["played_mask"] = played_mask
        records[i]["legal_mask"] = ego_mask
        records[i]["unseen_mask"] = unseen_mask
        records[i]["current_trick_cards"][:] = 40
        records[i]["current_trick_len"] = seq_len % 4
        records[i]["current_trick_winner_rel"] = 4 if seq_len % 4 == 0 else 1
        records[i]["trick_number"] = seq_len // 4
        records[i]["best_card"] = int(ego_cards[0])
        points = (65, 60, 55)[i % 3]
        records[i]["final_own_points"] = points
        records[i]["final_win"] = points > 60
        for c in range(40):
            if (int(unseen_mask) >> c) & 1:
                records[i]["hidden_owner"][c] = int(rng.integers(1, 4))
            if (int(ego_mask) >> c) & 1:
                records[i]["q_points"][c] = 0.55
                records[i]["q_win"][c] = 0.60

    # Verify suit permutation round-trip preserves trump and maps cards cleanly
    perm = permute_suits(records, 3)
    assert np.array_equal(records["ego_hand"] & np.uint64(0x3FF), perm["ego_hand"] & np.uint64(0x3FF))

    b = make_batch(records, device)
    assert b.final_outcome.tolist() == [i % 3 for i in range(len(records))]
    for version in (1, 2):
        model = SuecaMultiTaskNet(version).to(device)
        h = model.encode_history(b.cards, b.seats, b.lengths)
        assert torch.equal(h[0], torch.zeros_like(h[0]))

        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        for _ in range(2):
            stats = run_epoch(model, records, batch_size=4, device=device, optimizer=opt, augment=True, rng=rng)
            assert all(math.isfinite(value) for value in stats.values())

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "weights.bin"
            export_weights(model, out)
            assert out.stat().st_size == expected_weight_bytes(version)
            loaded = load_weights(out)
            assert loaded.arch_version == version
            for original, restored in zip(weight_tensors(model), weight_tensors(loaded), strict=True):
                assert torch.equal(original.detach().cpu(), restored)
        print(f"SELF-TEST PASSED (v{version}, device={device}, weight_bytes={expected_weight_bytes(version)})")


def load_weights(weights_path: Path) -> SuecaMultiTaskNet:
    raw = weights_path.read_bytes()
    if len(raw) < 12:
        raise ValueError(f"{weights_path}: truncated neural weights header")
    version, = struct.unpack_from("<I", raw, 8)
    if version not in WEIGHTS_MAGIC or raw[:8] != WEIGHTS_MAGIC[version]:
        raise ValueError(f"{weights_path}: expected SUECANN1 v1 or SUECANN2 v2 weights")
    if len(raw) != expected_weight_bytes(version):
        raise ValueError(f"{weights_path}: incorrect weight file size for v{version}")
    model = SuecaMultiTaskNet(version)
    vals = np.frombuffer(raw, dtype="<f4", offset=12)
    pos = 0
    with torch.no_grad():
        for tensor in weight_tensors(model):
            end = pos + tensor.numel()
            tensor.copy_(torch.from_numpy(vals[pos:end].reshape(tensor.shape).copy()))
            pos = end
    return model


def parity_dump(weights_path: Path, dataset_path: Path) -> None:
    model = load_weights(weights_path)
    model.eval()
    ds = load_dataset(dataset_path)
    sub = np.array(ds[:8], copy=True)
    batch = make_batch(sub, torch.device("cpu"))
    with torch.no_grad():
        pred = model(batch.cards, batch.seats, batch.lengths, batch.state)
        b_probs = F.softmax(masked_beliefs(pred.belief, batch.state), dim=-1)
        q_win_p = pred.q_win.sigmoid()
        if model.arch_version == 2:
            value = torch.cat((pred.value[:, :3].softmax(dim=1), pred.value[:, 3:]), dim=1)
        else:
            value = torch.stack((pred.value[:, 0].sigmoid(), pred.value[:, 1]), dim=1)
    for i in range(len(sub)):
        print(
            f"rec {i}: belief0={b_probs[i, 0].tolist()} "
            f"q_pts0_4={pred.q_points[i, :4].tolist()} "
            f"q_win0_4={q_win_p[i, :4].tolist()} "
            f"policy0_4={pred.policy[i, :4].tolist()} "
            f"val=({', '.join(f'{x:.6f}' for x in value[i].tolist())})"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train multi-task neural Sueca teacher.")
    parser.add_argument("--train", type=Path)
    parser.add_argument("--val", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--arch-version", type=int, choices=(1, 2), default=2)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--no-aug", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--parity-dump", nargs=2, metavar=("WEIGHTS", "DATASET"))
    args = parser.parse_args()

    if args.self_test:
        self_test()
        return
    if args.parity_dump:
        parity_dump(Path(args.parity_dump[0]), Path(args.parity_dump[1]))
        return
    if not (args.train and args.val and args.out):
        parser.error("--train, --val, and --out are required unless --self-test or --parity-dump is set")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = pick_device(args.device)

    train_ds = load_dataset(args.train)
    val_ds = load_dataset(args.val)
    print(
        f"Training SuecaMultiTaskNet v{args.arch_version} on {device} | train={len(train_ds)} val={len(val_ds)} "
        f"epochs={args.epochs} bs={args.batch_size} lr={args.lr} aug={not args.no_aug}",
        flush=True,
    )

    model = SuecaMultiTaskNet(args.arch_version).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.05)

    best_score = float("inf")
    best_epoch = 0
    for epoch in range(1, args.epochs + 1):
        tr = run_epoch(model, train_ds, args.batch_size, device, optimizer, not args.no_aug, rng)
        va = run_epoch(model, val_ds, args.batch_size, device, None, False, rng)
        scheduler.step()
        # Select checkpoint by validation total loss (joint belief + Q-points + Q-win + policy + value)
        score = va["loss_total"]
        marker = ""
        if score < best_score:
            best_score = score
            best_epoch = epoch
            export_weights(model, args.out)
            marker = " *saved*"
        print(f"Epoch {epoch:02d}/{args.epochs} | {format_stats('tr', tr)}", flush=True)
        print(f"           | {format_stats('va', va)}{marker}", flush=True)

    print(f"Best validation loss {best_score:.4f} at epoch {best_epoch} -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
