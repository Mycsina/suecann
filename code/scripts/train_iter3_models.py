"""Train Iteration 3's compact Sueca models and export Rust inference weights."""

import argparse
import json
import math
import os
import struct
import tempfile
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from train_neural_teacher import (
    CARD_PERMUTATIONS,
    CARD_SHIFTS,
    HEADER,
    INVERSE_CARD_PERMUTATIONS,
    MASK_FIELDS,
    SUIT_PERMUTATIONS,
    SUIT_SHIFTS,
    VOID_PERMUTATIONS,
    encode_state_features,
    pick_device,
)


WEIGHT_HEADER = struct.Struct("<8sI")
RECORD_DTYPE = np.dtype([
    ("ego_hand", "<u8"),
    ("played_mask", "<u8"),
    ("legal_mask", "<u8"),
    ("unseen_mask", "<u8"),
    ("voids_rel", "u1", 4),
    ("current_trick_cards", "u1", 3),
    ("current_trick_len", "u1"),
    ("current_trick_winner_rel", "u1"),
    ("trick_number", "u1"),
    ("trick_points", "u1"),
    ("own_score", "u1"),
    ("opp_score", "u1"),
    ("target_card", "u1"),
    ("pad", "u1", 2),
    ("teacher_q", "<f4", 40),
    ("deal_id", "<u4"),
], align=False)
CRITIC_DTYPE = np.dtype([
    ("hands_rel", "<u8", 4),
    ("voids_rel", "u1", 4),
    ("leader_score", "u1"),
    ("opp_score", "u1"),
    ("completed_tricks", "u1"),
    ("final_leader_pts", "u1"),
    ("deal_id", "<u4"),
], align=False)
assert RECORD_DTYPE.itemsize == 212
assert CRITIC_DTYPE.itemsize == 44

MATCH_POINTS = np.repeat([-4, -2, -1, 0, 1, 2, 4], [1, 29, 30, 1, 30, 29, 1]).astype(np.float32)


class CompactNet(nn.Module):
    def __init__(self, features: int, width: int, outputs: int):
        super().__init__()
        self.fc1 = nn.Linear(features, width)
        self.fc2 = nn.Linear(width, width)
        self.out = nn.Linear(width, outputs)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.out(self.fc2(self.fc1(state).relu()).relu())

    def weight_tensors(self):
        for layer in (self.fc1, self.fc2, self.out):
            yield layer.weight
            yield layer.bias


class FastRolloutNet(CompactNet):
    dataset_magic = b"SUECRLD1"
    dtype = RECORD_DTYPE
    weights_magic = b"SUECARL1"
    weight_bytes = 75436
    metrics = ("loss", "acc", "soft_regret")

    def __init__(self):
        super().__init__(188, 64, 40)


class PerfectCriticNet(CompactNet):
    dataset_magic = b"SUECCRT1"
    dtype = CRITIC_DTYPE
    weights_magic = b"SUECACR1"
    weight_bytes = 160800
    metrics = ("loss", "outcome_ce", "outcome_acc", "pts_mae", "pts_rmse", "mp_mae", "brier_win")

    def __init__(self):
        super().__init__(179, 128, 5)


def load_dataset(path: Path, model_type: type[CompactNet]) -> np.memmap:
    with path.open("rb") as source:
        header = source.read(HEADER.size)
        if len(header) != HEADER.size:
            raise ValueError(f"{path}: truncated dataset header")
        magic, version, count, record_bytes = HEADER.unpack(header)
        if (magic, version, record_bytes) != (model_type.dataset_magic, 1, model_type.dtype.itemsize):
            raise ValueError(
                f"{path}: expected {model_type.dataset_magic.decode()} v1 "
                f"with {model_type.dtype.itemsize}-byte records"
            )
        if count == 0:
            raise ValueError(f"{path}: dataset is empty")
        expected_bytes = HEADER.size + count * record_bytes
        if os.fstat(source.fileno()).st_size != expected_bytes:
            raise ValueError(f"{path}: expected {expected_bytes} bytes for {count} records")
        return np.memmap(source, dtype=model_type.dtype, mode="r", offset=HEADER.size, shape=(count,))


def require_disjoint_deals(train: np.ndarray, val: np.ndarray) -> None:
    overlap = np.intersect1d(train["deal_id"], val["deal_id"])
    if overlap.size:
        raise ValueError(f"train and validation share {overlap.size} deal IDs (first: {overlap[0]})")


def permute_masks(masks: np.ndarray, permutation: int) -> np.ndarray:
    remapped = np.zeros(masks.shape, dtype=np.uint64)
    for old, new in enumerate(SUIT_PERMUTATIONS[permutation]):
        suit = (masks >> np.uint64(10 * old)) & np.uint64(1023)
        remapped |= suit << np.uint64(10 * int(new))
    return remapped


def permute_suits(records: np.ndarray, permutation: int) -> np.ndarray:
    augmented = records.copy()
    augmented["voids_rel"] = VOID_PERMUTATIONS[permutation, records["voids_rel"]]
    if records.dtype == RECORD_DTYPE:
        for field in MASK_FIELDS:
            augmented[field] = permute_masks(records[field], permutation)
        cards = CARD_PERMUTATIONS[permutation]
        augmented["current_trick_cards"] = cards[records["current_trick_cards"]]
        augmented["target_card"] = cards[records["target_card"]]
        augmented["teacher_q"] = records["teacher_q"][:, INVERSE_CARD_PERMUTATIONS[permutation]]
    else:
        augmented["hands_rel"] = permute_masks(records["hands_rel"], permutation)
    return augmented


def encode_critic_features(records: np.ndarray) -> np.ndarray:
    state = np.empty((len(records), 179), dtype=np.float32)
    hands = (records["hands_rel"][..., None] >> CARD_SHIFTS) & np.uint64(1)
    state[:, :160] = hands.reshape(-1, 160)
    voids = (records["voids_rel"][..., None] >> SUIT_SHIFTS) & 1
    state[:, 160:176] = voids.reshape(-1, 16)
    state[:, 176] = records["leader_score"].astype(np.float32) / 120.0
    state[:, 177] = records["opp_score"].astype(np.float32) / 120.0
    state[:, 178] = records["completed_tricks"].astype(np.float32) / 10.0
    return state


def rollout_stats(model, records, device, soft_weight, temp):
    state = torch.from_numpy(encode_state_features(records)).to(device)
    legal = state[:, 80:120].bool()
    cards = records["target_card"].astype(np.int64)
    target_is_legal = (records["legal_mask"] >> cards.astype(np.uint64)) & np.uint64(1)
    if np.any(cards >= 40) or not target_is_legal.all():
        raise ValueError("rollout target_card must name a legal card in every record")
    target = torch.from_numpy(cards).to(device)
    q = torch.from_numpy(records["teacher_q"].astype(np.float32)).to(device)
    logits = model(state).masked_fill(~legal, -1e9)
    loss = F.cross_entropy(logits, target)
    if soft_weight:
        # Center on the best legal Q before scaling to retain precision at low temperatures.
        legal_q = q.masked_fill(~legal, -torch.inf)
        teacher_probs = ((legal_q - legal_q.amax(dim=1, keepdim=True)) / temp).softmax(dim=1)
        loss = loss + soft_weight * F.kl_div(logits.log_softmax(dim=1), teacher_probs, reduction="batchmean")
    with torch.no_grad():
        choice = logits.argmax(dim=1)
        regret = q.masked_fill(~legal, -torch.inf).amax(dim=1) - q.gather(1, choice[:, None]).squeeze(1)
        acc = (choice == target).float().mean()
    return torch.stack((loss, acc, regret.mean()))


def decode_critic(outputs: torch.Tensor, scores: torch.Tensor, min_remaining: float = 0.0):
    leader, opp = scores.unbind(dim=1)
    remaining = (120.0 - leader - opp).clamp_min(min_remaining)
    points = leader + outputs[:, 3].sigmoid() * remaining
    match_points = 4.0 * outputs[:, 4].tanh()
    return points, match_points


def critic_scores(records: np.ndarray) -> np.ndarray:
    return np.stack((records["leader_score"], records["opp_score"]), axis=1).astype(np.float32)


def critic_stats(model, records, device):
    state = torch.from_numpy(encode_critic_features(records)).to(device)
    scores = torch.from_numpy(critic_scores(records)).to(device)
    final_points = records["final_leader_pts"]
    outcome = np.where(final_points > 60, 0, np.where(final_points == 60, 1, 2))
    target_class = torch.from_numpy(outcome.astype(np.int64)).to(device)
    target_pts = torch.from_numpy(final_points.astype(np.float32)).to(device)
    target_mp = torch.from_numpy(MATCH_POINTS[final_points]).to(device)

    outputs = model(state)
    outcome_logits = outputs[:, :3]
    ce = F.cross_entropy(outcome_logits, target_class)
    pts, mp = decode_critic(outputs, scores, min_remaining=1e-6)
    pts_error, mp_error = pts - target_pts, mp - target_mp
    loss = ce + 4.0 * (pts_error / 120.0).square().mean() + 2.0 * (mp_error / 4.0).square().mean()
    with torch.no_grad():
        acc = (outcome_logits.argmax(dim=1) == target_class).float().mean()
        brier = (outcome_logits.softmax(dim=1)[:, 0] - (target_class == 0).float()).square().mean()
        pts_mae = pts_error.abs().mean()
        pts_mse = pts_error.square().mean()
        mp_mae = mp_error.abs().mean()
    return torch.stack((loss, ce.detach(), acc, pts_mae, pts_mse, mp_mae, brier))


def export_weights(model: CompactNet, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as target:
        temp_path = Path(target.name)
        try:
            target.write(WEIGHT_HEADER.pack(model.weights_magic, 1))
            for tensor in model.weight_tensors():
                target.write(tensor.detach().cpu().numpy().astype("<f4", copy=False).tobytes())
            target.close()
            temp_path.replace(path)
        finally:
            temp_path.unlink(missing_ok=True)


def load_weights(path: Path, model_type: type[CompactNet]) -> CompactNet:
    raw = path.read_bytes()
    if raw[:WEIGHT_HEADER.size] != WEIGHT_HEADER.pack(model_type.weights_magic, 1):
        raise ValueError(f"{path}: expected {model_type.weights_magic.decode()} v1 weights")
    if len(raw) != model_type.weight_bytes:
        raise ValueError(f"{path}: expected {model_type.weight_bytes} weight bytes")
    values = np.frombuffer(raw, dtype="<f4", offset=WEIGHT_HEADER.size)
    model = model_type()
    offset = 0
    with torch.no_grad():
        for tensor in model.weight_tensors():
            end = offset + tensor.numel()
            tensor.copy_(torch.from_numpy(values[offset:end].astype(np.float32).reshape(tensor.shape)))
            offset = end
    return model.eval()


def run_epoch(model, records, batch_size, device, rng, batch_stats, optimizer=None):
    training = optimizer is not None
    model.train(training)
    totals = torch.zeros(len(model.metrics), device=device)
    # Stream each of the six suit mappings in a shuffled pass over the training split.
    permutations = rng.permutation(len(SUIT_PERMUTATIONS)) if training else (0,)
    with torch.set_grad_enabled(training):
        for permutation in permutations:
            order = rng.permutation(len(records)) if training else np.arange(len(records))
            for start in range(0, len(records), batch_size):
                chunk = records[order[start:start + batch_size]]
                if permutation:
                    chunk = permute_suits(chunk, permutation)
                stats = batch_stats(model, chunk, device)
                if training:
                    optimizer.zero_grad(set_to_none=True)
                    stats[0].backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                totals += stats.detach() * len(chunk)
    values = (totals / (len(records) * len(permutations))).cpu().tolist()
    result = dict(zip(model.metrics, values, strict=True))
    if "pts_rmse" in result:
        result["pts_rmse"] = math.sqrt(result["pts_rmse"])
    return result


def train(args, model_type, batch_stats):
    train_ds = load_dataset(args.train, model_type)
    val_ds = load_dataset(args.val, model_type)
    if model_type is PerfectCriticNet:
        require_disjoint_deals(train_ds, val_ds)

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = pick_device(args.device)
    model = model_type().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr * 0.05,
    )

    best_loss = math.inf
    best_epoch = 0
    print(f"Training {model_type.__name__} on {device} | train={len(train_ds)} val={len(val_ds)}", flush=True)
    for epoch in range(1, args.epochs + 1):
        tr = run_epoch(model, train_ds, args.batch_size, device, rng, batch_stats, optimizer)
        va = run_epoch(model, val_ds, args.batch_size, device, rng, batch_stats)
        scheduler.step()
        if not all(math.isfinite(value) for stats in (tr, va) for value in stats.values()):
            raise ValueError(f"non-finite training or validation metric at epoch {epoch}")
        improved = va["loss"] < best_loss
        if improved:
            export_weights(model, args.out)
            best_loss, best_epoch = va["loss"], epoch
        for split, stats in (("train", tr), ("val", va)):
            metrics = " ".join(f"{key}={value:.6f}" for key, value in stats.items())
            marker = " *saved*" if split == "val" and improved else ""
            print(f"Epoch {epoch:02d}/{args.epochs} | {split} {metrics}{marker}", flush=True)
    print(f"Best validation loss {best_loss:.6f} at epoch {best_epoch} -> {args.out}", flush=True)
    return model


@torch.no_grad()
def parity_dump(weights: Path, dataset: Path, model_type: type[CompactNet]) -> None:
    model = load_weights(weights, model_type)
    records = load_dataset(dataset, model_type)[:8]
    if model_type is FastRolloutNet:
        state = torch.from_numpy(encode_state_features(records))
        logits = model(state)
        choice = logits.masked_fill(state[:, 80:120] == 0, -torch.inf).argmax(dim=1)
        for i in range(len(records)):
            print(json.dumps({"record": i, "logits0_4": logits[i, :4].tolist(), "choice": choice[i].item()}))
    else:
        outputs = model(torch.from_numpy(encode_critic_features(records)))
        probs = outputs[:, :3].softmax(dim=1)
        pts, mp = decode_critic(outputs, torch.from_numpy(critic_scores(records)))
        for i in range(len(records)):
            print(json.dumps({"record": i, "probs": probs[i].tolist(),
                              "pts_ev": pts[i].item(), "mp_ev": mp[i].item()}))


def self_test() -> None:
    rollout = np.zeros(8, dtype=RECORD_DTYPE)
    rollout["ego_hand"] = rollout["legal_mask"] = (1 << 2) | (1 << 13) | (1 << 24) | (1 << 35)
    rollout["played_mask"] = (1 << 39) | (1 << 12)
    rollout["unseen_mask"] = np.uint64((1 << 40) - 1) & ~(rollout["ego_hand"] | rollout["played_mask"])
    rollout["voids_rel"] = [0, 2, 4, 8]
    rollout["current_trick_cards"] = [39, 12, 40]
    rollout["current_trick_len"] = 2
    rollout["current_trick_winner_rel"] = 1
    rollout["trick_number"] = np.arange(8)
    rollout["trick_points"] = 14
    rollout["own_score"] = 18
    rollout["opp_score"] = 24
    rollout["target_card"] = 24
    rollout["teacher_q"][:, [2, 13, 24, 35]] = [0.2, 0.49, 0.5, 0.1]
    rollout["deal_id"] = np.arange(8) // 2

    critic = np.zeros(8, dtype=CRITIC_DTYPE)
    critic["hands_rel"] = [1 << 2, 1 << 13, 1 << 24, 1 << 39]
    critic["voids_rel"] = [8, 4, 0, 2]
    critic["leader_score"] = critic["opp_score"] = [0, 10, 15, 20, 20, 15, 10, 0]
    critic["completed_tricks"] = 9
    critic["final_leader_pts"] = [0, 29, 59, 60, 61, 90, 91, 120]
    critic["deal_id"] = rollout["deal_id"]
    assert MATCH_POINTS[critic["final_leader_pts"]].tolist() == [-4, -2, -1, 0, 1, 1, 2, 4]

    # Check every permutation's feature mapping and its inverse, including the card sentinel.
    rollout_features = encode_state_features(rollout)
    critic_features = encode_critic_features(critic)
    for permutation, suits in enumerate(SUIT_PERMUTATIONS):
        inverse = int(np.flatnonzero((SUIT_PERMUTATIONS == suits.argsort()).all(axis=1))[0])
        inverse_cards = INVERSE_CARD_PERMUTATIONS[permutation]
        augmented_rollout = permute_suits(rollout, permutation)
        augmented_critic = permute_suits(critic, permutation)
        np.testing.assert_array_equal(permute_suits(augmented_rollout, inverse), rollout)
        np.testing.assert_array_equal(permute_suits(augmented_critic, inverse), critic)
        assert np.all(augmented_rollout["current_trick_cards"][:, 2] == 40)
        assert np.all(augmented_rollout["target_card"] == 10 * suits[2] + 4)
        np.testing.assert_array_equal(
            augmented_rollout["teacher_q"][:, inverse_cards.argsort()], rollout["teacher_q"],
        )
        expected_rollout = rollout_features.copy()
        expected_critic = critic_features.copy()
        for start in range(0, 160, 40):
            expected_rollout[:, start:start + 40] = rollout_features[:, start + inverse_cards]
            expected_critic[:, start:start + 40] = critic_features[:, start + inverse_cards]
        for start in (169, 173, 177):
            expected_rollout[:, start:start + 4] = rollout_features[:, start + suits.argsort()]
        for start in (160, 164, 168, 172):
            expected_critic[:, start:start + 4] = critic_features[:, start + suits.argsort()]
        np.testing.assert_array_equal(encode_state_features(augmented_rollout), expected_rollout)
        np.testing.assert_array_equal(encode_critic_features(augmented_critic), expected_critic)

    require_disjoint_deals(critic[:4], critic[4:])
    try:
        require_disjoint_deals(critic[:5], critic[4:])
    except ValueError:
        pass
    else:
        raise AssertionError("overlapping critic deals were accepted")

    device = pick_device()
    for model_type, records, stats, size in (
        (FastRolloutNet, rollout, partial(rollout_stats, soft_weight=0.5, temp=0.02), 75436),
        (PerfectCriticNet, critic, critic_stats, 160800),
    ):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = argparse.Namespace(train=root / "train.bin", val=root / "val.bin",
                                      out=root / "weights.bin", epochs=2, batch_size=4,
                                      lr=0.002, seed=7, device=str(device))
            for path, split in ((args.train, records[:4]), (args.val, records[4:])):
                path.write_bytes(HEADER.pack(model_type.dataset_magic, 1, len(split), split.dtype.itemsize)
                                 + split.tobytes())
                np.testing.assert_array_equal(load_dataset(path, model_type), split)
            final_model = train(args, model_type, stats)
            assert args.out.stat().st_size == size
            load_weights(args.out, model_type)

            # Replace the checkpoint and verify every tensor survives binary export exactly.
            export_weights(final_model, args.out)
            assert args.out.stat().st_size == size
            assert len(list(root.iterdir())) == 3
            loaded = load_weights(args.out, model_type)
            for original, restored in zip(final_model.weight_tensors(), loaded.weight_tensors(), strict=True):
                assert torch.equal(original.detach().cpu(), restored)
        print(f"SELF-TEST PASSED ({model_type.__name__}, device={device}, weight_bytes={size})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    subcommands = parser.add_subparsers(dest="command")
    for mode, epochs in (("rollout", 20), ("critic", 25)):
        training = subcommands.add_parser(f"train-{mode}")
        training.add_argument("--train", type=Path, required=True)
        training.add_argument("--val", type=Path, required=True)
        training.add_argument("--out", type=Path, required=True)
        training.add_argument("--epochs", type=int, default=epochs)
        training.add_argument("--batch-size", type=int, default=1024)
        training.add_argument("--lr", type=float, default=2e-3)
        training.add_argument("--seed", type=int, default=42)
        training.add_argument("--device")
        if mode == "rollout":
            training.add_argument("--soft-weight", type=float, default=0.5)
            training.add_argument("--temp", type=float, default=0.02)
        parity = subcommands.add_parser(f"parity-{mode}")
        parity.add_argument("weights", type=Path)
        parity.add_argument("dataset", type=Path)

    args = parser.parse_args()
    if args.self_test:
        if args.command:
            parser.error("--self-test takes no subcommand")
        self_test()
    elif args.command is None:
        parser.error("choose a subcommand or --self-test")
    elif args.command.startswith("parity-"):
        model_type = FastRolloutNet if args.command == "parity-rollout" else PerfectCriticNet
        parity_dump(args.weights, args.dataset, model_type)
    else:
        if args.epochs < 1 or args.batch_size < 1 or not (math.isfinite(args.lr) and args.lr > 0):
            parser.error("--epochs and --batch-size must be positive, and --lr must be positive and finite")
        if args.command == "train-rollout":
            if not (math.isfinite(args.soft_weight) and args.soft_weight >= 0
                    and math.isfinite(args.temp) and args.temp > 0):
                parser.error("--soft-weight must be nonnegative and finite, and --temp must be positive and finite")
            train(args, FastRolloutNet, partial(rollout_stats, soft_weight=args.soft_weight, temp=args.temp))
        else:
            train(args, PerfectCriticNet, critic_stats)


if __name__ == "__main__":
    main()
