"""
Constrained reactive ceiling for the Stage-B 6-knob φ resolver.

Unlike reactive_ceiling.py, this script forces the policy to emit exactly six
knobs and select cards with argmax_c dot(knobs, phi(c, state)), matching the WANN
production resolver. It separates three possible bottlenecks:

1. Per-state φ representability: can any 6-knob vector make a teacher-best card
   top-ranked for this state?
2. Reactive knob learnability: can a high-capacity supervised model predict useful
   knobs from the WANN's 35 belief features?
3. Belief feature sufficiency: does adding exact public/ego context (hand/trick
   one-hots) improve the constrained knob model?

Usage:
  python3 code/scripts/reactive_knob_ceiling.py code/expert_states_v8.npz
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import linprog, lsq_linear
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor

import reactive_ceiling as rc


@dataclass
class StateData:
    sid: int
    belief: np.ndarray
    ctx_features: np.ndarray
    phi: np.ndarray
    legal: list[int]
    best_local: np.ndarray
    evs: np.ndarray
    is_lead: bool


def onehot(idx: int, size: int) -> np.ndarray:
    x = np.zeros(size, dtype=np.float64)
    if 0 <= idx < size:
        x[idx] = 1.0
    return x


def context_features(trump: int, hand: int, trick: np.ndarray, tlen: int) -> np.ndarray:
    hand_bits = np.zeros(40, dtype=np.float64)
    h = hand
    while h:
        bit = h & -h
        hand_bits[bit.bit_length() - 1] = 1.0
        h &= h - 1

    trick_bits = []
    for i in range(4):
        c = int(trick[i]) if i < tlen else 40
        trick_bits.append(onehot(c, 41))

    return np.concatenate([onehot(trump, 4), onehot(tlen, 4), hand_bits, *trick_bits])


def load_states(z: np.lib.npyio.NpzFile, state_ids: np.ndarray) -> list[StateData]:
    states = z["states"].astype(np.float64)
    best_cards = z["best_cards"]
    card_evs = z["card_evs"].astype(np.float64)
    trump = z["ctx_trump"]
    hand = z["ctx_hand"]
    trick = z["ctx_trick"]
    tlen = z["ctx_trick_len"]

    out: list[StateData] = []
    for sid0 in state_ids:
        sid = int(sid0)
        h = int(hand[sid])
        tr = int(trump[sid])
        tk = trick[sid]
        tl = int(tlen[sid])
        legal = rc.legal_cards(h, tk, tl)
        phi = np.vstack([rc.compute_phi(c, tr, h, tk, tl) for c in legal])
        best_mask = int(best_cards[sid])
        best_local = np.array([((best_mask >> c) & 1) == 1 for c in legal], dtype=bool)
        evs = np.array([card_evs[sid, c] for c in legal], dtype=np.float64)
        out.append(
            StateData(
                sid=sid,
                belief=states[sid],
                ctx_features=context_features(tr, h, tk, tl),
                phi=phi,
                legal=legal,
                best_local=best_local,
                evs=evs,
                is_lead=abs(float(states[sid, rc.AMI_LEADING]) - 1.0) < 1e-9,
            )
        )
    return out


def hit_and_regret(s: StateData, knobs: np.ndarray) -> tuple[bool, float, float, int]:
    scores = s.phi @ knobs
    max_score = float(np.max(scores))
    tied = np.flatnonzero(np.abs(scores - max_score) <= 1e-9)
    # Count as hit if the resolver can choose any teacher-best card among ties.
    any_hit = bool(np.any(s.best_local[tied]))
    random_hit = float(s.best_local[tied].mean())
    chosen = int(tied[0])
    if not any_hit:
        chosen = int(np.argmax(scores))
    # Expected regret under uniform random tie-breaking.
    regret = float(np.nanmax(s.evs) - np.nanmean(s.evs[tied]))
    return any_hit, random_hit, regret, s.legal[chosen]


def max_margin_knobs(s: StateData) -> tuple[np.ndarray, float]:
    """Find knobs maximizing the margin for any teacher-best card."""
    if len(s.legal) <= 1:
        return np.zeros(6, dtype=np.float64), 10.0

    best_w = np.zeros(6, dtype=np.float64)
    best_t = -10.0
    bounds = [(-1.0, 1.0)] * 6 + [(-10.0, 10.0)]
    c = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float64)

    for b in np.flatnonzero(s.best_local):
        rows = []
        for j in range(len(s.legal)):
            if j == b:
                continue
            diff = s.phi[b] - s.phi[j]
            # diff · w >= t  ->  -diff · w + t <= 0
            rows.append(np.concatenate([-diff, [1.0]]))
        if not rows:
            return np.zeros(6, dtype=np.float64), 10.0
        res = linprog(
            c,
            A_ub=np.vstack(rows),
            b_ub=np.zeros(len(rows)),
            bounds=bounds,
            method="highs",
        )
        if res.success and float(res.x[6]) > best_t:
            best_t = float(res.x[6])
            best_w = np.asarray(res.x[:6], dtype=np.float64)
    return best_w, best_t


def ev_lsq_knobs(s: StateData) -> np.ndarray:
    ev = s.evs.copy()
    finite = np.isfinite(ev)
    if finite.sum() <= 1:
        return np.zeros(6, dtype=np.float64)
    y = ev[finite]
    y = (y - y.mean()) / (y.std() + 1e-9)
    y = np.clip(y, -1.0, 1.0)
    res = lsq_linear(s.phi[finite], y, bounds=(-1.0, 1.0), max_iter=100)
    if res.success:
        return np.asarray(res.x, dtype=np.float64)
    return np.zeros(6, dtype=np.float64)


def metrics(states: list[StateData], knobs: np.ndarray) -> dict[str, float]:
    hits = []
    random_hits = []
    regrets = []
    lead_mask = []
    for s, w in zip(states, knobs):
        hit, random_hit, regret, _ = hit_and_regret(s, w)
        hits.append(hit)
        random_hits.append(random_hit)
        regrets.append(regret)
        lead_mask.append(s.is_lead)
    h = np.asarray(hits, dtype=bool)
    rh = np.asarray(random_hits, dtype=np.float64)
    r = np.asarray(regrets, dtype=np.float64)
    lm = np.asarray(lead_mask, dtype=bool)
    return {
        "any_hit": float(h.mean()),
        "hit": float(rh.mean()),
        "lead_hit": float(rh[lm].mean()) if lm.any() else float("nan"),
        "follow_hit": float(rh[~lm].mean()) if (~lm).any() else float("nan"),
        "regret": float(r.mean()),
        "lead_regret": float(r[lm].mean()) if lm.any() else float("nan"),
        "follow_regret": float(r[~lm].mean()) if (~lm).any() else float("nan"),
        "miss_regret": float(r[~h].mean()) if (~h).any() else 0.0,
    }


def train_knob_model(kind: str, X: np.ndarray, y: np.ndarray, seed: int):
    models = []
    for k in range(6):
        if kind == "hgb":
            model = HistGradientBoostingRegressor(
                max_iter=350,
                learning_rate=0.04,
                max_leaf_nodes=31,
                l2_regularization=0.02,
                random_state=seed + k,
            )
        elif kind == "rf":
            model = RandomForestRegressor(
                n_estimators=500,
                max_depth=16,
                min_samples_leaf=3,
                n_jobs=-1,
                random_state=seed + k,
            )
        else:
            raise ValueError(kind)
        model.fit(X, y[:, k])
        models.append(model)
    return models


def predict_knobs(models, X: np.ndarray) -> np.ndarray:
    pred = np.column_stack([m.predict(X) for m in models])
    return np.clip(pred, -1.0, 1.0)


def quantize_threshold_knobs(knobs: np.ndarray) -> np.ndarray:
    """THRESHOLD outputs averaged over six sweep weights yield 7 signed levels."""
    levels = np.linspace(-1.0, 1.0, 7, dtype=np.float64)
    idx = np.abs(knobs[..., None] - levels).argmin(axis=-1)
    return levels[idx]


def feature_matrix(states: list[StateData], mode: str) -> np.ndarray:
    if mode == "belief":
        return np.vstack([s.belief for s in states])
    if mode == "belief_ctx":
        return np.vstack([np.concatenate([s.belief, s.ctx_features]) for s in states])
    raise ValueError(mode)


def print_metrics(label: str, m: dict[str, float]) -> None:
    print(
        f"{label:<28} hit={m['hit']:.4f} any={m['any_hit']:.4f} lead={m['lead_hit']:.4f} follow={m['follow_hit']:.4f} "
        f"regret={m['regret']:.4f} miss_regret={m['miss_regret']:.4f} "
        f"lead_regret={m['lead_regret']:.4f} follow_regret={m['follow_regret']:.4f}"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", type=Path)
    ap.add_argument("--sample-states", type=int, default=15000)
    ap.add_argument(
        "--first-per-split",
        type=int,
        default=0,
        help="Use the first N Lead and first N Follow states, with Rust's 10%% holdout split",
    )
    ap.add_argument("--seed", type=int, default=20260626)
    ap.add_argument("--model", choices=["hgb", "rf"], default="hgb")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    z = np.load(args.dataset)
    version = int(np.asarray(z["version"]).ravel()[0])
    if version != 4:
        raise SystemExit(f"{args.dataset} is dataset version {version}; expected v4")

    if args.first_per_split > 0:
        states_arr = z["states"].astype(np.float64)
        is_lead = np.abs(states_arr[:, rc.AMI_LEADING] - 1.0) < 1e-9
        train_parts = []
        test_parts = []
        for role_ids in [np.flatnonzero(is_lead), np.flatnonzero(~is_lead)]:
            role_ids = role_ids[: args.first_per_split]
            n_val = int(np.ceil(len(role_ids) * 0.10))
            test_parts.append(role_ids[:n_val])
            train_parts.append(role_ids[n_val:])
        train_ids = np.concatenate(train_parts)
        test_ids = np.concatenate(test_parts)
    else:
        ids = np.arange(len(z["best_cards"]))
        if args.sample_states and args.sample_states < len(ids):
            ids = rng.choice(ids, size=args.sample_states, replace=False)
        rng.shuffle(ids)
        split = int(len(ids) * 0.8)
        train_ids, test_ids = ids[:split], ids[split:]
    train = load_states(z, train_ids)
    test = load_states(z, test_ids)

    print("\n========== CONSTRAINED REACTIVE 6-KNOB CEILING ==========")
    print(f"dataset       : {args.dataset}")
    print(f"states        : train={len(train)} test={len(test)}")
    print(f"model         : {args.model}")

    print("\nComputing per-state oracle knobs...")
    train_margin = np.vstack([max_margin_knobs(s)[0] for s in train])
    test_margin_pairs = [max_margin_knobs(s) for s in test]
    test_margin = np.vstack([p[0] for p in test_margin_pairs])
    test_margins = np.array([p[1] for p in test_margin_pairs], dtype=np.float64)
    train_lsq = np.vstack([ev_lsq_knobs(s) for s in train])
    test_lsq = np.vstack([ev_lsq_knobs(s) for s in test])

    print_metrics("per-state max-margin train", metrics(train, train_margin))
    print_metrics("per-state max-margin test", metrics(test, test_margin))
    print(
        f"{'margin feasible':<28} frac={(test_margins >= -1e-8).mean():.4f} median_margin={np.median(test_margins):.4f}"
    )
    print_metrics("per-state EV-lsq train", metrics(train, train_lsq))
    print_metrics("per-state EV-lsq test", metrics(test, test_lsq))
    print_metrics(
        "mean margin knobs",
        metrics(
            test, np.repeat(train_margin.mean(axis=0, keepdims=True), len(test), axis=0)
        ),
    )
    print_metrics(
        "mean EV-lsq knobs",
        metrics(
            test, np.repeat(train_lsq.mean(axis=0, keepdims=True), len(test), axis=0)
        ),
    )

    for target_name, ytr in [("margin", train_margin), ("ev_lsq", train_lsq)]:
        for input_mode in ["belief", "belief_ctx"]:
            Xtr = feature_matrix(train, input_mode)
            Xte = feature_matrix(test, input_mode)
            models = train_knob_model(args.model, Xtr, ytr, args.seed)
            pred_train = predict_knobs(models, Xtr)
            pred = predict_knobs(models, Xte)
            print_metrics(
                f"{args.model} {input_mode}->{target_name} train",
                metrics(train, pred_train),
            )
            print_metrics(
                f"{args.model} {input_mode}->{target_name}", metrics(test, pred)
            )
            print_metrics(
                f"{args.model} {input_mode}->{target_name} train q7",
                metrics(train, quantize_threshold_knobs(pred_train)),
            )
            print_metrics(
                f"{args.model} {input_mode}->{target_name} q7",
                metrics(test, quantize_threshold_knobs(pred)),
            )

    print("========================================================\n")


if __name__ == "__main__":
    main()
