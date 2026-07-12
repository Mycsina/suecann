"""
Reactive no-search ceiling probe for Stage-B Sueca WANN datasets.

This does NOT call PIMC/search at decision time. It asks: given the same public
belief vector and visible PhiCtx used by the WANN resolver, how well can a high
capacity supervised learner pick one of the rollout-teacher best cards?

Rows are legal cards. Evaluation is state-level: for each state, score every
legal card and choose argmax. A hit means the chosen card is in best_cards.

Usage:
  python3 code/scripts/reactive_ceiling.py code/expert_states_v8.npz \
    --sample-states 15000 --hard-out /tmp/hard_states.csv
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import roc_auc_score


POINTS = np.array([0, 0, 0, 0, 0, 2, 3, 4, 10, 11], dtype=np.float64)
INPUT_COUNT = 35
AMI_LEADING = 5


def card_beats(c: int, best: int, trump: int, led: int) -> bool:
    cs, cr = divmod(c, 10)
    bs, br = divmod(best, 10)
    ct, bt = cs == trump, bs == trump
    if ct and not bt:
        return True
    if (not ct) and bt:
        return False
    if ct and bt:
        return cr > br
    if cs == led and bs == led:
        return cr > br
    if cs == led:
        return True
    return False


def would_beat(c: int, trump: int, trick: np.ndarray, tlen: int) -> bool:
    if tlen == 0:
        return True
    led = int(trick[0]) // 10
    best = int(trick[0])
    for i in range(1, tlen):
        tc = int(trick[i])
        if card_beats(tc, best, trump, led):
            best = tc
    return card_beats(c, best, trump, led)


def legal_cards(hand: int, trick: np.ndarray, tlen: int) -> list[int]:
    legal = hand
    if tlen > 0:
        led = int(trick[0]) // 10
        suited = hand & (0x3FF << (led * 10))
        if suited:
            legal = suited
    out: list[int] = []
    while legal:
        bit = legal & -legal
        out.append(bit.bit_length() - 1)
        legal &= legal - 1
    return out


def compute_phi(
    c: int, trump: int, hand: int, trick: np.ndarray, tlen: int
) -> np.ndarray:
    suit, rank = divmod(c, 10)
    win = would_beat(c, trump, trick, tlen)
    suit_count = int((hand & (0x3FF << (suit * 10))).bit_count())
    trick_points = float(sum(POINTS[int(trick[i]) % 10] for i in range(tlen)))
    return np.array(
        [
            rank / 9.0,
            POINTS[rank] / 11.0,
            1.0 if suit == trump else 0.0,
            1.0 if win else 0.0,
            (trick_points / 30.0) if win else 0.0,
            1.0 if suit_count == 1 else 0.0,
        ],
        dtype=np.float64,
    )


@dataclass
class StateRows:
    state_id: int
    row_start: int
    row_end: int
    legal: list[int]
    best_mask_local: np.ndarray
    evs_local: np.ndarray
    is_lead: bool


def build_rows(z: np.lib.npyio.NpzFile, state_ids: np.ndarray, feature_mode: str):
    states = z["states"].astype(np.float64)
    best_cards = z["best_cards"]
    card_evs = z["card_evs"]
    trump = z["ctx_trump"]
    hand = z["ctx_hand"]
    trick = z["ctx_trick"]
    tlen = z["ctx_trick_len"]

    X: list[np.ndarray] = []
    y: list[int] = []
    meta: list[StateRows] = []

    for sid in state_ids:
        sid_i = int(sid)
        h = int(hand[sid_i])
        tr = int(trump[sid_i])
        tk = trick[sid_i]
        tl = int(tlen[sid_i])
        legal = legal_cards(h, tk, tl)
        mask = int(best_cards[sid_i])
        start = len(X)
        local_best = []
        local_evs = []
        for c in legal:
            phi = compute_phi(c, tr, h, tk, tl)
            bel = states[sid_i]
            card_onehot = np.zeros(40, dtype=np.float64)
            card_onehot[c] = 1.0
            if feature_mode == "phi":
                feat = phi
            elif feature_mode == "belief_phi":
                feat = np.concatenate([bel, phi])
            elif feature_mode == "belief_phi_card":
                feat = np.concatenate([bel, phi, card_onehot])
            else:
                raise ValueError(f"unknown feature_mode: {feature_mode}")
            is_best = (mask >> c) & 1 == 1
            X.append(feat)
            y.append(int(is_best))
            local_best.append(is_best)
            local_evs.append(float(card_evs[sid_i, c]))
        meta.append(
            StateRows(
                state_id=sid_i,
                row_start=start,
                row_end=len(X),
                legal=legal,
                best_mask_local=np.array(local_best, dtype=bool),
                evs_local=np.array(local_evs, dtype=np.float64),
                is_lead=abs(float(states[sid_i, AMI_LEADING]) - 1.0) < 1e-9,
            )
        )
    return np.asarray(X, dtype=np.float64), np.asarray(y, dtype=np.int8), meta


def eval_state_argmax(model, X: np.ndarray, meta: list[StateRows]):
    proba = model.predict_proba(X)[:, 1]
    hits = []
    regrets = []
    rows = []
    for m in meta:
        scores = proba[m.row_start : m.row_end]
        chosen_local = int(np.argmax(scores))
        hit = bool(m.best_mask_local[chosen_local])
        best_ev = float(np.nanmax(m.evs_local))
        chosen_ev = float(m.evs_local[chosen_local])
        regret = best_ev - chosen_ev
        hits.append(hit)
        regrets.append(regret)
        order = np.argsort(scores)[::-1]
        margin = float(scores[order[0]] - scores[order[1]]) if len(order) > 1 else 1.0
        rows.append(
            {
                "state_id": m.state_id,
                "is_lead": int(m.is_lead),
                "legal_count": len(m.legal),
                "best_count": int(m.best_mask_local.sum()),
                "chosen_card": m.legal[chosen_local],
                "hit": int(hit),
                "chosen_ev": chosen_ev,
                "best_ev": best_ev,
                "regret": regret,
                "top_prob": float(scores[order[0]]),
                "margin": margin,
                "best_cards_local": " ".join(
                    str(m.legal[i]) for i, b in enumerate(m.best_mask_local) if b
                ),
            }
        )
    hits_arr = np.asarray(hits, dtype=bool)
    regrets_arr = np.asarray(regrets, dtype=np.float64)
    lead_mask = np.asarray([m.is_lead for m in meta], dtype=bool)
    return {
        "overall": float(hits_arr.mean()),
        "lead": float(hits_arr[lead_mask].mean()) if lead_mask.any() else float("nan"),
        "follow": float(hits_arr[~lead_mask].mean())
        if (~lead_mask).any()
        else float("nan"),
        "mean_regret": float(regrets_arr.mean()),
        "lead_regret": float(regrets_arr[lead_mask].mean())
        if lead_mask.any()
        else float("nan"),
        "follow_regret": float(regrets_arr[~lead_mask].mean())
        if (~lead_mask).any()
        else float("nan"),
        "miss_regret": float(regrets_arr[~hits_arr].mean())
        if (~hits_arr).any()
        else 0.0,
        "p95_regret": float(np.quantile(regrets_arr, 0.95)),
        "rows": rows,
    }


def make_model(kind: str, seed: int):
    if kind == "hgb":
        return HistGradientBoostingClassifier(
            max_iter=400,
            learning_rate=0.04,
            max_leaf_nodes=31,
            l2_regularization=0.02,
            random_state=seed,
        )
    if kind == "rf":
        return RandomForestClassifier(
            n_estimators=500,
            max_depth=14,
            min_samples_leaf=3,
            n_jobs=-1,
            class_weight="balanced_subsample",
            random_state=seed,
        )
    raise ValueError(kind)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", type=Path)
    ap.add_argument("--sample-states", type=int, default=15000)
    ap.add_argument("--seed", type=int, default=20260625)
    ap.add_argument("--model", choices=["hgb", "rf"], default="hgb")
    ap.add_argument(
        "--feature-mode",
        choices=["phi", "belief_phi", "belief_phi_card"],
        default="belief_phi",
    )
    ap.add_argument("--hard-out", type=Path, default=None)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    z = np.load(args.dataset)
    version = int(np.asarray(z["version"]).ravel()[0])
    if version != 4:
        raise SystemExit(
            f"{args.dataset} is dataset version {version}; regenerate as v4 for augmented-feature diagnostics"
        )
    for required in ("card_evs", "card_stderr"):
        if required not in z.files:
            raise SystemExit(f"{args.dataset} is missing {required}; regenerate as v3")
    n = len(z["best_cards"])
    all_ids = np.arange(n)
    if args.sample_states and args.sample_states < n:
        all_ids = rng.choice(all_ids, size=args.sample_states, replace=False)
    rng.shuffle(all_ids)
    split = int(len(all_ids) * 0.8)
    train_ids, test_ids = all_ids[:split], all_ids[split:]

    Xtr, ytr, _ = build_rows(z, train_ids, args.feature_mode)
    Xte, yte, meta_te = build_rows(z, test_ids, args.feature_mode)

    model = make_model(args.model, args.seed)
    # Best-card rows are rare; use inverse-frequency sample weights for HGB.
    pos = max(int(ytr.sum()), 1)
    neg = max(len(ytr) - pos, 1)
    w = np.where(ytr == 1, len(ytr) / (2 * pos), len(ytr) / (2 * neg))
    model.fit(Xtr, ytr, sample_weight=w)

    pred = model.predict_proba(Xte)[:, 1]
    try:
        auc = roc_auc_score(yte, pred)
    except ValueError:
        auc = float("nan")
    res = eval_state_argmax(model, Xte, meta_te)

    print("\n========== REACTIVE NO-SEARCH CEILING ==========")
    print(f"dataset       : {args.dataset}")
    print(f"states        : train={len(train_ids)} test={len(test_ids)}")
    print(f"rows          : train={len(Xtr)} test={len(Xte)}")
    print(f"model/features: {args.model} / {args.feature_mode}")
    print(f"row AUC       : {auc:.4f}")
    print(
        f"state hit     : overall={res['overall']:.4f} lead={res['lead']:.4f} follow={res['follow']:.4f}"
    )
    print(
        "EV regret     : "
        f"mean={res['mean_regret']:.4f} miss={res['miss_regret']:.4f} "
        f"p95={res['p95_regret']:.4f} lead={res['lead_regret']:.4f} follow={res['follow_regret']:.4f}"
    )
    print("================================================\n")

    if args.hard_out:
        misses = [r for r in res["rows"] if r["hit"] == 0]
        misses.sort(key=lambda r: (-r["regret"], -r["top_prob"], -r["legal_count"]))
        with args.hard_out.open("w", newline="") as f:
            writer = csv.DictWriter(
                f, fieldnames=list(misses[0].keys()) if misses else []
            )
            if misses:
                writer.writeheader()
                writer.writerows(misses)
        print(f"wrote hard-state misses: {args.hard_out} ({len(misses)} rows)")


if __name__ == "__main__":
    main()
