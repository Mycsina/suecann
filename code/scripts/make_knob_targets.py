"""Create a derived v3 dataset with HGB-generated `target_knobs.npy`.

The targets are constrained to the same 6-knob resolver used by the WANN. By
default this trains HGB regressors from the 35 belief features to per-state
EV-lsq oracle knobs, then quantizes to the seven THRESHOLD-output levels.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import reactive_knob_ceiling as rkc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("input", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--seed", type=int, default=20260626)
    ap.add_argument("--model", choices=["hgb", "rf"], default="hgb")
    ap.add_argument("--input-mode", choices=["belief", "belief_ctx"], default="belief")
    ap.add_argument("--target", choices=["ev_lsq", "margin"], default="ev_lsq")
    ap.add_argument("--no-quantize", action="store_true")
    args = ap.parse_args()

    z = np.load(args.input)
    version = int(np.asarray(z["version"]).ravel()[0])
    if version != 4:
        raise SystemExit(f"{args.input} is dataset version {version}; expected v4")

    ids = np.arange(len(z["best_cards"]))
    states = rkc.load_states(z, ids)
    X = rkc.feature_matrix(states, args.input_mode)
    if args.target == "ev_lsq":
        oracle = np.vstack([rkc.ev_lsq_knobs(s) for s in states])
    else:
        oracle = np.vstack([rkc.max_margin_knobs(s)[0] for s in states])

    models = rkc.train_knob_model(args.model, X, oracle, args.seed)
    targets = rkc.predict_knobs(models, X).astype(np.float32)
    if not args.no_quantize:
        targets = rkc.quantize_threshold_knobs(targets).astype(np.float32)

    data = {name: z[name] for name in z.files if name != "target_knobs"}
    data["target_knobs"] = targets
    np.savez(args.output, **data)

    metrics = rkc.metrics(states, targets.astype(np.float64))
    print(f"wrote {args.output}")
    print(
        f"target source: {args.model} {args.input_mode}->{args.target} quantized={not args.no_quantize}"
    )
    rkc.print_metrics("target policy", metrics)


if __name__ == "__main__":
    main()
