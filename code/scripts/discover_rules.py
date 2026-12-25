"""Discover compact Sueca rules and evaluate them on held-out deals."""

import argparse
import json
import math
import tempfile
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits


SEED = 42
MIN_LEAF = 200
SPLITS = ("train", "val", "test")
FILES = ("leading", "feeding", "trump_vs_discard", "following", "objectives")
BUDGETS = (0, 2, 4, 6, 8, 12, 16, 24, 32)
OBJECTIVES = ("phase_aligned", "pure_win")
METRICS = ("pts", "win_pp", "mp")

# Only pre-decision state features belong here. The CSVs also contain rollout
# outcomes and objective choices, which are labels even when stored as numbers.
COMMON_FEATURES = (
    "trick_number", "trick_pos", "trick_points", "own_score", "opp_score",
    "score_diff", "own_trumps", "out_trumps", "has_trump_ace",
)
FEATURES = {
    "leading": (
        "ace_opp_known_void", "ace_suit_unseen", "trump_majority",
        "seven_is_boss", "seven_has_ace_guard",
    ),
    "feeding": (
        "partner_win_boss", "partner_win_trump", "fourth_opp_known_void_led",
        "high_feed_is_ace", "high_feed_is_seven",
    ),
    "trump_vs_discard": ("own_trump_is_last", "winning_card_is_trump"),
    "following": (
        "current_winner_is_boss", "win_card_pts", "win_card_is_seven",
        "win_card_is_ace", "later_opp_known_void_suit",
    ),
}


@dataclass(frozen=True)
class Contrast:
    source: str
    prefix: str | None
    action_a: str
    action_b: str
    situation: str | None = None


CONTRASTS = {
    "leading_ace": Contrast("leading", "d_ace_vs_other", "lead an Ace", "lead a non-Ace"),
    "leading_trump": Contrast("leading", "d_trump_vs_nt", "lead trump", "lead non-trump"),
    "feeding_high": Contrast("feeding", "d_high_vs_low", "feed high", "feed low"),
    "trump_vs_discard": Contrast("trump_vs_discard", "d_trump_vs_disc", "trump", "discard"),
    "following_overtake": Contrast("following", None, "overtake partner", "duck", "overtake_partner"),
    "following_beat_opp": Contrast("following", None, "beat opponent", "duck", "beat_opponent"),
}


def read_and_split(directory):
    frames = {name: pd.read_csv(directory / f"{name}.csv", dtype={"deal_id": "int64"}) for name in FILES}
    ids = np.unique(np.concatenate([frame["deal_id"].to_numpy() for frame in frames.values()]))
    if len(ids) < 5:
        raise ValueError("At least five unique deal IDs are required for a 60/20/20 split")
    shuffled = np.random.default_rng(SEED).permutation(ids)
    chunks = np.split(shuffled, [3 * len(ids) // 5, 4 * len(ids) // 5])
    deal_sets = dict(zip(SPLITS, map(set, chunks), strict=True))
    partition = {
        split: {name: frame.loc[frame["deal_id"].isin(deals)] for name, frame in frames.items()}
        for split, deals in deal_sets.items()
    }
    observed = {
        split: set().union(*(set(frame["deal_id"]) for frame in tables.values()))
        for split, tables in partition.items()
    }
    assert observed == deal_sets
    assert all(not observed[a] & observed[b] for a, b in combinations(SPLITS, 2))
    return partition, {split: len(deals) for split, deals in observed.items()}


def delta_columns(prefix):
    return [f"{prefix}_{suffix}" for suffix in ("pts", "win", "mp")]


def following_prefix(train, situation):
    candidates = [
        name[:-4] for name in train
        if name.startswith(("d_", "delta_")) and name.endswith("_pts")
        and all(column in train for column in delta_columns(name[:-4]))
    ]
    if len(candidates) == 1:
        return candidates[0]
    same_action = [prefix for prefix in candidates if situation.split("_")[0] in prefix.split("_")]
    if len(same_action) == 1:
        return same_action[0]
    train = train.loc[train["situation"].eq(situation)]
    active = [
        prefix for prefix in candidates
        if np.isfinite(train[delta_columns(prefix)].to_numpy(dtype=float)).all(axis=1).any()
    ]
    if len(active) == 1:
        return active[0]
    raise ValueError(f"following.csv: expected one delta triplet for {situation}; found {active or candidates}")


def applicable(frame, prefix):
    raw = frame[delta_columns(prefix)].to_numpy(dtype=float)
    keep = np.isfinite(raw).all(axis=1)
    deltas = raw[keep]
    deltas[:, 1] *= 100
    return frame.loc[keep], deltas


def contrast_data(partition, contrast):
    frames = [partition[split][contrast.source] for split in SPLITS]
    prefix = contrast.prefix or following_prefix(frames[0], contrast.situation)
    if contrast.situation:
        frames = [frame.loc[frame["situation"].eq(contrast.situation)] for frame in frames]
    return {split: applicable(frame, prefix) for split, frame in zip(SPLITS, frames, strict=True)}


def clustered_stats(deal_ids, values, names):
    n = len(values)
    clusters, index = np.unique(deal_ids, return_inverse=True)
    g = len(clusters)
    means = values.mean(axis=0) if n else [None] * len(names)
    metrics = {}
    for name, mean, column in zip(names, means, values.T, strict=True):
        ci = None
        if g > 1:
            residual_sums = np.bincount(index, weights=column - mean)
            margin = 1.96 * math.sqrt(g / (g - 1) * (residual_sums @ residual_sums)) / n
            ci = [float(mean - margin), float(mean + margin)]
        metrics[name] = {"mean": float(mean) if n else None, "ci95": ci}
    return {"n": n, "deals": g, "metrics": metrics}


def summarize_groups(frame, values, names, groups):
    return {
        label: clustered_stats(frame["deal_id"].to_numpy()[mask], values[mask], names)
        for label, mask in {"Overall": np.ones(len(frame), dtype=bool), **groups}.items()
    }


def bins(series, label, ranges):
    return {
        f"{label} {name}": series.ge(low) & series.le(high)
        for name, low, high in ranges
    }


def levels(series, label, values):
    return {f"{label} {value}": series.eq(value) for value in values}


TRICKS = (("0", 0, 0), ("1–2", 1, 2), ("3–4", 3, 4), ("5–8", 5, 8))
TRICK_POINTS = (("0", 0, 0), ("2–4", 2, 4), ("≥10", 10, math.inf))


def wisdom_analysis(test, contrasts):
    result = {}

    def record(key, title, data, groups):
        frame, deltas = data
        values = np.column_stack((deltas, deltas[:, 1] > 0))
        result[key] = {
            "title": title,
            "groups": summarize_groups(frame, values, (*METRICS, "fraction_win_helps"), groups),
        }

    def trick_groups(frame):
        return bins(frame.trick_number, "Trick", TRICKS)

    ace = contrasts["leading_ace"]["test"]
    f = ace[0]
    record("W1", "Cash an Ace on lead", ace, {
        **trick_groups(f),
        **levels(f.ace_opp_known_void, "Opponent known void", (0, 1)),
        **bins(f.ace_suit_unseen, "Unseen cards in Ace suit",
               (("≤3", 0, 3), ("4–6", 4, 6), ("≥7", 7, math.inf))),
    })

    trump_lead = contrasts["leading_trump"]["test"]
    f = trump_lead[0]
    record("W2", "Lead trumps when holding trump majority", trump_lead, {
        **levels(f.own_trumps, "Own trumps", (1, 2, 3)),
        "Own trumps 4+": f.own_trumps.ge(4),
        **levels(f.trump_majority, "Trump majority", (0, 1)),
        **levels(f.has_trump_ace, "Has trump Ace", (0, 1)),
        **trick_groups(f),
    })

    seven = applicable(test["leading"], "d_seven_vs_other")
    f = seven[0]
    record("W3", "Lead a Seven (bisca)", seven, {
        "Boss Seven": f.seven_is_boss.eq(1),
        "Guarded Seven": f.seven_has_ace_guard.eq(1),
        "Naked unguarded Seven": f.seven_is_boss.eq(0) & f.seven_has_ace_guard.eq(0),
    })

    singleton = applicable(test["leading"], "d_singlow_vs_nonsinglow")
    f = singleton[0]
    record("W4", "Create a void with a singleton low lead", singleton, {
        **bins(f.own_trumps, "Own trumps", (("0", 0, 0), ("1–2", 1, 2), ("3+", 3, math.inf))),
        **trick_groups(f),
    })

    partner_void = applicable(test["leading"], "d_pvoid_vs_other")
    f = partner_void[0]
    record("W5", "Lead into partner's known void", partner_void, {
        "No outstanding trumps": f.out_trumps.eq(0),
        "Outstanding trumps": f.out_trumps.gt(0),
        **trick_groups(f),
    })

    feeding = contrasts["feeding_high"]["test"]
    f = feeding[0]
    third = f.trick_pos.eq(2)
    third_seat = {
        **levels(f.partner_win_boss, "Partner winning with boss card", (0, 1)),
        **levels(f.partner_win_trump, "Partner winning with trump", (0, 1)),
        **levels(f.fourth_opp_known_void_led, "Fourth-seat opponent known void", (0, 1)),
        "Feed Ace": f.high_feed_is_ace.eq(1),
        "Feed Seven": f.high_feed_is_seven.eq(1),
        "Feed K/J/Q": f.high_feed_is_ace.eq(0) & f.high_feed_is_seven.eq(0),
    }
    record("W6", "Feed partner your highest-value card", feeding, {
        "Fourth seat": f.trick_pos.eq(3),
        "Third seat": third,
        **{f"Third seat / {name}": third & mask for name, mask in third_seat.items()},
    })

    trump_discard = contrasts["trump_vs_discard"]["test"]
    f = trump_discard[0]
    record("W7", "Trump versus discard and preserve the last trump", trump_discard, {
        **levels(f.trick_pos, "Trick position", (1, 2, 3)),
        **bins(f.trick_points, "Trick points", TRICK_POINTS),
        **levels(f.own_trump_is_last, "Own trump is last", (0, 1)),
        "Ruffing": f.winning_card_is_trump.eq(0),
        "Overtrumping": f.winning_card_is_trump.eq(1),
        "Rule 17 / last trump, trick points <5, trick number <6":
            f.own_trump_is_last.eq(1) & f.trick_points.lt(5) & f.trick_number.lt(6),
    })

    overtake = contrasts["following_overtake"]["test"]
    f = overtake[0]
    record("W8", "Overtake partner versus duck", overtake, {
        **levels(f.trick_pos, "Trick position", (2, 3)),
        **levels(f.current_winner_is_boss, "Current winner is boss", (0, 1)),
        "Win card points ≥10": f.win_card_pts.ge(10),
        "Win card points <10": f.win_card_pts.lt(10),
    })

    beat = contrasts["following_beat_opp"]["test"]
    f = beat[0]
    record("W9", "Beat winning opponent versus duck", beat, {
        **levels(f.trick_pos, "Trick position", (1, 2, 3)),
        **bins(f.trick_points, "Trick points", TRICK_POINTS),
        **levels(f.win_card_is_seven, "Win card is Seven", (0, 1)),
        **levels(f.win_card_is_ace, "Win card is Ace", (0, 1)),
        **levels(f.later_opp_known_void_suit, "Later opponent known void", (0, 1)),
    })

    f = test["objectives"]
    agreements = f[["agree_pts_win", "agree_pts_mp", "agree_win_mp"]].to_numpy(dtype=float)
    regrets = f[["regret_win_of_pts_choice", "regret_mp_of_pts_choice",
                 "regret_pts_of_win_choice"]].to_numpy(dtype=float)
    values = np.column_stack((1 - agreements, regrets))
    values[:, 3] *= 100
    keep = np.isfinite(values).all(axis=1)
    f = f.loc[keep]
    result["W10"] = {
        "title": "Objective divergence",
        "groups": summarize_groups(f, values[keep], (
            "disagree_pts_win", "disagree_pts_mp", "disagree_win_mp",
            "regret_win_of_pts_choice_pp", "regret_mp_of_pts_choice", "regret_pts_of_win_choice",
        ), {
            **levels(f.trick_number, "Trick", range(9)),
            **bins(f.score_diff, "Score difference", (
                ("<−25", -math.inf, -26), ("−25 to −11", -25, -11), ("−10 to 10", -10, 10),
                ("11 to 25", 11, 25), (">25", 26, math.inf),
            )),
        }),
    }
    return result


@dataclass
class RuleNode:
    action_a: bool
    feature: int | None = None
    threshold: float | None = None
    left: "RuleNode | None" = None
    right: "RuleNode | None" = None


class RegretTree(ClassifierMixin, BaseEstimator):
    """Greedy binary tree whose split loss is exact weighted action regret."""

    def __init__(self, max_depth, min_samples_leaf=MIN_LEAF):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf

    def fit(self, X, y, sample_weight):
        self.classes_ = np.array([False, True])
        # Each column gives the per-row cost of choosing the other class.
        costs = np.column_stack((sample_weight * ~y, sample_weight * y))
        self.root_ = self._grow(X, costs, np.arange(len(X)), self.max_depth)
        return self

    def _grow(self, X, costs, rows, depth):
        totals = costs[rows].sum(axis=0)
        node = RuleNode(action_a=bool(totals[1] > totals[0]))
        minimum = self.min_samples_leaf
        if depth == 0 or len(rows) < 2 * minimum or totals.min() == 0:
            return node

        best = (math.inf, math.inf)
        for feature in range(X.shape[1]):
            order = rows[np.argsort(X[rows, feature], kind="stable")]
            values = X[order, feature]
            cuts = np.flatnonzero(values[minimum - 1:-minimum] < values[minimum:len(rows) - minimum + 1])
            if not len(cuts):
                continue
            cuts += minimum - 1
            left = np.cumsum(costs[order], axis=0)[cuts]
            right = np.cumsum(costs[order[::-1]], axis=0)[len(rows) - 2 - cuts]
            loss = left.min(axis=1) + right.min(axis=1)

            # Prefer more homogeneous children among equal-regret splits.
            impurity = np.zeros_like(loss)
            for child in (left, right):
                weight = child.sum(axis=1)
                impurity += np.divide(child.prod(axis=1), weight, out=np.zeros_like(loss), where=weight > 0)
            tied = np.flatnonzero(loss == loss.min())
            candidate = tied[impurity[tied].argmin()]
            score = (loss[candidate], impurity[candidate])
            if score < best:
                best = score
                cut = cuts[candidate]
                lower, upper = values[cut:cut + 2]
                threshold = lower / 2 + upper / 2
                if threshold >= upper:
                    threshold = lower
                node.feature, node.threshold = feature, float(threshold)
                left_rows, right_rows = order[:cut + 1], order[cut + 1:]

        if node.feature is not None:
            node.left = self._grow(X, costs, left_rows, depth - 1)
            node.right = self._grow(X, costs, right_rows, depth - 1)
        return node

    def predict(self, X):
        prediction = np.empty(len(X), dtype=bool)

        def visit(node, rows):
            if node.feature is None:
                prediction[rows] = node.action_a
                return
            left = X[rows, node.feature] <= node.threshold
            visit(node.left, rows[left])
            visit(node.right, rows[~left])

        visit(self.root_, np.arange(len(X)))
        return prediction

    def rules(self, features, contrast):
        rules = []

        def visit(node, conditions):
            if node.feature is None:
                action = contrast.action_a if node.action_a else contrast.action_b
                rules.append(f"IF {' AND '.join(conditions) or 'always'} THEN {action}")
                return
            feature = features[node.feature]
            visit(node.left, [*conditions, f"{feature} <= {node.threshold!r}"])
            visit(node.right, [*conditions, f"{feature} > {node.threshold!r}"])

        visit(self.root_, [])
        return rules


def feature_matrices(data, source):
    candidates = [name for name in (*COMMON_FEATURES, *FEATURES[source]) if name in data["train"][0]]
    raw = {
        split: frame[candidates].to_numpy(dtype=float)
        for split, (frame, _) in data.items()
    }
    train = raw["train"]
    available = np.isfinite(train).any(axis=0)
    features = [name for name, usable in zip(candidates, available, strict=True) if usable]
    train = train[:, available]
    medians = (np.nanmedian(np.where(np.isfinite(train), train, np.nan), axis=0)
               if features else np.empty(0))
    matrices = {}
    for split, matrix in raw.items():
        matrix = matrix[:, available]
        matrices[split] = np.where(np.isfinite(matrix), matrix, medians)
    return features, dict(zip(features, medians.tolist(), strict=True)), matrices


def policy_scores(actions, target, deltas):
    return {
        name: float(np.maximum(np.where(actions, -gap, gap), 0).mean()) if len(gap) else None
        for name, gap in (("objective", target), ("pts", deltas[:, 0]), ("win_pp", deltas[:, 1]))
    }


def learn_policies(data, contrast, feature_names, matrices, objective):
    target = {}
    for split, (frame, deltas) in data.items():
        if not frame.trick_number.between(0, 8).all():
            raise ValueError(f"{contrast.source}.csv: applicable states must have trick numbers in 0..8")
        win = deltas[:, 1] / 100
        target[split] = (np.where(frame.trick_number.le(4), deltas[:, 0] / 120, win)
                         if objective == "phase_aligned" else win)

    policies = {}

    def add(name, predict, *, leaves=None, rules=None):
        scores = {
            split: policy_scores(predict(split), target[split], data[split][1])
            for split in ("val", "test")
        }
        policies[name] = {"leaves": leaves, "rules": rules, **scores}

    add("always_a", lambda split: np.ones(len(target[split]), dtype=bool), leaves=0)
    add("always_b", lambda split: np.zeros(len(target[split]), dtype=bool), leaves=0)
    add("oracle", lambda split: target[split] > 0)

    train_target = target["train"]
    if len(train_target) and feature_names:
        # Keep small jobs from spawning a full OpenMP pool on every model fit.
        with threadpool_limits(limits=1, user_api="openmp"):
            gbdt = HistGradientBoostingRegressor(random_state=SEED, early_stopping=False)
            gbdt.fit(matrices["train"], train_target)
            add("gbdt", lambda split: (gbdt.predict(matrices[split]) > 0
                                       if len(matrices[split]) else np.empty(0, dtype=bool)))

        for depth in range(1, 5):
            model = RegretTree(max_depth=depth).fit(
                matrices["train"], train_target > 0, sample_weight=np.abs(train_target),
            )
            rules = model.rules(feature_names, contrast)
            add(f"depth_{depth}", lambda split: model.predict(matrices[split]), leaves=len(rules), rules=rules)

    const_a = policies["always_a"]["test"]["objective"]
    if const_a is not None and "gbdt" in policies:
        best_const = min(const_a, policies["always_b"]["test"]["objective"])
        gain = best_const - policies["gbdt"]["test"]["objective"]
        for name, policy in policies.items():
            if name.startswith("depth_"):
                policy["gbdt_gain_captured"] = (
                    (best_const - policy["test"]["objective"]) / gain if gain > 0 else None
                )
    return policies


def pareto_frontier(dilemmas, objective):
    """Minimize pooled validation regret under each maximum leaf budget."""
    # Cost -> (validation regret sum, choices). The same validation rows
    # contribute to every allocation, so minimizing the sum minimizes the mean.
    states = {0: (0.0, ())}
    for dilemma in dilemmas.values():
        n = dilemma["rows"]["val"]
        options = {
            name: policy for name, policy in dilemma["objectives"][objective].items()
            if policy["leaves"] is not None
        }
        next_states = {}
        for used, (loss, choices) in states.items():
            for name, policy in options.items():
                cost = used + policy["leaves"]
                if cost > BUDGETS[-1]:
                    continue
                total = loss + n * (policy["val"]["objective"] or 0)
                if cost not in next_states or total < next_states[cost][0]:
                    next_states[cost] = (total, (*choices, name))
        states = next_states

    frontier = []
    counts = {split: sum(dilemma["rows"][split] for dilemma in dilemmas.values()) for split in ("val", "test")}
    for budget in BUDGETS:
        loss, used, choices = min(
            (loss, cost, choices) for cost, (loss, choices) in states.items() if cost <= budget
        )
        # Solve loss + lambda * used <= other_loss + lambda * other_cost
        # against all feasible costs, including those between reported budgets.
        penalty = None
        if counts["val"]:
            lower, upper = 0.0, math.inf
            for other_cost, (other_loss, _) in states.items():
                if other_cost == used:
                    continue
                crossing = (loss - other_loss) / (counts["val"] * (other_cost - used))
                if other_cost > used:
                    lower = max(lower, crossing)
                else:
                    upper = min(upper, crossing)
            if lower <= upper:
                penalty = {"min": lower, "max": upper if math.isfinite(upper) else None}

        allocation = dict(zip(dilemmas, choices, strict=True))
        scores = {}
        for split, n in counts.items():
            scores[split] = {
                metric: sum(
                    dilemma["rows"][split]
                    * (dilemma["objectives"][objective][allocation[name]][split][metric] or 0)
                    for name, dilemma in dilemmas.items()
                ) / n if n else None
                for metric in ("objective", "pts", "win_pp")
            }
        frontier.append({"budget": budget, "rules": used, "allocation": allocation,
                         "validation_lambda_range": penalty, **scores})
    return frontier


def analyze(directory):
    partition, counts = read_and_split(directory)
    contrasts = {name: contrast_data(partition, contrast) for name, contrast in CONTRASTS.items()}
    wisdom = wisdom_analysis(partition["test"], contrasts)
    dilemmas = {}
    for name, contrast in CONTRASTS.items():
        data = contrasts[name]
        features, medians, matrices = feature_matrices(data, contrast.source)
        dilemmas[name] = {
            "action_a": contrast.action_a,
            "action_b": contrast.action_b,
            "rows": {split: len(frame) for split, (frame, _) in data.items()},
            "features": features,
            "feature_imputation_medians": medians,
            "objectives": {
                objective: learn_policies(data, contrast, features, matrices, objective)
                for objective in OBJECTIVES
            },
        }
    return {
        "split": {"method": "seeded permutation of sorted unique deal IDs", "seed": SEED,
                  "unique_deals": counts, "deal_overlap": 0},
        "wisdom": wisdom,
        "dilemmas": dilemmas,
        "pareto": {objective: pareto_frontier(dilemmas, objective) for objective in OBJECTIVES},
    }


def number(value, digits=4):
    return "—" if value is None else f"{value:.{digits}f}"


def interval(metric, scale=1):
    if metric["mean"] is None:
        return "—"
    mean = number(scale * metric["mean"])
    ci = metric["ci95"]
    return mean if ci is None else f"{mean} [{number(scale * ci[0])}, {number(scale * ci[1])}]"


def table(headers):
    return ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]


def markdown(summary):
    counts = summary["split"]["unique_deals"]
    lines = [
        "# Sueca strategy discovery", "",
        f"Deal-disjoint split with {counts['train']:,} train, {counts['val']:,} validation, "
        f"and {counts['test']:,} test deals (seed {summary['split']['seed']}).",
        "", "## Traditional wisdom on held-out deals", "",
        "Deltas are action A minus action B. The last column for W1–W9 is the percentage "
        "of applicable states where action A strictly improves win probability. Brackets show "
        "95% normal intervals clustered by deal. An interval needs at least two deals.",
        "For W7, negative deltas favor discarding, including in the Rule 17 subgroup.",
        "The boss and guarded Seven subgroups can overlap.", "",
    ]
    for key, entry in summary["wisdom"].items():
        lines.extend([f"### {key} — {entry['title']}", ""])
        if key == "W10":
            headers = ("Pts/win disagree (%)", "Pts/MP disagree (%)", "Win/MP disagree (%)",
                       "Win regret of pts choice (pp)", "MP regret of pts choice",
                       "Pts regret of win choice")
            scales = (100, 100, 100, 1, 1, 1)
        else:
            headers = ("Δ pts", "Δ win (pp)", "Δ MP", "Win improves (%)")
            scales = (1, 1, 1, 100)
        lines.extend(table(("Subgroup", "N", "Deals", *headers)))
        for label, group in entry["groups"].items():
            values = [interval(metric, scale)
                      for metric, scale in zip(group["metrics"].values(), scales, strict=True)]
            lines.append("| " + " | ".join([label, f"{group['n']:,}", f"{group['deals']:,}", *values]) + " |")
        lines.append("")

    lines.extend([
        "## Symbolic policies on held-out deals", "",
        "The phase-aligned target is Δ pts / 120 on tricks 0–4 and Δ win probability on "
        "tricks 5–8. The pure-win target uses Δ win probability throughout. Each row is "
        "weighted by the absolute target for tree fitting. Each split minimizes the sum of "
        "its children's weighted action errors, with at least 200 training states per leaf.",
        "Objective, points, and win regret each measure loss relative to their own per-state "
        "best action. The oracle chooses the best action for the training objective. "
        "GBDT gain captured uses the better held-out constant as its reference and is "
        "undefined when GBDT does not improve on it.", "",
    ])
    for name, dilemma in summary["dilemmas"].items():
        rows = dilemma["rows"]
        lines.extend([
            f"### {name}", "",
            f"A = {dilemma['action_a']}. B = {dilemma['action_b']}. "
            f"Applicable states by split are {rows['train']:,} train, {rows['val']:,} validation, "
            f"and {rows['test']:,} test.", "",
        ])
        if dilemma["features"]:
            medians = ", ".join(f"{key} = {value!r}" for key, value in dilemma["feature_imputation_medians"].items())
            lines.extend([f"Missing feature values use these training medians. {medians}.", ""])
        for objective, policies in dilemma["objectives"].items():
            lines.extend([f"#### {objective.replace('_', ' ').capitalize()}", ""])
            lines.extend(table(("Policy", "Rules", "Objective regret", "Pts regret",
                                "Win regret (pp)", "GBDT gain captured (%)")))
            for policy_name, entry in policies.items():
                scores = entry["test"]
                gain = entry.get("gbdt_gain_captured")
                cells = [policy_name, str(entry["leaves"]) if entry["leaves"] is not None else "—",
                         number(scores["objective"], 6), number(scores["pts"]), number(scores["win_pp"]),
                         number(100 * gain, 2) if gain is not None else "—"]
                lines.append("| " + " | ".join(cells) + " |")
            lines.append("")
            for policy_name, entry in policies.items():
                if entry["rules"]:
                    lines.extend([f"**{policy_name}**", "", "```text", *entry["rules"], "```", ""])
            if "gbdt" not in policies:
                lines.extend(["Learned policies require applicable training rows and usable features.", ""])

    lines.extend([
        "## Combined handbook Pareto frontier", "",
        "A rule budget is an upper bound on the total leaves across the six dilemmas. "
        "Constants cost zero rules. Each allocation minimizes pooled validation objective regret "
        "under its budget. Ties favor fewer rules. Test scores evaluate those allocations as selected. "
        "Dilemmas with zero validation states contribute zero weight to selection. "
        "The λ column gives the nonnegative penalties per rule for which the allocation "
        "minimizes validation regret plus λ times the total rule count among all allocations "
        "of up to 32 rules. An em dash indicates no such penalty.", "",
    ])
    for objective, frontier in summary["pareto"].items():
        lines.extend([f"### {objective.replace('_', ' ').capitalize()}", ""])
        lines.extend(table(("Budget", "Rules used", "Val objective regret", "Test objective regret",
                            "Test pts regret", "Test win regret (pp)", "λ range", "Allocation")))
        for point in frontier:
            val, test = point["val"], point["test"]
            allocation = ", ".join(f"{name} = {policy}" for name, policy in point["allocation"].items())
            penalty = point["validation_lambda_range"]
            penalty_text = "—"
            if penalty is not None:
                upper = "∞" if penalty["max"] is None else number(penalty["max"], 6)
                penalty_text = f"{number(penalty['min'], 6)} to {upper}"
            cells = [str(point["budget"]), str(point["rules"]), number(val["objective"], 6),
                     number(test["objective"], 6), number(test["pts"]), number(test["win_pp"]),
                     penalty_text, allocation]
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines)


def run(directory, out_json, out_md):
    summary = analyze(directory)
    serialized = json.dumps(summary, indent=2, allow_nan=False)
    report = markdown(summary)
    for path, content in ((out_json, serialized), (out_md, report)):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content.rstrip() + "\n", encoding="utf-8")


def self_test():
    rng = np.random.default_rng(SEED)
    n = 1800
    base = pd.DataFrame({
        "deal_id": np.repeat(np.arange(n // 4), 4),
        "trick_number": rng.integers(0, 9, n),
        "trick_pos": rng.integers(1, 4, n),
        "trick_points": rng.choice([0, 3, 5, 10, 14], n),
        "own_trumps": rng.integers(0, 6, n),
        "out_trumps": rng.integers(0, 5, n),
        "has_trump_ace": rng.integers(0, 2, n),
        "score_diff": rng.integers(-40, 41, n),
    })

    def fixture(source, prefixes):
        frame = base.copy()
        for feature in FEATURES[source]:
            frame[feature] = rng.integers(0, 2, n)
        signal = np.where(frame.own_trumps >= 3, 1.0, -1.0)
        for prefix in prefixes:
            cols = delta_columns(prefix)
            frame[cols[0]] = signal * rng.uniform(2, 4, n)
            frame[cols[1]] = signal * rng.uniform(.02, .06, n)
            frame[cols[2]] = signal * rng.uniform(.04, .1, n)
            frame.loc[frame.index[:4], cols] = np.nan
        return frame

    leading = fixture("leading", [
        "d_ace_vs_other", "d_trump_vs_nt", "d_seven_vs_other", "d_singlow_vs_nonsinglow", "d_pvoid_vs_other",
    ])
    leading["ace_suit_unseen"] = rng.integers(0, 10, n)
    feeding = fixture("feeding", ["d_high_vs_low"])
    feeding["trick_pos"] = rng.choice([2, 3], n)
    feeding.loc[feeding.high_feed_is_ace.eq(1), "high_feed_is_seven"] = 0
    trump = fixture("trump_vs_discard", ["d_trump_vs_disc"])
    following = fixture("following", ["d_win_vs_duck"])
    following["situation"] = np.where(np.arange(n) % 4 < 2, "overtake_partner", "beat_opponent")
    following["win_card_pts"] = rng.choice([0, 3, 10, 11], n)
    following.loc[following.situation.eq("overtake_partner") & following.trick_pos.eq(1), "trick_pos"] = 2
    objectives = base.copy()
    for pair in ("pts_win", "pts_mp", "win_mp"):
        objectives[f"agree_{pair}"] = rng.integers(0, 2, n)
    objectives["regret_win_of_pts_choice"] = rng.uniform(0, .1, n)
    objectives["regret_mp_of_pts_choice"] = rng.uniform(0, .5, n)
    objectives["regret_pts_of_win_choice"] = rng.uniform(0, 5, n)

    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        for source, frame in zip(FILES, (leading, feeding, trump, following, objectives), strict=True):
            frame.to_csv(root / f"{source}.csv", index=False)
        out_json, out_md = root / "summary.json", root / "report.md"
        run(root, out_json, out_md)
        summary = json.loads(out_json.read_text(encoding="utf-8"))
        report = out_md.read_text(encoding="utf-8")
        assert summary["split"]["deal_overlap"] == 0
        assert summary["split"]["unique_deals"] == {"train": 270, "val": 90, "test": 90}
        assert len(summary["wisdom"]) == 10 and len(summary["dilemmas"]) == 6
        for wisdom in summary["wisdom"].values():
            for group in wisdom["groups"].values():
                for metric in group["metrics"].values():
                    if group["deals"] > 1:
                        assert all(math.isfinite(bound) for bound in metric["ci95"])
        for objective, frontier in summary["pareto"].items():
            regret = [point["val"]["objective"] for point in frontier]
            assert all(a >= b - 1e-12 for a, b in zip(regret, regret[1:]))
            assert regret[-1] < regret[0]
            assert all(point["rules"] <= point["budget"] for point in frontier)
            assert frontier[0]["validation_lambda_range"]["max"] is None
            assert frontier[-1]["validation_lambda_range"]["min"] == 0
            for name, dilemma in summary["dilemmas"].items():
                policies = dilemma["objectives"][objective]
                assert policies["oracle"]["test"]["objective"] == 0
                assert policies["depth_1"]["leaves"] == 2, (name, objective)
                assert policies["depth_1"]["test"]["objective"] == 0
        assert report.startswith("# Sueca strategy discovery\n")
        assert "Rule 17" in report and "IF own_trumps <= 2.5 THEN" in report
        assert "## Combined handbook Pareto frontier" in report
    print("SELF-TEST PASSED")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in-dir", type=Path)
    parser.add_argument("--out-json", type=Path)
    parser.add_argument("--out-md", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    elif not all((args.in_dir, args.out_json, args.out_md)):
        parser.error("--in-dir, --out-json and --out-md are required unless using --self-test")
    elif args.out_json.resolve() == args.out_md.resolve():
        parser.error("--out-json and --out-md must be different paths")
    else:
        run(args.in_dir, args.out_json, args.out_md)


if __name__ == "__main__":
    main()
