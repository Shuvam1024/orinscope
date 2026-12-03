"""Turn a window-level score into a spoken event, and check the plan first.

A 0.001 false-positive rate still fires 36 times an hour at a 0.1 s hop. A
single threshold on a noisy trace chatters into duplicate detections for one
word. A plan with leave above enter or a hop longer than the window fails
before audio streams. This validates the streaming plan, scores window-level
decisions under a base rate, then smooths with k-of-n voting, hysteresis, and
refractory muting, and matches predicted onsets to truth inside a collar.

    python3 events.py
"""

from __future__ import annotations

import argparse
import json
from typing import Any

SECONDS_PER_HOUR = 3600.0

REQUIRED_PLAN = (
    "sample_rate",
    "block_ms",
    "ring_blocks",
    "window_s",
    "hop_s",
    "k",
    "n",
    "threshold",
    "enter",
    "leave",
    "refractory_s",
    "collar_s",
    "event_s",
    "infer_ms",
    "ft_per_hour_max",
    "stated",
)
REQUIRED_STATED = ("ring_ms", "latency_ms", "decisions_per_hour")


class PlanError(ValueError):
    """A streaming plan that cannot run."""


class DecideError(ValueError):
    """A window-level decision this module cannot score."""


class EventError(ValueError):
    """An event filter or matcher this module cannot apply."""


def _need(doc: Any, keys: tuple[str, ...], what: str) -> None:
    if not isinstance(doc, dict):
        raise PlanError(f"{what} is {type(doc).__name__}, not an object.")
    missing = [k for k in keys if k not in doc]
    if missing:
        raise PlanError(f"{what} is missing {missing[0]!r}.")


def _pos_int(v: Any, what: str) -> int:
    if isinstance(v, bool) or not isinstance(v, int) or v <= 0:
        raise PlanError(f"{what} is {v!r}, which is not a positive integer.")
    return v


def _number(v: Any, what: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise PlanError(f"{what} is {v!r}, which is not a number.")
    return float(v)


def _score(v: Any, what: str) -> float:
    f = _number(v, what)
    if f < 0.0 or f > 1.0:
        raise PlanError(f"{what} is {f}; must be in [0, 1].")
    return f


def _score_list(values, what: str) -> list:
    out = []
    for i, v in enumerate(values):
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise DecideError(f"{what}[{i}] is {v!r}, which is not a number.")
        f = float(v)
        if f < 0.0 or f > 1.0:
            raise DecideError(f"{what}[{i}] is {f}; must be in [0, 1].")
        out.append(f)
    if not out:
        raise DecideError(f"{what} is empty.")
    return out


def _check_score(v: float, what: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise DecideError(f"{what} is {v!r}, which is not a number.")
    f = float(v)
    if f < 0.0 or f > 1.0:
        raise DecideError(f"{what} is {f}; must be in [0, 1].")
    return f


def _check_pos(v: float, what: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or float(v) <= 0.0:
        raise DecideError(f"{what} is {v!r}; must be > 0.")
    return float(v)


def _flags(seq, what: str) -> list:
    out = []
    for i, v in enumerate(seq):
        if not isinstance(v, bool):
            raise EventError(f"{what}[{i}] is {v!r}, which is not a boolean.")
        out.append(v)
    return out


def _scores(seq, what: str) -> list:
    out = []
    for i, v in enumerate(seq):
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise EventError(f"{what}[{i}] is {v!r}, which is not a number.")
        f = float(v)
        if f < 0.0 or f > 1.0:
            raise EventError(f"{what}[{i}] is {f}; must be in [0, 1].")
        out.append(f)
    return out


def _times(seq, what: str) -> list:
    out = []
    prev = None
    for i, v in enumerate(seq):
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise EventError(f"{what}[{i}] is {v!r}, which is not a number.")
        t = float(v)
        if t < 0.0:
            raise EventError(f"{what}[{i}] is {t}, which is negative.")
        if prev is not None and t < prev:
            raise EventError(f"{what} is not sorted at index {i}.")
        out.append(t)
        prev = t
    return out


def validate_plan(plan: Any) -> None:
    """Refuse a streaming detector plan that can never fire or skips audio."""
    _need(plan, REQUIRED_PLAN, "plan")
    _pos_int(plan["sample_rate"], "plan.sample_rate")
    for k in ("k", "n"):
        _pos_int(plan[k], f"plan.{k}")
    if plan["k"] > plan["n"]:
        raise PlanError(
            f"plan.k is {plan['k']} of plan.n {plan['n']}. A rule that asks "
            "for more agreeing windows than it looks at can never fire, and a "
            "detector that never fires has a false-trigger rate of zero."
        )
    for k in ("block_ms", "window_s", "hop_s", "event_s", "infer_ms",
              "ft_per_hour_max"):
        if _number(plan[k], f"plan.{k}") <= 0.0:
            raise PlanError(
                f"plan.{k} is {plan[k]!r}. Every duration and every budget in "
                "the plan is positive; a zero here is a field that was left "
                "for later and then shipped."
            )
    _pos_int(plan["ring_blocks"], "plan.ring_blocks")
    for k in ("refractory_s", "collar_s"):
        if _number(plan[k], f"plan.{k}") < 0.0:
            raise PlanError(
                f"plan.{k} is {plan[k]!r}. Zero is allowed and means the "
                "mechanism is off; negative is a sign somebody flipped."
            )
    for k in ("threshold", "enter", "leave"):
        _score(plan[k], f"plan.{k}")
    if plan["leave"] > plan["enter"]:
        raise PlanError(
            f"plan.leave is {plan['leave']} and plan.enter is {plan['enter']}. "
            "Hysteresis leaves below where it enters. The other way round is "
            "not a wider band, it is a detector that turns off before it has "
            "turned on."
        )
    if plan["hop_s"] > plan["window_s"]:
        raise PlanError(
            f"plan.hop_s is {plan['hop_s']} against a window of "
            f"{plan['window_s']}. A hop longer than the window skips audio "
            "between decisions, and the samples in the gap were captured, "
            "paid for and never looked at."
        )
    _need(plan["stated"], REQUIRED_STATED, "plan.stated")
    for k in REQUIRED_STATED:
        if _number(plan["stated"][k], f"plan.stated.{k}") <= 0.0:
            raise PlanError(
                f"plan.stated.{k} is {plan['stated'][k]!r}. These are three "
                "numbers worked out on paper before the board was switched "
                "on, and none of them is zero for any plan."
            )


def confusion(values, labels, threshold: float) -> dict:
    """Window-level tp/fp/tn/fn. Accuracy is omitted on purpose."""
    scores = _score_list(values, "values")
    t = _check_score(threshold, "threshold")
    lbls = []
    for i, y in enumerate(labels):
        if isinstance(y, bool) or y not in (0, 1):
            raise DecideError(
                f"labels[{i}] is {y!r}; must be integer 0 or 1."
            )
        lbls.append(int(y))
    if len(scores) != len(lbls):
        raise DecideError(
            f"values has {len(scores)} items and labels has {len(lbls)}."
        )
    tp = fp = tn = fn = 0
    for s, y in zip(scores, lbls):
        pred = s >= t
        if pred and y == 1:
            tp += 1
        elif pred and y == 0:
            fp += 1
        elif (not pred) and y == 1:
            fn += 1
        else:
            tn += 1
    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "windows": len(scores),
    }


def rates(cm: dict) -> dict:
    """Ratios from a confusion matrix. None when the denominator is zero."""
    tp, fp, tn, fn = cm["tp"], cm["fp"], cm["tn"], cm["fn"]
    tpr = tp / (tp + fn) if (tp + fn) > 0 else None
    fpr = fp / (fp + tn) if (fp + tn) > 0 else None
    precision = tp / (tp + fp) if (tp + fp) > 0 else None
    recall = tpr
    if precision is not None and recall is not None and (precision + recall) > 0:
        f1 = 2.0 * precision * recall / (precision + recall)
    elif precision == 0.0 and recall == 0.0:
        f1 = 0.0
    else:
        f1 = None
    return {
        "tpr": tpr,
        "fpr": fpr,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def precision_at_base_rate(
    tpr: float,
    fpr: float,
    events_per_hour: int,
    positives_per_event: int,
    hop_s: float,
) -> dict:
    """Operational precision when the target is rare over an hour of decisions."""
    t_rate = _check_score(tpr, "tpr")
    f_rate = _check_score(fpr, "fpr")
    h = _check_pos(hop_s, "hop_s")
    if (
        isinstance(events_per_hour, bool)
        or not isinstance(events_per_hour, int)
        or events_per_hour < 0
    ):
        raise DecideError(
            f"events_per_hour is {events_per_hour!r}; must be a non-negative integer."
        )
    if (
        isinstance(positives_per_event, bool)
        or not isinstance(positives_per_event, int)
        or positives_per_event <= 0
    ):
        raise DecideError(
            f"positives_per_event is {positives_per_event!r}; must be a positive integer."
        )
    decisions = SECONDS_PER_HOUR / h
    positives = events_per_hour * positives_per_event
    if positives > decisions:
        raise DecideError("positives exceed total decisions per hour.")
    negatives = decisions - positives
    expected_tp = t_rate * positives
    expected_fp = f_rate * negatives
    denom = expected_tp + expected_fp
    precision = expected_tp / denom if denom > 0 else None
    return {
        "positives": positives,
        "negatives": negatives,
        "expected_tp": expected_tp,
        "expected_fp": expected_fp,
        "precision": precision,
        "base_rate": positives / decisions,
    }


def k_of_n(flags, k: int, n: int) -> list:
    """Causal trailing k-of-n vote; prefixes at the start of the stream count."""
    seq = _flags(flags, "flags")
    kk, nn = int(k), int(n)
    if nn < 1:
        raise EventError(f"n is {n!r}; a vote looks at at least one window.")
    if kk < 1 or kk > nn:
        raise EventError(
            f"k is {k!r} of n {n!r}. A rule that asks for more agreeing "
            "windows than it looks at can never fire."
        )
    out = []
    for i in range(len(seq)):
        lo = max(0, i - nn + 1)
        out.append(sum(1 for v in seq[lo : i + 1] if v) >= kk)
    return out


def hysteresis(values, enter: float, leave: float) -> list:
    """Dual-threshold latch; stays on when the score sits exactly on leave."""
    e, l = float(enter), float(leave)
    for v, what in ((e, "enter"), (l, "leave")):
        if v < 0.0 or v > 1.0:
            raise EventError(f"{what} is {v}; must be in [0, 1].")
    if l > e:
        raise EventError(
            f"leave is {l} and enter is {e}. Hysteresis leaves below where "
            "it enters."
        )
    on = False
    out = []
    for s in _scores(values, "values"):
        if on:
            if s < l:
                on = False
        else:
            if s >= e:
                on = True
        out.append(on)
    return out


def rising_edges(flags) -> list:
    """Index of every False→True transition, including a True at index 0."""
    seq = _flags(flags, "flags")
    out = []
    prev = False
    for i, v in enumerate(seq):
        if v and not prev:
            out.append(i)
        prev = v
    return out


def refractory(flags, hop_s: float, refractory_s: float) -> list:
    """Accept rising edges; mute later ones until refractory_s after the last accept."""
    hop = float(hop_s)
    if hop <= 0.0:
        raise EventError(f"hop_s is {hop_s!r}.")
    ref = float(refractory_s)
    if ref < 0.0:
        raise EventError(f"refractory_s is {refractory_s!r}.")
    out = []
    last_t = None
    for idx in rising_edges(flags):
        t = idx * hop
        if last_t is not None and (t - last_t) < ref:
            continue
        out.append(idx)
        last_t = t
    return out


def match_events(predicted_s, truth_s, collar_s: float) -> dict:
    """Greedy truth-order matching within ±collar_s; ties prefer the earlier prediction."""
    pred = _times(predicted_s, "predicted_s")
    truth = _times(truth_s, "truth_s")
    collar = float(collar_s)
    if collar < 0.0:
        raise EventError(f"collar_s is {collar}.")
    used = [False] * len(pred)
    matches = []
    for t in truth:
        best = None
        for j, p in enumerate(pred):
            if used[j]:
                continue
            d = abs(p - t)
            if d > collar:
                continue
            if best is None or d < best[0]:
                best = (d, j)
        if best is not None:
            j = best[1]
            used[j] = True
            matches.append({
                "truth_s": t,
                "predicted_s": pred[j],
                "delta_s": pred[j] - t,
            })
    return {
        "matches": matches,
        "hits": len(matches),
        "misses": len(truth) - len(matches),
        "false_alarms": sum(1 for u in used if not u),
        "collar_s": collar,
    }


def _demo() -> dict:
    plan = {
        "sample_rate": 16000,
        "block_ms": 10.0,
        "ring_blocks": 16,
        "window_s": 1.0,
        "hop_s": 0.1,
        "k": 3,
        "n": 5,
        "threshold": 0.5,
        "enter": 0.6,
        "leave": 0.4,
        "refractory_s": 1.0,
        "collar_s": 0.25,
        "event_s": 0.5,
        "infer_ms": 5.0,
        "ft_per_hour_max": 6.0,
        "stated": {
            "ring_ms": 160.0,
            "latency_ms": 725.0,
            "decisions_per_hour": 36000.0,
        },
    }
    validate_plan(plan)

    scores = [0.1, 0.2, 0.7, 0.8, 0.75, 0.55, 0.45, 0.2, 0.1, 0.85, 0.9, 0.2]
    labels = [0, 0, 1, 1, 1, 1, 0, 0, 0, 1, 1, 0]
    cm = confusion(scores, labels, 0.5)
    rt = rates(cm)
    pr = precision_at_base_rate(rt["tpr"] or 0.0, rt["fpr"] or 0.0, 10, 5, 0.1)

    hyst = hysteresis(scores, 0.6, 0.4)
    voted = k_of_n(hyst, 3, 5)
    accepted = refractory(voted, 0.1, 1.0)
    predicted_s = [i * 0.1 for i in accepted]
    truth_s = [0.2, 0.9]
    matched = match_events(predicted_s, truth_s, 0.25)

    return {
        "confusion": cm,
        "rates": rt,
        "precision_at_base_rate": pr,
        "predicted_s": predicted_s,
        "match": matched,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Validate a streaming plan and turn scores into events."
    )
    parser.add_argument(
        "-o",
        "--output",
        default="events_demo.json",
        help="Path for the demo JSON (default: events_demo.json)",
    )
    args = parser.parse_args()
    doc = _demo()
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2)
        f.write("\n")
    print(json.dumps(doc, indent=2))
    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
