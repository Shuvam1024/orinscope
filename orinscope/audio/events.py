"""From window scores to spoken events.

A detector emits a score per window. Turning those into events needs a plan
that holds together, decisions that are counted honestly, smoothing so one
utterance is one event, and matching against ground truth with a tolerance.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

SECONDS_PER_HOUR = 3600.0


def validate_plan(plan: dict[str, Any]) -> list[str]:
    """Return a list of problems with a streaming plan (empty means it holds together).

    Keys: window_ms, hop_ms, enter, leave (hysteresis thresholds), k, n (k-of-n vote),
    refractory_ms.
    """
    problems = []
    need = ("window_ms", "hop_ms", "enter", "leave", "k", "n", "refractory_ms")
    missing = [k for k in need if k not in plan]
    if missing:
        return [f"missing keys: {', '.join(missing)}"]
    if plan["hop_ms"] <= 0 or plan["window_ms"] <= 0:
        problems.append("window and hop must be positive")
    elif plan["hop_ms"] > plan["window_ms"]:
        problems.append("hop is longer than the window, so some audio is never scored")
    if not 0 <= plan["leave"] < plan["enter"] <= 1:
        problems.append("hysteresis needs 0 <= leave < enter <= 1")
    if not 1 <= plan["k"] <= plan["n"]:
        problems.append("k-of-n vote needs 1 <= k <= n")
    if plan["refractory_ms"] < 0:
        problems.append("refractory period cannot be negative")
    return problems


def decision_latency_ms(plan: dict[str, Any]) -> float:
    """Worst-case time from an onset to its decision: one window, plus waiting for k hops of votes."""
    return plan["window_ms"] + (plan["k"] - 1) * plan["hop_ms"]


def confusion(scores: Sequence[float], labels: Sequence[bool], threshold: float) -> dict[str, int]:
    if len(scores) != len(labels):
        raise ValueError("scores and labels differ in length")
    cm = {"tp": 0, "fp": 0, "tn": 0, "fn": 0}
    for s, y in zip(scores, labels):
        pred = s >= threshold
        cm["tp" if pred and y else "fp" if pred else "fn" if y else "tn"] += 1
    return cm


def _ratio(a: int, b: int) -> float | None:
    return a / b if b else None


def rates(cm: dict[str, int]) -> dict[str, float | None]:
    """Rates are None (not zero) when their denominator is empty."""
    tp, fp, tn, fn = cm["tp"], cm["fp"], cm["tn"], cm["fn"]
    return {
        "recall": _ratio(tp, tp + fn),
        "false_positive_rate": _ratio(fp, fp + tn),
        "precision": _ratio(tp, tp + fp),
        "accuracy": _ratio(tp + tn, tp + fp + tn + fn),
    }


def precision_in_deployment(recall: float, fpr: float, events_per_hour: float, decisions_per_hour: float) -> dict[str, Any]:
    """Precision when real events are rare.

    A test set is often balanced; a deployment is not. With `decisions_per_hour`
    windows and `events_per_hour` true events, false alarms scale with the
    negatives, so a small FPR can swamp the true detections.
    """
    if decisions_per_hour <= 0 or not 0 <= events_per_hour <= decisions_per_hour:
        raise ValueError("need 0 <= events_per_hour <= decisions_per_hour and a positive decision rate")
    hits = recall * events_per_hour
    false_alarms = fpr * (decisions_per_hour - events_per_hour)
    return {
        "hits_per_hour": hits,
        "false_alarms_per_hour": false_alarms,
        "precision": hits / (hits + false_alarms) if hits + false_alarms else None,
        "base_rate": events_per_hour / decisions_per_hour,
    }


def hysteresis(scores: Sequence[float], enter: float, leave: float) -> list[bool]:
    """Turn on at `enter`, stay on until the score drops below `leave`."""
    if leave >= enter:
        raise ValueError("leave must be below enter")
    on, out = False, []
    for s in scores:
        on = s >= enter if not on else s >= leave
        out.append(on)
    return out


def k_of_n(flags: Sequence[bool], k: int, n: int) -> list[bool]:
    """Causal vote: on when at least k of the last n flags (including this one) are on."""
    if not 1 <= k <= n:
        raise ValueError("need 1 <= k <= n")
    out, window = [], []
    for f in flags:
        window.append(bool(f))
        if len(window) > n:
            window.pop(0)
        out.append(sum(window) >= k)
    return out


def onsets(flags: Sequence[bool]) -> list[int]:
    return [i for i, f in enumerate(flags) if f and (i == 0 or not flags[i - 1])]


def refractory(onset_idx: Sequence[int], hop_ms: float, refractory_ms: float) -> list[int]:
    """Drop onsets that arrive within the refractory period of the last accepted one."""
    kept: list[int] = []
    for i in onset_idx:
        if not kept or (i - kept[-1]) * hop_ms >= refractory_ms:
            kept.append(i)
    return kept


def detect(scores: Sequence[float], plan: dict[str, Any]) -> list[float]:
    """Full chain: hysteresis -> k-of-n -> onsets -> refractory. Returns onset times in seconds."""
    problems = validate_plan(plan)
    if problems:
        raise ValueError("; ".join(problems))
    flags = k_of_n(hysteresis(scores, plan["enter"], plan["leave"]), plan["k"], plan["n"])
    idx = refractory(onsets(flags), plan["hop_ms"], plan["refractory_ms"])
    return [i * plan["hop_ms"] / 1000.0 for i in idx]


def match(predicted_s: Sequence[float], truth_s: Sequence[float], collar_s: float) -> dict[str, Any]:
    """One-to-one matching of predicted onsets to true onsets within +/- collar, closest pairs first."""
    if collar_s < 0:
        raise ValueError("collar must be non-negative")
    pairs = sorted(((abs(p - t), i, j) for i, p in enumerate(predicted_s) for j, t in enumerate(truth_s) if abs(p - t) <= collar_s))
    used_p, used_t, matched = set(), set(), []
    for _dist, i, j in pairs:
        if i not in used_p and j not in used_t:
            used_p.add(i)
            used_t.add(j)
            matched.append({"predicted": predicted_s[i], "truth": truth_s[j], "offset": predicted_s[i] - truth_s[j]})
    tp = len(matched)
    return {
        "matched": sorted(matched, key=lambda m: m["truth"]),
        "hits": tp,
        "false_alarms": len(predicted_s) - tp,
        "misses": len(truth_s) - tp,
        "precision": _ratio(tp, len(predicted_s)),
        "recall": _ratio(tp, len(truth_s)),
    }
