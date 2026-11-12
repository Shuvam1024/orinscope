"""Does an optimized backend agree with the one it replaced, and is it faster?

Latency as percentiles with the worst case and jitter, a speedup that reports
milliseconds saved as well as the ratio, the largest absolute and relative
output deviation and where it happens, top-1 agreement, and the decision
margin that says whether the measured deviation could flip any prediction.
NaN, infinity, a boolean posing as a number, or a negative duration raises.

    python3 agreement.py agreement_example.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable, Sequence

LATENCY_PERCENTILES = (50, 95, 99)

# Relative error divides by max(|b|, REL_FLOOR) so a near-zero reference
# value does not blow the quotient up.
REL_FLOOR = 1e-3


class AgreementError(ValueError):
    """A comparison this module cannot make."""


def _finite(v: Any, where: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise AgreementError(f"{where} is {v!r}, which is not a number.")
    f = float(v)
    if f != f or f in (float("inf"), float("-inf")):
        raise AgreementError(
            f"{where} is {f}. A NaN or an infinity in an output array is the "
            "run failing quietly; it is not a value to take a maximum over."
        )
    return f


def _percentile(xs: Sequence[float], q: float) -> float:
    """Linear interpolation between the two nearest ranks."""
    s = sorted(float(x) for x in xs)
    if not s:
        raise AgreementError("no samples.")
    if len(s) == 1:
        return s[0]
    pos = (len(s) - 1) * (float(q) / 100.0)
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    frac = pos - lo
    return s[lo] + (s[hi] - s[lo]) * frac


def _mean(xs: list[float]) -> float:
    # Plain left-to-right addition. Python 3.12+ `sum()` compensates float
    # rounding and returns a different last digit than 3.10 on the same input.
    total = 0.0
    for x in xs:
        total += x
    return total / len(xs)


def latency_report(ms: Iterable[float]) -> dict[str, Any]:
    xs: list[float] = []
    for i, v in enumerate(ms):
        x = _finite(v, f"latency sample {i}")
        if x < 0:
            raise AgreementError(
                f"latency sample {i} is {x} ms. A negative duration means the "
                "start and end times came from different clocks."
            )
        xs.append(x)
    if not xs:
        raise AgreementError("no latency samples; a report needs at least one run.")

    n = len(xs)
    report: dict[str, Any] = {"n": n, "mean": _mean(xs), "worst": max(xs)}
    for q in LATENCY_PERCENTILES:
        report[f"p{q}"] = _percentile(xs, q)
    report["jitter"] = report["p95"] - report["p50"]
    return report


def speedup(base_ms: float, other_ms: float) -> dict[str, Any]:
    base = _finite(base_ms, "base_ms")
    other = _finite(other_ms, "other_ms")
    for name, t in (("base_ms", base), ("other_ms", other)):
        if t <= 0:
            raise AgreementError(
                f"{name} is {t} ms. A stage that took no time was skipped or is "
                "below the clock's resolution."
            )
    factor = base / other
    return {"factor": factor, "faster": factor > 1.0, "saved_ms": base - other}


def _paired(a: Sequence[float], b: Sequence[float]) -> tuple[list[float], list[float]]:
    xa = [_finite(v, f"a[{i}]") for i, v in enumerate(a)]
    xb = [_finite(v, f"b[{i}]") for i, v in enumerate(b)]
    if not xa or not xb:
        raise AgreementError("cannot compare an empty output.")
    if len(xa) != len(xb):
        raise AgreementError(
            f"a has {len(xa)} values and b has {len(xb)}: a batching mismatch "
            "or an output that was not flattened."
        )
    return xa, xb


def max_abs_dev(a: Sequence[float], b: Sequence[float]) -> dict[str, Any]:
    xa, xb = _paired(a, b)
    best_i = 0
    best = abs(xa[0] - xb[0])
    for i in range(1, len(xa)):
        d = abs(xa[i] - xb[i])
        if d > best:
            best, best_i = d, i
    return {"max_abs": best, "index": best_i, "a": xa[best_i], "b": xb[best_i],
            "n": len(xa)}


def max_rel_dev(a: Sequence[float], b: Sequence[float],
                floor: float = REL_FLOOR) -> dict[str, Any]:
    xa, xb = _paired(a, b)
    tau = _finite(floor, "floor")
    if tau <= 0:
        raise AgreementError(
            f"floor is {tau}; a non-positive floor removes the guard against "
            "dividing by a near-zero reference."
        )
    floored = 0
    denom_min = float("inf")
    best = -1.0
    best_i = 0
    for i, (u, v) in enumerate(zip(xa, xb)):
        d = abs(v)
        denom_min = min(denom_min, d)
        if d < tau:
            floored += 1
        r = abs(u - v) / max(d, tau)
        if r > best:
            best, best_i = r, i
    return {"max_rel": best, "index": best_i, "floored": floored,
            "denom_min": denom_min, "n": len(xa)}


def _argmax(row: list[float]) -> int:
    best_c = 0
    for c in range(1, len(row)):
        if row[c] > row[best_c]:
            best_c = c
    return best_c


def top1_agreement(rows_a: Sequence[Sequence[float]],
                   rows_b: Sequence[Sequence[float]]) -> dict[str, Any]:
    ra, rb = list(rows_a), list(rows_b)
    if not ra or not rb:
        raise AgreementError("no rows to compare.")
    if len(ra) != len(rb):
        raise AgreementError(f"{len(ra)} rows against {len(rb)}.")

    agree = 0
    first_disagreement = None
    for k, (u, v) in enumerate(zip(ra, rb)):
        uk = [_finite(x, f"rows_a[{k}][{c}]") for c, x in enumerate(u)]
        vk = [_finite(x, f"rows_b[{k}][{c}]") for c, x in enumerate(v)]
        if not uk or not vk:
            raise AgreementError(f"row {k} is empty.")
        if len(uk) != len(vk):
            raise AgreementError(f"row {k} has {len(uk)} classes against {len(vk)}.")
        if _argmax(uk) == _argmax(vk):
            agree += 1
        elif first_disagreement is None:
            first_disagreement = k

    n = len(ra)
    return {"n": n, "agree": agree, "disagree": n - agree, "rate": agree / n,
            "first_disagreement": first_disagreement}


def decision_margin(rows: Sequence[Sequence[float]],
                    tol: float) -> dict[str, Any]:
    rs = list(rows)
    if not rs:
        raise AgreementError("no rows to take a margin over.")
    t = _finite(tol, "tol")
    if t < 0:
        raise AgreementError(f"tol is {t}; a deviation cannot be negative.")

    margins: list[float] = []
    for k, row in enumerate(rs):
        r = [_finite(x, f"rows[{k}][{c}]") for c, x in enumerate(row)]
        if len(r) < 2:
            raise AgreementError(
                f"row {k} has {len(r)} class(es); a margin needs a runner-up."
            )
        s = sorted(r, reverse=True)
        margins.append(s[0] - s[1])

    lowest = min(margins)
    below = sum(1 for m in margins if m < t)
    return {
        "n": len(margins),
        "min": lowest,
        "median": _percentile(margins, 50),
        "mean": _mean(margins),
        "argmin": margins.index(lowest),
        "below_tol": below,
        "safe": below == 0,
    }


def deviation_sentence(abs_res: dict[str, Any], rel_res: dict[str, Any]) -> str:
    """Both deviation metrics in one line, saying when the floor was used."""
    line = (f"max |a-b| = {abs_res['max_abs']:.6g} at index {abs_res['index']}; "
            f"max relative = {rel_res['max_rel']:.6g}")
    if rel_res["floored"]:
        line += (f" (denominator floored on {rel_res['floored']} of "
                 f"{rel_res['n']} entries; smallest |b| was "
                 f"{rel_res['denom_min']:.3g})")
    return line


def decision_sentence(dm: dict[str, Any], tol: float) -> str:
    """Whether the deviation is small enough that no decision can flip."""
    if dm["safe"]:
        return (f"no decision flips: the smallest margin over {dm['n']} inputs "
                f"is {dm['min']:.6g} and the deviation is {tol:.6g}")
    return (f"{dm['below_tol']} of {dm['n']} decisions sit inside the "
            f"deviation: smallest margin {dm['min']:.6g} at row {dm['argmin']} "
            f"against a deviation of {tol:.6g}")


def compare(data: dict[str, Any]) -> dict[str, Any]:
    """Full report from timings, flat outputs, and per-input class scores of two backends."""
    report_base = latency_report(data["timings_base"])
    report_opt = latency_report(data["timings_optimized"])
    abs_dev = max_abs_dev(data["flat_logits_opt"], data["flat_logits_base"])
    rel_dev = max_rel_dev(data["flat_logits_opt"], data["flat_logits_base"], floor=REL_FLOOR)
    margin = decision_margin(data["batched_scores_base"], tol=abs_dev["max_abs"])
    return {
        "latency": {
            "base": report_base,
            "optimized": report_opt,
            "speedup_p50": speedup(report_base["p50"], report_opt["p50"]),
        },
        "deviations": {
            "max_abs_dev": abs_dev,
            "max_rel_dev": rel_dev,
            "summary_sentence": deviation_sentence(abs_dev, rel_dev),
        },
        "agreement": {
            "top1_agreement": top1_agreement(data["batched_scores_opt"],
                                             data["batched_scores_base"]),
            "decision_margin": margin,
            "decision_sentence": decision_sentence(margin, tol=abs_dev["max_abs"]),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("input", nargs="?", default="agreement_example.json")
    parser.add_argument("-o", "--output", default="agreement_results.json")
    args = parser.parse_args()

    results = compare(json.loads(Path(args.input).read_text()))
    Path(args.output).write_text(json.dumps(results, indent=2))

    sp = results["latency"]["speedup_p50"]
    base, opt = results["latency"]["base"], results["latency"]["optimized"]
    print(f"latency p50/p95/worst  base {base['p50']:.2f}/{base['p95']:.2f}/{base['worst']:.2f} ms"
          f"  optimized {opt['p50']:.2f}/{opt['p95']:.2f}/{opt['worst']:.2f} ms")
    print(f"speedup at p50: {sp['factor']:.2f}x, {sp['saved_ms']:.2f} ms saved")
    print(results["deviations"]["summary_sentence"])
    t = results["agreement"]["top1_agreement"]
    print(f"top-1 agreement: {t['agree']} of {t['n']}")
    print(results["agreement"]["decision_sentence"])


if __name__ == "__main__":
    main()
