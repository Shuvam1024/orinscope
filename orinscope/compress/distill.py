"""Knowledge distillation, audited from the numbers it produces.

Nothing here trains a network. It works on logits, per-epoch loss terms, FLOP
counts and step timings, which is where distillation mistakes hide:

* a one-hot label throws away the teacher's view of the wrong classes;
  temperature recovers it, and the table shows how much
* the soft (KL) term must be scaled by T^2 or its gradients shrink as T grows
* `alpha = 0.5` only splits the loss evenly if the two terms are the same size
* a teacher left inside the autograd graph costs a backward pass for nothing
* a small accuracy gain may not survive INT8 deployment
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any


def softmax(logits: Sequence[float], temperature: float = 1.0) -> list[float]:
    if temperature <= 0:
        raise ValueError(f"temperature must be positive, got {temperature}")
    if not logits:
        raise ValueError("no logits")
    z = [x / temperature for x in logits]
    m = max(z)
    e = [math.exp(v - m) for v in z]
    s = math.fsum(e)
    return [v / s for v in e]


def entropy_bits(p: Sequence[float]) -> float:
    return -math.fsum(x * math.log2(x) for x in p if x > 0)


def kl_divergence(p: Sequence[float], q: Sequence[float]) -> float:
    """KL(p || q) in nats; p is the target (teacher) distribution."""
    if len(p) != len(q):
        raise ValueError("distributions differ in length")
    return math.fsum(pi * (math.log(pi) - math.log(max(qi, 1e-300))) for pi, qi in zip(p, q) if pi > 0)


def top_k(p: Sequence[float], k: int) -> dict[str, Any]:
    """Keep the k most likely classes (as a cached teacher would) and renormalize."""
    if not 1 <= k <= len(p):
        raise ValueError(f"k={k} outside 1..{len(p)}")
    order = sorted(range(len(p)), key=lambda i: (-p[i], i))[:k]
    mass = math.fsum(p[i] for i in order)
    if mass <= 0:
        raise ValueError("kept classes carry no probability")
    return {"classes": order, "probs": [p[i] / mass for i in order], "mass_kept": mass}


def temperature_table(logits: Sequence[float], temperatures: Sequence[float], label: int | None = None, k: int = 3) -> list[dict[str, Any]]:
    """How much the teacher says about the wrong classes at each temperature."""
    if not temperatures:
        raise ValueError("no temperatures")
    label = max(range(len(logits)), key=logits.__getitem__) if label is None else label
    rows = []
    for t in temperatures:
        p = softmax(logits, t)
        rows.append(
            {
                "temperature": t,
                "label_prob": p[label],
                "wrong_class_mass": 1.0 - p[label],
                "entropy_bits": entropy_bits(p),
                f"top{k}_mass": top_k(p, min(k, len(p)))["mass_kept"],
            }
        )
    return rows


def loss_terms(
    teacher_logits: Sequence[float], student_logits: Sequence[float], label: int, temperature: float, scale_t2: bool = True
) -> dict[str, Any]:
    """Soft (distillation) and hard (label) terms for one example."""
    kl = kl_divergence(softmax(teacher_logits, temperature), softmax(student_logits, temperature))
    factor = temperature**2 if scale_t2 else 1.0
    hard = -math.log(max(softmax(student_logits, 1.0)[label], 1e-300))
    soft = kl * factor
    return {
        "temperature": temperature,
        "kl": kl,
        "t2_factor": factor,
        "soft": soft,
        "hard": hard,
        "soft_to_hard": soft / hard if hard else math.inf,
    }


def blend_share(alpha: float, soft: float, hard: float) -> dict[str, Any]:
    """The share of the total loss each term really carries for `alpha*soft + (1-alpha)*hard`."""
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be in [0, 1]")
    s, h = alpha * soft, (1 - alpha) * hard
    total = s + h
    if total <= 0:
        raise ValueError("both terms are zero")
    balancing = soft / (soft + hard) if soft + hard else 0.5  # alpha that would split evenly is 1 - this
    return {"alpha": alpha, "soft_share": s / total, "hard_share": h / total, "alpha_for_even_split": 1 - balancing}


def epoch_trend(epochs: Sequence[dict[str, float]], alpha: float = 0.5, flat_tol: float = 0.05) -> dict[str, Any]:
    """Track the soft/hard ratio over training and say which way it is moving."""
    if len(epochs) < 2:
        raise ValueError("need at least two epochs")
    rows = []
    for e in epochs:
        if e["hard"] <= 0:
            raise ValueError(f"epoch {e.get('epoch')}: hard term must be positive")
        share = blend_share(alpha, e["soft"], e["hard"])
        rows.append(
            {"epoch": e["epoch"], "soft": e["soft"], "hard": e["hard"], "ratio": e["soft"] / e["hard"], "soft_share": share["soft_share"]}
        )
    start, end = rows[0]["ratio"], rows[-1]["ratio"]
    change = (end - start) / start if start else 0.0
    direction = "flat" if abs(change) <= flat_tol else ("toward the teacher" if change > 0 else "toward the labels")
    return {"rows": rows, "start_ratio": start, "end_ratio": end, "relative_change": change, "direction": direction}


def step_cost(student_fwd_flops: float, teacher_fwd_flops: float, teacher_in_graph: bool = False, cached: bool = False) -> float:
    """Predicted training-step cost relative to training the student alone.

    A training step costs about 3x the forward FLOPs (forward + backward that is
    roughly twice the forward). Distillation adds a teacher forward pass, or a
    full 3x if the teacher is accidentally left in the autograd graph, or
    nothing if the teacher's outputs were cached ahead of time.
    """
    base = 3.0 * student_fwd_flops
    if cached:
        extra = 0.0
    elif teacher_in_graph:
        extra = 3.0 * teacher_fwd_flops
    else:
        extra = teacher_fwd_flops
    return (base + extra) / base


def reconcile(
    measured_ratio: float, student_fwd_flops: float, teacher_fwd_flops: float, cached: bool = False, tol: float = 0.15
) -> dict[str, Any]:
    """Does the stopwatch agree with the FLOP ledger, and if not, what explains it?"""
    no_grad = step_cost(student_fwd_flops, teacher_fwd_flops, False, cached)
    in_graph = step_cost(student_fwd_flops, teacher_fwd_flops, True, cached)
    gap_ok = abs(measured_ratio - no_grad) / no_grad
    gap_graph = abs(measured_ratio - in_graph) / in_graph
    if gap_ok <= tol:
        diagnosis = "agrees with a no-grad teacher"
    elif gap_graph <= tol:
        diagnosis = "matches a teacher left in the autograd graph: wrap it in torch.no_grad()"
    elif measured_ratio < no_grad:
        diagnosis = "faster than the ledger: is the teacher actually running?"
    else:
        diagnosis = "slower than either prediction: look for data loading or a host sync"
    return {
        "measured": measured_ratio,
        "predicted_no_grad": no_grad,
        "predicted_in_graph": in_graph,
        "agrees": gap_ok <= tol,
        "diagnosis": diagnosis,
    }


def gain_report(
    acc_distilled: float,
    acc_plain: float,
    cost_multiplier: float | None = None,
    int8_drop_distilled: float | None = None,
    int8_drop_plain: float | None = None,
    tol: float = 0.0,
) -> dict[str, Any]:
    """Accuracy gain in points, per unit of extra compute, and whether it survives INT8."""
    gain = acc_distilled - acc_plain
    out: dict[str, Any] = {"gain_pts": gain}
    if cost_multiplier is not None:
        if cost_multiplier <= 1.0:
            raise ValueError("cost multiplier must exceed 1 to price the extra compute")
        out["gain_per_extra_compute"] = gain / (cost_multiplier - 1.0)
    if int8_drop_distilled is None or int8_drop_plain is None:
        out["survives_int8"] = "unknown"
    else:
        margin = gain - (int8_drop_distilled - int8_drop_plain)
        out["margin_after_int8"] = margin
        out["survives_int8"] = "pass" if margin > tol else "fail"
    return out


def breakeven(gain: float, differentials: Sequence[float], tol: float = 0.0) -> list[dict[str, Any]]:
    """For a range of extra INT8 drops on the distilled model, does the gain survive?"""
    if not differentials:
        raise ValueError("no differentials")
    return [{"extra_int8_drop": d, "margin": gain - d, "survives": gain - d > tol} for d in differentials]
