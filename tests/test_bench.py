import pytest

from orinscope.bench.analysis import analyze_run, drift, split_population, warmup_length
from orinscope.bench.timer import CallableWorkload, time_iterations
from orinscope.core.stats import percentile, summarize


def test_percentile_matches_linear_interpolation():
    assert percentile([1, 2, 3, 4], 50) == 2.5
    assert percentile([10], 99) == 10
    with pytest.raises(ValueError):
        percentile([], 50)


def test_summary_refuses_nan():
    with pytest.raises(ValueError):
        summarize([1.0, float("nan")])


def test_warmup_detects_slow_first_iterations():
    samples = [440.0, 25.0] + [18.7 + 0.01 * (i % 7) for i in range(98)]
    w = warmup_length(samples)
    assert w.value == 1  # 25 ms is under 1.5x the settled ~18.7 ms
    assert analyze_run(samples)["steady_state"]["n"] == 99


def test_split_population():
    one = [10 + 0.01 * (i % 13) for i in range(60)]
    two = [10 + 0.01 * (i % 13) for i in range(30)] + [14 + 0.01 * (i % 13) for i in range(30)]
    assert split_population(one).value is False
    assert split_population(two).value is True


def test_drift():
    rising = [10 + i * 0.1 for i in range(30)]
    assert drift(rising).value is True
    assert drift([10.0] * 30).value is False


def test_timer_syncs_around_each_step():
    calls = []
    work = CallableWorkload(lambda: calls.append("step"), sync_fn=lambda: calls.append("sync"))
    ticks = iter(range(0, 10_000_000, 1_000_000))
    ms = time_iterations(work, 3, clock=lambda: next(ticks))
    assert ms == [1.0, 1.0, 1.0]
    assert calls == ["sync", "step", "sync"] * 3
