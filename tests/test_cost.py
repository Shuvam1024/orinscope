import pytest

from orinscope.cost.complexity import analyze, ridge_point
from orinscope.cost.graph import GraphError, build_graph, load_graph


def test_shape_inference_and_counts():
    g = build_graph(
        {
            "name": "toy",
            "input_shape": [1, 3, 8, 8],
            "layers": [
                {"name": "c", "op": "conv", "out_channels": 4, "kernel": 3},
                {"name": "b", "op": "bn"},
                {"name": "r", "op": "relu"},
                {"name": "p", "op": "gap"},
                {"name": "f", "op": "flatten"},
                {"name": "fc", "op": "linear", "out_features": 2},
            ],
        }
    )
    rep = analyze(g)
    rows = {r["layer"]: r for r in rep["layers"]}
    assert rows["c"]["params"] == 4 * 3 * 9
    assert rows["c"]["macs"] == 4 * 8 * 8 * 27
    assert rows["b"]["params"] == 8 and rows["b"]["buffers"] == 8
    assert rows["fc"]["params"] == 4 * 2 + 2
    assert rep["params"] == 108 + 8 + 10
    assert rep["stored_bytes"] == (126 + 8) * 4
    assert rows["r"]["intensity_flops_per_byte"] == 0


def test_bad_graphs_fail_loudly():
    with pytest.raises(GraphError):
        build_graph({"name": "x", "input_shape": [1, 3, 4, 4], "layers": [{"name": "a", "op": "add", "inputs": ["input", "nope"]}]})
    with pytest.raises(GraphError):
        build_graph(
            {
                "name": "x",
                "input_shape": [1, 3, 4, 4],
                "layers": [{"name": "c", "op": "conv", "out_channels": 2, "kernel": 7, "padding": 0}],
            }
        )


def test_fixture_network(root):
    rep = analyze(load_graph(root / "configs/graphs/resnet_tiny.json"))
    assert rep["layers"][-1]["out_shape"] == [1, 10]
    convs = [r for r in rep["layers"] if r["op"] == "conv" and r["layer"].endswith("conv2")]
    assert all(r["intensity_flops_per_byte"] > 5 for r in convs)
    assert rep["peak_activation_bytes"] > 0
    one = analyze(load_graph(root / "configs/graphs/resnet_tiny.json"), "mac_is_one_flop")
    assert one["flops"] * 2 == rep["flops"]


def test_ridge_point():
    assert ridge_point(1e12, 1e11) == 10
