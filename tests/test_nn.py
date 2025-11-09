import pytest

from src.engine import Value
from src.nn import Neuron, Layer, MLP


def test_mlp_no_fail():
    mlp = MLP(4, [5, 10, 5, 1])
    inputs = [1, 2, 3, 4]
    res = mlp(inputs)
    assert isinstance(res, list)
    assert isinstance(res[0], Value)
