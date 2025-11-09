import pytest

from src.engine import Value
from src.nn import Neuron, Layer, MLP


def test_mlp_no_fail():
    mlp = MLP(4, [5, 10, 5, 1])
    inputs = [1, 2, 3, 4]
    res = mlp(inputs)
    assert isinstance(res, list)
    assert isinstance(res[0], Value)

def test_mlp_params():
    mlp = MLP(4, [5, 10, 5, 1])
    params = mlp.parameters()
    num_weights = 4*5 + 5*10 + 10*5 + 5*1
    num_biases = 5 + 10 + 5 + 1
    assert len(params) == num_weights + num_biases

def test_mlp_output_activation():
    mlp = MLP(4, [5, 1], True)
    assert len(mlp.layers) == 2
    assert all(not neuron.activated for neuron in mlp.layers[-1].neurons)
    assert all(neuron.activated for neuron in mlp.layers[0].neurons)
