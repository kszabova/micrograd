import random

from .engine import Value


class Module:
    def __call__(self, *args, **kwargs):
        pass

    def zero_grad(self):
        pass

    def parameters(self):
        pass


class Neuron(Module):

    def __init__(self, n):
        self.weights = [Value(random.uniform(-1, 1)) for _ in range(n)]
        self.bias = Value(random.uniform(-1, 1))


class Layer(Module):

    def __init__(self, nin, nout):
        self.neurons = [Neuron(nin) for _ in range(nout)]


class MLP(Module):

    def __init__(self, input_size, output_sizes):
        self.layers = []
        for output_size in output_sizes:
            self.layers.append(Layer(input_size, output_size))
            input_size = output_size
