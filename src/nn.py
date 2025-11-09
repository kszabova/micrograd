import random

from .engine import Value


class Module:
    def __call__(self, inputs):
        pass

    def parameters(self):
        return []

    def zero_grad(self):
        for p in self.parameters():
            p.gradient = 0


class Neuron(Module):

    def __init__(self, n, activated=True):
        self.weights = [Value(random.uniform(-1, 1)) for _ in range(n)]
        self.bias = Value(random.uniform(-1, 1))
        self.activated = activated

    def __call__(self, inputs):
        assert len(inputs) == len(self.weights)
        z = sum((xi*wi for xi, wi in zip(self.weights, inputs)), self.bias)
        if self.activated:
            return z.relu()
        return z

    def parameters(self):
        return self.weights + [self.bias]


class Layer(Module):

    def __init__(self, nin, nout, activated):
        self.neurons = [Neuron(nin, activated) for _ in range(nout)]

    def __call__(self, inputs):
        return [neuron(inputs) for neuron in self.neurons]

    def parameters(self):
        params = []
        for neuron in self.neurons:
            params.extend(neuron.parameters())
        return params


class MLP(Module):

    def __init__(self, input_size, output_sizes, last_is_output=True):
        assert len(output_sizes) >= 1
        self.layers = []
        for output_size in output_sizes[:-1]:
            self.layers.append(Layer(input_size, output_size, True))
            input_size = output_size
        self.layers.append(Layer(input_size, output_sizes[-1], not last_is_output))

    def __call__(self, inputs):
        h = inputs
        for layer in self.layers:
            h = layer(h)
        return h

    def parameters(self):
        params = []
        for layer in self.layers:
            params.extend(layer.parameters())
        return params
