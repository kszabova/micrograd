import random

from .engine import Value


class Module:
    def __call__(self, inputs):
        pass

    def zero_grad(self):
        pass

    def parameters(self):
        pass


class Neuron(Module):

    def __init__(self, n):
        self.weights = [Value(random.uniform(-1, 1)) for _ in range(n)]
        self.bias = Value(random.uniform(-1, 1))

    def __call__(self, inputs):
        assert len(inputs) == len(self.weights)
        sum = self.bias
        for xi, wi in zip(inputs, self.weights):
            sum += xi*wi
        return sum

    def parameters(self):
        return self.weights + [self.bias]


class Layer(Module):

    def __init__(self, nin, nout):
        self.neurons = [Neuron(nin) for _ in range(nout)]

    def __call__(self, inputs):
        return [neuron(inputs) for neuron in self.neurons]

    def parameters(self):
        params = []
        for neuron in self.neurons:
            params.extend(neuron.parameters())
        return params


class MLP(Module):

    def __init__(self, input_size, output_sizes):
        self.layers = []
        for output_size in output_sizes:
            self.layers.append(Layer(input_size, output_size))
            input_size = output_size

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

    def zero_grad(self):
        for p in self.parameters():
            p.gradient = 0
