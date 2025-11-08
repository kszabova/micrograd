import math


class Value:

    def __init__(self, data):
        self.data = data
        self.parents = None
        self.gradient = 0.0
        self.local_backward = lambda: None

    def __repr__(self):
        return f"Value({self.data})"

    def __add__(self, other: "Value"):
        res = Value(self.data + other.data)
        res.parents = (self, other)

        def backward():
            self.gradient += res.gradient
            other.gradient += res.gradient
        res.local_backward = backward

        return res

    def __mul__(self, other: "Value"):
        res =  Value(self.data * other.data)
        res.parents = (self, other)

        def backward():
            self.gradient += other.data
            other.gradient += self.data
        res.local_backward = backward

        return res

    def __pow__(self, power: int | float):
        res = Value(self.data ** power)
        res.parents = (self,)

        def backward():
            self.gradient += power * (self.data ** (power - 1)) * res.gradient
        res.local_backward = backward

        return res

    def exp(self):
        res = Value(math.exp(self.data))
        res.parents = (self,)

        def backward():
            self.gradient += res.data

        res.local_backward = backward
        return res
