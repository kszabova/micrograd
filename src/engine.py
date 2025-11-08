import math


class Value:

    def __init__(self, data):
        self.data = data
        self.parents = None
        self.gradient = 0.0
        self.local_backward = lambda: None

    def __repr__(self):
        return f"Value({self.data})"

    def __neg__(self):
        res = Value(-self.data)
        res.parents = self

        def backward():
            self.gradient = res.gradient * -1
        res.local_backward = backward
        return res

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
            self.gradient += other.data * res.gradient
            other.gradient += self.data * res.gradient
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
            self.gradient += res.data * res.gradient

        res.local_backward = backward
        return res

    def ln(self):
        if self.data == 0:
            raise ValueError("Can't compute log for value 0.0")

        res = Value(math.log(self.data))
        res.parents = (self,)

        def backward():
            self.gradient += 1 /  self.data * res.gradient

        res.local_backward = backward
        return res
