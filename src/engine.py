import math


class Value:

    def __init__(self, data):
        self.data = data
        self.parents = None
        self.gradient = 0.0
        self._backward = lambda: None

    def __repr__(self):
        return f"Value({self.data})"

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        res = Value(self.data + other.data)
        res.parents = (self, other)

        def _backward():
            self.gradient += res.gradient
            other.gradient += res.gradient
        res._backward = _backward

        return res

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        res =  Value(self.data * other.data)
        res.parents = (self, other)

        def _backward():
            self.gradient += other.data * res.gradient
            other.gradient += self.data * res.gradient
        res._backward = _backward

        return res

    def __pow__(self, power: int | float):
        res = Value(self.data ** power)
        res.parents = (self,)

        def _backward():
            self.gradient += power * (self.data ** (power - 1)) * res.gradient
        res._backward = _backward

        return res

    def exp(self):
        res = Value(math.exp(self.data))
        res.parents = (self,)

        def _backward():
            self.gradient += res.data * res.gradient

        res._backward = _backward
        return res

    def ln(self):
        if self.data == 0:
            raise ValueError("Can't compute log for value 0.0")

        res = Value(math.log(self.data))
        res.parents = (self,)

        def _backward():
            self.gradient += 1 /  self.data * res.gradient

        res._backward = _backward
        return res

    def __neg__(self):
        return self * (-1)

    def __sub__(self, other):
        return self + (-other)

    def __radd__(self, other):
        return self + other

    def __rsub__(self, other):
        return self - other

    def __truediv__(self, other):
        return self * (other ** (-1))

    def __rmul__(self, other):
        return self * other

    def relu(self):
        res = Value(max(0, self.data))
        res.parents = (self,)

        def _backward():
            local_grad = 1 if res.data > 0 else 0
            self.gradient += local_grad * res.gradient

        res._backward = _backward
        return res

    def backward(self):

        topo_ordered: list[Value] = []
        visited = set()
        def build_topo_order(node: Value):
            if node not in visited:
                visited.add(node)
                for child in node.parents or []:
                    build_topo_order(child)
                topo_ordered.append(node)

        build_topo_order(self)

        self.gradient = 1
        for node in reversed(topo_ordered):
            node._backward()

