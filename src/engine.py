
class Value:

    def __init__(self, data):
        self.data = data
        self.parents = None

    def __repr__(self):
        return f"Value({self.data})"

    def __add__(self, other: "Value"):
        res = Value(self.data + other.data)
        res.parents = (self, other)
        return res

    def __mul__(self, other: "Value"):
        res =  Value(self.data * other.data)
        res.parents = (self, other)
        return res
