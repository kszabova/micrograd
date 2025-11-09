import pytest
import math

from src.engine import Value


def test_op_neg():
    val = Value(5)
    res = -val
    assert res.data == -5

def test_op_add():
    val1 = Value(5)
    val2 = Value(10)
    res = val1 + val2
    assert res.data == 15

def test_op_sub():
    val1 = Value(8)
    val2 = Value(3)
    res = val1 - val2
    assert res.data == 5

def test_op_mul():
    val1 = Value(5)
    val2 = Value(10)
    res = val1 * val2
    assert res.data == 50

def test_op_pow():
    val1 = Value(2)
    val2 = 4
    res = val1 ** val2
    assert res.data == 16

def test_op_exp():
    val = Value(2)
    res = val.exp()
    assert math.isclose(res.data, math.e ** 2)

def test_op_log():
    val = Value(math.e ** 2)
    res = val.ln()
    assert res.data == 2

def test_op_relu_pos():
    val = Value(2)
    res = val.relu()
    assert res.data == 2

def test_op_relu_neg():
    val = Value(-2)
    res = val.relu()
    assert res.data == 0

def test_op_relu_zero():
    val = Value(0)
    res = val.relu()
    assert res.data == 0.0

def test_parents_add():
    val1 = Value(5)
    val2 = Value(10)
    res = val1 + val2
    assert len(res.parents) == 2
    assert res.parents[0] is val1
    assert res.parents[1] is val2

def test_parents_mul():
    val1 = Value(5)
    val2 = Value(10)
    res = val1 * val2
    assert len(res.parents) == 2
    assert res.parents[0] is val1
    assert res.parents[1] is val2

def test_parents_pow():
    val1 = Value(2)
    val2 = 4
    res = val1 ** val2
    assert len(res.parents) == 1
    assert res.parents[0] is val1

def test_gradient_neg():
    val = Value(5)
    res = -val
    res.gradient = 1.0
    res._backward()
    assert val.gradient == -1

def test_gradient_add():
    val1 = Value(5)
    val2 = Value(10)
    res = val1 + val2
    res.gradient = 1.0
    res._backward()
    assert val1.gradient == 1.0
    assert val2.gradient == 1.0

def test_gradient_sub():
    val1 = Value(8)
    val2 = Value(3)
    res = val1 - val2
    res.backward()
    assert val1.gradient == 1
    assert val2.gradient == -1

def test_gradient_mul():
    val1 = Value(5)
    val2 = Value(10)
    res = val1 * val2
    res.gradient = 1.0
    res._backward()
    assert val1.gradient == 10.0
    assert val2.gradient == 5.0

def test_gradient_pow():
    val1 = Value(2)
    val2 = 4
    res = val1 ** val2
    res.gradient = 1.0
    res._backward()
    assert val1.gradient == 32

def test_gradient_exp():
    val = Value(2)
    res = val.exp()
    res.gradient = 1.0
    res._backward()
    assert math.isclose(val.gradient, res.data)

def test_gradient_ln():
    val = Value(2)
    res = val.ln()
    res.gradient = 1.0
    res._backward()
    assert val.gradient == 1/2

def test_gradient_relu_pos():
    val = Value(2)
    res = val.relu()
    res.gradient = 1.0
    res._backward()
    assert val.gradient == 1.0

def test_gradient_relu_neg():
    val = Value(-2)
    res = val.relu()
    res.gradient = 1.0
    res._backward()
    assert val.gradient == 0.0

def test_gradient_relu_zero():
    val = Value(0)
    res = val.relu()
    res.gradient = 1.0
    res._backward()
    assert val.gradient == 0.0

def test_gradient_expression():
    a = Value(2)
    b = Value(3)
    c = Value(4)
    d = Value(5)

    ab = a * b
    cd = c * d
    res = ab + cd

    res.gradient = 1.0
    res._backward()
    cd._backward()
    ab._backward()

    assert a.gradient == 3.0
    assert b.gradient == 2.0
    assert c.gradient == 5.0
    assert d.gradient == 4.0

def test_gradient_multiexp():
    a = Value(2)
    b = Value(3)
    c = Value(4)

    ab = a * b
    bc = c * b
    ab_plus_bc = ab + bc
    res = ab_plus_bc + a

    res.gradient = 1.0
    res._backward()
    ab_plus_bc._backward()
    ab._backward()
    bc._backward()

    assert a.gradient == b.data + 1.0
    assert b.gradient == a.data + c.data
    assert c.gradient == b.data

def test_gradient_multiexp_backward():
    a = Value(2)
    b = Value(3)
    c = Value(4)

    ab = a * b
    bc = c * b
    ab_plus_bc = ab + bc
    res = ab_plus_bc + a

    res.backward()

    assert a.gradient == b.data + 1.0
    assert b.gradient == a.data + c.data
    assert c.gradient == b.data

def test_gradient_multiexp_neg_backward():
    a = Value(2)
    b = Value(3)
    c = Value(4)

    ab = a * b
    bc = c * b
    ab_minus_bc = ab - bc
    res = ab_minus_bc - a

    res.backward()

    assert a.gradient == b.data - 1.0
    assert b.gradient == a.data - c.data
    assert c.gradient == -b.data

def test_expression_linear():
    def f(x):
        return x ** 2 + 3 * x + 2

    x1 = Value(3)
    x2 = Value(-10)

    res1 = f(x1)
    res1.backward()
    assert x1.gradient == 9

    res2 = f(x2)
    res2.backward()
    assert x2.gradient == -17

def test_expression_exp():
    def f(x : Value):
        return x.exp() + x.ln()

    x1 = Value(10)

    res1 = f(x1)
    res1.backward()
    expected1 = math.exp(10) + 1 / 10
    assert math.isclose(x1.gradient, expected1)

def test_expression_relu():
    def f(x: Value):
        return (x-2).relu() ** 2

    x1 = Value(10)
    x2 = Value(-10)
    x3 = Value(2)

    res1 = f(x1)
    res1.backward()
    assert x1.gradient == 16

    res2 = f(x2)
    res2.backward()
    assert x2.gradient == 0

    res3 = f(x3)
    res3.backward()
    assert x3.gradient == 0
