import pytest

from src.engine import Value

def test_op_add():
    val1 = Value(5)
    val2 = Value(10)
    res = val1 + val2
    assert res.data == 15

def test_op_mul():
    val1 = Value(5)
    val2 = Value(10)
    res = val1 * val2
    assert res.data == 50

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
