"""A tiny scalar automatic differentiation engine (Day 22), in the spirit of Andrej Karpathy's micrograd.

Every number is a ``Value`` that remembers (a) the numbers it was computed from and (b) a small
function that pushes gradient back to them. ``Value.backward()`` walks the recorded graph in
reverse topological order, applying the chain rule at every node.
"""

from __future__ import annotations

import itertools
import math
import random
from collections.abc import Callable, Iterable


class Value:
    """A scalar that records how it was computed so we can differentiate it."""

    def __init__(self, data: float, _children: Iterable[Value] = (), _op: str = "") -> None:
        self.data = float(data)
        self.grad = 0.0  # d(output)/d(self), filled in by backward()
        self._prev = tuple(_children)
        self._op = _op
        self._backward: Callable[[], None] = lambda: None

    def __repr__(self) -> str:
        return f"Value(data={self.data:.6g}, grad={self.grad:.6g})"

    # -- arithmetic: each op builds a new node and defines its local derivative ------------
    def __add__(self, other: Value | float) -> Value:
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), "+")

        def _backward() -> None:
            # d(a+b)/da = 1 and d(a+b)/db = 1. "+=" because a node may be used many times.
            self.grad += out.grad
            other.grad += out.grad

        out._backward = _backward
        return out

    def __mul__(self, other: Value | float) -> Value:
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), "*")

        def _backward() -> None:
            self.grad += other.data * out.grad  # d(ab)/da = b
            other.grad += self.data * out.grad  # d(ab)/db = a

        out._backward = _backward
        return out

    def __pow__(self, exponent: float) -> Value:
        if not isinstance(exponent, (int, float)):
            raise TypeError("only int/float exponents are supported")
        out = Value(self.data**exponent, (self,), f"**{exponent}")

        def _backward() -> None:
            self.grad += exponent * self.data ** (exponent - 1) * out.grad

        out._backward = _backward
        return out

    def exp(self) -> Value:
        out = Value(math.exp(self.data), (self,), "exp")

        def _backward() -> None:
            self.grad += out.data * out.grad  # d(e^a)/da = e^a

        out._backward = _backward
        return out

    def log(self) -> Value:
        out = Value(math.log(self.data), (self,), "log")

        def _backward() -> None:
            self.grad += out.grad / self.data

        out._backward = _backward
        return out

    def tanh(self) -> Value:
        t = math.tanh(self.data)
        out = Value(t, (self,), "tanh")

        def _backward() -> None:
            self.grad += (1.0 - t * t) * out.grad

        out._backward = _backward
        return out

    def relu(self) -> Value:
        out = Value(max(self.data, 0.0), (self,), "relu")

        def _backward() -> None:
            self.grad += (out.data > 0) * out.grad

        out._backward = _backward
        return out

    def sigmoid(self) -> Value:
        s = 1.0 / (1.0 + math.exp(-self.data)) if self.data >= 0 else (
            math.exp(self.data) / (1.0 + math.exp(self.data))
        )
        out = Value(s, (self,), "sigmoid")

        def _backward() -> None:
            self.grad += s * (1.0 - s) * out.grad

        out._backward = _backward
        return out

    # -- operators built from the primitives above ------------------------------------------
    def __neg__(self) -> Value:
        return self * -1.0

    def __sub__(self, other: Value | float) -> Value:
        return self + (-other)

    def __rsub__(self, other: float) -> Value:
        return Value(other) + (-self)

    def __radd__(self, other: float) -> Value:
        return self + other

    def __rmul__(self, other: float) -> Value:
        return self * other

    def __truediv__(self, other: Value | float) -> Value:
        other = other if isinstance(other, Value) else Value(other)
        return self * other**-1

    def __rtruediv__(self, other: float) -> Value:
        return Value(other) * self**-1

    # -- the backward pass ------------------------------------------------------------------
    def topological_order(self) -> list[Value]:
        """Nodes ordered so every node appears after everything it depends on (iterative DFS)."""
        order: list[Value] = []
        visited: set[int] = set()
        stack: list[tuple[Value, bool]] = [(self, False)]
        while stack:
            node, children_done = stack.pop()
            if children_done:
                order.append(node)
                continue
            if id(node) in visited:
                continue
            visited.add(id(node))
            stack.append((node, True))
            stack.extend((child, False) for child in node._prev)
        return order

    def backward(self) -> None:
        """Fill ``.grad`` on every node that contributed to this value."""
        order = self.topological_order()
        for node in order:
            node.grad = 0.0
        self.grad = 1.0  # d(self)/d(self)
        for node in reversed(order):
            node._backward()


# -- a small neural network library built only from Value ---------------------------------------


class Module:
    def parameters(self) -> list[Value]:
        return []

    def zero_grad(self) -> None:
        for p in self.parameters():
            p.grad = 0.0


class Neuron(Module):
    def __init__(self, n_in: int, activation: str | None, rng: random.Random) -> None:
        scale = math.sqrt(2.0 / n_in)
        self.w = [Value(rng.gauss(0.0, scale)) for _ in range(n_in)]
        self.b = Value(0.0)
        self.activation = activation

    def __call__(self, x: list[Value]) -> Value:
        z = sum((wi * xi for wi, xi in zip(self.w, x, strict=True)), self.b)
        if self.activation == "relu":
            return z.relu()
        if self.activation == "tanh":
            return z.tanh()
        return z  # linear output (a logit)

    def parameters(self) -> list[Value]:
        return [*self.w, self.b]


class Layer(Module):
    def __init__(self, n_in: int, n_out: int, activation: str | None, rng: random.Random) -> None:
        self.neurons = [Neuron(n_in, activation, rng) for _ in range(n_out)]

    def __call__(self, x: list[Value]) -> list[Value]:
        return [n(x) for n in self.neurons]

    def parameters(self) -> list[Value]:
        return [p for n in self.neurons for p in n.parameters()]


class MLP(Module):
    """Multilayer perceptron of scalar ``Value`` neurons, e.g. ``MLP([2, 8, 8, 1])``."""

    def __init__(self, sizes: list[int], activation: str = "relu", seed: int = 0) -> None:
        rng = random.Random(seed)
        last = len(sizes) - 2
        self.layers = [
            Layer(n_in, n_out, activation if i < last else None, rng)
            for i, (n_in, n_out) in enumerate(itertools.pairwise(sizes))
        ]

    def __call__(self, x: list[float | Value]) -> list[Value]:
        h = [xi if isinstance(xi, Value) else Value(xi) for xi in x]
        for layer in self.layers:
            h = layer(h)
        return h

    def parameters(self) -> list[Value]:
        return [p for layer in self.layers for p in layer.parameters()]


def bce_with_logits(logit: Value, y: int) -> Value:
    """Binary cross-entropy for one example, written with the stable log(1 + e^z) form.

    loss = log(1 + e^z) - y * z. (Day 10 derived this; it equals -[y log p + (1-y) log(1-p)].)
    """
    return (1.0 + logit.exp()).log() - logit * float(y)


def mean_loss(model: MLP, xs: list[list[float]], ys: list[int]) -> Value:
    total = sum((bce_with_logits(model(x)[0], y) for x, y in zip(xs, ys, strict=True)), Value(0.0))
    return total * (1.0 / len(xs))


def accuracy(model: MLP, xs: list[list[float]], ys: list[int]) -> float:
    hits = sum((model(x)[0].data > 0) == bool(y) for x, y in zip(xs, ys, strict=True))
    return hits / len(xs)
