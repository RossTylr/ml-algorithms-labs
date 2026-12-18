"""shared.methods.autodiff — reverse-mode automatic differentiation on a computational graph of single numbers (module
15, Neural Network Foundations, 15.02.01): every sum, product, squeeze and logarithm becomes a node that remembers its
inputs and its local slope to each; one backward pass then gives the slope of the output for every node, by the chain
rule.

This is the generic route. shared.methods.networks.mlp_loss_grad is the hand-derived one: the same slopes, worked out on
paper for a network of σ layers and written as matrix formulas. The two must agree; 15.02.01 checks that they do.

Conventions. A network is in the networks.py format, a list of layers [W, b] with W of shape (starts, in, out) and b
(starts, 1, out); graph_loss and graph_grad read the first network (start 0) only. Values are NumPy float64, so a
logarithm of 0 is −inf and 0·inf is nan, as in any floating-point autograd, rather than a Python exception.

Cost: a graph of N nodes and E edges costs O(N + E) to build and O(N + E) to differentiate; it is held whole in memory."""
from __future__ import annotations

import numpy as np

from .networks import mlp_init

__all__ = ["Node", "backward", "graph_loss", "graph_grad", "graph_fit"]

SEED = 42

_F = np.float64


class Node:
    """One number in a computational graph: its value, the nodes it was made from with the local slope to each, and,
    after backward, the slope of the final output with respect to it (grad).

    🗣️ Plain: a referral chain. Each step writes down what it received and how strongly its own answer moves when that
    input moves (its *local slope*: move the input a little, the answer moves this many times as much). Nobody needs to
    know the whole chain. To find how much the final answer depends on the first step, walk back along the chain and
    multiply the local slopes you meet; where two routes lead back to the same step, add them. That is the chain rule.
    💻 Developer: Node(value) is a leaf (a weight); a + b, a − b, a·b, −a (numbers are wrapped as leaves), a.sigmoid()
    and a.log() return new nodes holding ((parent, local slope), …). Each operation is O(1) time and memory. backward
    fills .grad.
    🔬 Technical: a node v = f(u₁, …, u_k) stores ∂f/∂u_i at the forward values. Reverse mode computes the adjoint
    v̄ = ∂L/∂v and pushes ū_i += v̄·∂f/∂u_i in reverse topological order (Linnainmaa 1970; Rumelhart, Hinton and
    Williams 1986, eqs 4–7). Local slopes: + gives 1, 1; a·b gives b, a; σ(z) gives σ(z)(1 − σ(z)); log u gives 1/u.

    Hand-derived: a = 2, b = 3, c = a·b + a = 8; backward gives ∂c/∂a = b + 1 = 4 (two routes, added) and ∂c/∂b = a = 2.
    Node(0).sigmoid() is 0.5 with local slope 0.25; Node(0.5).log() is −0.693147 with local slope 2.
    """

    __slots__ = ("value", "parents", "grad", "op")

    def __init__(self, value, parents: tuple = (), op: str = "leaf"):
        self.value, self.parents, self.grad, self.op = _F(value), parents, _F(0.0), op

    def __repr__(self) -> str:
        return f"Node({self.value:.6g}, op={self.op!r}, grad={self.grad:.6g})"

    def __add__(self, other):
        other = _node(other)
        return Node(self.value + other.value, ((self, _F(1.0)), (other, _F(1.0))), "+")

    __radd__ = __add__

    def __mul__(self, other):
        other = _node(other)
        return Node(self.value * other.value, ((self, other.value), (other, self.value)), "×")

    __rmul__ = __mul__

    def __neg__(self):
        return Node(-self.value, ((self, _F(-1.0)),), "−")

    def __sub__(self, other):
        return self + (-_node(other))

    def __rsub__(self, other):
        return _node(other) + (-self)

    def sigmoid(self):
        with np.errstate(over="ignore"):
            s = 1.0 / (1.0 + np.exp(-self.value))
        return Node(s, ((self, s * (1.0 - s)),), "σ")

    def log(self):
        with np.errstate(divide="ignore", invalid="ignore"):
            return Node(np.log(self.value), ((self, _F(1.0) / self.value),), "log")


def _node(x) -> Node:
    return x if isinstance(x, Node) else Node(x, (), "const")


def backward(out: Node, accumulate: bool = True) -> list:
    """Fill every node's grad with the slope of `out` with respect to it, by one pass from `out` back to the leaves.

    🗣️ Plain: start at the final answer, whose slope with respect to itself is 1. Hand each input its share: your slope
    times the local slope that joins you. A node waits until every node that uses it has handed back its share, then
    passes the total on. One walk back gives the slope for every weight at once.
    💻 Developer: order = reverse topological sort of the graph (iterative depth-first search, no recursion limit);
    zero every grad; out.grad = 1; for v in order: for (u, d) in v.parents: u.grad += v.grad·d. Returns the order, so
    len(order) is the number of nodes. O(N + E) time, O(N) memory. accumulate=False writes u.grad = v.grad·d instead
    of adding: the classic hand-written bug that keeps one route to a node and drops the others, kept so that a
    gradient check can be shown catching it.
    🔬 Technical: processing nodes in reverse topological order guarantees v̄ is complete before it is propagated, so
    ū = Σ over children v of v̄·∂v/∂u is the total derivative ∂out/∂u (the multivariate chain rule). The cost is a
    small constant times one forward evaluation, whatever the number of leaves (Baur and Strassen 1983). Floating point
    follows IEEE rules: an infinite local slope times a zero one gives nan.

    Hand-derived: x = 0.5, y = x·x + x: backward gives ∂y/∂x = 2x + 1 = 2, over 3 nodes (x, x·x, the sum); calling it
    twice gives 2 again, not 4. With accumulate=False the last route written wins: x·x's second factor, slope 0.5.
    """
    order, seen, stack = [], set(), [(out, False)]
    while stack:
        v, done = stack.pop()
        if done:
            order.append(v)
            continue
        if id(v) in seen:
            continue
        seen.add(id(v))
        stack.append((v, True))
        stack.extend((u, False) for u, _ in v.parents if id(u) not in seen)
    order.reverse()
    for v in order:
        v.grad = _F(0.0)
    out.grad = _F(1.0)
    with np.errstate(invalid="ignore", over="ignore"):
        for v in order:
            for u, d in v.parents:
                u.grad = u.grad + v.grad * d if accumulate else v.grad * d
    return order


def graph_loss(layers, X, y, loss: str = "log") -> dict:
    """Build the computational graph of a σ network's loss on its patients, one node per number.

    🗣️ Plain: write the network out as a chain of small sums: each hidden neuron adds up its weighted inputs and
    squeezes the total to between 0 and 1, the output neuron does the same with the hidden answers, and the patient's
    error is scored from the output. Every weight is a starting point of the chain.
    💻 Developer: weights become leaf Nodes; for each patient, h_j = σ(b_j + Σ_i W_ij·h_i) layer by layer; "log" adds
    −log p if y = 1 else −log(1 − p), averaged over patients; "squared" adds ½(p − y)². Returns {'loss' (Node),
    'weights' ([[W, b], …] as object arrays of Nodes, without the starts axis), 'p' (chances)}. O(n·Σ in·out) nodes.
    🔬 Technical: the same f(x) = σ(v·σ(Wᵀx + b) + c) as networks.mlp_forward, but composed from +, ×, σ and log only,
    with no fused formula: the log loss is log∘σ, so its slope is (1/p)·p(1 − p) taken as a product of two local slopes,
    not simplified to p − y.

    Hand-derived: one hidden neuron with every weight 0 and the four XOR patients: every hidden answer and chance is
    0.5, and the log loss is ln 2 = 0.693147, as in networks.mlp_loss_grad.
    """
    X = np.asarray(X, float)
    X = X.reshape(-1, 1) if X.ndim == 1 else X
    y = np.asarray(y, float).ravel()
    weights = []
    for W, b in layers:
        W, b = np.asarray(W, float)[0], np.asarray(b, float)[0, 0]
        Wn = np.empty(W.shape, object)
        for idx in np.ndindex(W.shape):
            Wn[idx] = Node(W[idx])
        weights.append([Wn, np.array([Node(v) for v in b], object)])
    total, chances = Node(0.0, (), "const"), []
    for x, t in zip(X, y):
        H = list(x)
        for Wn, bn in weights:
            H = [sum((Wn[i, j] * H[i] for i in range(len(H))), bn[j]).sigmoid() for j in range(len(bn))]
        p = H[0]
        chances.append(p.value)
        if loss == "log":
            total = total + -(p.log() if t == 1 else (1 - p).log())
        elif loss == "squared":
            total = total + 0.5 * (p - t) * (p - t)
        else:
            raise ValueError(f"loss must be 'log' or 'squared', not {loss!r}")
    out = total * (1.0 / len(y)) if loss == "log" else total
    return {"loss": out, "weights": weights, "p": np.array(chances)}


def graph_grad(layers, X, y, loss: str = "log", accumulate: bool = True) -> dict:
    """The loss of a σ network and the slope of that loss for every weight, by building its graph and walking it back.

    🗣️ Plain: the slopes a hand-derived formula would give, found without anyone deriving them: build the chain of
    small sums, then pass the blame back along it once.
    💻 Developer: g = graph_loss(...); order = backward(g['loss'], accumulate); read each weight Node's grad into arrays
    shaped like the layers. Returns {'loss' (float), 'grads' ([[dW, db], …] with a leading starts axis of 1, as mlp_loss_grad),
    'p', 'nodes' (N), 'edges' (E)}. O(N + E) time and memory; in pure Python, so far slower per number than the NumPy
    formulas, though the count of operations is about the same.
    🔬 Technical: by the chain rule the result equals networks.mlp_loss_grad's δ recursion exactly in real arithmetic;
    in floating point they differ only by rounding, except where a local slope overflows (log of a chance that rounded
    to 0 or 1), where the graph gives inf or nan and the fused formula does not.

    Hand-derived: one patient x = 1, y = 1, a 1-1-1 network with W = 1, b = 0, V = 1, c = 0: h = σ(1) = 0.731059,
    p = σ(h) = 0.675038, dV = (p − 1)h = −0.237567, dW = (p − 1)·V·h(1 − h) = −0.063892, the same as mlp_loss_grad.
    """
    g = graph_loss(layers, X, y, loss)
    order = backward(g["loss"], accumulate)
    grads = [[np.vectorize(lambda n: n.grad, otypes=[float])(a)[None] for a in layer] for layer in g["weights"]]
    grads = [[dW, db[None]] for dW, db in grads]
    return {"loss": float(g["loss"].value), "grads": grads, "p": g["p"], "nodes": len(order),
            "edges": sum(len(v.parents) for v in order)}


def graph_fit(X, y, hidden=(4,), loss: str = "log", lr: float = 0.5, momentum: float = 0.9, n_sweeps: int = 100,
              accumulate: bool = True, seed: int = SEED) -> dict:
    """Train one σ network by full sweeps with momentum, taking every slope from its computational graph.

    🗣️ Plain: the same training as networks.mlp_fit, look at every past patient, move every weight a little against its
    slope, repeat, but with the slopes found by walking the graph back instead of from a formula someone derived.
    If the two routes give the same slopes, they must end at the same network.
    💻 Developer: layers = networks.mlp_init([d, *hidden, 1], 1, seed=seed) (Glorot start); per sweep out = graph_grad
    (…, accumulate); for every array v ← momentum·v − lr·g, w ← w + v: the steps of mlp_fit(how="momentum"), in the
    same order. Returns {'layers', 'loss' (n_sweeps + 1,): before the first sweep and after each}. Pure Python,
    O(n_sweeps·(N + E)): about 20 ms a sweep for 400 patients and four hidden neurons, against well under 1 ms for the
    NumPy formulas.
    🔬 Technical: heavy-ball momentum (Polyak 1964; eq. 9 of Rumelhart, Hinton and Williams 1986) on the mean log loss
    or on E = ½Σ(p − y)². With exact slopes the iterates equal mlp_fit's up to floating-point rounding, which the steps
    can amplify where the loss surface is unstable; with accumulate=False each weight sees one route only, so the step
    is not a descent direction of the loss and nothing guarantees it falls.

    Hand-derived: the four XOR patients, hidden (2,), 50 sweeps at rate 0.5: the weights equal those of
    networks.mlp_fit(how="momentum", lr=0.5) to 1e-12, and the loss history is the same; before the first sweep both
    give the loss of the same Glorot start.
    """
    X = np.asarray(X, float)
    X = X.reshape(-1, 1) if X.ndim == 1 else X
    layers = mlp_init([X.shape[-1], *hidden, 1], 1, None, False, seed)
    params = [a for layer in layers for a in layer]
    velocity, hist = [np.zeros_like(p) for p in params], []
    for t in range(n_sweeps + 1):
        out = graph_grad(layers, X, y, loss, accumulate)
        hist.append(out["loss"])
        if t == n_sweeps:
            break
        for p, v, g in zip(params, velocity, [g for layer in out["grads"] for g in layer]):
            v *= momentum
            v -= lr * g
            p += v
    return {"layers": layers, "loss": np.array(hist)}
