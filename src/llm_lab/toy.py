"""Tiny networks with numbers small enough to check by hand: the training ideas of Part 1 before the real model.

Everything here is NumPy only and deterministic (fixed seeds), so the same numbers appear on screen and in tests.

a. one neuron: weighted sum + bias + sigmoid (should I take an umbrella?)
b. a straight line learned by gradient descent (six houses: size → price)
c. gradient descent on one weight: the loss bowl and the steps down it
d. backpropagation by hand through a two-weight chain
e. a 2-8-1 network that learns a circle from 120 points
"""

from __future__ import annotations

from typing import Any

import numpy as np

# --- a. one neuron -------------------------------------------------------------------------------------------------
UMBRELLA_WEIGHTS = (1.2, 0.8, -1.5)  # cloudy, humid, sunny
UMBRELLA_BIAS = -0.5
UMBRELLA_DAYS = {  # (cloudy, humid, sunny)
    "grey": (0.9, 0.7, 0.2),
    "sunny": (0.1, 0.2, 0.9),
    "unsure": (0.5, 0.5, 0.5),
    "storm": (1.0, 0.9, 0.0),
}


def sigmoid(z: Any) -> Any:
    """Squash any number into (0, 1): 1 / (1 + e^-z)."""
    return 1.0 / (1.0 + np.exp(-z))


def neuron(x: tuple[float, ...], w: tuple[float, ...] = UMBRELLA_WEIGHTS, b: float = UMBRELLA_BIAS) -> dict[str, Any]:
    """One neuron: every product, the weighted sum plus bias, and the sigmoid output."""
    products = [round(xi * wi, 4) for xi, wi in zip(x, w)]
    z = sum(xi * wi for xi, wi in zip(x, w)) + b
    return {
        "x": list(x),
        "w": list(w),
        "b": b,
        "products": products,
        "z": round(z, 4),
        "out": round(float(sigmoid(z)), 4),
    }


# --- b. a straight line learned by gradient descent ----------------------------------------------------------------
HOUSE_SIZE = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
HOUSE_PRICE = (2.1, 2.9, 4.2, 4.8, 6.1, 7.0)


def fit_line(lr: float = 0.01, epochs: int = 1500, keep: tuple[int, ...] = (0, 2, 5, 15, 50, 1500)) -> dict[str, Any]:
    """Fit price = w·size + b with plain gradient descent on the mean squared error; record chosen epochs.

    Each record holds w, b and the loss *before* that epoch's update, so epoch 0 is the untrained line.
    """
    x, y = np.array(HOUSE_SIZE), np.array(HOUSE_PRICE)
    w = b = 0.0
    snaps = []
    for epoch in range(epochs + 1):
        pred = w * x + b
        loss = float(np.mean((pred - y) ** 2))
        if epoch in keep:
            snaps.append({"epoch": epoch, "w": round(w, 3), "b": round(b, 3), "loss": round(loss, 3)})
        gw, gb = float(np.mean(2 * (pred - y) * x)), float(np.mean(2 * (pred - y)))
        w, b = w - lr * gw, b - lr * gb
    best_w, best_b = np.polyfit(x, y, 1)
    return {"lr": lr, "snapshots": snaps, "least_squares": [round(float(best_w), 3), round(float(best_b), 3)]}


# --- c. gradient descent on one weight -----------------------------------------------------------------------------
def descend_bowl(w0: float = 1.0, lr: float = 0.05, steps: int = 5, size: float = 2.0, price: float = 6.0) -> list:
    """One house, model price = w·size, loss (w·size − price)². Return (w, loss, slope) at each step."""
    out, w = [], w0
    for _ in range(steps + 1):
        loss = (w * size - price) ** 2
        slope = 2 * (w * size - price) * size
        out.append({"w": round(w, 3), "loss": round(loss, 3), "slope": round(slope, 3)})
        w -= lr * slope
    return out


# --- d. backpropagation through a two-weight chain -----------------------------------------------------------------
def backprop_chain(x: float = 2.0, w1: float = 0.5, w2: float = 3.0, target: float = 5.0) -> dict[str, float]:
    """Two weights in a chain: h = w1·x, y = w2·h, loss = (y − target)²; forward, then the chain rule back."""
    h = w1 * x
    y = w2 * h
    loss = (y - target) ** 2
    dy = 2 * (y - target)  # dloss/dy
    dh = dy * w2  # dloss/dh: the blame passed back through w2
    return {"x": x, "w1": w1, "w2": w2, "h": h, "y": y, "loss": loss, "dy": dy, "dh": dh, "dw2": dy * h, "dw1": dh * x}


# --- e. a small network learns a circle ----------------------------------------------------------------------------
def circle_points(n: int = 120, seed: int = 0) -> tuple[Any, Any]:
    """``n`` random points in the square [-1, 1]²; label 1 inside the circle that holds half the area."""
    rng = np.random.default_rng(seed)
    pts = rng.uniform(-1, 1, size=(n, 2))
    radius = np.sqrt(2 / np.pi)  # circle area = half of the square's area 4
    return pts, (np.hypot(pts[:, 0], pts[:, 1]) < radius).astype(float)


def train_circle(
    hidden: int = 8, steps: int = 600, lr: float = 2.0, seed: int = 0, keep: tuple[int, ...] = (0, 10, 30, 100, 600)
) -> dict[str, Any]:
    """Train a 2-``hidden``-1 network (tanh, then sigmoid) with full-batch gradient descent on cross-entropy.

    At each kept step record the accuracy and the predicted probability on a 16×16 grid over the square,
    which the video draws as the coloured background.
    """
    pts, lab = circle_points(seed=seed)
    rng = np.random.default_rng(seed + 1)
    w1, b1 = rng.normal(0, 1, (2, hidden)), np.zeros(hidden)
    w2, b2 = rng.normal(0, 1, (hidden, 1)), np.zeros(1)
    gx = np.linspace(-1, 1, 16)
    grid = np.array([[x, y] for y in gx[::-1] for x in gx])  # row 0 = top of the picture

    def forward(p: Any) -> tuple[Any, Any]:
        h = np.tanh(p @ w1 + b1)
        return h, sigmoid(h @ w2 + b2)[:, 0]

    snaps = []
    for step in range(steps + 1):
        h, out = forward(pts)
        if step in keep:
            acc = float(np.mean((out > 0.5) == (lab > 0.5)))
            snaps.append({"step": step, "accuracy": round(acc, 4), "grid": np.round(forward(grid)[1], 2).tolist()})
        d_out = (out - lab)[:, None] / len(lab)  # cross-entropy + sigmoid: gradient of the logit
        dw2, db2 = h.T @ d_out, d_out.sum(0)
        dh = (d_out @ w2.T) * (1 - h**2)
        dw1, db1 = pts.T @ dh, dh.sum(0)
        w1, b1, w2, b2 = w1 - lr * dw1, b1 - lr * db1, w2 - lr * dw2, b2 - lr * db2
    return {
        "weights": int(w1.size + b1.size + w2.size + b2.size),
        "points": [[round(a, 3), round(b, 3), int(c)] for (a, b), c in zip(pts.tolist(), lab.tolist())],
        "inside": int(lab.sum()),
        "lr": lr,
        "snapshots": snaps,
    }
