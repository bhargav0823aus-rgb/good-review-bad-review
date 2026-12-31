"""Logistic regression: give every word a number, add them up, and squash the total into a probability.

Training means finding good numbers. We start with zeros, measure how wrong the answers are, work out which
way to move each number to be less wrong, take a step, and repeat.
"""
import numpy as np


def sigmoid(z):
    """The S-curve. Big positive totals go to 1, big negative ones to 0, and 0 goes to exactly one half."""
    return np.where(z >= 0, 1 / (1 + np.exp(-np.abs(z))), np.exp(-np.abs(z)) / (1 + np.exp(-np.abs(z))))


def loss_and_gradient(w, b, X, y, shrink):
    """How wrong are we, and which way is down?

    The loss is -log(probability given to the right answer), averaged, plus a small charge for large numbers.
    All the calculus ends in something simple: the gradient is (guess - truth), handed back to the words that caused it.
    """
    z = X @ w + b
    loss = np.mean(np.logaddexp(0, z) - y * z) + shrink / 2 * w @ w
    error = sigmoid(z) - y
    return loss, X.T @ error / len(y) + shrink * w, error.mean()


def largest_safe_step(X, shrink, rounds=30, seed=0):
    """Steps that are too long jump right over the bottom of the valley. This finds the longest safe one.

    It depends on how sharply the loss can curve, which repeated multiplication (power iteration) finds.
    """
    v = np.random.default_rng(seed).normal(size=X.shape[1])
    for _ in range(rounds):
        v = X.T @ (X @ v)
        size = np.linalg.norm(v)
        v /= size
    return 1 / (0.25 * (size * 1.1 / X.shape[0] + 1) + shrink)


class LogisticRegression:
    def __init__(self, shrink=1e-4, steps=500, momentum=True):
        self.shrink, self.steps, self.momentum = shrink, steps, momentum

    def fit(self, X, y, w0=None):
        y = np.asarray(y, float)
        w = np.zeros(X.shape[1]) if w0 is None else np.array(w0, float)
        b, ahead_w, ahead_b = 0.0, w.copy(), 0.0
        step = largest_safe_step(X, self.shrink)
        self.history, self.path = [], [w.copy()] if len(w) <= 3 else None
        for t in range(1, self.steps + 1):
            loss, gw, gb = loss_and_gradient(ahead_w, ahead_b, X, y, self.shrink)
            new_w, new_b = ahead_w - step * gw, ahead_b - step * gb
            carry = (t - 1) / (t + 2) if self.momentum else 0  # like a ball, keep some of the last step's speed
            ahead_w, ahead_b = new_w + carry * (new_w - w), new_b + carry * (new_b - b)
            w, b = new_w, new_b
            self.history.append(loss)
            if self.path is not None:
                self.path.append(w.copy())
        self.w, self.b = w, b
        return self

    def probability(self, X):
        return sigmoid(X @ self.w + self.b)

    def predict(self, X):
        return self.probability(X) > 0.5


class NaiveBayes:
    """The same kind of model with numbers that come from counting, not from learning. Used for comparison."""

    def fit(self, X, y, extra=1.0):
        y = np.asarray(y, bool)
        pos, neg = np.asarray(X[y].sum(0)).ravel() + extra, np.asarray(X[~y].sum(0)).ravel() + extra
        self.w = np.log(pos / pos.sum()) - np.log(neg / neg.sum())
        self.b = np.log(y.sum() / (~y).sum())
        return self

    def predict(self, X):
        return X @ self.w + self.b > 0
