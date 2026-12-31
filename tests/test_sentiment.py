import numpy as np
import pytest
from scipy import sparse

from sentiment.features import Features, pieces
from sentiment.groups import group_by_sentence
from sentiment.model import LogisticRegression, NaiveBayes, loss_and_gradient, sigmoid

RNG = np.random.default_rng(0)
X = sparse.csr_matrix((RNG.random((60, 6)) > 0.5).astype(float))
Y = (X @ np.array([2.0, -2, 1, 0, 0, -1]) + RNG.normal(size=60) > 0).astype(float)


def test_sigmoid():
    assert sigmoid(np.array([0.0]))[0] == 0.5
    assert sigmoid(np.array([1000.0, -1000.0])).tolist() == [1, 0]
    assert sigmoid(np.array([1.5]))[0] == pytest.approx(1 / (1 + np.exp(-1.5)))


def test_gradient_matches_small_nudges():
    w, b, eps = RNG.normal(size=6), 0.3, 1e-6
    _, gw, gb = loss_and_gradient(w, b, X, Y, 0.1)
    for i in range(6):
        e = np.eye(6)[i] * eps
        assert (loss_and_gradient(w + e, b, X, Y, 0.1)[0] - loss_and_gradient(w - e, b, X, Y, 0.1)[0]) / (2 * eps) == pytest.approx(gw[i], abs=1e-6)
    assert (loss_and_gradient(w, b + eps, X, Y, 0.1)[0] - loss_and_gradient(w, b - eps, X, Y, 0.1)[0]) / (2 * eps) == pytest.approx(gb, abs=1e-6)


def test_loss_goes_down_every_step_without_momentum():
    h = LogisticRegression(0.01, 200, momentum=False).fit(X, Y).history
    assert all(b <= a + 1e-12 for a, b in zip(h, h[1:])) and h[0] == pytest.approx(np.log(2))


def test_matches_scikit_learn():
    from sklearn.linear_model import LogisticRegression as Other
    mine = LogisticRegression(0.01, 5000).fit(X, Y)
    other = Other(alpha=0.01 * len(Y), tol=1e-10, max_iter=10_000).fit(X, Y)
    assert np.allclose(mine.w, other.coef_[0], atol=1e-3) and mine.b == pytest.approx(other.intercept_[0], abs=1e-3)


def test_naive_bayes_matches_scikit_learn():
    from sklearn.naive_bayes import MultinomialNB
    other = MultinomialNB().fit(X, Y)
    assert (NaiveBayes().fit(X, Y).predict(X) == other.predict(X)).all()


def test_features():
    assert pieces("Not good") == {"not", "good", "not good"} and pieces("Not good", pairs=False) == {"not", "good"}
    f = Features(at_least=2).fit(["good film", "good book", "bad film"])
    assert f.names == ["film", "good"]
    assert f.transform(["good good unknown", ""]).toarray().tolist() == [[0, 1], [0, 0]]


def test_snippets_of_one_sentence_share_a_group():
    g = group_by_sentence(["witty film", "a gorgeous , witty film", "the witty film", "gorgeous", "dull"])
    assert g[0] == g[1] == g[3] and len({g[1], g[2], g[4]}) == 3
    assert group_by_sentence(["it", "a bit"]) == [1, 0]  # whole words only
