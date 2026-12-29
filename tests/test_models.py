import numpy as np
import pytest

from rightpick import models
from world import log_of, make

EVERYONE = np.arange(300)


@pytest.fixture(scope="module")
def world():
    liked, shown, _ = make()
    return liked, shown, log_of(liked, shown)


def test_nearest_videos_against_a_plain_loop(world):
    _, _, log = world
    y = log.liked.toarray()
    k = 7
    expected = np.zeros((300, 200))
    for j in range(200):
        like = np.array([0 if i == j else y[:, i] @ y[:, j]
                         / max(np.linalg.norm(y[:, i]) * np.linalg.norm(y[:, j]), 1e-12)
                         for i in range(200)])  # fmt: skip
        near = like >= np.sort(like)[-k] - 1e-12
        expected[:, j] = y[:, near] @ like[near]
    np.testing.assert_allclose(models.like_videos(log, k)(EVERYONE), expected, atol=1e-9)
    swapped = models.Log(log.shown.T.tocsr(), log.liked.T.tocsr())
    np.testing.assert_allclose(
        models.like_users(log, 9)(EVERYONE), models.like_videos(swapped, 9)(np.arange(200)).T
    )


def test_ease_against_separate_regressions(world):
    _, _, log = world
    y = log.liked.toarray()
    got = models.ease(log, 50)(EVERYONE)
    for j in (0, 13, 199):
        x = np.delete(y, j, axis=1)
        w = np.linalg.solve(x.T @ x + 50 * np.eye(199), x.T @ y[:, j])
        np.testing.assert_allclose(got[:, j], x @ w, atol=1e-8)


def test_factor_steps_against_plain_least_squares(world):
    _, shown, log = world
    y = log.liked.toarray()
    v = np.random.default_rng(1).normal(size=(200, 5))
    all_pairs = models._solve(log.liked, log.liked * 4.0, v, v.T @ v, 3.0, 2.0)
    some = models._solve(log.shown, log.liked, v, None, 1.0, 0.1)
    for u in (0, 40, 299):
        c = np.diag(1 + 3 * y[u])
        np.testing.assert_allclose(
            all_pairs[u], np.linalg.solve(v.T @ c @ v + 2 * np.eye(5), v.T @ c @ y[u]), atol=1e-8
        )
        s = v[shown[u]]
        np.testing.assert_allclose(
            some[u],
            np.linalg.solve(s.T @ s + 0.1 * len(s) * np.eye(5), s.T @ y[u][shown[u]]),
            atol=1e-8,
        )


@pytest.mark.parametrize("name", [n for n in models.FIELD if n not in ("chance", "most shown")])
def test_every_recommender_beats_chance_on_unseen_pairs(world, name):
    liked, shown, log = world
    score = models.FIELD[name](log)(EVERYONE)
    assert score.shape == (300, 200) and np.isfinite(score).all()
    score = np.where(shown, -np.inf, score)
    best = np.argsort(-score, axis=1)[:, :10]
    assert np.take_along_axis(liked, best, 1).mean() > 1.15 * liked[~shown].mean()


def test_people_and_videos_without_views_are_allowed():
    liked, shown, _ = make(60, 40)
    shown[5] = False
    shown[:, 7] = False
    log = log_of(liked, shown)
    for name, build in models.FIELD.items():
        assert np.isfinite(build(log)(np.arange(60))).all(), name
