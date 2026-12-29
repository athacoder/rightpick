"""A small made-up app where everyone's taste is known."""

import numpy as np
from scipy.sparse import csr_matrix

from rightpick.data import Views
from rightpick.models import Log


def make(users=300, videos=200, seed=0, pull=1.5):
    """Taste comes from hidden groups. The app shows some videos far more often than others,
    and `pull` sets how strongly."""
    rng = np.random.default_rng(seed)
    a, b = rng.normal(size=(users, 4)), rng.normal(size=(videos, 4))
    chance = 1 / (1 + np.exp(1.2 - a @ b.T - rng.normal(0, 0.5, videos)))
    liked = rng.random((users, videos)) < chance
    often = np.exp(pull * rng.normal(size=videos))
    often = np.minimum(0.25 * often / often.mean(), 0.95)
    shown = rng.random((users, videos)) < often
    return liked, shown, often


def log_of(liked, shown):
    return Log(csr_matrix(shown.astype(float)), csr_matrix((shown & liked).astype(float)))


def views_of(liked, shown):
    user, video = np.nonzero(shown)
    n = len(user)
    return (Views(user, video, np.full(n, 1e4), liked[user, video] * 1.0, np.arange(n) * 1.0),
            liked[user, video])  # fmt: skip
