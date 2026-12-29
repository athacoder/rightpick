"""The recommenders. Each learns from the log and scores users against videos.

`shown` holds a 1 for every view in the training log, `liked` a 1 for every liked one.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import lapack
from scipy.sparse import csr_matrix

Matrix = NDArray[np.float64]
Ints = NDArray[np.int64]
Scorer = Callable[[Ints], Matrix]  # users to a row of scores each, one per video


@dataclass(frozen=True)
class Log:
    shown: csr_matrix
    liked: csr_matrix


def chance(log: Log, seed: int = 0) -> Scorer:
    noise = np.random.default_rng(seed).random(log.shown.shape)
    return lambda users: noise[users]


def _same_for_all(score: Matrix) -> Scorer:
    return lambda users: np.tile(score, (len(users), 1))


def most_shown(log: Log) -> Scorer:
    return _same_for_all(np.asarray(log.shown.sum(0)).ravel())


def best_rate(log: Log, doubt: float) -> Scorer:
    """Share of a video's views that were liked, pulled to the average by `doubt` views."""
    shown, liked = (np.asarray(m.sum(0)).ravel() for m in (log.shown, log.liked))
    return _same_for_all((liked + doubt * liked.sum() / shown.sum()) / (shown + doubt))


def _nearest(likeness: Matrix, k: int) -> Matrix:
    """Keep each column's k largest values, and any that tie with the last of them."""
    np.fill_diagonal(likeness, 0)
    if k < len(likeness):
        floor = -np.partition(-likeness, k - 1, axis=0)[k - 1]
        likeness[likeness < floor - 1e-12] = 0
    return likeness


def _cosine(m: csr_matrix) -> Matrix:
    """Cosine between the columns of m."""
    length = np.sqrt(np.asarray(m.multiply(m).sum(0)).ravel())
    both: Matrix = (m.T @ m).toarray()
    length[length == 0] = 1
    cosine: Matrix = both / length / length[:, None]
    return cosine


def like_videos(log: Log, k: int) -> Scorer:
    """Videos liked by the people who liked what this user liked."""
    weights = _nearest(_cosine(log.liked), k)
    return lambda users: np.asarray(log.liked[users] @ weights)


def like_users(log: Log, k: int) -> Scorer:
    """Videos liked by the users most like this one."""
    weights = _nearest(_cosine(log.liked.T.tocsr()), k)
    return lambda users: np.asarray((log.liked.T @ weights[:, users]).T)


def ease(log: Log, penalty: float) -> Scorer:
    """A linear model from liked videos to liked videos, solved at once (arXiv 1905.03375)."""
    gram = (log.liked.T @ log.liked).toarray()
    gram[np.diag_indices_from(gram)] += penalty
    # The matrix is symmetric, and both steps work in place: 10,000 videos are 0.9 GB.
    half, bad = lapack.dpotrf(gram.T, lower=1, clean=1, overwrite_a=1)
    weights, worse = lapack.dpotri(half, lower=1, overwrite_c=1)
    if bad or worse:
        raise np.linalg.LinAlgError("the penalty is too small")
    diagonal = np.diag(weights).copy()
    weights += np.tril(weights, -1).T
    weights /= -diagonal
    np.fill_diagonal(weights, 0)
    return lambda users: np.asarray(log.liked[users] @ weights)


def _solve(rows: csr_matrix, target: csr_matrix, other: Matrix, base: Matrix | None,
           extra: float, penalty: float) -> Matrix:  # fmt: skip
    """One half step of alternating least squares: a vector for every row.

    `rows` marks the pairs that count, `target` their values (same pairs or fewer). With `base`,
    every other pair counts too, as a 0 with weight 1.
    """
    size = other.shape[1]
    out = np.zeros((rows.shape[0], size))
    for i in range(rows.shape[0]):
        seen = rows.indices[rows.indptr[i] : rows.indptr[i + 1]]
        if len(seen) == 0:
            continue
        near = other[seen]
        left = extra * near.T @ near
        left[np.diag_indices(size)] += penalty * (1 if base is not None else len(seen))
        if base is not None:
            left += base
        a, b = target.indptr[i], target.indptr[i + 1]
        right = other[target.indices[a:b]].T @ target.data[a:b]
        out[i] = np.linalg.solve(left, right)
    return out


def factors(log: Log, size: int, extra: float = 10.0, penalty: float = 10.0, rounds: int = 8,
            seed: int = 0) -> Scorer:  # fmt: skip
    """Matrix factorisation that reads "not liked in the log" as a weak no (Hu et al., 2008)."""
    rng = np.random.default_rng(seed)
    videos = rng.normal(0, 0.1, (log.liked.shape[1], size))
    by_user, by_video = log.liked.tocsr(), log.liked.T.tocsr()
    for _ in range(rounds):
        users = _solve(by_user, by_user * (1 + extra), videos, videos.T @ videos, extra, penalty)
        videos = _solve(by_video, by_video * (1 + extra), users, users.T @ users, extra, penalty)
    return lambda chosen: users[chosen] @ videos.T


def shown_factors(log: Log, size: int, penalty: float, rounds: int = 8, seed: int = 0,
                  doubt: float = 20.0) -> Scorer:  # fmt: skip
    """Matrix factorisation over shown pairs only: would they like it, if they saw it?

    It fits what is left after the video's and the user's own like rates.
    """
    rate = best_rate(log, doubt)(np.array([0]))[0]
    shown, liked = log.shown.tocsr(), log.liked.tocsr()
    views = np.asarray(shown.sum(1)).ravel()
    lift = (np.asarray(liked.sum(1)).ravel() - shown @ rate) / (views + doubt)
    left = shown.copy()
    user = np.repeat(np.arange(shown.shape[0]), np.diff(shown.indptr))
    left.data = np.asarray(liked[user, shown.indices]).ravel() - rate[shown.indices] - lift[user]
    other = left.T.tocsr()
    rng = np.random.default_rng(seed)
    videos = rng.normal(0, 0.1, (shown.shape[1], size))
    for _ in range(rounds):
        users = _solve(left, left, videos, None, 1.0, penalty)
        videos = _solve(other, other, users, None, 1.0, penalty)
    return lambda chosen: rate + lift[chosen, None] + users[chosen] @ videos.T


FIELD: dict[str, Callable[[Log], Scorer]] = {
    "chance": chance,
    "most shown": most_shown,
    "best rate, doubt 20": lambda log: best_rate(log, 20),
    "best rate, doubt 200": lambda log: best_rate(log, 200),
    "like videos, 20": lambda log: like_videos(log, 20),
    "like videos, 200": lambda log: like_videos(log, 200),
    "like users, 50": lambda log: like_users(log, 50),
    "like users, 500": lambda log: like_users(log, 500),
    "ease, 100": lambda log: ease(log, 100),
    "ease, 1000": lambda log: ease(log, 1000),
    "factors, 16": lambda log: factors(log, 16),
    "factors, 64": lambda log: factors(log, 64),
    "shown factors, 8": lambda log: shown_factors(log, 8, 0.01),
    "shown factors, 32": lambda log: shown_factors(log, 32, 0.03),
}
