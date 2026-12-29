"""Ways to pick a recommender, and what a wrong pick loses.

Every way ends in one number per recommender; the largest is picked. Quality is always the
share of a recommender's top videos that the user liked.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .data import Bools, Floats, Ints, Truth, Views
from .models import Scorer

Rng = np.random.Generator
TOP = 10
TOLERANCE = 0.02  # a pick is wrong when it loses more than this share of the best quality


def top(scorer: Scorer, users: Ints, videos: Ints, seen: Callable[[Ints], Bools] | None = None,
        batch: int = 512) -> Ints:  # fmt: skip
    """Each user's TOP videos, as places in `videos`. Equal scores are ordered by chance.

    `seen` marks, for some users, the videos of the whole catalogue that they must not get.
    """
    luck = np.random.default_rng(0)
    out = np.empty((len(users), TOP), dtype=np.int64)
    for i in range(0, len(users), batch):
        some = users[i : i + batch]
        score = scorer(some).astype(np.float64)
        if seen is not None:
            score[seen(some)] = -np.inf
        score = -score[:, videos]
        chance = luck.random(score.shape)
        last = np.partition(score, TOP - 1)[:, TOP - 1]
        for j, row in enumerate(score):
            near = np.flatnonzero(row <= last[j])
            out[i + j] = near[np.lexsort((chance[j, near], row[near]))[:TOP]]
    return out


# ---- free: read it off the log -------------------------------------------------------------


@dataclass(frozen=True)
class LogTest:
    """Per user and recommender, what the later log says about the top videos."""

    hits: Floats  # liked views in the top list
    weighted: Floats  # the same, each divided by how often its video is shown
    found: Floats  # views in the top list, liked or not

    @staticmethod
    def of(lists: Ints, users: Ints, later: Views, liked: Bools, videos: int) -> LogTest:
        """`lists` is recommenders x users x TOP and holds video ids."""
        place = np.full(max(later.user.max(), users.max()) + 1, -1)
        place[users] = np.arange(len(users))
        row = place[later.user]
        keep = row >= 0
        pair = row[keep] * videos + later.video[keep]
        order = np.argsort(pair)
        pair, good = pair[order], liked[keep][order]
        often = np.bincount(later.video[keep], minlength=videos) / len(users)
        code = np.arange(len(users))[None, :, None] * videos + lists
        at = np.minimum(np.searchsorted(pair, code), len(pair) - 1)
        shown = pair[at] == code
        hit = shown & good[at]
        rare = np.where(hit, 1 / np.maximum(often[lists], 1e-12), 0)
        return LogTest(hit.sum(2) * 1.0, rare.sum(2), shown.sum(2) * 1.0)

    def scores(self, users: Ints | None = None) -> dict[str, Floats]:
        some = slice(None) if users is None else users
        hits, found = self.hits[:, some], self.found[:, some]
        size = hits.shape[1] * TOP
        return {
            "hits": hits.sum(1) / size,
            "reweighted": self.weighted[:, some].sum(1) / size,
            "replay": hits.sum(1) / np.maximum(found.sum(1), 1),
        }


# ---- paid: show videos on purpose ----------------------------------------------------------


@dataclass(frozen=True)
class Contest:
    """Some recommenders and every pair of user and video that any of them would show."""

    lists: Ints  # recommenders x users x TOP, places in truth.videos
    liked: Bools  # the same shape
    member: Floats  # pairs x recommenders, 1 where the pair is in the list
    good: Floats  # liked, per pair
    all_pairs: int  # users x videos

    @staticmethod
    def of(lists: Ints, truth: Truth) -> Contest:
        users = np.arange(lists.shape[1])[None, :, None]
        count = len(truth.videos)
        code, where = np.unique(users * count + lists, return_inverse=True)
        member = np.zeros((len(code), len(lists)))
        which = np.broadcast_to(np.arange(len(lists))[:, None, None], lists.shape)
        member[where.reshape(lists.shape), which] = 1
        good = truth.liked.ravel()[code].astype(np.float64)
        return Contest(lists, truth.liked[users, lists], member, good, truth.liked.size)

    @property
    def quality(self) -> Floats:
        return np.asarray(self.liked.mean((1, 2)))

    def _rate(self, picked: Ints) -> Floats:
        shown = self.member[picked]
        good = self.good[picked]
        count = shown.sum(0)
        # A recommender none of whose videos were shown gets the average, not a zero.
        middle = good.mean() if len(good) else 0.0
        return np.asarray(np.where(count > 0, good @ shown / np.maximum(count, 1), middle))

    def random_traffic(self, shown: int, rng: Rng) -> Floats:
        """Show random videos to random users; only those in someone's top list say anything."""
        size = len(self.good)
        useful = rng.hypergeometric(size, self.all_pairs - size, shown)
        return self._rate(rng.choice(size, useful, replace=False, shuffle=False))

    def pooled(self, shown: int, rng: Rng) -> Floats:
        """Show random videos out of all the top lists together; one view serves every list."""
        size = len(self.good)
        return self._rate(rng.choice(size, min(shown, size), replace=False, shuffle=False))

    def ab_test(self, shown: int, rng: Rng) -> Floats:
        """Give each user one recommender's whole list."""
        arms, users, _ = self.liked.shape
        some = rng.permutation(users)[: max(shown // TOP, arms)]
        arm = np.arange(len(some)) % arms
        good = self.liked[arm, some].mean(1)
        return np.asarray(np.bincount(arm, good) / np.bincount(arm))

    def most(self, way: str) -> int:
        """The most videos this way can show before it runs out of users or pairs."""
        users = self.liked.shape[1]
        limit = {
            "random traffic": self.all_pairs,
            "pooled": len(self.good),
            "A/B test": users * TOP,
        }
        return int(limit[way])


PAID: dict[str, Callable[[Contest, int, Rng], Floats]] = {
    "random traffic": Contest.random_traffic,
    "A/B test": Contest.ab_test,
    "pooled": Contest.pooled,
}


# ---- what a pick is worth ------------------------------------------------------------------


@dataclass(frozen=True)
class Outcome:
    wrong: float  # how often the pick is wrong
    loss: float  # average share of the best quality lost


def outcome(quality: Floats, scores: Floats, rng: Rng) -> Outcome:
    """`scores` is draws x recommenders. Equal scores are settled by a coin."""
    pick = np.lexsort((rng.random(scores.shape), -scores))[:, 0]
    loss = 1 - quality[pick] / quality.max()
    return Outcome(float((loss > TOLERANCE).mean()), float(loss.mean()))


def price(contest: Contest, way: str, sizes: list[int], draws: int, seed: int) -> list[Outcome]:
    quality = contest.quality
    out = []
    for shown in sizes:
        rng = np.random.default_rng([seed, shown])
        scores = np.array([PAID[way](contest, shown, rng) for _ in range(draws)])
        out.append(outcome(quality, scores, rng))
    return out


def enough(sizes: list[int], outcomes: list[Outcome], wrong: float = 0.05) -> int | None:
    """The fewest shown videos from which on the pick is wrong at most this often."""
    best = None
    for shown, o in sorted(zip(sizes, outcomes, strict=True), key=lambda pair: -pair[0]):
        if o.wrong > wrong:
            break
        best = shown
    return best
