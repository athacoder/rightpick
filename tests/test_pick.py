import numpy as np
import pytest

from rightpick import models, pick
from rightpick.data import Truth
from rightpick.pick import Contest, LogTest, Outcome
from world import log_of, make, views_of

NAMES = ["chance", "most shown", "best rate, doubt 20", "like videos, 20", "ease, 100"]


@pytest.fixture(scope="module")
def contest():
    liked, shown, _ = make()
    log = log_of(liked, shown)
    truth = Truth(np.arange(300), np.arange(200), liked, np.ones_like(liked))
    lists = np.array([pick.top(models.FIELD[n](log), truth.users, truth.videos) for n in NAMES])
    return Contest.of(lists, truth)


def test_top_lists():
    score = np.array([[0, 5.0, 1] + [0.1 * i for i in range(12)]])
    videos = np.arange(1, 15)
    got = pick.top(lambda u: score[u], np.array([0]), videos)[0]
    assert videos[got][0] == 1 and len(set(got)) == 10
    seen = np.zeros((1, 15), dtype=bool)
    seen[0, 1] = True
    assert 1 not in videos[pick.top(lambda u: score[u], np.array([0]), videos, lambda u: seen[u])]
    same = pick.top(lambda u: np.zeros((len(u), 50)), np.arange(2000), np.arange(50))
    assert np.bincount(same.ravel(), minlength=50).min() > 300  # no video wins by its number


@pytest.mark.parametrize("way", pick.PAID)
def test_paid_ways_are_right_on_average(contest, way):
    rng = np.random.default_rng(0)
    shown = {"random traffic": 6000, "A/B test": 1000, "pooled": 600}[way]
    draws = np.array([pick.PAID[way](contest, shown, rng) for _ in range(1500)])
    error = draws.std(0) / np.sqrt(len(draws))
    assert (np.abs(draws.mean(0) - contest.quality) < 4 * error + 0.002).all()


def test_showing_everything_gives_the_exact_quality(contest):
    rng = np.random.default_rng(0)
    for way in ("random traffic", "pooled"):
        got = pick.PAID[way](contest, contest.most(way), rng)
        np.testing.assert_allclose(got, contest.quality)


def test_more_shown_videos_mean_fewer_wrong_picks(contest):
    sizes = [100, 800, 3000]
    assert contest.quality.max() > 1.1 * np.sort(contest.quality)[-3]
    for way in pick.PAID:
        wrong = [o.wrong for o in pick.price(contest, way, sizes, 300, 1)]
        assert wrong[0] > wrong[-1]
    cost = {w: pick.price(contest, w, [800], 400, 1)[0].loss for w in pick.PAID}
    assert cost["pooled"] < cost["random traffic"]


def test_reweighting_the_log_removes_the_effect_of_what_is_shown():
    """Many repeats of a log whose views depend only on the video: reweighting must be right on
    average, hits must reward the recommender of often-shown videos."""
    liked, _, often = make(400, 60, seed=2)
    truth = Truth(np.arange(400), np.arange(60), liked, np.ones_like(liked))
    popular = pick.top(lambda u: np.tile(often, (len(u), 1)), truth.users, truth.videos)
    rare = pick.top(lambda u: np.tile(-often, (len(u), 1)), truth.users, truth.videos)
    lists = np.array([popular, rare])
    quality = Contest.of(lists, truth).quality
    rng = np.random.default_rng(3)
    got = []
    for _ in range(300):
        views, good = views_of(liked, rng.random(liked.shape) < often)
        got.append(LogTest.of(lists, truth.users, views, good, 60).scores())
    mean = {k: np.mean([g[k] for g in got], 0) for k in got[0]}
    np.testing.assert_allclose(mean["reweighted"], quality, rtol=0.05)
    assert mean["hits"][0] > 3 * mean["hits"][1]
    assert mean["hits"][1] < 0.3 * quality[1]


def test_log_scores_by_hand():
    views, good = views_of(np.array([[1, 0, 1], [1, 1, 0]], bool),
                           np.array([[1, 1, 0], [0, 1, 1]], bool))  # fmt: skip
    lists = np.array([[[0, 1], [1, 2]], [[2, 2], [0, 0]]])
    t = LogTest.of(lists, np.arange(2), views, good, 3)
    assert t.hits.tolist() == [[1, 1], [0, 0]]
    assert t.found.tolist() == [[2, 2], [0, 0]]
    assert t.weighted.tolist() == [[2, 1], [0, 0]]  # video 0 is shown to half, video 1 to all
    assert t.scores(np.array([0]))["replay"].tolist() == [0.5, 0]


def test_what_a_pick_is_worth():
    quality = np.array([0.50, 0.495, 0.40])
    rng = np.random.default_rng(0)
    assert pick.outcome(quality, np.array([[0, 1, 0.0]]), rng) == Outcome(0, pytest.approx(0.01))
    assert pick.outcome(quality, np.array([[0, 0, 1.0]]), rng) == Outcome(1, pytest.approx(0.2))
    assert pick.outcome(quality, np.zeros((4000, 3)), rng).wrong == pytest.approx(1 / 3, abs=0.03)


def test_enough_needs_every_larger_size_to_hold():
    def o(*wrong):
        return [Outcome(w, 0) for w in wrong]

    assert pick.enough([10, 20, 40], o(0.3, 0.04, 0.01)) == 20
    assert pick.enough([10, 20, 40], o(0.01, 0.2, 0.01)) == 40
    assert pick.enough([10, 20, 40], o(0.01, 0.01, 0.2)) is None


def test_top_against_a_full_sort():
    score = np.random.default_rng(2).integers(0, 6, (40, 90)).astype(float)  # many ties
    videos = np.arange(5, 85)
    luck = np.random.default_rng(0).random((40, 80))
    want = np.lexsort((luck, -score[:, videos]))[:, :10]
    assert (pick.top(lambda users: score[users], np.arange(40), videos) == want).all()
