"""The study: train every recommender once, then try every way of picking between them."""

from __future__ import annotations

import json
from dataclasses import asdict
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np

from .data import Bar, Bools, Floats, Ints, Truth, Views, matrix, read, split
from .models import FIELD, Log
from .pick import PAID, TOLERANCE, Contest, LogTest, enough, outcome, price, top

SIZES = [100, 300, 1_000, 3_000, 10_000, 30_000, 100_000, 300_000, 1_000_000, 3_000_000]
DRAWS = 1000
PAIR_DRAWS = 200
LABELS = ("by length", "ratio over 2")


def label(name: str, train: Views) -> Any:
    if name == "by length":
        return Bar.of(train).liked
    return lambda views: np.asarray(views.ratio > 2)


def lists_for(name: str, log: Log, truth: Truth, people: Ints, others: Ints,
              cache: Path) -> tuple[Ints, Ints, Ints]:  # fmt: skip
    """Top lists of one recommender: for the truth's users, for the later log's users, and for
    those of them outside the truth, choosing only from the truth's videos.

    Nobody is given a video they saw while training, or one that was never shown to them
    because they had blocked its author.
    """
    file = cache / f"{name}.npz"
    if file.exists():
        saved = np.load(file)
        return saved["truth"], saved["later"], saved["same"]
    scorer = FIELD[name](log)
    catalogue = log.shown.shape[1]
    place = np.full(log.shown.shape[0], -1)
    place[truth.users] = np.arange(len(truth.users))

    def blocked(users: Ints) -> Bools:
        out = np.zeros((len(users), catalogue), dtype=bool)
        out[:, truth.videos] = ~truth.known[place[users]]
        return out

    def seen(users: Ints) -> Bools:
        return np.asarray(log.shown[users].toarray() > 0)

    one = top(scorer, truth.users, truth.videos, blocked)
    two = top(scorer, people, np.arange(catalogue), seen)
    cache.mkdir(parents=True, exist_ok=True)
    three = truth.videos[top(scorer, others, truth.videos, seen)]
    np.savez(file, truth=one, later=two, same=three)
    return one, two, three


def log_picks(quality: Floats, test: LogTest, draws: int = DRAWS) -> dict[str, Any]:
    """What each reading of the log scores and picks. `wrong` and `loss` are averages over
    redraws of the users; `pick loses` is for the users as they are."""
    rng = np.random.default_rng(5)
    people = test.hits.shape[1]
    again = [test.scores(rng.integers(people, size=(people,))) for _ in range(draws)]
    out = {}
    for way, score in test.scores().items():
        spread = np.array([a[way] for a in again])
        out[way] = {"scores": score.tolist(), "pick": int(score.argmax()),
                    "pick loses": float(1 - quality[score.argmax()] / quality.max()),
                    **asdict(outcome(quality, spread, rng))}  # fmt: skip
    return out


def pairs(lists: Ints, truth: Truth, logs: dict[str, Any], sizes: list[int],
          draws: int = PAIR_DRAWS) -> dict[str, Any]:  # fmt: skip
    """Every two recommenders that really differ: how often is the worse one picked?"""
    quality = Contest.of(lists, truth).quality
    real = [
        (a, b)
        for a, b in combinations(range(len(lists)), 2)
        if abs(quality[a] - quality[b]) > TOLERANCE * max(quality[a], quality[b])
    ]
    out: dict[str, Any] = {"pairs": len(real)}
    for way, log in logs.items():
        s = np.array(log["scores"])
        out[way] = float(np.mean([(s[a] - s[b]) * (quality[a] - quality[b]) <= 0 for a, b in real]))
    for way in PAID:
        wrong = []
        for a, b in real:
            two = Contest.of(lists[[a, b]], truth)
            usable = [n for n in sizes if n <= two.most(way)]
            got = [o.wrong for o in price(two, way, usable, draws, seed=a * 100 + b)]
            wrong.append(got + [np.nan] * (len(sizes) - len(got)))
        table = np.array(wrong)
        held = ~np.isnan(table).any(0)  # only sizes that every pair can pay
        out[way] = {n: float(table[:, i].mean()) for i, n in enumerate(sizes) if held[i]}
    return out


def run(data: Path, out: Path, name: str, sizes: list[int] | None = None,
        draws: int = DRAWS) -> dict[str, Any]:  # fmt: skip
    sizes = SIZES if sizes is None else sizes
    log, small = read(data / "big_matrix.csv"), read(data / "small_matrix.csv")
    shape = (int(max(log.user.max(), small.user.max())) + 1,
             int(max(log.video.max(), small.video.max())) + 1)  # fmt: skip
    train, later = split(log)
    like = label(name, train)
    good = like(train)
    known = Log(matrix(train, np.ones(len(train)), shape), matrix(train, good, shape))
    truth = Truth.of(small, like(small))
    people = np.unique(later.user)
    # The log holds no pair of the truth's users and videos, so this test needs other users.
    same = later.only(np.isin(later.video, truth.videos) & ~np.isin(later.user, truth.users))
    others = np.unique(same.user)

    names = list(FIELD)
    both = []
    for n in names:
        both.append(lists_for(n, known, truth, people, others, out / "lists" / name))
        print(f"{name}: {n} ready", flush=True)
    lists, late, near = (np.array(part) for part in zip(*both, strict=True))

    for a, b in combinations(range(len(names)), 2):
        if (lists[a] == lists[b]).all():
            raise ValueError(f"{names[a]} and {names[b]} give everyone the same videos")
    contest = Contest.of(lists, truth)
    test = LogTest.of(late, people, later, like(later), shape[1])
    logs = log_picks(contest.quality, test, draws)
    test = LogTest.of(near, others, same, like(same), shape[1])
    for way, got in log_picks(contest.quality, test, draws).items():
        logs[f"{way}, same videos"] = got
    paid = {}
    for way in PAID:
        usable = [s for s in sizes if s <= contest.most(way)]
        prices = price(contest, way, usable, draws, seed=1)
        paid[way] = {"sizes": usable, "outcomes": [asdict(o) for o in prices],
                     "enough": enough(usable, prices)}  # fmt: skip
    result = {
        "label": name, "train": len(train), "later": len(later), "users": len(truth.users),
        "videos": len(truth.videos), "liked in log": float(good.mean()),
        "liked in truth": float(truth.liked[truth.known].mean()),
        "names": names, "quality": contest.quality.tolist(), "log": logs, "paid": paid,
        "pairs": pairs(lists, truth, logs, sizes[:6]),
    }  # fmt: skip
    (out / f"{name}.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    return result


def table(result: dict[str, Any]) -> str:
    order = np.argsort(result["quality"])[::-1]
    lines = [f"| {result['label']} | true quality | " + " | ".join(result["log"]) + " |",
             "|---|---|" + "---|" * len(result["log"])]  # fmt: skip
    for i in order:
        row = [f"{result['quality'][i]:.3f}"]
        row += [f"{log['scores'][i]:.4f}" for log in result["log"].values()]
        lines.append(f"| {result['names'][i]} | " + " | ".join(row) + " |")
    lines += ["", "| way to pick | videos shown | wrong picks | quality lost | wrong between two |",
              "|---|---|---|---|---|"]  # fmt: skip
    for way, log in result["log"].items():
        between = result["pairs"][way]
        lines.append(f"| {way} | 0 | {log['wrong']:.0%} | {log['loss']:.1%} | {between:.0%} |")
    for way, paid in result["paid"].items():
        for shown, o in zip(paid["sizes"], paid["outcomes"], strict=True):
            both = result["pairs"][way].get(shown, result["pairs"][way].get(str(shown)))
            said = "" if both is None else f"{both:.0%}"
            lines.append(f"| {way} | {shown:,} | {o['wrong']:.0%} | {o['loss']:.1%} | {said} |")
    return "\n".join(lines)
