"""Views from KuaiRec, what counts as liking a video, and the split by time."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.csv as csv
from numpy.typing import NDArray
from scipy.sparse import csr_matrix

Floats = NDArray[np.float64]
Ints = NDArray[np.int64]
Bools = NDArray[np.bool_]
COLUMNS = {"user_id": pa.int64(), "video_id": pa.int64(), "video_duration": pa.float64(),
           "watch_ratio": pa.float64(), "timestamp": pa.float64()}  # fmt: skip


@dataclass(frozen=True)
class Views:
    user: Ints
    video: Ints
    length: Floats  # of the video, milliseconds
    ratio: Floats  # time watched / length
    time: Floats  # seconds; missing for some rows

    def __len__(self) -> int:
        return len(self.user)

    def only(self, keep: Bools | Ints) -> Views:
        return Views(self.user[keep], self.video[keep], self.length[keep], self.ratio[keep],
                     self.time[keep])  # fmt: skip


def read(path: Path) -> Views:
    """One matrix file. Of several views of a video by one user, the last row stays."""
    options = csv.ConvertOptions(include_columns=list(COLUMNS), column_types=COLUMNS)
    table = csv.read_csv(path, convert_options=options)
    views = Views(*(table[c].to_numpy() for c in COLUMNS))
    pair = views.user * (views.video.max() + 1) + views.video
    _, last = np.unique(pair[::-1], return_index=True)
    return views.only(np.sort(len(pair) - 1 - last))


@dataclass(frozen=True)
class Bar:
    """How long a view must be to count as liking, by the video's length.

    People finish short videos far more often, so one watch ratio for all videos would mostly
    find the short ones. Here a view is compared with views of videos about as long, in time
    watched: the group of the longest videos runs from 70 to 400 seconds, and a ratio there
    would again favour its shortest videos.
    """

    edges: Floats
    least: Floats  # milliseconds watched

    @staticmethod
    def of(log: Views, share: float = 0.7, groups: int = 50) -> Bar:
        edges = np.unique(np.quantile(log.length, np.linspace(0, 1, groups + 1)[1:-1]))
        group = np.searchsorted(edges, log.length, side="right")
        watched = log.ratio * log.length
        least = [
            np.quantile(watched[group == g], share) if (group == g).any() else np.inf
            for g in range(len(edges) + 1)
        ]
        return Bar(edges, np.array(least))

    def liked(self, views: Views) -> Bools:
        group = np.searchsorted(self.edges, views.length, side="right")
        return np.asarray(views.ratio * views.length > self.least[group])


def split(log: Views, first: float = 0.8) -> tuple[Views, Views]:
    """The views before and after one moment, `first` of the way through the log's time span.

    Rows without a time cannot be placed, so they are left out of both.
    """
    known = np.isfinite(log.time)
    start, end = log.time[known].min(), log.time[known].max()
    cut = start + first * (end - start)
    return log.only(known & (log.time < cut)), log.only(known & (log.time >= cut))


def matrix(views: Views, value: Bools | Floats, shape: tuple[int, int]) -> csr_matrix:
    out = csr_matrix((np.asarray(value, np.float64), (views.user, views.video)), shape=shape)
    out.eliminate_zeros()
    return out


@dataclass(frozen=True)
class Truth:
    """What each of these users thinks of each of these videos."""

    users: Ints
    videos: Ints
    liked: Bools  # users x videos
    known: Bools  # False for the few pairs never shown

    @staticmethod
    def of(views: Views, liked: Bools) -> Truth:
        users, row = np.unique(views.user, return_inverse=True)
        videos, column = np.unique(views.video, return_inverse=True)
        table = np.zeros((len(users), len(videos)), dtype=bool)
        known = np.zeros_like(table)
        table[row, column] = liked
        known[row, column] = True
        return Truth(users, videos, table, known)
