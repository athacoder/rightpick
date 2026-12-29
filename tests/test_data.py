import numpy as np
import pytest

from rightpick.data import Bar, Truth, Views, matrix, read, split


def test_reading_keeps_the_last_view_of_a_pair(tmp_path):
    (tmp_path / "m.csv").write_text(
        "user_id,video_id,play_duration,video_duration,time,date,timestamp,watch_ratio\n"
        "3,7,100,1000,a,20200705,10.5,0.1\n"
        "3,8,100,1000,a,20200705,11,0.2\n"
        "3,7,900,1000,a,20200706,12,0.9\n"
        "4,7,900,1000,,,,0.4\n"
    )
    views = read(tmp_path / "m.csv")
    assert views.user.tolist() == [3, 3, 4]
    assert views.video.tolist() == [8, 7, 7]
    assert views.ratio.tolist() == [0.2, 0.9, 0.4]
    assert np.isnan(views.time[2])
    before, after = split(views, 0.5)
    assert before.video.tolist() == [8]
    assert after.video.tolist() == [7]


def test_liking_does_not_depend_on_length():
    rng = np.random.default_rng(0)
    length = rng.uniform(5e3, 6e4, 40_000)
    ratio = rng.exponential(1e4 / length)  # everyone watches about 10 seconds
    n = len(length)
    log = Views(np.arange(n), np.zeros(n, int), length, ratio, np.arange(n) * 1.0)
    liked = Bar.of(log).liked(log)
    short, long = length < 1e4, length > 5e4
    assert liked.mean() == pytest.approx(0.3, abs=0.005)
    assert liked[short].mean() == pytest.approx(liked[long].mean(), abs=0.03)
    middling, longest = (length > 5e4) & (length < 5.2e4), length > 5.8e4
    coarse = Bar.of(log, groups=3).liked(log)
    assert coarse[middling].mean() == pytest.approx(coarse[longest].mean(), abs=0.04)
    plain = ratio > 1
    assert plain[short].mean() > 3 * plain[long].mean()


def test_truth_and_matrix_hold_the_right_pairs():
    views = Views(np.array([5, 5, 9]), np.array([2, 4, 4]), *np.ones((3, 3)))
    truth = Truth.of(views, np.array([True, False, True]))
    assert truth.users.tolist() == [5, 9]
    assert truth.videos.tolist() == [2, 4]
    assert truth.liked.tolist() == [[True, False], [False, True]]
    assert truth.known.tolist() == [[True, True], [False, True]]
    m = matrix(views, np.array([True, False, True]), (10, 5))
    assert m.nnz == 2 and m[5, 2] == 1 and m[9, 4] == 1
