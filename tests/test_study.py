import json

import numpy as np
import pytest

from rightpick import cli, study
from rightpick.data import read
from world import make


def write(path, liked, pairs, rng):
    user, video = pairs
    n = len(user)
    length = 5000 + 100 * video
    # liked views last 2 to 3 times the video, others at most 1.5 times
    ratio = np.where(liked[user, video], rng.uniform(2.01, 3, n), rng.uniform(0, 1.5, n))
    time = rng.uniform(1.59e9, 1.6e9, n)
    rows = [f"{u},{v},{r * d:.0f},{d},x,20200705,{t:.3f},{r:.6f}"
            for u, v, d, t, r in zip(user, video, length, time, ratio, strict=True)]  # fmt: skip
    head = "user_id,video_id,play_duration,video_duration,time,date,timestamp,watch_ratio"
    path.write_text("\n".join([head, *rows]) + "\n")


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    """The first 80 users and 60 videos are the truth; as in KuaiRec, the log lacks their pairs."""
    data = tmp_path_factory.mktemp("app")
    rng = np.random.default_rng(1)
    liked, shown, _ = make(300, 160, seed=4)
    inside = np.zeros_like(shown)
    inside[:80, :60] = True
    write(data / "big_matrix.csv", liked, np.nonzero(shown & ~inside), rng)
    inside[3, 9] = False  # a blocked video
    write(data / "small_matrix.csv", liked, np.nonzero(inside), rng)
    return data, liked


def test_the_whole_study(app, tmp_path, monkeypatch, capsys):
    data, liked = app
    result = study.run(data, tmp_path, "ratio over 2", [100, 1000], draws=100)
    assert (result["users"], result["videos"]) == (80, 60)
    assert result["liked in truth"] == pytest.approx(liked[:80, :60].mean(), abs=0.002)
    quality = np.array(result["quality"])
    assert quality.argmin() == result["names"].index("chance")
    assert set(result["paid"]) == set(study.PAID)

    lists = np.load(tmp_path / "lists/ratio over 2/ease, 100.npz")
    good = np.take_along_axis(liked[:80, :60], lists["truth"], 1)
    assert good.mean() == pytest.approx(quality[result["names"].index("ease, 100")])
    train, _ = study.split(read(data / "big_matrix.csv"))
    seen = np.zeros_like(liked)
    seen[train.user, train.video] = True
    people = np.unique(study.split(read(data / "big_matrix.csv"))[1].user)
    for file in (tmp_path / "lists/ratio over 2").iterdir():
        saved = np.load(file)
        assert 9 not in saved["truth"][3]
        assert not seen[people[:, None], saved["later"]].any(), file.name
        assert len(saved["same"]) <= 220 and saved["same"].max() < 60

    monkeypatch.setattr("sys.argv", ["rightpick", "show", "--out", str(tmp_path)])
    monkeypatch.setattr(cli, "LABELS", ("ratio over 2",))
    cli.main()
    said = capsys.readouterr().out
    assert "| pooled | 1,000 |" in said and "| hits | 0 |" in said
    again = study.run(data, tmp_path, "ratio over 2", [100, 1000], draws=100)
    assert json.dumps(again) == json.dumps(result)


def test_log_picks_loses_what_the_truth_says():
    test = study.LogTest(np.ones((2, 50)) * [[2], [1]], np.ones((2, 50)), np.ones((2, 50)) * 4)
    got = study.log_picks(np.array([0.3, 0.6]), test, draws=20)
    assert got["hits"]["pick"] == 0 and got["hits"]["pick loses"] == 0.5
    assert got["hits"]["loss"] == got["hits"]["wrong"] / 2 == 0.5


def test_a_model_that_collapsed_into_another_is_refused(app, tmp_path, monkeypatch):
    copy = study.FIELD["best rate, doubt 20"]
    monkeypatch.setattr(study, "FIELD", {"one": copy, "two": copy})
    with pytest.raises(ValueError, match="one and two"):
        study.run(app[0], tmp_path, "ratio over 2", [100], draws=2)
