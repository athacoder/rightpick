# Rightpick

A company has several recommenders and a log of what people watched. It picks the recommender
that scores best on the log. **How often is that the wrong one, what does the mistake cost, and
how many videos must be shown on purpose to pick right?**

**Short answer, for 14 recommenders on one video app:** the usual log test cannot be trusted to
choose. It ordered 41% of pairs the wrong way round under one meaning of "liked" and 69% under
another. Showing videos on purpose works, and choosing *which* videos to show matters most:
mixing the recommenders' own top 10s needs about 30 times fewer views than random traffic.

## Results

"By length" and "ratio over 2" are two meanings of *liked*, explained below. *Wrong* means the
pick loses more than 2% of the best recommender's quality.

**Free: read it off the log**

| | by length: the pick loses | pairs in wrong order | ratio over 2: the pick loses | pairs in wrong order |
|---|---|---|---|---|
| Hits, the usual test | 0% | 41% | 29.3% | 69% |
| Hits, on the truth's 3,327 videos only | 9.2% | 41% | 5.9% | 26% |
| Reweighted | 0% | 35% | 29.3% | 50% |
| Reweighted, 3,327 videos only | 0% | 35% | 29.3% | 48% |
| Replay | 8.3% | 30% | 0% | 13% |
| Replay, 3,327 videos only | 2.6% | 25% | 0% | 12% |

Hits did pick the best recommender once, under the first meaning. Its order of the others was
close to a coin flip, so that says little. No free test was right under both meanings.

**Paid: videos shown on purpose until the pick out of 14 is wrong at most 5% of the time**

| | by length | ratio over 2 |
|---|---|---|
| Random traffic | 3,000,000 | 300,000 |
| A/B test | not reached with 1,411 people (71% wrong at 10,000) | not reached (17% wrong at 10,000) |
| Pooled top 10s | 100,000 | 10,000 |

Only the sizes 100, 300, 1,000, 3,000 and so on were tried, so these are upper ends: pooled, by
length, was 27% wrong at 30,000 and 1% at 100,000. Choosing between just two recommenders is far
cheaper: pooled views get 9% of pairs wrong at 3,000 and 2% at 10,000.

**Why it is so dear under the first meaning:** the best recommender's top 10 is liked 32% of the
time and random videos 26%. On this app people watch about 7.5 seconds whatever the length, and
which person is watching says far more than which video it is.

## How the answer can be known

[KuaiRec](https://kuairec.com) (CIKM 2022) holds two tables from a video app: a normal log of 12.5
million views, and a second table in which 1,411 people were shown nearly all of 3,327 videos.
The second says what each person really thinks of each video. The two share no pair of person and
video, so a recommender trained on the log has not seen the answers.

It is known that logs rank recommenders badly on this data
([KuaiRec](https://arxiv.org/abs/2202.10842), [Dong 2026](https://arxiv.org/abs/2612.13864)).
This project measures what follows for the choice itself, and its price.

## Ways to pick

| Way | Videos shown on purpose |
|---|---|
| Hits: liked views of the later log found in the top 10. The usual test | none |
| Reweighted: the same, but a view of a rarely shown video counts for more | none |
| Replay: like rate among the top-10 videos that the later log contains | none |
| Random traffic: random videos to random people; those in some top 10 count | many |
| A/B test: each person gets one recommender's top 10 | some |
| Pooled: random videos out of all the top 10s together; one view serves every recommender that chose it | some |

Fixed before seeing the data, with one exception:

- **Liked, by length** means watched for more seconds than 70% of views of videos about as long.
  Short videos are finished more often, so a plain watch ratio mostly finds short videos.
  **This rule was corrected after a first run**; what was wrong and what changed is in
  [docs/decisions.md](docs/decisions.md).
- **Liked, ratio over 2** is the plain rule: watched for more than twice the video's length. It
  was not changed.
- **Quality** is the share of a recommender's top 10 that the person liked.
- **A wrong pick** loses more than 2% of the best recommender's quality.

## The recommenders

Fourteen, written with NumPy and SciPy and checked in the tests against slow plain versions:
chance, most shown, best like rate, nearest videos, nearest users,
[EASE](https://arxiv.org/abs/1905.03375), matrix factorisation on all pairs, and matrix
factorisation on shown pairs only, most with two settings. No setting was tuned on the truth;
those of the last kind were chosen on held-out training views.

## Run it

Python 3.12, no graphics card.

```
pip install -e ".[dev]"
# KuaiRec.zip (432 MB) from https://zenodo.org/records/18164998, unpacked in data/
rightpick run
pytest
```

The page in `web/` shows the files in `results/`: `cd web && npm ci && npm run build`, then serve
`web/dist`.

## Limits

- The videos in the second table were pushed into people's feeds. They did not choose them.
- Most of its views come from the same weeks as the training log, so it is not a test of the future.
- One app, one country, summer 2020.
- The log tests on 3,327 videos use other people than the truth does, because the log holds no
  pair of the truth's people and videos.
- The best recommender by length stays best in 94% of 4,000 redraws of the 1,411 people. The
  runner-up is close: 0.322 against 0.314.
- Under "ratio over 2" the two "best like rate" recommenders choose almost the same videos, so
  the field has about 13 different members.

## Data and licence

Code: MIT. The data is by Gao et al., *KuaiRec* (CIKM 2022), under CC BY-SA 4.0, and is not
included here.
