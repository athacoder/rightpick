# Decisions

## What was checked before the study ran (2026-12-29)

- The two tables share no pair of person and video.
- The log has 10,300,969 different pairs (12.5 million views with repeats) from 23 June to
  9 September 2020. The split falls on 25 August: 7.46 million pairs before, 2.84 million after.
- 95% of the second table's views happened before that day, so it is not a test of the future.
- The 1,411 people in the second table have fewer training views than the others: 233 on average
  against 1,237. The recommenders know them less well.

## Liking is measured against videos of the same length (2026-12-29)

With the usual rule, watch ratio above 2, 17% of views of the shortest tenth of videos count as
liked and 0.2% of the longest tenth. A recommender could then win by choosing short videos.

## The rule for liking was corrected after a first run (2026-12-29)

The rule was written before the data was opened: a view counts as liked when its watch *ratio*
beats 70% of views of videos about as long. The longest group ran from 70 to 400 seconds, and
inside it the ratio again favoured the shortest videos: 69% of views of 70 to 80 second videos
counted as liked, 13% of those over 120 seconds. "Best like rate" won the first run with a list
made of 67 to 87 second videos. The first check compared only the shortest and longest tenth,
which hid this.

The groups are the same, but views are now compared in *seconds watched*. Every band of lengths
now has 24% to 32% liked in the second table. This is a change made after seeing results; the
first run's numbers were thrown away, and the rule with ratio above 2 was not touched.

## Shrinkage of the shown-pairs factor models (2026-12-29)

With the first setting (0.1) both models shrank to nothing and gave the same lists as "best like
rate". The settings, 0.01 for 8 factors and 0.03 for 32, were chosen by squared error on 298,000
training pairs held out at random. The second table was not used. The study now stops if two
recommenders give everyone the same videos.

## Log tests are run twice (2026-12-29)

The true answer ranks 3,327 videos; the later log contains 10,728. A log test could pick
differently only because it ranks other videos. So each is also run on the same 3,327 videos.
That needs other people, because the log holds no pair of the second table's people and videos.
