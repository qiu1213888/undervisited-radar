# Undervisited Radar — offline Roblox breakout forecaster

Entry program for the make.fun competition
`u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4`
($500, 15 paid places). Single file, pure Node.js, no dependencies.

## Run

The grader runs one case at a time: it mounts that case's `<id>.in` alone in
`/input` and expects `/output/<id>.out`. The program finds the case by listing
`/input`, so no arguments are needed:

```
node main.ts
```

Local runs:

```
node main.ts <input.in> <output.out>                     # explicit paths
MAKEFUN_INPUT_DIR=... MAKEFUN_OUTPUT_DIR=... node main.ts  # directories
```

Output is always valid JSON, `{"ranked": [...]}` with at most 10 eligible
game ids (visits < 25,000), or `{"ranked": []}`. Any internal failure still
writes a valid empty answer instead of crashing.

## Method

Fitted offline on the 12 public practice snapshots (shipped file, verified
with the kit's checker: in-sample mean score 0.65, 9 of 12 pass at 0.4;
leave-one-case-out mean score 0.60).

1. **Per-game features (23).** Recent level (`last3`), distance to 100k
   (`need / last3`), log-linear daily-growth slopes over 14 / 7 / 4 days,
   spike shape (last-3-days vs peak, post-peak decline rate, jump over the
   pre-peak median), favorites ratio, session length, age, history length,
   and two week-level drift features. One-day spikers (a single huge day
   that then fades) are the main false-positive trap; the spike-shape
   features are what separates them from sustained growers.
2. **Logistic regression** (fitted offline, L2 = 1.0, weights baked into
   `main.ts`) maps the features to P(breakout) for every eligible game.
   Breakout means visits + next-30-days visits ≥ 100,000.
3. **Week gate.** P(no breakout at all) is estimated from the platform's
   drift — log growth of total daily visits — and the median growth slope
   of established (≥ 25,000 visits) games. In the practice data these two
   separate no-breakout weeks (drift ≤ +0.04, established slope ≤ −0.022)
   from quiet weeks (drift ≥ +0.13, slope ≥ −0.012) with a wide gap. On a
   no-breakout-looking week the answer is `[]`: any pick scores 0 there.
4. **How many picks.** The count k (0–10) is chosen by deterministic
   Monte-Carlo (seeded LCG, 4,000 samples, identical bytes every run):
   sample breakout indicators from the fitted probabilities, score each k
   with the competition's NDCG-like formula conditional on at least one
   breakout, keep the best k. This matters because the denominator grows
   with max(k, #breakouts): quiet weeks (2–4 breakouts) want few picks,
   viral weeks (11–18) want all 10.

## Why this shape

- Breakout games' next-30-days / last-3-days ratio is 54–3900 (median
  80–560) vs ~30 for a flat game: sustained growth rate is the signal.
- Implied daily growth of breakouts clusters at 1.07–1.16×/day; the fitted
  14-day slope overestimates it, so the regression (not raw extrapolation)
  carries the level-vs-growth trade-off.
- Some breakouts are flat at the snapshot and rise only later, or are
  1-day-old launches — the rules say these carry no signal, and the model
  accepts those misses rather than chasing them (their base rate is ~2–7%).

## Limits

- Runtime ~0.25–0.35 s per case on this machine (cap 2 s), including Node
  start; deterministic — two runs write byte-identical outputs.
- Quiet weeks are the weak spot: only 2–3 breakouts, and one or two of
  them are usually an unpredictable archetype (declining launch, flat game
  that takes off later). Practice p01 scores 0 for that reason.
