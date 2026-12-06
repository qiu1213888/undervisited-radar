// Undervisited Radar — offline Roblox breakout forecaster.
//
// Reads one snapshot from /input/<id>.in (or a path given as argv[2]) and writes
// {"ranked": [...]} to /output/<id>.out (or argv[3]). MAKEFUN_INPUT_DIR /
// MAKEFUN_OUTPUT_DIR override the directories for local runs.
//
// Method (fitted on the 12 public practice snapshots, leave-one-case-out mean
// score 0.60; see README.md):
//  1. Per game, 23 features: recent level, distance to 100k, log-linear growth
//     slopes over 14/7/4 days, spike shape (peak vs last-3-days, post-peak
//     decline, jump over pre-peak median), favorites ratio, session length,
//     age, history length, and two week-level drift features.
//  2. A logistic regression (fitted offline) turns the features into
//     P(breakout) for every eligible game (visits < 25,000).
//  3. A week-level gate estimates P(no breakout at all) from the platform's
//     drift (log growth of total daily visits) and the median growth slope of
//     established games. On a no-breakout-looking week the answer is [].
//  4. Otherwise the number of picks k (0..10) is chosen by deterministic
//     Monte-Carlo: sample breakout indicators from the fitted probabilities
//     (seeded LCG, identical bytes every run), score each k with the
//     competition's NDCG-like formula conditional on at least one breakout,
//     and keep the k with the highest expected score.
// Pure Node, no dependencies, deterministic, well under the 2 s cap.

import { readFileSync, writeFileSync, readdirSync, mkdirSync, existsSync } from "node:fs";
import { join, basename } from "node:path";

// Fitted offline on the 12 public practice snapshots (logistic regression,
// L2 = 1.0, features standardized with MU/SD below). Feature order:
// logLast3, logGap, s14, s7, s4, logLast7/First7, last3/max, lastRatio,
// logMax/last3, favr, sess, logDays, nzFrac, drift, logMed5, cons, dsm,
// last/max, favr*sess, isNew, postMax, spikeJump, medS14.
const MU = [4.68177183660289, 6.765210320473103, 0.016293598712833982, 0.01559417031287601, 0.012778067360085738, 1.0822966348687046, 0.6406094978947476, 1.0529360278145932, 0.5406033616528014, 0.052467210006016916, 13.898709677419369, 3.5727746340272803, 0.8522580645161282, 0.2730523836997397, 4.653861356073119, 0.4556823487146062, 5.462795698924731, 0.6773331513959756, 0.8678214957649806, 0.056344086021505375, -0.12072718994966286, 0.5929544141911318, 0.001032617004806031];
const SD = [1.58916289108206, 1.6219018898674147, 0.10113394735029553, 0.15212091515647652, 0.22913325869464973, 1.9300752872984626, 0.21763157057743895, 0.39071965231842165, 0.5169170171514472, 0.029846974926636672, 7.748135707201991, 1.5817431155028097, 0.2876971381497669, 0.23401061349175825, 1.5583499262727862, 0.193914969723175, 4.712191090378182, 0.26952860714124977, 0.8428996265822383, 0.23058497347378823, 0.1738430093798889, 0.9009658336320062, 0.018819762602290888];
const W_INT = -6.6128563196677606;
const W_COEF = [0.5150020643274422, -0.43094143931527357, 0.9775370888771918, -0.27959991478630514, -0.5006989375428882, -0.24714991849831913, -0.12083679805583719, -0.09343363680600317, -0.2755408035248568, 0.7641831709741058, 0.5697451517759992, -0.4943443031733077, 0.3010802318809138, -0.1672120888830204, 1.1152869335400184, -0.23297454010214494, -0.25570882464622197, 1.2245747478793378, -0.4978997090279099, -0.030563859306137784, 0.18189397213534186, 0.09385204606075101, 1.0538372555529967];


const W = [1 / Math.log2(2), 1 / Math.log2(3), 1 / Math.log2(4), 1 / Math.log2(5),
  1 / Math.log2(6), 1 / Math.log2(7), 1 / Math.log2(8), 1 / Math.log2(9),
  1 / Math.log2(10), 1 / Math.log2(11)];

type Game = {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
};

function clamp(x: number, lo: number, hi: number): number {
  return x < lo ? lo : x > hi ? hi : x;
}
function safeLog(x: number): number {
  return Math.log(Math.max(1, x));
}
function median(xs: number[]): number {
  if (xs.length === 0) return 0;
  const s = [...xs].sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 === 1 ? s[m] : (s[m - 1] + s[m]) / 2;
}
// Log-linear slope of log(value) against day index, over the nonzero days.
function logLin(vals: number[]): number {
  let n = 0, sx = 0, sy = 0;
  for (let i = 0; i < vals.length; i++) {
    if (vals[i] > 0) { n++; sx += i; sy += Math.log(vals[i]); }
  }
  if (n < 2) return 0;
  const mx = sx / n, my = sy / n;
  let den = 0, num = 0;
  for (let i = 0; i < vals.length; i++) {
    if (vals[i] > 0) { den += (i - mx) * (i - mx); num += (i - mx) * (Math.log(vals[i]) - my); }
  }
  return den === 0 ? 0 : num / den;
}
function sumLast(vals: number[], k: number): number {
  let s = 0;
  for (let i = Math.max(0, vals.length - k); i < vals.length; i++) s += vals[i];
  return s;
}
function sumFirst(vals: number[], k: number): number {
  let s = 0;
  for (let i = 0; i < Math.min(k, vals.length); i++) s += vals[i];
  return s;
}

function gameFeatures(g: Game, drift: number, medS14: number): number[] {
  const d = g.daily_visits;
  const n = d.length;
  let nz = 0;
  for (const v of d) if (v > 0) nz++;
  const last3 = sumLast(d, 3) / 3;
  const last7 = sumLast(d, 7) / 7;
  const first7 = sumFirst(d, 7) / 7;
  const nzVals: number[] = [];
  for (const v of d) if (v > 0) nzVals.push(v);
  const med5 = median(nzVals.slice(-5));
  let mx = 0;
  for (const v of d) if (v > mx) mx = v;
  const s14 = logLin(d);
  const s7 = logLin(d.slice(-7));
  const s4 = logLin(d.slice(-4));
  const need = 100000 - g.visits;
  let ups = 0, tot = 0;
  for (let i = 1; i < n; i++) {
    if (d[i] > 0 && d[i - 1] > 0) { tot++; if (d[i] > d[i - 1]) ups++; }
  }
  const cons = tot > 0 ? ups / tot : 0;
  let imax = 0;
  for (let i = 1; i < n; i++) if (d[i] > d[imax]) imax = i;
  const dsm = n - 1 - imax;
  const postmax = dsm > 0
    ? (Math.log(Math.max(1, d[n - 1])) - Math.log(Math.max(1, mx))) / Math.max(1, dsm)
    : 0;
  const before = d.slice(0, imax);
  const bmed = before.length > 0 ? median(before) : mx;
  const spikeJump = bmed > 0 ? Math.log(Math.max(1, mx) / Math.max(1, bmed)) : 0;
  const lastRatio = n >= 2 && d[n - 2] > 0 ? Math.min(d[n - 1] / Math.max(1, d[n - 2]), 3) : 1;
  const favr = g.favorites / Math.max(1, g.visits);
  return [
    safeLog(last3),
    Math.log(Math.max(1, need) / Math.max(1, last3)),
    s14, s7, s4,
    Math.log(Math.max(1, last7) / Math.max(1, first7)),
    last3 / Math.max(1, mx),
    lastRatio,
    Math.log(Math.max(1, mx) / Math.max(1, last3)),
    favr,
    g.avg_session_min,
    safeLog(g.days_since_release),
    nz / 14,
    drift,
    safeLog(med5),
    cons,
    dsm,
    d[n - 1] / Math.max(1, mx),
    favr * g.avg_session_min,
    nz <= 2 ? 1 : 0,
    postmax,
    spikeJump,
    medS14,
  ];
}

function sigmoid(z: number): number {
  return 1 / (1 + Math.exp(-clamp(z, -30, 30)));
}

// Deterministic PRNG (mulberry32), fixed seed: identical bytes every run.
function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function main(): void {
  // Locate input / output.
  let inPath: string;
  let outPath: string;
  if (process.argv.length >= 4) {
    inPath = process.argv[2];
    outPath = process.argv[3];
  } else {
    const inDir = process.env.MAKEFUN_INPUT_DIR ?? "/input";
    const outDir = process.env.MAKEFUN_OUTPUT_DIR ?? "/output";
    const files = readdirSync(inDir).filter((f) => f.endsWith(".in")).sort();
    if (files.length === 0) {
      mkdirSync(outDir, { recursive: true });
      writeFileSync(join(outDir, "answer.out"), JSON.stringify({ ranked: [] }));
      return;
    }
    const id = basename(files[0], ".in");
    inPath = join(inDir, files[0]);
    outPath = join(outDir, `${id}.out`);
  }

  let ranked: string[] = [];
  try {
    const snap = JSON.parse(readFileSync(inPath, "utf8"));
    const games: Game[] = Array.isArray(snap.games) ? snap.games : [];
    const nDays = games.length > 0 ? games[0].daily_visits.length : 14;

    // Week-level stats.
    const totals: number[] = new Array(nDays).fill(0);
    for (const g of games) {
      for (let i = 0; i < Math.min(nDays, g.daily_visits.length); i++) totals[i] += g.daily_visits[i];
    }
    const drift = Math.log(
      Math.max(1, sumLast(totals, 3) / 3) / Math.max(1, sumFirst(totals, 3) / 3),
    );
    const slopesAll: number[] = [];
    const slopesEst: number[] = [];
    for (const g of games) {
      const s = logLin(g.daily_visits);
      slopesAll.push(s);
      if (g.visits >= 25000) slopesEst.push(s);
    }
    const medS14 = median(slopesAll);
    const estMed = slopesEst.length > 0 ? median(slopesEst) : 0;

    // Per-game breakout probability.
    const cand: { id: string; p: number }[] = [];
    let maxP = 0;
    for (const g of games) {
      if (!(g.visits < 25000)) continue;
      const f = gameFeatures(g, drift, medS14);
      let z = W_INT;
      for (let j = 0; j < f.length; j++) z += W_COEF[j] * ((f[j] - MU[j]) / SD[j]);
      const p = sigmoid(z);
      if (p > maxP) maxP = p;
      cand.push({ id: String(g.id), p });
    }
    cand.sort((a, b) => (b.p - a.p) || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));

    // P(no breakout at all) from platform drift + established-game slope.
    let pNone = sigmoid((0.085 - drift) / 0.02 + (-0.017 - estMed) / 0.004);
    // Safety valve on the gate: a single near-certain candidate (p >= 0.7)
    // caps P(no breakout) at 0.2, so a flat-looking week cannot veto a
    // breakout the per-game model is confident about.
    if (maxP >= 0.7) pNone = Math.min(pNone, 0.2);

    // Choose k by deterministic Monte-Carlo over the fitted probabilities.
    const N_SAMPLES = 4000;
    const rng = mulberry32(12345);
    const order = cand.map((_, i) => i);
    const cumScore = new Array(11).fill(0);
    let nWithBreakout = 0;
    for (let s = 0; s < N_SAMPLES; s++) {
      let B = 0;
      let cum = 0;
      const scores = new Array(11).fill(0);
      // Count breakouts over all candidates; accumulate the numerator for the
      // top-k lists as we go (candidates are already sorted by p).
      for (let i = 0; i < cand.length; i++) {
        const hit = rng() < cand[i].p ? 1 : 0;
        B += hit;
        if (i < 10 && hit) cum += W[i];
        if (i < 10) scores[i + 1] = cum;
      }
      if (B >= 1) {
        nWithBreakout++;
        for (let k = 1; k <= 10; k++) {
          const n = Math.max(k, Math.min(B, 10));
          let den = 0;
          for (let i = 0; i < n; i++) den += W[i];
          cumScore[k] += scores[k] / den;
        }
      }
    }
    let bestK = 0;
    let bestE = pNone; // k = 0 scores 1 exactly when the week has no breakout.
    for (let k = 1; k <= 10; k++) {
      const e = nWithBreakout > 0 ? (1 - pNone) * (cumScore[k] / nWithBreakout) : 0;
      if (e > bestE + 1e-9) { bestE = e; bestK = k; }
    }
    ranked = cand.slice(0, bestK).map((c) => c.id);
  } catch {
    ranked = []; // Any failure still writes a valid (empty) answer.
  }

  const slash = outPath.lastIndexOf("/");
  const outDir = slash >= 0 ? outPath.slice(0, slash) : ".";
  if (!existsSync(outDir)) mkdirSync(outDir, { recursive: true });
  writeFileSync(outPath, JSON.stringify({ ranked }) + "\n");
}

main();
