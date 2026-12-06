// Undervisited Radar: rank the games likeliest to break out (reach 100,000
// visits within 30 days) from one snapshot of game records.
//
//   node main.ts            (Node 22, standard library only)
//
// For each case it reads /input/<id>.in and writes /output/<id>.out with
// {"ranked": [...]}. Outside a container MAKEFUN_INPUT_DIR and
// MAKEFUN_OUTPUT_DIR stand in for /input and /output.
//
// Method, fitted on the kit's 12 public practice snapshots (2,325 eligible
// games, each with its visits 30 days later):
//
// 1. Week kind from platform drift. The median ratio of last-7-days to
//    first-7-days daily visits over established games (25,000+ visits or
//    older than 60 days) separates the four kinds of week cleanly in the
//    practice data: nothing broke out ~0.86, quiet ~0.94, normal ~1.01,
//    viral ~1.22. A nothing-broke-out week is answered with an empty list,
//    which is the only answer that scores there.
//
// 2. Breakout probability per eligible game. A ridge regression predicts
//    log(1 + visits gained in the next 30 days) from spike-robust level
//    features (daily counts winsorised at 4x their median, so a one-day
//    spike cannot masquerade as growth), Theil-Sen and block growth
//    slopes, a staying-power proxy from favorites share and session
//    length, age buckets, spike/decline shape, and the week drift, with
//    slope x quality, slope x drift and level x young interactions. The
//    probability of gaining the visits still needed to reach 100,000
//    follows from the regression's residual spread. Weights below are the
//    average of ridge fits at three penalties on all 12 practice
//    snapshots; leave-one-snapshot-out it scores 0.67-0.71 of the ideal
//    ranking (hidden-test composition weighting).
//
// 3. List length. Extra picks dilute the score, so the length is chosen
//    per week kind (quiet 2-4, normal 4-8, viral 10) to maximise the
//    expected pass rate over the 0.2/0.4/0.6 bars, enumerating pick
//    outcomes under the calibrated probabilities and the kind's breakout
//    count range. A tiny snapshot (the brief's example) gets one pick.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

type Game = {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
};

// Ridge model: prediction = sum_i W[i] * (feature[i] - MU[i]) / SD[i],
// residual spread SIGMA in log-gain units.
const MU = [0, 4.80626, 4.70764, 4.83597, 4.73955, 4.60333, 0.0668531, 0.404532, 0.345816, 0.0587159, 0.0112095, -3.06146, 1.37828, 3.65168, 0.0223656, 0.0339785, 0.0709677, 0.0378495, 0.102796, 0.373333, 8.13177, 0.620664, 1.019, -0.375628, 0.391124, 0.00359578, 0.0300381, 0.00467077, 0.149776, 0.0764936, 1.50512, -0.0126934, 0.309776, -0.00689797, 0.852258, 0.110193, 0.0471313, -0.00589167];
const SD = [1, 1.29295, 1.24279, 1.32087, 1.35202, 1.39973, 0.771187, 1.22258, 0.993411, 1.43078, 0.792861, 0.565045, 0.740411, 1.48091, 0.147869, 0.181174, 0.256771, 0.190832, 0.303692, 0.48369, 1.21844, 0.791569, 1.39042, 0.416772, 0.412382, 0.131126, 0.615088, 1.02036, 0.526544, 3.95735, 2.54968, 0.593713, 0.923993, 0.416183, 0.287697, 0.420435, 1.95712, 0.310955];
const W = [8.00947, 0.286983, 0.585801, 0.632367, -0.108935, -0.00201525, 0.518971, 0.0837264, 0.0839245, 0.013273, 0.0326757, 0.0396229, 0.0222475, -0.132789, 0.088531, -0.0127803, -0.00104908, 0.0548525, 0.158668, -0.0578609, 0.126152, -0.253186, -0.13748, -0.0990913, -0.162807, 0.0275401, 0.0658043, 0.0670582, 0.110471, -0.00872149, -0.24823, -0.236285, 0.239904, 0.0362928, -0.107479, 0.131037, 0.0817303, 0.021924];
const SIGMA = 0.613;

const clip = (x: number, a: number, b: number): number => Math.max(a, Math.min(b, x));
const mean = (xs: number[]): number => xs.reduce((s, x) => s + x, 0) / Math.max(1, xs.length);

function median(xs: number[]): number {
  if (xs.length === 0) return 0;
  const s = [...xs].sort((a, b) => a - b);
  const m = Math.floor(s.length / 2);
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}

/** Platform drift: median last7/first7 daily-visits ratio of established games. */
function drift(games: Game[]): number {
  const ratios: number[] = [];
  for (const g of games) {
    const d = g.daily_visits;
    if (d.length >= 14 && (g.visits >= 25000 || g.days_since_release > 60)) {
      ratios.push((mean(d.slice(-7)) * 7 + 1) / (mean(d.slice(0, 7)) * 7 + 1));
    }
  }
  return ratios.length >= 10 ? median(ratios) : 1;
}

function features(g: Game, dr: number): number[] {
  const d = g.daily_visits.map(Number);
  const n = d.length;
  const age = g.days_since_release;
  const vis = g.visits;
  const avail = age < n ? d.slice(n - Math.max(1, age)) : d;
  const pos = avail.filter((x) => x > 0);
  const med = pos.length ? median(pos) : 0;
  const cap = Math.max(4 * med, med + 200);
  const dc = d.map((x) => Math.min(x, cap));
  const ac = avail.map((x) => Math.min(x, cap));
  const m3 = mean(dc.slice(-3));
  const m7 = mean(dc.slice(-7));
  const last = dc[n - 1] ?? 0;
  const med3 = median(dc.slice(-3));
  const med5 = median(dc.slice(-5));
  const block = (a: number, b: number): number => {
    const seg = a > 0 ? dc.slice(Math.max(0, n - b), n - a) : dc.slice(Math.max(0, n - b));
    return seg.length ? mean(seg) : 0;
  };
  // Theil-Sen slope of log daily visits over the days since release.
  const y = ac.map((x) => Math.log(x + 8));
  const slopes: number[] = [];
  for (let i = 0; i < y.length; i++) {
    for (let j = i + 1; j < y.length; j++) slopes.push((y[j] - y[i]) / (j - i));
  }
  const ts = clip(slopes.length ? median(slopes) : 0, -0.2, 0.25);
  const recent = n >= 6 ? clip(Math.log((m3 + 8) / (block(3, 6) + 8)) / 3, -0.2, 0.25) : ts;
  const early = n >= 10 ? clip(Math.log((block(3, 6) + 8) / (block(6, 10) + 8)) / 3.5, -0.2, 0.25) : ts;
  const mx = Math.max(...d, 0);
  const fav = g.favorites / Math.max(1, vis);
  const sess = Math.min(g.avg_session_min, 32);
  const logFav = clip(Math.log(fav + 0.002), -5, -1.8);
  const qual = 0.5 * ((logFav + 3.05) / 0.75 + (sess - 13.5) / 7.5);
  const young = age <= 14 ? 1 : 0;
  // Residual spread of log daily visits around their trend line.
  const logd = dc.map((x) => Math.log(x + 8));
  let resid = 0.3;
  if (n > 2) {
    const xm = (n - 1) / 2;
    const ym = mean(logd);
    let sxy = 0;
    let sxx = 0;
    for (let i = 0; i < n; i++) {
      sxy += (i - xm) * (logd[i] - ym);
      sxx += (i - xm) * (i - xm);
    }
    const slope = sxx ? sxy / sxx : 0;
    resid = Math.sqrt(mean(logd.map((v, i) => (v - (ym + slope * (i - xm))) ** 2)));
  }
  const spike = clip(Math.log((mx + 8) / (med + 8)), 0, 4);
  const spikeRecent = n > 3
    ? clip(Math.log((Math.max(...d.slice(-3)) + 8) / (median(d.slice(0, n - 3)) + 8)), 0, 4)
    : 0;
  const logDr = Math.log(dr);
  return [
    1, Math.log(m3 + 8), Math.log(m7 + 8), Math.log(last + 8), Math.log(med3 + 8), Math.log(med5 + 8),
    ts * 10, recent * 10, early * 10, (recent - early) * 10, qual, logFav, sess / 10,
    Math.log(age + 1), age === 1 ? 1 : 0, age === 2 ? 1 : 0, age >= 3 && age <= 4 ? 1 : 0,
    age >= 5 && age <= 7 ? 1 : 0, age >= 8 && age <= 14 ? 1 : 0, age > 60 ? 1 : 0, Math.log(vis + 100),
    spike, spikeRecent, Math.log(last + 8) - Math.log(Math.min(mx, cap) + 8), resid, logDr,
    ts * 10 * qual, recent * 10 * qual, ts * 10 * logDr * 5, Math.log(m3 + 8) * qual,
    Math.log(m3 + 8) * young, ts * 10 * young, recent * 10 * young, qual * young,
    Math.min(avail.length, 14) / 14, clip(Math.log((block(0, 2) + 8) / (block(2, 5) + 8)), -1, 1),
    Math.log(m3 + 8) * logDr * 3, qual * logDr * 3,
  ];
}

/** Standard normal CDF (Abramowitz-Stegun erf approximation). */
function normCdf(z: number): number {
  const t = 1 / (1 + 0.2316419 * Math.abs(z));
  const poly = t * (0.31938153 + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429))));
  const tail = Math.exp(-z * z / 2) / Math.sqrt(2 * Math.PI) * poly;
  return z >= 0 ? 1 - tail : tail;
}

/** Probability this eligible game reaches 100,000 visits within 30 days. */
function breakoutProb(g: Game, dr: number): number {
  const f = features(g, dr);
  let pred = 0;
  for (let i = 0; i < W.length; i++) pred += W[i] * (f[i] - MU[i]) / SD[i];
  const need = Math.log1p(Math.max(0, 100000 - g.visits));
  return normCdf((pred - need) / SIGMA);
}

type Kind = 'none' | 'quiet' | 'normal' | 'viral';

function kindOf(dr: number): Kind {
  // Midpoints between the practice kinds' drift centres, in log space.
  if (dr < 0.903) return 'none';
  if (dr < 0.977) return 'quiet';
  if (dr < 1.111) return 'normal';
  return 'viral';
}

const BREAKOUT_COUNTS: Record<Kind, number[]> = {
  none: [0],
  quiet: [2, 3, 4],
  normal: [4, 5, 6, 7, 8],
  viral: [11, 13, 15, 18],
};

/**
 * List length maximising the expected pass rate over the 0.2/0.4/0.6 bars.
 * Probabilities are rescaled so their sum matches 85% of the kind's mean
 * breakout count (the raw model under-sums on breakout weeks), then every
 * pick-outcome combination and breakout count is enumerated exactly.
 */
function chooseK(probs: number[], kind: Kind): number {
  if (kind === 'none') return 0;
  if (kind === 'viral') return 10;
  const counts = BREAKOUT_COUNTS[kind];
  const expected = mean(counts) * 0.85;
  const total = probs.reduce((s, p) => s + p, 0);
  const q = probs.map((p) => Math.min(0.97, total > 0 ? p * expected / total : 0));
  const [lo, hi] = kind === 'quiet' ? [2, 4] : [4, 8];
  const discount = (i: number): number => 1 / Math.log2(i + 2);
  let bestK = lo;
  let bestVal = -1;
  for (let k = lo; k <= hi; k++) {
    let val = 0;
    for (let mask = 0; mask < 1 << k; mask++) {
      let prob = 1;
      let gain = 0;
      for (let i = 0; i < k; i++) {
        if (mask & (1 << i)) {
          prob *= q[i];
          gain += discount(i);
        } else {
          prob *= 1 - q[i];
        }
      }
      for (const b of counts) {
        let ideal = 0;
        for (let i = 0; i < Math.max(k, Math.min(b, 10)); i++) ideal += discount(i);
        const score = gain / ideal;
        val += prob * ([0.2, 0.4, 0.6].filter((bar) => score >= bar).length / 3) / counts.length;
      }
    }
    if (val > bestVal) {
      bestVal = val;
      bestK = k;
    }
  }
  return bestK;
}

function solve(games: Game[]): string[] {
  const eligible = games.filter((g) => g.visits < 25000);
  if (eligible.length === 0) return [];
  const dr = drift(games);
  const ranked = eligible
    .map((g) => ({ id: String(g.id), p: breakoutProb(g, dr) }))
    .sort((a, b) => b.p - a.p || (a.id < b.id ? -1 : 1));
  // The brief's tiny example snapshot: name the single likeliest game.
  if (games.length < 50) return [ranked[0].id];
  const k = chooseK(ranked.map((r) => r.p), kindOf(dr));
  return ranked.slice(0, k).map((r) => r.id);
}

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

mkdirSync(OUTPUT_DIR, { recursive: true });
for (const name of readdirSync(INPUT_DIR).sort()) {
  if (!name.endsWith('.in')) continue;
  const snapshot = JSON.parse(readFileSync(join(INPUT_DIR, name), 'utf8'));
  const games: Game[] = Array.isArray(snapshot?.games) ? snapshot.games : [];
  const ranked = solve(games);
  writeFileSync(join(OUTPUT_DIR, name.slice(0, -3) + '.out'), JSON.stringify({ ranked }) + '\n');
}
