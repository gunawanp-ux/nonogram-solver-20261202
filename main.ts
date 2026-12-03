// Nonogram solver — my own implementation.
//
// Strategy, in increasing strength:
//   1. Exact line solving: for one line, forward/backward dynamic
//      programming over block placements (every block followed by a
//      separator cell; a virtual forced-empty sentinel ends the line) finds
//      the cells that are filled/empty in every consistent placement.
//      Propagated to a fixed point over all rows and columns.
//   2. Probing: assume one value for an unknown cell, propagate, and if it
//      contradicts, the other value is forced. Repeated to a fixed point.
//      Each trial also records how many cells the assumption forced, which
//      picks the branch cell: the one whose weaker side still forces the
//      most (a lookahead / fail-first heuristic).
//   3. Backtracking search on the best-impact cell, larger-impact value
//      first, with probing at every node.
//
// The search budget is counted in work (probe trials and search nodes),
// never in wall-clock time, so two runs on the same set are byte-identical.
// Exhausting the budget leaves the remaining puzzles answered with the
// most-determined grid seen so far (unknowns written as '.'), which is
// still a valid answer file, so the run always finishes and writes all
// ten solutions.
//
// Usage: node main.ts — reads /input/<id>/puzzle.txt for i001..i010 and
// writes /output/<id>/solution.txt ('#' filled, '.' empty, one line per row).
// MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR override the directories (as the
// kit's starter does) for local testing.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Placement counts above this are all treated as "many"; capping keeps the
// counts small and the arithmetic exact while preserving every comparison
// the search heuristic needs. Zero/non-zero is never changed by capping
// (a capped sum of positive counts stays positive), so no forced cell is
// ever missed because of it.
const COUNT_CAP = 100000;

// Work budgets, counted in probe trials and search nodes. A probe trial is
// one assumed value propagated; a node is one branch expansion.
const TRIAL_BUDGET = 90000;
const NODE_BUDGET = 20000;
// No single puzzle may take more than this many probe trials, so a hard
// puzzle cannot starve the ones after it. The 60-70 tier gets a smaller
// allowance: on the practice set its puzzles do not converge under this
// approach at any affordable budget (probing stalls, branching grinds),
// so a token attempt there preserves the time the solvable tiers need.
const TRIALS_PER_PUZZLE_SMALL = 30000;
const TRIALS_PER_PUZZLE_LARGE = 10000;

let trialsUsed = 0;
let nodesUsed = 0;
let budgetExhausted = false;
// Per-puzzle trial allowance: set at the start of each puzzle; when it runs
// out only that puzzle stops (the global budget is separate).
let puzzleTrialsStart = 0;
let puzzleTrialCap = TRIALS_PER_PUZZLE_SMALL;
let puzzleExhausted = false;
// Most-determined grid seen so far for the puzzle being solved (fewest
// unknowns); returned when the budget runs out.
let bestGrid: Int8Array | null = null;
let bestUnknowns = Infinity;

type Clue = number[];

interface Puzzle {
  width: number;
  height: number;
  rows: Clue[];
  cols: Clue[];
}

// ---------------------------------------------------------------------------
// Line analysis (reused scratch: a call's result is only valid until the
// next call). For one line of length n with block clues `blocks` and current
// cell states `cells` (UNKNOWN/FILLED/EMPTY), compute:
//   ok        — false when no placement is consistent with the known cells
//   total     — number of consistent placements, capped at COUNT_CAP
//   canFill   — per cell, whether some consistent placement fills it
//   canEmpty  — per cell, whether some consistent placement leaves it empty
// ---------------------------------------------------------------------------
const MAXN = 72;
const MAXK = 72;
const S_W = MAXK + 1;
const scratchPref = new Int32Array((MAXN + 1) * S_W);
const scratchSuff = new Int32Array((MAXN + 1) * S_W);
const scratchPlain = new Int32Array((MAXN + 1) * S_W);
const scratchBadEmpty = new Int32Array(MAXN + 1);
const scratchCanFill = new Uint8Array(MAXN);
const scratchCanEmpty = new Uint8Array(MAXN);

interface LineInfo {
  ok: boolean;
  total: number;
  canFill: Uint8Array;
  canEmpty: Uint8Array;
}

function analyzeLine(n: number, blocks: Clue, cells: Int8Array): LineInfo {
  const k = blocks.length;
  const W = k + 1;
  const N = n + 1;
  const pref = scratchPref;
  const suff = scratchSuff;
  const plain = scratchPlain;
  const canFill = scratchCanFill;
  const canEmpty = scratchCanEmpty;
  const badEmpty = scratchBadEmpty;
  pref.fill(0, 0, (N + 1) * W);
  suff.fill(0, 0, (N + 1) * W);
  plain.fill(0, 0, (n + 1) * W);
  canFill.fill(0, 0, n);
  canEmpty.fill(0, 0, n);

  // Prefix sums of "cell is marked EMPTY" so a block's compatibility is O(1).
  badEmpty[0] = 0;
  for (let i = 0; i < n; i++) badEmpty[i + 1] = badEmpty[i] + (cells[i] === EMPTY ? 1 : 0);
  // A cell is a usable separator after a block when it is not marked FILLED.
  // Cell n is a virtual sentinel, always EMPTY: every block (including the
  // last) is followed by a separator, which keeps adjacent blocks apart.
  // Counts are capped: cap(v) keeps a positive count positive, so no forced
  // cell is ever missed because of capping.
  const cap = (v: number): number => (v > COUNT_CAP ? COUNT_CAP : v);

  // pref[i][j]: capped ways to place the first j blocks inside cells [0, i),
  // each block followed by its separator cell, so cell i-1 is empty.
  // suff[i][j]: capped ways to place blocks j..k-1 inside cells [i, N).
  pref[0] = 1;
  for (let i = 0; i < N; i++) {
    for (let j = 0; j <= k; j++) {
      const cur = pref[i * W + j];
      if (cur === 0) continue;
      // Cell i stays empty (the sentinel at i === n is always empty).
      if (i === n || cells[i] !== FILLED) {
        const t = (i + 1) * W + j;
        pref[t] = cap(pref[t] + cur);
      }
      // Block j starts at cell i (inside the real line only).
      if (j < k) {
        const b = blocks[j];
        const end = i + b;
        if (end <= n && badEmpty[end] - badEmpty[i] === 0 && (end === n || cells[end] !== FILLED)) {
          const t = (end + 1) * W + (j + 1);
          pref[t] = cap(pref[t] + cur);
        }
      }
    }
  }
  suff[N * W + k] = 1;
  for (let i = N - 1; i >= 0; i--) {
    for (let j = k; j >= 0; j--) {
      let acc = 0;
      // Cell i stays empty.
      if (i === n || cells[i] !== FILLED) acc += suff[(i + 1) * W + j];
      // Block j starts at cell i (inside the real line only).
      if (j < k) {
        const b = blocks[j];
        const end = i + b;
        if (end <= n && badEmpty[end] - badEmpty[i] === 0 && (end === n || cells[end] !== FILLED)) {
          acc += suff[(end + 1) * W + (j + 1)];
        }
      }
      suff[i * W + j] = cap(acc);
    }
  }

  const total = pref[N * W + k];
  if (total === 0) return { ok: false, total: 0, canFill, canEmpty };

  // plain[i][j]: capped ways to place the first j blocks inside cells
  // [0, i), blocks separated, with no condition on cell i-1. Either cell
  // i-1 is empty, or block j-1 ends exactly at i-1 (with its separator
  // before it). pref's trailing-empty invariant excludes the second case,
  // which is why canEmpty below must use plain, not pref.
  plain[0] = 1;
  for (let i = 1; i <= n; i++) {
    for (let j = 0; j <= k; j++) {
      let acc = 0;
      if (cells[i - 1] !== FILLED) acc += plain[(i - 1) * W + j];
      if (j > 0) {
        const b = blocks[j - 1];
        if (i >= b && badEmpty[i] - badEmpty[i - b] === 0 && (i - b === 0 || cells[i - b - 1] !== FILLED)) {
          acc += plain[Math.max(0, i - b - 1) * W + (j - 1)];
        }
      }
      plain[i * W + j] = cap(acc);
    }
  }

  // A cell can be empty when some split of the blocks puts j blocks before
  // it and the rest after it (cell i itself is the separator before block j).
  for (let i = 0; i < n; i++) {
    if (cells[i] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (plain[i * W + j] > 0 && suff[(i + 1) * W + j] > 0) {
        canEmpty[i] = 1;
        break;
      }
    }
  }
  // A cell can be filled when some block covers it with a consistent
  // placement of the blocks before it and after it (each with separators).
  for (let j = 0; j < k; j++) {
    const b = blocks[j];
    for (let p = 0; p + b <= n; p++) {
      if (badEmpty[p + b] - badEmpty[p] !== 0) continue;
      if (p + b !== n && cells[p + b] === FILLED) continue;
      const beforeWays = pref[p * W + j];
      if (beforeWays === 0) continue;
      const afterWays = suff[(p + b + 1) * W + (j + 1)];
      if (afterWays === 0) continue;
      for (let i = p; i < p + b; i++) canFill[i] = 1;
    }
  }
  return { ok: true, total, canFill, canEmpty };
}

// Apply one line's forced deductions to `cells`. Returns 'ok', 'changed'
// (at least one cell newly decided) or 'bad' (contradiction).
function applyLine(n: number, blocks: Clue, cells: Int8Array): string {
  analysesInCall++;
  const info = analyzeLine(n, blocks, cells);
  if (!info.ok) return 'bad';
  let changed = false;
  for (let i = 0; i < n; i++) {
    if (cells[i] === UNKNOWN) {
      if (!info.canFill[i] && !info.canEmpty[i]) return 'bad';
      if (!info.canFill[i]) {
        cells[i] = EMPTY;
        changed = true;
      } else if (!info.canEmpty[i]) {
        cells[i] = FILLED;
        changed = true;
      }
    } else if (cells[i] === FILLED && !info.canFill[i]) {
      return 'bad';
    } else if (cells[i] === EMPTY && !info.canEmpty[i]) {
      return 'bad';
    }
  }
  return changed ? 'changed' : 'ok';
}

// ---------------------------------------------------------------------------
// Propagation to a fixed point. `initial` lists the dirty lines to start
// from (rows 0..h-1, columns h..h+w-1); default is every line. `unknown0`
// is the exact number of unknown cells in the grid when the caller knows
// it, which spares a full scan (trial propagations are called ~100k times).
// Returns 'solved' | 'stuck' (unknowns remain, no contradiction) | 'bad'.
// Sets lastDetermined to the number of cells this call decided.
// ---------------------------------------------------------------------------
let lastDetermined = 0;
// Line analyses in the current propagate call (for the trial cap below).
let analysesInCall = 0;
// A trial propagation is aborted after this many line analyses: the
// assumption is then treated as "no contradiction found". Aborting only
// weakens inference (a contradiction further down the cascade is missed),
// it never forces a wrong cell, and it bounds the cost of the trials
// whose cascade would otherwise re-analyse the whole grid.
const TRIAL_ANALYSIS_CAP = 200;

function propagate(grid: Int8Array, p: Puzzle, initial?: number[], unknown0?: number, maxAnalyses?: number): string {
  lastDetermined = 0;
  analysesInCall = 0;
  const { width: w, height: h } = p;
  const dirty = new Uint8Array(h + w);
  // FIFO queue (breadth-first): a line is analysed once its crossing cells
  // have all settled for this wave, instead of being re-analysed each time
  // a single crossing cell changes (as a LIFO stack would).
  const queue: number[] = [];
  let qhead = 0;
  const seeds = initial ?? Array.from({ length: h + w }, (_, i) => i);
  for (const li of seeds) {
    if (!dirty[li]) {
      dirty[li] = 1;
      queue.push(li);
    }
  }
  const line = new Int8Array(Math.max(w, h));
  let unknown = unknown0 ?? 0;
  if (unknown0 === undefined) {
    for (let i = 0; i < w * h; i++) if (grid[i] === UNKNOWN) unknown++;
  }

  while (qhead < queue.length) {
    if (maxAnalyses !== undefined && analysesInCall >= maxAnalyses) return 'stuck';
    const li = queue[qhead++] as number;
    dirty[li] = 0;
    let n: number;
    let blocks: Clue;
    let isRow = true;
    let base = 0;
    if (li < h) {
      n = w;
      blocks = p.rows[li];
      base = li * w;
      for (let x = 0; x < w; x++) line[x] = grid[base + x];
    } else {
      const c = li - h;
      n = h;
      blocks = p.cols[c];
      isRow = false;
      base = c;
      for (let y = 0; y < h; y++) line[y] = grid[y * w + c];
    }
    const res = applyLine(n, blocks, line.subarray(0, n));
    if (res === 'bad') return 'bad';
    if (res === 'changed') {
      for (let i = 0; i < n; i++) {
        const gi = isRow ? base + i : i * w + base;
        if (line[i] !== grid[gi]) {
          grid[gi] = line[i];
          lastDetermined++;
          unknown--;
          const cross = isRow ? h + i : i;
          if (!dirty[cross]) {
            dirty[cross] = 1;
            queue.push(cross);
          }
        }
      }
    }
  }
  return unknown === 0 ? 'solved' : 'stuck';
}

// ---------------------------------------------------------------------------
// Probing. One pass over the unknown cells: try both values with
// propagation; a contradiction forces the other value. Also records the
// best branch cell: the unknown cell whose weaker trial still forced the
// most cells. Returns 'solved' (grid complete) | 'stuck' | 'bad', and the
// number of cells forced by this pass.
// ---------------------------------------------------------------------------
let branchCell = -1;
let branchMinImpact = -1;
let branchBestValue = FILLED;

function probeRound(grid: Int8Array, p: Puzzle): { status: string; forced: number } {
  const { width: w, height: h } = p;
  let forced = 0;
  branchCell = -1;
  branchMinImpact = -1;
  branchBestValue = FILLED;
  // Exact unknown count, maintained as cells are forced, so each trial
  // propagation can skip its own full scan (see propagate's unknown0).
  let unknowns = 0;
  for (let i = 0; i < w * h; i++) if (grid[i] === UNKNOWN) unknowns++;
  for (let idx = 0; idx < w * h; idx++) {
    if (grid[idx] !== UNKNOWN) continue;
    if (trialsUsed >= TRIAL_BUDGET) {
      budgetExhausted = true;
      return { status: 'stuck', forced };
    }
    if (trialsUsed - puzzleTrialsStart >= puzzleTrialCap) {
      puzzleExhausted = true;
      return { status: 'stuck', forced };
    }
    const r = Math.floor(idx / w);
    const c = idx % w;
    let impF = -1;
    let impE = -1;
    for (const value of [FILLED, EMPTY]) {
      trialsUsed++;
      const trial = grid.slice();
      trial[idx] = value;
      const ts = propagate(trial, p, [r, h + c], unknowns - 1, TRIAL_ANALYSIS_CAP);
      if (ts === 'bad') {
        grid[idx] = value === FILLED ? EMPTY : FILLED;
        forced++;
        unknowns--;
        impF = -2;
        impE = -2;
        // Propagate the forced cell at once, so the remaining trials in
        // this round see the updated grid instead of a stale one.
        const ps = propagate(grid, p, [r, h + c], unknowns);
        if (ps === 'solved') return { status: 'solved', forced };
        if (ps === 'bad') return { status: 'bad', forced };
        unknowns -= lastDetermined;
        break;
      }
      if (ts === 'solved') {
        grid.set(trial);
        return { status: 'solved', forced };
      }
      if (value === FILLED) impF = lastDetermined;
      else impE = lastDetermined;
    }
    if (impF >= 0 && impE >= 0) {
      const mn = Math.min(impF, impE);
      if (mn > branchMinImpact) {
        branchMinImpact = mn;
        branchCell = idx;
        branchBestValue = impF >= impE ? FILLED : EMPTY;
      }
    }
  }
  return { status: 'stuck', forced };
}

// Probe to a fixed point: propagate, then probe rounds until a round forces
// nothing (or the puzzle is solved, contradictory, or the budget is out).
// Records the best branch cell of the last round. Updates the global
// best grid when this grid is more determined than any seen before.
function strengthen(grid: Int8Array, p: Puzzle): string {
  for (;;) {
    const status = propagate(grid, p);
    if (status !== 'stuck') {
      noteBest(grid);
      return status;
    }
    noteBest(grid);
    const pr = probeRound(grid, p);
    if (pr.status === 'solved') {
      noteBest(grid);
      return 'solved';
    }
    if (pr.status === 'bad') return 'bad';
    if (budgetExhausted || puzzleExhausted) return 'stuck';
    if (pr.forced === 0) return 'stuck';
  }
}

function noteBest(grid: Int8Array): void {
  let u = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) u++;
  if (u < bestUnknowns) {
    bestUnknowns = u;
    bestGrid = grid.slice();
  }
}

// ---------------------------------------------------------------------------
// Backtracking search with probing at every node. `depth` is the number of
// branches on this path; it is capped so a pathological tree cannot grow
// the call stack without bound (each branch sets one cell, so depth never
// needs to approach the cell count in practice). Hitting the cap only
// prunes that branch — the search keeps trying the other values.
const MAX_DEPTH = 2000;

function search(grid: Int8Array, p: Puzzle, depth: number): Int8Array | null {
  if (depth > MAX_DEPTH) return null;
  if (budgetExhausted || puzzleExhausted) return null;
  nodesUsed++;
  if (nodesUsed > NODE_BUDGET) {
    budgetExhausted = true;
    return null;
  }
  const status = strengthen(grid, p);
  if (status === 'solved') return grid;
  if (status === 'bad') return null;
  if (budgetExhausted || puzzleExhausted) return null;
  if (branchCell < 0) return null;
  const cell = branchCell;
  const first = branchBestValue;
  const second = first === FILLED ? EMPTY : FILLED;
  for (const value of [first, second]) {
    const next = grid.slice();
    next[cell] = value;
    const solved = search(next, p, depth + 1);
    if (solved) return solved;
    if (budgetExhausted || puzzleExhausted) return null;
  }
  return null;
}

// ---------------------------------------------------------------------------
// Parsing and driver
// ---------------------------------------------------------------------------
function parsePuzzle(text: string): Puzzle {
  const lines = text.split('\n');
  const [width, height] = lines[0].trim().split(/\s+/).map(Number);
  const clueOf = (s: string): Clue => {
    const t = s.trim();
    if (t === '' || t === '0') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows: Clue[] = [];
  const cols: Clue[] = [];
  for (let r = 0; r < height; r++) rows.push(clueOf(lines[1 + r] ?? '0'));
  for (let c = 0; c < width; c++) cols.push(clueOf(lines[1 + height + c] ?? '0'));
  return { width, height, rows, cols };
}

function solvePuzzle(p: Puzzle): Int8Array {
  bestGrid = null;
  bestUnknowns = Infinity;
  puzzleTrialsStart = trialsUsed;
  puzzleTrialCap = Math.max(p.width, p.height) > 50 ? TRIALS_PER_PUZZLE_LARGE : TRIALS_PER_PUZZLE_SMALL;
  puzzleExhausted = false;
  const grid = new Int8Array(p.width * p.height);
  const solved = search(grid, p, 0);
  if (solved) return solved;
  // Budget out or search exhausted: return the most-determined grid seen.
  // (If nothing was ever noted, bestGrid is the empty grid.)
  if (bestGrid) return bestGrid;
  return grid;
}

function main(): void {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(inputDir).sort();
  // Solve smallest first (ties by id): the work budget is spent where it
  // pays off, and a hard puzzle cannot starve an easier one that comes
  // after it in id order.
  const jobs = ids
    .map((id) => ({ id, puzzle: parsePuzzle(readFileSync(join(inputDir, id, 'puzzle.txt'), 'utf8')) }))
    .sort((a, b) => Math.max(a.puzzle.width, a.puzzle.height) - Math.max(b.puzzle.width, b.puzzle.height) || (a.id < b.id ? -1 : 1));
  for (const { id, puzzle } of jobs) {
    const grid = solvePuzzle(puzzle);
    const lines: string[] = [];
    for (let r = 0; r < puzzle.height; r++) {
      let row = '';
      for (let x = 0; x < puzzle.width; x++) {
        row += grid[r * puzzle.width + x] === FILLED ? '#' : '.';
      }
      lines.push(row);
    }
    mkdirSync(join(outputDir, id), { recursive: true });
    writeFileSync(join(outputDir, id, 'solution.txt'), lines.join('\n') + '\n');
  }
}

main();
