// Nonogram solver for make.fun nonogram-solver-01-run-20261202.
// Written from scratch.
//  * Exact line DP (forward/backward feasibility over block placements,
//    O(n*k) with prefix sums) and propagation to a fixed point.
//  * Line-placement probing (sound: only lines whose placement count is
//    small enough to enumerate completely).
//  * Loopy belief propagation over the row/column clue factors (log-space
//    forward/backward DP per line, damped messages), run ONCE at the root
//    of the search to estimate each cell's marginal; a depth-first search
//    then branches on the most certain cell first, trying its likelier
//    value first. (Refreshing BP mid-search was measured to HURT the
//    hardest puzzles badly — on i008 it turned a 1,637-node solve into a
//    514,423-node one — because the messages oscillate instead of
//    converging; the single root estimate plus propagation guides the
//    search far better.)
// Deterministic: every choice is ordered and every search phase is bounded
// by a fixed node/round/iteration count, never by wall-clock time, so two
// runs write identical bytes. The wall-clock deadline is only an emergency
// valve (54 s) that never fires in a normal run.
//
// Usage: node main.ts  (reads /input/<id>/puzzle.txt, writes
// /output/<id>/solution.txt; MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR override)
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// ---------------------------------------------------------------- puzzle IO
function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return { width, height, rows, cols };
}

function gridText(puzzle, grid) {
  const { width, height } = puzzle;
  const out = [];
  for (let y = 0; y < height; y++) {
    let s = '';
    for (let x = 0; x < width; x++) s += grid[y * width + x] === FILLED ? '#' : '.';
    out.push(s);
  }
  return out.join('\n') + '\n';
}

function verify(puzzle, grid) {
  const { width: W, height: H, rows, cols } = puzzle;
  const clueOf = (cells) => {
    const out = [];
    let run = 0;
    for (const c of cells) {
      if (c === FILLED) run++;
      else if (run > 0) { out.push(run); run = 0; }
    }
    if (run > 0) out.push(run);
    return out;
  };
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) {
    if (!same(clueOf(grid.subarray(y * W, (y + 1) * W)), rows[y])) return false;
  }
  for (let x = 0; x < W; x++) {
    const col = new Int8Array(H);
    for (let y = 0; y < H; y++) col[y] = grid[y * W + x];
    if (!same(clueOf(col), cols[x])) return false;
  }
  return true;
}

// ------------------------------------------------------- exact line analysis
// One line (cells 0/1/2) against its clue: the cells every consistent
// placement agrees on, whether any placement exists, and (capped) how many
// placements exist. Forward table fwd[j][i]: first j blocks fit in cells
// [0,i). Backward table bwd[j][i]: blocks j..k-1 fit in cells [i,n).
// Prefix sums make every segment test O(1), so a line costs O(n*k).
// Scratch buffers are shared across calls (never re-entrant) to avoid
// allocation churn inside the search.
const LS = { n: 0, k: 0, emp: null, fil: null, fwd: null, bwd: null, cnt: null, forced: null, mark: null };
function lineScratch(n, k) {
  if (LS.n < n || LS.k < k) {
    const N = Math.max(n, LS.n);
    const K = Math.max(k, LS.k);
    LS.n = N; LS.k = K;
    LS.emp = new Int32Array(N + 1);
    LS.fil = new Int32Array(N + 1);
    LS.fwd = new Uint8Array((K + 1) * (N + 1));
    LS.bwd = new Uint8Array((K + 1) * (N + 2));
    LS.cnt = new Float64Array((K + 1) * (N + 1));
    LS.forced = new Int8Array(N);
    LS.mark = new Int32Array(N + 1);
  }
}

const COUNT_CAP = 4096;

function analyseLine(cells, clue) {
  const n = cells.length;
  const k = clue.length;
  const W = n + 1;
  const BW = n + 2;
  lineScratch(n, k);
  const { emp, fil, fwd, bwd, cnt, forced, mark } = LS;
  for (let i = 0; i < n; i++) {
    emp[i + 1] = emp[i] + (cells[i] === EMPTY ? 1 : 0);
    fil[i + 1] = fil[i] + (cells[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => emp[b] === emp[a];
  // Boundary entries the recurrences never write: reset every call, because
  // the scratch is shared and a previous call with a different line length
  // may have left nonzero values at these indices.
  emp[0] = 0; fil[0] = 0;
  for (let j = 1; j <= k; j++) { fwd[j * W] = 0; cnt[j * W] = 0; }
  for (let j = 0; j < k; j++) bwd[j * BW + n] = 0;
  fwd[0] = 1; cnt[0] = 1;
  for (let i = 1; i <= n; i++) {
    const ok = cells[i - 1] !== FILLED;
    fwd[i] = ok && fwd[i - 1] ? 1 : 0;
    cnt[i] = ok ? cnt[i - 1] : 0;
  }
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W;
    for (let i = 1; i <= n; i++) {
      let ok = 0;
      let c = 0;
      if (cells[i - 1] !== FILLED && fwd[base + i - 1]) { ok = 1; c += cnt[base + i - 1]; }
      const s = i - len;
      if (s >= 0 && noEmpty(s, i)) {
        if (j === 1) {
          if (fwd[s]) { ok = 1; c += cnt[s]; }
        } else if (s >= 1 && cells[s - 1] !== FILLED && fwd[(j - 1) * W + s - 1]) {
          ok = 1; c += cnt[(j - 1) * W + s - 1];
        }
      }
      fwd[base + i] = ok;
      cnt[base + i] = c > COUNT_CAP ? COUNT_CAP : c;
    }
  }
  if (!fwd[k * W + n]) return { ok: false, forced: null, count: 0 };
  for (let i = 0; i <= n; i++) bwd[k * BW + i] = 1;
  for (let i = n - 1; i >= 0; i--) bwd[k * BW + i] = cells[i] !== FILLED && bwd[k * BW + i + 1] ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = n - 1; i >= 0; i--) {
      let ok = 0;
      if (cells[i] !== FILLED && bwd[j * BW + i + 1]) ok = 1;
      const e = i + len;
      if (!ok && e <= n && noEmpty(i, e)) {
        if (j === k - 1) { if (bwd[k * BW + e]) ok = 1; }
        else if (e < n && cells[e] !== FILLED && bwd[(j + 1) * BW + e + 1]) ok = 1;
      }
      bwd[j * BW + i] = ok;
    }
  }
  // Cells that can be filled: mark every feasible block start, then sweep.
  for (let i = 0; i <= n; i++) mark[i] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= n; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && cells[s - 1] !== FILLED && fwd[j * W + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * BW + e] === 1 : e < n && cells[e] !== FILLED && bwd[(j + 1) * BW + e + 1] === 1;
      if (!right) continue;
      mark[s]++;
      mark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < n; c++) {
    run += mark[c];
    if (cells[c] !== UNKNOWN) { forced[c] = cells[c]; continue; }
    const canFill = run > 0;
    let canEmpty = false;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W + c] && bwd[j * BW + c + 1]) { canEmpty = true; break; }
    }
    if (!canEmpty && !canFill) return { ok: false, forced: null, count: 0 };
    forced[c] = canFill && !canEmpty ? FILLED : !canFill && canEmpty ? EMPTY : UNKNOWN;
  }
  return { ok: true, forced: forced.slice(0, n), count: cnt[k * W + n] };
}

// Enumerate every placement of a line consistent with its known cells.
// Returns an array of Int8Array lines (no unknowns). Capped at 512.
function enumerateLine(cells, clue) {
  const n = cells.length;
  const k = clue.length;
  const out = [];
  const cur = new Int8Array(n).fill(EMPTY);
  const need = new Int32Array(k + 1);
  for (let j = k - 1; j >= 0; j--) need[j] = need[j + 1] + clue[j] + (j + 1 < k ? 1 : 0);
  const rec = (j, pos) => {
    if (out.length >= 512) return;
    if (j === k) {
      for (let i = pos; i < n; i++) if (cells[i] === FILLED) return;
      out.push(cur.slice());
      return;
    }
    const len = clue[j];
    for (let s = pos; s + len <= n && n - s >= need[j]; s++) {
      let bad = false;
      for (let i = pos; i < s; i++) if (cells[i] === FILLED) { bad = true; break; }
      if (bad) break;
      for (let i = s; i < s + len; i++) if (cells[i] === EMPTY) { bad = true; break; }
      if (bad) continue;
      // The cell right after a block is its separator: it must not be filled
      // (a later start can still cover it, so this only skips this start).
      if (s + len < n && cells[s + len] === FILLED) continue;
      for (let i = s; i < s + len; i++) cur[i] = FILLED;
      rec(j + 1, s + len + 1);
      for (let i = s; i < s + len; i++) cur[i] = EMPTY;
    }
  };
  rec(0, 0);
  return out;
}

// ------------------------------------------------- belief propagation (BP)
// Log-space forward/backward DP over a line's placements, weighted by the
// incoming log-odds lambda (from the other direction's factor). Returns the
// factor's outgoing log-odds mu per cell, or null when no placement fits.
// Shared scratch (never re-entrant).
const BS = { n: 0, k: 0, P: null, fwd: null, bwd: null, logP1: null, logP0: null, mu: null };
function bpScratch(n, k) {
  if (BS.n < n || BS.k < k) {
    const N = Math.max(n, BS.n);
    const K = Math.max(k, BS.k);
    BS.n = N; BS.k = K;
    BS.P = new Float64Array(N + 1);
    BS.fwd = new Float64Array((K + 1) * (N + 1));
    BS.bwd = new Float64Array((K + 1) * (N + 2));
    BS.logP1 = new Float64Array(N);
    BS.logP0 = new Float64Array(N);
    BS.mu = new Float64Array(N);
  }
}

const NEG = -Infinity;
function lse(a, b) {
  if (a === NEG) return b;
  if (b === NEG) return a;
  const m = a > b ? a : b;
  return m + Math.log1p(Math.exp(-Math.abs(a - b)));
}

function lineBP(cells, clue, lambda) {
  const n = cells.length;
  const k = clue.length;
  const W = n + 1;
  const BW = n + 2;
  bpScratch(n, k);
  const { P, fwd, bwd, logP1, logP0, mu } = BS;
  P[0] = 0;
  for (let i = 0; i < n; i++) P[i + 1] = P[i] + lambda[i];
  // Prefix counts of EMPTY/FILLED for O(1) segment tests (reuse LS arrays
  // through a local recompute; they are small).
  const emp = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) emp[i + 1] = emp[i] + (cells[i] === EMPTY ? 1 : 0);
  const noEmpty = (a, b) => emp[b] === emp[a];
  for (let j = 0; j <= k; j++) {
    fwd[j * W] = NEG;
    for (let i = 1; i <= n; i++) fwd[j * W + i] = NEG;
  }
  for (let j = 0; j <= k; j++) for (let i = 0; i <= n + 1; i++) bwd[j * BW + i] = NEG;
  fwd[0] = 0;
  for (let i = 1; i <= n; i++) fwd[i] = cells[i - 1] !== FILLED ? fwd[i - 1] : NEG;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W;
    for (let i = 1; i <= n; i++) {
      let v = NEG;
      if (cells[i - 1] !== FILLED) v = fwd[base + i - 1];
      const s = i - len;
      if (s >= 0 && noEmpty(s, i)) {
        let baseVal = NEG;
        if (j === 1) baseVal = fwd[s];
        else if (s >= 1 && cells[s - 1] !== FILLED) baseVal = fwd[(j - 1) * W + s - 1];
        if (baseVal !== NEG) v = lse(v, baseVal + (P[i] - P[s]));
      }
      fwd[base + i] = v;
    }
  }
  const logZ = fwd[k * W + n];
  if (logZ === NEG) return null;
  bwd[k * BW + n] = 0;
  for (let i = n - 1; i >= 0; i--) bwd[k * BW + i] = cells[i] !== FILLED ? bwd[k * BW + i + 1] : NEG;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = n - 1; i >= 0; i--) {
      let v = NEG;
      if (cells[i] !== FILLED) v = bwd[j * BW + i + 1];
      const e = i + len;
      if (e <= n && noEmpty(i, e)) {
        let baseVal = NEG;
        if (j === k - 1) baseVal = bwd[k * BW + e];
        else if (e < n && cells[e] !== FILLED) baseVal = bwd[(j + 1) * BW + e + 1];
        if (baseVal !== NEG) v = lse(v, baseVal + (P[e] - P[i]));
      }
      bwd[j * BW + i] = v;
    }
  }
  for (let c = 0; c < n; c++) { logP1[c] = NEG; logP0[c] = NEG; }
  // P(cell c empty): sum over j of fwd[j][c] + bwd[j][c+1].
  for (let c = 0; c < n; c++) {
    let v = NEG;
    for (let j = 0; j <= k; j++) {
      const a = fwd[j * W + c];
      const b = bwd[j * BW + c + 1];
      if (a !== NEG && b !== NEG) v = lse(v, a + b);
    }
    logP0[c] = v;
  }
  // P(cell c filled): sum over block placements covering c.
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= n; s++) {
      if (!noEmpty(s, s + len)) continue;
      let left = NEG;
      if (j === 0) left = fwd[s];
      else if (s >= 1 && cells[s - 1] !== FILLED) left = fwd[j * W + s - 1];
      if (left === NEG) continue;
      const e = s + len;
      let right = NEG;
      if (j === k - 1) right = bwd[k * BW + e];
      else if (e < n && cells[e] !== FILLED) right = bwd[(j + 1) * BW + e + 1];
      if (right === NEG) continue;
      const v = left + (P[e] - P[s]) + right;
      for (let c = s; c < e; c++) logP1[c] = lse(logP1[c], v);
    }
  }
  for (let c = 0; c < n; c++) {
    if (cells[c] === FILLED) { mu[c] = 30; continue; }
    if (cells[c] === EMPTY) { mu[c] = -30; continue; }
    let m;
    if (logP1[c] === NEG) m = -30;
    else if (logP0[c] === NEG) m = 30;
    else m = (logP1[c] - logP0[c]) - lambda[c];
    mu[c] = m > 30 ? 30 : m < -30 ? -30 : m;
  }
  return mu.slice(0, n);
}

// ------------------------------------------------------------------ solver
class Solver {
  constructor(puzzle, deadlineMs) {
    this.p = puzzle;
    this.W = puzzle.width;
    this.H = puzzle.height;
    this.grid = new Int8Array(this.W * this.H);
    this.deadline = deadlineMs;
    this.nodes = 0;
    this.timedOut = false;
    this.rowBuf = new Int8Array(this.W);
    this.colBuf = new Int8Array(this.H);
    // BP messages: log-odds from row factors / column factors to each cell.
    this.rowMsg = new Float64Array(this.W * this.H);
    this.colMsg = new Float64Array(this.W * this.H);
    this.bpDone = false;
    // Decimation attempt state.
    this.nodeBudget = Infinity;
    this.attemptOver = false;
  }

  // A fully known line must still match its clue: check it in O(n) (the
  // DP is skipped for such lines, so without this a wrong full line would
  // pass as 'stuck' and the search would waste the whole subtree under it).
  lineMatches(cells, clue) {
    let bi = 0;
    let run = 0;
    for (let i = 0; i <= cells.length; i++) {
      const filled = i < cells.length && cells[i] === FILLED;
      if (filled) run++;
      else if (run > 0) {
        if (bi >= clue.length || clue[bi] !== run) return false;
        bi++;
        run = 0;
      }
    }
    return bi === clue.length;
  }

  // Propagate forced cells to a fixed point. dirtyRows/dirtyCols are
  // Uint8Array flags; returns 'solved' | 'stuck' | 'contradiction'.
  propagate(grid, dirtyRows, dirtyCols) {
    const { width: W, height: H, rows, cols } = this.p;
    for (let more = true; more;) {
      more = false;
      for (let y = 0; y < H; y++) {
        if (!dirtyRows[y]) continue;
        dirtyRows[y] = 0;
        let unk = 0;
        for (let x = 0; x < W; x++) {
          this.rowBuf[x] = grid[y * W + x];
          if (this.rowBuf[x] === UNKNOWN) unk++;
        }
        if (unk === 0) {
          if (!this.lineMatches(this.rowBuf, rows[y])) return 'contradiction';
          continue;
        }
        const a = analyseLine(this.rowBuf, rows[y]);
        if (!a.ok) return 'contradiction';
        for (let x = 0; x < W; x++) {
          if (a.forced[x] !== UNKNOWN && a.forced[x] !== this.rowBuf[x]) {
            grid[y * W + x] = a.forced[x];
            dirtyCols[x] = 1;
            more = true;
          }
        }
      }
      for (let x = 0; x < W; x++) {
        if (!dirtyCols[x]) continue;
        dirtyCols[x] = 0;
        let unk = 0;
        for (let y = 0; y < H; y++) {
          this.colBuf[y] = grid[y * W + x];
          if (this.colBuf[y] === UNKNOWN) unk++;
        }
        if (unk === 0) {
          if (!this.lineMatches(this.colBuf, cols[x])) return 'contradiction';
          continue;
        }
        const a = analyseLine(this.colBuf, cols[x]);
        if (!a.ok) return 'contradiction';
        for (let y = 0; y < H; y++) {
          if (a.forced[y] !== UNKNOWN && a.forced[y] !== this.colBuf[y]) {
            grid[y * W + x] = a.forced[y];
            dirtyRows[y] = 1;
            more = true;
          }
        }
      }
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
    return verify(this.p, grid) ? 'solved' : 'contradiction';
  }

  freshDirty() {
    return {
      r: new Uint8Array(this.H).fill(1),
      c: new Uint8Array(this.W).fill(1),
    };
  }

  readLine(grid, isRow, li) {
    const { width: W, height: H } = this.p;
    const len = isRow ? W : H;
    const line = new Int8Array(len);
    for (let i = 0; i < len; i++) line[i] = isRow ? grid[li * W + i] : grid[i * W + li];
    return line;
  }

  writeLine(grid, isRow, li, pl) {
    const { width: W } = this.p;
    for (let i = 0; i < pl.length; i++) {
      if (isRow) grid[li * W + i] = pl[i];
      else grid[i * W + li] = pl[i];
    }
  }

  // Line-placement probing: lines with 2..32 placements are tried one by
  // one; placements that contradict are dropped, cells all survivors agree
  // on are fixed. Returns 'solved' | 'stuck' | 'contradiction'.
  probePlacements(grid) {
    const { width: W, height: H, rows, cols } = this.p;
    for (let round = 0; round < 6; round++) {
      let changed = false;
      for (let pass = 0; pass < 2; pass++) {
        const isRow = pass === 0;
        const count = isRow ? H : W;
        const clues = isRow ? rows : cols;
        for (let li = 0; li < count; li++) {
          if (this.timedOut || Date.now() > this.deadline) { this.timedOut = true; return 'stuck'; }
          const line = this.readLine(grid, isRow, li);
          let unk = 0;
          for (let i = 0; i < line.length; i++) if (line[i] === UNKNOWN) unk++;
          if (unk === 0) continue;
          const a = analyseLine(line, clues[li]);
          if (!a.ok) return 'contradiction';
          if (a.count < 2 || a.count > 32) continue;
          const placements = enumerateLine(line, clues[li]);
          if (placements.length < 2) continue;
          const agree = new Int8Array(line.length).fill(-1);
          let survivors = 0;
          for (const pl of placements) {
            const g = grid.slice();
            this.writeLine(g, isRow, li, pl);
            const d = this.freshDirty();
            const st = this.propagate(g, d.r, d.c);
            if (st === 'solved') { grid.set(g); return 'solved'; }
            if (st === 'contradiction') continue;
            survivors++;
            for (let i = 0; i < line.length; i++) {
              if (agree[i] === -1) agree[i] = pl[i];
              else if (agree[i] !== pl[i]) agree[i] = UNKNOWN;
            }
          }
          if (survivors === 0) return 'contradiction';
          for (let i = 0; i < line.length; i++) {
            if (agree[i] !== UNKNOWN && agree[i] !== -1 && line[i] === UNKNOWN) {
              if (isRow) grid[li * W + i] = agree[i];
              else grid[i * W + li] = agree[i];
              changed = true;
            }
          }
          if (changed) {
            const d = this.freshDirty();
            const st = this.propagate(grid, d.r, d.c);
            if (st !== 'stuck') return st;
          }
        }
      }
      if (!changed) break;
    }
    const d = this.freshDirty();
    return this.propagate(grid, d.r, d.c);
  }

  // Run belief propagation on the current grid (warm-started from the
  // stored messages). Returns false only if some line has no placement.
  runBP(grid, maxIters, tol = 0.03) {
    const { width: W, height: H, rows, cols } = this.p;
    const lambdaR = new Float64Array(W);
    const lambdaC = new Float64Array(H);
    for (let iter = 0; iter < maxIters; iter++) {
      let maxChange = 0;
      for (let y = 0; y < H; y++) {
        const line = this.readLine(grid, true, y);
        let unk = 0;
        for (let i = 0; i < line.length; i++) if (line[i] === UNKNOWN) unk++;
        if (unk === 0) continue; // fully known: no unknown cell to inform
        for (let x = 0; x < W; x++) lambdaR[x] = this.colMsg[y * W + x];
        const mu = lineBP(line, rows[y], lambdaR);
        if (!mu) return false;
        for (let x = 0; x < W; x++) {
          const old = this.rowMsg[y * W + x];
          const nv = old + 0.5 * (mu[x] - old);
          const ch = Math.abs(nv - old);
          if (ch > maxChange) maxChange = ch;
          this.rowMsg[y * W + x] = nv;
        }
      }
      for (let x = 0; x < W; x++) {
        const line = this.readLine(grid, false, x);
        let unk = 0;
        for (let i = 0; i < line.length; i++) if (line[i] === UNKNOWN) unk++;
        if (unk === 0) continue;
        for (let y = 0; y < H; y++) lambdaC[y] = this.rowMsg[y * W + x];
        const mu = lineBP(line, cols[x], lambdaC);
        if (!mu) return false;
        for (let y = 0; y < H; y++) {
          const old = this.colMsg[y * W + x];
          const nv = old + 0.5 * (mu[y] - old);
          const ch = Math.abs(nv - old);
          if (ch > maxChange) maxChange = ch;
          this.colMsg[y * W + x] = nv;
        }
      }
      if (maxChange < tol) break;
      if (Date.now() > this.deadline) { this.timedOut = true; break; }
    }
    this.bpDone = true;
    return true;
  }

  // Belief log-odds per cell (row message + column message).
  belief(i) {
    return this.rowMsg[i] + this.colMsg[i];
  }

  // Depth-first search, branching on the unknown cell whose BP belief is
  // most certain, trying its likelier value first. The BP beliefs come
  // from a single run at the root (see runBP below); they are NOT refreshed
  // mid-search, because on loopy puzzles the messages oscillate and
  // refreshed beliefs mislead the branching badly (measured: refreshing
  // every 128 nodes turned i008 from a 1,637-node solve into 514,423).
  // Propagation after every guess does the real work deeper in the tree.
  // `changed` is the index of the cell this node just set (-1 at the root):
  // only its row and column can gain new forced cells, so propagation
  // starts dirty there instead of re-analysing the whole grid.
  // The search is bounded by a fixed node budget (deterministic); the
  // wall-clock deadline is only an emergency valve.
  dfs(grid, changed = -1) {
    if (this.timedOut || this.attemptOver) return null;
    this.nodes++;
    if (this.nodes > this.nodeBudget) { this.attemptOver = true; return null; }
    if ((this.nodes & 31) === 0 && Date.now() > this.deadline) {
      this.timedOut = true;
      return null;
    }
    let dirtyR;
    let dirtyC;
    if (changed < 0) {
      dirtyR = new Uint8Array(this.H).fill(1);
      dirtyC = new Uint8Array(this.W).fill(1);
    } else {
      dirtyR = new Uint8Array(this.H);
      dirtyC = new Uint8Array(this.W);
      dirtyR[(changed / this.W) | 0] = 1;
      dirtyC[changed % this.W] = 1;
    }
    const st = this.propagate(grid, dirtyR, dirtyC);
    if (st === 'solved') return grid;
    if (st === 'contradiction') return null;
    if (!this.bpDone) {
      if (!this.runBP(grid, 30)) return null;
      if (this.timedOut) return null;
    }
    // Most certain unknown cell (largest |belief|); deterministic tie-break
    // by lowest index.
    let best = -1;
    let bestAbs = -1;
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] !== UNKNOWN) continue;
      const a = Math.abs(this.belief(i));
      if (a > bestAbs) { bestAbs = a; best = i; }
    }
    if (best < 0) return null;
    const b = this.belief(best);
    const first = b >= 0 ? FILLED : EMPTY;
    const second = b >= 0 ? EMPTY : FILLED;
    for (const v of [first, second]) {
      const g = grid.slice();
      g[best] = v;
      const r = this.dfs(g, best);
      if (r) return r;
      if (this.timedOut || this.attemptOver) return null;
    }
    return null;
  }

  solve() {
    const d = this.freshDirty();
    const st = this.propagate(this.grid, d.r, d.c);
    if (st === 'solved') return { grid: this.grid, solved: true };
    if (st === 'contradiction') return { grid: this.grid, solved: false };
    const pst = this.probePlacements(this.grid);
    if (pst === 'solved') return { grid: this.grid, solved: true };
    if (pst === 'contradiction') return { grid: this.grid, solved: false };
    // One complete belief-guided DFS from the undecimated grid. The node
    // budget is fixed and deterministic (the practice set's hardest puzzle
    // needs 1,637 nodes; 20,000 is 12x headroom for the fresh final set),
    // so the outcome does not depend on wall-clock time or on how long
    // earlier puzzles took. The deadline is only an emergency valve.
    this.rowMsg.fill(0);
    this.colMsg.fill(0);
    this.bpDone = false;
    this.nodes = 0;
    this.nodeBudget = 20000;
    this.attemptOver = false;
    const found = this.dfs(this.grid.slice());
    if (found) return { grid: found, solved: true };
    return { grid: this.grid, solved: false };
  }
}

// ---------------------------------------------------------------------- main
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const START = Date.now();
const TOTAL_BUDGET_MS = 54000; // 60 s wall clock; keep 6 s of margin
const GLOBAL_DEADLINE = START + TOTAL_BUDGET_MS;

const ids = readdirSync(I).sort();
const puzzles = ids.map((id) => {
  const puzzle = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  return { id, puzzle, area: puzzle.width * puzzle.height };
});
// Smallest first so the cheap puzzles are banked and the big ones get the
// time that is left.
puzzles.sort((a, b) => a.area - b.area || (a.id < b.id ? -1 : 1));

for (let n = 0; n < puzzles.length; n++) {
  const { id, puzzle } = puzzles[n];
  // One shared emergency deadline for every puzzle. There is NO per-puzzle
  // time slicing: each puzzle's search is bounded by a fixed node budget,
  // so its outcome cannot depend on how long earlier puzzles took (that
  // was the bug that made i010's output differ between runs). The 54 s
  // deadline is only a valve for a pathologically slow machine.
  const solver = new Solver(puzzle, GLOBAL_DEADLINE);
  const { grid } = solver.solve();
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
}
