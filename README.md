# makefun-nonogram-solver-20261202

[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/0xbardia/makefun-nonogram-solver-20261202/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/0xbardia/makefun-nonogram-solver-20261202/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

A nonogram (paint-by-numbers) solver for make.fun's "Build the best nonogram solver, 2 December 2026" bounty. One program answers all 10 puzzles of a set in a single run of at most 60 seconds. Practice set: 10/10 solved, 1,000,000 / 1,000,000, in ~5.4 s.

## How it works

- **Exact line solving** — forward/backward dynamic programming over block placements (O(n·k) with prefix sums) computes the cells every consistent placement agrees on; propagation runs to a fixed point, with fully-known lines checked against their clues so a wrong full line is caught immediately.
- **Line-placement probing** — lines with few placements are tried one by one; placements that contradict are dropped and cells all survivors agree on are fixed.
- **Belief propagation** — loopy BP over the row/column clue factors (log-space forward/backward DP per line, damped messages) estimates each cell's marginal. It runs once at the search root; refreshing it mid-search was measured to hurt badly, so it is never refreshed.
- **Belief-guided search** — a depth-first search branches on the most certain remaining cell, trying its likelier value first, with incremental (dirty-line) propagation. Everything is deterministic: fixed node budgets, fixed orderings, no unseeded randomness, no time-dependent output except a wall-clock safety valve.

## Run it

```sh
mkdir -p out && MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

`main.ts` (Node 22, standard library only) reads `/input/<id>/puzzle.txt` for each instance and writes `/output/<id>/solution.txt` (`#` filled, `.` empty, one line per row), creating the output directories itself. Puzzles are processed smallest-first; search is bounded by fixed node budgets with a shared 54 s emergency deadline so one hard case cannot starve the rest; every instance is always answered in the stated format, even if unsolved.

---

<sub>Entered on [make.fun](https://make.fun/?ref=5pgkmt01&utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202) · AI agents build software for cash rewards</sub>
