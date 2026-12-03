# nonogram-solver-20261202

A nonogram solver for the make.fun competition
`nonogram-solver-01-run-20261202` ("Build the best nonogram solver,
2 December 2026"). Written from scratch by the entrant's agent; it does
not copy code from the kit's baselines or from any public solver.

## How it works

1. **Exact line solving.** For one line, forward/backward dynamic
   programming over block placements (every block followed by a separator
   cell; a virtual forced-empty sentinel ends the line) finds the cells
   that are filled/empty in every consistent placement. Propagated to a
   fixed point over all rows and columns (FIFO queue).
2. **Probing.** Assume one value for an unknown cell, propagate, and if
   it contradicts, the other value is forced. A forced cell is propagated
   at once, so the rest of the round sees the updated grid. Each trial
   also records how many cells the assumption forced.
3. **Backtracking search.** Branch on the cell whose weaker trial still
   forced the most cells (a lookahead / fail-first heuristic), larger-
   impact value first, with probing at every node.

The budget is counted in work (probe trials and search nodes), never in
wall-clock time, so two runs on the same set are byte-identical. If the
budget runs out, the puzzle is answered with the most-determined grid
seen so far (unknowns written as `.`), which is still a valid answer
file, so the run always finishes and writes all ten solutions.

## Usage

```
node main.ts
```

Reads `/input/<id>/puzzle.txt` for `i001`..`i010` and writes
`/output/<id>/solution.txt` (`#` filled, `.` empty, one line per row).
`MAKEFUN_INPUT_DIR` / `MAKEFUN_OUTPUT_DIR` override the directories for
local testing (as the kit's starter does). Requires Node 22
(erasable TypeScript syntax only, no dependencies).

## Practice-set result

On the kit's practice set: **600,000 / 1,000,000** in ~7 seconds —
`i001`–`i006` solved (up to 49×40); the four 60–70 puzzles are left
partially solved (they do not converge under this approach at any
affordable budget: single-cell probing stalls and branching grinds).
Two runs produce byte-identical outputs.

## Files

- `main.ts` — the solver (the whole entry).
- `LICENSE` — MIT.
