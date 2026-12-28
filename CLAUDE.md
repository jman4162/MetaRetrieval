# MetaRetrieval

Effective ε and μ of a slab from S-parameters. Read `docs/theory.md` before changing the retrieval
and `docs/validation.md` for what is known about its accuracy.

## Commands

```bash
uv sync --group dev
uv run pytest -n 6                     # everything, about 20 s
uv run pytest -m "not consumers"       # without EdgeCEM and radiantarray
uv run ruff check . && uv run ruff format --check . && uv run mypy
uv run python benchmarks/branches.py 10400     # how often the branch is wrong, about a minute
uv run python benchmarks/validation.py         # rewrites docs/validation.md
uv run python examples/ptfe.py                 # rewrites the figures of the tutorial
```

`.venv` is a symlink to `~/.venvs/metaretrieval`: virtual environments break inside iCloud folders.

## Rules

- `exp(+jωt)`, SI, Im ε ≤ 0 and Im μ ≤ 0 for loss. Plots show ε″ = −Im ε.
- Never one silent answer: if the evidence does not single out a branch, `chosen` is None.
- Corrections of sign, planes and conjugation are reported, and applied only when asked for.
- An export refuses what its target cannot hold. An override is explicit and written to the file.
- Numbers in the docs come from a script or a named test. A missed bar stays in
  `docs/validation.md` as a miss; do not move the bar.
- `benchmarks/heldout.json` is the result of a blind test, run once at `6f18779`. Do not tune on that
  data and do not overwrite the file. A rerun goes to another file and says why.
- After a change to `branches.py`, run the benchmark on seeds that were not used to develop it.
- The repository is public. `local/`, `*.local.md` and paper PDFs stay out of git.

## Traps

- Shifted planes and layered cells give apparent gain on the true branch. Gain may keep a branch
  from passing, and must not rule it out.
- An EdgeFEM solve of the loop cell takes 7 GB. Two at a time is the limit on a 36 GB machine.
- openEMS puts a magnetic wall half a cell inside the last grid line, and `Run` changes the working
  directory.
