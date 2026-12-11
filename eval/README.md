# The paper's evaluation

The programs the paper evaluates, what each is expected to give, and what MARBLE gave when the evaluation was last run.

| Here | What it is |
|---|---|
| `programs/` | the evaluation's programs, one `.mb` file each; each opens with where its matrix is printed |
| `python/` | the same programs written in Python, each held to its `.mb` file |
| `expected.json` | the evaluation's ledger: every run, its programs, their sizes and consts, and the targets |
| `oracles.py`, `sources/` | each program's reference matrix, written by hand from its source |
| `results/` | the recorded results: `record.json` is the evaluation's record, the other files are measurements |

To run the evaluation again, from the repository's root:

```
.venv/bin/python tools/eval_runs.py --jobs 4     # every run; writes eval/results/
.venv/bin/python tools/eval_runs.py --only R22   # one run
```

A run of one part writes `results/record.json` with that part alone; `git checkout eval/results` puts the recorded
one back.

Each program is compiled in a process of its own, and its circuits at the simulated sizes are checked against the
program's meaning and against its reference matrix. A run also writes `eval/results/tables.md`, the record rendered for
reading.

To check every program against its reference matrix alone, without compiling:

```
.venv/bin/python eval/check_eval.py frontend
```

The scripts that make the paper's table and figures from these results are on the branch `paper-repro`, with the
paper's two walkthrough programs.
