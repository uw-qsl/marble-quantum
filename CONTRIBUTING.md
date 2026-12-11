# Contributing to MARBLE

Thank you for helping. This page says how a change reaches MARBLE: when to open an issue first, where to start, and
how a pull request is made, checked and merged.

## Open an issue first for bugs and larger changes

- **A bug**: open an issue with the smallest program that shows it (the `.mb` file or the Python), the command you
  ran, the MARBLE commit (`git rev-parse --short HEAD`), what MARBLE printed and what you expected. A wrong matrix, a
  circuit that is not its matrix, or a crash is the most important kind: say so in the title.
- **A larger feature or a change to how MARBLE works**: a change to the language, to the framework that reads rules
  and constructions, to selection or the certificates, or a new reduction rule. Open an issue describing the idea
  before writing the code, so that the design can be agreed first.
- A new exploration rule or a new construction that follows the guide, a fix to the documents, or a small bug fix
  with its test can go straight to a pull request.

## Start with the tutorials

`tutorials/EXTENDING.md` is the guide to extending MARBLE: a rewrite rule or a construction, each one C++ header. The
four walk-throughs in `tutorials/new_rules/` and `tutorials/new_constructions/` each take one addition from the idea
to the tests, with every file and every edit, and each ends with its pull request as it would be sent
(`PULL_REQUEST.md`). Read the guide, then the walk-through closest to what you want to add, and follow it.

A new rule is an exploration rule, which only adds equal forms beside the ones MARBLE has; whether it becomes a
reduction rule is decided with the maintainers. Every rule is proved sound in Lean before it is merged (`proofs/`).

## Make the change on a branch

Fork the repository, then work on a branch of your own cut from `main`:

```
git switch main && git pull
git switch -c your-change
```

Keep a pull request to one change. A bug fix comes with a test that fails before the fix and passes after it; a new
rule or construction comes with the tests its walk-through shows. Before you send it, run the checks and compare your
results with `main`'s (`tutorials/EXTENDING.md`, "What runs on your pull request"):

```
tools/check.sh --quick
.venv/bin/python tools/compare_builds.py compare quick --old-tree ../base -o build/compare
```

## Open a pull request against `main`

Push your branch and open a pull request against `main`. Say what the change does and why, link the issue it
answers, and list what you checked; the tutorials' `PULL_REQUEST.md` files show the shape. Every pull request runs
the quick check and compares its results with its base's on a set of programs; anything worse is listed for the
reviewer to look at, with what changed.

A maintainer reviews every pull request, and only the maintainers merge into `main`. Nobody pushes to `main`
directly. Expect questions and requested changes: they are part of the review, not a rejection.

## Licence

MARBLE is licensed under the Apache License, Version 2.0 (`LICENSE`). By contributing, you agree that your
contributions are licensed under the same terms.
