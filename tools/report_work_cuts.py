"""The known default-budget cuts, keyed by request, stage and setting.

To inventory cuts from fresh records:
    python tools/report_work_cuts.py quick.json paper.json carleman.json sweep.json
Review each difference before updating tests/ledger/default_work_cuts.tsv.
"""
from __future__ import annotations

import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import NamedTuple

LEDGER = Path(__file__).resolve().parent.parent / "tests" / "ledger" / "default_work_cuts.tsv"
STAGES = {"certificate": "certification", "selection": "selection", "normalization": "normalization"}
SETTING = re.compile(
    r"--budget ([a-z][a-z_0-9]*)=|needs a ([a-z][a-z_0-9]*) setting|"
    r"reached its ([a-z][a-z_0-9]*) limit|passed the limit ([a-z][a-z_0-9]*) \(|"
    r"\[resource: ([a-z][a-z_0-9]*):"
)


class Cut(NamedTuple):
    suite: str
    program: str
    mode: str
    size: str
    consts: str
    stage: str
    setting: str

    def label(self) -> str:
        return f"{self.program} {self.mode} at {self.size} with {self.consts}, {self.stage}, {self.setting}"


def default_work_cuts(report: dict) -> list[dict]:
    return [warning for warning in report.get("warnings", []) if warning.get("code") in STAGES]


def _mapping(values: dict) -> str:
    return json.dumps({key: str(value) for key, value in values.items()}, sort_keys=True, separators=(",", ":"))


def _counts(suite: str, request: dict, size: dict, warnings: list[dict]) -> Counter[Cut]:
    counts = Counter()
    for warning in warnings:
        message = warning["message"]
        stage = STAGES[warning["code"]]
        if "before selection, in normalization and exploration" in message:
            stage = "normalization"
        match = SETTING.search(message)
        setting = next(value for value in match.groups() if value) if match else "unresolved decision"
        cut = Cut(suite, request["program"], request.get("mode", ""), _mapping(size),
                  _mapping(request.get("consts") or {}), stage, setting)
        count = re.match(r"(\d+) (?:attempts stopped|exact decisions passed their limit)", message)
        counts[cut] += int(count[1]) if count else 1
    return counts


def record_suite(run: dict) -> str:
    return Path(run.get("set", "")).stem.removesuffix("-set")


def record_counts(run: dict) -> Counter[Cut]:
    counts = Counter()
    suite = record_suite(run)
    for request in run["records"]:
        report = request.get("report") or {}
        counts.update(_counts(suite, request, request["size"], default_work_cuts(report)))
    return counts


def sweep_counts(results: list[dict]) -> Counter[Cut]:
    counts = Counter()
    for request in results:
        for rung in request["rungs"]:
            counts.update(_counts("sweep", request, rung["size"], rung.get("workCuts", [])))
    return counts


def expected_counts(suite: str, *, only: str = "", programs: set[tuple[str, str]] | None = None) -> Counter[Cut]:
    with LEDGER.open(encoding="utf-8", newline="") as source:
        rows = csv.DictReader(source, delimiter="\t", quoting=csv.QUOTE_NONE, quotechar=None)
        counts = Counter()
        for row in rows:
            cut = Cut(*(row[field] for field in Cut._fields))
            count = int(row["count"])
            if cut in counts or row["owner"] != cut.stage or cut.stage not in STAGES.values() or count <= 0:
                raise ValueError(f"{LEDGER}: invalid or duplicate cut row {row}")
            counts[cut] = count
    return Counter({cut: count for cut, count in counts.items()
                    if cut.suite == suite and only in cut.program
                    and (programs is None or (cut.program, cut.mode) in programs)})


def differences(expected: Counter[Cut], actual: Counter[Cut]) -> list[str]:
    return [f"{cut.label()}: expected {expected[cut]}, observed {actual[cut]}"
            for cut in sorted(expected.keys() | actual.keys()) if expected[cut] != actual[cut]]


def main(paths: list[str]) -> None:
    counts = Counter()
    for path in paths:
        run = json.loads(Path(path).read_text(encoding="utf-8"))
        counts.update(record_counts(run) if "records" in run else sweep_counts(run["programs"]))
    # JSON mappings contain quotes. TSV fields need quoting only where TSV delimiters occur.
    out = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n", quoting=csv.QUOTE_NONE, quotechar=None)
    out.writerow((*Cut._fields, "owner", "count"))
    out.writerows((*cut, cut.stage, counts[cut]) for cut in sorted(counts))


if __name__ == "__main__":
    main(sys.argv[1:])
