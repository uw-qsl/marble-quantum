"""The default-budget ledger records exact cut counts for each request."""
import copy
import json
import sys

import compare_builds_judge as judge
import pytest
import sweep_2e100 as sweep
import sweep_one


@pytest.fixture
def ledger(tmp_path, monkeypatch):
    path = tmp_path / "cuts.tsv"
    path.write_text("suite\tprogram\tmode\tsize\tconsts\tstage\tsetting\towner\tcount\n")
    if hasattr(judge, "report_work_cuts"):
        monkeypatch.setattr(judge.report_work_cuts, "LEDGER", path)
    return path


def record(warnings=()):
    return {"program": "a matrix", "size": {"N": "8"}, "outcome": "compiled",
            "report": {"targets": [{"N": "8"}], "frontier": [], "warnings": list(warnings)}}


@pytest.mark.parametrize("code, message, stage, setting", [
    ("certificate", "The σ₁ certificate was cut short. Raise certificate_steps_per_size with --budget "
     "certificate_steps_per_size=VALUE.", "certification", "certificate_steps_per_size"),
    ("selection", "1 attempts stopped (the first: Raise attempt_steps with --budget attempt_steps=VALUE.)",
     "selection", "attempt_steps"),
    ("selection", "The candidates passed the limit candidates_per_class (64) and were thinned.",
     "selection", "candidates_per_class"),
    ("selection", "1 exact decisions passed their limit before selection, in normalization and exploration "
     "and were left undecided: some candidates may be missing", "normalization", "unresolved decision"),
])
def test_record_gate_detects_new_and_stale_cuts_even_in_a_self_comparison(ledger, code, message, stage, setting):
    warning = {"code": code, "message": message}
    cut = {"set": "quick", "records": [record([warning])]}
    clean = {"set": "quick", "records": [record()]}
    assert judge.status(judge.judge(cut, cut)) == 1
    with ledger.open("a") as out:
        out.write(f"quick\ta matrix\t\t{{\"N\":\"8\"}}\t{{}}\t{stage}\t{setting}\t{stage}\t1\n")
    entries = judge.judge(cut, cut)
    assert judge.status(entries) == 0
    assert any(e.verdict == "explained" and setting in e.field for e in entries)
    assert judge.status(judge.judge(clean, clean)) == 1
    doubled = copy.deepcopy(cut)
    doubled["records"][0]["report"]["warnings"].append(warning)
    assert judge.status(judge.judge(cut, doubled)) == 1


def test_partial_record_ignores_unrequested_programs(ledger):
    with ledger.open("a") as out:
        out.write("quick\tother matrix\t\t{}\t{}\tselection\tattempt_steps\tselection\t1\n")
    partial = {"set": "quick", "only": "a matrix", "records": [record()]}
    assert judge.status(judge.judge(partial, partial)) == 0
    full = {"set": "quick", "records": [record()]}
    assert judge.status(judge.judge(full, full)) == 1


def test_sweep_gate_checks_every_rung_and_rejects_stale_rows(ledger, tmp_path, monkeypatch):
    warning = {"code": "certificate", "message": "The σ₁ certificate was cut short. This input needs a number_bits "
               "setting of at least 2048, beyond the maximum setting of 1024."}
    report = {"work": {}, "frontier": [], "refusals": [], "warnings": [warning]}
    monkeypatch.setattr(sweep_one.compiler, "compile", lambda *args: (json.dumps(report), [], [], False))
    cut, _ = sweep_one.rung("matrix", 8, {"N": 256}, {}, False, False)
    report["warnings"].clear()
    clean, _ = sweep_one.rung("matrix", 100, {"N": 2**100}, {}, False, False)
    rec = {"program": "corpus:a", "mode": "sweep", "rungs": [cut, clean], "criteria": {"compiles": "ok"}}
    monkeypatch.setattr(sweep, "jobs", lambda: [["corpus", "a", "sweep"]])
    monkeypatch.setattr(sweep, "one", lambda job, env: rec)
    monkeypatch.setattr(sweep, "load_expected", lambda: {})
    monkeypatch.setattr(sys, "argv", ["sweep_2e100.py", "--out", str(tmp_path / "sweep"), "--jobs", "1"])
    assert sweep.main() == 1
    with ledger.open("a") as out:
        out.write("sweep\tcorpus:a\tsweep\t{\"N\":\"256\"}\t{}\tcertification\tnumber_bits\tcertification\t1\n")
    assert sweep.main() == 0
    rec["rungs"] = [clean]
    assert sweep.main() == 1


def test_construction_restrictions_do_not_stop_the_selection_gate(ledger):
    run = {"set": "quick", "records": [record()]}
    run["records"][0]["report"]["selectionNotFinished"] = [
        {"attempt": "dense", "reason": "construction_plan_size"}
    ]
    assert judge.status(judge.judge(run, run)) == 0
