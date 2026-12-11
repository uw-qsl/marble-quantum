"""The fault switches (marble_quantum/faults.py). No fault may be on in a test run; tools/fault_check.py
runs the suite with each one on, leaving out test_no_fault_is_on."""
import os
import subprocess
import sys

from marble_quantum import faults
from helpers import ROOT


def test_no_fault_is_on():
    assert not faults.ACTIVE, f'MARBLE_FAULT is set: {sorted(faults.ACTIVE)}'


def test_an_unknown_fault_is_an_error_at_import():
    env = {**os.environ, 'MARBLE_FAULT': 'axis-as-written,no-such-fault'}
    res = subprocess.run([sys.executable, '-c', 'import sys; sys.path.insert(0, sys.argv[1]); import '
                                                'marble_quantum.faults',
                          str(ROOT)], env=env, capture_output=True)
    assert res.returncode != 0 and b'no-such-fault' in res.stderr


def test_a_known_fault_switches_on():
    env = {**os.environ, 'MARBLE_FAULT': 'axis-as-written'}
    res = subprocess.run([sys.executable, '-c', 'import sys; sys.path.insert(0, sys.argv[1]); from marble_quantum import faults; '
                          'print(faults.on("axis-as-written"), faults.on("refusal-no-kind"))', str(ROOT)], env=env,
                         capture_output=True)
    assert res.stdout.split() == [b'True', b'False']
