"""Cross-language tests.

MARBLE_NATIVE=<path to _native*.so> runs them against another build of the extension (the `faults` or `asan` tree)
instead of the installed one (native_override.py); tools/fault_check.sh uses it.

Hypothesis profiles: `check`, the default, runs each property on 2,000 examples, derandomized so
that a run is reproducible; `long` runs 20,000 random examples. MARBLE_HYPOTHESIS_PROFILE=long selects it.
"""
import os
import sys
from pathlib import Path

# The tests' own simulator multiplies small matrices: one thread for the linear-algebra library. Its pool of a thread
# per processor in every test process made a 10-second test take 200 on a 20-processor machine running the suite in
# parallel. Set before numpy loads; a caller's own setting is kept.
for _threads in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(_threads, '1')

from hypothesis import HealthCheck, settings

import native_override  # noqa: F401  (first: MARBLE_NATIVE)

# The suite imports helpers from the repository tools.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'tools'))

_slow = [HealthCheck.too_slow, HealthCheck.data_too_large, HealthCheck.filter_too_much]
settings.register_profile('check', max_examples=2000, derandomize=True, deadline=None, suppress_health_check=_slow,
                          database=None)
settings.register_profile('long', max_examples=20000, deadline=None, suppress_health_check=_slow, database=None)
settings.load_profile(os.environ.get('MARBLE_HYPOTHESIS_PROFILE', 'check'))


def pytest_terminal_summary(terminalreporter):
    terminalreporter.write_line(f'hypothesis: {settings().max_examples} examples per property '
                                f'(profile {os.environ.get("MARBLE_HYPOTHESIS_PROFILE", "check")})')
