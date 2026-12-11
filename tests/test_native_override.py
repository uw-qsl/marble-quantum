"""MARBLE_NATIVE may name the extension under test by a path relative to where the run starts (tools/fault_check.sh
names build/faults/bindings/...). A process a test starts in another directory, as the tutorials test runs each
notebook in a copy of the folder, must load that same extension; before, the relative path named nothing there
("cannot open shared object file")."""
import os
import subprocess
import sys
from pathlib import Path

import marble_quantum as marble
import marble_quantum._native  # noqa: F401  (loads the extension that `marble._native` names below)

ROOT = Path(__file__).resolve().parent.parent

# The parent loads native_override where the run starts, then starts the child in another directory (argv[2]).
PARENT = ('import native_override, subprocess, sys; '
          'sys.exit(subprocess.run([sys.executable, "-c", sys.argv[1]], cwd=sys.argv[2]).returncode)')
CHILD = 'import native_override, marble_quantum as marble; print(marble._native.__file__)'


def test_a_process_started_elsewhere_loads_the_extension_a_relative_path_names(tmp_path):
    extension = Path(marble._native.__file__).resolve()
    environment = {**os.environ, 'MARBLE_NATIVE': os.path.relpath(extension, ROOT), 'PYTHONPATH': str(ROOT / 'tests')}
    result = subprocess.run([sys.executable, '-c', PARENT, CHILD, str(tmp_path)], cwd=ROOT, env=environment,
                            capture_output=True, text=True, timeout=300, check=False)
    assert result.returncode == 0, result.stderr
    assert Path(result.stdout.strip()).resolve() == extension
