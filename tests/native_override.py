"""MARBLE_NATIVE=<path to _native*.so>: the extension of another build (the `faults` or `asan` tree;
tools/fault_check.sh) instead of the installed one. Imported first by conftest and by the modules a process pool's
workers import (corpus_compile), which run no conftest: a worker would otherwise test the installed extension while its
parent tests the one named. Every process a test starts runs the same tree: its tools (TREE), and `python -m
marble_quantum` as FRONT_END, which loads this extension first."""
import importlib.util
import os
import sys
from pathlib import Path

_path = os.environ.get('MARBLE_NATIVE')
if _path:  # made absolute, here and for every process this one starts, whatever its directory (the tutorials' copy)
    _path = os.environ['MARBLE_NATIVE'] = str(Path(_path).resolve())
if _path and getattr(sys.modules.get('marble_quantum._native'), '__file__', None) != _path:
    import marble_quantum as marble

    _spec = importlib.util.spec_from_file_location('marble_quantum._native', _path)
    _module = importlib.util.module_from_spec(_spec)
    sys.modules['marble_quantum._native'] = _module
    _spec.loader.exec_module(_module)
    marble._native = _module

_ROOT = Path(__file__).resolve().parent.parent
# The build tree under test: MARBLE_NATIVE's (its extension in <tree>/bindings), else the dev build.
TREE = Path(_path).resolve().parent.parent if _path else _ROOT / 'build' / 'dev'
# The compiler's driver, as tools/check.sh and tools/fault_check.sh name it; else the tree's.
MARBLE_OPT = Path(os.environ.get('MARBLE_OPT', TREE / 'compiler' / 'marble-opt'))
MARBLEC = TREE / 'compiler' / 'marblec'
# `python -m marble_quantum`, with this module loaded first (run it with FRONT_END_ENV)
FRONT_END = [sys.executable, '-c',
             'import native_override, runpy; runpy.run_module("marble_quantum", run_name="__main__", alter_sys=True)']
FRONT_END_ENV = {**os.environ,
                 'PYTHONPATH': os.pathsep.join(p for p in (str(_ROOT / 'tests'), os.environ.get('PYTHONPATH')) if p)}
