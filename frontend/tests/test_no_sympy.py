"""sympy is on no path of the front end (marble_math replaces every use of sympy and numpy on the
semantic path; they stay in tests as oracles). Four checks: no module of the front end imports it; it is in no runtime
dependency list; the command line (check, core, ranges, eval, compile --no-lower) runs over the corpus in a process where
sympy is importable and never imported; and in one where importing it raises."""
import ast
import json
import re
import subprocess
import sys
import tomllib
from pathlib import Path

from corpus_matrices import CASES
from helpers import corpus_path

ROOT = Path(__file__).resolve().parent.parent.parent
FRONT_END = ROOT / 'frontend' / 'marble_quantum'
HUBBARD = ROOT / 'eval' / 'programs' / 'hubbard_torus_majorana.mb'


def test_no_module_of_the_front_end_imports_sympy():
    offenders = []
    for path in sorted(FRONT_END.rglob('*.py')):
        for node in ast.walk(ast.parse(path.read_text())):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else \
                [node.module or ''] if isinstance(node, ast.ImportFrom) else []
            if any(n == 'sympy' or n.startswith('sympy.') for n in names):
                offenders.append(f'{path.relative_to(ROOT)}:{node.lineno}')
        text = path.read_text()  # nor by name, as importlib.import_module('sympy') would
        if re.search(r'''(?:import_module|__import__)\(\s*['"]sympy''', text):
            offenders.append(str(path.relative_to(ROOT)))
    assert not offenders, offenders


def test_sympy_is_in_no_runtime_dependency_list():
    project = tomllib.loads((ROOT / 'pyproject.toml').read_text())
    assert not [d for d in project['project']['dependencies'] if d.lower().startswith('sympy')]
    assert not [d for extra in project['project'].get('optional-dependencies', {}).values() for d in extra
                if d.lower().startswith('sympy')]
    assert 'sympy' not in (ROOT / 'frontend' / 'requirements.txt').read_text().lower()
    assert any(d.lower().startswith('sympy') for d in project['dependency-groups']['test'])  # it is a test tool


# `mode` 'raises': importing sympy raises ImportError from the start. 'absent': it can be imported, and after every job
# it has not been (a dynamic import, or one behind `except ImportError`, would show).
IN_A_PROCESS = r'''
import json, sys
mode = sys.argv[1]
if mode == 'raises':
    sys.modules['sympy'] = None
from marble_quantum.cli import main
failures = []
for argv in json.loads(sys.argv[2]):
    try:
        main(argv)
    except SystemExit:
        pass
    except ImportError as e:
        failures.append([argv, repr(e)])
    except Exception:
        pass                          # a program that does not check is not this test's business
    if mode == 'absent' and 'sympy' in sys.modules:
        failures.append([argv, 'sympy was imported'])
        del sys.modules['sympy']
print(json.dumps(failures))
'''


def run(mode: str, jobs: list) -> list:
    done = subprocess.run([sys.executable, '-c', IN_A_PROCESS, mode, json.dumps(jobs)], capture_output=True, text=True,
                          timeout=1200)
    assert done.returncode == 0, done.stderr[-2000:]
    return json.loads(done.stdout.strip().splitlines()[-1])


def corpus() -> list:
    return sorted(str(p) for p in [*(ROOT / 'tests' / 'programs').rglob('*.mb'), *(ROOT / 'eval' / 'programs').glob('*.mb')])


def jobs() -> list:
    programs = corpus()
    assert len(programs) > 400
    out = [[command, path] for path in programs for command in ('check', 'core')]
    out += [['ranges', path, '-e', '0'] for path in programs[:40]]
    for pid, params, consts in CASES[:60]:  # the denotation: numpy, the oracle of the semantics, never sympy
        out.append(['eval', str(corpus_path(pid)), *[a for k, v in params.items() for a in ('-p', f'{k}={v}')],
                    *[a for k, v in consts.items() for a in ('-c', f'{k}={v}')]])
    return out


def test_the_command_line_runs_the_corpus_without_importing_sympy():
    assert run('absent', jobs()) == []


def test_the_command_line_runs_the_corpus_where_importing_sympy_raises():
    assert run('raises', jobs()) == []


def test_compile_no_lower_runs_without_sympy_at_2_to_the_100(tmp_path):
    job = ['compile', str(HUBBARD), '-c', 't=1', '-c', 'u=4', '-p', f'L={2 ** 100}', '--no-lower', '-o', str(tmp_path)]
    assert run('raises', [job]) == [] and run('absent', [job]) == []
