"""One job of tools/compare_builds.py through one build, in the process tools/compare_builds.py starts for it (under a
hang guard on each size): the program checked by the build's own front end, then compiled at each of its sizes alone,
through the build's own extension, and one JSON line printed per size as it ends.

A build is a front end (TREE/frontend) and an extension (a _native*.so): an older extension does not load under a
newer front end, so each build is run with its own. The extension is loaded as tests/native_override.py loads it, and
the front end is imported from TREE whatever this Python's editable install points at.

A size's record: outcome compiled, with the report (whole, but for each circuit's angles and exact expressions, kept
as their count and digest: the circuit's bytes are compared anyway), `failed` (the compile failed its obligations) and
each file's sha256; or outcome rejected (at the check), or stopped (by the compiler: tools/compare_builds.py tells a
refusal from a fault with this checkout's one predicate, marble.compiler_errors.is_compiler_fault, which an older front
end lacks), with the refusal's kind and the first line of its message. `seconds` is kept for the reader and never
compared. A crash, or the hang guard's kill (a size that prints nothing for too long), leaves its size unprinted: the
caller records it failed and runs the sizes after it in a new process."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import sys
import time
from pathlib import Path

# the end of a refusal's message (marble_math's Error.h, read by marble_quantum/compiler_errors.py): its kind
REFUSAL = re.compile(r' \[(out of a resource: [^:\]]+|undecided|outside a target)[:\]]')


def load_build(tree: str, native: str):
    """The build's front end and extension, as `marble` and `marble_quantum._native`."""
    sys.meta_path[:] = [f for f in sys.meta_path if not type(f).__name__.startswith('ScikitBuild')]
    sys.path.insert(0, str(Path(tree) / 'frontend'))
    import marble_quantum as marble
    spec = importlib.util.spec_from_file_location('marble_quantum._native', native)
    module = importlib.util.module_from_spec(spec)
    sys.modules['marble_quantum._native'] = module
    spec.loader.exec_module(module)
    marble._native = module
    return marble


def digest(value) -> dict:
    text = json.dumps(value, ensure_ascii=False, sort_keys=True)
    return {'count': len(value) if isinstance(value, list) else 1,
            'sha256': hashlib.sha256(text.encode()).hexdigest()}


def refusal(message: str) -> dict:
    first = message.strip().splitlines()[0] if message.strip() else ''
    found = REFUSAL.search(first)
    return {'kind': found.group(1) if found else 'other', 'message': first}


def describe(marble) -> dict:
    """The build's reduction rules, exploration rules and circuit constructions."""
    from marble_quantum._native import compiler
    try:
        from marble_quantum import trace
        constructions = sorted(trace.CONSTRUCTIONS)
    except (ImportError, AttributeError):
        constructions = []
    exploration_rule_names = getattr(compiler, 'exploration_rule_names', None)
    if exploration_rule_names is None:  # the two-build tool can load an older extension
        exploration_rule_names = compiler.move_names
    return {'rules': list(compiler.rules()), 'explorationRules': list(exploration_rule_names()),
            'constructions': constructions}


def checked(marble, job: dict):
    if job.get('source') is not None:
        return marble.check_source(job['source'])
    return marble.check_file(job['file'])


def compile_size(marble, prog, text: str, size: dict, job: dict) -> dict:
    from marble_quantum._native import compiler
    given = prog.given_values() if hasattr(prog, 'given_values') else {}
    at = {**given, **{p: int(v) for p, v in size.items()}}
    try:  # the domain, as `marble compile` checks it before it compiles
        dom = prog.domain()
        dom.check({p: at.get(p, dom.minima.get(p, 0)) for p in prog.parameters})
    except AttributeError:
        pass  # a front end without the domain's check: the compiler's own refusal stands
    except Exception as err:  # noqa: BLE001 - the front end's MarbleError, whatever its module
        return {'outcome': 'rejected', 'kind': getattr(err, 'code', 'other'), 'message': str(err).splitlines()[0]}
    targets = {p: [str(v)] for p, v in at.items()}
    try:
        report, files, _, failed = compiler.compile(text, targets, job.get('consts') or {}, False, False,
                                                    job.get('lower', True))
    except compiler.CompilerError as err:
        return {'outcome': 'stopped', **refusal(str(err))}  # the caller tells a fault from a refusal
    rep = json.loads(report)
    for c in rep.get('circuits') or []:
        for k in ('angles', 'expressions'):
            if isinstance(c.get(k), list):
                c[k] = digest(c[k])
    return {'outcome': 'compiled', 'failed': bool(failed), 'report': rep,
            'files': {name: hashlib.sha256(body.encode()).hexdigest() for name, body in files}}


def main() -> int:
    """argv: TREE NATIVE; the job as JSON on stdin (or `describe`: the build's lists)."""
    tree, native = sys.argv[1], sys.argv[2]
    marble = load_build(tree, native)
    if sys.argv[3:] == ['describe']:
        print(json.dumps(describe(marble)))
        return 0
    job = json.loads(sys.stdin.read())
    try:
        from marble_quantum.syntax import core_mlir
        prog = checked(marble, job)
        text = core_mlir.program(prog)
    except Exception as err:  # noqa: BLE001 - a rejection by the check, whatever its module calls it
        rejected = {'outcome': 'rejected', 'kind': getattr(err, 'code', type(err).__name__),
                    'message': str(err).splitlines()[0] if str(err) else type(err).__name__}
        for k in range(len(job['sizes'])):
            print(json.dumps({'index': k, **rejected}, ensure_ascii=False), flush=True)
        return 0
    for k, size in enumerate(job['sizes']):
        start = time.monotonic()
        out = compile_size(marble, prog, text, size, job)
        print(json.dumps({'index': k, **out, 'seconds': round(time.monotonic() - start, 3)}, ensure_ascii=False),
              flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
