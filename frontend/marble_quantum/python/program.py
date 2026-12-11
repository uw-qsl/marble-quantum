"""The decorated program: `prog.compile(...)`, `prog.matrix(...)`, and the result.

At decoration the function's source is read and its inputs, their kinds and defaults and its `require` statements are
checked (signature.py). At `compile` the body is translated as Python binds names when a function runs (translate.py),
then checked with each input as its kind: a Size as MARBLE's `param`, a Number as a `const`, and an Integer as the
difference of two fresh parameters (an integer of unknown sign). A shape that mentions an Integer or a Number is
refused, however it got there. Only then are the values given (inputs.py): an Integer's written where it is used, and a
Number's to the compiler as its const's value, which the compiler reads its obligations with (a case only the value
reaches is a warning) and keeps as data. The program is compiled once per position of the lists of sizes. `matrix`
reads the same program and decides its conventions as `compile` does (the same obligations, the same policy), then
gives the denotation with each Number as its const's exact value.
"""
from __future__ import annotations

import ast
import contextlib
import dataclasses
import functools
import inspect
import json
import re
import warnings
from pathlib import Path

from marble_quantum.diagnostics import MarbleError, Span, error_at, render
from marble_quantum.python import names as N
from marble_quantum.python.arrays import STATEMENT
from marble_quantum.python.inputs import InputValues, read_values
from marble_quantum.python.result import Result
from marble_quantum.python.substitution import substituted
from marble_quantum.python.signature import check_syntax, read_signature
from marble_quantum.python.definitions import caller_frame, find_function
from marble_quantum.python.values import python_budget_messages
from marble_quantum.syntax import ast as A


def _limit_names() -> frozenset:
    from marble_quantum._native.math import budget_knobs
    return frozenset(name for name, *_ in budget_knobs())


_REQUIRE = re.compile(r'`param (\w+) >= (\d+)`')
_REACHED = re.compile(r'^`(?P<read>[^`]*)` reaches the convention "[^"]*"(?P<where> at [^;]*)?')


def read_past_a_list(d, translator) -> MarbleError:
    """The compiler's `lookup` obligation reached (a read outside its table, which MARBLE's convention reads as 0) as
    Python's error: every table of a decorated program is a Python list (or tuple, or array), and Python raises
    IndexError where a read passes its end."""
    found = _REACHED.match(d.message)
    read = found['read'] if found else 'a read'
    where = found['where'] if found and found['where'] else ''
    named = ''
    for table, (text, lengths) in translator.python_lists.items():
        if read.startswith(table + '['):
            read = text + read[len(table):]
            named = f' (`{text}` has {" x ".join(str(n) for n in lengths)} entries)'
            break
    return error_at('table-size', f'`{read}` reads outside a Python list{where}{named}, and its value reaches the '
                                  f'matrix (Python raises IndexError past a list\'s end, and counts a negative position '
                                  f'from the end): give the list the entries the program reads, or read it only '
                                  f'inside, as `H[k] if 0 <= k < len(H) else 0`', d.span)


def _imports_numpy(function) -> bool:
    """Whether a program's module holds numpy or scipy: a module of theirs, or a value of one of their types."""
    for value in function.__globals__.values():
        owner = value.__name__ if inspect.ismodule(value) else type(value).__module__
        if (owner or '').split('.')[0] in ('numpy', 'scipy'):
            return True
    return False


class Program:
    """A MARBLE program written as a Python function. Calling it is refused: compile it, or ask for its matrix."""

    @python_budget_messages()
    def __init__(self, function):
        self._function = function
        self._source, self._node = find_function(function, caller_frame())
        if isinstance(self._node, ast.Lambda):
            raise MarbleError('usage', 'a program is a function written with `def`, not a lambda: write `def p(...):` '
                                       'and end its body with `return ...`', self._source.span(self._node))
        self._signature = read_signature(self._source, self._node, function, _limit_names())
        check_syntax(self._source, self._node)
        functools.update_wrapper(self, function)

    def __call__(self, *args, **kwargs):
        raise MarbleError('usage', f'`{self._function.__name__}` is a MARBLE program, not a Python function: use '
                                   f'`.compile(...)` or `.matrix(...)`')

    def __repr__(self) -> str:
        return f'<marble program {self._function.__qualname__}>'

    # ------------------------------------------------------------ translation and the two checks

    def _translation(self, budget=None):
        """A fresh translation of the body, with names bound as they are now, the module values it reads entered within
        `budget` (the default one if None): (translator, translation)."""
        from marble_quantum._native.math import Budget
        from marble_quantum.python.translate import Translator
        translator = Translator(self, budget if budget is not None else Budget())
        try:
            return translator, translator.run()
        except (MarbleError, RecursionError, MemoryError):
            raise
        except Exception as err:   # a fault of the numpy translation is said as one, never a traceback
            if not (translator.read_numpy or _imports_numpy(self._function)):
                raise
            raise MarbleError('type', f'`{self._function.__name__}`: {STATEMENT} This is a fault in MARBLE\'s numpy '
                                      f'translation ({type(err).__name__}: {err}).', self._name_span()) from err

    def _surface(self, budget=None):
        """The program translated, with each input declared as its kind (a Size as a `param`, a Number as a `const`, an
        Integer as the difference of two fresh parameters): (the program, its Python libraries, the translator,
        the translation, each Integer's two parameters)."""
        translator, translation = self._translation(budget)
        sig = self._signature
        fresh = translator.fresh
        integer_parts = {i.name: (fresh.fresh(i.marble + '_p'), fresh.fresh(i.marble + '_n'))
                         for i in sig.inputs if i.kind is N.INTEGER}
        decls, mapping = [], {}
        for i in sig.inputs:
            if i.kind is N.SIZE:
                least = sig.minima.get(i.name)
                decls.append(A.ParamDecl((i.marble,), least[0] if least else None,
                                         span=least[1] if least else i.span))
            elif i.kind is N.INTEGER:
                p, n = integer_parts[i.name]
                decls += [A.ParamDecl((p,), span=i.span), A.ParamDecl((n,), span=i.span)]
                mapping[i.marble] = A.BinOp('-', A.Name(p), A.Name(n))
            else:
                decls.append(A.ConstDecl((i.marble,), span=i.span))
        by_kind = substituted(A.Program(tuple(decls) + tuple(translation.decls), translation.result,
                                        span=self._source.span(self._node)), mapping, fresh)
        return by_kind, translation.libraries, translator, translation, integer_parts

    def _checked(self, given: InputValues | None, budget=None):
        """The program checked with each input as its kind, then, with values, each Integer's written where it is used
        and checked again (Numbers stay consts): (translator, translation, the program checked with the values, or the
        one checked by kind)."""
        from marble_quantum.expand.defs import expand
        from marble_quantum.types.check import check
        by_kind, libraries, translator, translation, integer_parts = self._surface(budget)
        with self._numpy_refusals(translator):
            expanded = expand(by_kind, translator.sources, self._source.file, (), False, libraries)
            self._check_shapes(expanded.program, integer_parts)
            checked = check(expanded, budget)
            if given is None:
                return translator, translation, checked
            program = given.apply(translation, self._signature, translator.fresh)
            expanded = expand(program, translator.sources, self._source.file, (), False, libraries)
            return translator, translation, check(expanded, budget)

    @contextlib.contextmanager
    def _numpy_refusals(self, translator):
        """A program that reads numpy, refused by MARBLE's checks (its types, its domain, its conventions at the sizes
        asked for): the numpy translation's statement, then the check's reason (the program as translated is what the
        check refuses). A read outside a Python list (its own message), a limit (its own advice) and a fault in the
        values given are not the translation's."""
        try:
            yield
        except MarbleError as err:
            if not translator.read_numpy or err.code in ('table-size', 'too-large', 'usage') or \
                    STATEMENT in err.message:
                raise
            span = err.span
            written = self._source.text[span.start:span.end] if span is not None and \
                span.file == self._source.file and span.end is not None and 0 <= span.start < span.end else \
                self._function.__name__
            err.message = f'`{written}`: {STATEMENT} MARBLE\'s check: {err.message}'   # the check's own error, kept
            err.args = (f'{err.severity}[{err.code}]: {err.message}',)
            raise err from None

    def _check_shapes(self, program: A.Program, integer_parts: dict):
        """A shape that mentions an Integer or a Number is refused, however it got there (a local name, a helper)."""
        sig = self._signature
        input_by_name = {p: i for i in sig.inputs if i.kind is N.INTEGER for p in integer_parts[i.name]}
        input_by_name |= {i.marble: i for i in sig.inputs if i.kind is N.NUMBER}
        for node in A.walk(program):
            if isinstance(node, (A.TRange, A.TQubits)):
                for inner in A.walk(node.size):
                    if isinstance(inner, A.Name) and inner.name in input_by_name:
                        i = input_by_name[inner.name]
                        raise error_at('type', f'a shape here depends on the {i.kind.name} `{i.name}`, but only Sizes '
                                               f'set shapes: a shape is fixed when the program is compiled', node)

    def _name_span(self):
        """Where the program's name is written in its `def`: where a diagnostic about the whole program points."""
        span = self._source.span(self._node)
        if span is None:
            return None
        line = self._source.text.split('\n')[span.line - 1]
        found = re.compile(r'def\s+(' + re.escape(self._node.name) + r')\b').match(line, span.col - 1)
        if found is None:
            return span
        col, width = found.start(1) + 1, len(self._node.name)
        start = span.start + col - span.col
        return Span(span.file, span.line, col, span.line, col + width, start, start + width)

    # ------------------------------------------------------------ compile and matrix

    def _decided(self, given: InputValues, budget, *, evaluating: bool = False):
        """The program as both compile and matrix read it, and its conventions decided alike: checked with the values
        (Integers written, Numbers consts), its `never` warnings warned; then `at(point, run)` runs one position's
        compiler call `run(core, targets, consts)` and reports its diagnostics (each warning warned, the first error
        raised): compile's whole compilation or matrix's check of the same obligations under the same policy.
        A budget refusal from either check is raised. At the compiler reader's fixed formula depth,
        matrix can still read the exact denotation and warns that the conventions check was unavailable.
        (translator, checked, at)."""
        from marble_quantum._native import compiler
        from marble_quantum.analysis.warnings import find_warnings
        from marble_quantum.compiler_errors import diagnostics, refusal_kind, render_compiler
        from marble_quantum.syntax import core_mlir
        translator, translation, checked = self._checked(given, budget)
        sources = translator.sources
        for w in find_warnings(checked, frozenset({'never'})):
            warnings.warn(render(w, sources), stacklevel=3)

        def unchecked(reason: str) -> None:
            warnings.warn(f'the conventions of `{self._function.__name__}` are not checked, as compile checks them: '
                          f'{reason}', stacklevel=4)

        try:
            core = core_mlir.program(checked, budget=budget, eager_division=True, top=self._name_span())
        except MarbleError as err:
            if not (evaluating and err.resource == 'formula-depth'):
                raise
            unchecked(err.message)
            core = None

        def at(point, run):
            targets = {**{p: [str(v)] for p, v in checked.given_values().items()},
                       **{self._signature.input(name).marble: [str(v)] for name, v in point.items()}}
            sizes = {p: int(v[0]) for p, v in targets.items()}
            checked.domain().check({p: sizes.get(p, checked.domain().minima.get(p, 0)) for p in checked.parameters})
            if core is None:
                return None
            try:
                out, text = run(core, targets, given.const_values(point, self._signature))
            except compiler.CompilerError as err:
                if evaluating:
                    found = diagnostics(str(err), sources)
                    reason = found[0].message if found else str(err)
                    _, refused = refusal_kind(reason)
                    if refused is not None and refused['name'] == 'formula-depth':
                        return unchecked(reason.split('\n', 1)[0])
                raise MarbleError('usage', render_compiler(str(err), sources)) from None
            found = diagnostics(text, sources)
            for d in found:   # the compiler names a requirement as MARBLE writes it; a Python program writes it so
                d.message = _REQUIRE.sub(r'`marble.require(\1 >= \2)`', d.message)
            if any(d.code == 'lookup' for d in found):
                # every table here is a Python list, and Python raises where a read passes its end: an error where it
                # does at these sizes (the check above decides over every size), and nothing where it does not
                past = self._reads_past_a_list(given, point, budget, translator, translation)
                if past:
                    raise read_past_a_list(past[0], translator)
                found = [d for d in found if d.code != 'lookup']
            for d in found:
                if d.severity != 'error':
                    warnings.warn(render(d, sources), stacklevel=4)
            errors = [d for d in found if d.severity == 'error']
            if errors:
                raise errors[0]
            return out

        def checked_at(point, run):
            with self._numpy_refusals(translator):
                return at(point, run)
        return translator, checked, checked_at

    def _reads_past_a_list(self, given: InputValues, point: dict, budget, translator, translation) -> list:
        """The reads outside their tables at these sizes: the obligations of the program with each Size written as its
        value."""
        from dataclasses import replace
        from marble_quantum._native import compiler
        from marble_quantum.compiler_errors import diagnostics
        from marble_quantum.expand.defs import expand
        from marble_quantum.syntax import core_mlir
        from marble_quantum.types.check import check
        program = given.apply(translation, self._signature, translator.fresh)
        sizes = {self._signature.input(name).marble: A.Num(int(v)) for name, v in point.items()}
        decls = tuple(d for d in program.decls if not (isinstance(d, A.ParamDecl) and set(d.names) <= set(sizes)))
        program = substituted(replace(program, decls=decls), sizes, translator.fresh)
        expanded = expand(program, translator.sources, self._source.file, (), False, translation.libraries)
        core = core_mlir.program(check(expanded, budget), budget=budget, eager_division=True, top=self._name_span())
        _, text, _ = compiler.obligations(core, given.const_values(point, self._signature), True, False, False, budget,
                                          True)
        return [d for d in diagnostics(text, translator.sources) if d.code == 'lookup']

    @python_budget_messages()
    def compile(self, **values):
        """The compiled program at the given sizes: a Result, or a list of Results when a Size is given a list."""
        from marble_quantum._native import compiler
        given = read_values(self, values)
        budget = given.budget()
        _, _, at = self._decided(given, budget)

        def compiled(core, targets, consts):  # the compiler reads each Number as its const's value
            report, files, text, failed = compiler.compile(core, targets, consts, False, False, True, budget=budget)
            return (json.loads(report), files, failed), text
        results = []
        for point in given.positions():
            parsed, files, failed = at(point, compiled)
            if failed:
                raise MarbleError('usage', 'the compilation failed: ' + (
                    '; '.join(str(r) for r in parsed.get('refusals') or []) or 'see its diagnostics'))
            results.append(Result(parsed, dict(files)))
        return results if given.listed else results[0]

    @python_budget_messages()
    def matrix(self, **values):
        """The exact denotation at the given sizes, as rows of exact values (a list of them for a list of sizes). The
        program and its conventions are compile's: where compile refuses (a case Python does not compute so is reached
        in the program as written), matrix refuses too, and it warns as compile warns."""
        from marble_quantum import evaluate
        from marble_quantum._native import compiler
        from marble_quantum.python.exact import Exact
        given = read_values(self, values)
        budget = given.budget()
        _, checked, at = self._decided(given, budget, evaluating=True)

        def decided(core, targets, consts):  # compile's decision of the obligations, without compiling
            _, text, _ = compiler.obligations(core, consts, True, False, False, budget, True)
            return None, text
        out = []
        for point in given.positions():
            at(point, decided)
            sizes = {self._signature.input(name).marble: v for name, v in point.items()}
            matrix = evaluate(checked, sizes, given.const_nodes(point, self._signature)).matrix
            known = {}

            def exact(entry):  # the denotation's own exact expression, each shared entry one value
                if id(entry) not in known:
                    known[id(entry)] = (entry, Exact(None, entry))
                return known[id(entry)][1]
            out.append([[exact(entry) for entry in row] for row in matrix])
        return out if given.listed else out[0]

    # ------------------------------------------------------------ the program in MARBLE's own language

    def _mb_files(self) -> dict:
        """The text of each `.mb` file of the program by the file's name, the program's own first: the program as it is
        translated, each table with the kind the check settles for it, and each library class it uses. A program
        that compile refuses before it compiles has no files: the refusal is raised."""
        from marble_quantum.syntax import printer
        _, _, checked = self._checked(None)
        program, libraries, *_ = self._surface()
        settled = {table.name: table.kind for table in checked.tables}
        program = dataclasses.replace(program, decls=tuple(
            dataclasses.replace(d, kind=settled.get(d.name, d.kind)) if isinstance(d, A.TableDecl) else d
            for d in program.decls))
        files = {f'{self._function.__name__}.mb': printer.source(program)}
        for name, library in (libraries or {}).items():
            files[f'{name}.mb'] = printer.source(library)
        return files

    @python_budget_messages()
    def mb_text(self) -> str:
        """The program in MARBLE's own language (docs/LANGUAGE.md): the text of the `.mb` file that this function is
        translated to. A library class the program uses is a file of its own, which `write_mb_files` writes beside
        the program's."""
        return next(iter(self._mb_files().values()))

    @python_budget_messages()
    def write_mb_files(self, directory, *, overwrite: bool = False) -> Path:
        """Write the program in MARBLE's own language as `NAME.mb` in `directory` (made where it is missing), with each
        library class it uses as its own file beside it, and return the program's path: `marble compile` reads it. A
        file there that holds another text is kept and the call refused, unless `overwrite` is true."""
        directory = Path(directory)
        files = self._mb_files()
        if not overwrite:
            for name, text in files.items():
                path = directory / name
                if path.exists() and path.read_text() != text:
                    raise MarbleError('usage', f'`{path}` holds another text, so it is kept and nothing is written: '
                                               f'write to another directory, or pass `overwrite=True` to replace it')
        directory.mkdir(parents=True, exist_ok=True)
        for name, text in files.items():
            (directory / name).write_text(text)
        return directory / next(iter(files))
