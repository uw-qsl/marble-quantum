"""The translator's helpers (translate.py): a nested `def`, a `lambda` or a module-level function, as a MARBLE definition
translated with the bindings current where it is called (Python's late binding). A version stays valid while every
binding it read stands, its callees' included: rebinding a name (Translator.rebind) invalidates the versions that read
it and, through the calls, the versions that call them, each once; a call finds its helper's valid version, or
translates it again under a fresh name. A helper whose Python value is a condition is a bracket in its definition, and
where it is called as a condition, its condition is written with the arguments in place of its parameters.

Python's value can depend on whether an argument is a whole number (`abs` of an int is an int, and a program compares
it; `abs` of another number is its modulus). A helper's body asks that of a parameter only where it reads differently
for the two answers, and a version is the body read for the answers it asked for: a helper that asks nothing has one
version for every call, and one that asks has one for each answer its calls give.

A helper's arguments are Python's: given by position or by name, and a default where neither gives one, which is its
value when the helper was defined (Python computes a default once, at the `def`). Its body binds names and returns;
an `if` whose branch returns is Python's choice between that branch's value and the value of what follows it.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass, field

from marble_quantum.diagnostics import MarbleError, error_at
from marble_quantum.python import arrays as R
from marble_quantum.python.translated import Site
from marble_quantum.python.scopes import closure_cells
from marble_quantum.python.definitions import find_function
from marble_quantum.python.translate_statements import _assigned_names, _docstring
from marble_quantum.syntax import ast as A
from marble_quantum.syntax.traversal import call, iterative


@dataclass(eq=False)
class Helper:
    python: str
    node: object                  # ast.FunctionDef or ast.Lambda
    params: tuple
    scope: object                 # where it is defined: its free names are read there, when it is called
    source: object
    defaults: tuple = ()          # one a parameter: None, its default's translation (a `def` in a program), or its
                                  # Python value (a module's function, whose defaults Python has computed)
    whole_defaults: dict = field(default_factory=dict)   # a default that is a translation: whether it is a whole number
    versions: list = field(default_factory=list)
    tree: object = None           # its versions by the answers their readings asked for: a Version where the body
                                  # asks nothing, else an Asks
    current_scope: object = None


@dataclass(frozen=True)
class PythonDefault:
    """A default argument of a module's function: the value Python computed at its `def`."""
    value: object


@dataclass(eq=False)
class Whole:
    """Whether a value in a helper's body is a whole number (Python's type of it is int), where the call decides: it is
    one where each of `needs` is, and each is another Whole or a helper's parameter, as (the call's WholeArguments, the
    parameter). `known` is the answer once it is asked: a body is read for one call's answers, so it is asked once."""
    needs: tuple = ()
    known: bool | None = None


ALWAYS, NEVER = Whole(known=True), Whole(known=False)


@dataclass(eq=False)
class WholeArguments:
    """Whether each of a helper's arguments is a whole number at one call. The helper's body asks, one parameter at a
    time, and its reading then depends on the answer (`asked`, in the order asked). `argument` is None where no call
    gives arguments (the `def` itself): a question then puts the helper's reading off to its first call (NoCall)."""
    argument: object              # a function of a parameter's name: its argument's Whole; None where there is no call
    questions: dict = field(default_factory=dict)   # a parameter -> its argument's Whole, made once
    asked: dict = field(default_factory=dict)       # the parameters the body asked about, in order (a dict's keys)

    def of(self, param: str) -> Whole:
        if param not in self.questions:
            self.questions[param] = self.argument(param)
        return self.questions[param]

    def asked_by_the_body(self, param: str) -> Whole:
        if self.argument is None:
            raise NoCall(self, param)
        self.asked[param] = True
        return self.of(param)

    def answers(self) -> list:
        return [(param, self.questions[param].known) for param in self.asked]


class NoCall(Exception):
    """A helper's body asks about an argument while its `def` is read, where no call gives one: raised to put off the
    helper's reading to its first call."""

    def __init__(self, asking: WholeArguments, param: str):
        super().__init__(param)
        self.asking, self.param = asking, param


@dataclass(eq=False)
class Asks:
    """A helper's versions where its body asks whether a parameter's argument is a whole number."""
    param: str
    on: dict = field(default_factory=dict)   # the answer -> a Version, or the Asks of the body's next question


@dataclass(eq=False)
class Version:
    reads: tuple                  # (scope, name, binding) of each free local its own body read
    name: str                     # its MARBLE definition's name
    form: str
    condition: object             # Python's value of its body where that is a condition (the definition holds its
                                  # bracket), with its parameters as names; None otherwise
    params: tuple
    calls: tuple = ()             # the versions of the helpers it calls: their reads are its own too, read through
    callers: list = field(default_factory=list)   # the versions that call it
    valid: bool = True            # every binding it read, its callees' included, still stands
    array: object = None          # the numpy array its body returns, with its parameters as names (written out at
                                  # each call, as an array is no MARBLE value); None otherwise


class Helpers:
    """Uses the Translator's names and scopes (translate.py) and its expressions."""

    def define_helper(self, node, scope, python: str | None = None):
        from marble_quantum.python.translate import Binding, Unbound
        name = python or node.name
        a = self.plain_arguments(node, name, self.current_source)
        # Python computes a default once, where the helper is defined: its value there, whatever is rebound later
        defaults = (None,) * (len(a.args) - len(a.defaults)) + tuple(self.value(d, scope) for d in a.defaults)
        with_default = a.args[len(a.args) - len(a.defaults):]
        whole = {x.arg: self.can_be_integer(d, scope) for x, d in zip(with_default, a.defaults)}
        helper = Helper(name, node, tuple(x.arg for x in a.args), scope, self.current_source, defaults, whole)
        self.rebind(scope, name, Binding('helper', obj=helper))
        decls, log, tables = len(self.decls), len(self.version_log), set(self.module_objects)
        asking = WholeArguments(None)
        try:
            self.helper_version(helper, asking)
        except (Unbound, MarbleError, NoCall) as put_off:  # to its call, as Python reads a body only when it runs
            del self.decls[decls:]
            for h in self.version_log[log:]:
                h.versions.pop().valid = False   # its definition went: no call finds it
            del self.version_log[log:]
            for key in set(self.module_objects) - tables:  # a table it declared went with its declarations
                del self.module_objects[key]
            helper.versions.clear()
            helper.tree = None
            if isinstance(put_off, NoCall) and put_off.asking is asking:
                # its body asks: a `def` whose body calls it is put off by this, without reading the body again
                helper.tree = Asks(put_off.param)

    def module_helper(self, fn, node):
        """An undecorated function of a module, read from its source: its free names are its module's."""
        from marble_quantum.python.translate import Scope
        known = self.module_objects.get(id(fn))
        if known is not None:
            return known[1]
        source, fdef = find_function(fn)
        self.sources.add(source.file, source.text)
        module = Scope(None, 'module', module=fn.__globals__, closure=closure_cells(fn), source=source)
        if getattr(fdef, 'decorator_list', []):
            raise self.not_read(node, f'the function `{fn.__name__}` (a helper has no decorators)',
                                'a helper is a plain `def`: remove its decorator')
        a = self.plain_arguments(fdef, fn.__name__, source, node)
        given = tuple(PythonDefault(value) for value in fn.__defaults__ or ())
        helper = Helper(fn.__name__, fdef, tuple(x.arg for x in a.args), module, source,
                        (None,) * (len(a.args) - len(given)) + given)
        self.module_objects[id(fn)] = (fn, helper)
        return helper

    def plain_arguments(self, fdef, name: str, source, at=None):
        """The arguments of a helper's `def` or `lambda`, each one named (with or without a default); `*args`,
        `**kwargs`, and arguments only by name or only by position are refused with the plain `def` to write."""
        a = fdef.args
        if not (a.vararg or a.kwarg or a.kwonlyargs or a.posonlyargs):
            return a
        defaults = [None] * (len(a.posonlyargs) + len(a.args) - len(a.defaults)) + list(a.defaults)
        named = list(zip(a.posonlyargs + a.args, defaults)) + list(zip(a.kwonlyargs, a.kw_defaults))
        plain = [x.arg if d is None else f'{x.arg}={source.segment(d)}' for x, d in named]
        plain += ['a', 'b'] if a.vararg or a.kwarg else []
        listed = ', '.join(plain)
        written = f'lambda {listed}: ...' if isinstance(fdef, ast.Lambda) else f'def {name}({listed}):'
        raise self.not_read(fdef if at is None else at, f'the arguments of `{name}` (a helper names each of its arguments)',
                            f'write each argument by its name, as `{written}`')

    def helper_arguments(self, helper, node):
        """What a call gives each of the helper's parameters, in their order, as Python reads the call: by position,
        then by name, then the parameter's default. Each is the argument's syntax, or a default (Helper.defaults)."""
        name, params = helper.python, helper.params
        if any(isinstance(a, ast.Starred) for a in node.args) or any(k.arg is None for k in node.keywords):
            raise error_at('def', f'`{name}` takes its arguments one by one: write each one out, as `{name}(a, b)`',
                           self.span(node))
        listed = ', '.join(f'`{p}`' for p in params)
        if len(node.args) > len(params):
            count = f'{len(params)} argument{"" if len(params) == 1 else "s"}' + (f' ({listed})' if params else '')
            raise error_at('def', f'`{name}` takes {count}, but {len(node.args)} are given', self.span(node))
        given = dict(zip(params, node.args))
        for keyword in node.keywords:
            if keyword.arg not in params:
                raise error_at('def', f'`{name}` has no argument `{keyword.arg}`' +
                               (f': its arguments are {listed}' if params else ''), self.span(keyword.value))
            if keyword.arg in given:
                raise error_at('def', f'`{name}` is given its argument `{keyword.arg}` twice', self.span(keyword.value))
            given[keyword.arg] = keyword.value
        out = []
        for param, default in zip(params, helper.defaults or (None,) * len(params)):
            if param not in given and default is None:
                raise error_at('def', f'`{name}` is called without its argument `{param}`', self.span(node))
            out.append(given.get(param, default))
        return out

    @iterative
    def argument_value(self, helper, param: str, argument, node, scope):
        """The value of one of a call's arguments (helper_arguments): the argument's, or the default's."""
        from marble_quantum.python.translate import Translated, VALUE_FORMS
        if isinstance(argument, Translated):
            return argument
        if isinstance(argument, PythonDefault):
            try:
                t = self.from_object(argument.value, node)
            except MarbleError:   # a float, a string: no exact number
                t = None
            if t is None or t.form not in VALUE_FORMS:
                given = ', '.join(p for p in helper.params[:helper.params.index(param) + 1])
                raise error_at('type', f'the default `{param}={argument.value!r}` of `{helper.python}` is no number a '
                                       f'program reads: give `{param}` at each call, as `{helper.python}({given})`',
                               self.span(node))
            return t
        return (yield call(self.value, argument, scope))

    @iterative
    def helper_version(self, helper, asking):
        """The helper's valid version for one call, or a new one. It is found by the call's answers to the questions
        the helper's body asks (Asks), one step a question, never by a walk of the versions made so far."""
        found = helper.tree
        while isinstance(found, Asks):
            found = found.on.get(self.settled(asking.of(found.param))) if asking.argument is not None else None
        if found is not None and found.valid:
            return found
        return (yield call(self.translate_helper, helper, asking))

    def keep_version(self, helper, version, asking) -> None:
        """A new version, under the answers its reading asked for, in the order it asked. A step that asks about
        another parameter than the one kept there replaces it: what was kept was read when a name stood for
        something else, so none of it is valid."""
        place = None   # the Asks and the answer the next step is kept under; None: the helper's own tree
        for param, answer in asking.answers():
            step = helper.tree if place is None else place[0].on.get(place[1])
            if not isinstance(step, Asks) or step.param != param:
                step = self._kept(helper, place, Asks(param))
            place = (step, answer)
        self._kept(helper, place, version)
        helper.versions.append(version)
        self.version_log.append(helper)

    @staticmethod
    def _kept(helper, place, step):
        if place is None:
            helper.tree = step
        else:
            place[0].on[place[1]] = step
        return step

    def whole_arguments(self, helper, given, scope) -> WholeArguments:
        """For one call (its arguments as helper_arguments gives them): whether each is a whole number, read from
        the argument when it is asked."""
        from marble_quantum.python.translate import Translated
        arguments = dict(zip(helper.params, given))

        def argument(param: str) -> Whole:
            given = arguments[param]
            if isinstance(given, PythonDefault):
                return ALWAYS if type(given.value) is int else NEVER
            if isinstance(given, Translated):
                return ALWAYS if helper.whole_defaults.get(param) else NEVER
            return self.whole_if(given, scope) or NEVER
        return WholeArguments(argument)

    def settled(self, whole) -> bool:
        """A Whole's answer, asked once: its needs in turn, a parameter's being its argument's at the call (the
        helper's reading depends on it from then on), up to the first that is no whole number. One loop whatever the
        depth of the calls: a helper's argument can be its caller's parameter, and that one its caller's."""
        path = [[whole, 0]]
        while path:
            top, k = path[-1]
            if top.known is None and k < len(top.needs):
                path[-1][1] = k + 1
                need = top.needs[k]
                if not isinstance(need, Whole):
                    asking, param = need
                    need = asking.asked_by_the_body(param)
                path.append([need, 0])
                continue
            if top.known is None:
                top.known = True
            path.pop()
            if not top.known:
                for above, _ in path:
                    above.known = False
                return False
        return True

    def keep_valid(self, version) -> None:
        """Record what a new version depends on: the bindings it read (rebind invalidates it) and its callees (their
        invalidation reaches it); valid now only if they all still stand."""
        version.valid = all(s.names.get(n) is b for s, n, b in version.reads) and all(c.valid for c in version.calls)
        for s, n, _ in version.reads:
            self.readers.setdefault((id(s), n), []).append(version)
        for callee in version.calls:
            callee.callers.append(version)

    def rebind(self, scope, name: str, binding) -> None:
        """scope.names[name] = binding: every version that read the name there is no longer valid, nor any version
        that calls one of them, each found once."""
        scope.names[name] = binding
        pending = self.readers.pop((id(scope), name), [])
        while pending:
            version = pending.pop()
            if version.valid:
                version.valid = False
                pending.extend(version.callers)

    @iterative
    def translate_helper(self, helper, asking):
        from marble_quantum.python.translate import Binding, CONDITION, Scope, TUPLE
        if helper in self.translating:
            raise error_at('def', f'`{helper.python}` calls itself, directly or through other helpers: a program\'s '
                                  f'helpers are expanded where they are called, so they cannot be recursive',
                           self.span(helper.node, helper.source))
        name = self.decl_name(helper.python, fresh=bool(helper.versions))
        # a parameter is the helper's own: never a name the program declares (an input among them)
        params = tuple(self.bound_name(p) for p in helper.params)
        body = helper.node.body if isinstance(helper.node, ast.FunctionDef) else [ast.Return(helper.node.body)]
        scope = Scope(helper.scope, 'helper', {p: Binding('value', A.Name(m), TUPLE, whole=(asking, p))
                                               for p, m in zip(helper.params, params)}, _assigned_names(body))
        saved, helper.current_scope = helper.current_scope, scope
        source, self.current_source = self.current_source, helper.source
        self.translating.append(helper)
        self.reads.append({})
        self.calls.append({})
        try:
            t = yield call(self.helper_body, body, scope, False)
            reads, calls = tuple(self.reads[-1].values()), tuple(self.calls[-1].values())
        finally:
            self.translating.pop()
            self.reads.pop()
            self.calls.pop()
            self.current_source = source
            helper.current_scope = saved
        if t.form == 'array':   # no definition: the array is written out where the helper is called
            version = Version(reads, name, t.form, None, params, calls, array=t)
            self.keep_valid(version)
            self.keep_version(helper, version, asking)
            return version
        condition = t.form == CONDITION
        node = A.Bracket(t.node, span=t.node.span) if condition else t.node
        version = Version(reads, name, 'number' if condition else t.form, t.node if condition else None, params, calls)
        self.keep_valid(version)
        self.decls.append(A.DefDecl(name, params or None, node, span=self.span(helper.node, helper.source)))
        self.keep_version(helper, version, asking)
        return version

    @staticmethod
    def always_returns(block) -> bool:
        """Whether a block returns a value on every path: it ends with `return e`, or with an `if` whose two
        branches do."""
        last = block[-1] if block else None
        if isinstance(last, ast.Return):
            return last.value is not None
        return isinstance(last, ast.If) and Helpers.always_returns(last.body) and Helpers.always_returns(last.orelse)

    @iterative
    def helper_body(self, body, scope, as_condition: bool):
        """A helper's statements: assignments, each inlined where it is read, then `return e`; or an `if` whose
        branch returns, which is Python's choice between that branch's value and the value of what follows it (its
        `else`, or the statements after it). A branch's names are its own: each branch is read in a scope of its
        own, so that a name bound on one path is not read on another."""
        from marble_quantum.python.translate import Binding, Scope
        for k, stmt in enumerate(body):
            if k == 0 and _docstring(stmt):
                continue
            if isinstance(stmt, ast.Return) and stmt.value is not None and k == len(body) - 1:
                if as_condition:
                    return (yield call(self.condition, stmt.value, scope))
                return (yield call(self.expr, stmt.value, scope))
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                t = yield call(self.expr, stmt.value, scope)
                if t.form == 'array':   # held as it is, as a program's own binding holds one
                    self.rebind(scope, stmt.targets[0].id, Binding(t.form, obj=t))
                    continue
                t = self.as_value(t, stmt.value)
                # whether it is a whole number is read here, from what the names stand for now: a later rebinding of
                # one of them, or of this name from itself, changes nothing
                whole = self.whole_if(stmt.value, scope)
                self.rebind(scope, stmt.targets[0].id, Binding('value', t.node, t.form, integer=whole is ALWAYS,
                                                               whole=None if whole is ALWAYS else whole))
                continue
            self.numpy_unpacked(stmt, scope)
            if isinstance(stmt, ast.If) and self.always_returns(stmt.body) and \
                    (not stmt.orelse or self.always_returns(stmt.orelse)):
                rest = body[k + 1:]
                if stmt.orelse and rest:
                    raise error_at('parse', 'this statement follows the helper\'s `return` on every path and never '
                                            'runs', self.span(rest[0]))
                if not (stmt.orelse or rest):
                    raise error_at('parse', 'a helper returns its value on every path: after this `if`, end its body '
                                            'with `return ...`', self.span(stmt))
                c = yield call(self.condition, stmt.test, scope)
                then = yield call(self.helper_body, stmt.body, Scope(scope, 'comprehension'), as_condition)
                other = yield call(self.helper_body, stmt.orelse or rest, Scope(scope, 'comprehension'), as_condition)
                return self.choice(c, then, other, stmt.test)
            self.refuse_require(stmt, scope)
            raise self.not_read(stmt, f'`{self.text(stmt).splitlines()[0]}` in a helper (a helper binds names and '
                                      f'returns, or returns under an `if`)')
        raise error_at('parse', 'a helper returns its value: end its body with `return ...`', self.span(body[-1]))

    @iterative
    def helper_call(self, helper, node, scope):
        from marble_quantum.python.translate import Unbound
        if helper in self.translating:
            raise error_at('def', f'`{helper.python}` calls itself, directly or through other helpers: a program\'s '
                                  f'helpers are expanded where they are called, so they cannot be recursive',
                           self.span(node))
        given = self.helper_arguments(helper, node)
        try:
            version = yield call(self.helper_version, helper, self.whole_arguments(helper, given, scope))
        except Unbound as unbound:
            raise error_at('def', f'`{unbound.name}` is read before it is assigned, when `{helper.python}` is called '
                                  f'here', self.span(node)) from None
        if self.calls:
            self.calls[-1].setdefault(id(version), version)
        args = []
        for param, argument in zip(helper.params, given):
            value = yield call(self.argument_value, helper, param, argument, node, scope)
            if value.form == 'array':
                raise R.unavailable(Site(self, node))
            args.append(value.node)
        span = self.span(node)
        if version.array is not None:   # the array, its parameters written as the arguments
            return R.substituted(version.array, dict(zip(version.params, args)), self.writer)
        made = A.Call(version.name, tuple(args), span=span) if version.params or args else \
            A.Name(version.name, span=span)
        return self.translated(version.form, made)

    @iterative
    def helper_inline(self, helper, node, scope):
        """A helper that returns a condition, called as a condition: its version's condition with the arguments in
        place of its parameters (one substitution, so a condition read twice stays one node)."""
        from marble_quantum.python.translate import CONDITION
        given = self.helper_arguments(helper, node)
        version = yield call(self.helper_version, helper, self.whole_arguments(helper, given, scope))
        if version.condition is None:
            return (yield call(self.helper_call, helper, node, scope))
        if self.calls:
            self.calls[-1].setdefault(id(version), version)
        mapping = {}
        for python, param, arg in zip(helper.params, version.params, given):  # equal arguments are one node: the
            value = yield call(self.argument_value, helper, python, arg, node, scope)  # writer writes the condition
            value = self.first_equal_node(value.node)                                 # once for them
            if not (isinstance(value, A.Name) and value.name == param):  # a parameter given its own name stays
                mapping[param] = value
        condition = self.writer.substitute(version.condition, mapping) if mapping else version.condition
        return self.translated(CONDITION, condition)
