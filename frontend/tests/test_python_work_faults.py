"""Each work test fails when the fault it guards is put back: the fault is planted (the walk, the copy or the
computation the fix removed) and the test must fail on it, so that no work test passes by counting a spelling of the
work rather than the work. Every planted run is cut at its test's own cap."""
import fractions
import ast as python_ast

import pytest

import test_python_round_trip as round_trip
import test_python_sharing as sharing
import test_python_work as work


def fails(test, *args, **kwargs):
    with pytest.raises((AssertionError, pytest.fail.Exception)):  # an assertion, a cap passed, or a refusal missing
        test(*args, **kwargs)


def test_the_expander_s_work_test_sees_a_node_expanded_twice(tmp_path, monkeypatch):
    from marble_quantum.expand.expressions import Expressions
    from marble_quantum.syntax.traversal import call, iterative
    monkeypatch.setattr(Expressions, 'expr', iterative(lambda self, e, env: call(self._expression, e, env)))
    fails(sharing.test_a_helper_whose_lines_reuse_the_lines_before_costs_linear_work, tmp_path, sharing.doubling,
          'matrix')


def test_the_version_test_sees_versions_walked_at_each_call(tmp_path, monkeypatch):
    from marble_quantum.python.translate_helpers import Helpers
    from marble_quantum.syntax.traversal import call, iterative
    real = Helpers.helper_version

    @iterative
    def walked(self, helper, *call_arguments):  # every call walks the versions its helper calls, transitively
        out = yield call(real, self, helper, *call_arguments)
        pending, seen = [out], set()
        while pending:
            version = pending.pop()
            if id(version) not in seen:
                seen.add(id(version))
                pending.extend(version.calls)
        return out
    monkeypatch.setattr(Helpers, 'helper_version', walked)
    fails(sharing.test_checking_a_helper_s_version_costs_nothing_per_call, tmp_path)


def test_the_local_test_sees_a_local_asked_again_at_each_read(tmp_path, monkeypatch):
    from marble_quantum.python.translate_helpers import Helpers, Whole

    def asked_again(self, whole):   # no answer is kept: what a local needs is asked again wherever it is read
        pending = [whole]
        while pending:
            top = pending.pop()
            if not top.needs and top.known is False:
                return False
            for need in top.needs:
                pending.append(need if isinstance(need, Whole) else need[0].asked_by_the_body(need[1]))
        return True
    monkeypatch.setattr(Helpers, 'settled', asked_again)
    fails(sharing.test_a_helper_s_local_is_asked_once_however_often_it_is_read, tmp_path)


def test_the_helper_test_sees_a_helper_read_again_at_each_call(tmp_path, monkeypatch):
    from marble_quantum.python.translate_helpers import Helpers

    def not_kept(self, helper, version, asking):   # a version no call finds: every call reads the body again
        helper.versions.append(version)
        self.version_log.append(helper)
    monkeypatch.setattr(Helpers, 'keep_version', not_kept)
    fails(sharing.test_a_helper_called_twice_by_each_helper_above_it_is_read_once_for_an_answer, tmp_path)


def test_the_def_test_sees_the_helpers_below_read_again_at_each_def(tmp_path, monkeypatch):
    from marble_quantum.python.translate_helpers import Asks, Helpers
    real = Helpers.define_helper

    def forgets(self, node, scope, python=None):   # a helper put off is not known to ask: the next `def` reads it
        real(self, node, scope, python)
        helper = scope.names[python or node.name].obj
        if isinstance(helper.tree, Asks) and not helper.tree.on:
            helper.tree = None
    monkeypatch.setattr(Helpers, 'define_helper', forgets)
    fails(sharing.test_a_def_above_a_helper_that_asks_is_put_off_without_reading_the_helpers_below_again, tmp_path)


def test_the_text_test_sees_a_text_written_past_its_budget(monkeypatch):
    from marble_quantum.python import printer
    from marble_quantum.syntax.text_parts import render_text
    monkeypatch.setattr(printer, 'number_text', lambda node: render_text(printer._Printer(inside=False).wrap(node, 0)))
    fails(sharing.test_the_text_of_a_shared_value_is_bounded)


def test_the_entry_test_sees_a_value_not_measured(tmp_path, monkeypatch):
    from marble_quantum.python import inputs
    monkeypatch.setattr(inputs, 'entered', lambda value, where, budget, span=None, index=False: value.node)
    fails(sharing.test_a_value_past_value_size_is_refused_before_any_other_work, tmp_path)


def test_the_default_test_sees_an_exact_power_computed(tmp_path, monkeypatch):
    from marble_quantum.python import defaults

    def computed(op, a, b):  # the exact power computed as a Fraction, before any budget
        if op is python_ast.Pow and all(isinstance(x, (int, fractions.Fraction)) for x in (a, b)) and \
                fractions.Fraction(b).denominator == 1:
            return fractions.Fraction(a) ** int(b)
        return real(op, a, b)
    real = defaults._arithmetic
    monkeypatch.setattr(defaults, '_arithmetic', computed)
    fails(sharing.test_a_float_default_s_exact_power_is_never_computed, tmp_path)


def test_the_renaming_test_sees_a_walk_per_parameter(monkeypatch):
    import marble_quantum.expand.substitute as substitute
    from marble_quantum.syntax.traversal import call, iterative

    @iterative
    def renamed(self, node, renames, avoid=frozenset()):  # one substitution walk per renamed parameter
        for old, new in renames.items():
            node = yield call(self.substitute, node, {old: substitute._Rename(new)}, avoid)
        return node
    monkeypatch.setattr(substitute.Substitution, 'rename', renamed)
    with pytest.MonkeyPatch.context() as inner:
        fails(work.test_renaming_a_definition_s_parameters_is_linear_in_them, inner)


def test_the_names_test_sees_a_module_s_names_copied(tmp_path, monkeypatch):
    from marble_quantum.expand.scope import FreshNames
    made = FreshNames.__init__

    def copying(self, taken, shared=frozenset()):  # the module's names copied into each allocator
        made(self, set(taken) | set(shared))
    monkeypatch.setattr(FreshNames, '__init__', copying)
    with pytest.MonkeyPatch.context() as inner:
        fails(work.test_programs_of_one_module_share_its_index_of_names, tmp_path, inner)


def test_the_exports_test_sees_a_library_s_names_made_again(tmp_path, monkeypatch):
    from marble_quantum.expand.libraries import Libraries
    real = Libraries.exposed_names

    def forgetting(self, key):  # nothing remembered: each path to a library reads its exposures again
        self.exposed.clear()
        return real(self, key)
    monkeypatch.setattr(Libraries, 'exposed_names', forgetting)
    with pytest.MonkeyPatch.context() as inner:
        fails(round_trip.test_a_chain_of_libraries_each_reexporting_the_last_is_found_once_a_library, tmp_path,
              inner, 2, 8)
