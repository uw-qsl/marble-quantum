"""The declaration lint checks syntax, references, shared helpers, and proof registrations."""

import json
from pathlib import Path

import pytest

import check_rule_declarations as lint


HEADER_CASES = json.loads((Path(__file__).resolve().parents[1] /
                           'compiler/test/rule-header-lint-cases.json').read_text())


@pytest.fixture
def rule_tree(tmp_path, monkeypatch):
    compiler = tmp_path / 'compiler'
    normalize = compiler / 'lib' / 'Normalize'
    rules = normalize / 'Rules'
    for path, value in [('ROOT', tmp_path), ('COMPILER', compiler), ('NORMALIZE', normalize), ('RULES', rules)]:
        monkeypatch.setattr(lint, path, value)
    rules.mkdir(parents=True)
    (rules / 'SampleFactor.h').write_text('struct SampleFactor : Rule<"sample factor"> {};\n')
    (rules / 'OtherCase.h').write_text('struct OtherCase : Rule<"other case"> {};\n')
    (normalize / 'ReductionRules.h').write_text('using ReductionRules = RuleList<SampleFactor, OtherCase>;\n')
    proofs = tmp_path / 'proofs'
    write_proof(proofs, 'Reduction', 'SampleFactor')
    write_proof(proofs, 'Reduction', 'OtherCase')
    return normalize, rules, proofs


def proof_path(proofs, phase, name):
    return proofs / 'Marble' / 'Rules' / phase / f'{name}.lean'


def write_proof(proofs, phase, name, theorem='sound'):
    proof = proof_path(proofs, phase, name)
    proof.parent.mkdir(parents=True, exist_ok=True)
    namespace = f'Marble.Rules.{name}'
    proof.write_text(f'namespace {namespace}\n'
                     'def rule : Rule where\n'
                     f'theorem {theorem} : rule.Sound := proof\nend {namespace}\n')
    registry = proof.parent.parent / 'All.lean'
    existing = (registry.read_text().removesuffix('  ]\n') if registry.exists() else
                'noncomputable def provedRules : List { R : Rule // R.Sound } :=\n  [\n')
    registry.write_text(existing + f'    ⟨_, Rules.{name}.{theorem}⟩,\n  ]\n')
    return proof


@pytest.mark.parametrize('problem, diagnostic', [
    ('missing', 'missing Lean proof file'),
    ('wrong phase', 'missing Lean proof file'),
    ('wrong namespace', 'expected namespace Marble.Rules.SampleFactor'),
    ('commented theorem', 'expected a theorem whose name ends in sound'),
    ('unsuffixed theorem', 'expected a theorem whose name ends in sound'),
    ('theorem outside namespace', 'expected a theorem whose name ends in sound'),
    ('unregistered', 'not registered: Marble.Rules.SampleFactor.sound'),
    ('registration outside the list', 'not registered: Marble.Rules.SampleFactor.sound'),
    ('unregistered variant', 'not registered: Marble.Rules.SampleFactor.variant_sound'),
])
def test_lean_proof_requirements(rule_tree, problem, diagnostic):
    _, _, proofs = rule_tree
    candidate = proof_path(proofs, 'Reduction', 'SampleFactor')
    original = candidate.read_text()
    if problem == 'missing':
        candidate.unlink()
    elif problem == 'wrong phase':
        wrong = proof_path(proofs, 'Exploration', 'SampleFactor')
        wrong.parent.mkdir()
        candidate.rename(wrong)
    elif problem == 'wrong namespace':
        candidate.write_text(original.replace('Marble.Rules.SampleFactor', 'OtherNamespace'))
    elif problem == 'commented theorem':
        candidate.write_text(original.replace('theorem sound : rule.Sound := proof',
                                              '/- /- annotation -/\ntheorem sound : rule.Sound := proof\n-/'))
    elif problem == 'unsuffixed theorem':
        candidate.write_text(original.replace('theorem sound', 'theorem preserves'))
    elif problem == 'theorem outside namespace':
        candidate.write_text(original.replace('theorem sound : rule.Sound := proof\n', '') +
                             'theorem sound : rule.Sound := proof\n')
    elif problem in ('unregistered', 'registration outside the list'):
        registry = candidate.parent.parent / 'All.lean'
        entry = '    ⟨_, Rules.SampleFactor.sound⟩,\n'
        source = registry.read_text().replace(entry, '')
        if problem == 'registration outside the list':
            source += 'noncomputable def separateRules : List { R : Rule // R.Sound } :=\n  [\n' + entry + '  ]\n'
        registry.write_text(source)
    else:
        namespace_end = 'end Marble.Rules.SampleFactor'
        candidate.write_text(original.replace(namespace_end,
                                              'theorem variant_sound : rule.Sound := proof\n' + namespace_end))
        registry = candidate.parent.parent / 'All.lean'
        commented_entry = '    -- ⟨_, Rules.SampleFactor.variant_sound⟩\n'
        registry.write_text(registry.read_text().replace('  ]', commented_entry + '  ]'))
    assert list(lint.check(proofs)) == [
        f'proofs/Marble/Rules/Reduction/SampleFactor.lean: {diagnostic}',
    ]


@pytest.mark.parametrize('head', [
    'struct SampleFactor : Rule<"sample factor">',
    'struct SampleFactor final : Rule<"sample factor">',
    'struct SampleFactor : public Rule<"sample factor">',
    'class SampleFactor final : public Rule<"sample factor">',
    'struct SampleFactor : ::marble::normalize::declaration::Rule<"sample factor">',
])
def test_registered_rules_require_proofs_for_equivalent_header_spellings(rule_tree, head):
    _, rules, proofs = rule_tree
    (rules / 'SampleFactor.h').write_text('#include "Normalize/Declarations/Rule.h"\n' + head + ' {};\n')
    assert list(lint.check(proofs)) == []
    proof_path(proofs, 'Reduction', 'SampleFactor').unlink()
    assert list(lint.check(proofs)) == ['proofs/Marble/Rules/Reduction/SampleFactor.lean: missing Lean proof file']


def test_registered_rule_cannot_disappear_from_proof_lint(rule_tree):
    _, rules, proofs = rule_tree
    header = rules / 'SampleFactor.h'
    header.write_text('#include "Normalize/Declarations/Rule.h"\nstruct SampleFactor {};\n')
    assert list(lint.check(proofs)) == [
        'compiler/lib/Normalize/Rules/SampleFactor.h: cannot read the name of registered rule SampleFactor',
    ]


@pytest.mark.parametrize('problem, proposition, theorem', [
    ('foreign rule', 'Marble.Rules.OtherCase.rule.Sound', 'sound'),
    ('foreign variant', '_root_.Marble.Rules.OtherCase.rule.Sound', 'variant_sound'),
    ('opened rule', 'otherRule.Sound', 'sound'),
    ('root rule', '_root_.rule.Sound', 'sound'),
    ('wrong proposition', 'True', 'sound'),
])
def test_registered_soundness_theorem_proves_a_rule_in_its_namespace(rule_tree, problem, proposition, theorem):
    _, _, proofs = rule_tree
    path = proof_path(proofs, 'Reduction', 'SampleFactor')
    if theorem != 'sound':
        registry = path.parent.parent / 'All.lean'
        registry.write_text(registry.read_text().replace('Rules.SampleFactor.sound', f'Rules.SampleFactor.{theorem}'))
    path.write_text(path.read_text().replace('sound : rule.Sound', f'{theorem} : {proposition}'))
    assert list(lint.check(proofs)) == [
        f'proofs/Marble/Rules/Reduction/SampleFactor.lean: Marble.Rules.SampleFactor.{theorem} '
        'must prove Rule.Sound for a rule declared in Marble.Rules.SampleFactor',
    ], problem


def test_registered_theorem_must_be_declared_in_its_proof_file(rule_tree):
    _, _, proofs = rule_tree
    registry = proof_path(proofs, 'Reduction', 'SampleFactor').parent.parent / 'All.lean'
    registry.write_text(registry.read_text().replace('  ]', '    ⟨_, Rules.SampleFactor.other_sound⟩,\n  ]'))
    assert list(lint.check(proofs)) == [
        'proofs/Marble/Rules/Reduction/SampleFactor.lean: '
        'expected a declaration of the registered theorem Marble.Rules.SampleFactor.other_sound',
    ]


@pytest.mark.parametrize('namespaces', [
    ['Marble.Rules.SampleFactor'],
    ['Marble.Rules', 'SampleFactor'],
    ['Marble', 'Rules', 'SampleFactor'],
])
@pytest.mark.parametrize('proposition', [
    'rule.Sound',
    'Marble.Rules.SampleFactor.rule.Sound',
    '_root_.Marble.Rules.SampleFactor.rule.Sound',
    'Rule.Sound\n  rule',
])
def test_lean_proof_inside_full_active_namespace(rule_tree, namespaces, proposition):
    _, _, proofs = rule_tree
    path = proof_path(proofs, 'Reduction', 'SampleFactor')
    path.write_text(''.join(f'namespace {name}\n' for name in namespaces) +
                    'section\ndef rule : Rule where\n'
                    f'theorem sound : {proposition} := proof\nend\n' +
                    ''.join(f'end {name}\n' for name in reversed(namespaces)))
    assert list(lint.check(proofs)) == []


SAME_RULE_AS_OTHER_CASE = (
    'proofs/Marble/Rules/Reduction/SampleFactor.lean: Marble.Rules.SampleFactor.sound proves '
    'Marble.Rules.SampleFactor.rule, which is the registered rule Marble.Rules.OtherCase.rule (proved by '
    'Marble.Rules.OtherCase.sound) under another name: a new rule changes the sides or the side condition of the rules '
    'it reuses')


def write_sample_factor(proofs, definitions, theorems='theorem sound : rule.Sound := Marble.Rules.OtherCase.sound'):
    path = proof_path(proofs, 'Reduction', 'SampleFactor')
    path.write_text('namespace Marble.Rules.SampleFactor\n' + '\n'.join(definitions) + '\n' + theorems + '\n'
                    'end Marble.Rules.SampleFactor\n')


@pytest.mark.parametrize('definitions', [
    ['noncomputable def rule : Rule := Marble.Rules.OtherCase.rule'],
    ['def rule : Rule := _root_.Marble.Rules.OtherCase.rule'],
    ['def rule : Marble.Rule :=\n  @Rules.OtherCase.rule'],
    ['def rule : Rule := (OtherCase.rule)'],
    ['def rule : Rule := { Marble.Rules.OtherCase.rule with name := "sample factor" }'],
    ['def rule : Rule := { OtherCase.rule with\n  name := "sample factor" }'],
    ['def renamed : Rule := Marble.Rules.OtherCase.rule', 'def rule : Rule := renamed'],
    ['def rule : Rule := id Marble.Rules.OtherCase.rule'],
    ['def rule : Rule := by exact Marble.Rules.OtherCase.rule'],
    ['def rule : Rule := id (by exact (OtherCase.rule))'],
    ['def rule : Rule :=\n  let original := Marble.Rules.OtherCase.rule\n  original'],
    ['def rule : Rule where\n  name := "sample factor"\n  Inst := Marble.Rules.OtherCase.rule.Inst\n'
     '  lhs := Marble.Rules.OtherCase.rule.lhs\n  rhs := Marble.Rules.OtherCase.rule.rhs\n'
     '  side := Marble.Rules.OtherCase.rule.side'],
    ['def rule : Rule where\n  name := "sample factor"\n  Inst := OtherCase.rule.Inst\n  lhs θ := OtherCase.rule.lhs θ\n'
     '  rhs := OtherCase.rule.rhs\n  side θ ρ := OtherCase.rule.side θ ρ'],
    ['def rule : Rule := { Marble.Rules.OtherCase.rule with side := Marble.Rules.OtherCase.rule.side }'],
    ['@[irreducible] def rule : Rule := Marble.Rules.OtherCase.rule'],
], ids=['qualified', 'root', 'explicit', 'relative', 'renamed by an update', 'renamed by a multi-line update',
        'through a local rename', 'through id', 'by exact', 'through id and by exact', 'a let-bound name',
        'a copy of every field', 'a copy of every field, eta-expanded', 'every updated field its own', 'irreducible'])
def test_the_registered_rule_under_another_name_is_refused(rule_tree, definitions):
    _, _, proofs = rule_tree
    write_sample_factor(proofs, definitions)
    assert list(lint.check(proofs)) == [SAME_RULE_AS_OTHER_CASE]


@pytest.mark.parametrize('definitions', [
    ['noncomputable def rule : Rule := Marble.Rules.OtherCase.rule.transpose'],
    ['noncomputable def rule : Rule := OtherCase.rule.transpose'],
    ['noncomputable def rule : Rule := Rule.transpose Marble.Rules.OtherCase.rule'],
    ['def rule : Rule := { Marble.Rules.OtherCase.rule with side := fun _ _ => False }'],
    ['def rule : Rule := { Marble.Rules.OtherCase.rule with\n  name := "sample factor"\n'
     '  side θ ρ := Marble.Rules.OtherCase.rule.side θ ρ ∧ (θ, ρ).1 = θ }'],
    ['def rule : Rule where\n  name := "sample factor"\n  Inst := Marble.Rules.OtherCase.rule.Inst\n'
     '  lhs := Marble.Rules.OtherCase.rule.lhs\n  rhs := Marble.Rules.OtherCase.rule.rhs\n'
     '  side θ ρ := Marble.Rules.OtherCase.rule.side θ ρ ∧ True'],
    ['def rule : Rule := Marble.Rules.OtherCase.helper'],
    ['def rule : Rule where\n  Inst := Marble.Rules.OtherCase.rule.Inst\n  lhs := Marble.Rules.OtherCase.rule.lhs\n'
     '  rhs := Marble.Rules.OtherCase.rule.rhs\n  side := Marble.Rules.OtherCase.helper.side'],
    ['def rule : Rule := { Marble.Rules.OtherCase.rule with side := Marble.Rules.OtherCase.helper.side }'],
], ids=['transposed', 'transposed, relative', 'transposed by a call', 'another side condition',
        'renamed with another side condition', 'parts reused with a stronger side condition',
        'an unregistered rule of another namespace', 'fields copied from two rules', 'a field updated from another rule'])
def test_a_rule_that_changes_a_registered_rule_is_a_rule_of_its_own(rule_tree, definitions):
    _, _, proofs = rule_tree
    other = proof_path(proofs, 'Reduction', 'OtherCase')
    other.write_text(other.read_text().replace('end Marble', 'def helper : Rule where\nend Marble'))
    write_sample_factor(proofs, definitions)
    assert list(lint.check(proofs)) == []


@pytest.mark.parametrize('forward', ['base', 'SampleFactor.base', 'Marble.Rules.SampleFactor.base',
                                     '_root_.Marble.Rules.SampleFactor.base', '{ base with name := "sample factor" }',
                                     'make_rule "sample factor"', 'placeholder'])
def test_a_local_name_for_an_unregistered_rule_is_a_rule_of_its_own(rule_tree, forward):
    _, _, proofs = rule_tree
    write_sample_factor(proofs, ['def base : Rule where\n  name := "sample factor"', f'def rule : Rule := {forward}'],
                        'theorem sound : rule.Sound := proof')
    assert list(lint.check(proofs)) == []


def test_a_rule_registered_by_two_theorems_is_refused_once(rule_tree):
    _, _, proofs = rule_tree
    write_sample_factor(proofs, ['def rule : Rule where'],
                        'theorem sound : rule.Sound := proof\ntheorem variant_sound : rule.Sound := proof')
    registry = proof_path(proofs, 'Reduction', 'SampleFactor').parent.parent / 'All.lean'
    registry.write_text(registry.read_text().replace('  ]', '    ⟨_, Rules.SampleFactor.variant_sound⟩,\n  ]'))
    assert list(lint.check(proofs)) == [
        'proofs/Marble/Rules/Reduction/SampleFactor.lean: Marble.Rules.SampleFactor.rule is registered twice, by '
        'Marble.Rules.SampleFactor.sound and Marble.Rules.SampleFactor.variant_sound: register a rule once',
    ]


def test_a_registered_local_rule_under_another_registered_name_is_refused(rule_tree):
    _, _, proofs = rule_tree
    write_sample_factor(proofs, ['def base : Rule where', 'def rule : Rule := base'],
                        'theorem sound : rule.Sound := proof\ntheorem base_sound : base.Sound := proof')
    registry = proof_path(proofs, 'Reduction', 'SampleFactor').parent.parent / 'All.lean'
    registry.write_text(registry.read_text().replace('  ]', '    ⟨_, Rules.SampleFactor.base_sound⟩,\n  ]'))
    assert list(lint.check(proofs)) == [
        'proofs/Marble/Rules/Reduction/SampleFactor.lean: Marble.Rules.SampleFactor.sound proves '
        'Marble.Rules.SampleFactor.rule, which is the registered rule Marble.Rules.SampleFactor.base (proved by '
        'Marble.Rules.SampleFactor.base_sound) under another name: a new rule changes the sides or the side condition '
        'of the rules it reuses',
    ]


@pytest.mark.parametrize('nested', [False, True], ids=['dotted', 'nested'])
def test_a_proof_file_in_either_namespace_spelling(nested):
    name = 'ConstantExtraction'
    source = (Path(__file__).resolve().parents[1] / 'proofs/Marble/Rules/Reduction' / f'{name}.lean').read_text()
    if nested:
        source = source.replace(f'namespace Marble.Rules.{name}',
                                f'namespace Marble\nnamespace Rules\nnamespace {name}')
        source = source.replace(f'end Marble.Rules.{name}', f'end {name}\nend Rules\nend Marble')
    assert lint.lean_soundness_theorems(lint.lean_code(source), f'Marble.Rules.{name}') == (True, {'sound': True})


def test_ownership_and_proof_file_names(rule_tree):
    normalize, _, proofs = rule_tree
    source = normalize / 'Host.cpp'
    source.write_text('// SampleFactor is a declaration\n')
    assert list(lint.check(proofs)) == []
    source.write_text('auto specific = SampleFactor{};\n')
    assert 'names SampleFactor outside' in '\n'.join(lint.check(proofs))
    source.write_text('auto specific = "sample factor";\n')
    assert 'names SampleFactor outside' in '\n'.join(lint.check(proofs))
    source.unlink()
    proof_path(proofs, 'Reduction', 'SampleFactor').unlink()
    proof_path(proofs, 'Reduction', 'OtherCase').unlink()
    assert sorted(lint.check(proofs)) == [
        'proofs/Marble/Rules/Reduction/OtherCase.lean: missing Lean proof file',
        'proofs/Marble/Rules/Reduction/SampleFactor.lean: missing Lean proof file',
    ]


def test_only_the_typed_list_and_rule_dependencies_may_refer_to_a_rule(rule_tree):
    normalize, rules, proofs = rule_tree
    other = rules / 'OtherCase.h'
    other.write_text('struct OtherCase : Rule<"other case"> { using waits_for = Or<SampleFactor>; };\n')
    assert list(lint.check(proofs)) == []
    other.write_text(other.read_text() + 'auto special = SampleFactor{};\n')
    assert 'OtherCase.h names SampleFactor outside' in '\n'.join(lint.check(proofs))
    other.write_text('struct OtherCase : Rule<"other case"> {};\n')
    registry = normalize / 'ReductionRules.h'
    registry.write_text(registry.read_text() + 'auto special = SampleFactor{};\n')
    assert 'ReductionRules.h names SampleFactor outside' in '\n'.join(lint.check(proofs))


@pytest.mark.parametrize('header', ['FormulaLibrary.h', 'Helpers.h', 'Language.h'])
@pytest.mark.parametrize('declaration', [
    'bool is_partitioned(Formula formula);\n',
    'inline bool is_partitioned(Formula formula) { return !formula.empty(); }\n',
])
def test_shared_helpers_need_distinct_headers(rule_tree, declaration, header):
    normalize, rules, proofs = rule_tree
    library = normalize / 'Declarations' / header
    library.parent.mkdir()
    library.write_text(declaration)
    sample = rules / 'SampleFactor.h'
    sample.write_text(f'#include "Normalize/Declarations/{header}"\n'
                      'struct SampleFactor : Rule<"sample factor"> {\n'
                      '  bool when() const {\n'
                      '    const auto first = &is_partitioned; const auto second = &is_partitioned;\n'
                      '    return first == second;\n'
                      '  }\n'
                      '};\n')
    assert 'used by 1 rule headers' in '\n'.join(lint.check(proofs))
    other = rules / 'OtherCase.h'
    other.write_text('struct OtherCase : Rule<"other case"> {\n'
                     '  bool when() const {\n'
                     '    // is_partitioned(value)\n'
                     '    /* is_partitioned(value) */\n'
                     '    constexpr auto example = "is_partitioned(value)";\n'
                     '    constexpr auto raw = R"cpp(\nis_partitioned(value)\n)cpp";\n'
                     '    return example == raw;\n'
                     '  }\n'
                     '};\n')
    assert 'used by 1 rule headers' in '\n'.join(lint.check(proofs))
    other.write_text('struct OtherCase : Rule<"other case"> {\n'
                     '  bool when() const { return &is_partitioned != nullptr; }\n'
                     '};\n')
    assert list(lint.check(proofs)) == []


def test_an_exploration_declaration_has_the_same_ownership_and_proof_checks(rule_tree):
    normalize, _, proofs = rule_tree
    saturate = normalize.with_name('Saturate')
    rules = saturate / 'Rules'
    rules.mkdir(parents=True)
    (rules / 'AnAlternative.h').write_text('struct AnAlternative : Rule<"an alternative"> {};\n')
    (saturate / 'ExplorationRules.h').write_text('using ExplorationRules = RuleList<AnAlternative>;\n')
    assert list(lint.check(proofs)) == ['proofs/Marble/Rules/Exploration/AnAlternative.lean: missing Lean proof file']
    write_proof(proofs, 'Exploration', 'AnAlternative', theorem='variant_sound')
    assert list(lint.check(proofs)) == []
    (saturate / 'Host.cpp').write_text('auto specific = AnAlternative{};\n')
    assert 'names AnAlternative outside' in '\n'.join(lint.check(proofs))


def test_rules_can_compose_by_name(rule_tree):
    _, rules, proofs = rule_tree
    (rules / 'OtherCase.h').write_text(
        'struct OtherCase : Rule<"other case"> { auto rhs() const { return rewritten_by<SampleFactor>(term); } };\n'
    )
    assert list(lint.check(proofs)) == []

def test_general_compiler_helpers_can_be_shared_with_the_host(rule_tree):
    normalize, rules, proofs = rule_tree
    (normalize / 'Helpers.h').write_text('bool is_partitioned(Formula formula);\n')
    (normalize / 'Helpers.cpp').write_text('bool is_partitioned(Formula formula) { return formula.empty(); }\n')
    (rules / 'SampleFactor.h').write_text(
        '#include "Normalize/Helpers.h"\n'
        'struct SampleFactor : Rule<"sample factor"> {\n'
        '  bool when() const { return &is_partitioned != nullptr; }\n'
        '};\n')
    host = normalize / 'Host.cpp'
    host.write_text('// is_partitioned(value)\n')
    assert 'used by 1 rule headers' in '\n'.join(lint.check(proofs))
    host.write_text('bool host() { return is_partitioned(value); }\n')
    assert list(lint.check(proofs)) == []


@pytest.mark.parametrize('operation', ['rewritten_by', 'applies'])
def test_named_composition_may_refer_to_another_rule(rule_tree, operation):
    normalize, rules, proofs = rule_tree
    adapter = normalize / 'RuleAdapter.h'
    adapter.write_text(f'template <class Rule> bool {operation}(Scope& scope) {{ return false; }}\n')
    editor = rules / 'OtherCase.h'
    editor.write_text('#include "Normalize/RuleAdapter.h"\n'
                      'struct OtherCase : Rule<"other case"> {\n'
                      f'  auto rhs() const {{ return {operation}<SampleFactor>(body); }}\n'
                      '};\n')
    assert list(lint.check(proofs)) == []
    host = normalize / 'Host.cpp'
    host.write_text(f'auto rhs() {{ return {operation}<SampleFactor>(body); }}\n')
    assert 'Host.cpp names SampleFactor outside' in '\n'.join(lint.check(proofs))


def test_rule_rejects_a_callback_even_when_it_names_a_static_helper(rule_tree):
    _, rules, proofs = rule_tree
    header = rules / 'OtherCase.h'
    source = (
        'struct OtherCase : Rule<"other case"> {\n'
        '  Formula input;\n'
        '  static bool eligible(const Formula &input, const Formula &part) { return contains(input, part); }\n'
        '  bool when() const {\n'
        '    return !largest_subformulas_of(input, bind_leading_arguments<&eligible>(input)).empty();\n'
        '  }\n'
        '};\n'
    )
    header.write_text(source)
    assert any('pass a pattern or condition' in finding for finding in lint.check(proofs))


@pytest.mark.parametrize(('source', 'finding'), [
    ('bool when(const Match &match) const;', 'compiler match state'),
    ('static bool lhs(Scope &scope);', 'compiler match state'),
    ('auto rhs(const Redex &redex) const;', 'compiler match state'),
    ('mlir::FailureOr<bool> when() const;', 'MLIR result'),
    ('mlir::LogicalResult rhs() const;', 'MLIR result'),
    ('bool when() { MARBLE_CHECK_OK(check()); return true; }', 'failure macro'),
    ('bool when() { MARBLE_CHECK(answer, check()); return answer; }', 'failure macro'),
    ('auto rhs() { return math::formula(arena, term); }', 'direct exact math'),
    ('auto rhs(Build &build) { return build.comp(shape, row, column, entry); }', 'direct builder'),
    ('auto rhs() { return match.build().formula(entry); }', 'direct builder'),
    ('auto rhs() { return entry.expression()->operands; }', 'declaration internals'),
    ('bool when() { llvm::SmallVector<Formula> pending; return true; }', 'mutable container'),
    ('bool when() { std::vector<Formula> worklist; return true; }', 'mutable container'),
    ('bool when() { while (!frames.empty()) frames.pop_back(); return true; }', 'match the parts'),
])
def test_rule_headers_reject_compiler_machinery(rule_tree, source, finding):
    _, rules, proofs = rule_tree
    (rules / 'OtherCase.h').write_text(
        'struct OtherCase : Rule<"other case"> {\n' + source + '\n};\n'
    )
    assert any(finding in result and 'OtherCase.h:2' in result for result in lint.check(proofs))


def test_lint_accepts_declarative_helpers_and_ignores_non_code(rule_tree):
    _, rules, proofs = rule_tree
    (rules / 'OtherCase.h').write_text(
        """struct OtherCase : Rule<"other case"> {
        // MARBLE_CHECK(ignored, math::formula(arena, term))
        Formula input;
        auto lhs() const { return entry_comprehension(input); }
        auto rhs() const {
          return entry_comprehension(sum(where(summands_of(input), depends_on(row))));
        }
        bool when() const { return !input.empty(); }
        };"""
    )
    assert list(lint.check(proofs)) == []


@pytest.mark.parametrize(('source', 'finding'), [
    ('unsigned remembered = 0;', 'declare each data member as a placeholder'),
    ('Each<unsigned> remembered;', 'declare each data member as a placeholder'),
    ('private: Formula entry;', 'access specifier'),
    ('auto rhs() { return entry_comprehension(entry); }', 'declare rhs() const with no parameters'),
    ('auto lhs(Formula &entry) const { return entry_comprehension(entry); }', 'declare lhs() const with no parameters'),
    ('[[nodiscard]] bool ready() { return true; }', 'declare the member helper static or const'),
    ('bool when() const { return [&] { return true; }(); }', 'lambda'),
    ('bool when() const { return [answer = true] { return answer; }(); }', 'lambda'),
    ('bool when() const { return [answer = values[0]] { return answer; }(); }', 'lambda'),
    ('bool when() const { return []<class T>(T value) { return value; }(true); }', 'lambda'),
    ('bool when() const { return permits(entry); }', 'declare permits as a helper'),
    ('Formula entry{where<&permits>(entry)};', 'pass a pattern or condition'),
    ('Formula factor; bool when() const { return can_be_written_as(factor, bracket(factor)); }',
     'write the proof pattern with anonymous placeholders'),
    ('template <class P> requires (sizeof(P) > 0) auto readiness() { return true; }',
     'declare the member helper static or const'),
    ('struct Cached { Formula entry; };', 'derive case Cached from Case or another case'),
    ('struct Unused : Case { Formula entry; };', 'select or compose case Unused by name'),
])
def test_declarations_allow_only_their_language(rule_tree, source, finding):
    _, rules, proofs = rule_tree
    (rules / 'OtherCase.h').write_text(
        'struct OtherCase : Rule<"other case"> {\n' + source + '\n};\n'
    )
    assert any(finding in result and 'OtherCase.h:2' in result for result in lint.check(proofs))


def test_shared_case_bases_and_composition_only_cases(rule_tree):
    _, rules, proofs = rule_tree
    (rules / 'OtherCase.h').write_text(
        """struct OtherCase : Rule<"other case"> {
          struct Bound : Case {
            Formula entry;
            bool eligible() const { return !entry.empty(); }
          };
          struct Main : Bound {
            auto lhs() const { return entry_comprehension(entry); }
            auto rhs() const { return rewritten_by<Helper>(entry_comprehension(entry)); }
            bool when() const { return eligible(); }
          };
          struct Helper : Bound {
            auto lhs() const { return entry_comprehension(entry); }
            auto rhs() const { return entry_comprehension(entry + 1); }
          };
          using cases = Cases<Main>;
        };"""
    )
    assert list(lint.check(proofs)) == []


def test_single_user_check_includes_unincluded_declaration_apis(rule_tree):
    normalize, rules, proofs = rule_tree
    library = normalize / 'Declarations' / 'Language.h'
    library.parent.mkdir()
    library.write_text('bool is_partitioned(Formula formula);\n')
    (rules / 'SampleFactor.h').open('a').write('bool first() { return is_partitioned(value); }\n')
    assert any('Language.h declares is_partitioned, used by 1' in finding for finding in lint.check(proofs))



def test_a_typed_summand_loop_is_rejected(rule_tree):
    _, rules, proofs = rule_tree
    (rules / 'OtherCase.h').write_text(
        '''struct OtherCase : Rule<"other case"> {
          static Formula peel(const Formula &entry) {
            std::vector<Formula> parts;
            for (std::vector<Formula> pending = summands_of(entry); !pending.empty();) {
              const Formula part = pending.back();
              pending.pop_back();
              parts.push_back(part);
            }
            return sum(parts);
          }
        };'''
    )
    assert any('match the parts' in finding for finding in lint.check(proofs))


def test_formerly_exempt_headers_obey_the_declaration_lint(rule_tree):
    normalize, rules, proofs = rule_tree
    write_proof(proofs, 'Reduction', 'ScaleFloating')
    (normalize / 'ReductionRules.h').write_text('using ReductionRules = RuleList<SampleFactor, OtherCase, ScaleFloating>;\n')
    header = rules / 'ScaleFloating.h'
    header.write_text(
        'struct ScaleFloating : Rule<"scale floating"> {\n'
        'private:\n  Matrix body;\n'
        '  auto rhs() const { return body; }\n'
        '};\n'
    )
    assert any('remove the access specifier' in finding for finding in lint.check(proofs))

    header.write_text('struct ScaleFloating : Rule<"scale floating"> { Matrix body; };\n')
    assert list(lint.check(proofs)) == []
    (normalize / 'Host.cpp').write_text('auto specific = ScaleFloating{};\n')
    assert any('names ScaleFloating outside' in finding for finding in lint.check(proofs))


def test_unlisted_headers_must_declare_their_rules(rule_tree):
    _, rules, proofs = rule_tree
    header = rules / 'SampleFactor.h'
    header.write_text('struct SampleFactor { static constexpr std::string_view name = "sample factor"; };\n')
    assert any('derive from Rule<"rule name">' in finding for finding in lint.check(proofs))
    header.write_text('struct SampleFactor {};\n')
    assert any('has no rule declaration' in finding for finding in lint.check(proofs))
    header.write_text('struct SampleFactor : Rule<SampleFactor, "sample factor"> {};\n')
    assert any('has no rule declaration' in finding for finding in lint.check(proofs))


def test_declare3_exception_cannot_be_inherited_by_another_header(rule_tree):
    _, rules, proofs = rule_tree
    (rules / 'SampleFactor.h').write_text(
        'struct SampleFactor : Rule<"sample factor"> { auto rhs() const { return written_order(body); } };\n')
    assert any('declare written_order as a helper' in finding for finding in lint.check(proofs))


@pytest.mark.parametrize('call', [
    'return rewritten_by<SampleFactor>(body, Cases<Chosen>{});',
    'return applies<SampleFactor>(body, Cases<Chosen>{});',
])
def test_case_selected_by_an_explicit_composition_argument(rule_tree, call):
    _, rules, proofs = rule_tree
    (rules / 'OtherCase.h').write_text(
        'struct OtherCase : Rule<"other case"> {\n'
        '  struct Chosen : Case {};\n'
        f'  auto rhs() const {{ {call} }}\n'
        '};\n'
    )
    assert list(lint.check(proofs)) == []


def test_unused_case_cannot_be_selected_by_a_bare_cases_expression(rule_tree):
    _, rules, proofs = rule_tree
    (rules / 'OtherCase.h').write_text(
        'struct OtherCase : Rule<"other case"> {\n'
        '  struct Unused : Case {};\n'
        '  auto rhs() const { (void)Cases<Unused>{}; return body; }\n'
        '};\n'
    )
    assert any('select or compose case Unused by name' in finding for finding in lint.check(proofs))


def test_rule_names_can_be_imported_for_composition_and_case_inheritance(rule_tree):
    _, rules, proofs = rule_tree
    (rules / 'SampleFactor.h').write_text(
        'struct SampleFactor : Rule<"sample factor"> { struct Main : Case {}; using cases = Cases<Main>; };\n')
    other = rules / 'OtherCase.h'
    other.write_text('using normalize::SampleFactor;\n'
                     'struct OtherCase : Rule<"other case"> {\n'
                     '  struct Child : SampleFactor::Main {}; using cases = Cases<Child>;\n};\n')
    assert list(lint.check(proofs)) == []
    other.write_text(other.read_text().replace('SampleFactor::Main', 'SampleFactor::Unknown'))
    assert any('names SampleFactor outside' in finding for finding in lint.check(proofs))


@pytest.mark.parametrize('outside', [
    'inline int compute() { return std::puts("outside"); }',
    'inline int remembered = std::puts("outside");',
])
@pytest.mark.parametrize('position', ['before', 'after'])
def test_declarations_reject_code_outside_the_rule(rule_tree, outside, position):
    _, rules, proofs = rule_tree
    declaration = 'struct OtherCase : Rule<"other case"> { Formula entry; };'
    lines = [outside, declaration] if position == 'before' else [declaration, outside]
    (rules / 'OtherCase.h').write_text('namespace marble::normalize {\n' + '\n'.join(lines) + '\n}\n')
    line = lines.index(outside) + 2
    assert any(f"OtherCase.h:{line}: error: rule 'other case': keep code inside the rule declaration."
               in finding for finding in lint.check(proofs))


@pytest.mark.parametrize(('header_text', 'registry', 'sentence'), HEADER_CASES['invalid'])
def test_both_lint_modes_reject_an_invalid_registered_declaration(rule_tree, monkeypatch, capsys,
                                                            header_text, registry, sentence):
    normalize, rules, proofs = rule_tree
    header = rules / 'SampleFactor.h'
    if header_text:
        header.write_text(header_text.format(declaration=header.read_text()))
    if registry:
        (normalize / 'ReductionRules.h').write_text(f'using ReductionRules = {registry};\n')
    for arguments in (['--header', str(header)], [str(proofs)]):
        monkeypatch.setattr('sys.argv', ['check_rule_declarations.py', *arguments])
        assert lint.main() == 1
        out, error = capsys.readouterr()
        assert f"rule 'sample factor': {sentence}" in out + error


@pytest.mark.parametrize('members', HEADER_CASES['valid'])
@pytest.mark.parametrize('stage', ['SampleFactor', 'WithGuardedQuotients<SampleFactor>'])
def test_both_lint_modes_accept_registered_declaration_forms(rule_tree, monkeypatch, capsys, members, stage):
    normalize, rules, proofs = rule_tree
    header = rules / 'SampleFactor.h'
    header.write_text(f'struct SampleFactor : Rule<"sample factor"> {{ {members} }};\n')
    (normalize / 'ReductionRules.h').write_text(
        f'using Group = RuleList<{stage}, OtherCase>; using ReductionRules = RuleList<Group>;\n')
    for arguments in (['--header', str(header)], [str(proofs)]):
        monkeypatch.setattr('sys.argv', ['check_rule_declarations.py', *arguments])
        assert lint.main() == 0
        assert 'error:' not in ''.join(capsys.readouterr())


def test_approved_axis_order_predicate_can_have_one_caller(rule_tree):
    normalize, rules, proofs = rule_tree
    library = normalize / 'Declarations' / 'Language.h'
    library.parent.mkdir()
    library.write_text('bool in_axis_order(const Formula &entry);\n')
    (rules / 'SampleFactor.h').write_text(
        'struct SampleFactor : Rule<"sample factor"> {'
        ' Formula entry; bool when() const { return in_axis_order(entry); } };\n')
    assert list(lint.check(proofs)) == []


def test_final_typed_options_keep_the_lean_proof_check(rule_tree):
    _, rules, proofs = rule_tree
    (rules / 'SampleFactor.h').write_text(
        '#include "Normalize/Declarations/Rule.h"\n'
        'struct Alternative : Case {};\n'
        'struct SampleFactor : Rule<"sample factor", Cases<Alternative>, WaitsFor<OtherCase>> {};\n')
    assert list(lint.check(proofs)) == []
    proof_path(proofs, 'Reduction', 'SampleFactor').unlink()
    assert list(lint.check(proofs)) == ['proofs/Marble/Rules/Reduction/SampleFactor.lean: missing Lean proof file']


@pytest.mark.parametrize('head', [
    'struct SampleFactor final : Rule<"sample factor">',
    'struct SampleFactor : public Rule<"sample factor">',
    'class SampleFactor final : public Rule<"sample factor">',
    'struct SampleFactor : marble::declaration::Rule<"sample factor", WaitsFor<OtherCase>>',
])
@pytest.mark.parametrize('include', ['Normalize/Declarations/Rule.h', 'SharedAuthorAPI.h'])
def test_every_spelling_of_a_registered_rule_keeps_the_lean_proof_check(rule_tree, head, include):
    _, rules, proofs = rule_tree
    (rules / 'SampleFactor.h').write_text(f'#include "{include}"\n{head} {{}};\n')
    assert ('SampleFactor', 'sample factor') in {(name, printed) for _, name, printed in lint.declarations()}
    proof_path(proofs, 'Reduction', 'SampleFactor').unlink()
    assert 'proofs/Marble/Rules/Reduction/SampleFactor.lean: missing Lean proof file' in list(lint.check(proofs))


def test_a_registered_rule_no_header_defines_is_one_finding_at_its_header(rule_tree):
    _, rules, proofs = rule_tree
    (rules / 'SampleFactor.h').write_text('template <class T> struct SampleOf : Rule<"sample factor"> {};\n'
                                          'using SampleFactor = SampleOf<int>;\n')
    # The header's own syntax findings are faults of their own; the missing declaration is reported once.
    assert [finding for finding in lint.check(proofs) if 'registered' in finding and 'SampleFactor' in finding] == [
        'compiler/lib/Normalize/Rules/SampleFactor.h: cannot read the name of registered rule SampleFactor',
    ]


def test_a_registered_rule_without_a_header_is_one_finding(rule_tree):
    _, rules, proofs = rule_tree
    (rules / 'SampleFactor.h').unlink()
    assert list(lint.check(proofs)) == [
        'SampleFactor: registered in a typed rule list, but no rule header defines it',
    ]
