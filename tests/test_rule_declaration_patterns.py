from pathlib import Path

import pytest

from check_rule_declarations import declaration_findings


@pytest.mark.parametrize('pattern_code', [
    'return can_be_written_as(factor, bracket(factor));',
    'const Matched<Formula> local; return can_be_written_as(factor, bracket(local));',
    'const Formula local; return can_be_written_as(factor, bracket(local));',
])
def test_named_slots_in_proof_patterns(pattern_code):
    header = Path('SampleFactor.h')
    source = ('struct SampleFactor : Rule<"sample factor"> { Matched<Formula> factor;'
              ' auto lhs() const { return entry_comprehension(factor); }'
              ' auto rhs() const { return entry_comprehension(factor); }'
              f' bool when() const {{ {pattern_code} }}'
              ' };')
    findings = list(declaration_findings(header, source, {'SampleFactor'}))
    assert any('write the proof pattern with anonymous placeholders or use matches to bind slots.' in error
               for error in findings), findings


@pytest.mark.parametrize(('setting', 'valid'), [('AlsoApply', True), ('OnlyAsWritten', True), ('int', False)])
def test_transpose_diagnostics(setting, valid):
    header = Path('SampleFactor.h')
    source = ('struct SampleFactor : Rule<"sample factor"> { Matched<Formula> entry;'
              ' auto lhs() const { return entry_comprehension(entry); }'
              ' auto rhs() const { return entry_comprehension(entry); }'
              f' using transpose = {setting};'
              ' };')
    findings = list(declaration_findings(header, source, {'SampleFactor'}))
    if valid:
        assert not findings, findings
    else:
        assert any('declare transpose as AlsoApply or OnlyAsWritten.' in item for item in findings), findings


@pytest.mark.parametrize('callback', [
    '&decide',
    'static_cast<bool (*)(const Formula &)>(&decide)',
])
def test_deleted_callback_gets_the_replacement_message(callback):
    header = Path('SampleFactor.h')
    source = ('struct SampleFactor : Rule<"sample factor"> {'
              f' Formula factor{{where<{callback}>(factor)}};'
              ' static bool decide(const Formula &) { return true; }'
              ' auto lhs() const { return entry_comprehension(factor); }'
              ' auto rhs() const { return entry_comprehension(factor); } };')
    findings = list(declaration_findings(header, source, {'SampleFactor'}))
    assert any('pass a pattern or condition in place of the callback.' in item for item in findings), findings


@pytest.mark.parametrize(('contents', 'diagnostic'), (
    ('using transpose = int;', 'declare transpose as AlsoApply or OnlyAsWritten.'),
    ('using transpose = OnlyAsWritten;', None),
    ('using transpose = AlsoApply;', None),
    ('Formula input{where< & decide >(row)}; static bool decide(const Formula &) { return true; }',
     'pass a pattern or condition in place of the callback.'),
    ('Formula input; static bool eligible(const Formula &part) { return !part.empty(); } '
     'bool when() const { return std::ranges::any_of(factors_of(input), &eligible); }',
     'match the parts or use a sum or product over them.'),
    ('Matched<Formula> capture; Formula source; '
     'bool when() const { const auto pattern = bracket(capture == Formula{}); '
     'return can_be_written_as(source, pattern); }',
     'write the proof pattern with anonymous placeholders or use matches to bind slots.'),
    ('Formula source; bool when() const { const auto pattern = bracket(Formula{} == Formula{}); '
     'return can_be_written_as(source, pattern); }', None),
))
def test_header_lint_enforces_patterns(contents, diagnostic):
    source = ('struct Review : Rule<"review"> {\n'
              '  Matrix lhs() const { return {}; } Matrix rhs() const { return {}; }\n'
              f'  {contents}\n'
              '};')
    findings = list(declaration_findings(Path('Review.h'), source, {'Review'}))
    if diagnostic:
        assert any(finding.endswith(diagnostic) for finding in findings), findings
    else:
        assert findings == []
