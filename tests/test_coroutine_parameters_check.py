"""tools/check_coroutine_parameters.py: a traversal coroutine (it starts suspended) that takes a view or a reference
that can bind a temporary is refused, with what to write instead; the same coroutine taking the value passes; the
repository holds no case outside its ledger (tests/ledger/coroutine_view_parameters.tsv)."""
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
CHECK = ROOT / 'tools' / 'check_coroutine_parameters.py'

PLANTED = {
    'array view': 'Traversal<mlir::LogicalResult> write(LowerContext &lx, llvm::ArrayRef<math::XId> parts) {\n'
                  '  co_return mlir::success();\n}\n',
    'string view': 'Traversal<bool> named(std::string_view name) { co_return name.empty(); }\n',
    'const reference': 'using Frame = TraversalFrame<int, bool>;\n'
                       'Frame walk(int k, const std::vector<int> &more) { co_return more.empty(); }\n',
    'rvalue reference': 'Traversal<bool> take(std::vector<int> &&items) { co_return items.empty(); }\n',
    'a lambda': 'void f() {\n  const auto step = [&](std::span<const int> xs) -> Traversal<bool> { co_return xs.empty(); };\n}\n',
    'a callable view': 'Traversal<bool> each(llvm::function_ref<bool(int)> test) { co_return test(0); }\n',
}
GOOD = ('Traversal<mlir::LogicalResult> write(LowerContext &lx, std::vector<math::XId> parts,\n'
        '                                     const_iterator_tag tag) {\n  co_return mlir::success();\n}\n'
        'bool plain(llvm::ArrayRef<int> xs) { return xs.empty(); }\n')


def run(*args):
    return subprocess.run([sys.executable, str(CHECK), *args], capture_output=True, text=True, timeout=60)


@pytest.mark.parametrize('name', sorted(PLANTED))
def test_a_planted_view_parameter_fails_the_check(tmp_path, name):
    planted = tmp_path / 'Planted.cpp'
    planted.write_text(PLANTED[name])
    done = run('--files', str(planted))
    assert done.returncode == 1, done.stdout
    assert 'take the parameter by value' in done.stdout


def test_the_same_coroutine_taking_values_passes(tmp_path):
    good = tmp_path / 'Good.cpp'
    good.write_text(GOOD)
    done = run('--files', str(good))
    assert done.returncode == 0, done.stdout


def test_the_repository_has_no_case_outside_its_ledger():
    done = run(str(ROOT))
    assert done.returncode == 0, done.stdout


# A `using Step = Traversal<...>` given in a class body of an included header is not read as a global name, which
# would refuse a function of another namespace returning its own Step (steps::Step) with a reference parameter.
HOLDER = ('namespace marble {\nclass Holder {\npublic:\n  using Step = Traversal<bool>;\n'
          '  Step walk(const std::vector<int> &xs);\n};\n'
          'struct Derived : Holder {\n  Step again(llvm::ArrayRef<int> xs);\n};\n}\n')


def test_a_class_scoped_alias_is_not_a_name_of_the_files_that_include_it(tmp_path):
    (tmp_path / 'Holder.h').write_text(HOLDER)
    other = tmp_path / 'Other.cpp'
    other.write_text('#include "Holder.h"\nnamespace steps {\nstruct Step {};\n'
                     'Step stepOf(const std::vector<int> &xs) { return {}; }\n}\n'
                     'steps::Step named(llvm::ArrayRef<int> xs) { return {}; }\n')
    done = run('--files', str(other))
    assert done.returncode == 0, done.stdout


def test_a_class_scoped_alias_is_read_in_class_bodies_and_member_definitions(tmp_path):
    holder = tmp_path / 'Holder.h'
    holder.write_text(HOLDER)
    done = run('--files', str(holder))
    assert done.returncode == 1 and 'walk' in done.stdout and 'again' in done.stdout, done.stdout
    member = tmp_path / 'Member.cpp'
    member.write_text('#include "Holder.h"\n'
                      'marble::Holder::Step marble::Holder::walk(const std::vector<int> &xs) { co_return xs.empty(); }\n')
    done = run('--files', str(member))
    assert done.returncode == 1 and 'walk' in done.stdout, done.stdout
