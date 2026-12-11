"""The names check (tools/check_names.py) can fail: a retired name, a paper, a venue or a person, an author's name or a
path of the machine, planted in a file, is reported, and the words it allows pass."""
import subprocess
import sys
from pathlib import Path

import pytest

CHECK = Path(__file__).resolve().parent.parent / 'tools' / 'check_names.py'


def run(tmp_path: Path, name: str, text: str) -> subprocess.CompletedProcess:
    (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / name).write_text(text)
    return subprocess.run([sys.executable, str(CHECK), str(tmp_path)], capture_output=True, text=True)


@pytest.mark.parametrize('name, text, found', [
    ('math/lib/Eval.cpp', 'Integer x = d1_mod(a, b);\n', '`d1_mod`'),
    ('frontend/eval.py', 'from marble_quantum.semantics.d1 import Evaluator\n', '`d1`'),
    ('docs/notes.md', 'D1 of the program, and T1.\n', '`D1`'),
    ('frontend/read.py', 'def read(link):\n    return link\n', 'the identifier `link`'),
    ('frontend/types.py', 'from marble_quantum.types.kinds import all_const\n', '`types.kinds`'),
    ('tools/run.sh', 'export MARBLE_FAULT=mod-sign\n', '`MARBLE_FAULT`'),
    ('frontend/semantics/d1.py', 'x = 1\n', 'the path has `d1`'),
])
def test_a_planted_name_fails(tmp_path, name, text, found):
    res = run(tmp_path, name, text)
    assert res.returncode == 1 and found in res.stdout, res.stdout


@pytest.mark.parametrize('name, call', [
    ('compiler/lib/new.cpp', 'llvm::report_fatal_error("fault");'),
    ('math/include/new.hpp', 'report_fatal_error ("fault");'),
    ('bindings/new.cpp', 'llvm_unreachable("fault");'),
    ('compiler/lib/Select/SearchOutcome.h',
     'llvm_unreachable("unknown unfinished-attempt reason");\n' * 3),
])
def test_unreviewed_process_exits_fail(tmp_path, name, call):
    result = run(tmp_path, name, call)
    assert result.returncode == 1 and 'located compiler fault' in result.stdout, result.stdout


@pytest.mark.parametrize("name, code, line", [
    ("compiler/include/NewDialect.td",
     "def Example {\n  string extraClassDeclaration = [{\n    void fail() { llvm::report_fatal_error(\"fault\"); }\n  }];\n}", 3),
    ("compiler/include/NewDialect.td",
     "def Example { code verifier = [{ return __builtin_trap(); }]; }", 1),
    ("compiler/lib/Normalize/BodyViews.cpp",
     "void readInput(bool unexpected) {\n  if (unexpected)\n    llvm_unreachable(\"a view of each kind\");\n}", 3),
    ("compiler/lib/Normalize/BodyViews.cpp",
     "mlir::FailureOr<std::vector<math::ExprId>> operandsOf(Queries &queries, math::ExprId e, View view) {\n"
     "  auto other = [] {\n    llvm_unreachable(\"a view of each kind\");\n  };\n  return {};\n}", 3),
    ("compiler/lib/Select/SearchOutcome.h",
     "struct Other {\n  [[nodiscard]] std::string adviceForReport() const {\n"
     "    llvm_unreachable(\"unknown unfinished-attempt reason\");\n  }\n};", 3),
    ("compiler/lib/Select/SearchOutcome.h",
     "inline std::string_view reasonText(UnfinishedReason reason) {\n  return {};\n}\n"
     "inline std::string_view other(UnfinishedReason reason) {\n"
     "  llvm_unreachable(\"unknown unfinished-attempt reason\");\n}", 5),
])
def test_generated_or_relocated_process_exits_fail(tmp_path, name, code, line):
    result = run(tmp_path, name, code)
    assert result.returncode == 1, result.stdout
    assert f"{name}:{line}:" in result.stdout and "located compiler fault" in result.stdout


@pytest.mark.parametrize('name, text', [
    ('compiler/lib/new.cpp', '// llvm_unreachable("fault");\nconst char *name = "report_fatal_error";'),
    ('bindings/new.cpp', '/* llvm::report_fatal_error("fault"); */'),
    ('compiler/lib/Normalize/BodyViews.cpp',
     'mlir::FailureOr<std::vector<math::ExprId>> operandsOf(Queries &queries, math::ExprId e, View view) {\n'
     '  llvm_unreachable("a view of each kind");\n}'),
    ('compiler/include/NewDialect.td',
     'def Example { code verifier = [{\n  // llvm::report_fatal_error("fault");\n'
     '  const char *call = "llvm_unreachable";\n}]; }'),
])
def test_reviewed_process_exits_and_mentions_pass(tmp_path, name, text):
    result = run(tmp_path, name, text)
    assert result.returncode == 0, result.stdout


@pytest.mark.parametrize('name, text', [
    ('tests/programs/stress/L/L1.mb', '# a chain of spins, each a link to the next\nparam n\n'),  # comments in programs
    ('tests/programs/stress/D/D1.mb', 'param n\n'),                                             # names of test cases
    ('math/lib/Sign.h', 'enum class SignKind { pos, neg };\n'),                                 # kind as a tag stays
    ('frontend/decide.py', 'atoms = e.atoms(Pow)  # check_names: allow (sympy\'s Expr.atoms)\n'),
    ('frontend/faults.py', "ACTIVE = os.environ.get('MARBLE_FAULT', '')\n"),                     # the front end's
])
def test_allowed_words_pass(tmp_path, name, text):
    res = run(tmp_path, name, text)
    assert res.returncode == 0, res.stdout


@pytest.mark.parametrize('name, text, found', [
    ('compiler/unittests/FusedCoreTest.cpp', "// Penuel's F2 (D3Q27)\n", '`Penuel`'),
    ('compiler/unittests/FusedCoreTest.cpp', 'TEST_F(FusedCoreTest, PenuelF2) {}\n', '`Penuel`'),  # in a test's name too
    ('tests/programs/corpus/L18.mb', "# L18: Kan and Symons's spinful Fermi-Hubbard model\n", '`Symons`'),
    ('docs/design.md', 'the inequality test (Sanders et al. 2019)\n', '`et al`'),
    ('docs/normal-form.md', 'as in arXiv:2405.01234\n', '`arXiv`'),
    ('math/lib/Gadgets.cpp', '// the adder of Phys. Rev. A 70\n', '`Phys. Rev`'),
    ('docs/cpp-notes/Mottonen.md', 'x\n', 'the path has `Mottonen`'),
])
def test_a_planted_citation_fails(tmp_path, name, text, found):
    res = run(tmp_path, name, text)
    assert res.returncode == 1 and found in res.stdout, res.stdout


BLOCK = ('# Eval table row 7. Pages are the PDF\'s.\n'
         '# Source: Penuel et al., arXiv:2406.06323v3: Lemma E.12 (p. 67) and Prop. E.13 (p. 68), in Phys. Rev.\n'
         '#   style; PRX too.\n'
         '# Reference alpha: 13312, Prop. E.13 (p. 68).\n'
         '# The quadratic collision tensor.\n')


def test_an_eval_programs_source_block_may_cite():
    """The block that opens an eval program cites its paper (where the matrix and the reference alpha are printed)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location('check_names', CHECK)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.source_block('eval/programs/lbm_d3q27_quadratic.mb', BLOCK.splitlines()) == 4


@pytest.mark.parametrize('name, text, found', [
    ('eval/programs/lbm_d3q27_quadratic.mb', BLOCK + 'param n\n', None),                    # the block alone: clean
    ('eval/programs/lbm_d3q27_quadratic.mb', BLOCK + '# as Penuel et al. write it\n', '`Penuel`'),  # below the block
    ('eval/programs/lbm_d3q27_quadratic.mb', 'param n\n' + BLOCK, '`Penuel`'),             # not opening the program
    ('eval/programs/lbm_d3q27_quadratic.mb', '# Source: Penuel et al.\n', '`Penuel`'),      # no rows line: no block
    ('eval/oracles.py', BLOCK, '`Penuel`'),                                                # another file of eval/
    ('tests/programs/corpus/L18.mb', BLOCK, '`Penuel`'),                                   # a program elsewhere
    ('eval/programs/sub/x.mb', BLOCK, '`Penuel`'),                                         # only the programs' folder
    ('eval/sources/carleman.py', '# Penuel et al., arXiv:2406.06323v3, Eq. 122\n', None),  # a check against the paper
    ('eval/sources/sub/x.py', '# Penuel et al.\n', '`Penuel`'),                           # only the checks' folder
    ('eval/sources/notes.md', '# Penuel et al.\n', '`Penuel`'),                           # only the checks' code
])
def test_a_citation_passes_only_where_a_program_is_checked_against_its_paper(tmp_path, name, text, found):
    res = run(tmp_path, name, text)
    if found is None:
        assert res.returncode == 0, res.stdout
    else:
        assert res.returncode == 1 and found in res.stdout, res.stdout


def committed(tmp_path: Path, author: str, mail: str) -> None:
    """tmp_path as a repository with one commit by author <mail>: the check reads its authors from `git log`."""
    git = ['git', '-C', str(tmp_path), '-c', f'user.name={author}', '-c', f'user.email={mail}']
    subprocess.run(['git', 'init', '-q', str(tmp_path)], check=True)
    (tmp_path / 'README.md').write_text('x\n')
    subprocess.run(git + ['add', 'README.md'], check=True)
    subprocess.run(git + ['commit', '-q', '-m', 'x'], check=True)


@pytest.mark.parametrize('name', ['compiler/lib/Select/Pricing.cpp', 'math/include/marble/math/Interval.h',
                                  'bindings/Module.cpp', 'frontend/marble_quantum/syntax/core_mlir.py', 'frontend/tools/fuzz.py',
                                  'frontend/tests/helpers.py', 'frontend/lib/pauli.mb', 'tools/check.sh',
                                  'tests/test_qasm.py', 'tests/programs/corpus/L01.mb', 'fuzz/fuzz_compile.cpp',
                                  'CONSTANTS.md', 'docs/REFUSALS.md', 'docs/design.md', 'README.md'])
@pytest.mark.parametrize('text', ["// as Lovelace's answer to question 48 says\n", 'ADA was asked\n',
                                  'mail ada.lovelace@example.org\n', 'the user alovelace\n'])
def test_an_authors_name_fails_anywhere(tmp_path, name, text):
    committed(tmp_path, 'Ada Lovelace', 'alovelace@example.org')
    res = run(tmp_path, name, text)
    assert res.returncode == 1 and "an author's name" in res.stdout, res.stdout


CITATION_BLOCK = ('If you use it, cite the paper:\n\n```bibtex\n@misc{lovelace1843notes,\n  title={Notes},\n'
                  '  author={Ada Lovelace},\n  eprint={1843.00001},\n  archivePrefix={arXiv},\n}\n```\n\n')


@pytest.mark.parametrize('name, text, found', [
    ('README.md', CITATION_BLOCK, None),                                                     # the citation names them
    ('docs/usage.md', CITATION_BLOCK, None),                                                 # in any document
    ('README.md', CITATION_BLOCK + 'Ada Lovelace wrote this part.\n', "an author's name"),   # after the block
    ('README.md', 'author={Ada Lovelace}\n', "an author's name"),                            # outside a block
    ('README.md', CITATION_BLOCK.replace('```bibtex', '```'), "an author's name"),           # a block of no BibTeX
    ('README.md', CITATION_BLOCK.replace('```bibtex', '```bibtex').replace('```\n\n', '\n\n') + 'as in arXiv\n',
     None),                                                                                  # unclosed: to the end
    ('frontend/cite.py', CITATION_BLOCK, "an author's name"),                                # in code: no exception
    ('README.md', CITATION_BLOCK.replace('}\n```', '  file={/Users/ada/notes.pdf},\n}\n```'), 'a path of the machine'),
    ('CITATION.cff', 'authors:\n  - family-names: Lovelace\n    given-names: Ada\njournal: arXiv preprint\n', None),
    ('CITATION.cff', 'url: /home/ada/notes\n', 'a path of the machine'),                     # the file: authors only
    ('README.md', '[![arXiv](https://img.shields.io/badge/arXiv-1843.00001-b31b1b.svg)](https://arxiv.org/abs/1843.00001)\n',
     '`arXiv`'),                                                                             # a link: the marker says so
    ('README.md', '[![arXiv](https://img.shields.io/badge/arXiv-1843.00001-b31b1b.svg)](https://arxiv.org/abs/1843.00001)'
     ' <!-- check_names: allow: the paper\'s link -->\n', None),
])
def test_the_repositorys_citation_names_its_authors_and_nowhere_else(tmp_path, name, text, found):
    """CITATION.cff and a fenced BibTeX block of a Markdown document name the paper's authors and where it appeared;
    the same words anywhere else fail, and a path of the machine fails even there."""
    committed(tmp_path, 'Ada Lovelace', 'alovelace@example.org')
    res = run(tmp_path, name, text)
    if found is None:
        assert res.returncode == 0, res.stdout
    else:
        assert res.returncode == 1 and found in res.stdout, res.stdout


@pytest.mark.parametrize('text', ['adalovelace and Adam are other words\n', 'a lovelaces\n', 'x\n'])
def test_other_words_than_the_authors_pass(tmp_path, text):
    committed(tmp_path, 'Ada Lovelace', 'alovelace@example.org')
    res = run(tmp_path, 'compiler/lib/Report.cpp', text)
    assert res.returncode == 0, res.stdout


@pytest.mark.parametrize('text', ['FRONTEND=/Users/someone/marble/frontend\n', '# see /home/someone/x.py\n',
                                  'loc("/private/tmp/run-1/L01.mb":1:1)\n', 'loc("/private/var/folders/ab/T/x.mb":1:1)\n',
                                  'loc("/var/folders/6h/x/T/tmp1/S2.mb":2:1)\n', 'C:\\Users\\someone\\x.py\n'])
def test_a_path_of_the_machine_fails(tmp_path, text):
    res = run(tmp_path, 'fuzz/compile-seeds/L01.txt', text)
    assert res.returncode == 1 and 'a path of the machine' in res.stdout, res.stdout


@pytest.mark.parametrize('text', ['mkdir -p /tmp/try && cd /tmp/try\n', 'gpg --dearmor -o /usr/share/keyrings/llvm.gpg\n',
                                  'COPY . /opt/marble\n', 'loc("tests/programs/corpus/L01.mb":1:1)\n'])
def test_a_path_of_the_repository_or_of_the_system_passes(tmp_path, text):
    res = run(tmp_path, 'tutorials/QUICKSTART.md', text)
    assert res.returncode == 0, res.stdout


@pytest.mark.parametrize('name, text', [
    ('compiler/lib/Construct/Fermions.cpp', '// the Jordan–Wigner map; the Schur test; a Gray code\n'),  # standard names
    ('math/lib/Powers.cpp', "// Newton's identities and Horner's rule\n"),
])
def test_standard_names_pass(tmp_path, name, text):
    res = run(tmp_path, name, text)
    assert res.returncode == 0, res.stdout


@pytest.mark.parametrize('name, text', [
    ('math/lib/Order.cpp', 'std::sort(v.begin(), v.end());\n'),
    ('compiler/lib/Select/Order.cpp', '  std::ranges::sort(members, less);\n'),
    ('compiler/lib/Saturate/EGraph.h', 'llvm::sort(nodes);\n'),
    ('bindings/PyPoly.cpp', 'std::ranges::stable_sort (terms, {}, &Term::key);\n'),
    ('math/lib/Order.cpp', '// src/*.cpp, then code\nstd::sort(v.begin(), v.end());\n'),  # a `/*` in a comment opens none
    ('math/lib/Order.cpp', 'const char *s = "/*";\nstd::sort(v.begin(), v.end());\n'),
    ('math/lib/Order.cpp', 'using std::sort;\nsort(v.begin(), v.end());\n'),
    ('math/lib/Order.cpp', 'std :: sort(v.begin(), v.end());\n'),
    ('compiler/lib/Saturate/EGraph.cpp', 'llvm::stable_sort(nodes, less);\n'),
    ('compiler/lib/Saturate/EGraph.cpp', 'llvm::array_pod_sort(ids.begin(), ids.end());\n'),
    ('math/lib/Order.cpp', 'qsort(base, n, sizeof(int), compare);\n'),
    ('compiler/lib/Certify/SymbolSup.cpp', 'std::priority_queue<Piece> open;\n'),
    ('math/lib/Recurrence.cpp', 'std::ranges::push_heap(cursors_, Later());\n'),
    ('math/lib/Recurrence.cpp', 'namespace rs = std::ranges;\nrs::sort(v);\n'),
])
def test_a_standard_sort_in_the_cpp_fails(tmp_path, name, text):
    """marble::sort and marble's heaps are the ones: the standard libraries' algorithms make different comparisons
    in every spelling."""
    res = run(tmp_path, name, text)
    assert res.returncode == 1 and ('marble::sort' in res.stdout or 'no alias' in res.stdout), res.stdout


@pytest.mark.parametrize('name, text', [
    ('math/lib/Order.cpp', 'marble::sort(v);\n'),
    ('math/lib/Order.cpp', '// unlike std::sort(v), it is stable\n'),
    ('compiler/lib/Report.cpp', 'out << "std::sort(";\n'),
    ('tools/eval.py', 'xs.sort()  # std::sort(\n'),
    ('frontend/marble_quantum/order.py', 'sorted(xs)\n'),
    ('math/lib/Order.cpp', 'const char *s = "/* no comment";\nmarble::sort(v);\n'),
    ('compiler/lib/Certify/SymbolSup.cpp', 'marble::PriorityQueue<Piece> open; // not std::priority_queue\n'),
    ('math/lib/Order.cpp', "const char c = '\\'';\nmarble::push_heap(v.begin(), v.end());\n"),
])
def test_marble_sort_and_mentions_pass(tmp_path, name, text):
    res = run(tmp_path, name, text)
    assert res.returncode == 0, res.stdout


@pytest.mark.parametrize('name, text', [
    ('compiler/lib/Select/Pricing.cpp', 'keep(wordsOf(sizeof(decltype(memo)::value_type)));\n'),
    ('compiler/lib/Select/ValueOrder.h', 'static constexpr std::uint64_t kWords = (sizeof (Value) + 7) / 8;\n'),
    ('compiler/lib/Normalize/Terms.cpp', 'ctx.keep_storage(alignof(Term) + out.capacity());\n'),
    ('compiler/lib/Saturate/Explore.cpp', 'kept += table.bucket_count();\n'),
    ('math/lib/Context.cpp', 'charge_storage(ctx, held . max_size ());\n'),
    ('bindings/PyCompile.cpp', 'const auto words = sizeof(Report);\n'),
    ('compiler/unittests/SkylineTest.cpp', 'words.keep_storage(kMembers * sizeof(SkylineMember));\n'),
])
def test_a_platform_size_in_the_cpp_fails(tmp_path, name, text):
    """What a compilation keeps is counted in words stated for each kind (Support/KeptWords.h), never by a type's bytes,
    alignment or a container's room: those differ between standard libraries, so the same compilation would take
    different steps on different platforms, in every spelling."""
    res = run(tmp_path, name, text)
    assert res.returncode == 1 and 'KeptWords.h' in res.stdout, res.stdout


@pytest.mark.parametrize('name, text', [
    ('compiler/lib/Select/Pricing.cpp', 'keep(kKeptWords<decltype(memo)::value_type>);\n'),
    ('compiler/lib/Construct/Anchored.h', 'static_assert(kComplications.size() <= 8 * sizeof(Bits), "a bit each");\n'),
    ('compiler/lib/Saturate/ExplorationDeclaration.h', 'return {.count = sizeof...(Cases)};\n'),
    ('compiler/lib/Select/Pricing.cpp', '// not wordsOf(sizeof(Tally)): the bytes differ between libraries\n'),
    ('compiler/lib/Compile/Report.cpp', 'out << "sizeof(";\n'),
    ('tools/measure.py', 'n = sys.getsizeof(x)  # sizeof(x)\n'),
    ('math/include/marble/math/TraversalStorage.h', 'return 2 + (bytes + padding - 1) / sizeof(Header);\n'),
])
def test_stated_words_layout_checks_and_mentions_pass(tmp_path, name, text):
    res = run(tmp_path, name, text)
    assert res.returncode == 0, res.stdout



@pytest.mark.parametrize('name, text', [
    ('compiler/lib/Select/ValueOrder.h', 'std::set<Value, Less> ordered_;\n'),
    ('compiler/lib/Select/ExactSelectionIndex.h', 'using Groups = std::map<math::XId, Blocks, ExactOrder>;\n'),
    ('math/lib/Order.cpp', 'std::multimap<std::pair<int, int>,\n              std::vector<int>, ByValue> m;\n'),
    ('compiler/lib/Select/Pricing.cpp', 'std :: map < Key , std::map<int, int> , decltype(less) > m(less);\n'),
    ('bindings/PyCompile.cpp', 'std::flat_set<XId, Exact> values;\n'),
    ('math/lib/Decide.cpp', 'std::ranges::lower_bound(terms, m, [&](MonomialId a, MonomialId b) { return a < b; });\n'),
    ('math/lib/Decide.cpp', 'std::lower_bound(v.begin(), v.end(), x, before);\n'),
    ('compiler/lib/Select/Order.cpp', 'std::ranges::merge(a, b, std::back_inserter(c), labelLess);\n'),
    ('compiler/lib/Select/Order.cpp', 'std::ranges::set_intersection(a, b, out, {}, [&](XId x) { return f(x); });\n'),
    ('compiler/lib/Select/Order.cpp', 'llvm::partition_point(values, [&](XId x) { return x.less(v); });\n'),
    ('math/lib/Powers.cpp', 'std::ranges::is_permutation(a, b, {}, {}, [&](std::size_t at) { return f[at]; });\n'),
    ('math/lib/Powers.cpp', 'std::ranges::upper_bound(xs.begin(), xs.end(), v, exactLess);\n'),
])
def test_a_comparison_given_to_a_library_order_fails(tmp_path, name, text):
    """An ordered container's comparison and a search's, merge's or set operation's are the code's own
    (marble/math/Searching.h): a standard library decides how many comparisons it makes, so a comparison of the caller's
    that charges would count differently on different platforms, in every spelling."""
    res = run(tmp_path, name, text)
    assert res.returncode == 1 and 'Searching.h' in res.stdout, res.stdout


@pytest.mark.parametrize('name, text', [
    ('compiler/lib/Select/Pricing.cpp', 'std::map<std::uint32_t, std::vector<RealizationRef>> frontiers_;\n'),
    ('compiler/lib/Select/Pricing.cpp', 'std::set<std::string, std::less<>> logs;\n'),
    ('math/lib/Order.cpp', 'std::map<int, int, std::greater<int>> descending;\n'),
    ('math/lib/Domain.cpp', 'std::ranges::lower_bound(minima_, param, std::less<>(), &Minimum::param);\n'),
    ('compiler/lib/Certify/Verdicts.cpp', 'std::ranges::lower_bound(c.claims, t, {}, &List::value_type::first);\n'),
    ('math/lib/Views.cpp', 'std::ranges::set_union(into.by, from.by, std::back_inserter(by));\n'),
    ('math/lib/Lowering.cpp', 'std::lower_bound(used.begin(), used.end(), k);\n'),
    ('compiler/lib/Circuit/GadgetsSweep.cpp', 'llvm::lower_bound(values, split);\n'),
    ('math/lib/Decide.cpp', 'marble::lower_bound(terms, m, before, &Term::monomial);\n'),
    ('compiler/lib/Select/ValueOrder.h', 'marble::OrderedTree<Value> ordered_; // not a std::set<Value, Less>\n'),
    ('compiler/lib/Select/Order.cpp', 'std::ranges::merge(a, b, out, byLabel); // check_names: allow: plain labels\n'),
    ('compiler/lib/Report.cpp', 'out << "std::map<K, V, Less>";\n'),
])
def test_standard_orders_marked_ones_and_mentions_pass(tmp_path, name, text):
    res = run(tmp_path, name, text)
    assert res.returncode == 0, res.stdout


@pytest.mark.parametrize("emission", [
    "return mlir::emitError(where) << \"internal error: broken invariant\";",
    "return program.emitOpError()\n    << \"compiler fault: broken invariant\";",
    "return mlir::emitError(where) << math::internal_error(\"broken invariant\").error().message;",
])
def test_a_fault_must_use_the_fault_reporter(tmp_path, emission):
    res = run(tmp_path, "compiler/lib/Sample.cpp", emission)
    assert res.returncode == 1 and "reportInternalError" in res.stdout, res.stdout


@pytest.mark.parametrize("parameter, payload", [
    ("const math::Error &problem", "problem.message"),
    ("const math::Error *problem", "problem->message"),
])
def test_a_forwarded_math_error_must_use_the_fault_reporter(tmp_path, parameter, payload):
    source = f"void failed({parameter}) {{ mlir::emitError(where) << {payload}; }}"
    res = run(tmp_path, "compiler/lib/Sample.cpp", source)
    assert res.returncode == 1 and "reportInternalError" in res.stdout, res.stdout
