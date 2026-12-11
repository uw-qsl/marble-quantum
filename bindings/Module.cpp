// marble_quantum._native: the submodules math (marble_math) and compiler (marble/compiler/Entry.h). A compiler failure
// reaches Python as CompilerError, carrying the diagnostics.

#include <algorithm>
#include <array>
#include <complex>
#include <cstdint>
#include <expected>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/stl/complex.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/string_view.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include "Convert.h"

#include "Math.h"
#include "marble/Support/CompilationWatch.h"
#include "marble/compiler/Entry.h"
#include "marble/compiler/EqualityOperands.h"
#include "marble/math/Budget.h"
#include "marble/math/Faults.h"
#include "marble/math/Measure.h"
#include "marble/math/Version.h"

namespace nb = nanobind;

namespace marble::bindings {
namespace {

// A compiler entry's failure: its diagnostics.
struct CompilerError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

std::string compiled(std::expected<std::string, std::string> out) {
  if (!out.has_value()) {
    throw CompilerError(out.error());
  }
  return *std::move(out);
}

// The consts of a dict as the pass's option reads them: "c=1/2,d=3".
std::string joined(const std::map<std::string, std::string> &consts) {
  std::string out;
  for (const auto &[name, value] : consts) {
    out += out.empty() ? "" : ",";
    out += name;
    out += '=';
    out += value;
  }
  return out;
}

// The exception a signal handler raised while a compilation ran (Ctrl-C's KeyboardInterrupt), taken from the
// interpreter so that the compilation ends first, at its next check (Support/CompilationWatch.h); raised once it has.
thread_local PyObject *raisedDuringTheCompilation = nullptr;

// Whether this thread may run the interpreter's signal handlers: it holds the interpreter's lock. A wheel is built for
// Python's stable interface, which has no PyGILState_Check. There the one thread that asks (the thread that called
// the compilation's entry, which holds the lock while it waits) is told from a thread Python never saw by its having
// a thread state.
bool holdsTheInterpretersLock() {
#ifdef Py_LIMITED_API
  return PyGILState_GetThisThreadState() != nullptr;
#else
  return PyGILState_Check() != 0;
#endif
}

// The watcher's interrupt check (set_interrupt_check): the interpreter's pending signal handlers run, on the thread
// that called the compilation's entry and waits for it holding the interpreter's lock. Whether one raised.
bool interruptArrived() {
  if (!holdsTheInterpretersLock() || PyErr_CheckSignals() == 0) {
    return false;
  }
  PyObject *raised = PyErr_GetRaisedException();
  if (raisedDuringTheCompilation == nullptr) {
    raisedDuringTheCompilation = raised;
  } else {
    Py_XDECREF(raised);
  }
  return true;
}

// What an entry's result says where it failed: its error, or a compilation's diagnostics.
template <class Result> std::string failureText(const Result &out) {
  if (!out.has_value()) {
    return out.error();
  }
  if constexpr (requires { out->diagnostics; }) {
    return out->diagnostics;
  }
  return {};
}

// `entry()`, a compilation's entry run while its watcher looks for interrupts; where a signal handler raised meanwhile,
// that exception instead of the result: Ctrl-C's KeyboardInterrupt carries the compilation's fault, where it ended.
template <class Entry> auto interruptible(Entry &&entry) -> decltype(std::forward<Entry>(entry)()) {
  auto out = std::forward<Entry>(entry)();
  if (PyObject *raised = std::exchange(raisedDuringTheCompilation, nullptr)) {
    if (const std::string text = failureText(out);
        !text.empty() && PyErr_GivenExceptionMatches(raised, PyExc_KeyboardInterrupt) != 0) {
      Py_DECREF(raised);
      PyErr_SetString(PyExc_KeyboardInterrupt, text.c_str());
    } else {
      PyErr_SetRaisedException(raised);
    }
    throw nb::python_error();
  }
  return out;
}

} // namespace
} // namespace marble::bindings

NB_MODULE(_native, m) {
  m.doc() = "MARBLE's native code: marble_math (submodule math) and the compiler (submodule compiler)";
  // Ctrl-C ends a compilation at its next check, the process living on (Support/CompilationWatch.h)
  marble::set_interrupt_check(&marble::bindings::interruptArrived);

  nb::module_ math = m.def_submodule("math", "marble_math: exact numbers, polynomials and the decider");
  math.def("version", &marble::math::version, "The library's version and its FLINT release");
  math.def(
      "active_fault", [] { return marble::math::active_fault(); },
      "The fault MARBLE_MATH_FAULT turns on in a build with fault points (None in every other build)");
  marble::bindings::bind_numbers(math);
  marble::bindings::bind_poly(math);
  marble::bindings::bind_formula(math);
  marble::bindings::bind_exact_expressions(math);

  // The compiler's count (marble/math/Measure.h): tests and tools read it, no result does.
  nb::module_ measure = m.def_submodule(
      "measure", "The compiler's count of this extension's own code, in the measure build (0 in every other build)");
  measure.def("counts", [] { return marble::math::kCompilerCounts; }, "Whether this is the measure build");
  measure.def("count", [] { return marble::math::compiler_count(); }, "The compiler's count so far in this process");
  measure.def("reset", [] { marble::math::reset_compiler_count(); }, "Sets every count to 0");
  measure.def(
      "write_profile", [](std::string_view path) { return marble::math::write_compiler_profile(path); },
      nb::arg("path"), "Writes the counts as a raw profile for llvm-profdata and llvm-cov; whether it was written");
#if MARBLE_MEASURE_SELFTEST
  measure.def(
      "run_unmetered_loop_in_parse", [](bool on) { marble::math::run_unmetered_loop_in_parse(on); }, nb::arg("on"),
      "The self-test's loop that charges no step, in every text read, while on");
#endif

  nb::module_ compiler = m.def_submodule("compiler", "The MARBLE compiler's entry points");
  compiler.attr("index_preserving_operations") = nb::cast(marble::compiler::indexPreservingOperations());
  compiler.attr("promotion_rule") = marble::compiler::promotionRule;
  compiler.def("equality_operand_error", &marble::compiler::equalityOperandError);
  compiler.def("family_size_note", &marble::compiler::familySizeNote,
               "The family domain and the option to compile a size alone, for the command line and trace");
  compiler.def("version", &marble::compiler::version, "The compiler's version and its MLIR release");
  // A compiler error reaches Python as CompilerError, with the diagnostics as marble-opt renders them.
  [[maybe_unused]] const nb::exception<marble::bindings::CompilerError> error(compiler,
                                                                              "CompilerError"); // registers it
  // Each takes the compilation's budget, marble_math's default when None; a formula whose text is past budget.text is
  // refused. The default is None, not a Budget instance, because nanobind reports this submodule's instance defaults
  // as leaked at exit; the math module's are not, and keep theirs.
  compiler.def(
      "verify",
      [](std::string_view text, const std::optional<marble::math::Budget> &budget) {
        return marble::bindings::compiled(marble::bindings::interruptible(
            [&] { return marble::compiler::verify(text, budget.value_or(marble::math::Budget{})); }));
      },
      nb::arg("text"), nb::arg("budget") = nb::none(), "The marble dialect's text parsed and verified, printed back");
  compiler.def(
      "unfold",
      [](std::string_view text, const std::optional<marble::math::Budget> &budget) {
        return marble::bindings::compiled(marble::bindings::interruptible(
            [&] { return marble::compiler::unfold(text, budget.value_or(marble::math::Budget{})); }));
      },
      nb::arg("text"), nb::arg("budget") = nb::none(), "The program after --marble-unfold");
  compiler.def(
      "normalize",
      [](std::string_view text, const std::map<std::string, std::string> &minima,
         const std::optional<marble::math::Budget> &budget) {
        return marble::bindings::compiled(marble::bindings::interruptible(
            [&] { return marble::compiler::normalize(text, minima, budget.value_or(marble::math::Budget{})); }));
      },
      nb::arg("text"), nb::arg("minima"), nb::arg("budget") = nb::none(),
      "The program normalized under its domain cut to the least target sizes, in decimal");

  compiler.def(
      "check_normal",
      [](std::string_view text, const std::optional<marble::math::Budget> &budget) {
        return marble::bindings::compiled(marble::bindings::interruptible(
            [&] { return marble::compiler::check_normal(text, budget.value_or(marble::math::Budget{})); }));
      },
      nb::arg("text"), nb::arg("budget") = nb::none(),
      "A normal form checked (7.5.2, 7.5.3): no rule applies, every comprehension a piece; printed back");
  compiler.def(
      "obligations",
      [](std::string_view text, const std::map<std::string, std::string> &consts, bool data, bool strict,
         bool exploratory, const std::optional<marble::math::Budget> &budget, bool compile) {
        auto done = marble::bindings::interruptible([&] {
          return marble::compiler::obligations(
              text,
              marble::compiler::ObligationsRequest{.consts = marble::bindings::joined(consts),
                                                   .data = data,
                                                   .strict = strict,
                                                   .exploratory = exploratory,
                                                   .compile = compile},
              budget.value_or(marble::math::Budget{}));
        });
        if (!done.has_value()) {
          throw marble::bindings::CompilerError(done.error());
        }
        return std::tuple(std::move(done->report), std::move(done->diagnostics), done->failed);
      },
      nb::arg("text"), nb::arg("consts") = std::map<std::string, std::string>{}, nb::arg("data") = false,
      nb::arg("strict") = false, nb::arg("exploratory") = false, nb::arg("budget") = nb::none(),
      nb::arg("compile") = false,
      "The obligations of the program as written (G, 4.1 to 4.8): the JSON report, the diagnostics under the policy "
      "(4.2), and whether one is an error; consts and data give the values of eval and compile (4.5); `compile` "
      "decides as compile does (a site only the given values witness is a warning)");
  compiler.def(
      "compile",
      [](std::string_view text, const std::map<std::string, std::vector<std::string>> &targets,
         const std::map<std::string, std::string> &consts, bool strict, bool exploratory, bool lower,
         const std::optional<marble::math::Budget> &budget, const std::string &cost,
         const std::vector<std::string> &withoutRules, bool boundSums, const std::string &exactSelection,
         const std::string &frontier) {
        using Mode = marble::compiler::ExactSelection;
        constexpr std::array modes{
            std::pair<std::string_view, Mode>{"off", Mode::off},
            std::pair<std::string_view, Mode>{"forward", Mode::forward},
            std::pair<std::string_view, Mode>{"reverse", Mode::reverse},
            std::pair<std::string_view, Mode>{"shuffle", Mode::shuffle},
            std::pair<std::string_view, Mode>{"every_candidate_considered", Mode::everyCandidateConsidered}};
        const auto chosen = std::ranges::find(modes, exactSelection, &std::pair<std::string_view, Mode>::first);
        if (chosen == modes.end()) {
          throw nb::value_error(
              "exact_selection expects off, forward, reverse, shuffle, or every_candidate_considered");
        }
        auto done = marble::bindings::interruptible([&] {
          return marble::compiler::compile(text,
                                           marble::compiler::CompileRequest{.targets = targets,
                                                                            .consts = consts,
                                                                            .strict = strict,
                                                                            .exploratory = exploratory,
                                                                            .lower = lower,
                                                                            .frontier = frontier,
                                                                            .cost = cost,
                                                                            .withoutRules = withoutRules,
                                                                            .boundSums = boundSums,
                                                                            .exactSelection = chosen->second},
                                           budget.value_or(marble::math::Budget{}));
        });
        if (!done.has_value()) {
          throw marble::bindings::CompilerError(done.error());
        }
        return std::tuple(std::move(done->report), std::move(done->files), std::move(done->diagnostics), done->failed);
      },
      nb::arg("text"), nb::arg("targets") = std::map<std::string, std::vector<std::string>>{},
      nb::arg("consts") = std::map<std::string, std::string>{}, nb::arg("strict") = false,
      nb::arg("exploratory") = false, nb::arg("lower") = true, nb::arg("budget") = nb::none(),
      nb::arg("cost") = std::string("t+r"), nb::arg("without_rules") = std::vector<std::string>{},
      nb::arg("bound_sums") = true, nb::arg("exact_selection") = "off", nb::arg("frontier") = std::string(),
      "The compilation: (the JSON report, the files to write as (name, text): each target size's OpenQASM 3 "
      "circuit and its unitary file, the diagnostics, failed); the target sizes are the product of each parameter's, "
      "in decimal; `cost` the cost model (t+r, t@eps, clifford+t@eps); `without_rules` "
      "names exploration rules to leave out (exploration_rule_names()), to measure what each adds; `bound_sums` off "
      "prices every sum candidate (a test's: the frontier is the same); `exact_selection` enables the "
      "development comparison over the ordinary compiler's recorded construction offers (a feature in progress); "
      "`frontier`, a text, "
      "writes the circuit of every other result of the frontier whose description has it too (a test oracle's, as "
      "simulate_columns')");
  compiler.def("exploration_rule_names", &marble::compiler::explorationRuleNames,
               "The names of the exploration rules, in the order they run");
  compiler.def("construction_names", &marble::compiler::construction_names,
               "The names of the circuit constructions, in alphabetical order");
  compiler.def(
      "cost_model",
      [](std::string_view name, const std::optional<marble::math::Budget> &budget) {
        auto model = marble::compiler::costModel(name, budget.value_or(marble::math::Budget{}));
        if (!model.has_value()) {
          throw nb::value_error(model.error().c_str());
        }
        nb::dict out;
        out["name"] = model->name;
        out["epsilon"] = model->epsilon;
        out["measure"] = model->measure;
        out["headline"] = model->headline;
        out["rotationT"] = model->rotationT;
        out["rotationCliffords"] = model->rotationCliffords;
        return out;
      },
      nb::arg("name"), nb::arg("budget") = nb::none(),
      "A cost model as the compilation reads it: its name, epsilon exactly, its cost, the second headline's name, a "
      "rotation's T after synthesis and its Cliffords (None where none); ValueError for a name that is no model's");
  compiler.def(
      "simulate",
      [](std::string_view text, const std::map<std::string, std::vector<std::string>> &targets,
         const std::map<std::string, std::string> &consts, bool strict, bool exploratory,
         const std::optional<marble::math::Budget> &budget, const std::string &cost,
         const std::vector<std::string> &withoutRules) {
        auto done = marble::bindings::interruptible([&] {
          return marble::compiler::simulate(text,
                                            marble::compiler::CompileRequest{.targets = targets,
                                                                             .consts = consts,
                                                                             .strict = strict,
                                                                             .exploratory = exploratory,
                                                                             .lower = true,
                                                                             .frontier = {},
                                                                             .cost = cost,
                                                                             .withoutRules = withoutRules},
                                            budget.value_or(marble::math::Budget{}));
        });
        if (!done.has_value()) {
          throw marble::bindings::CompilerError(done.error());
        }
        std::vector<
            std::tuple<std::uint64_t, std::uint64_t, std::vector<std::complex<double>>, std::string, std::uint64_t>>
            blocks;
        for (marble::compiler::SimulatedBlock &block : done->blocks) {
          blocks.emplace_back(block.rows, block.cols, std::move(block.entries), std::move(block.error), block.writes);
        }
        return std::tuple(std::move(done->report), std::move(blocks), std::move(done->diagnostics), done->failed);
      },
      nb::arg("text"), nb::arg("targets") = std::map<std::string, std::vector<std::string>>{},
      nb::arg("consts") = std::map<std::string, std::string>{}, nb::arg("strict") = false,
      nb::arg("exploratory") = false, nb::arg("budget") = nb::none(), nb::arg("cost") = std::string("t+r"),
      nb::arg("without_rules") = std::vector<std::string>{},
      "The compilation and the simulation of each circuit (a test oracle). Returns the JSON report, blocks "
      "(rows, cols, row-major entries, error, amplitude writes), diagnostics, and failed. The report gives each "
      "circuit's file names and alpha. The encoded matrix is alpha times its block.");
  compiler.def(
      "simulate_columns",
      [](std::string_view text, const std::map<std::string, std::vector<std::string>> &targets,
         const std::map<std::string, std::string> &consts, const nb::list &columns,
         const std::optional<marble::math::Budget> &budget, std::uint64_t support, bool exploratory,
         const std::string &frontier, const std::string &cost) {
        std::vector<marble::math::Integer> asked; // Python ints of any width: a basis state of the input
        asked.reserve(columns.size());
        for (const nb::handle c : columns) {
          asked.push_back(marble::bindings::to_integer(c));
        }
        auto done = marble::bindings::interruptible([&] {
          return marble::compiler::simulateColumns(text,
                                                   marble::compiler::CompileRequest{.targets = targets,
                                                                                    .consts = consts,
                                                                                    .strict = false,
                                                                                    .exploratory = exploratory,
                                                                                    .lower = true,
                                                                                    .frontier = frontier,
                                                                                    .cost = cost},
                                                   asked, budget.value_or(marble::math::Budget{}), support);
        });
        if (!done.has_value()) {
          throw marble::bindings::CompilerError(done.error());
        }
        nb::list runs;
        for (marble::compiler::SimulatedColumns &run : done->second) {
          nb::list nonzeros;
          for (const auto &column : run.nonzeros) {
            nb::list entries;
            for (const auto &[row, amplitude] : column) {
              entries.append(nb::make_tuple(marble::bindings::from_integer(row), amplitude));
            }
            nonzeros.append(entries);
          }
          runs.append(nb::make_tuple(marble::bindings::from_integer(marble::math::power2(run.rowWidth)),
                                     marble::bindings::from_integer(marble::math::power2(run.colWidth)), nonzeros,
                                     run.error, run.writes));
        }
        return std::tuple(std::move(done->first.report), runs, std::move(done->first.diagnostics));
      },
      nb::arg("text"), nb::arg("targets") = std::map<std::string, std::vector<std::string>>{},
      nb::arg("consts") = std::map<std::string, std::string>{}, nb::arg("columns") = nb::list(),
      nb::arg("budget") = nb::none(), nb::arg("support") = 0, nb::arg("exploratory") = false,
      nb::arg("frontier") = std::string(), nb::arg("cost") = std::string("t+r"),
      "The compilation and each circuit's simulation at `columns` only (a test oracle for blocks too large to hold), "
      "each a basis state of the input as a Python int of any width: (the JSON report, a (rows, cols, per column its "
      "nonzero (row, amplitude) pairs, error, amplitude writes) per target size, the diagnostics); the encoded matrix "
      "is the report's headline alpha times the block (`frontier`, a text, lowers and simulates every other result of "
      "the "
      "report's frontier whose description has it after the headlines' circuits, its circuits' headline marked "
      "\"frontier k\", k the result's place in "
      "the report's frontier); a `support` other than 0 ends a column whose state holds more "
      "basis states than that, with the run's error; `exploratory` turns the obligations' errors into warnings");
  compiler.def("rules", &marble::compiler::rules, "The normalization rules' names, in the table's order");
  compiler.def(
      "apply_rule",
      [](std::string_view text, std::string_view rule, const std::optional<marble::math::Budget> &budget,
         std::size_t occurrence) {
        auto applied = marble::bindings::interruptible([&] {
          return marble::compiler::apply_rule(text, rule, budget.value_or(marble::math::Budget{}), occurrence);
        });
        if (!applied.has_value()) {
          throw marble::bindings::CompilerError(applied.error());
        }
        return std::pair(std::move(applied->text), applied->applied);
      },
      nb::arg("text"), nb::arg("rule"), nb::arg("budget") = nb::none(), nb::arg("occurrence") = 0,
      "The program unfolded and the rule applied once wherever it matches (7.4): its text and how many terms it "
      "rewrote. Select a match at each term by its zero-based occurrence. Scheduling applies only in normalization.");

  // `import marble_quantum._native.math` works like an import of a package's module.
  const nb::dict modules = nb::module_::import_("sys").attr("modules");
  modules["marble_quantum._native.math"] = math;
  modules["marble_quantum._native.compiler"] = compiler;
}
