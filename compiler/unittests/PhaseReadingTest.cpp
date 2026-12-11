// The one reading of a phase (Normalize/IntegerPhase.h, integerPhaseOf): a factor whose value is exp(2πi·t), t a
// quotient of index formulas and rational numbers, is the integer phase phase(e, m) it is, however it is written. Each
// spelling of a turn is read, e and m are index formulas, and phase(e, m) has the factor's value (formula equality,
// which is sound); a turn that is not rational is not read; and the reading's work is linear in the number of phase
// factors.

#include <cmath>
#include <format>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <gtest/gtest.h>

#include "Entry/Compilation.h"
#include "Normalize/IntegerPhase.h"
#include "Normalize/Transfer.h"
#include "marble/math/Canonical.h"

namespace marble::normalize {
namespace {

// One comprehension over 2^n × 2^n, n >= 6, and one over N × N, N >= 2, whose scopes the factors are read in.
class PhaseReadingTest : public ::testing::Test {
protected:
  // A comprehension's terms, the queries over them, a builder of formulas, and the comprehension.
  struct Piece {
    std::unique_ptr<normalize::Terms> terms;
    std::unique_ptr<normalize::Queries> queries;
    std::unique_ptr<normalize::Build> build;
    normalize::TermId term{};
  };

  void read(Piece &piece, std::string_view domain, std::string_view extent) {
    auto program = compilation_.read(std::format(R"mb(marble.program "{}" {{
      %0 = marble.comp "i", "j" (#marble.scalar<"[$i == $j]">) : !marble.matrix<["{}"], ["{}"]>
      marble.return %0 : !marble.matrix<["{}"], ["{}"]>
    }})mb",
                                                 domain, extent, extent, extent, extent));
    ASSERT_TRUE(program.has_value()) << program.error();
    piece.terms = std::make_unique<normalize::Terms>(program->getLoc());
    const std::optional<normalize::TermId> term = normalize::importTerm(
        *piece.terms, mlir::cast<ReturnOp>(program->getBody().front().getTerminator()).getValue());
    ASSERT_TRUE(term.has_value());
    piece.term = *term;
    std::optional<normalize::Queries> queries = normalize::Queries::of(*program, *piece.terms, true);
    ASSERT_TRUE(queries.has_value());
    piece.queries = std::make_unique<normalize::Queries>(*std::move(queries));
    piece.build = std::make_unique<normalize::Build>(*piece.queries);
  }

  void SetUp() override {
    read(qubits_, "n >= 6", "2 ^ n");
    read(range_, "N >= 2", "N");
    read(mayBeZero_, "N >= 0", "N + 1");
  }

  static math::ExprId formula(const Piece &piece, std::string_view text) {
    const auto parsed = math::parse_formula(piece.queries->formulas(), text);
    EXPECT_TRUE(parsed.has_value()) << text;
    return parsed.value_or(math::ExprId(0));
  }

  // The reading of the factor `text`, nullopt where it is not read; a test failure where the reading fails.
  static std::optional<IntegerPhase> reading(const Piece &piece, std::string_view text) {
    const normalize::Term &comp = piece.terms->at(piece.term);
    const mlir::FailureOr<std::optional<IntegerPhase>> read =
        integerPhaseOf(*piece.build, comp, {}, formula(piece, text));
    EXPECT_TRUE(mlir::succeeded(read)) << text;
    // NOLINTNEXTLINE(bugprone-unchecked-optional-access): the reading succeeded, checked on this line
    return mlir::succeeded(read) ? *read : std::nullopt;
  }

  // The factor `text` is read as an integer phase of its own value: e and m index formulas, phase(e, m) equal to it.
  static void expectReadAsItsValue(const Piece &piece, std::string_view text) {
    SCOPED_TRACE(text);
    const std::optional<IntegerPhase> phase = reading(piece, text);
    ASSERT_TRUE(phase.has_value());
    const math::Formulas &formulas = piece.queries->formulas();
    EXPECT_EQ(math::sort(formulas, phase->e), math::Sort::index);
    EXPECT_EQ(math::sort(formulas, phase->m), math::Sort::index);
    const mlir::FailureOr<math::ExprId> read =
        piece.build->formula(math::Formula{.op = math::FormulaOp::phase, .args = {phase->e, phase->m}});
    ASSERT_TRUE(mlir::succeeded(read));
    const normalize::Term &comp = piece.terms->at(piece.term);
    // NOLINTNEXTLINE(bugprone-unchecked-optional-access): asserted to have succeeded just above
    const mlir::FailureOr<bool> equal = piece.queries->equal(comp, {}, *read, formula(piece, text));
    ASSERT_TRUE(mlir::succeeded(equal));
    const bool same = *equal; // NOLINT(bugprone-unchecked-optional-access): asserted to have succeeded just above
    EXPECT_TRUE(same) << math::text(formulas, phase->e) << " over " << math::text(formulas, phase->m);
  }

  compiler::detail::Compilation compilation_{math::Budget{}};
  Piece qubits_;
  Piece range_;
  Piece mayBeZero_; // N may be 0
};

// Each spelling of phase(e, m) the property test of the front end compiles (tests/test_a_phase_is_read_by_its_value.py)
// and more, for turns of a power-of-2 modulus, a literal one, a parameter one, a negative turn, twice an index and a
// sum.
std::vector<std::string> spellings(std::string_view e, std::string_view m) {
  const std::vector<std::string_view> forms = {
      "phase({0}, {1})",
      "exp(2 * pi * im * {0} / {1})",
      "exp({0} * im * 2 * pi / {1})",
      "exp(2 * im * pi * ({0} / {1}))",
      "phase(pi * {0}, pi * {1})",
      "phase(2 * pi * {0} / {1}, 2 * pi)",
      "phase({0} / {1}, 1)",
      "phase((2 * pi * im * {0} / {1}) / (pi * im), 2)",
      "exp(im * pi * (2 * {0} / {1}))",
      "exp(pi * im * {0} / {1}) * exp(pi * im * {0} / {1})",
      "exp(-2 * pi * im * (-{0}) / {1})",
      "phase(-{0}, -{1})",
  };
  std::vector<std::string> out;
  out.reserve(forms.size());
  for (const std::string_view form : forms) {
    out.push_back(std::vformat(form, std::make_format_args(e, m)));
  }
  return out;
}

TEST_F(PhaseReadingTest, EverySpellingOfATurnIsReadAsItsValue) {
  for (const auto &[e, m] : std::vector<std::pair<std::string_view, std::string_view>>{
           {"($i)", "(2 ^ n)"},
           {"($i * $j)", "(2 ^ n)"},
           {"($i)", "(2)"},
           {"($i)", "(4)"},
           {"($i)", "(3)"},
           {"(-$i)", "(2 ^ n)"},
           {"(2 * $i)", "(2 ^ n)"},
           {"($i * $j + $i)", "(2 ^ n)"},
           {"($i + 1)", "(2.0 ^ (n - 1))"},
       }) {
    for (const std::string &spelling : spellings(e, m)) {
      expectReadAsItsValue(qubits_, spelling);
    }
  }
  for (const std::string &spelling : spellings("($i)", "(N)")) {
    expectReadAsItsValue(range_, spelling);
  }
}

// A turn written as a sum of quotients is cleared to its least common denominator, in either spelling: i / 2^n +
// j / 2^(n + 1) is (2·i + j) / 2^(n + 1), and i / N + j / N is (i + j) / N.
TEST_F(PhaseReadingTest, ASumOfQuotientsIsClearedToItsCommonDenominator) {
  for (const std::string_view text :
       {"phase($i / 2 ^ n + $j / 2 ^ (n + 1), 1)", "exp(2 * pi * im * ($i / 2 ^ n + $j / 2 ^ (n + 1)))",
        "exp(2 * pi * im * $i / 2 ^ n) * exp(pi * im * $j / 2 ^ n)", "phase($i / 2 ^ n + 1 / 3, 1)"}) {
    expectReadAsItsValue(qubits_, text);
  }
  for (const std::string_view text : {"phase($i / N + $j / N, 1)", "exp(2 * pi * im * ($i + $j) / N)"}) {
    expectReadAsItsValue(range_, text);
  }
}

// At a zero modulus both conventions give 1: phase(e, 0) = 1, and exp(2πi·e/0) = exp(0) = 1 since x / 0 = 0.
TEST_F(PhaseReadingTest, AZeroModulusReadsAsOne) {
  expectReadAsItsValue(qubits_, "phase($i, 0)");
  expectReadAsItsValue(qubits_, "exp(2 * pi * im * $i / 0)");
}

// A modulus N that may be 0: exp(2πi·i / N) is phase(i, N), both 1 at N = 0 (i / 0 = 0, phase(i, 0) = 1). A turn
// i / N + i / 2 is not read: at N = 0 it is i / 2, which no phase(e, 2·N) can be, being 1 there.
TEST_F(PhaseReadingTest, AModulusThatMayBeZeroIsReadWhereBothConventionsAgree) {
  expectReadAsItsValue(mayBeZero_, "exp(2 * pi * im * $i / N)");
  expectReadAsItsValue(mayBeZero_, "exp(2 * pi * im * ($i / N + $j / N))");
  expectReadAsItsValue(mayBeZero_, "phase($i, N)");
  for (const std::string_view text : {"exp(2 * pi * im * ($i / N + $i / 2))", "phase($i / N + $i / 2, 1)"}) {
    SCOPED_TRACE(text);
    EXPECT_FALSE(reading(mayBeZero_, text).has_value());
  }
}

// A factor whose value is no rational turn is left to the generic constructions: an irrational turn, a real exponent,
// an exponent with both a real part and a turn, a turn of π times an index.
TEST_F(PhaseReadingTest, ATurnThatIsNotRationalIsNotRead) {
  for (const std::string_view text :
       {"exp(im * $i)", "phase($i, 2 * pi)", "phase($i * sqrt(2), 1)", "exp(-$i / 2 ^ n)",
        "exp((-1 + 2 * pi * im) * $i / 2 ^ n)", "exp(pi * pi * im * $i)", "exp(2 * pi * im * $i / 2 ^ n) * exp(-$i)"}) {
    SCOPED_TRACE(text);
    EXPECT_FALSE(reading(qubits_, text).has_value());
  }
}

// The work of reading every factor of a product of k phases, each written with exp and its own turn, grows linearly in
// k: the slope of log work against log k over the upper half of a ladder of k stays near 1. The factors' canonical
// forms are made before the reading is measured, so that only the reading is counted.
TEST_F(PhaseReadingTest, TheReadingsWorkIsLinearInTheNumberOfPhaseFactors) {
  const auto work = [&](int k) {
    Piece piece;
    read(piece, "n >= 6", "2 ^ n");
    const normalize::Term &comp = piece.terms->at(piece.term);
    math::Context &ctx = piece.queries->context();
    std::vector<math::ExprId> factors;
    for (int a = 1; a <= k; ++a) {
      factors.push_back(formula(piece, std::format("exp(2 * pi * im * ({} * $i + {}) / 2 ^ (n + {}))", a, a, a % 7)));
      const auto scope = piece.queries->scopeOf(comp, {});
      EXPECT_TRUE(mlir::succeeded(scope));
      EXPECT_TRUE(math::canonical(ctx, piece.queries->formulas(), factors.back(), *scope).has_value());
    }
    ctx.settle_work();
    const std::uint64_t before = ctx.work_spent();
    for (const math::ExprId f : factors) {
      const auto read = integerPhaseOf(*piece.build, comp, {}, f);
      EXPECT_TRUE(mlir::succeeded(read) && read->has_value());
    }
    ctx.settle_work();
    return ctx.work_spent() - before;
  };
  std::vector<std::pair<double, double>> ladder;
  for (const int k : {4, 8, 16, 32, 64}) {
    const std::uint64_t spent = work(k);
    ASSERT_GT(spent, 0U) << "nothing charged at k = " << k << ": a growth of no work proves nothing";
    ladder.emplace_back(std::log(static_cast<double>(k)), std::log(static_cast<double>(spent)));
  }
  const auto upper = std::vector(ladder.begin() + static_cast<std::ptrdiff_t>(ladder.size() / 2), ladder.end());
  const double slope = (upper.back().second - upper.front().second) / (upper.back().first - upper.front().first);
  EXPECT_LE(slope, 1.2) << "work from k = 16 to 64 grows as k^" << slope;
}

} // namespace
} // namespace marble::normalize
