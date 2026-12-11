// The Writer's entry as powers (Written.h), read once from the top of its product region: its work grows with the
// region's graph, never with its tree, and never with the region's depth squared. Two inputs no text can give, built in
// the program's arena: a shared square, q ↦ (q·q) / column nested d deep, whose tree has 2^d leaves on d·3 nodes, and
// a left-nested quotient chain whose divisors neither group nor cancel. Each is written at two depths far apart and the
// two counts compared with each other, never with a number measured here (a reader that
// visited both edges of each square, or read the chain's whole numerator again for each quotient, shows in them).

#include "Normalize/Written.h"
#include "marble/Dialect/Marble/MarbleDialect.h"
#include "marble/Dialect/Marble/MarbleOps.h"
#include "marble/math/Formula.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Parser/Parser.h"

#include <gtest/gtest.h>

#include <cassert>
#include <cstdint>
#include <format>
#include <optional>
#include <string>
#include <vector>

namespace marble::normalize {
namespace {

// A program's arena and its queries, one for each entry written, so that no memory of another depth is reused.
class Entry {
public:
  Entry() {
    context_.getOrLoadDialect<MarbleDialect>();
    module_ = mlir::parseSourceString<mlir::ModuleOp>(R"mlir(
      marble.program "N >= 2" {
        %0 = marble.comp "row", "column" (#marble.scalar<"1">) : !marble.matrix<["N"], ["N"]>
        marble.return %0 : !marble.matrix<["N"], ["N"]>
      })mlir",
                                                      &context_);
    program_ = *module_->getOps<ProgramOp>().begin();
    terms_.emplace(program_.getLoc());
    queries_ = Queries::of(program_, *terms_, true);
    if (!queries_.has_value()) {
      ADD_FAILURE() << "the program's queries are not made";
      return;
    }
    build_.emplace(*queries_);
    const std::optional<math::ExprId> n = queries_->answered(math::parse_formula(queries_->formulas(), "N"));
    if (!n.has_value()) {
      ADD_FAILURE() << "N is not read";
      return;
    }
    square_ = build_->type(build_->shape({*n}), build_->shape({*n}));
  }

  [[nodiscard]] bool ready() const { return build_.has_value(); }

  math::ExprId read(const std::string &text) {
    const std::optional<math::ExprId> e = queries().answered(math::parse_formula(queries().formulas(), text));
    EXPECT_TRUE(e.has_value()) << text;
    return e.value_or(math::ExprId{});
  }
  math::ExprId made(math::Formula node) {
    const std::optional<math::ExprId> e = build().formula(std::move(node));
    EXPECT_TRUE(e.has_value());
    return e.value_or(math::ExprId{});
  }
  [[nodiscard]] const math::Formula &node(math::ExprId e) const { return math::node(queries().formulas(), e); }

  // `body` as the entry of ⟦body | row, column : Range N⟧, written: the formula, the steps the meter counted, and the
  // questions put to marble_math or answered from the queries' memory while it was written.
  struct Written {
    math::ExprId formula;
    std::uint64_t steps = 0;
    std::uint64_t questions = 0;
  };
  std::optional<Written> write(math::ExprId body) {
    const std::optional<TermId> comp = build().comp(square_, "row", "column", body);
    if (!comp.has_value()) {
      return std::nullopt;
    }
    Writer writer(build());
    const math::Context &ctx = queries().context();
    ctx.settle_work();
    const std::uint64_t steps = ctx.work_spent();
    const std::uint64_t questions = queries().questionsAskedOfMath() + queries().questionsAnsweredFromMemory();
    const std::optional<TermId> out = writer.written(*comp, {});
    if (!out.has_value()) {
      return std::nullopt;
    }
    return Written{.formula = terms().at(*out).formula,
                   .steps = ctx.work_spent() - steps,
                   .questions = queries().questionsAskedOfMath() + queries().questionsAnsweredFromMemory() - questions};
  }

private:
  // made by the constructor (ready() says so)
  [[nodiscard]] Build &build() {
    assert(build_.has_value() && "made by the constructor");
    return *build_;
  }
  [[nodiscard]] Queries &queries() {
    assert(queries_.has_value() && "made by the constructor");
    return *queries_;
  }
  [[nodiscard]] const Queries &queries() const {
    assert(queries_.has_value() && "made by the constructor");
    return *queries_;
  }
  [[nodiscard]] const Terms &terms() const {
    assert(terms_.has_value() && "made by the constructor");
    return *terms_;
  }

  mlir::MLIRContext context_;
  mlir::OwningOpRef<mlir::ModuleOp> module_;
  ProgramOp program_;
  std::optional<Terms> terms_;
  std::optional<Queries> queries_;
  std::optional<Build> build_;
  MatrixType square_;
};

// q ↦ (q·q) / column, `depth` times from row + 1: (row + 1)^(2^depth) over a power of column, whose tree has 2^depth
// copies of row + 1. Written, row + 1 is one power and the rest keeps its shape.
struct SharedSquare {
  std::optional<Entry::Written> written;
  bool asOnePower = false; // the written entry has the factor (row + 1)^(2^depth)
};
SharedSquare sharedSquare(int depth) {
  Entry t;
  if (!t.ready()) {
    return {};
  }
  const math::ExprId base = t.read("$row + 1");
  const math::ExprId column = t.read("$column");
  math::ExprId q = base;
  for (int k = 0; k < depth; ++k) {
    const math::ExprId square = t.made({.op = math::FormulaOp::mul, .args = {q, q}});
    q = t.made({.op = math::FormulaOp::quotient, .args = {square, column}});
  }
  SharedSquare out{.written = t.write(q)};
  if (!out.written.has_value()) {
    return out;
  }
  math::Integer copies(1); // 2^depth
  for (int k = 0; k < depth; ++k) {
    copies *= math::Integer(2);
  }
  const math::Formula &top = t.node(out.written->formula);
  for (const math::ExprId factor : top.op == math::FormulaOp::mul ? top.args : std::vector<math::ExprId>{}) {
    const math::Formula &f = t.node(factor);
    if (f.op == math::FormulaOp::pow && f.args[0] == base) {
      const math::Formula &k = t.node(f.args[1]);
      out.asOnePower = k.op == math::FormulaOp::integer && k.number == math::Rational(copies);
    }
  }
  return out;
}

TEST(WrittenPowers, ASharedSquareIsReadByItsGraph) {
  constexpr int kShallow = 8;
  constexpr int kDeep = 24; // three times as deep: 2^16 times as many copies in the tree
  const SharedSquare shallow = sharedSquare(kShallow);
  const SharedSquare deep = sharedSquare(kDeep);
  ASSERT_TRUE(shallow.written.has_value());
  ASSERT_TRUE(deep.written.has_value());
  EXPECT_TRUE(shallow.asOnePower);
  EXPECT_TRUE(deep.asOnePower);
  testing::Test::RecordProperty("shallow_steps", std::to_string(shallow.written->steps));
  testing::Test::RecordProperty("deep_steps", std::to_string(deep.written->steps));
  // linear in the depth: three times the work at most twice over, far below 2^16 times (or 9 times, quadratic)
  EXPECT_LE(deep.written->steps, std::uint64_t{2} * 3 * std::max<std::uint64_t>(shallow.written->steps, 1))
      << shallow.written->steps << " steps at depth " << kShallow << ", " << deep.written->steps << " at " << kDeep;
}

// [row = column]·(row + 1) / d_1 / d_1 / d_2 / d_2 / …, left-nested, `depth` quotients: each divisor a sum read on both
// sides, twice, which neither groups (distribution's to multiply out) nor cancels (no factor above it).
std::optional<Entry::Written> nestedQuotients(int depth) {
  Entry t;
  if (!t.ready()) {
    return std::nullopt;
  }
  math::ExprId q = t.read("[$row == $column] * ($row + 1)");
  for (int k = 0; k < depth; ++k) {
    const math::ExprId divisor = t.read(std::format("$row + $column + {}", (k / 2) + 2));
    q = t.made({.op = math::FormulaOp::quotient, .args = {q, divisor}});
  }
  return t.write(q);
}

TEST(WrittenPowers, ANestedQuotientIsReadOnce) {
  constexpr int kShallow = 40;
  constexpr int kDeep = 320; // eight times as deep
  const std::optional<Entry::Written> shallow = nestedQuotients(kShallow);
  const std::optional<Entry::Written> deep = nestedQuotients(kDeep);
  ASSERT_TRUE(shallow.has_value());
  ASSERT_TRUE(deep.has_value());
  testing::Test::RecordProperty("shallow_questions", std::to_string(shallow->questions));
  testing::Test::RecordProperty("deep_questions", std::to_string(deep->questions));
  // linear in the depth: eight times the questions at most twice over, below the 64 times of a quadratic reading
  EXPECT_LE(deep->questions, std::uint64_t{2} * 8 * std::max<std::uint64_t>(shallow->questions, 1))
      << shallow->questions << " questions at depth " << kShallow << ", " << deep->questions << " at " << kDeep;
}

} // namespace
} // namespace marble::normalize
