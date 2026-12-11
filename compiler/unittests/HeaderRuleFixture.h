#pragma once

// Rules written as headers for the matcher's tests, and the small programs and helpers those tests run them on.
#include "Normalize/Declarations/FormulaViews.h"
#include "Normalize/Declarations/HeaderRule.h"
#include "Normalize/Declarations/MatrixLanguage.h"
#include "Normalize/Declarations/RuleOrder.h"
#include "Normalize/ReductionRules.h"
#include "Normalize/RuleAdapter.h"
#include "RuleSubjects.h"
#include "Saturate/ExplorationDeclaration.h"
#include "Saturate/Rules/BracketComplement.h"
#include "marble/Dialect/Marble/MarbleDialect.h"
#include "marble/Dialect/Marble/MarbleOps.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/Parser/Parser.h"
#include "llvm/Support/TypeName.h"

#include <gtest/gtest.h>

#include <string>
#include <vector>

namespace marble::header_rules_test {
using namespace marble::declaration;

// One factor that reads the row, picked by an Any, the rest left as they are.
struct OneRowFactor : Rule<"one row factor"> {
  Any<Formula> picked{reads(row)};
  Each<Formula> rest;

  [[nodiscard]] Pattern lhs() const { return entry_comprehension(picked * rest); }
  [[nodiscard]] Matrix rhs() const { return entry_comprehension(rest * picked); }
  [[nodiscard]] Condition when() const { return true; }
};

// The same for one summand.
struct OneRowSummand : Rule<"one row summand"> {
  Any<Formula> picked{reads(row)};
  Each<Formula> rest;

  [[nodiscard]] Pattern lhs() const { return entry_comprehension(picked + rest); }
  [[nodiscard]] Matrix rhs() const { return entry_comprehension(rest + picked); }
  [[nodiscard]] Condition when() const { return true; }
};

// Two several-term placeholders whose requirements both accept a factor that reads the row and the column.
struct OverlappingParts : Rule<"overlapping parts"> {
  Each<Formula> rowPart{reads(row)};
  Each<Formula> columnPart{reads(column)};
  Each<Formula> rest;

  [[nodiscard]] Pattern lhs() const { return entry_comprehension(rowPart * columnPart * rest); }
  [[nodiscard]] Matrix rhs() const { return entry_comprehension(columnPart * rowPart * rest); }
  [[nodiscard]] Condition when() const { return true; }
};

// One bracket picked by an Any; no other factor is a bracket.
struct OneBracketAlone : Rule<"one bracket alone"> {
  Any<Formula> picked{matches(bracket(Formula{}))};
  Each<Formula> rest{!matches(bracket(Formula{}))};

  [[nodiscard]] Pattern lhs() const { return entry_comprehension(picked * rest); }
  [[nodiscard]] Matrix rhs() const { return entry_comprehension(rest * picked); }
  [[nodiscard]] Condition when() const { return true; }
};

// One bracket picked by an Any; every other bracket is an equality's.
struct OneBracketBesideEqualities : Rule<"one bracket beside equalities"> {
  Any<Formula> picked{matches(bracket(Formula{}))};
  Each<Formula> rest{!matches(bracket(Formula{})) || matches(bracket(Formula{} == Formula{}))};

  [[nodiscard]] Pattern lhs() const { return entry_comprehension(picked * rest); }
  [[nodiscard]] Matrix rhs() const { return entry_comprehension(rest * picked); }
  [[nodiscard]] Condition when() const { return !matches(picked, bracket(Formula{} == Formula{})); }
};

// Two cases with the same left side: in one step over the factors, each case that matches a factor applies.
struct PhaseOneTurnOn : Case {
  Matched<Formula> exponent;
  Matched<Formula> modulus;

  [[nodiscard]] Pattern lhs() const { return phase(exponent, modulus); }
  [[nodiscard]] Formula rhs() const { return phase(exponent + modulus, modulus); }
  [[nodiscard]] Condition when() const { return true; }
};

struct PhaseTwoTurnsOn : Case {
  Matched<Formula> exponent;
  Matched<Formula> modulus;

  [[nodiscard]] Pattern lhs() const { return phase(exponent, modulus); }
  [[nodiscard]] Formula rhs() const { return phase(exponent + modulus + modulus, modulus); }
  [[nodiscard]] Condition when() const { return true; }
};

struct PhaseTurns : Rule<"phase turns", Cases<PhaseOneTurnOn, PhaseTwoTurnsOn>> {};

// A rule that asks another: applies<R> in its condition, rewritten_by<R> on its right side.
struct AsTheSplitWrites : Rule<"as the split writes"> {
  Matched<Formula> entry;

  [[nodiscard]] Pattern lhs() const { return entry_comprehension(entry); }
  [[nodiscard]] Matrix rhs() const { return rewritten_by<normalize::ExponentialSplit>(entry_comprehension(entry)); }
  [[nodiscard]] Condition when() const { return applies<normalize::ExponentialSplit>(entry_comprehension(entry)); }
};

// Headers with a construct the matcher does not read yet, each in a different place: the left side, the condition, the
// right side, an Any outside the entry's own sum or product, a second Any, a run of matrix factors.
struct UsesAbs : Rule<"uses abs"> {
  Matched<Formula> value;

  [[nodiscard]] Pattern lhs() const { return entry_comprehension(abs(value)); }
  [[nodiscard]] Matrix rhs() const { return entry_comprehension(value); }
  [[nodiscard]] Condition when() const { return true; }
};

struct PowerOfTwoInWhen : Rule<"power of two in when"> {
  Matched<Index> count;
  Each<Formula> rest;

  [[nodiscard]] Pattern lhs() const { return entry_comprehension(count * rest); }
  [[nodiscard]] Matrix rhs() const { return entry_comprehension(rest * count); }
  [[nodiscard]] Condition when() const { return is_power_of_two(count); }
};

struct SignOnTheRight : Rule<"sign on the right"> {
  Matched<Formula> value;

  [[nodiscard]] Pattern lhs() const { return entry_comprehension(value); }
  [[nodiscard]] Matrix rhs() const { return entry_comprehension(sign(value)); }
  [[nodiscard]] Condition when() const { return true; }
};

struct AnyInsideAFactor : Rule<"any inside a factor"> {
  Any<Formula> picked{reads(row)};
  Each<Formula> rest;

  [[nodiscard]] Pattern lhs() const { return entry_comprehension(exp(picked + rest)); }
  [[nodiscard]] Matrix rhs() const { return entry_comprehension(exp(rest + picked)); }
  [[nodiscard]] Condition when() const { return true; }
};

struct TwoAnys : Rule<"two anys"> {
  Any<Formula> first{reads(row)};
  Any<Formula> second{reads(column)};
  Each<Formula> rest{does_not_read(any_index)};

  [[nodiscard]] Pattern lhs() const { return entry_comprehension(first * second * rest); }
  [[nodiscard]] Matrix rhs() const { return entry_comprehension(second * first * rest); }
  [[nodiscard]] Condition when() const { return true; }
};

struct AbsCase : Case {
  Matched<Formula> value;

  [[nodiscard]] Pattern lhs() const { return abs(value); }
  [[nodiscard]] Formula rhs() const { return value; }
  [[nodiscard]] Condition when() const { return true; }
};

struct CasesWithAbs : Rule<"cases with abs", Cases<PhaseOneTurnOn, AbsCase>> {};

struct MatrixRun : Rule<"matrix run"> {
  Each<Matrix> before;
  Matched<Matrix> last;

  [[nodiscard]] Pattern lhs() const { return before * last; }
  [[nodiscard]] Matrix rhs() const { return last; }
  [[nodiscard]] Condition when() const { return true; }
};

struct WindowWithoutRuns : Rule<"window without runs"> {
  Matched<Matrix> factor;

  [[nodiscard]] Pattern lhs() const { return leftmost(factor); }
  [[nodiscard]] Matrix rhs() const { return factor; }
  [[nodiscard]] Condition when() const { return true; }
};

struct GroupOnOneSide : Rule<"group on one side"> {
  Each<Formula> scale;
  Any<Matrix> leading;
  Each<Matrix> remaining;
  Matched<Matrix> others;

  [[nodiscard]] Pattern lhs() const {
    return each_group(sum_over(remaining, scale * kronecker(leading, remaining))) + others;
  }
  [[nodiscard]] Matrix rhs() const { return others; }
  [[nodiscard]] Condition when() const { return true; }
};

struct GroupWithRestrictedEnd : Rule<"group with restricted end"> {
  Each<Formula> scale;
  Any<Matrix> leading{matches(Matrix{})};
  Each<Matrix> remaining;
  Matched<Matrix> others;

  [[nodiscard]] Pattern lhs() const {
    return each_group(sum_over(remaining, scale * kronecker(leading, remaining))) + others;
  }
  [[nodiscard]] Matrix rhs() const {
    return each_group(kronecker(leading, sum_over(remaining, scale * remaining))) + others;
  }
  [[nodiscard]] Condition when() const { return true; }
};

struct GroupWithoutScales : Rule<"group without scales"> {
  Each<Matrix> terms;
  Matched<Matrix> others;

  [[nodiscard]] Pattern lhs() const { return each_group(sum_over(terms, terms)) + others; }
  [[nodiscard]] Matrix rhs() const { return each_group(sum_over(terms, terms)) + others; }
  [[nodiscard]] Condition when() const { return true; }
};

struct UnusedProductIterator : Rule<"unused product iterator"> {
  Each<Formula> iterator;
  Each<Formula> value;

  [[nodiscard]] Pattern lhs() const { return entry_comprehension(product_over(iterator, bracket(value == 0))); }
  [[nodiscard]] Matrix rhs() const { return entry_comprehension(value); }
  [[nodiscard]] Condition when() const { return true; }
};

struct ConditionalRightSide : Rule<"conditional right side"> {
  Matched<Formula> boundary;
  [[nodiscard]] Pattern lhs() const { return entry_comprehension(bracket(row < boundary)); }
  [[nodiscard]] Matrix rhs() const {
    return if_(boundary >= 0, entry_comprehension(bracket(row < boundary)), entry_comprehension(Formula(0)));
  }
  [[nodiscard]] Condition when() const { return true; }
};

// A planted guard: an equality bracket whose two sides the condition proves equal is 1 everywhere. The rewrite is as
// sound as the equality its condition asks, and no more.
struct ProvedEqualityIsOne : Rule<"proved equality is one"> {
  Matched<Formula> left;
  Matched<Formula> right;

  [[nodiscard]] Pattern lhs() const { return entry_comprehension(bracket(left == right)); }
  [[nodiscard]] Matrix rhs() const { return entry_comprehension(Formula(1)); }
  [[nodiscard]] Condition when() const { return left == right; }
};

// A planted guard: if_ in a right side never picks a branch for a condition the match leaves undecided. The entry is
// written as it is where it is proved positive, as the negative of its negative where that is refuted, and the rule
// does not apply where the sign is unknown.
struct SignedEntry : Rule<"signed entry"> {
  Matched<Formula> value;

  [[nodiscard]] Pattern lhs() const { return entry_comprehension(value); }
  [[nodiscard]] Matrix rhs() const {
    return if_(value > 0, entry_comprehension(value), Formula(-1) * entry_comprehension(Formula(-1) * value));
  }
  [[nodiscard]] Condition when() const { return true; }
};

// A planted guard: under each_group, when() is asked of each group, and a group it does not hold for is left as it is.
// Multiples of one matrix are merged only where their coefficients add up to a positive number.
struct PositiveLikeTerms : Rule<"positive like terms"> {
  Each<Formula> coefficient{does_not_read(any_index)};
  Matched<Matrix> base;
  Each<Matrix> others;

  [[nodiscard]] Pattern lhs() const { return each_group(sum_over(coefficient, coefficient * base)) + others; }
  [[nodiscard]] Matrix rhs() const {
    return each_group(exact_value(sum_over(coefficient, coefficient)) * base) + others;
  }
  [[nodiscard]] Condition when() const { return sum_over(coefficient, coefficient) > 0; }
};

// A planted guard: x.axes().size() is counted in each match, so a guard on it is decided, and what follows it in a
// conjunction is read only where it holds (substituting 0 for a row of two axes cannot be written).
struct OneAxisEach : Rule<"one axis each"> {
  Matched<Formula> entry;

  [[nodiscard]] Pattern lhs() const { return entry_comprehension(entry); }
  [[nodiscard]] Matrix rhs() const { return entry_comprehension(entry); }
  [[nodiscard]] Condition when() const {
    return row.axes().size() == 1 && column.axes().size() == 1 &&
           does_not_read(substitute(substitute(entry, row, 0), column, 0), any_index);
  }
};

// A planted guard: a periodic stencil, a sum over shifts of coefficient * [column == (row + shift) mod size], is read
// by its value at exploration, whatever order the pattern lists its factors in; and a comprehension on declared indices
// under a sum over the shifts reads one shift in each term.
struct PeriodicStencil : Rule<"periodic stencil"> {
  Each<Formula> shift;
  Each<Formula> coefficient;

  [[nodiscard]] Pattern lhs() const {
    return entry_comprehension(sum_over(shift, coefficient * bracket(column == mod(row + shift, row.range().size()))));
  }
  [[nodiscard]] Matrix rhs() const {
    const Index size = row.range().size();
    const Index source{Range(size)};
    const Index target{Range(size)};
    return sum_over(shift,
                    coefficient * entry_comprehension(bracket(mod(source + shift, size) == target), source, target));
  }
  [[nodiscard]] Condition when() const { return shift.size() >= 1; }
};

// A planted guard: the indices of a pair read as the axes of its coordinate only inside that comprehension, so a right
// side may use the same pair twice in a row. Gathering each column into (start, offset), offset of two values, and
// scattering it back is twice the identity.
struct GatherAndScatter : Rule<"gather and scatter"> {
  Matched<Formula> entry;

  [[nodiscard]] Pattern lhs() const { return entry_comprehension(entry); }
  [[nodiscard]] Matrix rhs() const {
    const Index size = row.range().size();
    const Index node{Range(size)};
    const Index start{Range(size)};
    const Index offset{Range(2)};
    const Matrix gather = entry_comprehension(bracket(node == mod(start + offset, size)), node, pair(start, offset));
    const Matrix scatter = entry_comprehension(bracket(node == mod(start + offset, size)), pair(start, offset), node);
    return exact_value(Formula(1) / 2) * (gather * scatter) * entry_comprehension(entry);
  }
  [[nodiscard]] Condition when() const {
    return row.axes().size() == 1 && column.axes().size() == 1 && row.range().size() == column.range().size();
  }
};

// A planted guard: a comparison is read as its half sum, 1/2 + (-1)^e / 2, whichever half the pattern writes first.
struct HalfFirst : Rule<"half first"> {
  Matched<Formula> exponent;
  Any<Formula> comparison{matches(Formula(1) / 2 + power(-1, exponent) / 2)};
  Each<Formula> rest;

  [[nodiscard]] Pattern lhs() const { return entry_comprehension(comparison * rest); }
  [[nodiscard]] Matrix rhs() const {
    return entry_comprehension(Formula(1) / 2 * rest) + entry_comprehension(power(-1, exponent) / 2 * rest);
  }
  [[nodiscard]] Condition when() const { return true; }
};
struct SignFirst : Rule<"sign first"> {
  Matched<Formula> exponent;
  Any<Formula> comparison{matches(power(-1, exponent) / 2 + Formula(1) / 2)};
  Each<Formula> rest;

  [[nodiscard]] Pattern lhs() const { return entry_comprehension(comparison * rest); }
  [[nodiscard]] Matrix rhs() const {
    return entry_comprehension(Formula(1) / 2 * rest) + entry_comprehension(power(-1, exponent) / 2 * rest);
  }
  [[nodiscard]] Condition when() const { return true; }
};

// A planted guard: a one_of(...) placeholder that only when() and the right side read is tried with each of its values.
// The entry is written as a third of three times itself, the one value whose square passes 5.
struct ScaledByAChoice : Rule<"scaled by a choice"> {
  Matched<Formula> entry;
  Matched<Index> factor{one_of(2, 3)};

  [[nodiscard]] Pattern lhs() const { return entry_comprehension(entry); }
  [[nodiscard]] Matrix rhs() const { return exact_value(Formula(1) / factor) * entry_comprehension(factor * entry); }
  [[nodiscard]] Condition when() const { return factor * factor > 5; }
};

// A planted guard: a group's one-value placeholder is read with that group's value. Summands that are each, among their
// alternatives, a multiple of one factor are taken together, whatever order a summand's alternatives are read in.
struct GroupsOfOneFactor : Rule<"groups of one factor"> {
  Matched<Formula> factor{!matches(1)};
  Each<Matrix> scaled;
  Each<Matrix> others;

  [[nodiscard]] Pattern lhs() const { return each_group(sum_over(scaled, factor * scaled)) + others; }
  [[nodiscard]] Matrix rhs() const { return each_group(factor * sum_over(scaled, scaled)) + others; }
  [[nodiscard]] Condition when() const { return true; }
};

// Two header rules, one waiting for the other, for the reduction order.
struct EnclosingMatrixInAMatrixRule : Rule<"enclosing matrix in a matrix rule"> {
  Matched<Formula> entry;
  [[nodiscard]] Pattern lhs() const { return entry_comprehension(entry); }
  [[nodiscard]] Matrix rhs() const { return entry_comprehension(entry); }
  [[nodiscard]] Condition when() const { return has_fixed_size(enclosing_matrix()); }
};

struct FirstHeader : Rule<"a first header"> {};
struct WaitingHeader : Rule<"a waiting header", WaitsFor<FirstHeader>> {};

static_assert(declaration::detail::checkRule<PhaseTurns>());
static_assert(declaration::detail::checkRule<AsTheSplitWrites>());
static_assert(declaration::detail::checkRule<UsesAbs>());
static_assert(declaration::detail::checkRule<PowerOfTwoInWhen>());
static_assert(declaration::detail::checkRule<SignOnTheRight>());
static_assert(declaration::detail::checkRule<AnyInsideAFactor>());
static_assert(declaration::detail::checkRule<TwoAnys>());
static_assert(declaration::detail::checkRule<MatrixRun>());
static_assert(declaration::detail::checkRule<CasesWithAbs>());
static_assert(declaration::detail::checkRule<ProvedEqualityIsOne>());
static_assert(declaration::detail::checkRule<SignedEntry>());
static_assert(declaration::detail::checkRule<PositiveLikeTerms>());
static_assert(declaration::detail::checkRule<OneAxisEach>());
static_assert(declaration::detail::checkRule<PeriodicStencil>());
static_assert(declaration::detail::checkRule<GatherAndScatter>());
static_assert(declaration::detail::checkRule<HalfFirst>());
static_assert(declaration::detail::checkRule<SignFirst>());
static_assert(declaration::detail::checkRule<ScaledByAChoice>());
static_assert(declaration::detail::checkRule<GroupsOfOneFactor>());

} // namespace marble::header_rules_test

namespace marble::normalize::header_test {

struct Program {
  mlir::MLIRContext context;
  mlir::OwningOpRef<mlir::ModuleOp> module;
  std::optional<Terms> terms;
  std::optional<Queries> queries;
  std::optional<Build> build;
  MatrixType type;
};

// A program of one size-by-size comprehension on `domain`.
inline std::unique_ptr<Program> program(std::string_view size, std::string_view domain = "") {
  auto out = std::make_unique<Program>();
  out->context.getOrLoadDialect<MarbleDialect>();
  const std::string text = std::string(R"mlir(marble.program ")mlir") + std::string(domain) + std::string(R"mlir(" {
      %0 = marble.comp "row", "column" (#marble.scalar<"1">) : !marble.matrix<[")mlir") +
                           std::string(size) + R"mlir("], [")mlir" + std::string(size) + R"mlir("]>
      marble.return %0 : !marble.matrix<[")mlir" +
                           std::string(size) + R"mlir("], [")mlir" + std::string(size) + R"mlir("]>
    })mlir";
  out->module = mlir::parseSourceString<mlir::ModuleOp>(text, &out->context);
  if (!out->module) {
    return nullptr;
  }
  auto programOp = *out->module->getOps<ProgramOp>().begin();
  out->terms.emplace(programOp.getLoc());
  auto queries = Queries::of(programOp, *out->terms, true);
  if (mlir::failed(queries)) {
    return nullptr;
  }
  out->queries.emplace(std::move(*queries));
  out->build.emplace(*out->queries);
  out->type = mlir::cast<MatrixType>(programOp.getBody().front().front().getResult(0).getType());
  return out;
}

inline std::optional<TermId> comprehension(Build &build, MatrixType type, std::string_view entry) {
  const std::optional<math::ExprId> body =
      build.queries().answered(math::parse_formula(build.queries().formulas(), entry));
  if (!body) {
    return std::nullopt;
  }
  return build.comp(type, "row", "column", *body);
}

// What a rule does at `term`: the right side of each redex it finds whose schedule allows it, as text.
inline std::optional<std::vector<std::string>> applications(const Rule &rule, Build &build, TermId term) {
  auto found = rule.match(build.queries(), term, {}, Operands::readAsTheyStand);
  if (mlir::failed(found)) {
    ADD_FAILURE() << rule.name << " does not match";
    return std::nullopt;
  }
  std::vector<std::string> out;
  for (const Redex &redex : found->redexes) {
    if (redex.patternRefusal) {
      continue;
    }
    const auto allowed = rule.condition(build.queries(), redex, {});
    if (mlir::failed(allowed)) {
      ADD_FAILURE() << rule.name << " has no condition";
      return std::nullopt;
    }
    if (!*allowed) {
      continue;
    }
    const auto built = rule.build(build, redex, {});
    if (mlir::failed(built) || !built->term) {
      ADD_FAILURE() << rule.name << " writes no right side";
      return std::nullopt;
    }
    out.push_back(text(build.terms(), *built->term));
  }
  return out;
}

// How many of the matches a rule finds at `term` its schedule holds back: a rule it waits for could apply there.
inline std::size_t heldBack(const Rule &rule, Build &build, TermId term) {
  const auto found = rule.match(build.queries(), term, {}, Operands::readAsTheyStand);
  if (mlir::failed(found)) {
    return 0;
  }
  return llvm::count_if(found->redexes, [&](const Redex &redex) {
    if (redex.patternRefusal) {
      return false;
    }
    const auto allowed = rule.condition(build.queries(), redex, {});
    return mlir::succeeded(allowed) && !*allowed;
  });
}

// The terms generated from each left side of a rule: of each case of a header, or of a rule of the old form.
template <class RuleClass> std::vector<TermId> subjects(Build &build, MatrixType type) {
  std::vector<TermId> out;
  const auto generate = [&](const declaration::Matrix &pattern) {
    llvm::append_range(out, testing::generatedTerms(build, type, pattern).value_or(std::vector<TermId>{}));
  };
  if constexpr (declaration::RuleHeader<RuleClass>) {
    declaration::HeaderRule<RuleClass>::forEachLeftSide([&](const auto &left) {
      if constexpr (std::same_as<std::remove_cvref_t<decltype(left)>, declaration::Formula>) {
        generate(declaration::entry_comprehension(left));
      } else {
        generate(left);
      }
    });
  } else {
    const RuleClass declaration;
    generate(declaration.lhs());
  }
  return out;
}

inline void expectSameApplications(const Rule &oldForm, const Rule &header, Build &build,
                                   llvm::ArrayRef<TermId> terms) {
  std::size_t applied = 0;
  for (const TermId term : terms) {
    SCOPED_TRACE(text(build.terms(), term));
    const auto before = applications(oldForm, build, term);
    const auto after = applications(header, build, term);
    ASSERT_TRUE(before.has_value());
    ASSERT_TRUE(after.has_value());
    EXPECT_EQ(*before, *after);
    applied += before->size();
  }
  EXPECT_GT(applied, 0U);
}

inline std::vector<TermId> entries(Build &build, MatrixType type, std::initializer_list<std::string_view> written) {
  std::vector<TermId> out;
  for (const auto entry : written) {
    const auto term = comprehension(build, type, entry);
    EXPECT_TRUE(term.has_value()) << entry;
    if (term) {
      out.push_back(*term);
    }
  }
  return out;
}

} // namespace marble::normalize::header_test
