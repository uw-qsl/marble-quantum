#include "RuleExamples.h"

#include "Dialect/Marble/EqualityOperands.h"
#include "Normalize/Transfer.h"
#include "RuleSubjects.h"
#include "RuleValues.h"
#include "Saturate/Stencil.h"
#include "Transforms/Flatten.h"
#include "marble/Dialect/Marble/MarbleOps.h"
#include "marble/math/Rewrite.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Parser/Parser.h"

#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/Process.h"
#include "llvm/Support/SaveAndRestore.h"

namespace marble::normalize::testing {
namespace {
mlir::LogicalResult addBoundarySubjects(Build &build, MatrixType type, Subjects &subjects) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): each read follows a MARBLE_CHECK or an ASSERT_TRUE on the value
  auto &queries = build.queries();
  const auto entry = [&](std::string_view input, MatrixType shape) -> mlir::FailureOr<TermId> {
    MARBLE_CHECK(body, queries.answered(math::parse_formula(queries.formulas(), input)));
    return build.comp(shape, "row", "column", *body);
  };
  // Fill a comparison's operands on and just outside an integer boundary. Reuse each predicate
  // as a condition, as a scalar factor, and under a summation index.
  for (const auto operand : {"0", "1", "-1", "0.5", "1 / 2", "-0.5", "$column", "$column + 1"}) {
    for (const auto value : {"$row", "$row >> 1", "$row mod 2", "(($row - $column) mod (2 ^ n))"}) {
      const auto condition = std::format("{} == {}", value, operand);
      for (const auto &input : {std::format("[{}]", condition), std::format("[{} or $column == 1]", condition),
                                std::format("[$row < $column] * [{}]", condition),
                                std::format("sum $k : Range 2. [$k == {}] * ([{}] + $k)", operand, condition)}) {
        MARBLE_CHECK(term, entry(input, type));
        subjects.insert(*term);
      }
    }
  }
  // Substitution must preserve the meaning of operations that distinguish Index from
  // Value. Brackets and conditionals are integer-valued pin images with scalar IR sort.
  for (const auto image : {"[$row == $column]", "(if $row == $column then 1 else 0)", "($row mod 2)"}) {
    for (const auto powerTest : {"2 ^ ($k - 1) == 0", "0 == 2 ^ ($k - 1)", "2 ^ $k == 1"}) {
      MARBLE_CHECK(term, entry(std::format("sum $k : Range 2. [$k == {}] * [{}]", image, powerTest), type));
      subjects.insert(*term);
    }
  }
  for (const auto input :
       {"(-1) ^ ($row + $column)", "2 ^ ($row - $column)", "2.0 ^ ($row - $column)", "phase($row + $column, 4)",
        "2 * pi * im * $row / 4 - $column", "exp(2 * pi * im * $row / 4 - $column)", "($row - $column) mod (2 ^ n)",
        "[$row == ($column + 1) mod (2 ^ n)] + 2 * [$column == $row]", "[($row & $column) == 0]",
        "[($row & 1) == ($column & 1)]", "($row mod 2) * ($row + $column)", "($row + 1) * ($column + 2)",
        "($row + 1) * ($row + 2) * ($row + $column)"}) {
    MARBLE_CHECK(term, entry(input, type));
    subjects.insert(*term);
  }
  for (const auto axis : {"$row", "$column"}) {
    for (const auto offset : {1, 2}) {
      for (const auto &input : {std::format("[$row == $column] * ({} + 1) ^ {}", axis, offset + 1),
                                std::format("{} + [$column == ($row + {}) mod (2 ^ n)]", offset, offset)}) {
        MARBLE_CHECK(term, entry(input, type));
        subjects.insert(*term);
      }
    }
  }
  const auto pair = build.shape({type.getRows().getSizes().front(), type.getRows().getSizes().front()});
  // The rectangular comparison can split an unread axis without preceding scale extraction.
  for (const auto &[input, shape] :
       {std::pair{"($row.1 + $column.1) * ($row.2 + $column.2)", build.type(pair, pair)},
        std::pair{"[$row.1 == $column.1] * [$row.2 < $column.2] + [$row.1 != $column.1]", build.type(pair, pair)},
        std::pair{"[$row <= $column.1]", build.type(type.getRows(), pair)}}) {
    MARBLE_CHECK(term, entry(input, shape));
    subjects.insert(*term);
  }
  MARBLE_CHECK(a, entry("[$row == $column]", type));
  MARBLE_CHECK(b, entry("$row + 2 * $column", type));
  MARBLE_CHECK(two, build.integer(2));
  MARBLE_CHECK(sa, build.scale(*two, *a));
  MARBLE_CHECK(sb, build.scale(*two, *b));
  MARBLE_CHECK(ab, build.joined(Kind::matmul, {*a, *b}));
  MARBLE_CHECK(bb, build.joined(Kind::matmul, {*b, *b}));
  for (const auto pieces : {std::array{*sa, *sb}, std::array{*a, *sa}, std::array{*ab, *bb}}) {
    MARBLE_CHECK(term, build.join(Kind::add, type, pieces));
    subjects.insert(*term);
  }
  const auto fixed = build.type(build.shape({*two}), build.shape({*two}));
  MARBLE_CHECK(smallA, entry("$row + 1", fixed));
  MARBLE_CHECK(smallB, entry("2 * $column", fixed));
  MARBLE_CHECK(fixedLeft, build.joined(Kind::kron, {*smallA, *b}));
  MARBLE_CHECK(fixedRight, build.joined(Kind::kron, {*smallB, *b}));
  MARBLE_CHECK(sum, build.join(Kind::add, build.terms().at(*fixedLeft).type, {*fixedLeft, *fixedRight}));
  subjects.insert(*sum);
  MARBLE_CHECK(left, entry("[$row == ($column + $a) mod (2 ^ n)]", type));
  MARBLE_CHECK(right, entry("($b + 1) * [$row == $column]", type));
  MARBLE_CHECK(product, build.joined(Kind::matmul, {*left, *right}));
  MARBLE_CHECK(inner, build.family(Kind::sum, "b", build.shape({*two}), *product));
  MARBLE_CHECK(outer, build.family(Kind::sum, "a", build.shape({*two}), *inner));
  subjects.insert(*outer);
  MARBLE_CHECK(family, build.family(Kind::sum, "b", build.shape({*two}), *right));
  subjects.insert(*family);
  return mlir::success();
  // NOLINTEND(bugprone-unchecked-optional-access)
}

} // namespace

// Embed one subject in equal-valued contexts. The row pin makes the scalar sum
// collapse to the original entry. Matrix terms use a family with a single active index.
mlir::FailureOr<Subjects> atPositions(Build &build, TermId subject) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): each read follows a MARBLE_CHECK or an ASSERT_TRUE on the value
  Subjects positions;
  const auto &term = build.terms().at(subject);
  MARBLE_CHECK(one, build.integer(1));
  const auto indexName = build.fresh("position");
  MARBLE_CHECK(index, build.variable(indexName));
  MARBLE_CHECK(binder, build.family(Kind::sum, indexName, build.shape({*one}), subject));
  positions.insert(*binder);
  if (term.kind == Kind::comp) {
    MARBLE_CHECK(product, build.formula({.op = math::FormulaOp::mul, .args = {*one, term.formula}}));
    MARBLE_CHECK(factor, build.comp(term.type, term.row, term.col, *product));
    positions.insert(*factor);
    auto &queries = build.queries();
    const auto shape = term.type.getRows();
    const auto extents = shape.getSizes();
    MARBLE_CHECK(rowValue, build.whole(term.row, shape));
    MARBLE_CHECK(indexValue, build.whole(indexName, shape));
    MARBLE_CHECK(equal, build.pin(*rowValue, *indexValue));
    const std::array substitution{math::Substitution{.name = term.row, .image = *index}};
    MARBLE_CHECK(replaced, queries.answered(math::substitute(queries.formulas(), term.formula, substitution)));
    MARBLE_CHECK(body, build.product({*equal, *replaced}));
    MARBLE_CHECK(bound, queries.answered(math::abstract(queries.formulas(), *body, indexName)));
    MARBLE_CHECK(
        sum, build.formula({.op = math::FormulaOp::sum, .args = {*bound}, .shape = {extents.begin(), extents.end()}}));
    MARBLE_CHECK(collapsed, build.comp(term.type, term.row, term.col, *sum));
    positions.insert(*collapsed);
  } else {
    MARBLE_CHECK(factor, build.scale(*one, subject));
    positions.insert(*factor);
  }
  return positions;
  // NOLINTEND(bugprone-unchecked-optional-access)
}

namespace {
std::string readingText(const declaration::Reading &reading) {
  const auto *axis = !reading.index.expired()                    ? "an index it declares"
                     : reading.axis == declaration::Axis::row    ? "row"
                     : reading.axis == declaration::Axis::column ? "column"
                                                                 : "any_index";
  return std::format("{}({})", reading.required ? "reads" : "does_not_read", axis);
}
} // namespace

std::string placeholderText(const declaration::Expression &placeholder, RuleForm form) {
  // A header's Each takes any number of terms, its Matched at least one; the old form's Each binds each term apart and
  // its Matched takes any number.
  std::string out = placeholder.oneOccurrence                            ? "Any<Formula>"
                    : form == RuleForm::header && placeholder.takesAPart ? "Matched<Formula>"
                    : form == RuleForm::header || placeholder.separate   ? "Each<Formula>"
                                                                         : "Matched<Formula>";
  llvm::SmallVector<std::string> requirements;
  for (const auto &reading : placeholder.readings)
    requirements.push_back(readingText(reading));
  for (const auto &condition : placeholder.conditions)
    requirements.push_back(condition.reading() ? readingText(*condition.reading()) : "a requirement on its form");
  if (!requirements.empty())
    out += "{" + llvm::join(requirements, ", ") + "}";
  return out;
}

std::string boundText(const Queries &queries, const declaration::Expression &placeholder, RuleForm form) {
  llvm::SmallVector<std::string> parts;
  for (const auto &part : placeholder.boundFormulas()) {
    const auto written = math::text(queries.formulas(), part.value);
    parts.push_back(written.contains(' ') ? "(" + written + ")" : written);
  }
  return std::format("{} (here {})", placeholderText(placeholder, form),
                     parts.empty() ? "1" : llvm::join(parts, " * "));
}

std::string boundHolder(const Queries &queries, const declaration::ExpressionRef &root, HoldsParts holds,
                        RuleForm form) {
  llvm::SmallVector<declaration::ExpressionRef> pending{root};
  llvm::SmallPtrSet<const declaration::Expression *, 16> seen;
  while (!pending.empty()) {
    const auto part = pending.pop_back_val();
    if (!part || !seen.insert(part.get()).second)
      continue;
    llvm::append_range(pending, part->operands);
    if (part->form == declaration::Form::formula && !part->boundFormulas().empty() && holds(*part))
      return boundText(queries, *part, form);
  }
  return {};
}

std::string holderIn(declaration::Scope &scope, const declaration::Matrix &left, HoldsParts holds, RuleForm form) {
  const llvm::SaveAndRestore active(declaration::FrameworkAccess::currentScope(), &scope);
  if (!declaration::matches(scope, left, [] { return true; }))
    return {};
  return boundHolder(scope.queries, declaration::FrameworkAccess::expression(left), holds, form);
}

mlir::FailureOr<mlir::OwningOpRef<ProgramOp>> programReturning(Terms &terms, ProgramOp program, TermId term) {
  mlir::OwningOpRef<ProgramOp> copy = mlir::cast<ProgramOp>(program->clone());
  const auto result = exportTerm(terms, term, *copy, KroneckerGroups::asWritten);
  copy->getBody().front().getTerminator()->setOperand(0, result);
  if (mlir::failed(marble::detail::flattenMatrixOperands(*copy)))
    return mlir::failure();
  return copy;
}

void withRuleExamples(const RegisteredRule &rule, InspectExamples inspect) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): each read follows a MARBLE_CHECK or an ASSERT_TRUE on the value
  mlir::MLIRContext context;
  auto *dialect = context.getOrLoadDialect<MarbleDialect>();
  // A deliberately nonterminating fault uses the same exploration limit as its
  // healthy control. Production builds and ordinary suite runs use the default.
  if (const auto limit = llvm::sys::Process::GetEnv("MARBLE_TEST_RULE_NODES")) {
    auto budget = dialect->getBudget();
    ASSERT_FALSE(llvm::StringRef(*limit).getAsInteger(10, budget.exploration_nodes));
    ASSERT_TRUE(mlir::succeeded(dialect->setBudget(budget)));
  }
  auto module = mlir::parseSourceString<mlir::ModuleOp>(R"mlir(
    marble.program "n >= 1" {
      %0 = marble.comp "row", "column" (#marble.scalar<"0">) : !marble.matrix<["2 ^ n"], ["2 ^ n"]>
      marble.return %0 : !marble.matrix<["2 ^ n"], ["2 ^ n"]>
    })mlir",
                                                        &context);
  ASSERT_TRUE(module);
  auto program = *module->getOps<ProgramOp>().begin();
  Terms terms(program.getLoc());
  auto queries = Queries::of(program, terms, true);
  ASSERT_TRUE(mlir::succeeded(queries));
  if (rule.prepare) {
    ((*queries).*rule.prepare)();
  }
  Build build(*queries);
  Driver driver(build, {});
  const auto type = program.getBody().front().getTerminator()->getOperand(0).getType();
  const auto matrix = mlir::cast<MatrixType>(type);
  Subjects subjects;
  ASSERT_TRUE(mlir::succeeded(addBoundarySubjects(build, matrix, subjects)));
  for (const auto &pattern : rule.patterns()) {
    const auto generated = generatedTerms(build, matrix, pattern);
    ASSERT_TRUE(generated.has_value());
    subjects.insert(generated->begin(), generated->end());
  }
  math::Context contextForValues;
  math::ExactExprs exact(contextForValues, queries->formulas());
  for (const auto subject : llvm::to_vector(subjects)) {
    for (const auto spelling : spellings) {
      const auto equivalent = spell(build, subject, spelling);
      ASSERT_TRUE(mlir::succeeded(equivalent)) << text(terms, subject);
      subjects.insert(*equivalent);
    }
  }
  inspect(build, driver, program, exact, subjects);
  // NOLINTEND(bugprone-unchecked-optional-access)
}

std::optional<std::string> equalityErrorIn(const Build &build, TermId root) {
  llvm::DenseSet<TermId> seen;
  llvm::SmallVector<TermId> pending{root};
  while (!pending.empty()) {
    const auto id = pending.pop_back_val();
    if (!seen.insert(id).second)
      continue;
    const auto &term = build.terms().at(id);
    if (term.kind == Kind::comp || term.kind == Kind::scale) {
      if (const auto error = marble::detail::equalityError(build.queries().formulas(), term.formula))
        return error;
    }
    llvm::append_range(pending, term.operands);
  }
  return std::nullopt;
}

void checkRightSide(Build &build, TermId subject, const Redex &redex, math::ExactExprs &exact) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): each read follows a MARBLE_CHECK or an ASSERT_TRUE on the value
  const auto rhs = declaration::writeRightSide(build, redex, {});
  ASSERT_TRUE(mlir::succeeded(rhs) && rhs->term.has_value()) << "Build a right side for every accepted instance.";
  // Deliberately ill-typed boundary inputs still exercise the guard and exact-value
  // oracle. A rule on a well-typed input must also preserve the equality operand types.
  if (const auto error = equalityErrorIn(build, *rhs->term)) {
    EXPECT_TRUE(equalityErrorIn(build, subject).has_value())
        << "Right-side equality failed. Compare Index operands in rhs(). " << *error << "\n"
        << text(build.terms(), subject) << " -> " << text(build.terms(), *rhs->term);
  }
  for (const auto size : {1, 2}) {
    const math::Names names{.params = {{"n", math::Integer(size)}}};
    ASSERT_TRUE(sameRuleValue(build.terms(), subject, *rhs->term, exact, names)) << "n = " << size;
  }
  // NOLINTEND(bugprone-unchecked-optional-access)
}

namespace {

void checkAcceptedVariants(Build &build, Driver &driver, const RegisteredRule &rule, TermId subject,
                           math::ExactExprs &exact) {
  Subjects spellingsOfSubject;
  spellingsOfSubject.insert(subject);
  for (const auto spelling : spellings) {
    const auto other = spell(build, subject, spelling);
    ASSERT_TRUE(mlir::succeeded(other));
    spellingsOfSubject.insert(*other);
  }
  Subjects variants = spellingsOfSubject;
  for (const auto spelling : spellingsOfSubject) {
    const auto positions = atPositions(build, spelling);
    ASSERT_TRUE(mlir::succeeded(positions));
    variants.insert(positions->begin(), positions->end());
  }
  const auto reduce = [&](TermId term, const Env &env) { return driver.normal(term, env, ReductionOf::alternative); };
  for (const auto variant : variants) {
    SCOPED_TRACE(text(build.terms(), variant));
    declaration::Scope scope{
        .queries = build.queries(), .term = variant, .reduce = reduce, .projectFormula = saturate::matchPeriodicSum};
    const auto found = rule.find(scope);
    ASSERT_TRUE(mlir::succeeded(found));
    for (const auto &redex : *found) {
      if (!redex.patternRefusal)
        ASSERT_NO_FATAL_FAILURE(checkRightSide(build, variant, redex, exact));
    }
  }
}

} // namespace

void checkGeneratedMatch(const RegisteredRule &rule, std::uint64_t *generationWork) {
  withRuleExamples(rule, [&](Build &build, Driver &driver, ProgramOp program, math::ExactExprs &exact,
                             const Subjects &) {
    const auto type = mlir::cast<MatrixType>(program.getBody().front().getTerminator()->getOperand(0).getType());
    Subjects vocabulary;
    ASSERT_TRUE(mlir::succeeded(addBoundarySubjects(build, type, vocabulary)));
    Subjects instances;
    const auto reduce = [&](TermId term, const Env &env) { return driver.normal(term, env, ReductionOf::alternative); };
    const auto hasMatch = [&]() -> bool {
      for (const auto subject : instances) {
        if (rule.overlap) {
          EXPECT_EQ(rule.overlap(build.queries(), subject), std::nullopt)
              << text(build.terms(), subject) << ": a term two placeholders' requirements both accept";
        }
        declaration::Scope scope{.queries = build.queries(),
                                 .term = subject,
                                 .reduce = reduce,
                                 .projectFormula = saturate::matchPeriodicSum};
        const auto matches = rule.find(scope);
        EXPECT_TRUE(mlir::succeeded(matches));
        if (mlir::failed(matches))
          return false;
        for (const auto &redex : *matches) {
          if (!redex.patternRefusal) {
            SCOPED_TRACE(text(build.terms(), subject));
            checkAcceptedVariants(build, driver, rule, subject, exact);
            if (generationWork) {
              const auto &meter = build.queries().context();
              meter.settle_work();
              *generationWork += meter.work_spent() + build.terms().size();
            } else {
              ::testing::Test::RecordProperty("generated_left_side", text(build.terms(), subject));
            }
            return true;
          }
        }
      }
      return false;
    };
    for (const auto &pattern : rule.patterns()) {
      const auto generated = generatedTerms(build, type, pattern);
      ASSERT_TRUE(generated);
      instances.insert(generated->begin(), generated->end());
    }
    if (hasMatch())
      return;
    instances.clear();
    for (const auto &pattern : rule.patterns())
      ASSERT_TRUE(mlir::succeeded(fillPattern(build, type, pattern, vocabulary, instances)));
    ASSERT_TRUE(hasMatch())
        << "No instance generated from this left side matched its guard. Check lhs() and when() against the proof.";
  });
}

void checkPositionedRightSides(const RegisteredRule &rule) {
  withRuleExamples(rule, [&](Build &build, Driver &driver, ProgramOp, math::ExactExprs &exact,
                             const Subjects &originals) {
    const auto &terms = build.terms();
    Subjects subjects;
    // The rule can also accept the containing entry or family. Check what it
    // actually writes there, even when its guard declined the bare spelling.
    for (const auto subject : originals) {
      const auto positions = atPositions(build, subject);
      ASSERT_TRUE(mlir::succeeded(positions)) << text(terms, subject);
      subjects.insert(positions->begin(), positions->end());
    }

    const auto reduce = [&](TermId term, const Env &env) { return driver.normal(term, env, ReductionOf::alternative); };
    for (const auto subject : subjects) {
      SCOPED_TRACE(text(terms, subject));
      declaration::Scope scope{
          .queries = build.queries(), .term = subject, .reduce = reduce, .projectFormula = saturate::matchPeriodicSum};
      const auto found = rule.find(scope);
      ASSERT_TRUE(mlir::succeeded(found));
      for (const auto &redex : *found) {
        if (!redex.patternRefusal) {
          ASSERT_NO_FATAL_FAILURE(checkRightSide(build, subject, redex, exact));
        }
      }
    }
  });
}

} // namespace marble::normalize::testing
