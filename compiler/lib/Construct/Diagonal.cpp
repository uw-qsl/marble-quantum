#include "Construct/Diagonal.h"
#include "Construct/EntryValue.h"

#include "Construct/Loader.h"
#include "Construct/PredicatePlan.h"
#include "Normalize/Declarations/DeclarationReading.h"
#include "marble/Support/Check.h"
#include "llvm/ADT/STLExtras.h"

namespace marble::construct {

namespace {
mlir::FailureOr<std::optional<DiagonalWeight>> readDiagonal(MatchContext &cx, const normalize::Term &comp,
                                                            const normalize::Env &env);
} // namespace

// Read once for a comprehension under its environment: a later ask is answered from what the first found, as a memo
// of the queries is (only an answered, decided read is kept, and none while a dev check's questions run).
mlir::FailureOr<std::optional<DiagonalWeight>> diagonalOf(MatchContext &cx, const normalize::Term &comp,
                                                          const normalize::Env &env) {
  const math::Context &ctx = cx.queries.context();
  const bool keeps = !math::development_check_running();
  DiagonalReads::Key key;
  if (keeps) {
    if (!cx.diagonalReads)
      cx.diagonalReads = std::make_shared<DiagonalReads>();
    key = {comp.formula.value(), comp.type.getAsOpaquePointer(), comp.row, comp.col, cx.queries.environmentKey(env)};
    if (const auto known = cx.diagonalReads->byEntry.find(key); known != cx.diagonalReads->byEntry.end())
      return known->second;
  }
  const std::uint64_t undecided = ctx.undecided();
  auto read = readDiagonal(cx, comp, env);
  if (mlir::succeeded(read) && keeps && !ctx.meter_refused() && ctx.undecided() == undecided)
    cx.diagonalReads->byEntry.try_emplace(std::move(key), *read);
  return read;
}

namespace {

mlir::FailureOr<std::optional<DiagonalWeight>> readDiagonal(MatchContext &cx, const normalize::Term &comp,
                                                            const normalize::Env &env) {
  using Out = std::optional<DiagonalWeight>;
  std::optional<std::optional<std::vector<math::ExprId>>> factors = cx.queries.diagonalWeight(comp, env);
  if (!factors) {
    return mlir::failure();
  }
  if (!factors->has_value()) {
    return Out();
  }
  DiagonalWeight out{.factors = {}, .readsFamilies = false, .constants = {}, .reading = {}, .axes = {}};
  for (const math::ExprId factor : **factors) {
    const auto value = entryValue(cx.queries.formulas(), factor);
    if (value == factor) {
      out.factors.push_back(factor);
    } else {
      MARBLE_CHECK(parts, cx.queries.factors(comp, env, value));
      llvm::append_range(out.factors, *parts);
    }
  }
  for (const math::ExprId f : out.factors) {
    std::optional<std::vector<math::Axis>> axes = cx.queries.reads(comp, env, f);
    if (!axes) {
      return mlir::failure();
    }
    if (axes->empty()) {
      out.constants.push_back(f);
      continue;
    }
    // A test the comparisons decide on every value of the coordinate varies with nothing (a component of extent 1
    // compared with its one value: the entry loader's diagonal of the pair of coordinates): one true there is 1, no
    // factor; one false there makes the product zero, a closed 0 (as the reading of the factors folds a test it
    // decides itself).
    MARBLE_CHECK(decided, decidedOnEveryValue(cx, comp, env, f));
    if (*decided) {
      if (!**decided) {
        MARBLE_CHECK(zero, cx.build.integer(math::Integer(0)));
        out.constants.push_back(*zero);
      }
      continue;
    }
    out.reading.push_back(f);
    out.axes.push_back(*std::move(axes));
  }
  const auto readsOutsideEntry = [&](const math::Axis &axis) { return axis.name != comp.row && axis.name != comp.col; };
  if (env.empty() || llvm::none_of(out.axes, [&](const auto &axes) { return llvm::any_of(axes, readsOutsideEntry); })) {
    return Out(std::move(out));
  }
  std::optional<math::ExprId> u = cx.build.product(out.factors);
  if (!u) {
    return mlir::failure();
  }
  std::optional<FamilyReads> reads = familiesRead(cx, comp, env, *u);
  if (!reads) {
    return mlir::failure();
  }
  out.readsFamilies = !reads->families.empty();
  return Out(std::move(out));
}

} // namespace

} // namespace marble::construct

namespace marble::normalize::declaration {

bool DeclarationReading::usesMatchedDiagonalWeight(Term term) {
  return matchedDiagonalWeight_ == operands(term).front() ||
         fault("Read the weight matched by diagonal_with_entry in lhs()", node(term).source);
}

const construct::DiagonalWeight *DeclarationReading::weightFactors(Term term) {
  if (const auto known = weightFactors_.find(term.position); known != weightFactors_.end())
    return known->second.get();
  std::shared_ptr<const construct::DiagonalWeight> factors;
  if (!scope_.failed && usesMatchedDiagonalWeight(term)) {
    // The diagonal pattern has already proved the support. Read those same factors through the shared query.
    auto weight = scope_.answer(construct::diagonalOf(match_, scope_.entry(), scope_.env));
    if (weight && *weight) {
      commonCoordinateLayout_ = true;
      if (!(**weight).readsFamilies)
        factors = std::make_shared<const construct::DiagonalWeight>(std::move(**weight));
    }
  }
  weightFactors_.try_emplace(term.position, factors);
  return factors.get();
}

std::optional<math::XId> DeclarationReading::closedProduct(Term factors) {
  if (const auto known = closedProducts_.find(factors.position); known != closedProducts_.end())
    return known->second;
  std::optional<math::XId> product;
  if (const auto *weight = weightFactors(factors)) {
    if (const auto value = scope_.answer(match_.build.product(weight->constants)))
      product = exact_.scalar(*value);
  }
  closedProducts_.try_emplace(factors.position, product);
  return product;
}

} // namespace marble::normalize::declaration
