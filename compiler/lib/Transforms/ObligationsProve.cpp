// The decision of a site: proved by its path or its facts, witnessed, undecided or refused; and the band that writes
// a lookup's guard.

#include "ObligationsAnalyzer.h"

#include <format>

#include "marble/Transforms/Faults.h"
#include "marble/math/BudgetCuts.h"

namespace marble::obligations {

using math::ExprId;
using math::FormulaOp;
using math::PolyId;

// A lookup written under the guard that bounds each index by its table's shape: [i - j + 2 >= 0 and i - j + 2 < 5] *
// st[...].
std::string Analyzer::bandOf(const Site &site) {
  const auto table = tables_.find(site.table);
  if (table == tables_.end()) {
    return "";
  }
  const auto sizes = mlir::cast<TableOp>(table->second).getShape().getSizes();
  std::string band;
  for (std::size_t r = 0; r < site.operands.size() && r < sizes.size(); ++r) {
    const std::string index = text(site.operands[r]);
    band += std::format("{}{} >= 0 and {} < {}", band.empty() ? "" : " and ", index, index, text(sizes[r]));
  }
  return std::format("[{}] * {}", band, text(site.node));
}

// The bracket of the requirement, where a program can write it and it works: an integer condition on a variable or a
// parameter (a false constant empties the program, and a number's text is the compiler's), holding no site of its own
// (it would reach that one), naming no formula's binder and no variable a binder renamed, and met somewhere under the
// path (or it only empties the matrix: [i == 0] * 2^(i - 1), 2^(-n) on n >= 1, F(2) of 2^(N - 3)).
std::string Analyzer::writableGuard(const Site &site, const std::string &requirement) {
  const Convention c = site.convention;
  const bool atLeastZero =
      c == Convention::negativeIndexPower || c == Convention::negativeShift || c == Convention::negativeParity;
  if (!atLeastZero && !mustNotBeZero(c)) {
    return {};
  }
  const ExprId operand = site.operands[0];
  const std::expected<PolyId, math::Error> form = canon(site, operand);
  if (!form.has_value() || ctx_->constant_value(*form).has_value() || hasSites(operand) ||
      math::sort(*formulas_, operand) != math::Sort::index || requirement.find('#') != std::string::npos ||
      anyFormula(*formulas_, operand, [](const math::Formula &f) {
        return f.op == FormulaOp::sum || f.op == FormulaOp::prod;
      })) { // whose bound variable no program can name
    return {};
  }
  for (const math::Scope::Variable *variable : site.scope.variables()) {
    const std::size_t digits = variable->name.find_last_not_of("0123456789");
    const bool renamed =
        digits != std::string::npos && digits + 1 < variable->name.size() && variable->name[digits] == '_';
    if (renamed && mentions(requirement, variable->name)) {
      return {};
    }
  }
  // a point of the domain where the path and the bracket hold: the search for a site that is reached wherever they do
  const auto integer = [&](std::int64_t k) {
    return made(math::Formula{.op = FormulaOp::integer, .number = math::Rational(k)});
  };
  const std::expected<ExprId, math::Error> zero = integer(0);
  const std::expected<ExprId, math::Error> always = integer(-1);
  if (!zero.has_value() || !always.has_value()) {
    return {};
  }
  const std::expected<ExprId, math::Error> bracket =
      atLeastZero ? made(math::Formula{.op = FormulaOp::le, .args = {*zero, operand}})
                  : made(math::Formula{.op = FormulaOp::ne, .args = {operand, *zero}});
  if (!bracket.has_value()) {
    return {};
  }
  Site probe = site;
  probe.convention = Convention::negativeParity;
  probe.operands = {*always};
  probe.path = extended(site.path, *bracket);
  std::string why;
  const std::expected<std::optional<Witness>, math::Error> met = witness(probe, why);
  return met.has_value() && met->has_value() ? "[" + requirement + "]" : std::string();
}

// A budget's refusal is the site's state; any other error is a broken rule, which fails the pass.
std::expected<Obligation, math::Error> Analyzer::decide(const Site &site) {
  Obligation out{.convention = site.convention,
                 .op = site.op,
                 .site = text(site.node),
                 .innermostGuard = innermostGuard(site.path)};
  const auto of = [&](std::size_t i) { return text(site.operands[i]); };
  const math::BudgetCuts cuts(*ctx_);
  std::expected<bool, math::Error> proved = false;
  switch (site.convention) {
  case Convention::zeroDenominator:
  case Convention::logZero:
  case Convention::divZero:
  case Convention::modZero:
  case Convention::phaseZero:
    out.requirement = of(0) + " != 0";
    proved = provedNonzero(site, site.operands[0]);
    break;
  case Convention::negativeShift:
  case Convention::negativeParity:
    out.requirement = of(0) + " >= 0";
    proved = provedNonneg(site, site.operands[0]);
    break;
  case Convention::zeroBasePower: {
    // e >= 0 or b != 0; b != 0 alone where e is a negative constant (b^-1: its first part is no condition)
    const std::expected<PolyId, math::Error> exponent = canon(site, site.operands[0]);
    const std::optional<math::Rational> k =
        exponent.has_value() ? ctx_->constant_value(*exponent) : std::optional<math::Rational>();
    out.requirement = (k.has_value() && k->sign() < 0 ? "" : of(0) + " >= 0 or ") + of(1) + " != 0";
    proved = provedNonneg(site, site.operands[0]);
    if (proved.has_value() && !*proved) {
      const ExprId base = site.operands[1];
      proved = isUnit(*formulas_, base) ? std::expected<bool, math::Error>(true) : provedNonzero(site, base);
    }
    break;
  }
  case Convention::negativeIndexPower: {
    out.requirement = of(0) + " >= 0";
    proved = isUnit(*formulas_, site.operands[1]) ? std::expected<bool, math::Error>(true)
                                                  : provedNonneg(site, site.operands[0]);
    break;
  }
  case Convention::bitPosition:
  case Convention::maskPosition:
    out.requirement = "0 <= " + of(0) + " < the width of the range of " + of(1);
    proved = provedPosition(site);
    break;
  case Convention::lookupOutside:
    out.requirement = "each index of " + site.table + "[...] is a value of the table's index type";
    proved = provedLookup(site);
    out.band = bandOf(site);
    break;
  }
  const auto refused = [&](const math::Error &error) -> std::expected<Obligation, math::Error> {
    if (error.code != math::ErrorCode::budget_exceeded) {
      return std::unexpected(error);
    }
    out.state = State::refused;
    out.refusal = error;
    return out;
  };
  if (!proved.has_value()) {
    return refused(proved.error());
  }
  if (auto cut = cuts.refusal(); cut.has_value()) {
    return refused(*cut);
  }
  if (*proved) {
    out.state = State::proved;
    return out;
  }
  std::string why;
  std::expected<std::optional<Witness>, math::Error> found = witness(site, why);
  if (!found.has_value()) {
    return refused(found.error());
  }
  if (!found->has_value()) { // closed operands whose exact values reach the convention: reached wherever the path is
    const std::expected<std::optional<Site>, math::Error> byValue = reachedByValue(site);
    if (!byValue.has_value()) {
      return refused(byValue.error());
    }
    if (byValue->has_value()) {
      found = witness(**byValue, why);
      if (!found.has_value()) {
        return refused(found.error());
      }
    }
  }
  if (auto cut = cuts.refusal(); cut.has_value()) {
    return refused(*cut);
  }
  if (found->has_value()) {
    out.state = State::witnessed;
    out.witness = **found;
    out.ends = endsOf(site);
    out.guard = writableGuard(site, out.requirement);
    return out;
  }
  out.state = compilerFault(CompilerFault::obligation_unknown_silent) ? State::proved : State::undecided;
  out.reason = why;
  const ExprId scalar = site.convention == Convention::zeroBasePower ? site.operands[1] : site.operands[0];
  if (std::expected<Nonzero, math::Error> fact = nonzero(site, scalar);
      fact.has_value() && *fact == Nonzero::data && math::sort(*formulas_, scalar) == math::Sort::scalar) {
    out.reason = "it depends on a const's value or a scalar table's entries: undecided at check, decided at eval and "
                 "compile, where they are given (4.5)";
  }
  return out;
}

} // namespace marble::obligations
