#include "FactoredReads.h"

#include <string>

#include <algorithm>
#include <compare>
#include <span>
#include <vector>

#include "Canonicalizer.h"
#include "Cost.h"
#include "FormulaArena.h"
#include "Metered.h"
#include "Store.h"
#include "marble/math/CheckForCompilationStop.h"
#include "marble/math/Faults.h"
#include "marble/math/Views.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/IntEqClasses.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"

namespace marble::math::detail {
namespace {

struct SignedSummand {
  ExprId expression;
  bool negative = false;
};

struct SumToRead {
  llvm::SmallVector<SignedSummand> parts;
  std::optional<ExprId> modulus;
};

// Read an index polynomial, or the exponent sum of phases with a common symbolic modulus.
std::expected<std::optional<SumToRead>, Error> sum_to_read(const Context &ctx, const Formulas &formulas,
                                                           ExprId expression) {
  const auto &outer = node(formulas, expression);
  SumToRead sum;
  llvm::SmallVector<SignedSummand> pending;
  if (sort(formulas, expression) == Sort::index) {
    if (!formulas.arena().at(expression).has_product_of_sums) {
      return std::nullopt;
    }
    pending.push_back({.expression = expression});
  } else if (outer.op == FormulaOp::phase || outer.op == FormulaOp::mul) {
    const auto phases =
        outer.op == FormulaOp::mul ? std::span<const ExprId>(outer.args) : std::span<const ExprId>(&expression, 1);
    bool hasProductOfSums = false;
    for (const ExprId part : phases) {
      const auto &phase = node(formulas, part);
      if (phase.op != FormulaOp::phase || node(formulas, phase.args[1]).op != FormulaOp::param ||
          sort(formulas, phase.args[0]) != Sort::index || (sum.modulus && *sum.modulus != phase.args[1])) {
        return std::nullopt;
      }
      sum.modulus = phase.args[1];
      hasProductOfSums = hasProductOfSums || formulas.arena().at(phase.args[0]).has_product_of_sums;
      pending.push_back({.expression = phase.args[0]});
    }
    if (!hasProductOfSums) {
      return std::nullopt;
    }
  } else {
    return std::nullopt;
  }
  while (!pending.empty()) {
    const auto part = pending.pop_back_val();
    const auto &term = node(formulas, part.expression);
    const bool additive = term.op == FormulaOp::add || term.op == FormulaOp::sub || term.op == FormulaOp::neg;
    if (!additive) {
      sum.parts.push_back(part);
      continue;
    }
    MARBLE_RETURN_IF_ERROR(ctx.spend_ops(SaturatingCount(term.args.size()) * kVectorEntryOps, "a canonical form"));
    for (const auto [position, operand] : llvm::enumerate(term.args)) {
      MARBLE_RETURN_IF_ERROR(check_for_compilation_stop(ctx));
      const bool negated = term.op == FormulaOp::neg || (term.op == FormulaOp::sub && position == 1);
      pending.push_back({.expression = operand, .negative = part.negative != negated});
    }
  }
  return sum;
}

struct FactoredSummand {
  llvm::SmallVector<PolyId> factors;
  bool negative = false;
};

struct HighestDegree {
  std::uint64_t degree = 0;
  llvm::SmallVector<std::size_t, 1> summands;
};

using Degrees = llvm::SmallDenseMap<std::uint32_t, std::uint64_t, 4>;

struct LeadingTerm {
  Rational coefficient;
  Degrees powers{};
  std::uint64_t degree = 0;
};

// The first term at the largest exponent already leads in the ordinary monomial order.
std::expected<LeadingTerm, Error> leading_term(const Context &ctx, const FactoredSummand &summand, SymbolId axis) {
  LeadingTerm leading{.coefficient = Rational(summand.negative ? -1 : 1)};
  for (const auto factor : summand.factors) {
    const auto terms = ctx.terms(factor);
    const Term *highest = &terms.front();
    std::uint32_t degree = 0;
    for (const auto &term : terms) {
      const auto powers = ctx.factors(term.monomial);
      MARBLE_RETURN_IF_ERROR(ctx.spend_ops((SaturatingCount(powers.size()) + 1) * kVectorEntryOps, "a canonical form"));
      const auto power = std::ranges::find(powers, axis, &Factor::symbol);
      if (power != powers.end() && degree < power->exponent) {
        degree = power->exponent;
        highest = &term;
      }
    }
    const auto &coefficient = highest->coefficient;
    MARBLE_RETURN_IF_ERROR(ctx.spend_ops(product_ops(leading.coefficient, coefficient) +
                                             built_ops(leading.coefficient) + built_ops(coefficient),
                                         "a canonical form"));
    leading.coefficient *= coefficient;
    for (const auto &power : ctx.factors(highest->monomial)) {
      leading.powers[power.symbol.value()] += power.exponent;
      leading.degree += power.exponent;
    }
  }
  return leading;
}

// Match the ordinary order of the factor terms. Finding the first differing
// exponent needs one scan, even when the product reads many different symbols.
std::expected<std::strong_ordering, Error> compare_terms(const Context &ctx, const LeadingTerm &left,
                                                         const LeadingTerm &right) {
  if (left.degree != right.degree && !fault_on(Fault::order_lex)) {
    return left.degree <=> right.degree;
  }
  MARBLE_RETURN_IF_ERROR(
      ctx.spend_ops((SaturatingCount(left.powers.size()) + right.powers.size()) * kCompareOps, "a canonical form"));
  std::optional<SymbolId> first;
  auto comparison = std::strong_ordering::equal;
  const auto consider = [&](std::uint32_t symbol, std::uint64_t a, std::uint64_t b) {
    const SymbolId id(symbol);
    if (a != b && (!first || ctx.compare(id, *first) < 0)) {
      first = id;
      comparison = a <=> b;
    }
  };
  for (const auto &[symbol, degree] : left.powers) {
    MARBLE_RETURN_IF_ERROR(check_for_compilation_stop(ctx));
    consider(symbol, degree, right.powers.lookup(symbol));
  }
  for (const auto &[symbol, degree] : right.powers) {
    MARBLE_RETURN_IF_ERROR(check_for_compilation_stop(ctx));
    if (!left.powers.contains(symbol)) {
      consider(symbol, 0, degree);
    }
  }
  return comparison;
}

std::expected<bool, Error> leading_terms_cancel(const Context &ctx, SymbolId axis, const HighestDegree &highest,
                                                llvm::ArrayRef<FactoredSummand> summands) {
  std::optional<LeadingTerm> leading;
  for (const auto index : highest.summands) {
    auto term = leading_term(ctx, summands[index], axis);
    if (!term) {
      return std::unexpected(std::move(term).error());
    }
    if (!leading) {
      leading = *std::move(term);
      continue;
    }
    MARBLE_TRY(order, compare_terms(ctx, *term, *leading));
    if (order > 0) {
      leading = *std::move(term);
    } else if (order == 0) {
      MARBLE_RETURN_IF_ERROR(ctx.spend_ops(sum_ops(leading->coefficient, term->coefficient), "a canonical form"));
      leading->coefficient += term->coefficient;
    }
  }
  return leading && leading->coefficient.is_zero();
}

bool ordinary_indeterminate(const Context &ctx, SymbolId id) {
  const auto &symbol = ctx.store().symbols[id.value()];
  if (symbol.symbol.kind == SymbolKind::var) {
    return true;
  }
  if (symbol.reads_free || symbol.symbol.kind == SymbolKind::power) {
    return false;
  }
  // The canonical product reduces powers of brackets and can identify powers with the same base.
  // Those symbols do not form an ordinary polynomial ring.
  return symbol.symbol.kind != SymbolKind::opaque ||
         (symbol.symbol.op != OpaqueOp::eq && symbol.symbol.op != OpaqueOp::lt && symbol.symbol.op != OpaqueOp::pow);
}

std::expected<bool, Error> scan_factor(const Context &ctx, PolyId factor, Degrees &degrees) {
  for (const auto &term : ctx.terms(factor)) {
    const auto powers = ctx.factors(term.monomial);
    MARBLE_RETURN_IF_ERROR(ctx.spend_ops((SaturatingCount(powers.size()) + 1) * kIdInsertOps, "a canonical form"));
    for (const auto &power : powers) {
      if (!ordinary_indeterminate(ctx, power.symbol)) {
        return false;
      }
      const auto &symbol = ctx.store().symbols[power.symbol.value()];
      if (symbol.reads_free) {
        auto &degree = degrees[power.symbol.value()];
        degree = std::max(degree, static_cast<std::uint64_t>(power.exponent));
      }
    }
  }
  return true;
}

} // namespace

// Why the reading is exact. G is a product of nonzero polynomials over the rationals in ordinary indeterminates
// (variables, parameters and opaque index operations, which no canonical rule rewrites against another symbol), none
// of them an inverse (x inv(x) is the indicator [x != 0], a zero divisor). A product of a monomial of R and one of G is
// the union of their factors: the only rules that rewrite a product of symbols (Monomial.cpp, Meadow.cpp,
// Canonicalizer::reduce) join a power to a parameter of its base and an inverse to the atom it inverts, both refused
// below, and otherwise act on brackets, signs, exp atoms and im, which G has none of. So, gathering R's terms by their
// monomials in the symbols that are not ordinary, R = sum over such monomials m of m M_m with each M_m a nonzero
// polynomial in ordinary indeterminates, and R G = sum of m (M_m G): no two m meet, and M_m G is not zero (polynomials
// over the rationals have no zero divisors). A variable read inside an m is read by R G; an ordinary variable x is read
// by R G exactly where some M_m or G reads it: deg_x(M_m G) = deg_x(M_m) + deg_x(G), and deg_x(G) is the sum of its
// factors' degrees in x.
std::expected<std::optional<SharedFactorReads>, Error>
shared_factor_reads(Context &ctx, const Formulas &formulas, Canonicalizer &canonicalizer, ExprId expression) {
  // the summands with their signs, as sum_to_read takes them apart
  llvm::SmallVector<SignedSummand> summands;
  llvm::SmallVector<SignedSummand> pending{{.expression = expression}};
  while (!pending.empty()) {
    const auto part = pending.pop_back_val();
    const auto &term = node(formulas, part.expression);
    const bool additive = term.op == FormulaOp::add || term.op == FormulaOp::sub || term.op == FormulaOp::neg;
    if (!additive) {
      summands.push_back(part);
      continue;
    }
    MARBLE_RETURN_IF_ERROR(ctx.spend_ops(SaturatingCount(term.args.size()) * kVectorEntryOps, "a canonical form"));
    for (const auto [position, operand] : llvm::enumerate(term.args)) {
      MARBLE_RETURN_IF_ERROR(check_for_compilation_stop(ctx));
      const bool negated = term.op == FormulaOp::neg || (term.op == FormulaOp::sub && position == 1);
      pending.push_back({.expression = operand, .negative = part.negative != negated});
    }
  }
  // a summand's factors, a product inside a product read as its factors (the same product)
  const auto factorsOf = [&](ExprId summand) -> std::expected<llvm::SmallVector<ExprId, 8>, Error> {
    llvm::SmallVector<ExprId, 8> out;
    llvm::SmallVector<ExprId, 8> pending{summand};
    while (!pending.empty()) {
      const ExprId e = pending.pop_back_val();
      const auto &product = node(formulas, e);
      if (product.op != FormulaOp::mul) {
        out.push_back(e);
        continue;
      }
      MARBLE_RETURN_IF_ERROR(ctx.spend_ops(SaturatingCount(product.args.size()) * kVectorEntryOps, "a canonical form"));
      pending.append(product.args.rbegin(), product.args.rend());
    }
    return out;
  };
  // G: the ordinary factors of the first summand, each as many times as every summand has it
  std::vector<llvm::SmallVector<ExprId, 8>> factors;
  factors.reserve(summands.size());
  for (const auto &summand : summands) {
    llvm::SmallVector<ExprId, 8> own;
    MARBLE_ASSIGN_OR_RETURN(own, factorsOf(summand.expression));
    factors.push_back(std::move(own));
  }
  llvm::SmallDenseMap<std::uint32_t, std::uint32_t, 8> shared;
  for (const ExprId factor : factors.front()) {
    ++shared[factor.value()];
  }
  for (const auto &own : llvm::drop_begin(factors)) {
    llvm::SmallDenseMap<std::uint32_t, std::uint32_t, 8> here;
    for (const ExprId factor : own) {
      ++here[factor.value()];
    }
    MARBLE_RETURN_IF_ERROR(
        ctx.spend_ops(SaturatingCount(here.size() + shared.size()) * kIdInsertOps, "a canonical form"));
    for (auto &[factor, count] : shared) {
      count = std::min(count, here.lookup(factor));
    }
  }
  Degrees degrees; // the free variables G reads, with their degrees
  ankerl::unordered_dense::set<std::uint32_t> sharedSymbols;
  ankerl::unordered_dense::set<std::string> sharedParameters;
  std::size_t sharedFactors = 0;
  for (auto &[factor, count] : shared) {
    if (count == 0) {
      continue;
    }
    MARBLE_RETURN_IF_ERROR(check_for_compilation_stop(ctx));
    MARBLE_TRY(value, canonicalizer.of(ExprId(factor)));
    if (ctx.terms(value).empty()) {
      return SharedFactorReads{.zero = true}; // every summand has a factor 0
    }
    Degrees own;
    MARBLE_TRY(ordinary, scan_factor(ctx, value, own));
    const bool holdsAnInverse = llvm::any_of(ctx.terms(value), [&](const Term &term) {
      return llvm::any_of(ctx.factors(term.monomial), [&](const Factor &power) {
        const Symbol &symbol = ctx.data(power.symbol);
        return symbol.kind == SymbolKind::opaque && symbol.op == OpaqueOp::inv;
      });
    });
    if (!ordinary || holdsAnInverse) {
      count = 0; // stays in R
      continue;
    }
    sharedFactors += count;
    for (const auto &[variable, degree] : own) {
      degrees[variable] += degree * count;
    }
    for (const auto &term : ctx.terms(value)) {
      for (const auto &power : ctx.factors(term.monomial)) {
        sharedSymbols.insert(power.symbol.value());
        const Symbol &symbol = ctx.data(power.symbol);
        if (symbol.kind == SymbolKind::param) {
          sharedParameters.insert(symbol.name);
        }
      }
    }
  }
  // R is canonicalized as the sum of the summands' leftovers multiplied out: the reading pays where G is the bulk of
  // each summand, at least as many factors as any leftover; elsewhere the comparison form or the expansion reads it
  // for no more
  std::size_t largestLeftover = 0;
  for (const auto &own : factors) {
    MARBLE_RETURN_IF_ERROR(ctx.spend_ops(SaturatingCount(own.size()) * kIdInsertOps, "a canonical form"));
    llvm::SmallDenseMap<std::uint32_t, std::uint32_t, 8> used;
    std::size_t taken = 0;
    for (const ExprId factor : own) {
      if (const auto it = shared.find(factor.value()); it != shared.end() && used[factor.value()] < it->second) {
        ++used[factor.value()];
        ++taken;
      }
    }
    largestLeftover = std::max(largestLeftover, own.size() - taken);
  }
  if (sharedFactors == 0 || largestLeftover > sharedFactors) {
    return std::nullopt;
  }
  // R: each summand without G, canonicalized, with its sign
  std::vector<PolyId> rests;
  rests.reserve(summands.size());
  for (const auto [summand, own] : llvm::zip_equal(summands, factors)) {
    MARBLE_RETURN_IF_ERROR(check_for_compilation_stop(ctx));
    llvm::SmallDenseMap<std::uint32_t, std::uint32_t, 8> taken;
    std::vector<PolyId> left;
    for (const ExprId factor : own) {
      if (const auto it = shared.find(factor.value()); it != shared.end() && taken[factor.value()] < it->second) {
        ++taken[factor.value()];
        continue;
      }
      MARBLE_TRY(value, canonicalizer.of(factor));
      left.push_back(value);
    }
    PolyId rest = ctx.constant(Rational(1));
    if (left.size() == 1) {
      rest = left.front();
    } else if (!left.empty()) {
      MARBLE_ASSIGN_OR_RETURN(rest, canonicalizer.product_of(std::move(left)));
    }
    if (summand.negative) {
      MARBLE_ASSIGN_OR_RETURN(rest, scale(ctx, rest, Rational(-1), &meter_of(ctx)));
    }
    rests.push_back(rest);
  }
  MARBLE_TRY(rest, sum_within(ctx, rests, &meter_of(ctx)));
  if (ctx.terms(rest).empty()) {
    return SharedFactorReads{.zero = true};
  }
  for (const auto &term : ctx.terms(rest)) {
    const auto powers = ctx.factors(term.monomial);
    MARBLE_RETURN_IF_ERROR(ctx.spend_ops((SaturatingCount(powers.size()) + 1) * kIdInsertOps, "a canonical form"));
    for (const auto &power : powers) {
      const Symbol &symbol = ctx.data(power.symbol);
      if (symbol.kind == SymbolKind::power && !symbol.name.empty() && sharedParameters.contains(symbol.name)) {
        return std::nullopt; // d^L d is d^(L + 1)
      }
      if (symbol.kind == SymbolKind::opaque && symbol.op == OpaqueOp::inv) {
        const std::optional<SymbolId> inverted = ctx.as_symbol(symbol.args.front());
        if (!inverted || sharedSymbols.contains(inverted->value())) {
          return std::nullopt; // inv(x) x is [x != 0], or 1
        }
      }
    }
  }
  SharedFactorReads out{.rest = rest};
  for (const auto &[variable, degree] : degrees) {
    if (degree > 0) {
      out.variables.emplace_back(variable);
    }
  }
  return out;
}

// Why the reading is exact. A product of canonical polynomials is rewritten only where symbols of two of its factors
// meet in a monomial (Monomial.cpp, Meadow.cpp, Canonicalizer::reduce): equal symbols merge (a bracket's, a sign's and
// im's powers then fold), powers of one base merge with each other and with their base parameter, an inverse meets
// the atom it inverts (its argument), and exp atoms merge with each other. So each factor is keyed by what could meet:
// its symbols and every symbol inside their arguments, each power's base (a prime, or a parameter's name, which the
// parameter's own symbol carries too), and one key that every exp atom shares. Factors that share a key, directly or
// through others, are a group, multiplied out on its own. Two groups share no key, so they multiply as polynomials over
// disjoint sets of indeterminates that no rule rewrites against each other: a product of a term of each is the union
// of their factors, and distinct choices of terms give distinct monomials, so no coefficient cancels. The product is
// then zero where a group's product is, and otherwise its terms read exactly what the groups' products' terms read.
// The forms keyed are those the product multiplies: embedded where it is scalar (joined), as Canonicalizer::product
// embeds them. Each polynomial and symbol is walked once, on an explicit stack, so the keys cost work linear in the
// factors' forms; one met before joins the factor to the group of the one that met it first, whose keys it holds.
std::expected<std::optional<IndependentFactors>, Error>
independent_factors(Context &ctx, const Formulas &formulas, Canonicalizer &canonicalizer, ExprId expression) {
  const Formula &product = node(formulas, expression);
  if (product.op != FormulaOp::mul || product.args.size() < 2) {
    return std::nullopt;
  }
  std::vector<PolyId> forms; // a product's operands are no products: Formulas splices them
  forms.reserve(product.args.size());
  for (const ExprId factor : product.args) {
    MARBLE_RETURN_IF_ERROR(check_for_compilation_stop(ctx));
    MARBLE_TRY(value, canonicalizer.of(factor));
    if (ctx.terms(value).empty()) {
      return IndependentFactors{.zero = true};
    }
    forms.push_back(value);
  }
  MARBLE_RETURN_IF_ERROR(joined(ctx, forms, &meter_of(ctx)));
  llvm::IntEqClasses groups(static_cast<unsigned>(forms.size()));
  llvm::DenseMap<std::uint32_t, unsigned> polyOwner;
  llvm::DenseMap<std::uint32_t, unsigned> symbolOwner;
  llvm::StringMap<unsigned> keyOwner; // a power's base, a parameter's name, the exp atoms
  const auto meet = [&](auto &owners, const auto &key, unsigned factor) { // whether `factor` met `key` first
    const auto [at, first] = owners.try_emplace(key, factor);
    if (!first) {
      groups.join(factor, at->second);
    }
    return first;
  };
  for (unsigned f = 0; f < forms.size(); ++f) {
    llvm::SmallVector<PolyId, 8> pending{forms[f]};
    while (!pending.empty()) {
      const PolyId p = pending.pop_back_val();
      if (!meet(polyOwner, p.value(), f)) {
        continue;
      }
      for (const Term &term : ctx.terms(p)) {
        const std::span<const Factor> powers = ctx.factors(term.monomial);
        MARBLE_RETURN_IF_ERROR(ctx.spend_ops((SaturatingCount(powers.size()) + 1) * kIdInsertOps, "a canonical form"));
        for (const Factor &power : powers) {
          if (!meet(symbolOwner, power.symbol.value(), f)) {
            continue;
          }
          const Symbol &symbol = ctx.data(power.symbol); // nothing is interned during the walk
          if (symbol.kind == SymbolKind::power) {
            meet(keyOwner, symbol.name.empty() ? "p" + symbol.prime.text() : "d" + symbol.name, f);
          } else if (symbol.kind == SymbolKind::param) {
            meet(keyOwner, "d" + symbol.name, f);
          } else if (symbol.kind == SymbolKind::opaque && symbol.op == OpaqueOp::exp) {
            meet(keyOwner, std::string("exp"), f);
          }
          pending.append(symbol.args.begin(), symbol.args.end());
        }
      }
    }
  }
  groups.compress();
  // a nonzero number among the factors changes neither what the product reads nor whether it is zero
  std::vector<std::vector<PolyId>> members(groups.getNumClasses());
  for (unsigned f = 0; f < forms.size(); ++f) {
    if (!ctx.constant_value(forms[f]).has_value()) {
      members[groups[f]].push_back(forms[f]);
    }
  }
  std::erase_if(members, [](const std::vector<PolyId> &group) { return group.empty(); });
  if (members.size() < 2) {
    return std::nullopt;
  }
  IndependentFactors out;
  out.groups.reserve(members.size());
  for (std::vector<PolyId> &group : members) {
    MARBLE_RETURN_IF_ERROR(check_for_compilation_stop(ctx));
    PolyId value = group.front();
    if (group.size() > 1) {
      MARBLE_ASSIGN_OR_RETURN(value, canonicalizer.product_of(std::move(group)));
    }
    if (ctx.terms(value).empty()) {
      return IndependentFactors{.zero = true};
    }
    out.groups.push_back(value);
  }
  return out;
}

// For an ordinary polynomial, the degree in a free variable adds across factors: parameters, bound variables and
// other atoms that read no free variable are further unknowns of the same ring. When several summands reach the same
// degree, their leading coefficient in that variable is itself a sum of products; a nonzero highest monomial of it
// certifies that the degree survives. Exact cancellation of that monomial leaves the full canonical expansion to
// decide.
// A phase with a symbolic modulus m reads what its exponent e reads: its canonical form is exp(2πi·e·inv(m)), one
// atom per term (Canonicalizer::transcendental), and multiplying by inv(m) maps distinct monomials of e to distinct
// monomials (m^a·inv(m) is m^(a-1) when m is proved nonzero, else m^(a-1), m·inv(m) or inv(m)), so a term of e with
// a free variable stays a term with that variable, m in the exponent or not.
std::expected<std::optional<FactoredAxes>, Error> factored_reads(const Context &ctx, const Formulas &formulas,
                                                                 Canonicalizer &canonicalizer, ExprId expression) {
  MARBLE_TRY(sum, sum_to_read(ctx, formulas, expression));
  if (!sum) {
    return std::nullopt;
  }
  if (sum->modulus) {
    MARBLE_TRY(modulus, canonicalizer.of(*sum->modulus));
    if (ctx.constant_value(modulus)) {
      return std::nullopt;
    }
  }

  llvm::SmallVector<FactoredSummand> summands;
  llvm::SmallDenseMap<std::uint32_t, HighestDegree, 4> leading;
  Degrees partDegrees;
  Degrees factorDegrees;
  for (const auto &part : sum->parts) {
    if (!reads_free(formulas, part.expression)) {
      continue; // a constant summand cannot cancel a positive degree
    }
    const auto &product = node(formulas, part.expression);
    const auto factors = product.op == FormulaOp::mul ? std::span<const ExprId>(product.args)
                                                      : std::span<const ExprId>(&part.expression, 1);
    // A varying sign is reduced by the exact reader. Check its written form
    // before canonicalizing and counting degrees in the other factors.
    if (product.op == FormulaOp::mul) {
      for (const ExprId factor : factors) {
        MARBLE_RETURN_IF_ERROR(ctx.spend_ops(SaturatingCount(kCompareOps), "a canonical form"));
        if (reads_free(formulas, factor) && unimodular_exponent(formulas, factor)) {
          return std::nullopt;
        }
      }
    }
    FactoredSummand factored{.negative = part.negative};
    partDegrees.clear();
    bool hasZeroFactor = false;
    for (const ExprId factor : factors) {
      MARBLE_TRY(value, canonicalizer.of(factor));
      if (ctx.terms(value).empty()) {
        hasZeroFactor = true;
        break;
      }
      factorDegrees.clear();
      MARBLE_TRY(isOrdinary, scan_factor(ctx, value, factorDegrees));
      if (!isOrdinary) {
        return std::nullopt;
      }
      factored.factors.push_back(value);
      for (const auto &[variable, degree] : factorDegrees) {
        auto &total = partDegrees[variable];
        total += degree;
        if (total > kMaxExponent) {
          return std::nullopt;
        }
      }
    }
    if (hasZeroFactor || partDegrees.empty()) {
      continue;
    }
    for (const auto &[variable, degree] : partDegrees) {
      auto &highest = leading[variable];
      if (highest.degree < degree) {
        highest.degree = degree;
        highest.summands.clear();
      }
      if (highest.degree == degree) {
        highest.summands.push_back(summands.size());
      }
    }
    summands.push_back(std::move(factored));
  }

  FactoredAxes axes;
  axes.variables.reserve(leading.size());
  for (const auto &[variable, highest] : leading) {
    if (highest.summands.size() > 1) {
      MARBLE_TRY(cancels, leading_terms_cancel(ctx, SymbolId(variable), highest, summands));
      if (cancels) {
        return std::nullopt;
      }
    }
    axes.variables.emplace_back(variable);
    axes.readsAboveDegreeOne = axes.readsAboveDegreeOne || highest.degree > 1;
  }
  return axes;
}

} // namespace marble::math::detail
