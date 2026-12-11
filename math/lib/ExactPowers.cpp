// A product's powers of one base as one power (ExactExpr.h, merge_powers_of_one_base): b^s·b^t = b^(s + t), a factor
// written twice its square, and a rational exponent's whole part a power of the base, (b^(p/q))^q = b^p. Both the
// arithmetic (a product as it is built, ExactExpr.cpp) and the formal expansion (each monomial, ExactFormal.cpp) take
// their powers' merges from here, so that 2^(1/3)·2^(2/3) is 2, e^a·e^b is e^(a + b), √w·√w is w and b·b·b is b^3 in
// both: a base appears once in a product, whatever its exponent's size.
// And mul_open's numbers (open_number_powers): a number written twice or more is its power as pow_open makes it, and
// the open powers of one integer, with its powers in the product's other numbers, are one power.

#include <algorithm>
#include <cstdint>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SmallVector.h"

#include "Cost.h"
#include "ExactNumbers.h"
#include "marble/math/ExactExpr.h"
#include "marble/math/Sorting.h"
#include "llvm/ADT/STLExtras.h"

namespace marble::math {
namespace {

// The base a factor is a power of: √w's is w, b^t's b, any other factor's itself; none for a number (a product folds
// its numbers) and an exponential (whose powers merge by their exponents alone). The one reading of a factor's base.
std::optional<XId> baseOf(const ExactExprs &x, XId factor) {
  const ExactExprs::Node &n = x.node(factor);
  if (n.op == XOp::number || n.op == XOp::exp) {
    return std::nullopt;
  }
  return n.op == XOp::pow || n.op == XOp::sqrt ? n.args[0] : factor;
}

// A factor of a product read as a power: e^t (an exponential), √w as w^(1/2), b^t; and, for a base two or more
// factors share (`shared`, sorted), an integer power and any other factor as itself to the power 1. A number's integer
// power kept open (pow_open) is a number to the product: it merges with its base's other open powers (3^1000·3^1000 is
// 3^2000), as numbers fold, and with no other power of its base, as 2·2^n stays 2·2^n. Merged with 2^n, 2^(−K)·2^n
// would be 2^(7 − K) at n = 7, where 2^n read first gives 128·2^(−K): two forms by the order of substitution.
struct Power {
  bool exponential = false; // e^exponent; else base^exponent
  bool openNumber = false;  // a number's integer power kept open
  XId base;
  XId exponent;
};

std::optional<Power> powerOf(ExactExprs &x, XId factor, std::span<const std::uint32_t> shared) {
  const ExactExprs::Node &n = x.node(factor);
  if (n.op == XOp::exp) {
    return Power{.exponential = true, .exponent = n.args[0]};
  }
  const std::optional<XId> base = baseOf(x, factor);
  if (!base.has_value()) {
    return std::nullopt;
  }
  if (n.op == XOp::sqrt) {
    return Power{.base = *base, .exponent = x.number(*Rational::fraction(Integer(1), Integer(2)))};
  }
  const bool isShared = std::ranges::binary_search(shared, base->value);
  if (n.op == XOp::pow) {
    const std::optional<Rational> k = x.rational(n.args[1]);
    const bool integer = k.has_value() && k->is_integer();
    if (integer && !isShared) {
      return std::nullopt;
    }
    return Power{.openNumber = integer && x.node(*base).op == XOp::number, .base = *base, .exponent = n.args[1]};
  }
  return isShared ? std::optional(Power{.base = factor, .exponent = x.number(Rational(1))}) : std::nullopt;
}

// The bases two or more factors share, sorted.
llvm::SmallVector<std::uint32_t, 4> sharedBases(const ExactExprs &x, std::span<const XId> factors) {
  llvm::SmallVector<std::uint32_t, 8> bases;
  for (const XId f : factors) {
    if (const std::optional<XId> base = baseOf(x, f)) {
      bases.push_back(base->value);
    }
  }
  marble::sort(bases);
  llvm::SmallVector<std::uint32_t, 4> shared;
  for (std::size_t at = 1; at < bases.size(); ++at) {
    if (bases[at] == bases[at - 1] && (shared.empty() || shared.back() != bases[at])) {
      shared.push_back(bases[at]);
    }
  }
  return shared;
}

// When a multiplier and an already folded product cross the open precision, recover their shared power.
// The folded product may also contain a coefficient, including unmatched powers of the numerator or denominator.
void open_folded_power(ExactExprs &exact, std::vector<XId> &factors) {
  llvm::SmallVector<std::size_t, 2> numbers;
  for (const auto [position, factor] : llvm::enumerate(factors)) {
    const auto &node = exact.node(factor);
    if (node.op == XOp::number && node.number != Rational(1) && node.number != Rational(-1)) {
      if (numbers.size() == 2) {
        return;
      }
      numbers.push_back(position);
    }
  }
  if (numbers.size() != 2) {
    return;
  }
  const auto width = [&](std::size_t pos) {
    const Rational &number = exact.node(factors[pos]).number;
    return std::max(number.numerator_bits(), number.denominator_bits());
  };
  if (width(numbers[1]) < width(numbers[0])) {
    std::swap(numbers[0], numbers[1]);
  }
  const Rational &small = exact.node(factors[numbers[0]]).number;
  const Rational &large = exact.node(factors[numbers[1]]).number;
  const auto precision = exact.open_power_bits();
  // Equal factors use the existing least-base path.
  if (width(numbers[0]) == width(numbers[1]) ||
      std::max(small.numerator_bits() + large.numerator_bits(), small.denominator_bits() + large.denominator_bits()) <=
          precision) {
    return;
  }
  const Integer top = abs(small.numerator());
  const Integer bottom = small.denominator();
  if (!exact.context().spend_ops(
          detail::division_ops(detail::limbs(large.numerator_bits()), detail::limbs(top.bits())) +
              detail::division_ops(detail::limbs(large.denominator_bits()), detail::limbs(bottom.bits())),
          "recognizing a folded power")) {
    return;
  }
  const auto split = [](const Integer &value, const Integer &base) {
    return base == Integer(1) ? Valuation{.rest = value} : remove_prime(value, base);
  };
  const Valuation numerator = split(large.numerator(), top);
  const Valuation denominator = split(large.denominator(), bottom);
  const auto exponent = top == Integer(1)      ? denominator.exponent
                        : bottom == Integer(1) ? numerator.exponent
                                               : std::min(numerator.exponent, denominator.exponent);
  if (exponent < 2) {
    return;
  }
  const XId power = exact.pow_open(exact.number(small.sign() < 0 ? -small : small),
                                   exact.number(Rational(Integer::from_natural(exponent) + Integer(1))));
  if (exact.node(power).op != XOp::pow) {
    return;
  }
  const auto coefficient = Rational::fraction(small.sign() < 0 ? -numerator.rest : numerator.rest, denominator.rest);
  if (!coefficient) {
    return;
  }
  factors[numbers[0]] = power;
  factors[numbers[1]] = exact.number(*coefficient);
  const auto keepPower = [&](const Rational &base, std::uint64_t extra) {
    factors.push_back(exact.pow_open(exact.number(base), exact.number(Rational(Integer::from_natural(extra)))));
  };
  if (numerator.exponent > exponent) {
    keepPower(Rational(top), numerator.exponent - exponent);
  }
  if (denominator.exponent > exponent) {
    keepPower(*Rational::fraction(Integer(1), bottom), denominator.exponent - exponent);
  }
}

// An open power of a rational p/q with both parts nonunit shares its base with a written multiplier.
void merge_open_rational_power(ExactExprs &exact, std::vector<XId> &factors) {
  std::optional<std::size_t> position;
  std::optional<Rational> radix;
  for (const auto [index, factor] : llvm::enumerate(factors)) {
    const auto &node = exact.node(factor);
    if (node.op != XOp::pow) {
      continue;
    }
    const auto base = exact.rational(node.args[0]);
    const auto exponent = exact.rational(node.args[1]);
    if (!base || base->sign() <= 0 || base->numerator_bits() <= 1 || base->denominator_bits() <= 1 || !exponent ||
        !exponent->is_integer()) {
      continue;
    }
    if (position) {
      return;
    }
    position = index;
    radix = base;
  }
  if (!position || !radix) {
    return;
  }
  const auto inverse = divide(Rational(1), *radix);
  if (!inverse) {
    return;
  }
  const Rational negative = -*radix;
  const Rational negativeInverse = -*inverse;
  llvm::SmallVector<std::pair<std::size_t, int>, 4> matches;
  Integer copies(0);
  for (const auto [index, factor] : llvm::enumerate(factors)) {
    const auto &node = exact.node(factor);
    if (node.op != XOp::number) {
      continue;
    }
    if (node.number == *radix || node.number == negative) {
      copies += Integer(1);
      matches.emplace_back(index, node.number.sign());
    } else if (node.number == *inverse || node.number == negativeInverse) {
      copies -= Integer(1);
      matches.emplace_back(index, node.number.sign());
    }
  }
  if (matches.empty()) {
    return;
  }
  const auto &power = exact.node(factors[*position]);
  const auto exponent = exact.rational(power.args[1]);
  const Rational added(copies);
  if (!exponent || !exact.context().spend_ops(detail::sum_ops(*exponent, added), "adding rational power exponents")) {
    return;
  }
  for (const auto &[index, sign] : matches) {
    factors[index] = exact.number(Rational(sign));
  }
  factors[*position] = exact.pow_open(power.args[0], exact.number(*exponent + added));
}

} // namespace

std::optional<Rational> ExactExprs::written_power(XId c, std::uint64_t beside) {
  const Node &power = node(c);
  if (power.op != XOp::pow || node(power.args[0]).op != XOp::number || node(power.args[1]).op != XOp::number) {
    return std::nullopt;
  }
  const XId base = power.args[0]; // copies: building makes nodes
  const XId exponent = power.args[1];
  const Rational &radix = node(base).number;
  const Rational &times = node(exponent).number;
  const std::uint64_t radixBits = std::max(radix.numerator_bits(), radix.denominator_bits());
  if (!times.is_integer() || times.sign() <= 0 || radixBits < 2 || beside == 0) {
    return std::nullopt;
  }
  // The power's longer part has (radixBits - 1)·times + 1 bits or more: at most a bit more than the number, as a number
  // that cancels against it has (2^k less 1 is a bit shorter than 2^k).
  if (!times.numerator().as_natural_at_most(beside / (radixBits - 1)).has_value()) {
    return std::nullopt;
  }
  return rational(pow(base, exponent)); // the number within the bits budget; past it the power stays open
}

std::optional<Rational> ExactExprs::written_beside(XId c, std::uint64_t beside) {
  const Node &sum = node(c);
  const std::vector<XId> terms = sum.op == XOp::add && sum.leaf != kSharedSum ? sum.args : std::vector<XId>{c};
  Rational total(0);
  for (const XId term : terms) {
    Rational coefficient(1);
    std::optional<XId> power = term;
    if (const Node &n = node(term); n.op == XOp::number) {
      coefficient = n.number;
      power.reset();
    } else if (n.op == XOp::mul && n.args.size() == 2 && node(n.args[0]).op == XOp::number) {
      coefficient = node(n.args[0]).number;
      power = n.args[1];
    }
    if (power.has_value()) {
      const std::optional<Rational> written = written_power(*power, beside);
      if (!written.has_value() || !charge_taken(detail::product_ops(coefficient, *written))) {
        return std::nullopt;
      }
      coefficient = coefficient * *written;
    }
    charge(detail::sum_ops(total, coefficient));
    total += coefficient;
  }
  return total;
}

void ExactExprs::open_number_powers(std::vector<XId> &factors) {
  if (std::ranges::contains(factors, number(Rational(0)))) {
    return; // the product is 0
  }
  open_folded_power(*this, factors);
  merge_open_rational_power(*this, factors);
  // Each repeated number as its power. 1 and −1 have no power to keep, and a power that is short for certain (even its
  // most bits within those it may have as a number) is left for the product to fold, to the same number.
  llvm::SmallMapVector<std::uint32_t, std::uint64_t, 4> copies; // by number node (one node a value), as first met
  for (const XId factor : factors) {
    if (node(factor).op == XOp::number) {
      ++copies[factor.value];
    }
  }
  llvm::SmallDenseSet<std::uint32_t, 2> opened;
  std::vector<XId> powers; // what the copies become, with a −1 for an odd power of a negative number
  for (const auto &[numberNode, count] : copies) {
    const Rational &repeated = node(XId{numberNode}).number;
    const bool longerNumerator = repeated.numerator_bits() >= repeated.denominator_bits();
    const Integer longerPart = longerNumerator ? math::abs(repeated.numerator()) : repeated.denominator();
    // The bits its copies' product may have as a number. A number no longer than pow_open writes out is held to those
    // bits, as the open values that made it are. A longer one was written by pow (a table's entry, a constant's
    // power), whose bits are number_bits: its copies fold as mul folds them while their product is within those, so
    // that it stays the one number its maker holds, and are a power past them.
    const std::uint64_t writtenTo =
        longerPart.bits() <= open_power_bits() ? open_power_bits() : ctx_.budget().number_bits;
    if (count < 2 || longerPart.bits() < 2 || !most_power_bits(longerPart, SaturatingCount(count)).exceeds(writtenTo)) {
      continue;
    }
    // by its least base where it or its reciprocal is an integer, so that a power of 2 multiplied by itself is a power
    // of 2 whatever number it was written as
    const bool negative = repeated.sign() < 0;
    Rational base = negative ? -repeated : repeated;
    Integer exponent = Integer::from_natural(count);
    const bool isInteger = base.is_integer();
    if (isInteger || base.numerator_bits() == 1) {
      const detail::PerfectPower least = detail::perfect_power(isInteger ? base.numerator() : base.denominator());
      charge(least.ops);
      base = isInteger ? Rational(least.root) : *Rational::fraction(Integer(1), least.root);
      exponent = exponent * Integer::from_natural(least.exponent);
    }
    powers.push_back(pow_open(number(base), number(Rational(exponent))));
    if (negative && count % 2 == 1) {
      powers.push_back(number(Rational(-1)));
    }
    opened.insert(numberNode);
  }
  if (!opened.empty()) {
    std::erase_if(factors, [&](XId factor) { return opened.contains(factor.value); });
    factors.insert(factors.end(), powers.begin(), powers.end());
  }
  // The open powers of one integer m ≥ 2 as one power: m^K and (1/m)^L, with the power of m in each of the product's
  // other numbers (c is (c / m^v)·m^v, v below 0 where m divides c's denominator), are m to the sum of their exponents,
  // or 1/m to its negation, or nothing where the sum is 0. An integer is taken in the order its first open power is
  // met; a number gives each its whole power of it.
  struct OneBase {
    Integer integer;  // m
    Integer exponent; // the sum so far
  };
  llvm::SmallVector<OneBase, 2> bases;
  const auto openPowerOf = [&](XId factor) -> std::optional<std::pair<Integer, Integer>> { // m and its exponent
    const Node &power = node(factor);
    if (power.op != XOp::pow || node(power.args[0]).op != XOp::number || node(power.args[1]).op != XOp::number) {
      return std::nullopt;
    }
    const Rational &base = node(power.args[0]).number;
    const Rational &exponent = node(power.args[1]).number;
    if (base.sign() <= 0 || !exponent.is_integer() || exponent.sign() <= 0) {
      return std::nullopt;
    }
    if (base.is_integer() && base.numerator_bits() >= 2) {
      return std::pair(base.numerator(), exponent.numerator());
    }
    if (!base.is_integer() && base.numerator_bits() == 1) {
      return std::pair(base.denominator(), -exponent.numerator());
    }
    return std::nullopt;
  };
  std::vector<XId> kept;
  kept.reserve(factors.size());
  for (const XId factor : factors) {
    const std::optional<std::pair<Integer, Integer>> power = openPowerOf(factor);
    if (!power.has_value()) {
      kept.push_back(factor);
      continue;
    }
    const auto known = std::ranges::find_if(bases, [&](const OneBase &b) { return b.integer == power->first; });
    if (known == bases.end()) {
      bases.push_back({.integer = power->first, .exponent = power->second});
    } else {
      known->exponent = known->exponent + power->second;
    }
  }
  if (bases.empty()) {
    return;
  }
  for (OneBase &base : bases) {
    for (XId &factor : kept) {
      const Node &candidate = node(factor);
      if (candidate.op != XOp::number) {
        continue;
      }
      const Rational &whole = candidate.number;
      charge(detail::division_ops(detail::limbs(whole.numerator_bits()), detail::limbs(base.integer.bits())) +
             detail::division_ops(detail::limbs(whole.denominator_bits()), detail::limbs(base.integer.bits())));
      const Valuation above = remove_prime(whole.numerator(), base.integer); // of any factor above 1 (fmpz_remove)
      const Valuation below = remove_prime(whole.denominator(), base.integer);
      if (above.exponent == 0 && below.exponent == 0) {
        continue;
      }
      base.exponent = base.exponent + Integer::from_natural(above.exponent) - Integer::from_natural(below.exponent);
      factor = number(*Rational::fraction(above.rest, below.rest));
    }
    if (base.exponent.sign() > 0) {
      kept.push_back(pow_open(number(Rational(base.integer)), number(Rational(base.exponent))));
    } else if (base.exponent.sign() < 0) {
      kept.push_back(pow_open(number(*Rational::fraction(Integer(1), base.integer)), number(Rational(-base.exponent))));
    }
  }
  factors = std::move(kept);
}

std::vector<XId> ExactExprs::merge_powers_of_one_base(std::vector<XId> &factors, Repeats repeats) {
  // where repeats merge, a base written twice merges; else only the powers written as powers
  const llvm::SmallVector<std::uint32_t, 4> shared =
      repeats == Repeats::merged ? sharedBases(*this, factors) : llvm::SmallVector<std::uint32_t, 4>();
  if (shared.empty() && std::ranges::none_of(factors, [&](XId f) {
        const XOp op = node(f).op;
        return op == XOp::exp || op == XOp::sqrt || op == XOp::pow;
      })) {
    return {}; // most products: nothing to merge
  }
  // the groups by base (e for the exponentials, then a base's node, a number's open powers apart), in the order of
  // their first factor, each the positions of its factors
  constexpr std::uint32_t kExponentials = 0;
  constexpr std::uint32_t kPowersOfANode = 1;
  constexpr std::uint32_t kOpenPowersOfANumber = 2;
  llvm::MapVector<std::pair<std::uint32_t, std::uint32_t>, llvm::SmallVector<std::size_t, 2>> groups;
  std::vector<Power> powers(factors.size()); // by position, of the factors in a group
  for (std::size_t at = 0; at < factors.size(); ++at) {
    if (const std::optional<Power> p = powerOf(*this, factors[at], shared)) {
      groups[p->exponential ? std::pair(kExponentials, 0U)
                            : std::pair(p->openNumber ? kOpenPowersOfANumber : kPowersOfANode, p->base.value)]
          .push_back(at);
      powers[at] = *p;
    }
  }
  std::vector<XId> made;
  llvm::BitVector merged(static_cast<unsigned>(factors.size()));
  const auto take = [&](llvm::ArrayRef<std::size_t> members, llvm::ArrayRef<XId> powersMade) {
    for (const std::size_t at : members) {
      merged.set(static_cast<unsigned>(at));
    }
    made.insert(made.end(), powersMade.begin(), powersMade.end());
  };
  for (const auto &[key, members] : groups) {
    std::vector<XId> exponents;
    exponents.reserve(members.size());
    for (const std::size_t at : members) {
      exponents.push_back(powers[at].exponent);
    }
    if (key.first ==
        kExponentials) { // e^a·e^b = e^(a + b), one exponential, so e·e^(−1) is 1 by its form and its floor is decided
      if (members.size() >= 2) {
        take(members, exp(add(exponents)));
      }
      continue;
    }
    const XId base = powers[members.front()].base;
    const std::optional<Rational> rationalBase = rational(base);
    // A product's square roots of rationals alone merge whatever their radicands, one root of their product
    // (fold_roots; the expansion's merged roots), which is the merge of one radicand's too.
    if (rationalBase.has_value() &&
        std::ranges::all_of(members, [&](std::size_t at) { return node(factors[at]).op == XOp::sqrt; })) {
      continue;
    }
    // b ≠ 0 as the cancellations read it (is_zero_on_domain), so that b·b^(−1) is 1 where b·(1/b) is; asked only where
    // a merge needs it
    const auto nonzeroBase = [&] {
      return rationalBase.has_value() ? !rationalBase->is_zero() : is_zero_on_domain(base) == Truth::no;
    };
    std::optional<Rational> sum(Rational(0));
    bool positive = true;
    for (const XId t : exponents) {
      const std::optional<Rational> q = rational(t);
      if (!q.has_value()) {
        sum.reset();
        break;
      }
      charge(detail::sum_ops(*sum, *q));
      *sum += *q;
      positive = positive && q->sign() > 0;
    }
    if (!sum.has_value()) { // b^s·b^t = b^(s + t) for b ≠ 0, whatever s and t are
      if (members.size() >= 2 && nonzeroBase()) {
        take(members, pow(base, add(exponents)));
      }
      continue;
    }
    // b^s·b^t = b^(s + t) wherever b ≠ 0 or s + t ≠ 0: at b = 0 it is 0·0 against 0^(s + t), 1 where s + t is 0
    // (0^(1/2)·0^(−1/2)), so for a base not known nonzero only where every exponent is positive.
    if (members.size() >= 2 && !positive && !nonzeroBase()) {
      continue;
    }
    // b^(w + f) = b^w·b^f for its whole part w and its fraction f ∈ [0, 1), b = 0 included (0·0 against 0, the
    // exponent not 0): the whole part a number for a rational base, the base's natural power for another (a negative
    // whole part of another base would be a quotient: such a power is kept as it is; two or more powers merged have a
    // positive sum there, as above).
    const Rational fraction = detail::fraction_part(*sum);
    const Rational whole = *sum - fraction;
    if (members.size() == 1 &&
        (whole.is_zero() || fraction.is_zero() || (!rationalBase.has_value() && whole.sign() < 0))) {
      continue; // one power, already its own form: a fraction below 1, an integer power, or a negative power of a
                // base that is no number (its whole part would be a quotient)
    }
    // The whole part kept open where its number would be large (pow_open: a power of 1/2 merged with another stays
    // an open power, as its factors were).
    llvm::SmallVector<XId, 2> parts;
    if (!whole.is_zero()) {
      parts.push_back(pow_open(base, number(whole)));
    }
    if (!fraction.is_zero()) {
      parts.push_back(pow(base, number(fraction)));
    }
    // Already its own form: the factors there are what the merge would make (a factor alone, an integer power, a
    // fraction below 1, b beside √b).
    const auto factorAt = [&](std::size_t at) { return factors[at]; };
    if (parts.size() == members.size() &&
        std::ranges::is_permutation(parts, members, {}, {}, factorAt)) { // check_names: allow (ids: no charge)
      continue;
    }
    take(members, parts);
  }
  if (merged.none()) {
    return made;
  }
  std::vector<XId> kept;
  kept.reserve(factors.size());
  for (std::size_t at = 0; at < factors.size(); ++at) {
    if (!merged.test(static_cast<unsigned>(at))) {
      kept.push_back(factors[at]);
    }
  }
  factors = std::move(kept);
  return made;
}

} // namespace marble::math
