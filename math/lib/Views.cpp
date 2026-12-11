// Structural views of formulas as written (Views.h): factors, summands, and the components an exponential splits into,
// grouped by the names each part reads.

#include "marble/math/CompactViews.h"
#include "marble/math/TraversalFrame.h"

#include "marble/math/Views.h"

#include <algorithm>
#include <iterator>
#include <numeric>
#include <optional>
#include <string>
#include <string_view>

#include "Canonicalizer.h"
#include "FormulaArena.h"
#include "Predicates.h"
#include "ProductFactors.h"
#include "marble/math/Sorting.h"
#include "llvm/ADT/DenseSet.h"

namespace marble::math {

std::optional<std::vector<std::pair<ExprId, ExprId>>> pair_tuple_components(const Formulas &formulas, ExprId left,
                                                                            ExprId right) {
  const Formula &a = node(formulas, left);
  const Formula &b = node(formulas, right);
  if (a.op != FormulaOp::tuple || b.op != FormulaOp::tuple || a.args.size() != b.args.size()) {
    return std::nullopt;
  }
  std::vector<std::pair<ExprId, ExprId>> pairs;
  pairs.reserve(a.args.size());
  for (std::size_t i = 0; i < a.args.size(); ++i) {
    pairs.emplace_back(a.args[i], b.args[i]);
  }
  return pairs;
}
namespace {

// The literal 0.
bool is_zero_literal(const Formulas &formulas, ExprId e) {
  const Formula &f = node(formulas, e);
  return (f.op == FormulaOp::integer || f.op == FormulaOp::rational) && f.number.is_zero();
}

} // namespace

bool requires_bracket(FormulaOp op, std::size_t argument) {
  return detail::info(op).operands == detail::Operands::bracket || (op == FormulaOp::conditional && argument == 0);
}

bool reads_as_sum(const Formulas &formulas, ExprId e) {
  const Formula &f = node(formulas, e);
  if (f.op == FormulaOp::add || f.op == FormulaOp::sub) {
    return true;
  }
  return f.op == FormulaOp::conditional && !is_zero_literal(formulas, f.args[1]) &&
         !is_zero_literal(formulas, f.args[2]);
}

namespace {

// A sum's operands as the summands view reads them, each with its sign: the operands of +, s and -t of s - t, and the
// two conditionals with a branch 0 of a conditional with none (if c then a else 0, if c then 0 else b).
struct SumOperand {
  ExprId value;
  bool negated = false;
};

std::expected<llvm::SmallVector<SumOperand, 2>, Error> sum_operands(Formulas &formulas, ExprId sum) {
  llvm::SmallVector<SumOperand, 2> operands;
  const Formula &written = node(formulas, sum); // the arena is a deque: interning moves nothing
  if (written.op == FormulaOp::add) {
    for (const ExprId operand : written.args) {
      operands.push_back({.value = operand});
    }
  } else if (written.op == FormulaOp::sub) {
    operands.push_back({.value = written.args[0]});
    operands.push_back({.value = written.args[1], .negated = true});
  } else {
    MARBLE_TRY(zero, formula(formulas, Formula{.number = Rational(0)}));
    MARBLE_TRY(taken, formula(formulas,
                              Formula{.op = FormulaOp::conditional, .args = {written.args[0], written.args[1], zero}}));
    MARBLE_TRY(otherwise, formula(formulas, Formula{.op = FormulaOp::conditional,
                                                    .args = {written.args[0], zero, written.args[2]}}));
    operands.push_back({.value = taken});
    operands.push_back({.value = otherwise});
  }
  return operands;
}

} // namespace

bool reads_as_product(const Formulas &formulas, ExprId e) {
  const Formula &f = node(formulas, e);
  if (f.op == FormulaOp::mul || f.op == FormulaOp::neg || f.op == FormulaOp::logical_and ||
      f.op == FormulaOp::quotient) {
    return true;
  }
  if (f.op == FormulaOp::conditional) {
    return is_zero_literal(formulas, f.args[1]) || is_zero_literal(formulas, f.args[2]);
  }
  return f.op == FormulaOp::eq && sort(formulas, f.args[0]) == Sort::tuple;
}

namespace {

// An inverse taken out of a quotient is a factor in its own right: opening 1/d again would produce the same inverse.
struct ProductPart {
  ExprId value;
  bool readAsProduct = true;
};

std::expected<llvm::SmallVector<ProductPart>, Error> product_parts(Formulas &formulas, ExprId expression) {
  llvm::SmallVector<ProductPart> parts;
  if (!reads_as_product(formulas, expression)) {
    if (!is_one(formulas, expression)) {
      parts.push_back({.value = expression, .readAsProduct = false});
    }
    return parts;
  }
  const Formula &written = node(formulas, expression); // the arena is a deque: interning moves nothing
  if (written.op == FormulaOp::neg) {
    MARBLE_TRY(minus_one, formula(formulas, Formula{.number = Rational(-1)}));
    parts.push_back({.value = minus_one, .readAsProduct = false});
    parts.push_back({.value = written.args.front()});
  } else if (written.op == FormulaOp::mul || written.op == FormulaOp::logical_and) {
    for (const ExprId arg : written.args) {
      parts.push_back({.value = arg});
    }
  } else if (written.op == FormulaOp::conditional) {
    const bool otherwise = is_zero_literal(formulas, written.args[1]);
    ExprId condition = written.args[0];
    if (otherwise) {
      MARBLE_TRY(negated, negate_condition(formulas, condition));
      condition = negated;
    }
    parts.push_back({.value = condition});
    parts.push_back({.value = written.args[otherwise ? 2 : 1]});
  } else if (written.op == FormulaOp::quotient) {
    MARBLE_TRY(one, formula(formulas, Formula{.number = Rational(1)}));
    MARBLE_TRY(inverse, formula(formulas, Formula{.op = FormulaOp::quotient, .args = {one, written.args[1]}}));
    parts.push_back({.value = written.args[0]});
    parts.push_back({.value = inverse, .readAsProduct = false});
  } else if (const auto pairs = pair_tuple_components(formulas, written.args[0], written.args[1])) {
    for (const auto &[left, right] : *pairs) {
      MARBLE_TRY(component, formula(formulas, Formula{.op = FormulaOp::eq, .args = {left, right}}));
      parts.push_back({.value = component, .readAsProduct = false});
    }
  } else {
    parts.push_back({.value = expression, .readAsProduct = false});
  }
  return parts;
}

bool number(const Formula &f) { return f.op == FormulaOp::integer || f.op == FormulaOp::rational; }

// The number a * b, kept an integer literal when both are
Formula product(const Formula &a, const Formula &b) {
  return Formula{.op = a.op == FormulaOp::integer && b.op == FormulaOp::integer ? FormulaOp::integer
                                                                                : FormulaOp::rational,
                 .number = a.number * b.number};
}

// k * e for a number literal k, with the numbers multiplied out (k * (c * s * d) is (k c d) * s, k * -s is (-k) * s);
// e itself when k is the integer 1 (a rational 1 is not dropped: it keeps the product's sort)
std::expected<ExprId, Error> times(Formulas &formulas, const Formula &coefficientAtRoot, ExprId expression) {
  struct Request {
    Formula k;
    ExprId e;
  };
  using Walk = TraversalFrame<Request, std::expected<ExprId, Error>>;
  return Walk::run(Request{.k = coefficientAtRoot, .e = expression}, [&](Request request) -> Walk {
    auto &[k, e] = request;
    if (k.op == FormulaOp::integer && k.number == Rational(1)) {
      co_return e;
    }
    const Formula &f = node(formulas, e);
    if (number(f)) {
      co_return formula(formulas, product(k, f));
    }
    if (f.op == FormulaOp::neg) {
      co_return (co_await Request{.k = product(k, Formula{.number = Rational(-1)}), .e = f.args[0]});
    }
    Formula c = k;
    std::vector<ExprId> rest;
    for (const ExprId arg : f.op == FormulaOp::mul ? f.args : std::vector<ExprId>{e}) {
      if (number(node(formulas, arg))) {
        c = product(c, node(formulas, arg));
      } else {
        rest.push_back(arg);
      }
    }
    if (rest.empty()) {
      co_return formula(formulas, c); // a product of numbers
    }
    if (c.op == FormulaOp::integer && c.number == Rational(1)) {
      co_return rest.size() == 1 ? rest.front()
                                 : formula(formulas, Formula{.op = FormulaOp::mul, .args = std::move(rest)});
    }
    MARBLE_CO_TRY(scale, formula(formulas, c));
    rest.insert(rest.begin(), scale);
    co_return formula(formulas, Formula{.op = FormulaOp::mul, .args = std::move(rest)});
  });
}

// e as k * s, s a sum (+ or -) and k a number: -s is (-1) * s, and a product of numbers and one sum is their product
// times it. nullopt where e has no such form.
std::optional<std::pair<Formula, ExprId>> scaled_sum(const Formulas &formulas, ExprId expression) {
  using Walk = TraversalFrame<ExprId, std::optional<std::pair<Formula, ExprId>>>;
  return Walk::run(expression, [&](ExprId e) -> Walk {
    const Formula &f = node(formulas, e);
    if (f.op == FormulaOp::add || f.op == FormulaOp::sub) {
      co_return std::pair(Formula{.number = Rational(1)}, e);
    }
    if (f.op == FormulaOp::neg) {
      std::optional<std::pair<Formula, ExprId>> inner = (co_await f.args[0]);
      if (inner) {
        inner->first = product(Formula{.number = Rational(-1)}, inner->first);
      }
      co_return inner;
    }
    if (f.op == FormulaOp::quotient && number(node(formulas, f.args[1])) &&
        !node(formulas, f.args[1]).number.is_zero()) {
      std::optional<std::pair<Formula, ExprId>> inner = (co_await f.args[0]); // (a + b) / c is a / c + b / c
      const std::expected<Rational, Error> inverse = divide(Rational(1), node(formulas, f.args[1]).number);
      if (!inner || !inverse) {
        co_return std::nullopt;
      }
      inner->first = product(Formula{.op = FormulaOp::rational, .number = *inverse}, inner->first);
      co_return inner;
    }
    if (f.op != FormulaOp::mul) {
      co_return std::nullopt;
    }
    Formula k{.number = Rational(1)};
    std::optional<std::pair<Formula, ExprId>> sum;
    for (const ExprId arg : f.args) {
      if (number(node(formulas, arg))) {
        k = product(k, node(formulas, arg));
        continue;
      }
      if (sum) {
        co_return std::nullopt; // a product of two sums is no sum as written
      }
      sum = (co_await arg);
      if (!sum) {
        co_return std::nullopt;
      }
    }
    if (sum) {
      sum->first = product(k, sum->first);
    }
    co_return sum;
  });
}

inline constexpr std::string_view kReadSummands = "reading a sum's summands";

struct CompactSummandReading {
  const Context &context;
  bool expandsSharedSubformula = false;
};

// The summands of e, each times the number k: the operands of +, and of s - t through its definition s + (-1) * t.
// Where `distribute`, a number times a sum (-s counts as (-1) * s, a sum over a number c as 1/c times it) gives the
// sum's summands each times the number, so exp(-(x + y)) splits as exp(x + y) does.
std::expected<void, Error> collect_summands(Formulas &formulas, ExprId expression, const Formula &coefficientAtRoot,
                                            bool distribute, std::vector<ExprId> &out,
                                            CompactSummandReading *reading = nullptr) {
  struct Request {
    ExprId e;
    Formula k;
  };
  using Walk = TraversalFrame<Request, std::expected<void, Error>>;
  llvm::DenseSet<std::uint32_t> expanded;
  return Walk::run(Request{.e = expression, .k = coefficientAtRoot}, [&](Request request) -> Walk {
    auto &[e, k] = request;
    if (reading && reading->expandsSharedSubformula) {
      co_return {};
    }
    const Formula &f = node(formulas, e);
    if (reading) {
      MARBLE_CO_RETURN_IF_ERROR(
          reading->context.spend_ops(SaturatingCount(1) + SaturatingCount(f.args.size()), kReadSummands));
      if ((reads_as_sum(formulas, e) || distribute) && !expanded.insert(e.value()).second &&
          (reads_as_sum(formulas, e) || scaled_sum(formulas, e))) {
        reading->expandsSharedSubformula = true;
        co_return {};
      }
    }
    if (f.op == FormulaOp::sub) {
      MARBLE_CO_TRY(sum, unfold(formulas, e));
      co_return (co_await Request{.e = sum, .k = k});
    }
    if (reads_as_sum(formulas, e)) {
      MARBLE_CO_TRY(operands, sum_operands(formulas, e));
      for (const SumOperand &operand : operands) {
        MARBLE_CO_RETURN_IF_ERROR((co_await Request{.e = operand.value, .k = k}));
      }
      co_return {};
    }
    if (const std::optional<std::pair<Formula, ExprId>> scaled =
            distribute ? scaled_sum(formulas, e) : std::optional<std::pair<Formula, ExprId>>()) {
      co_return (co_await Request{.e = scaled->second, .k = product(k, scaled->first)});
    }
    MARBLE_CO_TRY(term, times(formulas, k, e));
    out.push_back(term);
    co_return {};
  });
}

} // namespace

std::expected<std::vector<ExprId>, Error> factors(Formulas &formulas, ExprId e) {
  std::vector<ExprId> out;
  using Walk = TraversalFrame<ExprId, std::expected<void, Error>>;
  MARBLE_RETURN_IF_ERROR(Walk::run(e, [&](ExprId value) -> Walk {
    MARBLE_CO_TRY(parts, product_parts(formulas, value));
    for (const ProductPart &part : parts) {
      if (part.readAsProduct) {
        MARBLE_CO_RETURN_IF_ERROR((co_await part.value));
      } else {
        out.push_back(part.value);
      }
    }
    co_return {};
  }));
  if (out.empty()) {
    MARBLE_TRY(one, formula(formulas, Formula{.number = Rational(1)}));
    out.push_back(one);
  }
  return out;
}

std::expected<detail::ProductFactors, Error> detail::count_product_factors(const Context &ctx, Formulas &formulas,
                                                                           ExprId product, WrittenFactors *reading,
                                                                           std::size_t *operandSlots) {
  llvm::DenseMap<std::uint32_t, llvm::SmallVector<ProductPart>> edges;
  llvm::SmallVector<ExprId> operands_first;
  const std::string_view workReason = reading ? "reading a product's factors" : "comparing a product's factors";
  using Walk = TraversalFrame<ExprId, std::expected<void, Error>>;
  MARBLE_RETURN_IF_ERROR(Walk::run(product, [&](ExprId value) -> Walk {
    if (const auto seen = edges.find(value.value()); seen != edges.end()) {
      if (reading) {
        const auto &parts = seen->second;
        if (parts.size() == 1 && parts.front().value == value && !parts.front().readAsProduct) {
          reading->leaves.push_back(value);
        } else if (!parts.empty()) {
          reading->expandsSharedSubformula = true;
        }
      }
      co_return {};
    }
    const auto &written = node(formulas, value);
    MARBLE_CO_RETURN_IF_ERROR(ctx.spend_ops(SaturatingCount(1) + SaturatingCount(written.args.size()), workReason));
    if (operandSlots) {
      *operandSlots += written.args.size();
    }
    llvm::SmallVector<ProductPart> parts;
    MARBLE_CO_ASSIGN_OR_RETURN(parts, product_parts(formulas, value));
    for (const ProductPart &part : parts) {
      if (part.readAsProduct) {
        MARBLE_CO_RETURN_IF_ERROR((co_await part.value));
      } else if (reading) {
        reading->leaves.push_back(part.value);
      }
    }
    edges.try_emplace(value.value(), std::move(parts));
    operands_first.push_back(value);
    co_return {};
  }));

  if (reading && !reading->expandsSharedSubformula) {
    return ProductFactors{};
  }
  llvm::DenseMap<std::uint32_t, Integer> copies{{product.value(), Integer(1)}};
  ProductFactors factors;
  for (const ExprId value : llvm::reverse(operands_first)) {
    const Integer multiplicity = copies.at(value.value());
    for (const ProductPart &part : edges.at(value.value())) {
      if (part.readAsProduct) {
        copies[part.value.value()] += multiplicity;
      } else {
        factors[part.value.value()] += multiplicity;
      }
    }
  }
  return factors;
}

std::expected<std::vector<ExprId>, Error> compact_factors(const Context &ctx, Formulas &formulas, ExprId product) {
  detail::WrittenFactors reading;
  MARBLE_TRY(counts, detail::count_product_factors(ctx, formulas, product, &reading));
  auto &leaves = reading.leaves;
  if (leaves.empty()) {
    MARBLE_TRY(one, formula(formulas, {.number = Rational(1)}, ctx.budget()));
    leaves.push_back(one);
  }
  if (!reading.expandsSharedSubformula) {
    return std::move(leaves);
  }
  std::vector<ExprId> compact;
  llvm::DenseSet<std::uint32_t> emitted;
  for (const auto factor : leaves) {
    const auto found = counts.find(factor.value());
    if (found == counts.end() || !emitted.insert(factor.value()).second) {
      continue;
    }
    const Integer copies = found->second;
    if (copies == Integer(1) || is_bracket(node(formulas, factor).op)) {
      compact.push_back(factor);
    } else {
      MARBLE_TRY(exponent, formula(formulas, {.number = Rational(copies)}, ctx.budget()));
      MARBLE_TRY(power, formula(formulas, {.op = FormulaOp::pow, .args = {factor, exponent}}, ctx.budget()));
      compact.push_back(power);
    }
  }
  return compact;
}

namespace {

struct SignedOperand {
  ExprId value;
  Rational scale;
};
using SignedOperands = llvm::SmallVector<SignedOperand, 2>;

// Propagate path weights in reverse topological order. A shared expression receives the
// sum of all incoming weights before its operands are visited (DAG path counting).
template <class Split>
std::expected<llvm::SmallVector<SignedOperand>, Error> signed_leaves(const Context &ctx, Formulas &formulas, ExprId sum,
                                                                     Split &&split) {
  llvm::DenseMap<std::uint32_t, SignedOperands> edges;
  llvm::SmallVector<ExprId> operandsFirst;
  using Walk = TraversalFrame<ExprId, std::expected<void, Error>>;
  MARBLE_RETURN_IF_ERROR(Walk::run(sum, [&](ExprId value) -> Walk {
    if (edges.contains(value.value())) {
      co_return {};
    }
    SignedOperands parts;
    const auto &written = node(formulas, value);
    MARBLE_CO_RETURN_IF_ERROR(ctx.spend_ops(SaturatingCount(1) + SaturatingCount(written.args.size()), kReadSummands));
    if (reads_as_sum(formulas, value)) {
      MARBLE_CO_TRY(operands, sum_operands(formulas, value));
      for (const SumOperand &operand : operands) {
        parts.push_back({.value = operand.value, .scale = Rational(operand.negated ? -1 : 1)});
      }
    } else {
      MARBLE_CO_TRY(scaled, split(value));
      if (scaled)
        parts.push_back(*scaled);
    }
    for (const auto &part : parts) {
      MARBLE_CO_RETURN_IF_ERROR((co_await part.value));
    }
    edges.try_emplace(value.value(), std::move(parts));
    operandsFirst.push_back(value);
    co_return {};
  }));
  llvm::DenseMap<std::uint32_t, Rational> weights{{sum.value(), Rational(1)}};
  for (const auto value : llvm::reverse(operandsFirst)) {
    const auto &parts = edges.at(value.value());
    if (parts.empty()) {
      continue;
    }
    const Rational weight = weights.lookup(value.value());
    for (const auto &[part, scale] : parts) {
      auto &partWeight = weights.try_emplace(part.value(), Rational(0)).first->second;
      partWeight += weight * scale;
    }
  }
  llvm::SmallVector<SignedOperand> leaves;
  for (const auto value : operandsFirst) {
    if (edges.at(value.value()).empty()) {
      const auto &weight = weights.at(value.value());
      if (!weight.is_zero())
        leaves.push_back({.value = value, .scale = weight});
    }
  }
  return leaves;
}

std::expected<std::vector<ExprId>, Error> counted_summands(const Context &ctx, Formulas &formulas, ExprId sum,
                                                           bool distribute) {
  const auto split = [&](ExprId value) -> std::expected<std::optional<SignedOperand>, Error> {
    if (distribute) {
      if (const auto scaled = scaled_sum(formulas, value))
        return SignedOperand{.value = scaled->second, .scale = scaled->first.number};
    }
    return std::nullopt;
  };
  MARBLE_TRY(leaves, signed_leaves(ctx, formulas, sum, split));
  std::vector<ExprId> result;
  for (const auto &[value, weight] : leaves) {
    const auto kind = weight.is_integer() ? FormulaOp::integer : FormulaOp::rational;
    MARBLE_TRY(term, times(formulas, Formula{.op = kind, .number = weight}, value));
    result.push_back(term);
  }
  if (result.empty()) {
    MARBLE_TRY(zero, formula(formulas, {.number = Rational(0)}));
    result.push_back(zero);
  }
  return result;
}

} // namespace

std::expected<std::optional<BracketComplement>, Error> excluded_bracket(Context &ctx, Formulas &formulas,
                                                                        ExprId expression) {
  using Out = std::optional<BracketComplement>;
  bool scalarCoefficient = false;
  llvm::DenseMap<std::uint32_t, std::optional<Rational>> constants;
  const auto constant = [&](ExprId value) -> std::expected<std::optional<Rational>, Error> {
    const auto &written = node(formulas, value);
    if (number(written))
      return written.number;
    if (is_bracket(written.op) || reads_free(formulas, value) || free_bound(formulas, value) != 0)
      return std::nullopt;
    if (const auto found = constants.find(value.value()); found != constants.end())
      return found->second;
    MARBLE_TRY(exact, canonical(ctx, formulas, value));
    return constants.try_emplace(value.value(), ctx.constant_value(exact)).first->second;
  };
  const auto split = [&](ExprId value) -> std::expected<std::optional<SignedOperand>, Error> {
    const auto &written = node(formulas, value);
    if (written.op == FormulaOp::neg)
      return SignedOperand{.value = written.args.front(), .scale = Rational(-1)};
    if (written.op == FormulaOp::quotient) {
      MARBLE_TRY(divisor, constant(written.args[1]));
      if (divisor && !divisor->is_zero()) {
        scalarCoefficient = true;
        return SignedOperand{.value = written.args[0], .scale = *divide(Rational(1), *divisor)};
      }
    }
    if (written.op == FormulaOp::mul) {
      std::optional<ExprId> term;
      Rational scale(1);
      for (const auto operand : written.args) {
        MARBLE_TRY(factor, constant(operand));
        if (factor) {
          scalarCoefficient |= sort(formulas, operand) != Sort::index;
          scale *= *factor;
        } else if (!term) {
          term = operand;
        } else {
          return std::nullopt;
        }
      }
      if (term)
        return SignedOperand{.value = *term, .scale = std::move(scale)};
    }
    return std::nullopt;
  };
  MARBLE_TRY(leaves, signed_leaves(ctx, formulas, expression, split));
  std::optional<ExprId> excluded;
  for (const auto &[value, weight] : leaves) {
    if (is_bracket(node(formulas, value).op)) {
      if (excluded || weight != Rational(-1))
        return Out();
      excluded = value;
    }
  }
  if (!excluded)
    return Out();
  Rational offset(0);
  for (const auto &[value, weight] : leaves) {
    if (value != *excluded) {
      MARBLE_TRY(c, constant(value));
      if (!c)
        return Out();
      scalarCoefficient |= sort(formulas, value) != Sort::index;
      offset += weight * *c;
    }
  }
  return offset == Rational(1) ? Out({.excluded = *excluded, .scalarCoefficient = scalarCoefficient}) : Out();
}

std::expected<std::vector<ExprId>, Error> compact_summands(const Context &ctx, Formulas &formulas, ExprId sum,
                                                           bool distribute) {
  std::vector<ExprId> written;
  CompactSummandReading reading{.context = ctx};
  MARBLE_RETURN_IF_ERROR(
      collect_summands(formulas, sum, Formula{.number = Rational(1)}, distribute, written, &reading));
  return reading.expandsSharedSubformula ? counted_summands(ctx, formulas, sum, distribute)
                                         : std::expected<std::vector<ExprId>, Error>(std::move(written));
}

std::expected<std::vector<ExprId>, Error> compact_summands_with_complements(const Context &ctx, Formulas &formulas,
                                                                            ExprId sum) {
  const auto op = node(formulas, sum).op;
  return op == FormulaOp::logical_not || op == FormulaOp::ne ? summands_with_complements(formulas, sum)
                                                             : compact_summands(ctx, formulas, sum);
}

std::expected<std::vector<ExprId>, Error> summands(Formulas &formulas, ExprId e) {
  std::vector<ExprId> out;
  MARBLE_RETURN_IF_ERROR(collect_summands(formulas, e, Formula{.number = Rational(1)}, false, out));
  return out;
}

std::expected<std::vector<ExprId>, Error> summands_with_complements(Formulas &formulas, ExprId e) {
  const auto op = node(formulas, e).op;
  if (op != FormulaOp::logical_not && op != FormulaOp::ne) {
    return summands(formulas, e);
  }
  MARBLE_TRY(one, formula(formulas, Formula{.number = Rational(1)}));
  MARBLE_TRY(excluded, negate_condition(formulas, e));
  MARBLE_TRY(negative, formula(formulas, Formula{.op = FormulaOp::neg, .args = {excluded}}));
  return std::vector{one, negative};
}

std::expected<std::vector<ExprId>, Error> distributed_summands(Formulas &formulas, ExprId e) {
  std::vector<ExprId> out;
  MARBLE_RETURN_IF_ERROR(collect_summands(formulas, e, Formula{.number = Rational(1)}, true, out));
  return out;
}

std::pair<Rational, ExprId> coefficient(const Formulas &formulas, ExprId expression) {
  using Walk = TraversalFrame<ExprId, std::pair<Rational, ExprId>>;
  return Walk::run(expression, [&](ExprId e) -> Walk {
    const Formula &f = node(formulas, e);
    if (f.op == FormulaOp::neg) {
      auto [c, a] = (co_await f.args[0]);
      co_return {-c, a};
    }
    if (f.op != FormulaOp::mul) {
      co_return {Rational(1), e};
    }
    Rational c(1);
    std::optional<ExprId> rest;
    for (const ExprId arg : f.args) {
      const Formula &n = node(formulas, arg);
      if (number(n)) {
        c *= n.number;
      } else if (rest) {
        co_return {Rational(1), e}; // two factors that are no number: the summand as written
      } else {
        rest = arg;
      }
    }
    co_return rest ? std::pair(c, *rest) : std::pair(Rational(1), e);
  });
}

std::optional<ExprId> unimodular_exponent(const Formulas &formulas, ExprId f) {
  const Formula &n = node(formulas, f);
  if (n.op == FormulaOp::phase && !n.args.empty()) {
    return n.args.front();
  }
  if (n.op != FormulaOp::pow || n.args.size() != 2) {
    return std::nullopt;
  }
  const Formula &base = node(formulas, n.args.front());
  const bool minus_one = (base.op == FormulaOp::integer && base.number == Rational(-1)) ||
                         (base.op == FormulaOp::neg && node(formulas, base.args.front()).op == FormulaOp::integer &&
                          node(formulas, base.args.front()).number == Rational(1));
  return minus_one ? std::optional(n.args[1]) : std::nullopt;
}

namespace {

// A part of a formula grouped by the names it reads, as components() cuts a unimodular factor's summand: the sum of
// `summed`.
struct Part {
  std::vector<ExprId> summed;
  std::vector<SymbolId> reads; // its axes, each once
  std::vector<std::string> by; // their names, sorted, each once: its key
};

class Cut {
public:
  Cut(Context &ctx, Formulas &formulas, detail::Canonicalizer &canonicalizer, const Splitting &splitting)
      : ctx_(ctx), formulas_(formulas), canonicalizer_(canonicalizer), splitting_(splitting) {}

  // The axes e reads (the sides only, where given).
  std::expected<std::vector<SymbolId>, Error> axes(ExprId e) {
    std::vector<SymbolId> symbols;
    MARBLE_ASSIGN_OR_RETURN(symbols, detail::read_symbols(ctx_, formulas_, canonicalizer_, e));
    if (splitting_.sides) {
      std::erase_if(symbols, [&](SymbolId x) {
        return ctx_.data(x).name != splitting_.sides->first && ctx_.data(x).name != splitting_.sides->second;
      });
    }
    return symbols;
  }

  // e's parts by the names they read, each the sum of its summands: a sum's are its summands' parts, a product's its
  // factors' parts multiplied out, an atom's itself. Parts reading the same names merge, and e stays as written where
  // it is one part. A factor of one part, closed or one-sided ((n - 1)^200, N - 1), is never expanded:
  // (N - 1 - i) * j is (N - 1) * j + -1 * i * j.
  std::expected<std::vector<Part>, Error> parts(ExprId expression) {
    using Walk = TraversalFrame<ExprId, std::expected<std::vector<Part>, Error>>;
    return Walk::run(expression, [this](ExprId e) -> Walk {
      MARBLE_CO_TRY(summed, summands(formulas_, e));
      std::vector<Part> out;
      if (summed.size() > 1) {
        for (const ExprId s : summed) {
          std::vector<Part> inner;
          MARBLE_CO_ASSIGN_OR_RETURN(inner, (co_await s));
          for (Part &p : inner) {
            merge(out, std::move(p));
          }
        }
        co_return whole(e, std::move(out));
      }
      MARBLE_CO_TRY(each, factors(formulas_, e));
      if (each.size() == 1) {
        MARBLE_CO_TRY(read, axes(e));
        co_return std::vector<Part>{Part{.summed = {e}, .reads = read, .by = names(read)}};
      }
      out.push_back(Part{});
      for (const ExprId f : each) {
        MARBLE_CO_TRY(inner, (co_await f));
        std::vector<Part> next;
        for (const Part &a : out) {
          for (const Part &b : inner) {
            MARBLE_CO_TRY(right, written(b));
            Part p{.summed = {right}, .reads = a.reads, .by = a.by};
            if (!a.summed.empty()) {
              MARBLE_CO_TRY(left, written(a));
              MARBLE_CO_ASSIGN_OR_RETURN(p.summed.front(), multiplied(left, right));
            }
            join(p, b);
            merge(next, std::move(p));
          }
        }
        out = std::move(next);
      }
      co_return whole(e, std::move(out));
    });
  }

  // The part's formula: its summand, or their sum, each summand's numbers multiplied out (-1 * 1 is -1).
  std::expected<ExprId, Error> written(const Part &p) {
    std::vector<ExprId> args;
    for (const ExprId s : p.summed) {
      MARBLE_TRY(one, formula(formulas_, Formula{.number = Rational(1)}));
      MARBLE_TRY(folded, multiplied(s, one));
      args.push_back(folded);
    }
    return args.size() == 1 ? std::expected<ExprId, Error>(args.front())
                            : formula(formulas_, Formula{.op = FormulaOp::add, .args = std::move(args)});
  }

private:
  // a * b, the factors of each a product's, their numbers multiplied out: 1 * $y is $y, -1 * 1 is -1
  std::expected<ExprId, Error> multiplied(ExprId a, ExprId b) {
    Formula c{.number = Rational(1)};
    std::vector<ExprId> rest;
    for (const ExprId side : {a, b}) {
      const Formula &f = node(formulas_, side);
      for (const ExprId arg : f.op == FormulaOp::mul ? f.args : std::vector<ExprId>{side}) {
        if (number(node(formulas_, arg))) {
          c = product(c, node(formulas_, arg));
        } else {
          rest.push_back(arg);
        }
      }
    }
    if (rest.empty()) {
      return formula(formulas_, c);
    }
    if (rest.size() == 1) {
      return times(formulas_, c, rest.front());
    }
    MARBLE_TRY(m, formula(formulas_, Formula{.op = FormulaOp::mul, .args = std::move(rest)}));
    return times(formulas_, c, m);
  }

  [[nodiscard]] std::vector<std::string> names(const std::vector<SymbolId> &reads) const {
    std::vector<std::string> out;
    out.reserve(reads.size());
    for (const SymbolId x : reads) {
      out.push_back(ctx_.data(x).name);
    }
    marble::sort(out);
    out.erase(std::ranges::unique(out).begin(), out.end());
    return out;
  }

  static void join(Part &into, const Part &from) {
    for (const SymbolId x : from.reads) {
      if (std::ranges::find(into.reads, x) == into.reads.end()) {
        into.reads.push_back(x);
      }
    }
    std::vector<std::string> by;
    std::ranges::set_union(into.by, from.by, std::back_inserter(by));
    into.by = std::move(by);
  }

  // p into `out`: summed into the part reading its names, else a part of its own.
  static void merge(std::vector<Part> &out, Part p) {
    const auto at = std::ranges::find(out, p.by, &Part::by);
    if (at == out.end()) {
      out.push_back(std::move(p));
      return;
    }
    at->summed.insert(at->summed.end(), p.summed.begin(), p.summed.end());
    join(*at, p);
  }

  // e itself where its parts are one
  static std::vector<Part> whole(ExprId e, std::vector<Part> parts) {
    if (parts.size() == 1) {
      parts.front().summed = {e};
    }
    return parts;
  }

  Context &ctx_;
  Formulas &formulas_;
  detail::Canonicalizer &canonicalizer_;
  const Splitting &splitting_;
};

} // namespace

std::expected<std::vector<std::vector<ExprId>>, Error> components(Context &ctx, Formulas &formulas, ExprId s,
                                                                  const Scope &scope, const Splitting &splitting) {
  return detail::metered(ctx, [&]() -> std::expected<std::vector<std::vector<ExprId>>, Error> {
    MARBLE_RETURN_IF_ERROR(detail::answer_for(ctx, formulas, {s}));
    MARBLE_TRY(sized, detail::index_scope(ctx, scope, detail::meter_of(ctx)));
    detail::Canonicalizer canonicalizer(&ctx, &formulas, &sized->scope, &detail::meter_of(ctx));
    ExprId read = s;
    if (const Formula &top = node(formulas, s);
        splitting.parity && top.op == FormulaOp::mod) { // (−1)^(e mod 2m) = (−1)^e
      MARBLE_TRY(modulus, canonicalizer.of(top.args[1]));
      MARBLE_TRY(even, detail::even(ctx, modulus, sized->scope));
      read = even ? top.args[0] : s;
    }
    MARBLE_TRY(summed, compact_summands(ctx, formulas, read, true));
    Cut cut(ctx, formulas, canonicalizer, splitting);
    // The nodes: a unimodular factor's summand's parts, else the summand, each with the axes it reads.
    struct Node {
      std::size_t summand;
      ExprId unit;
      std::vector<SymbolId> reads;
    };
    std::vector<Node> nodes;
    for (std::size_t i = 0; i < summed.size(); ++i) {
      if (splitting.parity) {
        MARBLE_TRY(form, canonicalizer.of(summed[i]));
        MARBLE_TRY(even, detail::even(ctx, form, sized->scope));
        if (even) {
          continue; // (−1)^(2a) = 1: in no group
        }
      }
      if (splitting.unimodular) {
        MARBLE_TRY(parts, cut.parts(summed[i]));
        if (parts.size() > 1) {
          for (const Part &p : parts) {
            MARBLE_TRY(unit, cut.written(p));
            nodes.push_back(Node{.summand = i, .unit = unit, .reads = p.reads});
          }
          continue;
        }
      }
      MARBLE_TRY(reads, cut.axes(summed[i]));
      nodes.push_back(Node{.summand = i, .unit = summed[i], .reads = reads});
    }
    if (splitting.by_side && splitting.sides) {
      std::array<std::vector<ExprId>, 4> by_side;
      for (const Node &part : nodes) {
        std::size_t side = 0;
        for (const SymbolId axis : part.reads) {
          side |= ctx.data(axis).name == splitting.sides->first ? 1U : 2U;
        }
        by_side[side].push_back(part.unit);
      }
      std::vector<std::vector<ExprId>> groups;
      for (auto &part : by_side) {
        if (!part.empty()) {
          groups.push_back(std::move(part));
        }
      }
      return groups;
    }
    // Union-find over the nodes, two linked through an axis both read (both reading both sides, or neither, where the
    // factor is unimodular), those reading none through the first of them.
    std::vector<std::size_t> parent(nodes.size());
    std::ranges::iota(parent, 0);
    const auto root = [&](std::size_t i) {
      while (parent[i] != i) {
        parent[i] = parent[parent[i]];
        i = parent[i];
      }
      return i;
    };
    const auto named = [&](const std::vector<SymbolId> &reads, std::string_view name) {
      return std::ranges::any_of(reads, [&](SymbolId x) { return ctx.data(x).name == name; });
    };
    ankerl::unordered_dense::map<std::uint64_t, std::size_t> readers; // each (axis, both sides): its first node
    std::optional<std::size_t> closed;
    for (std::size_t n = 0; n < nodes.size(); ++n) {
      const std::vector<SymbolId> &reads = nodes[n].reads;
      if (reads.empty()) {
        parent[root(n)] = root(closed.value_or(n));
        closed = closed.value_or(n);
        continue;
      }
      const bool both = splitting.unimodular && splitting.sides && named(reads, splitting.sides->first) &&
                        named(reads, splitting.sides->second);
      for (const SymbolId x : reads) {
        const std::uint64_t key = (std::uint64_t{x.value()} << 1U) | (both ? 1U : 0U);
        if (const auto [found, inserted] = readers.try_emplace(key, n); !inserted) {
          parent[root(n)] = root(found->second);
        }
      }
    }
    // A summand whose nodes fall in one group is one unit as written; else each of its parts is one.
    std::vector<std::size_t> home(summed.size(), nodes.size());
    std::vector<bool> cut_apart(summed.size(), false);
    for (std::size_t n = 0; n < nodes.size(); ++n) {
      std::size_t &h = home[nodes[n].summand];
      cut_apart[nodes[n].summand] = cut_apart[nodes[n].summand] || (h != nodes.size() && h != root(n));
      h = h == nodes.size() ? root(n) : h;
    }
    std::vector<std::vector<ExprId>> groups;
    std::vector<std::size_t> group_of(nodes.size(), nodes.size());
    for (std::size_t n = 0; n < nodes.size(); ++n) {
      const std::size_t i = nodes[n].summand;
      std::size_t &slot = group_of[root(n)];
      if (slot == nodes.size()) {
        slot = groups.size();
        groups.emplace_back();
      }
      if (cut_apart[i]) {
        groups[slot].push_back(nodes[n].unit);
      } else if (n == 0 || nodes[n - 1].summand != i) {
        groups[slot].push_back(summed[i]);
      }
    }
    return groups;
  });
}

} // namespace marble::math
