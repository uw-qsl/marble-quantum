// Exact expressions at a target size (ExactExpr.h): the parameters' values substituted into the sizes, the scalar
// formulas evaluated by the denotation, and every operation rebuilt, so that rationals fold.

#include <algorithm>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "Store.h"
#include "marble/math/BudgetStops.h"
#include "marble/math/Canonical.h"
#include "marble/math/ExactEval.h"
#include "marble/math/ExactExpr.h"
#include "marble/math/TraversalFrame.h"

namespace marble::math {
namespace {

// Whether p reads an opaque symbol of one of `ops`, at any depth: floor(x) of a number x, an integer the evaluator,
// which works in rationals, may not compute; a sum or a product, which the Denoter reads in closed form.
bool reads_any(const Context &ctx, PolyId p, std::initializer_list<OpaqueOp> ops) {
  using Frame = TraversalFrame<PolyId, bool>;
  return Frame::run(p, [&](PolyId value) -> Frame {
    for (const Term &term : ctx.terms(value)) {
      for (const Factor &factor : ctx.factors(term.monomial)) {
        const Symbol &data = ctx.data(factor.symbol);
        if (data.kind != SymbolKind::opaque) {
          continue;
        }
        if (std::ranges::contains(ops, data.op)) {
          co_return true;
        }
        for (const PolyId arg : data.args) {
          if (co_await arg) {
            co_return true;
          }
        }
      }
    }
    co_return false;
  });
}

} // namespace

std::expected<XId, Error> ExactExprs::at(XId c, const Names &names, Powers powers, PointValues *visit) {
  Assignment params;
  for (const auto &[name, v] : names.params) {
    MARBLE_TRY(symbol, ctx_.param(name));
    params.set(symbol, v);
  }
  Denoter denoter(*this, names, powers);
  // Whether p reads a sum or a product (isum, iprod) of more points at the size than its body has factors: the
  // evaluator would visit them, and the Denoter reads the binder in closed form. A binder of few points is the
  // evaluator's, the cheaper of the two exact ways by their counts (a sum over Range 2). An extent that is no short
  // number at the size (a long power, kept open) is many points.
  const auto visitsManyPoints = [&](PolyId p) {
    std::vector<PolyId> waiting{p};
    std::unordered_set<std::uint32_t> seen;
    while (!waiting.empty()) {
      const PolyId at = waiting.back();
      waiting.pop_back();
      if (!seen.insert(at.value()).second) {
        continue;
      }
      for (const Term &term : ctx_.terms(at)) {
        for (const Factor &factor : ctx_.factors(term.monomial)) {
          const Symbol &data = ctx_.data(factor.symbol);
          if (data.kind != SymbolKind::opaque) {
            continue;
          }
          if (is_binder(data.op) && !data.args.empty()) {
            std::uint64_t bodyFactors = 0;
            for (const Term &inBody : ctx_.terms(data.args.back())) {
              bodyFactors += 1 + ctx_.factors(inBody.monomial).size();
            }
            SaturatingCount points(1);
            for (std::size_t k = 0; k + 1 < data.args.size(); ++k) {
              const std::expected<XId, Error> extent = size_at(data.args[k], params, Powers::open);
              const std::optional<Rational> written = extent.has_value() ? rational(*extent) : std::nullopt;
              points = written.has_value() && written->is_integer() ? points * count_of(written->numerator())
                                                                    : SaturatingCount::pastAnyBudget();
            }
            if (points.exceeds(bodyFactors)) {
              return true;
            }
          }
          waiting.insert(waiting.end(), data.args.begin(), data.args.end());
        }
      }
    }
    return false;
  };
  // A size whose sums or products (isum, iprod) have many points: its formula, denoted where every binder in it has
  // its closed form (ExactBinders.cpp), its long powers open; nullopt where one has none (its points are not visited
  // there) or the formula is past the budget's size: the evaluator's then, as before. An implementation's fault is
  // returned.
  const auto closedSize = [&](PolyId p) -> std::expected<std::optional<XId>, Error> {
    if (!visitsManyPoints(p)) {
      return std::nullopt;
    }
    const std::expected<ExprId, Error> written = formula_of(ctx_, formulas_, p, ctx_.budget());
    if (!written.has_value()) {
      return implementation_fault(written.error().code) ? std::unexpected(written.error())
                                                        : std::expected<std::optional<XId>, Error>(std::nullopt);
    }
    std::expected<std::optional<XId>, Error> value = denoter.closedScalar(*written, {});
    if (!value.has_value() && !implementation_fault(value.error().code)) {
      return std::nullopt; // its refusal, if the meter's, stands for the evaluator too
    }
    return value;
  };
  // The values this point's readers made before (valuesAt_), found when the first open node is met: a closed
  // expression asks for none.
  std::unordered_map<std::uint32_t, XId> *kept = nullptr;
  const auto keptHere = [&]() -> std::unordered_map<std::uint32_t, XId> & {
    if (kept == nullptr) {
      // by the parameters' values first (a request of many sizes has many points: no scan of them all), then the
      // few points of those values compared in full
      std::string key = powers == Powers::open ? "open" : "numbers";
      for (const auto &[name, v] : names.params) {
        key += ';' + name + '=' + v.text();
      }
      std::vector<std::size_t> &candidates = valuesAtByParams_[key];
      const auto same = std::ranges::find_if(candidates, [&](std::size_t at) {
        const ValuesAt &point = valuesAt_[at];
        return point.powers == powers && point.names.params == names.params && point.names.consts == names.consts &&
               point.names.tables == names.tables;
      });
      if (same != candidates.end()) {
        kept = &valuesAt_[*same].values;
      } else {
        candidates.push_back(valuesAt_.size());
        ValuesAt &point = valuesAt_.emplace_back(ValuesAt{.names = names, .powers = powers, .values = {}});
        point.names.found.clear();
        kept = &point.values;
      }
    }
    return *kept;
  };
  std::unordered_map<std::uint32_t, XId> done;       // this call's, the found bounds' readers among them
  std::unordered_set<std::uint32_t> readsFoundBound; // the nodes whose value read Names::found
  using Frame = TraversalFrame<XId, std::expected<XId, Error>>;
  auto value = Frame::run(c, [&](XId x) -> Frame {
    if (x == XId{}) {
      // The refused expression is unavailable even after leaving the scope that tried to allocate it.
      const detail::Meter &meter = detail::meter_of(ctx_);
      if (const auto &cut = meter.refusal()) {
        co_return std::unexpected(*cut);
      }
      co_return std::unexpected(Error{.code = ErrorCode::misuse, .message = "no exact expression was available"});
    }
    if (closed(x)) {
      co_return x;
    }
    if (const auto found = done.find(x.value); found != done.end()) {
      co_return found->second;
    }
    if (!names.passing) {
      if (const auto found = keptHere().find(x.value); found != keptHere().end()) {
        co_return found->second;
      }
    } else if (visit != nullptr) {
      if (const auto found = visit->find(x.value); found != visit->end()) {
        co_return found->second;
      }
    }
    const Node &n = nodes_[x.value];
    std::vector<XId> args;
    bool followsFound = n.op == XOp::found;
    for (const XId a : n.args) {
      MARBLE_CO_TRY(v, (co_await a));
      args.push_back(v);
      followsFound = followsFound || readsFoundBound.contains(a.value);
    }
    XId out;
    if (n.op == XOp::size) {
      const auto lookup = [&](std::string_view table, std::span<const Integer> index) {
        return denoter.lookup(table, index);
      };
      // As operations first, so that a power past the bits budget stays open and no refusal is recorded on the meter
      // (a failed evaluation would leave one standing for the construction that follows); any other symbol is the
      // evaluator's.
      if (std::expected<XId, Error> kept = size_at(PolyId(n.leaf), params, powers); kept.has_value()) {
        out = *kept;
      } else if (implementation_fault(kept.error().code)) {
        co_return std::unexpected(std::move(kept).error());
      } else if (std::expected<std::optional<XId>, Error> closed = closedSize(PolyId(n.leaf)); !closed.has_value()) {
        co_return std::unexpected(std::move(closed).error());
      } else if (closed->has_value()) {
        out = **closed;
      } else if (std::expected<Rational, Error> v = ctx_.evaluate(PolyId(n.leaf), params, lookup); v.has_value()) {
        out = number(*v);
      } else if (v.error().code == ErrorCode::misuse && reads_any(ctx_, PolyId(n.leaf), {OpaqueOp::floor})) {
        // the floor of a number the evaluator does not read, floor(sqrt(3)): the size's formula, denoted exactly
        MARBLE_CO_TRY(written, (formula_of(ctx_, formulas_, PolyId(n.leaf), ctx_.budget())));
        MARBLE_CO_TRY(value, (denoter.index(written, {})));
        out = number(Rational(value.front()));
      } else {
        co_return std::unexpected(std::move(v).error());
      }
    } else if (n.op == XOp::scalar) {
      MARBLE_CO_TRY(v, (denoter.scalar(ExprId(n.leaf), {})));
      out = v;
    } else if (n.op == XOp::found) { // its value where lowering found it, else open
      const auto value = names.found.find(n.leaf);
      out = value != names.found.end() ? value->second : x;
    } else {
      auto result = rebuilt(n, args, x, powers);
      if (!result) {
        co_return std::unexpected(std::move(result).error());
      }
      out = *std::move(result);
    }
    done.emplace(x.value, out);
    if (followsFound) {
      readsFoundBound.insert(x.value);
    } else if (!ctx_.meter_refusal() && !development_check_running()) {
      // a development check's work is made and charged again outside it, as in a build without the check
      if (!names.passing) {
        keptHere().emplace(x.value, out);
      } else if (visit != nullptr) {
        visit->emplace(x.value, out);
      }
    }
    co_return out;
  });
  if (value && ctx_.meter_refusal()) {
    return std::unexpected(*ctx_.meter_refusal());
  }
  return value;
}

std::expected<XId, Error> ExactExprs::with_consts(XId c, const Names &names) {
  Denoter denoter(*this, names);
  std::unordered_map<std::uint32_t, XId> done;
  using Frame = TraversalFrame<XId, std::expected<XId, Error>>;
  return Frame::run(c, [&](XId x) -> Frame {
    if (closed(x)) {
      co_return x;
    }
    if (const auto found = done.find(x.value); found != done.end()) {
      co_return found->second;
    }
    const Node &n = nodes_[x.value];
    XId out = x; // a size, a found value and a scalar reading a parameter stay
    if (n.op == XOp::scalar && fixed_formula(ExprId(n.leaf))) {
      MARBLE_CO_TRY(v, (denoter.scalar(ExprId(n.leaf), {})));
      out = v;
    } else if (!n.args.empty()) {
      std::vector<XId> args;
      bool changed = false;
      for (const XId a : n.args) {
        MARBLE_CO_TRY(v, (co_await a));
        changed = changed || v != a;
        args.push_back(v);
      }
      if (changed) {
        auto result = rebuilt(n, args, x);
        if (!result) {
          co_return std::unexpected(std::move(result).error());
        }
        out = *std::move(result);
      }
    }
    done.emplace(x.value, out);
    co_return out;
  });
}

std::expected<Growth, Error> ExactExprs::growth_at_consts(XId c, const Names *names,
                                                          const std::set<std::string, std::less<>> &logParams) {
  const std::expected<XId, Error> fixed = names == nullptr ? std::expected<XId, Error>(c) : with_consts(c, *names);
  if (!fixed && implementation_fault(fixed.error().code)) {
    return std::unexpected(fixed.error()); // a fault is the caller's to report; a refusal reads c by its form
  }
  return growth(fixed ? *fixed : c, logParams);
}

std::expected<XId, Error> ExactExprs::rebuilt(const Node &n, std::span<const XId> args, XId self, Powers powers) {
  switch (n.op) {
  case XOp::add: // a shared sum stays one (its operands changed, not its shape: no flattening of the transform)
    return shared_sum(self) ? make(Node{.op = XOp::add, .args = {args.begin(), args.end()}, .leaf = kSharedSum})
                            : add(args);
  case XOp::mul:
    return mul(args);
  case XOp::max:
    return max(args);
  case XOp::quotient:
    return quotient(args[0], args[1]);
  case XOp::pow:
    return powers == Powers::open ? pow_open(args[0], args[1]) : pow(args[0], args[1]);
  case XOp::abs:
    return abs(args[0]);
  case XOp::sqrt:
    return sqrt(args[0]);
  case XOp::acos:
    return acos(args[0]);
  case XOp::atan:
    return atan(args[0]);
  case XOp::cos:
    return cos(args[0]);
  case XOp::sin:
    return sin(args[0]);
  case XOp::exp:
    return exp(args[0]);
  case XOp::log:
    return log(args[0]);
  case XOp::conj:
    return conj(args[0]);
  case XOp::arg:
    return arg(args[0]);
  case XOp::width:
    return width(args[0]);
  case XOp::tz:
    return tz(args[0]);
  case XOp::mod:
    return mod(args[0], args[1]);
  case XOp::popcount:
    return popcount(args[0]);
  case XOp::tcount:
    return tcount(args[0]);
  case XOp::rcount:
    return rcount(args[0]);
  case XOp::positive:
    return positive(args[0]);
  case XOp::call:
    return call(n.leaf, args);
  case XOp::number:
  case XOp::pi:
  case XOp::root:
  case XOp::size:
  case XOp::scalar:
  case XOp::found:
  case XOp::algebraic:
    return self;
  }
  return self;
}

std::expected<Rational, Error> ExactExprs::rational_at(XId c, const Names &names, Powers powers) {
  MARBLE_TRY(v, at(c, names, powers));
  std::optional<Rational> r = rational(v);
  if (r.has_value()) {
    return *std::move(r);
  }
  // made after the meter in force refused, a value's open form is that refusal's (a power whose reading it stopped,
  // a host function's call it stopped): the refusal is the limit, with the setting that raises it
  if (const std::optional<Error> &refusal = ctx_.meter_refusal()) {
    return std::unexpected(*refusal);
  }
  if (const auto limit = open_power_limit(v, powers)) {
    return over_resource("compile.open-power", knobName(Knob::number_bits), std::nullopt, ctx_.budget().number_bits,
                         "a count is a power past the bits budget, kept as an expression", std::nullopt, limit);
  }
  return internal_error("a value at the point that has no number");
}

std::expected<Integer, Error> ExactExprs::count(XId c, const Names &names, Powers powers) {
  MARBLE_TRY(r, rational_at(c, names, powers));
  if (!r.is_integer()) {
    return internal_error("a count that is not an integer at the point");
  }
  return r.numerator();
}

} // namespace marble::math
