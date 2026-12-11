// Reading a comprehension's entry as a product over the register's bits (BitFactors.h): its factors one by one. A
// binder's body (a prod's, or a sum's in the exponent of s^(·), exp or phase(·, m), each of which takes a sum to a
// product: s^(a + b) = s^a·s^b for s ≠ 0) at the four bit pairs (BitAtoms.cpp), evaluated as the denotation reads
// them, the consts and tables by their values (a value that reads a parameter is its expression). The factors over
// every bit: [x = y] = Π_k [x_k = y_k], and (−1)^parity(e) = Π_k (−1)^(e_k) for e of x and y by & and xor, whose bit k
// is e(x_k, y_k).

#include "Construct/BitFactors.h"
#include "Construct/ComparisonParity.h"
#include "marble/Support/Check.h"
#include "marble/Support/InternalDiagnostic.h"
#include "llvm/ADT/DenseMap.h"

#include "marble/math/ExactEval.h"
#include "marble/math/Rewrite.h"
#include "marble/math/TraversalFrame.h"

namespace marble::construct {
namespace {

using math::ExprId;
using math::FormulaOp;
using math::XId;

class Reader {
public:
  Reader(MatchContext &cx, const normalize::Term &comp, const normalize::Env &env)
      : cx_(cx), comp_(comp), env_(env), fs_(cx.queries.formulas()), x_(cx.exact) {}

  mlir::FailureOr<std::optional<BitProduct>> read();

private:
  using Bodies = std::optional<std::array<ExprId, 4>>;

  // A binder's body at the four pairs (binderBits), its extent `bits`'s: nullopt where another binder's differs.
  mlir::FailureOr<Bodies> atBits(ExprId binder, std::optional<math::PolyId> &bits);
  // f with its body's brackets that read no k out of it, each appended to `factors`: Π_k c = c for c 0 or 1 where
  // every extent is at least 1 (decided); f itself where none is so.
  mlir::FailureOr<ExprId> lift(ExprId f, std::vector<ExprId> &factors);
  // A closed formula's value: the denotation's, its consts and tables given; its expression where it reads a parameter.
  mlir::FailureOr<XId> value(ExprId e);
  // The table of h(body) for h a formula node with the body in argument `at` (s^(·), exp, phase(·, m)).
  mlir::FailureOr<std::optional<BitTable>> image(const Bodies &bodies, math::Formula h, std::size_t at);
  // Bit k of e as a function of (x_k, y_k), for e of x and y by & and xor; nullopt for any other e.
  [[nodiscard]] std::optional<std::array<bool, 4>> bitwise(ExprId e) const;
  // bitwise's step on the shared frames: formulas nested at any depth.
  [[nodiscard]] Traversal<std::optional<std::array<bool, 4>>> bitwiseStep(ExprId e) const;
  [[nodiscard]] bool closed(ExprId e) const {
    return math::free_bound(fs_, e) == 0 && math::free_variables(fs_, e).empty();
  }
  void multiply(BitTable &into, const BitTable &by) {
    for (std::size_t i = 0; i < into.size(); ++i) {
      into[i] = x_.mul(into[i], by[i]);
    }
  }

  MatchContext &cx_;
  const normalize::Term &comp_;
  const normalize::Env &env_;
  math::Formulas &fs_;
  math::ExactExprs &x_;
};

mlir::FailureOr<XId> Reader::value(ExprId e) {
  math::Denoter denoter(x_, cx_.fixed);
  std::expected<XId, math::Error> v = denoter.scalar(e, {});
  if (v.has_value()) {
    return *v;
  }
  if (v.error().code == math::ErrorCode::misuse) { // a name with no value here: a parameter's
    return x_.scalar(e);
  }
  return reportInternalError(cx_.queries.terms().here(), "evaluating a product over bits", v.error(), {}, {},
                             "cannot evaluate a product over bits: ");
}

mlir::FailureOr<Reader::Bodies> Reader::atBits(ExprId binder, std::optional<math::PolyId> &bits) {
  mlir::FailureOr<std::optional<BinderBits>> read = binderBits(cx_, comp_, env_, binder);
  if (mlir::failed(read) || !read->has_value()) {
    return mlir::failed(read) ? mlir::FailureOr<Bodies>(mlir::failure()) : Bodies();
  }
  if (bits.has_value() && *bits != (*read)->bits) {
    return Bodies(); // binders over different bits
  }
  bits = (*read)->bits;
  return Bodies((*read)->bodies);
}

mlir::FailureOr<std::optional<BitTable>> Reader::image(const Bodies &bodies, math::Formula h, std::size_t at) {
  if (!bodies) {
    return std::optional<BitTable>();
  }
  BitTable out{};
  for (std::size_t i = 0; i < out.size(); ++i) {
    h.args[at] = (*bodies)[i];
    mlir::FailureOr<ExprId> f = cx_.build.formula(h);
    MARBLE_CHECK(v, mlir::failed(f) ? mlir::FailureOr<XId>(mlir::failure()) : value(*f));
    out[i] = *v;
  }
  return std::optional(out);
}

std::optional<std::array<bool, 4>> Reader::bitwise(ExprId e) const {
  return Traversal<std::optional<std::array<bool, 4>>>::run(marble::visit(&Reader::bitwiseStep, this, e));
}

Traversal<std::optional<std::array<bool, 4>>> Reader::bitwiseStep(ExprId e) const {
  for (std::size_t side = 0; side < 2; ++side) {
    if (math::is_free_variable(fs_, e, side == 0 ? comp_.row : comp_.col)) {
      std::array<bool, 4> out{};
      for (std::size_t i = 0; i < kBitPairs.size(); ++i) {
        out[i] = (side == 0 ? kBitPairs[i].first : kBitPairs[i].second) == 1;
      }
      co_return out;
    }
  }
  const math::Formula &node = math::node(fs_, e);
  if ((node.op != FormulaOp::bit_and && node.op != FormulaOp::bit_xor) || node.args.size() != 2) {
    co_return std::nullopt;
  }
  const std::optional<std::array<bool, 4>> l = (co_await marble::visit(&Reader::bitwiseStep, this, node.args[0]));
  const std::optional<std::array<bool, 4>> r = (co_await marble::visit(&Reader::bitwiseStep, this, node.args[1]));
  if (!l || !r) {
    co_return std::nullopt;
  }
  std::array<bool, 4> out{};
  for (std::size_t i = 0; i < out.size(); ++i) {
    out[i] = node.op == FormulaOp::bit_and ? (*l)[i] && (*r)[i] : (*l)[i] != (*r)[i];
  }
  co_return out;
}

mlir::FailureOr<ExprId> Reader::lift(ExprId f, std::vector<ExprId> &factors) {
  const math::Formula node = math::node(fs_, f);
  if (node.op != FormulaOp::prod || node.args.size() != 1) {
    return f;
  }
  const math::Formula &body = math::node(fs_, node.args.front());
  const std::vector<ExprId> parts = body.op == FormulaOp::mul ? body.args : std::vector{node.args.front()};
  const std::size_t before = factors.size();
  std::vector<ExprId> kept;
  for (const ExprId part : parts) {
    const bool out = math::free_bound(fs_, part) == 0 && math::is_bracket(math::node(fs_, part).op);
    (out ? factors : kept).push_back(part);
  }
  if (factors.size() == before) {
    return f;
  }
  math::Context &ctx = cx_.queries.context();
  for (const ExprId e : node.shape) { // every extent at least 1
    mlir::FailureOr<math::PolyId> extent = cx_.queries.canonicalIn(comp_, env_, e);
    mlir::FailureOr<math::PolyId> past = mlir::failed(extent)
                                             ? mlir::FailureOr<math::PolyId>(mlir::failure())
                                             : cx_.queries.answered(ctx.sub(*extent, ctx.constant(math::Rational(1))));
    MARBLE_CHECK(some, mlir::failed(past) ? mlir::FailureOr<bool>(mlir::failure())
                                          : cx_.queries.decidedNonnegative(comp_, env_, *past));
    if (!*some) {
      factors.resize(before);
      return f;
    }
  }
  mlir::FailureOr<ExprId> rest = cx_.build.product(kept);
  return mlir::failed(rest) ? mlir::FailureOr<ExprId>(mlir::failure())
                            : cx_.build.formula({.op = FormulaOp::prod, .args = {*rest}, .shape = node.shape});
}

mlir::FailureOr<std::optional<BitProduct>> Reader::read() {
  using Out = std::optional<BitProduct>;
  MARBLE_CHECK(factors, cx_.queries.factors(comp_, env_, comp_.formula));
  const XId one = x_.number(math::Rational(1));
  BitProduct out{.constants = {}, .binders = {one, one, one, one}, .every = {one, one, one, one}};
  for (std::size_t n = 0; n < factors->size(); ++n) { // a prod's brackets that read no k join the list
    MARBLE_CHECK(lifted, lift((*factors)[n], *factors));
    (*factors)[n] = *lifted;
  }
  llvm::DenseMap<std::uint32_t, std::size_t> byPosition;
  for (const ExprId f : *factors) {
    MARBLE_CHECK(axes, cx_.queries.reads(comp_, env_, f));
    if (axes->empty()) {
      if (!closed(f)) {
        return Out();
      }
      out.constants.push_back(f);
      continue;
    }
    const math::Formula node = math::node(fs_, f);
    const auto side = [&](std::size_t k, const std::string &v) { return math::is_free_variable(fs_, node.args[k], v); };
    if (node.op == FormulaOp::eq && node.args.size() == 2 &&
        ((side(0, comp_.row) && side(1, comp_.col)) || (side(0, comp_.col) && side(1, comp_.row)))) {
      multiply(out.every, {one, x_.number(math::Rational(0)), x_.number(math::Rational(0)), one}); // [x = y]
      continue;
    }
    out.readsBits = true;
    if (node.op == FormulaOp::prod) {
      mlir::FailureOr<Bodies> bodies = atBits(f, out.bits);
      if (mlir::failed(bodies) || !bodies->has_value()) {
        return mlir::failed(bodies) ? mlir::FailureOr<Out>(mlir::failure()) : Out();
      }
      BitTable table{};
      for (std::size_t i = 0; i < table.size(); ++i) {
        MARBLE_CHECK(v, value((**bodies)[i]));
        table[i] = *v;
      }
      multiply(out.binders, table);
      continue;
    }
    // h(Σ_k body) = Π_k h(body): s^(·) for s decided nonzero, exp, phase(·, m) for m closed; (−1)^parity(e)
    std::optional<std::size_t> at;
    if ((node.op == FormulaOp::exp && node.args.size() == 1) ||
        (node.op == FormulaOp::phase && node.args.size() == 2 && closed(node.args[1]))) {
      at = 0;
    } else if (node.op == FormulaOp::pow && node.args.size() == 2 && closed(node.args[0])) {
      MARBLE_CHECK(base, value(node.args[0]));
      const math::Formula &exponent = math::node(fs_, node.args[1]);
      if (exponent.op == FormulaOp::parity && exponent.args.size() == 1 &&
          x_.equals(*base, x_.number(math::Rational(-1))) == math::Truth::yes) {
        const std::optional<std::array<bool, 4>> bits = bitwise(exponent.args[0]);
        if (!bits) {
          return Out();
        }
        BitTable signs{};
        for (std::size_t i = 0; i < signs.size(); ++i) {
          signs[i] = x_.number(math::Rational((*bits)[i] ? -1 : 1));
        }
        multiply(out.every, signs);
        continue;
      }
      if (x_.is_zero(*base) != math::Truth::no) {
        return Out();
      }
      at = 1;
    }
    if (!at || math::node(fs_, node.args[*at]).op != FormulaOp::sum) {
      MARBLE_CHECK(parity, readSignedParity(cx_, comp_, env_, f));
      if (!*parity || (**parity).readings.empty() || !(**parity).readings.front().position) {
        return Out();
      }
      const auto &position = *(**parity).readings.front().position;
      bool rows = false;
      bool cols = false;
      for (const auto &part : (**parity).readings) {
        if (part.position != position || !part.axis.path.empty() ||
            (part.axis.name != comp_.row && part.axis.name != comp_.col)) {
          return Out();
        }
        rows ^= part.axis.name == comp_.row;
        cols ^= part.axis.name == comp_.col;
      }
      BitTable table{};
      for (const auto &[index, pair] : llvm::enumerate(kBitPairs)) {
        const bool odd = (rows && pair.first != 0) != (cols && pair.second != 0);
        table[index] = odd == (**parity).failsOnOdd ? x_.number(math::Rational(0)) : one;
      }
      MARBLE_CHECK(key, cx_.build.formula({.number = math::Rational(position)}));
      const auto [slot, added] = byPosition.try_emplace(key->value(), out.positioned.size());
      if (added) {
        out.positioned.push_back({.position = position, .table = table});
      } else {
        multiply(out.positioned[slot->second].table, table);
      }
      continue;
    }
    MARBLE_CHECK(bodies, atBits(node.args[*at], out.bits));
    mlir::FailureOr<std::optional<BitTable>> table = image(*bodies, node, *at);
    if (mlir::failed(table) || !table->has_value()) {
      return mlir::failed(table) ? mlir::FailureOr<Out>(mlir::failure()) : Out();
    }
    multiply(out.binders, **table);
  }
  return Out(std::move(out));
}

} // namespace

mlir::FailureOr<std::optional<BitProduct>> bitProductOf(MatchContext &cx, const normalize::Term &comp,
                                                        const normalize::Env &env) {
  return Reader(cx, comp, env).read();
}

} // namespace marble::construct
