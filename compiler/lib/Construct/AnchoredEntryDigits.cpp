// Reads a digit map in a comprehension's entry (AnchoredEntry.h, EntryReader::digitMap): j − D·B + E(D)·B replaces the
// digit D of j at a position by E(D), an operator on those bits alone when E is a permutation of their values.

#include "Construct/AnchoredEntry.h"
#include "Construct/AnchoredWindow.h"
#include "marble/Support/Check.h"
#include "marble/math/Rewrite.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

namespace marble::construct {

using math::ExprId;
using math::Formula;
using math::FormulaOp;

namespace {

// e's summands with their signs, through sums, differences and negations.
void signedTerms(const math::Formulas &fs, ExprId e, bool negative, std::vector<std::pair<bool, ExprId>> &out) {
  llvm::SmallVector<std::pair<ExprId, bool>, 8> waiting{{e, negative}}; // the leftmost on top: in order, at any depth
  while (!waiting.empty()) {
    const auto [next, minus] = waiting.pop_back_val();
    const Formula &f = math::node(fs, next);
    if (f.op == FormulaOp::add) {
      for (const ExprId a : llvm::reverse(f.args)) {
        waiting.emplace_back(a, minus);
      }
    } else if (f.op == FormulaOp::sub && f.args.size() == 2) {
      waiting.emplace_back(f.args[1], !minus);
      waiting.emplace_back(f.args[0], minus);
    } else if (f.op == FormulaOp::neg && f.args.size() == 1) {
      waiting.emplace_back(f.args[0], !minus);
    } else {
      out.emplace_back(minus, next);
    }
  }
}

// The base 2 logarithm of a literal that is a power of 2 (at least 1), else none.
std::optional<unsigned> log2Literal(const math::Formulas &fs, ExprId e) {
  const Formula &f = math::node(fs, e);
  if (f.op != FormulaOp::integer || !f.number.is_integer() || f.number.sign() <= 0) {
    return std::nullopt;
  }
  const math::Integer &v = f.number.numerator();
  return v == math::power2(math::trailing_zeros(v)) ? std::optional(static_cast<unsigned>(math::trailing_zeros(v)))
                                                    : std::nullopt;
}

} // namespace

mlir::FailureOr<std::optional<DigitMap>> EntryReader::digitMap(ExprId e) {
  const auto decline = []() -> mlir::FailureOr<std::optional<DigitMap>> { return std::optional<DigitMap>(); };
  const math::Formulas &fs = formulas();
  std::vector<std::pair<bool, ExprId>> terms;
  signedTerms(fs, e, false, terms);
  if (terms.size() != 3) {
    return decline();
  }
  // j, − D·B, + E·B
  std::optional<ExprId> removed;
  std::optional<ExprId> added;
  std::size_t columns = 0;
  for (const auto &[negative, t] : terms) {
    if (!negative && math::is_free_variable(fs, t, comp_.col)) {
      ++columns;
    } else if (negative && !removed) {
      removed = t;
    } else if (!negative && !added) {
      added = t;
    }
  }
  if (columns != 1 || !removed || !added || math::node(fs, *removed).op != FormulaOp::mul ||
      math::node(fs, *added).op != FormulaOp::mul || math::node(fs, *removed).args.size() != 2 ||
      math::node(fs, *added).args.size() != 2) {
    return decline();
  }
  // D = (j div B) mod M among the removed term's two factors, B the other
  for (const std::size_t d : {std::size_t{0}, std::size_t{1}}) {
    const ExprId digit = math::node(fs, *removed).args[d];
    const ExprId scale = math::node(fs, *removed).args[1 - d];
    const Formula &mod = math::node(fs, digit);
    if (mod.op != FormulaOp::mod || mod.args.size() != 2) {
      continue;
    }
    const Formula &quotient = math::node(fs, mod.args[0]);
    const std::optional<unsigned> bits = log2Literal(fs, mod.args[1]);
    if (quotient.op != FormulaOp::div || quotient.args.size() != 2 ||
        !math::is_free_variable(fs, quotient.args[0], comp_.col) || quotient.args[1] != scale || !bits || *bits == 0) {
      continue;
    }
    // the added term E·B, E the factor that is not B
    const Formula &sum = math::node(fs, *added);
    const std::size_t other = sum.args[0] == scale ? 1 : (sum.args[1] == scale ? 0 : 2);
    if (other == 2) {
      return decline();
    }
    const ExprId image = sum.args[other];
    // B reads no row or column variable, and is c^e (c = 2^s, the position s·e) or 1 << e (the position e)
    for (const std::string &name : math::free_variables(fs, scale)) {
      if (name == comp_.col || name == comp_.row) {
        return decline();
      }
    }
    const Formula &b = math::node(fs, scale);
    std::optional<ExprId> where;
    const std::optional<unsigned> root =
        b.op == FormulaOp::pow && b.args.size() == 2 ? log2Literal(fs, b.args[0]) : std::nullopt;
    if (root && *root > 0) {
      const unsigned s = *root;
      std::optional<ExprId> by = cx_.build.integer(s);
      where = s == 1 ? std::optional(b.args[1]) : (by ? cx_.build.product({*by, b.args[1]}) : std::optional<ExprId>());
    } else if (b.op == FormulaOp::shl && b.args.size() == 2 && log2Literal(fs, b.args[0]) == 0U) {
      where = b.args[1];
    } else if (const std::optional<unsigned> s = log2Literal(fs, scale)) {
      where = cx_.build.integer(*s);
    }
    if (!where || !windowFits(*bits, cx_)) {
      return decline();
    }
    // the image of each value of the digit: E with D put its value, a literal in [0, M), all of them distinct
    const std::uint64_t values = std::uint64_t{1} << *bits;
    DigitMap out;
    std::vector<bool> seen(values, false);
    for (std::uint64_t v = 0; v < values; ++v) {
      std::optional<ExprId> value = cx_.build.integer(static_cast<std::int64_t>(v));
      if (!value) {
        return mlir::failure();
      }
      const std::pair<ExprId, ExprId> put{digit, *value};
      std::optional<ExprId> replaced = cx_.queries.answered(math::replace(cx_.queries.formulas(), image, {&put, 1}));
      std::optional<math::PolyId> poly =
          replaced ? cx_.queries.canonicalIn(comp_, env_, *replaced) : std::optional<math::PolyId>();
      if (!poly) {
        return mlir::failure();
      }
      const std::optional<math::Rational> w = cx_.queries.context().constant_value(*poly);
      const std::optional<std::uint64_t> literal =
          w && w->is_integer() ? w->numerator().as_natural_at_most(values - 1) : std::nullopt;
      if (!literal || seen[*literal]) {
        return decline(); // not a constant in [0, M), or not a permutation
      }
      seen[*literal] = true;
      out.image.push_back(static_cast<std::uint32_t>(*literal)); // M = 2^c, c < 32 (windowFits)
    }
    for (unsigned t = 0; t < *bits; ++t) {
      MARBLE_CHECK(p, positionAt(*where, t));
      if (!p->has_value()) {
        return decline();
      }
      out.bits.push_back(**p);
    }
    return std::optional(std::move(out));
  }
  return decline();
}

} // namespace marble::construct
