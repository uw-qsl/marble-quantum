// The positions of a comprehension's entry and its window (AnchoredEntry.h): a position is an anchor, the window is the
// distinct anchors among the bits the entry reads and flips, and its matrix is the entry on every assignment of them.

#include "Construct/AnchoredDistinct.h"
#include "Construct/AnchoredEntry.h"
#include "Construct/AnchoredWindow.h"
#include "Construct/BitFactors.h"
#include "marble/Support/Check.h"
#include "marble/math/Rewrite.h"
#include "marble/math/TraversalFrame.h"

namespace marble::construct {

// The bits of a literal c in c << p that are read: those of a positive 64-bit integer (the window they name must still
// fit, windowFits).
constexpr unsigned kMostFlippedBits = 63;

using math::ExprId;
using math::Formula;
using math::FormulaOp;
using math::XId;

// The position index of a formula, a new one when its anchor is not among them.
mlir::FailureOr<std::optional<std::size_t>> EntryReader::position(ExprId p) {
  MARBLE_CHECK(a, readAnchor(cx_, comp_, env_, p, scope_, width_));
  if (!a->has_value()) {
    return std::optional<std::size_t>();
  }
  const auto found = std::ranges::find(anchors_, **a);
  if (found != anchors_.end()) {
    return std::optional(static_cast<std::size_t>(found - anchors_.begin()));
  }
  anchors_.push_back(**a);
  return std::optional(anchors_.size() - 1);
}

// The position index of `where` + k.
mlir::FailureOr<std::optional<std::size_t>> EntryReader::positionAt(ExprId where, unsigned k) {
  if (k == 0) {
    return position(where);
  }
  const std::optional<ExprId> offset = cx_.build.integer(k);
  const std::optional<ExprId> at = offset ? cx_.build.sum({where, *offset}) : std::optional<ExprId>();
  if (!at) {
    return mlir::failure();
  }
  return position(*at);
}

mlir::FailureOr<std::optional<std::size_t>> EntryReader::bitPosition(ExprId e) {
  mlir::FailureOr<std::optional<ExprId>> at = bitOf(cx_, e, comp_.col);
  if (mlir::failed(at) || !at->has_value()) {
    return mlir::failed(at) ? mlir::FailureOr<std::optional<std::size_t>>() : std::optional<std::size_t>();
  }
  return position(**at);
}

// parity(j & ((1 << p) − 1)): the parity of the qubits below p, an earlier-qubit sign's exponent.
mlir::FailureOr<std::optional<std::size_t>> EntryReader::prefix(ExprId e) {
  const Formula &f = math::node(formulas(), e);
  if (f.op != FormulaOp::parity || f.args.size() != 1) {
    return std::optional<std::size_t>();
  }
  const Formula &a = math::node(formulas(), f.args.front());
  if (a.op != FormulaOp::bit_and || a.args.size() != 2) {
    return std::optional<std::size_t>();
  }
  for (std::size_t k = 0; k < 2; ++k) {
    if (!math::is_free_variable(formulas(), a.args[k], comp_.col)) {
      continue;
    }
    // (1 << p) − 1, as a sum or a difference
    const Formula &m = math::node(formulas(), a.args[1 - k]);
    if (m.args.size() != 2) {
      return std::optional<std::size_t>();
    }
    const bool difference = m.op == FormulaOp::sub && math::node(formulas(), m.args[1]).op == FormulaOp::integer &&
                            math::node(formulas(), m.args[1]).number == math::Rational(1);
    const bool sum = m.op == FormulaOp::add && math::node(formulas(), m.args[1]).op == FormulaOp::integer &&
                     math::node(formulas(), m.args[1]).number == math::Rational(-1);
    const Formula &shift = math::node(formulas(), m.args[0]);
    if (!(difference || sum) || shift.op != FormulaOp::shl || shift.args.size() != 2 ||
        math::node(formulas(), shift.args[0]).op != FormulaOp::integer ||
        math::node(formulas(), shift.args[0]).number != math::Rational(1)) {
      return std::optional<std::size_t>();
    }
    return position(shift.args[1]);
  }
  return std::optional<std::size_t>();
}

mlir::FailureOr<bool> EntryReader::literalFlips(ExprId e, std::vector<std::size_t> &into) {
  const Formula &f = math::node(formulas(), e);
  const bool shifted = f.op == FormulaOp::shl && f.args.size() == 2;
  const Formula &literal = shifted ? math::node(formulas(), f.args[0]) : f;
  // a positive literal of at most kMostFlippedBits bits, whose 1 bits are the flips
  const std::optional<std::uint64_t> pattern =
      literal.op == FormulaOp::integer && literal.number.is_integer()
          ? literal.number.numerator().as_natural_at_most((std::uint64_t{1} << kMostFlippedBits) - 1)
          : std::nullopt;
  if ((!shifted && f.op != FormulaOp::integer) || literal.op != FormulaOp::integer || !literal.number.is_integer() ||
      literal.number.sign() <= 0 ||
      !cx_.permits(pattern.has_value(), "anchored flips", select::UnfinishedReason::numberLimit)) {
    return false;
  }
  std::optional<ExprId> where = shifted ? std::optional(f.args[1]) : cx_.build.integer(0);
  if (!where) {
    return mlir::failure();
  }
  for (unsigned bit = 0; bit < kMostFlippedBits; ++bit) {
    if (((*pattern >> bit) & 1U) == 0) {
      continue;
    }
    MARBLE_CHECK(p, positionAt(*where, bit));
    if (!p->has_value()) {
      return false;
    }
    into.push_back(**p);
  }
  return true;
}

mlir::FailureOr<bool> EntryReader::apart(const std::vector<std::size_t> &at) {
  // the scope's indices as a group of their extents by slot, with no weight (distinctAnchors reads only these)
  FamilyGroup g;
  for (const IndexSlot &s : scope_.slots) {
    if (g.extents.size() <= s.id) {
      g.extents.resize(s.id + 1, s.extent);
    }
    g.extents[s.id] = s.extent;
  }
  for (std::size_t a = 0; a < at.size(); ++a) {
    for (std::size_t b = a + 1; b < at.size(); ++b) {
      if (at[a] == at[b]) {
        return false;
      }
      mlir::FailureOr<bool> distinct = distinctAnchors(cx_, comp_, env_, g, anchors_[at[a]], anchors_[at[b]]);
      if (mlir::failed(distinct) || !*distinct) {
        return distinct;
      }
    }
  }
  return true;
}

// j xor 1<<p xor 1<<q …, or j: the positions flipped an odd number of times, j itself read an odd number of times (j
// xor j is 0: [i = j xor j xor 1<<p] pins i to 1<<p, no operator on j's bits). A sum of such literals, 1<<p + 1<<q, is
// their exclusive-or where its positions are apart at every index.
mlir::FailureOr<std::optional<std::vector<bool>>> EntryReader::mask(ExprId e) {
  std::vector<std::size_t> flips;
  bool column = false; // the parity of j's occurrences
  // sums and exclusive-ors nested at any depth, read left to right on the shared frames
  using Frame = TraversalFrame<ExprId, mlir::FailureOr<bool>>;
  const auto summed = [&](ExprId root, std::vector<std::size_t> &into) -> mlir::FailureOr<bool> {
    return Frame::run(root, [&](ExprId t) -> Frame {
      const Formula &f = math::node(formulas(), t);
      if (f.op != FormulaOp::add) {
        co_return literalFlips(t, into);
      }
      for (const ExprId a : f.args) {
        mlir::FailureOr<bool> read = co_await a;
        if (mlir::failed(read) || !*read) {
          co_return read;
        }
      }
      co_return true;
    });
  };
  const auto leaves = [&](ExprId t) -> Frame {
    const Formula &f = math::node(formulas(), t);
    if (f.op == FormulaOp::bit_xor && f.args.size() == 2) {
      mlir::FailureOr<bool> a = co_await f.args[0];
      if (mlir::failed(a) || !*a) {
        co_return a;
      }
      co_return co_await f.args[1];
    }
    if (math::is_free_variable(formulas(), t, comp_.col)) {
      column = !column;
      co_return true;
    }
    if (f.op != FormulaOp::add) {
      co_return literalFlips(t, flips); // c << p flips the bits of c at p, p + 1, …: a literal c of a few bits
    }
    std::vector<std::size_t> bits;
    mlir::FailureOr<bool> read = summed(t, bits);
    if (mlir::failed(read) || !*read) {
      co_return read;
    }
    mlir::FailureOr<bool> distinct = apart(bits);
    if (mlir::failed(distinct) || !*distinct) {
      co_return distinct;
    }
    flips.insert(flips.end(), bits.begin(), bits.end());
    co_return true;
  };
  MARBLE_CHECK(ok, Frame::run(e, leaves));
  if (!*ok || !column) {
    return std::optional<std::vector<bool>>();
  }
  std::vector<bool> out(anchors_.size(), false);
  for (const std::size_t p : flips) {
    out[p] = !out[p];
  }
  return std::optional(std::move(out));
}

// The window's matrix: the terms on every assignment of its bits.
mlir::FailureOr<std::optional<Factor>> EntryReader::window(const EntryTerms &all) {
  const std::size_t c = anchors_.size();
  if (!windowFits(c, cx_) || all.empty()) {
    return std::optional<Factor>();
  }
  const std::uint64_t size = std::uint64_t{1} << c;
  if (all.size() == 1 && c == 1 && all[0].prefixes.size() == 1 && all[0].conds.empty() && all[0].signs.empty() &&
      all[0].pin && !std::ranges::any_of(*all[0].pin, std::identity{})) {
    // the earlier-qubit sign below an anchor alone: one term, no bits, no flips
    return std::optional<Factor>(Tail{.anchor = anchors_[all[0].prefixes[0]], .coef = all[0].coef});
  }
  Local local{
      .anchors = anchors_, .core = std::vector(size, std::vector(size, number(0))), .earlierQubitSign = std::nullopt};
  if (std::ranges::any_of(all, [](const EntryTerm &t) { return !t.prefixes.empty(); })) {
    // An earlier-qubit sign and a gate in one entry: every term must carry the same single sign; an entry that mixes
    // terms with and without a sign has no single sign.
    if (all[0].prefixes.size() != 1) {
      return std::optional<Factor>();
    }
    const std::size_t at = all[0].prefixes.front();
    if (std::ranges::any_of(all,
                            [&](const EntryTerm &t) { return t.prefixes.size() != 1 || t.prefixes.front() != at; })) {
      return std::optional<Factor>();
    }
    local.earlierQubitSign = anchors_[at];
  }
  for (const EntryTerm &t : all) {
    if (!t.pin && !t.digit) {
      return std::optional<Factor>(); // no [i = …]: not an operator on bits
    }
    std::uint64_t flip = 0;
    for (std::size_t m = 0; t.pin && m < t.pin->size(); ++m) {
      flip |= (*t.pin)[m] ? std::uint64_t{1} << m : 0;
    }
    for (std::uint64_t a = 0; a < size; ++a) {
      const auto bit = [&](std::size_t p) { return ((a >> p) & 1U) != 0; };
      if (!std::ranges::all_of(t.conds, [&](const auto &cond) { return bit(cond.first) == cond.second; })) {
        continue;
      }
      XId value = t.coef;
      for (const std::size_t p : t.signs) {
        value = bit(p) ? x_.neg(value) : value;
      }
      std::uint64_t image = a ^ flip;
      if (t.digit) { // the digit's bits replaced by the map's image of their value
        std::uint64_t v = 0;
        for (std::size_t m = 0; m < t.digit->bits.size(); ++m) {
          v |= (bit(t.digit->bits[m]) ? std::uint64_t{1} : 0) << m;
          image &= ~(std::uint64_t{1} << t.digit->bits[m]);
        }
        for (std::size_t m = 0; m < t.digit->bits.size(); ++m) {
          image |= ((std::uint64_t{t.digit->image[v]} >> m) & 1U) << t.digit->bits[m];
        }
      }
      local.core[image][a] = x_.add(local.core[image][a], value);
    }
  }
  return std::optional<Factor>(std::move(local));
}

} // namespace marble::construct
