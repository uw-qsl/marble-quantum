// A product's bounds on an index decide its brackets and the summands of its sum factors, in each product a rule's
// right side writes (Writing.cpp; a formula written only to be read, as a rule's condition reads `before * sum *
// after`, is kept as matched, Written::asMatched): in [j < 1] · (3·[j < 2] + 4·[2 <= j]) the bound j < 1 makes [j < 2]
// always 1 and [2 <= j] always 0, so the sum is 3 and the product 3·[j < 1]; in [j < N − 1] · [j < N − 2] the first
// bracket is implied by the second and left out. A summand one of whose brackets the product's bounds contradict is
// dropped; a sum left with one summand becomes that summand, its brackets the product's bounds imply left out. A pin [x
// = y] of two indices makes a bound on one a bound on the other. Each bracket is compared with the tightest bound of
// its side found so far, so the work is linear in the product's size; what is not proved is kept as written. Literal or
// symbolic endpoints alike, so that a product's partial products written by a rule (scale split's pieces) read as one
// interval and the sums still open there: k partitions of one index make about 2k such pieces, not k².

#include "Normalize/Declarations/Matching.h"
#include "marble/Support/Check.h"
#include "marble/math/Affine.h"
#include "marble/math/Canonical.h"
#include "marble/math/Decide.h"
#include "marble/math/Rewrite.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"

namespace marble::normalize::declaration {
namespace {

using math::ExprId;
using math::FormulaOp;

// [x < e] or [x <= e − 1] reads `x < end`; [e <= x] or [e − 1 < x] reads `end <= x`: an index x (a variable or one of
// its components) and an endpoint that reads no index (a literal, or the parameters'). `end` is the half-open endpoint.
struct IndexBound {
  ExprId index;
  math::PolyId end;
  bool upper;
};

bool isIndex(const math::Formulas &formulas, ExprId e) {
  const auto op = math::node(formulas, e).op;
  return op == FormulaOp::variable || op == FormulaOp::project;
}

bool isEndpoint(const math::Formulas &formulas, ExprId e) {
  return math::sort(formulas, e) == math::Sort::index && math::free_bound(formulas, e) == 0 &&
         math::free_variables(formulas, e).empty();
}

mlir::FailureOr<std::optional<IndexBound>> indexBound(Queries &queries, ExprId factor) {
  auto &formulas = queries.formulas();
  const auto &bracket = math::node(formulas, factor);
  if (bracket.op != FormulaOp::lt && bracket.op != FormulaOp::le) {
    return std::optional<IndexBound>{};
  }
  const ExprId left = bracket.args.front();
  const ExprId right = bracket.args.back();
  const bool upper = isIndex(formulas, left) && isEndpoint(formulas, right);
  if (!upper && !(isIndex(formulas, right) && isEndpoint(formulas, left))) {
    return std::optional<IndexBound>{};
  }
  auto &context = queries.context();
  MARBLE_CHECK(end, queries.answered(math::canonical(context, formulas, upper ? right : left)));
  // x <= e is x < e + 1, and e < x is e + 1 <= x
  if ((upper && bracket.op == FormulaOp::le) || (!upper && bracket.op == FormulaOp::lt)) {
    MARBLE_CHECK(next, queries.answered(context.add(*end, context.constant(math::Rational(1)))));
    end = *next;
  }
  return std::optional(IndexBound{.index = upper ? left : right, .end = *end, .upper = upper});
}

// The indices a pin [x = y] makes one, each mapped to the first of its class.
class SameIndex {
public:
  void join(ExprId a, ExprId b) {
    const auto ra = of(a);
    const auto rb = of(b);
    if (ra != rb) {
      parent_[rb.value()] = ra.value();
    }
  }
  [[nodiscard]] ExprId of(ExprId e) const {
    std::uint32_t at = e.value();
    for (auto found = parent_.find(at); found != parent_.end(); found = parent_.find(at)) {
      at = found->second;
    }
    return ExprId(at);
  }

private:
  llvm::DenseMap<std::uint32_t, std::uint32_t> parent_;
};

// The tightest bound of each side found so far, by index.
struct Tightest {
  std::optional<math::PolyId> upper;
  std::optional<math::PolyId> lower;
};

} // namespace

mlir::FailureOr<math::ExprId> narrowSumsByBounds(Build &build, math::ExprId value) {
  auto &queries = build.queries();
  const auto &formulas = queries.formulas();
  auto &context = queries.context();
  const auto &node = math::node(formulas, value);
  const auto isSum = [&](ExprId e) {
    const auto op = math::node(formulas, e).op;
    return op == FormulaOp::add || op == FormulaOp::sub;
  };
  const auto isBracket = [&](ExprId e) {
    const auto op = math::node(formulas, e).op;
    return op == FormulaOp::lt || op == FormulaOp::le;
  };
  if (node.op != FormulaOp::mul || (llvm::none_of(node.args, isSum) && llvm::count_if(node.args, isBracket) < 2)) {
    return value;
  }
  // a ≤ b, proved: the affine fast path, then the decider
  const auto atMost = [&](math::PolyId a, math::PolyId b) -> mlir::FailureOr<bool> {
    if (a == b) {
      return true;
    }
    MARBLE_CHECK(affine, queries.answered(math::affine_difference_nonnegative(context, b, a, 0)));
    if (*affine) {
      return **affine;
    }
    MARBLE_CHECK(gap, queries.answered(context.sub(b, a)));
    MARBLE_CHECK(proof, queries.answered(math::nonneg(context, *gap)));
    return *proof == math::Tri::true_;
  };
  SameIndex same;
  for (const ExprId factor : node.args) {
    const auto &pin = math::node(formulas, factor);
    if (pin.op == FormulaOp::eq && pin.args.size() == 2 && isIndex(formulas, pin.args.front()) &&
        isIndex(formulas, pin.args.back())) {
      same.join(pin.args.front(), pin.args.back());
    }
  }
  llvm::DenseMap<std::uint32_t, Tightest> bounds;
  llvm::DenseMap<std::uint32_t, IndexBound> boundOf; // the product's own bracket factors, by factor
  llvm::DenseMap<std::uint32_t, Tightest> ownBounds; // their tightest by the index itself, no pin read
  for (const ExprId factor : node.args) {
    MARBLE_CHECK(bound, indexBound(queries, factor));
    if (!*bound) {
      continue;
    }
    boundOf.try_emplace(factor.value(), **bound);
    // the tightest on the index itself, for the product's own brackets: a pin decides summands, never which of the
    // product's own brackets stays (a bound on i and one on j are two factors a rule may part)
    auto &own = ownBounds[(*bound)->index.value()];
    auto &ownSide = (*bound)->upper ? own.upper : own.lower;
    if (!ownSide) {
      ownSide = (*bound)->end;
    } else {
      MARBLE_CHECK(tighter, (*bound)->upper ? atMost((*bound)->end, *ownSide) : atMost(*ownSide, (*bound)->end));
      if (*tighter) {
        ownSide = (*bound)->end;
      }
    }
    auto &kept = bounds[same.of((*bound)->index).value()];
    auto &side = (*bound)->upper ? kept.upper : kept.lower;
    if (!side) {
      side = (*bound)->end;
      continue;
    }
    // x < a and x < b: the smaller; a <= x and b <= x: the larger
    MARBLE_CHECK(tighter, (*bound)->upper ? atMost((*bound)->end, *side) : atMost(*side, (*bound)->end));
    if (*tighter) {
      side = (*bound)->end;
    }
  }
  if (boundOf.empty()) {
    return value;
  }
  // What the product's bounds say of a bracket of a summand: always 1 (implied), always 0 (contradicted), or neither.
  enum class Holds : std::uint8_t { always, never, maybe };
  const auto holds = [&](const IndexBound &b) -> mlir::FailureOr<Holds> {
    const auto found = bounds.find(same.of(b.index).value());
    if (found == bounds.end()) {
      return Holds::maybe;
    }
    const Tightest &kept = found->second;
    if (b.upper) { // x < e: implied by x < u with u <= e; contradicted by l <= x with e <= l
      if (kept.upper) {
        MARBLE_CHECK(implied, atMost(*kept.upper, b.end));
        if (*implied) {
          return Holds::always;
        }
      }
      if (kept.lower) {
        MARBLE_CHECK(empty, atMost(b.end, *kept.lower));
        if (*empty) {
          return Holds::never;
        }
      }
      return Holds::maybe;
    }
    if (kept.lower) { // e <= x: implied by l <= x with e <= l; contradicted by x < u with u <= e
      MARBLE_CHECK(implied, atMost(b.end, *kept.lower));
      if (*implied) {
        return Holds::always;
      }
    }
    if (kept.upper) {
      MARBLE_CHECK(empty, atMost(*kept.upper, b.end));
      if (*empty) {
        return Holds::never;
      }
    }
    return Holds::maybe;
  };
  const auto factorsOf = [&](ExprId summand) {
    const auto &n = math::node(formulas, summand);
    return n.op == FormulaOp::mul ? llvm::SmallVector<ExprId>(n.args.begin(), n.args.end())
                                  : llvm::SmallVector<ExprId>{summand};
  };
  llvm::SmallVector<ExprId> written;
  bool changed = false;
  // of the product's own brackets, one per side and index: the tightest; a looser one the tightest implies is left out
  llvm::DenseSet<std::uint64_t> tightestWritten; // index and side: (index << 1) | upper
  for (const ExprId factor : node.args) {
    if (const auto found = boundOf.find(factor.value()); found != boundOf.end()) {
      const IndexBound &own = found->second;
      const Tightest &kept = ownBounds.at(own.index.value());
      const math::PolyId tightest = own.upper ? *kept.upper : *kept.lower;
      bool implied = false;
      if (own.end != tightest) {
        MARBLE_CHECK(looser, own.upper ? atMost(tightest, own.end) : atMost(own.end, tightest));
        implied = *looser;
      } else {
        // the tightest written twice ([j < N - 1] and [j <= N - 2]): the first kept
        implied = !tightestWritten.insert((std::uint64_t{own.index.value()} << 1U) | (own.upper ? 1U : 0U)).second;
      }
      if (implied) {
        changed = true;
        continue;
      }
    }
    if (!isSum(factor)) {
      written.push_back(factor);
      continue;
    }
    const auto &sum = math::node(formulas, factor);
    // each summand kept: its place, its factors less the brackets the bounds imply, and whether it is subtracted
    struct Kept {
      std::size_t place;
      llvm::SmallVector<ExprId> factors;
      bool negated;
    };
    llvm::SmallVector<Kept> kept;
    for (std::size_t i = 0; i < sum.args.size(); ++i) {
      Kept summand{.place = i, .factors = {}, .negated = sum.op == FormulaOp::sub && i == 1};
      bool dropped = false;
      for (const ExprId part : factorsOf(sum.args[i])) {
        MARBLE_CHECK(bound, indexBound(queries, part));
        if (*bound) {
          MARBLE_CHECK(says, holds(**bound));
          if (*says == Holds::never) {
            dropped = true;
            break;
          }
          if (*says == Holds::always) {
            continue;
          }
        }
        summand.factors.push_back(part);
      }
      if (!dropped) {
        kept.push_back(std::move(summand));
      }
    }
    if (kept.size() == sum.args.size()) {
      written.push_back(factor); // every summand may hold: the sum as written
      continue;
    }
    changed = true;
    if (kept.empty()) {
      return build.integer(math::Integer(0));
    }
    if (kept.size() == 1) { // the one summand that holds, in the product
      if (kept.front().negated) {
        MARBLE_CHECK(minusOne, build.integer(math::Integer(-1)));
        written.push_back(*minusOne);
      }
      llvm::append_range(written, kept.front().factors);
      continue;
    }
    llvm::SmallVector<ExprId> summands; // the summands that may hold, as written (a sum: two left of two kept it)
    for (const Kept &summand : kept) {
      summands.push_back(sum.args[summand.place]);
    }
    MARBLE_CHECK(narrowed, build.sum(summands));
    written.push_back(*narrowed);
  }
  if (!changed) {
    return value;
  }
  return build.product(written);
}

} // namespace marble::normalize::declaration
