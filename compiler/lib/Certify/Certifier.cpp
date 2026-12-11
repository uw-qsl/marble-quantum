// The σ₁ certificate's transfer rules (Certifier.h): a member's facts from its parts' classes, and a class's facts
// joined over its frontier.

#include "Certify/Certifier.h"
#include "Certify/Decided.h"
#include "Certify/PowersOfTwo.h"
#include "Certify/ProductState.h"
#include "marble/math/CompactScalar.h"

#include <algorithm>
#include <array>
#include <format>
#include <ranges>

#include "Construct/Coupled.h"
#include "Normalize/IntervalPartitions.h"
#include "marble/Transforms/Faults.h"
#include "marble/math/Decide.h"
#include "marble/math/IntervalPartitionValues.h"
#include "llvm/ADT/DenseSet.h"

namespace marble::certify {

using math::XId;
using select::Op;
using select::Realization;

namespace {

// The product of the parts' bounds (each at least 0, as best() gives them): their values multiplied, their rules
// joined, the later of their thresholds; none where a part has none.
std::optional<Bound> productOf(math::ExactExprs &x, const std::vector<std::optional<Bound>> &parts) {
  std::vector<XId> factors;
  Thresholds from;
  std::vector<Derivation> rules;
  for (const std::optional<Bound> &b : parts) {
    if (!b) {
      return std::nullopt;
    }
    factors.push_back(b->value);
    from = laterOf(std::move(from), b->from);
    rules.push_back(b->rule);
  }
  return Bound{
      .value = x.mul(factors), .rule = Derivation::around("", std::move(rules), " · "), .from = std::move(from)};
}

std::string leafName(const Realization &p) {
  const std::string name(p.leaf->construction->name());
  return p.leaf->detail.empty() ? name : std::format("{}⟨{}⟩", name, p.leaf->detail);
}

// A matrix with a weight on one side repeats that vector along the other side.
// Its singular value is the vector's Euclidean norm times the square root of the number of copies.
struct OneSidedNorm {
  XId exact;
  XId growthLower;
};

std::optional<OneSidedNorm> oneSidedNormOf(const select::Selector &selector, math::ExactExprs &exact,
                                           Failures &failures, saturate::ClassId result) {
  auto &queries = selector.queries();
  auto &context = queries.context();
  const auto &formulas = queries.formulas();
  const auto &graph = selector.graph();
  for (const auto node : graph.nodes(result)) {
    const auto &member = graph.node(node);
    if (member.kind != normalize::Kind::comp) {
      continue;
    }
    const auto &term = queries.terms().at(member.term);
    const auto &entry = math::node(formulas, term.formula);
    if (entry.op != math::FormulaOp::mul || term.type.getRows().getSizes().size() != 1 ||
        term.type.getCols().getSizes().size() != 1) {
      continue;
    }
    auto product = normalize::readIntervalPartitions(queries, term, member.scope, entry.args);
    if (mlir::failed(product) || !*product) {
      continue;
    }
    const auto &axis = (*product)->axis.name;
    const bool rows = axis == term.row;
    if (!rows && axis != term.col) {
      continue;
    }
    math::Rational minimum(1);
    for (const auto &partition : (*product)->partitions) {
      minimum *= std::min(math::abs(partition.below), math::abs(partition.at_or_above));
    }
    if (minimum.is_zero()) {
      continue; // keep the existing growth proofs where an interval's weight can vanish
    }
    const auto side = queries.extents(rows ? term.type.getRows() : term.type.getCols());
    const auto other = queries.extents(rows ? term.type.getCols() : term.type.getRows());
    if (mlir::failed(side) || mlir::failed(other)) {
      return std::nullopt;
    }
    math::order_interval_partitions(context, **product);
    const auto squared = failures.keep(math::interval_partition_squared_sum(exact, side->front(), **product));
    if (!squared) {
      return std::nullopt;
    }
    const auto copies = exact.size(other->front());
    const auto extent = exact.size(side->front());
    return OneSidedNorm{.exact = exact.sqrt(exact.mul(*squared, copies)),
                        .growthLower = exact.mul(exact.number(minimum), exact.sqrt(exact.mul(extent, copies)))};
  }
  return std::nullopt;
}

// A single-coordinate diagonal has singular values equal to the moduli of its entries.
std::optional<XId> diagonalNormOf(const select::Selector &selector, math::ExactExprs &exact, Failures &failures,
                                  saturate::ClassId result) {
  auto &queries = selector.queries();
  const auto &graph = selector.graph();
  const auto &formulas = queries.formulas();
  for (const auto node : graph.nodes(result)) {
    const auto &member = graph.node(node);
    if (member.kind != normalize::Kind::comp) {
      continue;
    }
    const auto &term = queries.terms().at(member.term);
    const auto &entry = math::node(formulas, term.formula);
    if (term.type.getRows().getSizes().size() != 1 || entry.op != math::FormulaOp::mul ||
        llvm::count_if(entry.args, [&](math::ExprId factor) {
          const auto op = math::node(formulas, factor).op;
          return op == math::FormulaOp::add || op == math::FormulaOp::sub;
        }) < 2) {
      continue;
    }
    const auto weight = queries.diagonalWeight(term, member.scope);
    if (mlir::failed(weight) || !*weight) {
      continue;
    }
    auto product = normalize::readIntervalPartitions(queries, term, member.scope, **weight, true);
    if (mlir::failed(product) || !*product) {
      continue;
    }
    const auto extents = queries.extents(term.type.getRows());
    if (mlir::failed(extents)) {
      continue;
    }
    math::order_interval_partitions(queries.context(), **product);
    const auto scaled = math::scale_interval_partitions(exact, extents->front(), **product);
    return failures.keep(math::interval_partition_maximum(exact, scaled));
  }
  return std::nullopt;
}

// p ≥ 0 at every point of the domain: by the decider, or, where p is a polynomial in 2^n of one parameter n (which the
// decider's one-parameter step does not take: 4^n − 2^n), for every 2^n from the domain's minimum on, as leastFrom
// decides its signs (PowersOfTwo.h). Unknown and a refusal show nothing.
bool shownNonnegative(math::Context &ctx, Failures &failures, math::PolyId p) {
  const std::optional<math::Tri> holds = failures.keep(math::nonneg(ctx, p));
  if (holds && *holds == math::Tri::true_) {
    return true;
  }
  std::set<std::string> names;
  parameters(ctx, p, names);
  if (names.size() != 1) {
    return false;
  }
  const std::optional<std::vector<TwoTerm>> terms = inPowerOfTwo(ctx, p, *names.begin());
  return terms && nonnegativeFrom(*terms, ctx.domain().minimum(*names.begin()), 0);
}

// Whether p is an integer at every point of the domain by its form: integer coefficients, and each symbol a parameter
// or a power of 2 whose exponent, an integer multiple of a parameter plus an integer, is at least 0 from the domain's
// minimum on (2^(n − 1) from n ≥ 1).
bool integerOnDomain(const math::Context &ctx, math::PolyId p) {
  if (!ctx.is_integral(p)) {
    return false;
  }
  for (const math::Term &t : ctx.terms(p)) {
    for (const math::Factor &f : ctx.factors(t.monomial)) {
      const math::Symbol &s = ctx.data(f.symbol);
      if (s.kind == math::SymbolKind::param) {
        continue;
      }
      const std::optional<PowerOfTwo> two = powerOfTwo(ctx, s);
      if (!two || !two->slope.is_integer() || !two->offset.is_integer() || two->slope.sign() < 0) {
        return false;
      }
      const math::Rational least = two->param.empty()
                                       ? two->offset
                                       : (two->slope * math::Rational(ctx.domain().minimum(two->param))) + two->offset;
      if (least.sign() < 0) {
        return false;
      }
    }
  }
  return true;
}

// A single-coordinate diagonal whose weight is c·b^m: c closed, b a polynomial in the index of degree at most 2 whose
// coefficients read the parameters alone and whose leading one is a number, m at least 1 on the domain (a literal or a
// parameters' polynomial). Its singular values are its entries' moduli, and t ↦ t^m increases on t ≥ 0, so
// σ₁ = |c|·(max_p |b(p)|)^m over the indices 0 ≤ p < E. On those integers |b| is largest at an end or, where the
// vertex v = −b₁/(2·b₂) lies between them, at v (an integer) or at v ± 1/2 (where those are integers): each candidate
// shown an integer inside the range on the whole domain, or the vertex shown outside it (the ends alone), else no
// bound. The power is kept open (ExactExprs::pow_open): b^m is never expanded, whatever m.
std::optional<XId> diagonalPowerNormOf(const select::Selector &selector, math::ExactExprs &exact, Failures &failures,
                                       saturate::ClassId result) {
  auto &queries = selector.queries();
  math::Context &ctx = queries.context();
  const auto &graph = selector.graph();
  const auto &formulas = queries.formulas();
  const Ring ring(ctx, failures);
  const math::Rational half = *math::Rational::fraction(math::Integer(1), math::Integer(2));
  const math::PolyId zero = ctx.constant(math::Rational(0));
  const math::PolyId one = ctx.constant(math::Rational(1));
  for (const auto node : graph.nodes(result)) {
    const auto &member = graph.node(node);
    if (member.kind != normalize::Kind::comp) {
      continue;
    }
    const auto &term = queries.terms().at(member.term);
    const auto extents = queries.extents(term.type.getRows());
    if (term.type.getRows().getSizes().size() != 1 || mlir::failed(extents) || extents->size() != 1) {
      continue;
    }
    const auto weight = queries.diagonalWeight(term, member.scope);
    if (mlir::failed(weight) || !*weight) {
      continue;
    }
    // The index a factor's base reads (the row's variable or the column's: one on the diagonal), beside parameters and
    // their powers; false where it reads anything else (a bracket, a table, a second index). Asked of each factor
    // before the factors are multiplied, with their degrees added: k factors that are sums of brackets have a
    // product of 2^k terms, which this rule does not read and so never makes.
    std::optional<math::SymbolId> x;
    const auto polynomialInIndex = [&](math::PolyId p) {
      for (const math::Term &t : ctx.terms(p)) {
        for (const math::Factor &f : ctx.factors(t.monomial)) {
          const math::Symbol &s = ctx.data(f.symbol);
          if (s.kind == math::SymbolKind::var && s.path.empty() && (s.name == term.row || s.name == term.col)) {
            if (x && *x != f.symbol) {
              return false;
            }
            x = f.symbol;
          } else if (s.kind != math::SymbolKind::param &&
                     !(s.kind == math::SymbolKind::power && !s.args.empty() &&
                       std::ranges::all_of(s.args, [&](math::PolyId a) { return parametersOnly(ctx, a); }))) {
            return false;
          }
        }
      }
      return true;
    };
    std::uint64_t degree = 0; // of the factors' bases in the index, added
    // c's factors, and those that read the index, each b_j^m of one exponent m: b = Π b_j
    std::vector<XId> closed;
    std::optional<math::PolyId> base;
    std::optional<math::PolyId> exponent;
    bool readable = true;
    for (const math::ExprId f : **weight) {
      const mlir::FailureOr<math::Reading> reading = queries.reading(term, member.scope, f);
      if (mlir::failed(reading)) {
        readable = false;
        break;
      }
      if (*reading == math::Reading::closed) {
        closed.push_back(exact.scalar(f));
        continue;
      }
      const math::Formula written = math::node(formulas, f); // a copy: a canonical form may grow the arena
      const bool power = written.op == math::FormulaOp::pow && written.args.size() == 2;
      std::optional<math::PolyId> m = one;
      if (power) {
        const mlir::FailureOr<math::Reading> exponentReading = queries.reading(term, member.scope, written.args[1]);
        const mlir::FailureOr<math::PolyId> e = queries.canonicalIn(term, member.scope, written.args[1]);
        m = mlir::succeeded(exponentReading) && *exponentReading == math::Reading::closed && mlir::succeeded(e) &&
                    parametersOnly(ctx, *e)
                ? std::optional<math::PolyId>(e)
                : std::nullopt;
      }
      const mlir::FailureOr<math::PolyId> b = queries.canonicalIn(term, member.scope, power ? written.args[0] : f);
      if (!m || mlir::failed(b) || (exponent && *exponent != *m) || !polynomialInIndex(*b)) {
        readable = false;
        break;
      }
      degree += x ? ctx.degree_in(*b, *x) : 0;
      if (degree > 2) {
        readable = false;
        break;
      }
      exponent = *m;
      base = base ? ring.mul(*base, *b) : std::optional<math::PolyId>(b);
      if (!base) {
        readable = false;
        break;
      }
    }
    const std::optional<math::PolyId> excess = readable && exponent ? ring.sub(*exponent, one) : std::nullopt;
    if (!base || !excess || !shownNonnegative(ctx, failures, *excess)) {
      continue;
    }
    if (!x) {
      continue;
    }
    const auto at = [&](math::PolyId p) -> std::optional<math::PolyId> { // b with the index at p
      const std::array<std::pair<math::SymbolId, math::PolyId>, 1> put{{{*x, p}}};
      return failures.keep(ctx.substitute(*base, put));
    };
    // at the indices 0, 1 and 2 (an index is a natural number: −1 is no image of it): b(2) − 2·b(1) + b(0) = 2·b₂ and
    // 2·(b(1) − b(0)) − 2·b₂ = 2·b₁
    const std::optional<math::PolyId> b0 = at(zero);
    const std::optional<math::PolyId> b1 = at(one);
    const std::optional<math::PolyId> b2 = at(ctx.constant(math::Rational(2)));
    const std::optional<math::PolyId> outer = b0 && b2 ? ring.add(*b0, *b2) : std::nullopt;
    const std::optional<math::PolyId> twiceAtOne = b1 ? ring.scale(*b1, math::Rational(2)) : std::nullopt;
    const std::optional<math::PolyId> twiceB2 = outer && twiceAtOne ? ring.sub(*outer, *twiceAtOne) : std::nullopt;
    const std::optional<math::PolyId> rise = b0 && b1 ? ring.sub(*b1, *b0) : std::nullopt;
    const std::optional<math::PolyId> twiceRise = rise ? ring.scale(*rise, math::Rational(2)) : std::nullopt;
    const std::optional<math::PolyId> twiceB1 = twiceRise && twiceB2 ? ring.sub(*twiceRise, *twiceB2) : std::nullopt;
    const std::optional<math::Rational> leading = twiceB2 ? ctx.constant_value(*twiceB2) : std::nullopt;
    const std::optional<math::PolyId> last = ring.sub(extents->front(), one);
    if (!twiceB1 || !leading || !last) {
      continue; // b₂ reads a parameter: its vertex is no polynomial
    }
    const auto inside = [&](math::PolyId p) {
      const std::optional<math::PolyId> room = ring.sub(*last, p);
      return integerOnDomain(ctx, p) && room && shownNonnegative(ctx, failures, p) &&
             shownNonnegative(ctx, failures, *room);
    };
    if (!inside(zero) || !inside(*last)) {
      continue; // an empty range, or ends not shown
    }
    std::vector<math::PolyId> candidates{zero, *last};
    if (!leading->is_zero()) {
      // v = −b₁/(2·b₂) = −(2·b₁)/(2·(2·b₂)); the integers where |b| may peak inside: v, else v − 1/2 and v + 1/2
      const std::optional<math::PolyId> v =
          ring.scale(*twiceB1, *math::divide(math::Rational(-1), *leading * math::Rational(2)));
      if (!v) {
        continue;
      }
      std::vector<math::PolyId> beside;
      if (integerOnDomain(ctx, *v)) {
        beside = {*v};
      } else if (const std::optional<math::PolyId> below = ring.sub(*v, ctx.constant(half));
                 below && integerOnDomain(ctx, *below)) {
        if (const std::optional<math::PolyId> above = ring.add(*below, one)) {
          beside = {*below, *above};
        }
      }
      const std::optional<math::PolyId> before = ring.neg(*v);      // v ≤ 0
      const std::optional<math::PolyId> past = ring.sub(*v, *last); // v ≥ E − 1
      if (!beside.empty() && std::ranges::all_of(beside, inside)) {
        candidates.insert(candidates.end(), beside.begin(), beside.end());
      } else if (!(before && shownNonnegative(ctx, failures, *before)) &&
                 !(past && shownNonnegative(ctx, failures, *past))) {
        continue; // the vertex neither shown at integers inside the range nor outside it
      }
    }
    // each candidate's |b(p)|: a polynomial where b(p)'s sign is shown (those another is shown at least left out), else
    // |b(p)| as an expression
    std::vector<math::PolyId> greatest;
    std::vector<XId> items;
    bool valued = true;
    for (const math::PolyId p : candidates) {
      const std::optional<math::PolyId> value = at(p);
      const std::optional<math::PolyId> negated = value ? ring.neg(*value) : std::nullopt;
      if (!value || !negated) {
        valued = false;
        break;
      }
      const std::optional<math::PolyId> modulus = shownNonnegative(ctx, failures, *value)     ? value
                                                  : shownNonnegative(ctx, failures, *negated) ? negated
                                                                                              : std::nullopt;
      if (!modulus) {
        items.push_back(exact.abs(exact.size(*value)));
        continue;
      }
      const auto atLeast = [&](math::PolyId a, math::PolyId b) { // a ≥ b on the domain
        const std::optional<math::PolyId> gap = ring.sub(a, b);
        return gap && shownNonnegative(ctx, failures, *gap);
      };
      if (std::ranges::any_of(greatest,
                              [&](math::PolyId kept) { return kept == *modulus || atLeast(kept, *modulus); })) {
        continue;
      }
      std::erase_if(greatest, [&](math::PolyId kept) { return atLeast(*modulus, kept); });
      greatest.push_back(*modulus);
    }
    if (!valued) {
      continue;
    }
    for (const math::PolyId m : greatest) {
      items.push_back(exact.size(m));
    }
    const XId largest = items.size() == 1 ? items.front() : exact.max(items);
    return exact.mul(exact.abs(exact.mul(closed)), exact.pow_open(largest, exact.size(*exponent)));
  }
  return std::nullopt;
}

} // namespace

const Facts &Certifier::of(saturate::ClassId c) {
  if (const auto found = classes_.find(selector_.canonical(c)); found != classes_.end()) {
    return found->second; // made before: no walk
  }
  return *Traversal<const Facts *>::run(visit(&Certifier::ofStep, this, c, true));
}

Traversal<const Facts *> Certifier::ofStep(saturate::ClassId c, bool outermost) {
  const std::uint32_t key = selector_.canonical(c);
  if (const auto found = classes_.find(key); found != classes_.end()) {
    co_return &found->second;
  }
  open_.insert(key);
  Facts out;
  // the results' class's bounds are noted as each is established (BoundValues::noteBound), so that a cut later in
  // its facts can show the strongest (publishNoted); each offered once (a join may drop a dominated one from the list)
  llvm::DenseSet<std::uint64_t> offered;
  const auto established = [&] {
    if (!outermost) {
      return;
    }
    for (const bool lower : {true, false}) {
      for (const Bound &b : lower ? out.lo : out.hi) {
        if (offered.insert((std::uint64_t{b.value.value} << 1U) | (lower ? 1U : 0U)).second) {
          values_.noteBound(b, lower);
        }
      }
    }
  };
  for (const select::RealizationRef &p : frontierOf(c)) {
    join(out, co_await visit(&Certifier::memberStep, this, *p));
    const XId alpha = select::alphaOf(x_, *p);
    if (std::ranges::none_of(out.hi, [&](const Bound &b) { return b.value == alpha; })) {
      out.hi.push_back(Bound{.value = alpha, .rule = "a result's α", .from = {}});
    }
    established();
  }
  // The class asked from outside (the result's): where it is a one-sided comprehension of interval partitions, its σ₁
  // is exact, and nothing else can tell more.
  if (outermost) {
    if (const auto interval = oneSidedNormOf(selector_, x_, failures_, c)) {
      const Bound norm{.value = interval->exact, .rule = "σ₁ of the one-sided comprehension"};
      out.hi.push_back(norm);
      out.lo.push_back(norm);
      out.lo.push_back({.value = interval->growthLower, .rule = "the product of least absolute partition weights"});
      established();
      open_.erase(key);
      co_return &classes_.emplace(key, std::move(out)).first->second;
    }
  }
  const std::optional<XId> partitionsNorm = diagonalNormOf(selector_, x_, failures_, c);
  if (partitionsNorm) {
    const Bound bound{.value = *partitionsNorm, .rule = "maximum absolute diagonal entry"};
    out.hi.push_back(bound);
    out.lo.push_back(bound);
    established();
  }
  co_await visit(&Certifier::blocksStep, this, c, out);
  established();
  entries(c, out);
  uniformBound(c, out);
  established();
  // a diagonal power's (diagonalPowerNormOf), after the entries: an entry it ties keeps its rule in the report, as α
  // keeps its own among the upper bounds. Both bounds at once pin σ₁, so findWitnesses runs no witness search, which
  // would write the power out
  if (!partitionsNorm) {
    if (const auto norm = diagonalPowerNormOf(selector_, x_, failures_, c)) {
      const Bound bound{.value = *norm, .rule = "maximum absolute diagonal entry"};
      out.hi.push_back(bound);
      out.lo.push_back(bound);
      established();
    }
  }
  // a part's class that holds only scales has from its members the lower bounds its symbol would give (|s| times the
  // class's below), and no rule reads a part's upper bounds: the symbol's bounds are those of the class asked and the
  // others (a chain of k scales took the characters of every level's symbol, each level's numbers a bit longer). Its
  // symbol is still read here, as each class is reached: the class above reads it, and read first from the top the
  // reader walks the whole chain in one go, a frame per level alive together (the same work, and 2.3 MB more peak
  // memory at 2,000 levels by 1/2)
  const std::optional<Symbol> symbol = symbolOf(c);
  if (symbol && (outermost || !holdsOnlyScales(c))) {
    circulant(*symbol, out);
    established();
    characters(*symbol, out);
    established();
    supremum(*symbol, out);
    established();
  }
  open_.erase(key);
  co_return &classes_.emplace(key, std::move(out)).first->second;
}

bool Certifier::findWitnesses(saturate::ClassId c) {
  Facts &out = classes_.at(selector_.canonical(c));
  if (out.hasExactNormOnDomain()) {
    return false;
  }
  const auto lowerBefore = out.lo.size();
  const auto upperBefore = out.hi.size();
  witnesses(c, out);
  return lowerBefore != out.lo.size() || upperBefore != out.hi.size();
}

const std::vector<select::RealizationRef> &Certifier::frontierOf(saturate::ClassId c) {
  const std::uint32_t key = selector_.canonical(c);
  if (const auto found = frontiers_.find(key); found != frontiers_.end()) {
    return found->second;
  }
  // a comparison that fails (a candidate whose values cannot be priced) leaves the whole frontier: each member is a
  // realization of the class, so its facts are the class's, at the cost of reading more than the size keeps
  mlir::FailureOr<std::vector<select::RealizationRef>> kept = selector_.frontierAtSize(c, sizeSlot_);
  if (mlir::failed(kept)) {
    return frontiers_.emplace(key, selector_.frontier(c)).first->second;
  }
  return frontiers_.emplace(key, std::move(*kept)).first->second;
}

Traversal<Facts> Certifier::partStep(const Realization &p) {
  const auto known = members_.find(&p); // made before: read
  Facts out = known != members_.end() ? known->second : co_await visit(&Certifier::memberStep, this, p);
  // the class's facts are p's only where p denotes the class's matrix, as a member of its frontier does: a prefix of an
  // n-ary ⊗ or @, a blocks' term part and a partial sum are built in their parent's class and denote less (else the
  // prefix I ⊗ I of I ⊗ I ⊗ L would take L's lo, and the whole its square)
  const bool whole = selector_.keeps(p);
  // its class's facts at this size: those of the members the size keeps (frontierOf), whether or not p is one
  if (whole && !open_.contains(selector_.canonical(p.cls))) {
    join(out, *co_await visit(&Certifier::ofStep, this, p.cls, false));
  }
  co_return out;
}

void Certifier::join(Facts &into, const Facts &other) {
  for (const Bound &b : other.lo) {
    if (std::ranges::any_of(into.lo, [&](const Bound &k) { return dominates(values_, k, b); })) {
      continue; // needless at the size (a bound twice among them)
    }
    std::erase_if(into.lo, [&](const Bound &k) { return dominates(values_, b, k); });
    if (into.lo.size() < cap_) {
      into.lo.push_back(b);
    }
  }
  into.isometry = into.isometry || other.isometry;
  into.coisometry = into.coisometry || other.coisometry;
  if (!into.rowSum) {
    into.rowSum = other.rowSum;
  }
  if (!into.colSum) {
    into.colSum = other.colSum;
  }
  if (!into.entrySum) {
    into.entrySum = other.entrySum;
  }
}

std::optional<Bound> Certifier::best(const std::vector<Bound> &lo) {
  const std::optional<std::size_t> kept =
      pick(values_, lo, compilerFault(CompilerFault::dsum_lo_minimum) ? Pick::least : Pick::greatest);
  if (!kept) {
    return std::nullopt;
  }
  Bound out = lo[*kept]; // carried on at max(0, lo): a bound below 0 is true, but no factor of a product (two below 0
                         // make one above σ₁)
  if (!x_.positive_form(out.value)) {
    out.value = x_.max(x_.number(math::Rational(0)), out.value);
  }
  return out;
}

Traversal<std::monostate> Certifier::blocksStep(saturate::ClassId c, Facts &out) {
  const saturate::EGraph &graph = selector_.graph();
  for (const saturate::NodeId n : graph.nodes(c)) {
    const saturate::ENode &e = graph.node(n);
    if (e.kind != normalize::Kind::add) {
      continue;
    }
    std::vector<select::BlockTerm> found;
    std::vector<saturate::Summand> rest;
    const std::optional<bool> decomposed = selector_.blockTerms(c, e, found, rest);
    if (!decomposed || !*decomposed || !rest.empty()) {
      continue; // a summand of no block's form reaches every block
    }
    if (std::ranges::any_of(found, [&](const select::BlockTerm &t) {
          return t.low != found.front().low || t.selector != found.front().selector;
        })) {
      continue; // pairs on different components (blockTerms' contract): no compression
    }
    for (const select::BlockTerm &t : found) {
      std::vector<std::optional<Bound>> parts;
      for (const saturate::ClassId k : t.operands) {
        parts.push_back(open_.contains(selector_.canonical(k))
                            ? std::nullopt
                            : best((co_await visit(&Certifier::ofStep, this, k, false))->lo));
        if (!parts.back()) {
          break; // no bound for this block
        }
      }
      std::optional<Bound> b = productOf(x_, parts);
      if (!b) {
        continue;
      }
      std::vector<XId> scaled{b->value, x_.number(math::abs(t.entry))}; // the selector's entry: the block is e·X
      for (const math::ExprId s : t.scales) {
        scaled.push_back(x_.abs(x_.scalar(s)));
      }
      out.lo.push_back(Bound{.value = x_.mul(scaled),
                             .rule = Derivation::around(std::format("the block ({}, {}): ", t.row, t.col), {b->rule}),
                             .from = std::move(b->from)});
    }
  }
  co_return std::monostate{};
}

Facts Certifier::member(const Realization &p) {
  if (const auto found = members_.find(&p); found != members_.end()) {
    return found->second; // made before: no walk
  }
  return Traversal<Facts>::run(visit(&Certifier::memberStep, this, p));
}

Traversal<Facts> Certifier::memberStep(const Realization &p) {
  if (const auto found = members_.find(&p); found != members_.end()) {
    co_return found->second;
  }
  Facts out;
  const XId alpha = select::alphaOf(x_, p);
  const XId one = x_.number(math::Rational(1));
  switch (p.op) {
  case Op::leaf:
    if (p.leaf->sigma1) {
      // Why α is σ₁: the header states it, or the circuit is a unitary on the matrix's own qubits, so the matrix
      // is α times it (Leaf::unitaryCircuit). A reason is a noun phrase: others quote it ("lo by ...", "⊗ of (...)").
      out.lo.push_back(Bound{.value = alpha,
                             .rule = (p.leaf->unitaryCircuit ? "the unitary circuit of " : "σ₁ of ") + leafName(p),
                             .from = {}});
    }
    for (const construct::Leaf::Bound &b : p.leaf->lower) {
      out.lo.push_back(Bound{.value = b.value, .rule = leafName(p) + ": " + b.rule, .from = {}});
    }
    out.isometry = p.leaf->isometry;
    out.coisometry = p.leaf->coisometry;
    out.rowSum = p.leaf->rowSum;
    out.colSum = p.leaf->colSum;
    if (out.isometry || out.coisometry) {
      out.lo.push_back(Bound{.value = one, .rule = "an isometry, " + leafName(p), .from = {}});
    }
    break;
  case Op::scale: {
    const Facts f = co_await visit(&Certifier::partStep, this, *p.parts.front());
    const bool unitMagnitude =
        p.scalePhaseFollowsBody && (f.isometry || f.coisometry) && x_.equals(p.times, one) == math::Truth::yes;
    out.isometry = unitMagnitude && f.isometry;
    out.coisometry = unitMagnitude && f.coisometry;
    if (const std::optional<Bound> b = best(f.lo)) {
      out.lo.push_back(Bound{.value = x_.mul_open(p.times, b->value),
                             .rule = Derivation::around("a scale of ", {b->rule}),
                             .from = b->from});
    }
    // the sums scale with it
    const XId s = math::factored_scalar(x_, p.factor);
    out.rowSum = f.rowSum ? std::optional(x_.mul_open(s, *f.rowSum)) : std::nullopt;
    out.colSum = f.colSum ? std::optional(x_.mul_open(s, *f.colSum)) : std::nullopt;
    out.entrySum = f.entrySum ? std::optional(x_.mul_open(s, *f.entrySum)) : std::nullopt;
    break;
  }
  case Op::kron: {
    std::vector<std::optional<Bound>> parts;
    bool isometry = true;
    bool coisometry = true;
    for (const select::RealizationRef &q : p.parts) {
      const Facts f = co_await visit(&Certifier::partStep, this, *q);
      parts.push_back(best(f.lo));
      isometry = isometry && f.isometry;
      coisometry = coisometry && f.coisometry;
    }
    if (std::optional<Bound> b = productOf(x_, parts)) {
      b->rule = Derivation::around("⊗ of (", {b->rule}, {}, ")");
      out.lo.push_back(*std::move(b));
    }
    out.isometry = isometry;
    out.coisometry = coisometry;
    out.rowSum = co_await visit(&Certifier::productOfSumsStep, this, p, &Facts::rowSum);
    out.colSum = co_await visit(&Certifier::productOfSumsStep, this, p, &Facts::colSum);
    break;
  }
  case Op::matmul: { // parts[0] @ parts[1]
    const Facts left = co_await visit(&Certifier::partStep, this, *p.parts[0]);
    const Facts right = co_await visit(&Certifier::partStep, this, *p.parts[1]);
    if (right.coisometry) {
      if (const std::optional<Bound> b = best(left.lo)) {
        out.lo.push_back(Bound{
            .value = b->value, .rule = Derivation::around("", {b->rule}, {}, " by a co-isometry"), .from = b->from});
      }
    }
    if (left.isometry) {
      if (const std::optional<Bound> b = best(right.lo)) {
        out.lo.push_back(
            Bound{.value = b->value, .rule = Derivation::around("an isometry by ", {b->rule}), .from = b->from});
      }
    }
    if (left.entrySum && right.rowSum) {
      out.entrySum = x_.mul(*left.entrySum, *right.rowSum);
    } else if (left.colSum && right.entrySum) {
      out.entrySum = x_.mul(*left.colSum, *right.entrySum);
    }
    out.isometry = left.isometry && right.isometry;
    out.coisometry = left.coisometry && right.coisometry;
    out.rowSum = co_await visit(&Certifier::productOfSumsStep, this, p, &Facts::rowSum);
    out.colSum = co_await visit(&Certifier::productOfSumsStep, this, p, &Facts::colSum);
    break;
  }
  case Op::add: { // lo(A) − hi(B), either way: a negative one is true, and dropped where it is reported
    const Facts a = co_await visit(&Certifier::partStep, this, *p.parts[0]);
    const Facts b = co_await visit(&Certifier::partStep, this, *p.parts[1]);
    const auto less = [&](const Facts &kept, const Realization &other) {
      if (const std::optional<Bound> k = best(kept.lo)) {
        const XId beta = select::alphaOf(x_, other);
        out.lo.push_back(Bound{.value = compilerFault(CompilerFault::reverse_triangle_plus) ? x_.add(k->value, beta)
                                                                                            : x_.sub(k->value, beta),
                               .rule = Derivation::around("", {k->rule}, {}, ", less the other summand's α"),
                               .from = k->from});
      }
    };
    less(a, *p.parts[1]);
    less(b, *p.parts[0]);
    if (a.entrySum && b.entrySum) {
      out.entrySum = x_.add(*a.entrySum, *b.entrySum);
    }
    // matrices add their row sums and their column sums
    if (a.rowSum && b.rowSum) {
      out.rowSum = x_.add(*a.rowSum, *b.rowSum);
    }
    if (a.colSum && b.colSum) {
      out.colSum = x_.add(*a.colSum, *b.colSum);
    }
    break;
  }
  case Op::dsum: // the block at any value of the index: σ₁(⊕) is the largest block's
    if (const std::optional<Bound> b = best((co_await visit(&Certifier::partStep, this, *p.parts.front())).lo)) {
      out.lo.push_back(
          Bound{.value = b->value, .rule = Derivation::around("a block of a ⊕: ", {b->rule}), .from = b->from});
    }
    break;
  case Op::blocks: { // the compression to a pair (r, s) of one term
    if (p.blocks.shared) {
      break; // its parts serve several terms; the class's other members, or its terms, give the bound
    }
    for (std::size_t k = 0; k < p.parts.size(); ++k) {
      const auto alone = std::ranges::count_if(std::views::iota(std::size_t{0}, p.parts.size()), [&](std::size_t j) {
        return p.blocks.rows[j] == p.blocks.rows[k] && p.blocks.cols[j] == p.blocks.cols[k];
      });
      if (alone != 1) {
        continue;
      }
      if (const std::optional<Bound> b = best((co_await visit(&Certifier::partStep, this, *p.parts[k])).lo)) {
        out.lo.push_back(Bound{.value = b->value,
                               .rule = Derivation::around(
                                   std::format("the block ({}, {}): ", p.blocks.rows[k], p.blocks.cols[k]), {b->rule}),
                               .from = b->from});
      }
    }
    break;
  }
  case Op::coupled: // C = Wᵀ·X·V is a compression of X: σ₁(X) ≥ σ₁(C)
    if (!p.coupling->core.bound) {
      out.lo.push_back(Bound{.value = p.coupling->core.alpha, .rule = "σ₁ of a coupling's core", .from = {}});
    }
    break;
  case Op::sum:
    break;
  }
  // the product state is chosen at the size (its expression holds at every size)
  if (const std::vector<construct::StateTerm> terms = co_await visit(&Certifier::statesStep, this, p); !terms.empty()) {
    const std::optional<ProductState> state = productState(x_, terms, [&](XId m) -> std::optional<math::RealBall> {
      const auto v = values_.at(Bound{.value = m, .rule = "", .from = {}});
      return v && x_.is_real(m) == math::Truth::yes ? x_.real_ball(v->exact) : std::nullopt;
    });
    if (state) {
      out.lo.push_back(Bound{.value = state->value, .rule = state->rule, .from = {}});
    }
  }
  // the uniform vector: ‖M1‖/‖1‖ = √(|r|·|c|) for M with every row summing to r and every column to c (the entries
  // total r·rows = c·columns); a scale's is |s| times its part's, which the scale's rule already carries (a chain of k
  // scales took k square roots of ever longer numbers)
  if (out.rowSum && out.colSum && p.op != Op::scale) {
    out.lo.push_back(Bound{.value = x_.sqrt(x_.mul(x_.abs(*out.rowSum), x_.abs(*out.colSum))),
                           .rule = "the uniform vector of a matrix with constant row and column sums",
                           .from = {}});
  }
  members_.emplace(&p, out);
  co_return out;
}

// The product of the parts' sums (a ⊗'s or an @'s), none unless every part has one.
Traversal<std::optional<XId>> Certifier::productOfSumsStep(const Realization &p, std::optional<XId> Facts::*sum) {
  std::vector<XId> factors;
  for (const select::RealizationRef &q : p.parts) {
    const std::optional<XId> s = (co_await visit(&Certifier::partStep, this, *q)).*sum;
    if (!s) {
      co_return std::nullopt;
    }
    factors.push_back(*s);
  }
  co_return x_.mul(factors);
}

} // namespace marble::certify

namespace marble::certify {

Traversal<std::vector<construct::StateTerm>> Certifier::statesStep(const Realization &p) {
  if (const auto found = states_.find(&p); found != states_.end()) {
    co_return found->second; // made before: no walk (each class's members would walk the parts below them again)
  }
  std::vector<construct::StateTerm> out;
  switch (p.op) {
  case Op::leaf:
    out = p.leaf->state;
    break;
  case Op::scale: { // s·(Σ m_i·g_i) = Σ (s·m_i)·g_i: s itself, sign and phase kept (|s| would read A − B as A + B)
    out = co_await visit(&Certifier::statesStep, this, *p.parts.front());
    const XId s = math::factored_scalar(x_, p.factor);
    for (construct::StateTerm &t : out) {
      t.multiplicity = x_.mul(s, t.multiplicity);
    }
    break;
  }
  case Op::add: { // the one state in both
    out = co_await visit(&Certifier::statesStep, this, *p.parts[0]);
    const std::vector<construct::StateTerm> other = co_await visit(&Certifier::statesStep, this, *p.parts[1]);
    if (out.empty() || other.empty()) {
      out.clear(); // a part with no window form leaves the sum without one
      break;
    }
    out.insert(out.end(), other.begin(), other.end());
    break;
  }
  case Op::kron:
  case Op::matmul:
  case Op::dsum:
  case Op::blocks:
  case Op::coupled:
  case Op::sum:
    break;
  }
  states_.emplace(&p, out);
  co_return out;
}

} // namespace marble::certify
