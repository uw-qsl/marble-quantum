// The words route (AnchoredPlan.h): each monomial's factors as one-qubit monomial gates at anchors, adjacent factors
// on one qubit multiplied, and the factors applied by passes of unary iteration. A pass iterates over some of the
// family's indices and puts every gate of a run of factors on the qubit its anchor names at the leaf's tuple, so a run
// costs one iteration whatever its number of anchors. Which runs make one pass:
// - a factor with an earlier-qubit sign (physicists: a Jordan–Wigner string) keeps its own sweep (circuit::sweep), its
//   registers shifted to its anchor's digits: the sign's accumulators need the leaves in the order of the anchor's own
//   positions. The sweep carries the factors with no such sign beside it of the same digits whose qubits are never
//   below its anchor (a base decided at least its own): the sign does not reach them, and they add no leaf;
// - a run of the others whose qubits depend on exactly the indices one of its factors' digits read (the digits' and
//   their tables' indices) is one pass over those indices, reading the registers as they are: fusing never adds
//   leaves to the iteration that factor alone would make (two factors on different indices, Z_x Z_y over (x, y), stay
//   two passes: x·y leaves against x + y). A factor on fewer of them runs at its depth of the nested iteration, once
//   per value of its own indices, so the pass costs no gate more than the steps apart: the run's index sets must nest
//   (each the first of the pass's order), and in the circuit's order their sizes rise to the full one and then fall
//   (a gate before the deeper ones of its node, or after them);
// - a factor that reads a table at an index none of its run's digits read (X_(k + δ_d) over (k, d)) gets a pass over
//   its digits with its registers shifted to them, as do the next factors with the same digits: a pass over the
//   table's index too would multiply the leaves by its extent.

#include "marble/Support/Check.h"
#include "marble/Support/InternalDiagnostic.h"
#include <algorithm>
#include <ranges>
#include <set>

#include "Construct/AnchoredGates.h"
#include "Construct/AnchoredRuns.h"

namespace marble::construct {

using circuit::Mono;
using math::XId;

namespace {

// The pieces of the group's monomials (PauliWordsOfOneGroup::of): what the words route takes of a factor.
class Pieces {
public:
  explicit Pieces(math::ExactExprs &x) : x_(x), gates_(x) {}

  // One monomial's word, or none where a factor is none of the route's.
  [[nodiscard]] std::optional<PauliWord> word(const Monomial &m) const;

private:
  // One factor as a gate on its anchor's qubit (with its earlier-qubit sign's toggles below it), its scalar into
  // `coef`; none where it is no monomial operator.
  [[nodiscard]] std::optional<WordPiece> factorOf(const Factor &f, XId &coef) const;
  // b's gates after a's on their one qubit (equal anchors), the earlier-qubit signs multiplied: false where two signs
  // do not cancel (only Z·Z does).
  bool onOneQubit(WordPiece &a, const WordPiece &b) const;

  math::ExactExprs &x_;
  MonomialGates gates_;
};

std::optional<WordPiece> Pieces::factorOf(const Factor &f, XId &coef) const {
  if (const auto *tail = std::get_if<Tail>(&f)) {
    coef = x_.mul(coef, tail->coef); // its sweep at its stride (circuit::Sweep::stride)
    return WordPiece{.anchor = tail->anchor, .gates = {Mono::I}, .before = Mono::Z, .product = gates_.matrix(Mono::I)};
  }
  const auto &local = std::get<Local>(f);
  if (local.anchors.empty()) {
    coef = x_.mul(coef, local.core[0][0]);
    return WordPiece{};
  }
  if (local.earlierQubitSign || local.anchors.size() != 1) {
    return std::nullopt;
  }
  const std::optional<std::pair<XId, Mono>> g =
      gates_.classify({{{local.core[0][0], local.core[0][1]}, {local.core[1][0], local.core[1][1]}}});
  if (!g) {
    return std::nullopt;
  }
  coef = x_.mul(coef, g->first);
  return WordPiece{
      .anchor = local.anchors[0], .gates = {g->second}, .before = Mono::I, .product = gates_.matrix(g->second)};
}

bool Pieces::onOneQubit(WordPiece &a, const WordPiece &b) const {
  // Z·Z = I on the qubits below: the signs multiply
  if (a.before != Mono::I && b.before != Mono::I) {
    if (a.before != b.before || a.before != Mono::Z) {
      return false;
    }
    a.before = Mono::I;
  } else if (b.before != Mono::I) {
    a.before = b.before;
  }
  a.gates.insert(a.gates.end(), b.gates.begin(), b.gates.end());
  a.product = gates_.product(b.product, a.product); // b after a: one multiplication a factor
  return true;
}

std::optional<PauliWord> Pieces::word(const Monomial &m) const {
  PauliWord out{.comp = m.comp, .coef = m.coef, .pieces = {}};
  std::vector<WordPiece> &pieces = out.pieces; // the circuit applies the rightmost factor first
  for (const Factor &f : std::views::reverse(m.factors)) {
    std::optional<WordPiece> s = factorOf(f, out.coef);
    if (!s) {
      return std::nullopt;
    }
    if (s->gates.empty()) {
      continue; // a scalar
    }
    if (pieces.empty() || !(pieces.back().anchor == s->anchor) || !onOneQubit(pieces.back(), *s)) {
      pieces.push_back(*std::move(s));
    }
    // a piece of no earlier-qubit sign whose gates cancel (a pair, or X·S·S†·X) is dropped, its scalar kept: no gate,
    // and no index to visit
    if (pieces.back().before == Mono::I) {
      if (const std::optional<std::pair<XId, Mono>> cancels = gates_.classify(pieces.back().product);
          cancels && cancels->second == Mono::I) {
        out.coef = x_.mul(out.coef, cancels->first);
        pieces.pop_back();
      }
    }
  }
  for (WordPiece &p : pieces) {
    gates_.normalize(p.product, p.gates, out.coef);
  }
  return out;
}

// The steps of the checked words: each earlier-qubit sign's sweep with the pieces beside it that it carries, the
// passes of the pieces between.
class Steps {
public:
  Steps(MatchContext &cx, const normalize::Env &env) : cx_(cx), env_(env), ctx_(cx.queries.context()) {}

  // The word's plan; none where the run search's work is refused.
  mlir::FailureOr<std::optional<WordPlan>> plan(const PauliWord &w);

private:
  // The offset of f's qubit above the anchor of the earlier-qubit sign of `s` where s's sweep carries f: f with no
  // such sign, of s's digits, its base decided at least s's; none where not.
  mlir::FailureOr<std::optional<math::PolyId>> beside(const normalize::Term &comp, const WordPiece &s,
                                                      const WordPiece &f);

  MatchContext &cx_;
  const normalize::Env &env_;
  math::Context &ctx_;
};

mlir::FailureOr<std::optional<math::PolyId>> Steps::beside(const normalize::Term &comp, const WordPiece &s,
                                                           const WordPiece &f) {
  if (f.before != Mono::I || f.anchor.stride != s.anchor.stride || f.anchor.digits != s.anchor.digits) {
    return std::optional<math::PolyId>();
  }
  const std::optional<math::PolyId> up = cx_.queries.answered(ctx_.sub(f.anchor.base, s.anchor.base));
  if (!up) {
    return mlir::failure();
  }
  MARBLE_CHECK(above, cx_.queries.decidedNonnegative(comp, env_, *up));
  return *above ? up : std::optional<math::PolyId>();
}

mlir::FailureOr<std::optional<WordPlan>> Steps::plan(const PauliWord &w) {
  const normalize::Term &comp = cx_.queries.terms().at(w.comp);
  const std::vector<WordPiece> &pieces = w.pieces;
  WordPlan out{.coef = w.coef, .steps = {}};
  std::vector<math::PolyId> offsets(pieces.size(), ctx_.constant(math::Rational(0)));
  std::size_t looks = 0; // the pieces the run search looks at, an operation each on the meter
  for (std::size_t k = 0; k < pieces.size();) {
    const auto t =
        static_cast<std::size_t>(std::ranges::find_if(pieces.begin() + static_cast<std::ptrdiff_t>(k), pieces.end(),
                                                      [](const WordPiece &p) { return p.before != Mono::I; }) -
                                 pieces.begin());
    if (t == pieces.size()) {
      passes(pieces, k, t, out.steps, &looks);
      break;
    }
    std::size_t lo = t;
    std::size_t hi = t + 1;
    for (; lo > k; --lo) {
      MARBLE_CHECK(up, beside(comp, pieces[t], pieces[lo - 1]));
      if (!*up) {
        break;
      }
      offsets[lo - 1] = **up;
    }
    for (; hi < pieces.size(); ++hi) {
      MARBLE_CHECK(up, beside(comp, pieces[t], pieces[hi]));
      if (!*up) {
        break;
      }
      offsets[hi] = **up;
    }
    passes(pieces, k, lo, out.steps, &looks);
    SweepPlan sweep{.anchor = pieces[t].anchor, .core = {}, .before = pieces[t].before, .shifts = {}};
    for (std::size_t j = lo; j < hi; ++j) {
      for (const Mono g : pieces[j].gates) {
        sweep.core.push_back(SweepPlan::Op{.offset = offsets[j], .gate = g});
      }
    }
    out.steps.emplace_back(std::move(sweep));
    k = hi;
  }
  if (!ctx_.spend_ops(math::SaturatingCount(looks), "the words' run search").has_value()) {
    return std::optional<WordPlan>();
  }
  return std::optional(std::move(out));
}

} // namespace

std::optional<PauliWordsOfOneGroup> PauliWordsOfOneGroup::of(math::ExactExprs &x, const FamilyGroup &group) {
  std::vector<PauliWord> words;
  words.reserve(group.monomials.size());
  const Pieces pieces(x);
  for (const Monomial &m : group.monomials) {
    std::optional<PauliWord> w = pieces.word(m);
    if (!w) {
      return std::nullopt;
    }
    words.push_back(*std::move(w)); // a word of no piece is its coefficient times the identity, a term like any other
  }
  // a family written as multiples of the identity (no factor but scalars) is the constant diagonal's; one whose
  // factors cancel on their qubits keeps its words, each its coefficient times the identity
  const auto scalar = [](const Factor &f) {
    const auto *local = std::get_if<Local>(&f);
    return local != nullptr && local->anchors.empty();
  };
  if (std::ranges::all_of(group.monomials, [&](const Monomial &m) { return std::ranges::all_of(m.factors, scalar); })) {
    return std::nullopt;
  }
  // every anchor a state of the registers serves: the plan's shift tracker never declines after this
  for (const PauliWord &w : words) {
    if (!std::ranges::all_of(w.pieces, [](const WordPiece &p) { return anchorHoldable(p.anchor); })) {
      return std::nullopt;
    }
  }
  return PauliWordsOfOneGroup(std::move(words), group.weight);
}

mlir::FailureOr<std::optional<IndexedPauliProducts>> wordsOf(MatchContext &cx, const normalize::Env &env,
                                                             const PauliWordsOfOneGroup &term) {
  std::vector<WordPlan> out;
  Steps steps(cx, env);
  for (const PauliWord &w : term.words()) {
    MARBLE_CHECK(planned, steps.plan(w));
    if (!planned->has_value()) {
      return std::optional<IndexedPauliProducts>(); // the meter refused the run search
    }
    out.push_back(**std::move(planned));
  }
  ShiftTracker tracker;
  // an anchor no state of the registers serves (every anchor of checked words is holdable), or the tracker's own fault
  const auto unserved =
      [&](const std::expected<bool, math::Error> &held) -> mlir::FailureOr<std::optional<IndexedPauliProducts>> {
    return reportInternalError(
        cx.queries.terms().here(), "planning checked words' shifts",
        held ? math::internal_error("An anchor of checked words must be served by a state of the registers").error()
             : held.error());
  };
  for (WordPlan &w : out) {
    for (StepPlan &step : w.steps) {
      if (auto *sweep = std::get_if<SweepPlan>(&step)) {
        if (const std::expected<bool, math::Error> held = tracker.to(sweep->anchor, sweep->shifts); !held || !*held) {
          return unserved(held);
        }
        continue;
      }
      auto &p = std::get<FusedPlan>(step);
      if (p.inPlace) {
        p.held = tracker.hold(p.slots, p.levels, p.shifts);
        continue;
      }
      const Anchor &digits = p.ops.front().anchor; // every op's digits are these
      if (const std::expected<bool, math::Error> held = tracker.to(digits, p.shifts); !held || !*held) {
        return unserved(held);
      }
      for (const std::size_t s : p.slots) {
        p.held.push_back(std::ranges::find(digits.digits, s, &AnchorDigit::slot)->shift);
      }
    }
  }
  // a weighted preparation is undone reading the registers' own values (AnchoredPlan.h's ShiftEvent), so every event is
  // undone alike: where the outer control is off, the events and their undoing both run or both do not
  IndexedPauliProducts route{.words = std::move(out), .restore = {}};
  if (term.weight()) {
    tracker.releaseAll(route.restore);
    const auto alike = [](std::vector<ShiftEvent> &events) {
      for (ShiftEvent &e : events) {
        e.undoneAlike = true;
      }
    };
    for (WordPlan &w : route.words) {
      for (StepPlan &step : w.steps) {
        std::visit([&](auto &s) { alike(s.shifts); }, step);
      }
    }
    alike(route.restore);
  }
  return std::optional(std::move(route));
}

} // namespace marble::construct
