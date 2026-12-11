// The certificate's fields of one result (Verdicts.h).

#include "Certify/Verdicts.h"

#include <algorithm>
#include <format>
#include <span>
#include <utility>

#include "Certify/Certifier.h"
#include "Certify/Scale.h"
#include "Certify/Tight.h"
#include "marble/Transforms/Faults.h"
#include "marble/math/ExactValueQueries.h"
#include "marble/math/RealBall.h"
#include "marble/math/Sorting.h"
#include "llvm/ADT/StringRef.h"

namespace marble::certify {
namespace {

// The other lower bounds a report lists beside the strongest.
constexpr std::size_t kMostAlso = 8;

using math::Truth;
using math::XId;

using compiler::kUnknown;

// C with α/lo ≤ C wherever lo holds, where α/lo is a number: one value at every size (a const's fixed), or the same
// parameter factor in α and lo (2^n in a scaled stencil), which cancels; α itself is C = 1. Its value and decimal,
// rounded up.
std::optional<std::pair<BoundValue, std::string>> tightConstant(BoundValues &values, XId alpha, const Bound &b,
                                                                int digits) {
  math::ExactExprs &x = values.exact();
  if (b.value == alpha) {
    return std::pair(numberValue(x, math::Rational(1)), std::string("1"));
  }
  const auto lo = values.at(b);
  const auto priced = values.at(Bound{.value = alpha, .rule = "", .from = {}});
  // A strict gap at a size where the bound holds rules out identity on its domain.
  if ((!lo || !priced || x.less(lo->exact, priced->exact) != Truth::yes) && x.equals(alpha, b.value) == Truth::yes) {
    return std::pair(numberValue(x, math::Rational(1)), std::string("1"));
  }
  const Scaled top = scaled(x, alpha);
  const Scaled bottom = scaled(x, b.value);
  const XId r = x.quotient(alpha, b.value);
  const XId ratio = x.parameter_free(r) ? r : top.scale == bottom.scale ? x.quotient(top.rest, bottom.rest) : r;
  if (!x.parameter_free(ratio)) {
    return std::nullopt;
  }
  // a quotient by a bound that is 0 is 0 (a / 0 = 0): the bound must be positive where C is read. C's decimal is its
  // claim; its value orders the claims, exactly (below)
  const auto at = values.at(Bound{.value = ratio, .rule = "", .from = {}});
  if (lo && lo->positive && at) {
    if (const auto decimal = x.rounded_decimal(at->exact, digits, math::ExactExprs::Round::up)) {
      return std::pair(*at, decimal->text());
    }
  }
  return std::nullopt;
}

// Compare already certified decimal values, without pricing or certificate work.
bool improves(std::string_view offered, std::string_view kept, bool higher) {
  if (offered == kUnknown || offered == kept) {
    return false;
  }
  if (kept == kUnknown) {
    return true;
  }
  const auto candidate = math::RealBall::fromDecimal(offered);
  const auto previous = math::RealBall::fromDecimal(kept);
  return candidate && previous &&
         (higher ? arb_gt(candidate->raw(), previous->raw()) : arb_lt(candidate->raw(), previous->raw()));
}

// A tighter constant may begin later. The two proofs keep their own thresholds.
void keepProvedVerdicts(const compiler::VerdictReport &previous, compiler::VerdictReport &next) {
  if (next.bounded == compiler::kUnknown) {
    next.bounded = previous.bounded;
    next.witness = previous.witness;
  }
  if (next.tight == compiler::kUnknown) {
    next.tight = previous.tight;
    next.constant = previous.constant;
    next.tightFrom = previous.tightFrom;
    next.tightWitness = previous.tightWitness;
  } else if (previous.tight == "yes" && next.tight == "yes") {
    if (improves(next.constant, previous.constant, false)) {
      next.earlierTightClaims.push_back({.constant = previous.constant, .from = previous.tightFrom});
    } else {
      next.earlierTightClaims.push_back({.constant = std::move(next.constant), .from = std::move(next.tightFrom)});
      next.constant = previous.constant;
      next.tightFrom = previous.tightFrom;
    }
  }
  next.earlierTightClaims.insert(next.earlierTightClaims.end(), previous.earlierTightClaims.begin(),
                                 previous.earlierTightClaims.end());
}

} // namespace

void CertificatePublication::publish(compiler::CertificateReport next) {
  const auto offer = [](compiler::BoundReport &kept, compiler::BoundReport offered, bool higher) {
    const bool stronger = improves(offered.decimal, kept.decimal, higher);
    if (kept.at != offered.at || kept.expression != offered.expression || kept.rule != offered.rule ||
        kept.validFrom != offered.validFrom) {
      if (stronger || (kept.at == kUnknown && offered.at != kUnknown)) {
        // the other bounds' decimals shown before stay shown where the new list names them (a list cut before its
        // decimals were written), and a noted bound, which lists none, leaves the list as it was
        if (offered.also.empty()) {
          offered.also = std::move(kept.also);
        } else {
          for (compiler::AlsoReport &also : offered.also) {
            const auto before = std::ranges::find(kept.also, also.rule, &compiler::AlsoReport::rule);
            if (before != kept.also.end() && improves(before->decimal, also.decimal, higher)) {
              also.decimal = before->decimal;
            }
          }
        }
        kept = std::move(offered);
      }
      return;
    }
    if (stronger) {
      kept.decimal = std::move(offered.decimal);
    }
    if (kept.ball == kUnknown && offered.ball != kUnknown) {
      kept.ball = std::move(offered.ball);
    }
    for (auto &also : offered.also) {
      const auto previous = std::ranges::find(kept.also, also.rule, &compiler::AlsoReport::rule);
      if (previous == kept.also.end()) {
        kept.also.push_back(std::move(also));
      } else if (improves(also.decimal, previous->decimal, higher)) {
        previous->decimal = std::move(also.decimal);
      }
    }
  };
  offer(report_.lo, std::move(next.lo), true);
  offer(report_.hi, std::move(next.hi), false);
  if (improves(next.ratioLow, report_.ratioLow, true)) {
    report_.ratioLow = std::move(next.ratioLow);
  }
  if (improves(next.ratioHigh, report_.ratioHigh, false)) {
    report_.ratioHigh = std::move(next.ratioHigh);
  }
  keepProvedVerdicts(report_.verdicts, next.verdicts);
  if (next.verdicts.tried.empty()) {
    next.verdicts.tried = std::move(report_.verdicts.tried);
  }
  report_.verdicts = std::move(next.verdicts);
}

void CertificatePublication::publishNoted(const BoundValues &values, XId alpha, std::optional<int> digits) {
  for (const bool lower : {true, false}) {
    const std::optional<XId> value = values.strongestNotedValue(alpha, lower);
    if (!value || value == (lower ? chosenLo_ : chosenHi_)) {
      continue; // none noted, or the one certified() chose
    }
    compiler::BoundReport &shown = lower ? report_.lo : report_.hi;
    std::optional<BoundValues::NotedBound> noted = values.strongestNotedFor(alpha, lower, digits);
    if (!noted || (noted->bound.at == shown.at && noted->bound.expression == shown.expression &&
                   noted->bound.rule == shown.rule && noted->bound.validFrom == shown.validFrom)) {
      continue;
    }
    if (noted->ratio == kUnknown) {
      noted->bound.decimal = std::string(kUnknown); // a decimal is shown with its own end of the ratio, or not
    }
    if (noted->bound.decimal != kUnknown) {
      compiler::CertificateReport next;
      (lower ? next.lo : next.hi) = std::move(noted->bound);
      (lower ? next.ratioHigh : next.ratioLow) = std::move(noted->ratio);
      publish(std::move(next));
      continue;
    }
    // Without its digits it is shown only where no bound is shown with a decimal: what a smaller allowance shows,
    // every larger one shows, and a decimal is not given up for a stronger bound that has none yet.
    if (shown.decimal == kUnknown) {
      noted->bound.also = std::move(shown.also);
      shown = std::move(noted->bound);
    }
  }
}

Certified certified(BoundValues &values, Failures &failures, VerdictMemos &memos, const Facts &facts, XId alpha,
                    bool past, const std::set<std::string, std::less<>> &logParams, bool boxIsDomain, int digits,
                    CertificatePublication &publication) {
  math::ExactExprs &x = values.exact();
  Certified out;
  compiler::CertificateReport report;
  const Bound own{.value = alpha, .rule = "α", .from = {}};
  std::vector<Bound> his = facts.hi; // the class's results' α, and this one's
  his.push_back(own);
  const Bound &hi = his[(past ? std::nullopt : pick(values, his, Pick::least)).value_or(his.size() - 1)];
  report.hi = values.report(hi, past, false, digits);
  const std::optional<std::size_t> chosen = past ? std::nullopt : pick(values, facts.lo, Pick::greatest);
  if (chosen) {
    report.lo = values.report(facts.lo[*chosen], past, true, digits);
    // the others, the strongest first, up to the most the report lists (the witnesses and Ritz sets the headline beat)
    std::vector<const Bound *> others;
    for (std::size_t i = 0; i < facts.lo.size(); ++i) {
      if (i != *chosen) {
        others.push_back(&facts.lo[i]);
      }
    }
    marble::sort(others, [&](const Bound *a, const Bound *b) { return strongerAt(values, *a, *b, Pick::greatest); });
    for (std::size_t i = 0; i < others.size() && i < kMostAlso; ++i) {
      const Bound &bound = *others[i];
      const auto v = values.at(bound);
      report.lo.also.push_back(compiler::AlsoReport{
          .rule = bound.rule.text(),
          .decimal = v && v->positive ? values.lowerDecimal(bound, v->exact, digits).value_or(std::string(kUnknown))
                                      : std::string(kUnknown)});
    }
  }
  const auto a = past ? std::nullopt : values.at(own);
  const bool positiveNorm =
      report.lo.decimal != kUnknown && report.lo.decimal != "0" && !report.lo.decimal.starts_with('-');
  // r ∈ [α/hi, α/lo], each end rounded outward; a bound with no value at the size is reported unknown
  // (BoundValues::report)
  const auto ratio = [&](const Bound *b, math::ExactExprs::Round way) {
    const auto v = b != nullptr && !past ? values.at(*b) : std::nullopt;
    if (!a || !v || (!v->positive && !positiveNorm)) {
      return std::string(kUnknown); // α/0 has no value
    }
    const math::MeterScope scope(x.context(), math::ScopeKind::optional_read, x.context().work_left());
    if (!positiveNorm && x.is_zero(v->exact) != Truth::no) {
      return std::string(kUnknown);
    }
    return ratioDecimal(x, *a, *b, *v, way, digits).value_or(std::string(kUnknown));
  };
  report.ratioLow = ratio(&hi, math::ExactExprs::Round::down);
  // An upper bound's decimal is shown with its own end of the ratio, as a lower bound's is (below). Where a cut ended
  // the size's certificate after the decimal and before that end, the result's own α is the upper bound shown, whose
  // end is 1.
  if (report.ratioLow == kUnknown && a && &hi != &his.back() && report.hi.decimal != kUnknown &&
      x.context().meter_refused()) {
    report.hi = values.report(own, past, false, digits);
  }
  if (report.ratioLow == kUnknown && a && positiveNorm) {
    report.ratioLow = unitRatio(digits);
  }
  report.ratioHigh = ratio(chosen ? &facts.lo[*chosen] : nullptr, math::ExactExprs::Round::up);
  // a decimal is shown with its own bound's ratio where α has a value: the chosen bound's decimal, finished before a
  // cut that its ratio was not, is not shown beside an older bound's ratio
  if (chosen && a && report.lo.decimal != kUnknown && report.ratioHigh == kUnknown) {
    report.lo.decimal = std::string(kUnknown);
  }
  // nor its ratio without it where a cut ended the size's certificate before its decimal was finished
  if (chosen && report.lo.decimal == kUnknown && report.ratioHigh != kUnknown && x.context().meter_refused()) {
    report.ratioHigh = std::string(kUnknown);
  }
  // the invariant lo ≤ α, and lo ≤ every upper bound the class has (they bound the same σ₁), for every bound the facts
  // hold
  for (const Bound &b : facts.lo) {
    const auto v = a ? values.at(b) : std::nullopt;
    const auto exceeds = [&](const BoundValue &limit) {
      const std::optional<XId> modulus = b.squaredRitzPolynomial.empty() ? std::nullopt : values.ritzModulusAt(b);
      if (modulus) {
        if (v->enclosure && limit.enclosure) { // their enclosures, where those settle it
          if (v->enclosure->second <= limit.enclosure->first) {
            return false;
          }
          if (limit.enclosure->second < v->enclosure->first) {
            return true;
          }
        }
        const Truth within =
            math::sqrt_largest_root_bounded_by(x, b.squaredRitzPolynomial, values.names(),
                                               x.quotient(limit.exact, *modulus), math::RootBoundary::inclusive);
        if (within != Truth::unknown) {
          return within == Truth::no;
        }
      }
      return x.less(limit.exact, v->exact) == Truth::yes;
    };
    if (!out.violated && v && !compilerFault(CompilerFault::lo_above_alpha_unflagged) &&
        (exceeds(*a) || std::ranges::any_of(facts.hi, [&](const Bound &h) {
           const auto upper = values.at(h);
           return upper && exceeds(*upper);
         }))) {
      std::string size;
      for (const auto &[name, value] : values.names().params) {
        size += (size.empty() ? "" : ", ") + name + " = " + value.text();
      }
      out.violated = Certified::Violation{.size = size.empty() ? std::string("its one size") : std::move(size),
                                          .decimal = x.decimal(v->exact, digits),
                                          .rule = b.rule.text(),
                                          .alpha = x.decimal(a->exact, digits)};
    }
  }
  // Read each expression's growth once, with this compilation's fixed consts.
  const auto growthOf = [&](XId v) {
    return memos.growth.get(v, [&] {
      return failures.keep(x.growth_at_consts(v, &values.fixedNames(), logParams)).value_or(math::Growth::uncertified);
    });
  };
  compiler::VerdictReport &verdicts = report.verdicts;
  if (!chosen) {
    verdicts.tried.assign(Certifier::kRules.begin(), Certifier::kRules.end());
  } else {
    // tight where α/lo is a number for some lower bound (the reported one first, then the others: a bound valid only
    // from a size, which the reported one may have been dominated by below it), C the least such number
    std::vector<const Bound *> candidates{&facts.lo[*chosen]};
    for (const Bound &b : facts.lo) {
      if (&b != &facts.lo[*chosen]) {
        candidates.push_back(&b);
      }
    }
    std::optional<BoundValue> least;
    for (const Bound *b : candidates) {
      if (const auto rational = x.rational(b->value);
          rational && (rational->sign() <= 0 || (boxIsDomain && growthOf(alpha) == math::Growth::superpolylog))) {
        continue; // zero or a fixed positive bound cannot certify a growing ratio as bounded
      }
      std::optional<std::pair<BoundValue, std::string>> c = tightConstant(values, alpha, *b, digits);
      Thresholds where = b->from;
      if (!c) { // a rational function of one parameter: C above the limit, from an N₀
        const auto t = memos.tight.get({alpha, b->value}, [&] {
          return tightByLimit(x, failures, alpha, b->value, values.fixedNames(), &memos.products);
        });
        if (t) {
          if (const auto decimal = x.rounded_decimal(x.number(t->constant), digits, math::ExactExprs::Round::up)) {
            c = std::pair(numberValue(x, t->constant), decimal->text());
            where = laterOf(std::move(where), t->from);
          }
        }
      }
      if (!c) {
        continue;
      }
      if ((c->second == "1" || c->second == unitRatio(digits)) &&
          std::ranges::all_of(where, [&](const auto &threshold) {
            return threshold.second <= x.context().domain().minimum(threshold.first);
          })) {
        // The directed C reaches one, so this lower bound equals the norm throughout the domain.
        auto exact = b == &facts.lo[*chosen] ? report.lo : values.report(*b, past, true, digits);
        if (exact.decimal != kUnknown) {
          compiler::CertificateReport completed;
          completed.lo = std::move(exact);
          publication.publish(std::move(completed));
          publication.markExactNormOnDomain();
        }
      }
      compiler::TightClaimReport claim{.constant = std::move(c->second), .from = {}};
      for (const auto &[name, n0] : where) {
        claim.from.emplace_back(name, n0.text());
      }
      if (!least || below(x, c->first, *least) == Truth::yes) {
        least = c->first;
        verdicts.tight = "yes";
        claim.constant.swap(verdicts.constant);
        claim.from.swap(verdicts.tightFrom);
      }
      if (!claim.constant.empty()) {
        verdicts.earlierTightClaims.push_back(std::move(claim));
      }
    }
  }
  // not tight: an upper bound below α by more than any constant (no lower bound needed), where the box is the domain
  if (verdicts.tight == kUnknown && boxIsDomain) {
    for (const Bound &h : facts.hi) {
      if (ratioUnbounded(x, failures, alpha, h.value, values.fixedNames(), &memos.products)) {
        verdicts.tight = "no";
        verdicts.tightWitness = h.rule.text();
        break;
      }
    }
  }
  // a value's growth; a parameter factor that grows times a number decided positive (2^n·|z|, z a sum of roots of
  // unity: no form shows |z| bounded below) grows as the factor
  const auto grows = [&](XId v) {
    const math::Growth g = growthOf(v);
    if (g == math::Growth::superpolylog) {
      return g;
    }
    const Scaled parts = scaled(x, v);
    return growthOf(parts.scale) == math::Growth::superpolylog &&
                   x.less(x.number(math::Rational(0)), parts.rest) == Truth::yes
               ? math::Growth::superpolylog
               : g;
  };
  // not bounded where any lower bound grows faster than every polylog (the reported one first, as the witness); bounded
  // where any upper bound is polylog
  std::vector<const Bound *> los; // none where the box is not the domain: no witness of growth there
  if (chosen && boxIsDomain) {
    los.push_back(&facts.lo[*chosen]);
  }
  for (const Bound &b : boxIsDomain ? std::span<const Bound>(facts.lo) : std::span<const Bound>()) {
    if (!chosen || &b != &facts.lo[*chosen]) {
      los.push_back(&b);
    }
  }
  for (const Bound *b : los) {
    if (grows(b->value) == math::Growth::superpolylog) {
      verdicts.bounded = "no";
      verdicts.witness = b->rule.text();
      break;
    }
  }
  if (verdicts.bounded == kUnknown &&
      std::ranges::any_of(his, [&](const Bound &b) { return grows(b.value) <= math::Growth::polylog; })) {
    verdicts.bounded = "yes";
  }
  publication.chose(chosen ? std::optional(facts.lo[*chosen].value) : std::nullopt, hi.value);
  publication.publish(std::move(report));
  return out;
}

void discardRedundantTightClaims(compiler::ResultReport &member, const std::map<std::string, std::string> &minima) {
  if (std::ranges::none_of(member.certificates, [](const auto &c) { return !c.verdicts.earlierTightClaims.empty(); })) {
    return;
  }

  // Compare distinct family proofs, however many target rows discovered each one. Only thresholds strictly above
  // the family minima restrict the proof. Thresholds in the report are canonical decimal integers.
  using ThresholdList = decltype(compiler::TightClaimReport::from);
  struct FamilyClaim {
    std::string constant;
    ThresholdList restrictions;
    auto operator<=>(const FamilyClaim &) const = default;
  };
  struct Proof {
    std::optional<math::RealBall> constant;
    std::optional<std::size_t> earlierAt; // absent when a primary row already gives the proof
    ThresholdList originalFrom;
  };
  std::map<FamilyClaim, Proof> proofs;
  const auto record = [&](std::string_view constant, const ThresholdList &from, std::optional<std::size_t> earlierAt) {
    FamilyClaim claim{.constant = std::string(constant), .restrictions = {}};
    for (const auto &[name, value] : from) {
      if (llvm::StringRef(value).compare_numeric(minima.at(name)) > 0) {
        claim.restrictions.emplace_back(name, value);
      }
    }
    auto [it, added] = proofs.try_emplace(std::move(claim));
    if (added) {
      it->second.constant = math::RealBall::fromDecimal(it->first.constant);
      it->second.earlierAt = earlierAt;
      it->second.originalFrom = from;
    } else if (!earlierAt) {
      it->second.earlierAt.reset();
    }
  };
  for (std::size_t k = 0; k < member.certificates.size(); ++k) {
    auto &v = member.certificates[k].verdicts;
    if (v.tight == "yes") {
      record(v.constant, v.tightFrom, std::nullopt);
    }
    for (const auto &claim : v.earlierTightClaims) {
      record(claim.constant, claim.from, k);
    }
    v.earlierTightClaims.clear();
  }
  for (const auto &entry : proofs) {
    const auto &[claim, proof] = entry;
    if (!proof.earlierAt) {
      continue;
    }
    const auto covers = [&](const auto &other) {
      const auto &[otherClaim, otherProof] = other;
      if (&entry == &other ||
          (claim.constant != otherClaim.constant &&
           (!otherProof.constant || !proof.constant || !arb_le(otherProof.constant->raw(), proof.constant->raw())))) {
        return false;
      }
      // For equal guarantees prefer a primary row, then one spelling ("1" and "1.000000000" both denote one).
      if (otherClaim.restrictions == claim.restrictions && otherProof.constant && proof.constant &&
          arb_equal(otherProof.constant->raw(), proof.constant->raw()) && otherProof.earlierAt &&
          otherClaim.constant > claim.constant) {
        return false;
      }
      return std::ranges::all_of(otherClaim.restrictions, [&](const auto &threshold) {
        const auto at =
            std::ranges::lower_bound(claim.restrictions, threshold.first, {}, &ThresholdList::value_type::first);
        return at != claim.restrictions.end() && at->first == threshold.first &&
               llvm::StringRef(at->second).compare_numeric(threshold.second) >= 0;
      });
    };
    if (std::ranges::none_of(proofs, covers)) {
      member.certificates[*proof.earlierAt].verdicts.earlierTightClaims.push_back(
          {.constant = claim.constant, .from = proof.originalFrom});
    }
  }
}

} // namespace marble::certify
