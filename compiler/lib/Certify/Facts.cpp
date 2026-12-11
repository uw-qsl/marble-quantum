// The facts' bounds compared at one size (Facts.h): their values, which one a rule carries on, and which are
// needless.

#include "Certify/Facts.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <limits>
#include <tuple>

#include "Certify/Failures.h"
#include "marble/math/BudgetCuts.h"
#include "llvm/ADT/SmallVector.h"

#include "Construct/Construction.h"

namespace marble::certify {

mlir::LogicalResult certifyMatchedPiece(construct::MatchContext &context, const normalize::Env &env,
                                        construct::Leaf &leaf) {
  if (leaf.representedPiece && !(leaf.sigma1 && leaf.isometry && leaf.coisometry)) {
    const auto identity = context.queries.isIdentityOnSupport(*leaf.representedPiece, env);
    if (mlir::failed(identity)) {
      return mlir::failure();
    }
    leaf.sigma1 |=
        *identity && context.exact.equals(leaf.alpha, context.exact.number(math::Rational(1))) == math::Truth::yes;
    leaf.isometry |= *identity;
    leaf.coisometry |= *identity;
  }
  return mlir::success();
}

Derivation::Derivation(std::string text) {
  if (!text.empty()) {
    piece_ = std::make_shared<Piece>();
    piece_->before = std::move(text);
  }
}

Derivation::Derivation(const char *text) : Derivation(std::string(text)) {}

Derivation Derivation::around(std::string before, std::vector<Derivation> parts, std::string between,
                              std::string after) {
  Derivation out;
  out.piece_ = std::make_shared<Piece>();
  out.piece_->before = std::move(before);
  out.piece_->parts = std::move(parts);
  out.piece_->between = std::move(between);
  out.piece_->after = std::move(after);
  return out;
}

// The pieces this one's end may end wait on a list: one that no other derivation holds gives its parts to the list
// before it ends, so that its own end frees none and no end calls another's.
Derivation::Piece::~Piece() {
  std::vector<std::shared_ptr<Piece>> waiting;
  const auto taken = [&waiting](std::vector<Derivation> &from) {
    for (Derivation &part : from) {
      if (part.piece_ != nullptr) {
        waiting.push_back(std::move(part.piece_));
      }
    }
    from.clear();
  };
  taken(parts);
  while (!waiting.empty()) {
    const std::shared_ptr<Piece> piece = std::move(waiting.back());
    waiting.pop_back();
    if (piece.use_count() == 1) { // this list is its last owner
      taken(piece->parts);
    }
  }
}

std::string Derivation::text() const {
  std::string out;
  struct Frame {
    const Piece *piece;
    std::size_t next = 0; // the part to write next
  };
  std::vector<Frame> frames;
  if (piece_ != nullptr) {
    frames.push_back({.piece = piece_.get()});
    out += piece_->before;
  }
  while (!frames.empty()) {
    Frame &frame = frames.back();
    if (frame.next == frame.piece->parts.size()) {
      out += frame.piece->after;
      frames.pop_back();
      continue;
    }
    const Derivation &part = frame.piece->parts[frame.next];
    out += frame.next++ == 0 ? "" : frame.piece->between;
    if (part.piece_ != nullptr) {
      out += part.piece_->before;
      frames.push_back({.piece = part.piece_.get()}); // `frame` is not used after this
    }
  }
  return out;
}

Thresholds laterOf(Thresholds from, const Thresholds &other) {
  for (const auto &[name, least] : other) {
    auto [at, made] = from.try_emplace(name, least);
    if (!made && at->second < least) {
      at->second = least;
    }
  }
  return from;
}

bool Facts::hasExactNormOnDomain() const {
  return std::ranges::any_of(lo, [&](const Bound &lower) {
    return lower.from.empty() && std::ranges::any_of(hi, [&](const Bound &upper) {
             return upper.from.empty() && upper.value == lower.value;
           });
  });
}

bool holdsAt(const Bound &b, const math::Names &target) {
  return std::ranges::all_of(b.from, [&](const auto &threshold) {
    const auto value = target.params.find(threshold.first);
    return value != target.params.end() && !(value->second < threshold.second);
  });
}

namespace {

// A ball's ends, exactly.
std::pair<math::Dyadic, math::Dyadic> endsOf(const math::RealBall &ball) {
  return {math::Dyadic::lower_end(ball), math::Dyadic::upper_end(ball)};
}

// A closed value's enclosure is the real part of its ball, which holds it: a bound is real by the rule that made it (a
// bound on σ₁), so its ball's imaginary part need only hold 0 (a Ritz value over three vectors is a cubic's real root,
// whose form passes through complex numbers). Its sign is proved: by its exact rational, else by a ball of it whose
// real part's lower end is positive. A ball that holds 0 proves no sign, whatever its midpoint (a reverse triangle's
// lo(A) − α(B) can be negative with a positive midpoint); such a bound is not positive.
std::optional<BoundValue> readValue(math::ExactExprs &x, math::XId value) {
  if (!x.closed(value)) {
    return std::nullopt;
  }
  const std::optional<std::pair<math::RealBall, math::RealBall>> ball = x.complex_ball(value);
  const std::optional<math::Rational> rational = x.rational(value);
  return BoundValue{.exact = value,
                    .positive = rational ? rational->sign() > 0 : x.encloses_positive_real(value),
                    .enclosure = ball ? std::optional(endsOf(ball->first)) : std::nullopt};
}

} // namespace

math::Truth below(const math::ExactExprs &x, const BoundValue &a, const BoundValue &b) {
  if (a.exact == b.exact) {
    return math::Truth::no;
  }
  if (a.enclosure && b.enclosure) {
    if (a.enclosure->second < b.enclosure->first) {
      return math::Truth::yes;
    }
    if (b.enclosure->second <= a.enclosure->first) {
      return math::Truth::no;
    }
  }
  const std::optional<math::Rational> p = x.rational(a.exact);
  const std::optional<math::Rational> q = p ? x.rational(b.exact) : std::nullopt;
  if (p && q) { // two numbers, by their digits
    return *p < *q ? math::Truth::yes : math::Truth::no;
  }
  // values that agree past their enclosures, most often one value in two forms (two Ritz sets that both span the
  // range): their exact order is not asked, since proving the equality of two such forms can cost more than the
  // certificate it serves (seconds for two forms of σ₁ at N = 2^100)
  return math::Truth::unknown;
}

BoundValue numberValue(math::ExactExprs &x, const math::Rational &q) {
  // a dyadic q is exact at as many bits as its numerator has; another is rounded at its numerator's and denominator's
  const auto bits = static_cast<long>(std::max<std::uint64_t>(2, q.numerator().bits() + q.denominator().bits()));
  return BoundValue{.exact = x.number(q), .positive = q.sign() > 0, .enclosure = endsOf(math::RealBall::of(q, bits))};
}

std::optional<BoundValue> BoundValues::at(const Bound &b) {
  if (!holdsAt(b, names())) {
    return std::nullopt; // below its threshold there (a character at a frequency the size has not)
  }
  if (const auto found = memo_.find(b.value.value); found != memo_.end()) {
    return found->second;
  }
  const math::BudgetCuts cuts(x_.context());
  const auto answer = [&]() -> std::optional<BoundValue> {
    const math::MeterScope scope(x_.context(), math::ScopeKind::optional_read, x_.context().work_left());
    const auto value = x_.at(b.value, names(), math::Powers::open);
    if (!value && math::implementation_fault(value.error().code)) {
      failures_.note(value.error());
    }
    const auto known = value && !scope.refusal() ? readValue(x_, *value) : std::nullopt;
    return scope.refusal() ? std::nullopt : known;
  }();
  if (!cuts.seen()) {
    memo_.emplace(b.value.value, answer);
  }
  return answer;
}

void BoundValues::noteBound(const Bound &bound, bool lower) {
  const auto value = at(bound);
  if (!value || !value->positive) { // α/0 has no value
    return;
  }
  llvm::DenseMap<std::uint32_t, std::size_t> &strongest = lower ? strongestLowerFor_ : strongestUpperFor_;
  std::optional<std::size_t> place; // in noted_, once it is the strongest for a result
  for (const std::uint32_t alpha : alphas_) {
    const auto priced = memo_.find(alpha); // seeded: its value at the size, none where past a budget there
    if (priced == memo_.end() || !priced->second) {
      continue;
    }
    const auto best = strongest.find(alpha);
    if (best != strongest.end() &&
        !strongerAt(*this, bound, noted_[best->second].bound, lower ? Pick::greatest : Pick::least)) {
      continue;
    }
    if (!place) {
      noted_.push_back(Noted{.bound = bound, .value = *value});
      place = noted_.size() - 1;
    }
    strongest[alpha] = *place;
  }
}

std::optional<math::XId> BoundValues::strongestNotedValue(math::XId alpha, bool lower) const {
  const llvm::DenseMap<std::uint32_t, std::size_t> &strongest = lower ? strongestLowerFor_ : strongestUpperFor_;
  const auto best = strongest.find(alpha.value);
  return best == strongest.end() ? std::nullopt : std::optional(noted_[best->second].bound.value);
}

std::optional<math::XId> BoundValues::lowerAt(math::XId alpha) const {
  const auto best = strongestLowerFor_.find(alpha.value);
  return best == strongestLowerFor_.end() ? std::nullopt : std::optional(noted_[best->second].value.exact);
}

std::optional<BoundValues::NotedBound> BoundValues::strongestNotedFor(math::XId alpha, bool lower,
                                                                      std::optional<int> digits) const {
  const llvm::DenseMap<std::uint32_t, std::size_t> &strongest = lower ? strongestLowerFor_ : strongestUpperFor_;
  const auto best = strongest.find(alpha.value);
  if (best == strongest.end()) {
    return std::nullopt;
  }
  const Noted &noted = noted_[best->second];
  if (!digits) {
    return NotedBound{.bound = reportWith(noted.bound, noted.value, std::string(compiler::kUnknown))};
  }
  const math::MeterScope scope(x_.context(), math::ScopeKind::optional_read, x_.context().work_left());
  NotedBound out{
      .bound = reportWith(
          noted.bound, noted.value,
          lower ? lowerDecimal(noted.bound, noted.value.exact, *digits).value_or(std::string(compiler::kUnknown))
                : x_.decimal(noted.value.exact, *digits, math::ExactExprs::Round::up))};
  const auto priced = memo_.find(alpha.value);
  if (out.bound.decimal != compiler::kUnknown && priced != memo_.end() && priced->second) {
    out.ratio = ratioDecimal(x_, *priced->second, noted.bound, noted.value,
                             lower ? math::ExactExprs::Round::up : math::ExactExprs::Round::down, *digits)
                    .value_or(std::string(compiler::kUnknown));
  }
  return out;
}

namespace {

// The domain's minima (the facts were derived on it) with b's thresholds, the later of each, as text.
std::vector<std::pair<std::string, std::string>> thresholdsOf(const math::ExactExprs &x, const Bound &b) {
  Thresholds from;
  for (const math::Domain::Minimum &m : x.context().domain().minima()) {
    if (m.value.sign() > 0) {
      from.emplace(m.param, m.value);
    }
  }
  std::vector<std::pair<std::string, std::string>> out;
  for (const auto &[name, least] : laterOf(std::move(from), b.from)) {
    out.emplace_back(name, least.text());
  }
  return out;
}

} // namespace

compiler::BoundReport BoundValues::reportWith(const Bound &b, const BoundValue &v, std::string decimal) const {
  compiler::BoundReport out{.expression = x_.text(b.value), .rule = b.rule.text(), .validFrom = thresholdsOf(x_, b)};
  out.at = x_.text(v.exact);
  out.decimal = std::move(decimal);
  if (const std::optional<math::RealBall> ball = x_.real_ball(v.exact)) {
    if (std::optional<std::string> text = enclosureText(*ball)) {
      out.ball = *std::move(text);
    }
  }
  return out;
}

compiler::BoundReport BoundValues::report(const Bound &b, bool past, bool lower, int digits) {
  const auto v = past ? std::nullopt : at(b);
  if (!v || (lower && !v->positive)) {
    return compiler::BoundReport{
        .expression = x_.text(b.value), .rule = b.rule.text(), .validFrom = thresholdsOf(x_, b)};
  }
  const math::MeterScope scope(x_.context(), math::ScopeKind::optional_read, x_.context().work_left());
  return reportWith(b, *v,
                    lower ? lowerDecimal(b, v->exact, digits).value_or(std::string(compiler::kUnknown))
                          : x_.decimal(v->exact, digits, math::ExactExprs::Round::up));
}

std::optional<math::XId> BoundValues::ritzModulusAt(const Bound &b) const {
  if (!b.ritzModulus) {
    return x_.number(math::Rational(1));
  }
  const std::expected<math::XId, math::Error> modulus = x_.at(*b.ritzModulus, names(), math::Powers::open);
  return modulus && x_.less(x_.number(math::Rational(0)), *modulus) == math::Truth::yes ? std::optional(*modulus)
                                                                                        : std::nullopt;
}

std::optional<std::string> BoundValues::lowerDecimal(const Bound &b, math::XId at, int digits) const {
  const std::optional<math::XId> modulus = b.squaredRitzPolynomial.empty() ? std::nullopt : ritzModulusAt(b);
  if (modulus) {
    if (const auto rounded =
            x_.rounded_decimal_sqrt_largest_root(at, b.squaredRitzPolynomial, *modulus, names(), digits)) {
      return rounded->text();
    }
  }
  const std::optional<math::RoundedDecimal> rounded = x_.rounded_decimal(at, digits, math::ExactExprs::Round::down);
  return rounded ? std::optional(rounded->text()) : std::nullopt;
}

void BoundValues::seed(math::XId value, std::optional<BoundValue> priced) {
  if (priced && !priced->enclosure) { // a priced α's real ball, which its pricing read
    if (const std::optional<math::RealBall> ball = x_.real_ball(priced->exact)) {
      priced->enclosure = endsOf(*ball);
    }
  }
  alphas_.insert(value.value);
  auto [at, inserted] = memo_.try_emplace(value.value, priced);
  if (!inserted && priced && (!at->second || (!at->second->positive && priced->positive))) {
    at->second = std::move(priced);
  }
}

std::optional<std::size_t> pick(BoundValues &values, const std::vector<Bound> &bounds, Pick want) {
  // the verdicts' growth reads every bound, not only this one
  std::optional<std::size_t> out;
  for (std::size_t b = 0; b < bounds.size(); ++b) {
    const auto v = values.at(bounds[b]);
    if (v && (want == Pick::least || v->positive) && (!out || strongerAt(values, bounds[b], bounds[*out], want))) {
      out = b;
    }
  }
  return out;
}

bool strongerAt(BoundValues &values, const Bound &a, const Bound &b, Pick want) {
  const auto va = values.at(a);
  const auto vb = values.at(b);
  const bool aKnown = va && (want == Pick::least || va->positive);
  const bool bKnown = vb && (want == Pick::least || vb->positive);
  if (!aKnown || !bKnown) {
    return aKnown;
  }
  const math::ExactExprs &x = values.exact();
  return (want == Pick::greatest ? below(x, *vb, *va) : below(x, *va, *vb)) == math::Truth::yes;
}

bool dominates(BoundValues &values, const Bound &by, const Bound &b) {
  if (!std::ranges::all_of(by.from, [&](const auto &threshold) {
        const auto at = b.from.find(threshold.first);
        return at != b.from.end() && !(at->second < threshold.second);
      })) {
    return false;
  }
  if (b.value == by.value) {
    return true;
  }
  const auto mine = values.at(b);
  const auto theirs = mine && mine->positive ? values.at(by) : std::nullopt;
  // `by` stands in for b only where it is a lower bound itself, its sign proved too
  return theirs && theirs->positive && below(values.exact(), *theirs, *mine) == math::Truth::no;
}

std::string unitRatio(int digits) { return std::format("{:.{}f}", 1.0, digits - 1); }

namespace {

// An enclosure's end's significant digits: as many as tell any two doubles apart, so that an end that rounding wrote on
// its safe side keeps its text. One unit of the last digit is less than the space between two doubles: an end moves
// outward by less than one double.
constexpr int kEnclosureDigits = std::numeric_limits<double>::max_digits10;
// printf's %g writes a decimal whose exponent of ten is at least this, and less than its digits, without an exponent.
constexpr int kLeastFixedExponent = -4;

// One end of an enclosure: its exact value rounded `way` (down, toward −∞, or up) to kEnclosureDigits significant
// digits, written as %.17g writes a decimal (its trailing zeros dropped; an exponent where |end| < 10^−4 or ≥ 10^17).
std::string enclosureEndText(double end, math::DecimalRounding way) {
  const std::optional<math::Rational> exact = math::Rational::of_double(end);
  if (!exact || exact->is_zero()) {
    return std::format("{:.{}g}", end, kEnclosureDigits); // an infinite end, or a zero (−0 too), is its own text
  }
  const bool negative = exact->sign() < 0;
  const math::Rational magnitude = math::abs(*exact);
  const math::Integer ten(10);
  // its exponent of ten, 10^exponent ≤ |end| < 10^(exponent + 1): its numerator's digits less its denominator's, or
  // one less
  auto exponent = static_cast<std::int64_t>(magnitude.numerator().text().size()) -
                  static_cast<std::int64_t>(magnitude.denominator().text().size());
  if (math::times_prime_power(magnitude, ten, -exponent) < math::Rational(1)) {
    --exponent;
  }
  // its leading digits, the last rounded outward: the magnitude up for an upper end above 0 or a lower end below it
  const math::Rational leading = math::times_prime_power(magnitude, ten, kEnclosureDigits - 1 - exponent);
  math::Integer digits = math::floor(leading);
  if ((way == math::DecimalRounding::up) != negative && !leading.is_integer()) {
    digits += math::Integer(1);
  }
  std::string text = digits.text();
  if (text.size() > static_cast<std::size_t>(kEnclosureDigits)) { // rounded up to the next power of ten
    text.pop_back();
    ++exponent;
  }
  while (text.back() == '0') {
    text.pop_back();
  }
  if (exponent < kLeastFixedExponent || exponent >= kEnclosureDigits) { // d.ddde±XX
    if (text.size() > 1) {
      text.insert(1, ".");
    }
    text += std::format("e{}{:02}", exponent < 0 ? '-' : '+', exponent < 0 ? -exponent : exponent);
  } else if (exponent < 0) { // 0.000ddd
    text = "0." + std::string(static_cast<std::size_t>(-exponent - 1), '0') + text;
  } else if (const auto units = static_cast<std::size_t>(exponent) + 1; text.size() > units) { // ddd.ddd
    text.insert(units, ".");
  } else { // an integer: ddd000
    text.append(units - text.size(), '0');
  }
  return negative ? "-" + text : text;
}

} // namespace

std::string enclosureText(std::pair<double, double> enclosure) {
  return std::format("[{}, {}]", enclosureEndText(enclosure.first, math::DecimalRounding::down),
                     enclosureEndText(enclosure.second, math::DecimalRounding::up));
}

std::optional<std::string> enclosureText(const math::RealBall &ball) {
  const auto [lower, upper] = endsOf(ball);
  const double lo = lower.to_double(math::Dyadic::Round::down);
  const double hi = upper.to_double(math::Dyadic::Round::up);
  return std::isfinite(lo) && std::isfinite(hi) ? std::optional(enclosureText(std::pair(lo, hi))) : std::nullopt;
}

std::optional<std::string> ratioDecimal(math::ExactExprs &x, const BoundValue &alpha, const Bound &b,
                                        const BoundValue &value, math::ExactExprs::Round way, int digits) {
  if (alpha.exact == value.exact) {
    return unitRatio(digits);
  }
  // a Ritz value's, where it is no rational: from the enclosure of the ratio; a rational one (5, as √25) takes the
  // exact quotient's route, as the same value of another bound does, so that one value has one decimal
  if (!b.squaredRitzPolynomial.empty() && !x.rational(value.exact)) {
    if (const std::optional<math::RealBall> ratio = x.ratio_ball(alpha.exact, value.exact)) {
      const math::Dyadic end =
          way == math::ExactExprs::Round::up ? math::Dyadic::upper_end(*ratio) : math::Dyadic::lower_end(*ratio);
      if (const std::optional<math::Rational> rational = end.rational(x.context().budget().number_bits)) {
        const std::optional<math::RoundedDecimal> rounded = x.rounded_decimal(x.number(*rational), digits, way);
        return rounded ? std::optional(rounded->text()) : std::nullopt;
      }
    }
  }
  const std::optional<math::RoundedDecimal> rounded =
      x.rounded_decimal(x.quotient(alpha.exact, value.exact), digits, way);
  return rounded ? std::optional(rounded->text()) : std::nullopt;
}

} // namespace marble::certify
