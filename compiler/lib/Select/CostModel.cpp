#include "CostModel.h"

#include <algorithm>
#include <charconv>
#include <format>

#include "marble/Circuit/Count.h"
#include "marble/math/Denotation.h"

namespace marble::select {
namespace {

constexpr std::string_view kModels = "the cost models are t+r (the default), t@ε and clifford+t@ε, ε the accuracy of "
                                     "each rotation's synthesis, an exact decimal such as 1e-10 or a fraction n/d, in "
                                     "(0, 1)";

bool digits(std::string_view text) {
  return !text.empty() && std::ranges::all_of(text, [](char c) { return c >= '0' && c <= '9'; });
}

std::string epsilonOutsideDomain(std::string_view text) {
  return std::format("ε = {} is not in (0, 1), where a synthesis approximates a rotation", text);
}

// Reads ε as written. The decimal stays as digits and a net exponent until its domain and the work are checked.
std::expected<std::optional<math::Rational>, std::string> readEpsilon(std::string_view text,
                                                                      const math::Context &context) {
  using Out = std::optional<math::Rational>;
  const auto past = [](const math::Error &e) { return std::unexpected("ε: " + e.message); };
  const math::Budget &budget = context.budget();
  if (const std::size_t slash = text.find('/'); slash != std::string_view::npos) {
    if (!digits(text.substr(0, slash)) || !digits(text.substr(slash + 1))) {
      return Out();
    }
    const std::expected<math::Integer, math::Error> n = math::Integer::from_decimal(text.substr(0, slash), budget);
    const std::expected<math::Integer, math::Error> d = math::Integer::from_decimal(text.substr(slash + 1), budget);
    if (!n || !d) {
      return past(n ? d.error() : n.error());
    }
    if (const auto work =
            context.spend_gcds(math::SaturatingCount(1), n->bits(), d->bits(), "reducing a synthesis accuracy");
        !work) {
      return past(work.error());
    }
    std::expected<math::Rational, math::Error> q = math::Rational::fraction(*n, *d);
    return q ? Out(*std::move(q)) : Out();
  }

  const std::size_t e = text.find_first_of("eE");
  const std::string_view mantissa = text.substr(0, e);
  const std::size_t point = mantissa.find('.');
  const std::string_view whole = mantissa.substr(0, point);
  const std::string_view places = point == std::string_view::npos ? std::string_view() : mantissa.substr(point + 1);
  if ((!digits(whole) && !whole.empty()) || (!digits(places) && !places.empty()) || (whole.empty() && places.empty())) {
    return Out();
  }
  std::uint64_t exponent = 0;
  bool negative = false;
  bool exponentOverflow = false;
  if (e != std::string_view::npos) {
    std::string_view tail = text.substr(e + 1);
    negative = tail.starts_with('-');
    tail.remove_prefix(negative || tail.starts_with('+') ? 1 : 0);
    if (!digits(tail)) {
      return Out();
    }
    exponentOverflow =
        std::from_chars(tail.data(), tail.data() + tail.size(), exponent).ec == std::errc::result_out_of_range;
  }

  const std::size_t firstWhole = whole.find_first_not_of('0');
  const std::size_t firstPlace = places.find_first_not_of('0');
  if ((firstWhole == std::string_view::npos && firstPlace == std::string_view::npos) ||
      (exponentOverflow && !negative)) {
    return std::unexpected(epsilonOutsideDomain(text));
  }
  if (exponentOverflow) {
    const auto error = math::over_resource("math.value-bits", math::knobName(math::Knob::number_bits), std::nullopt,
                                           budget.number_bits, "the decimal scale exceeds the numeric bit allowance");
    return past(error.error());
  }
  const std::size_t significantFrom = firstWhole == std::string_view::npos ? whole.size() + firstPlace : firstWhole;
  const std::size_t significantThrough =
      firstPlace == std::string_view::npos ? whole.find_last_not_of('0') : whole.size() + places.find_last_not_of('0');
  const std::size_t significantDigits = significantThrough - significantFrom + 1;
  const math::Integer written = math::Integer::from_natural(exponent);
  const math::Integer shift = (negative ? -written : written) - math::Integer::from_natural(significantThrough + 1) +
                              math::Integer::from_natural(whole.size());
  // A positive d-digit integer times 10^shift is below 1 precisely when d + shift <= 0.
  if (shift + math::Integer::from_natural(significantDigits) > math::Integer(0)) {
    return std::unexpected(epsilonOutsideDomain(text));
  }

  std::string digitsToRead;
  if (significantFrom < whole.size()) {
    digitsToRead += whole.substr(significantFrom, significantDigits);
  }
  if (significantThrough >= whole.size()) {
    digitsToRead += places.substr(significantFrom > whole.size() ? significantFrom - whole.size() : 0,
                                  significantDigits - digitsToRead.size());
  }
  const auto value = math::Integer::from_decimal(digitsToRead, budget);
  if (!value) {
    return past(value.error());
  }
  const auto scale = math::denotation::pow(math::Integer(10), -shift, context);
  if (!scale) {
    return past(scale.error());
  }
  if (const auto work =
          context.spend_gcds(math::SaturatingCount(1), value->bits(), scale->bits(), "reducing a synthesis accuracy");
      !work) {
    return past(work.error());
  }
  return Out(*math::Rational::fraction(*value, *scale));
}

} // namespace

math::Integer synthesisT(const math::Rational &epsilon) {
  // 3·log₂(q/p) ≤ m ⟺ q³ ≤ p³·2^m for ε = p/q; with bits(q³) = A and bits(p³) = B, q³/p³ lies in (2^(A−B−1),
  // 2^(A−B+1)), so m is A − B or A − B + 1, found from A − B − 1 up by exact comparisons
  const math::Integer p = epsilon.numerator();
  const math::Integer q = epsilon.denominator();
  const math::Integer a = q * q * q;
  const math::Integer b = p * p * p;
  std::uint64_t m = a.bits() > b.bits() ? a.bits() - b.bits() - 1 : 0;
  while (b * math::power2(m) < a) {
    ++m;
  }
  return math::Integer(static_cast<std::int64_t>(m));
}

std::expected<CostModel, std::string> CostModel::parse(std::string_view name, const math::Budget &budget) {
  const std::size_t at = name.find('@');
  const std::string_view model = name.substr(0, at);
  CostModel out;
  if (model == "t+r") {
    if (at != std::string_view::npos) {
      return std::unexpected(std::format("the cost model t+r takes no ε (`{}`): {}", name, kModels));
    }
    out.name_ = std::string(model);
    return out;
  }
  if (model == "t") {
    out.kind_ = Kind::tAtEpsilon;
  } else if (model == "clifford+t") {
    out.kind_ = Kind::cliffordTAtEpsilon;
  } else {
    return std::unexpected(std::format("unknown cost model `{}`: {}", name, kModels));
  }
  if (at == std::string_view::npos || at + 1 == name.size()) {
    return std::unexpected(
        std::format("the cost model {}@ε needs ε, the accuracy of each rotation's synthesis ({}@1e-10, for example)",
                    model, model));
  }
  const std::string_view text = name.substr(at + 1);
  const math::Context context(math::Domain(), budget);
  if (const auto work = context.spend_ops(math::SaturatingCount(text.size()), "reading a synthesis accuracy"); !work) {
    return std::unexpected("the cost model: ε: " + work.error().message);
  }
  std::expected<std::optional<math::Rational>, std::string> read = readEpsilon(text, context);
  if (!read) {
    return std::unexpected(std::format("the cost model `{}`: {}", name, read.error()));
  }
  if (!*read) {
    return std::unexpected(std::format(
        "the cost model `{}`: ε is an exact decimal (1e-10, 0.001) or a fraction n/d, not `{}`", name, text));
  }
  const math::Rational &epsilon = **read;
  if (epsilon.sign() <= 0 || !(epsilon < math::Rational(1))) {
    return std::unexpected(std::format("the cost model `{}`: {}", name, epsilonOutsideDomain(text)));
  }
  const auto bits = std::max(epsilon.numerator_bits(), epsilon.denominator_bits());
  if (const auto work =
          context.spend_products(math::SaturatingCount(4), bits, 3 * bits, "pricing a synthesis accuracy");
      !work) {
    return std::unexpected(std::format("the cost model `{}`: ε: {}", name, work.error().message));
  }
  const math::Integer m = synthesisT(epsilon);
  out.name_ = std::string(name);
  out.epsilon_ = std::move(*read).value();
  out.rotationT_ = m;
  const bool clifford = out.kind_ == Kind::cliffordTAtEpsilon;
  // T_eff = T + m·R; every gate: T_eff, C and each rotation's own Cliffords (its normal form's, Count.h)
  out.weightR_ = clifford ? m + circuit::rotationCliffords(m) : m;
  out.weightC_ = math::Integer(clifford ? 1 : 0);
  return out;
}

std::optional<math::Integer> CostModel::rotationCliffords() const {
  if (!countsCliffords() || !rotationT_) {
    return std::nullopt;
  }
  return circuit::rotationCliffords(*rotationT_);
}

math::Integer CostModel::cost(const math::Integer &t, const math::Integer &r, const math::Integer &c) const {
  return (weightT_ * t) + (weightR_ * r) + (weightC_ * c);
}

std::expected<math::XId, math::Error> CostModel::cost(math::ExactExprs &x, math::XId t, math::XId r,
                                                      std::optional<math::XId> c) const {
  if (countsCliffords() && !c.has_value()) {
    return math::internal_error(std::format("The cost model {} counts Cliffords and needs 1 Cliffords' expression, "
                                            "received 0",
                                            name()));
  }
  // the weighted resources, omitting a weight of 1 and any resource of weight 0, so t+r stays T + R
  std::vector<math::XId> terms;
  const auto weigh = [&](const math::Integer &w, math::XId e) {
    if (!w.is_zero()) {
      terms.push_back(w == math::Integer(1) ? e : x.mul(x.number(math::Rational(w)), e));
    }
  };
  weigh(weightT_, t);
  weigh(weightR_, r);
  if (c.has_value() && countsCliffords()) {
    weigh(weightC_, *c);
  }
  return x.add(terms);
}

std::string CostModel::measure() const {
  const auto weighed = [](const math::Integer &w, std::string_view name) {
    return w == math::Integer(1) ? std::string(name) : std::format("{}·{}", w.text(), name);
  };
  std::string out = weighed(weightT_, "T");
  out += countsCliffords() ? " + " + weighed(weightC_, "C") : std::string();
  return out + " + " + weighed(weightR_, "R");
}

} // namespace marble::select
