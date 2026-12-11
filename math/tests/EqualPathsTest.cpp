// Each fast path of equal (EqualPaths.h) against the reference, the canonical forms compared, on random pairs of
// formulas: sums and products of weighted comparisons, numbers, shared subformulas, both summand orders, and scopes
// where the point that refutes lies outside a comparison's support or outside the scope. Every fast path must answer
// some pair, and every answer must be the reference's, in both orders.

#include <algorithm>
#include <array>
#include <cstdint>
#include <format>
#include <functional>
#include <initializer_list>
#include <map>
#include <random>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

#include "EqualPaths.h"
#include "TestUtil.h"
#include "marble/math/Formula.h"
#include "marble/math/Scope.h"

namespace marble::math {
namespace {

using detail::EqualPath;
using testing::value_or_fail;

// A domain and the extents of x and y: where the point gives x and y values inside the comparisons' supports, outside
// them (Range 3), and where an extent can be at most 0 on the domain's minima (no value at the point).
struct Setting {
  std::string_view domain;
  std::string_view extent;
};
constexpr std::array<Setting, 4> kSettings = {
    Setting{.domain = "N >= 5", .extent = "N"}, Setting{.domain = "N >= 1048576", .extent = "N"},
    Setting{.domain = "N >= 1", .extent = "3"}, Setting{.domain = "N >= 1, m >= 1", .extent = "N - m"}};

class Pairs {
public:
  explicit Pairs(std::uint32_t seed) : random_(seed) {}

  // Two formulas from one of the shapes each path reads.
  std::pair<std::string, std::string> next() {
    switch (below(6)) {
    case 0: { // a sum of weighted comparisons, its summands reordered or one weight replaced
      const std::string comparison = pick(kComparisons);
      std::vector<std::string> weights;
      for (std::size_t m = 0, count = 2 + below(2); m < count; ++m) {
        weights.push_back(weight());
      }
      std::vector<std::string> other = weights;
      if (below(2) == 0) {
        std::shuffle(other.begin(), other.end(), random_);
      } else {
        other[below(other.size())] = weight();
      }
      return {sum(comparison, weights), sum(comparison, other)};
    }
    case 1: { // the same, one side joined under the comparison
      const std::string comparison = pick(kComparisons);
      const std::string first = weight();
      const std::string second = weight();
      return {sum(comparison, {first, second}), comparison + " * ((" + first + ") + (" + second + "))"};
    }
    case 2: { // a product, its factors reordered, respelled or one replaced
      std::vector<std::string> factors;
      for (std::size_t m = 0, count = 2 + below(3); m < count; ++m) {
        factors.push_back(pick(kFactors));
      }
      std::vector<std::string> other = factors;
      const std::size_t change = below(3);
      if (change == 0) {
        std::shuffle(other.begin(), other.end(), random_);
      } else if (change == 1) {
        for (std::string &factor : other) {
          factor = respelled(factor);
        }
      } else {
        other[below(other.size())] = pick(kFactors);
      }
      return {product(factors), product(other)};
    }
    case 3: { // a product of factors at least 1 against a number
      std::vector<std::string> factors;
      for (std::size_t m = 0, count = 1 + below(3); m < count; ++m) {
        factors.push_back(pick(kAtLeastOne));
      }
      return {product(factors), pick(kNumbers)};
    }
    case 4: { // a shared term added on both sides, or added and taken away on one
      const std::string shared = product({pick(kFactors), pick(kFactors)});
      const std::string left = weight() + " * " + pick(kComparisons);
      return {left + " + " + shared, below(2) == 0 ? shared + " + " + left : left};
    }
    default: { // a product and itself plus a constant, the prime of the point among the constants
      const std::string shared = product({pick(kFactors), pick(kFactors)});
      return {shared, "(" + shared + ") + " + pick(kNumbers)};
    }
    }
  }

private:
  static constexpr std::array<std::string_view, 6> kComparisons = {"[$x < $y]", "[$y < $x]", "[$x == $y]",
                                                                   "[$x == 0]", "[$x < 3]",  "(1 - [$y < 2])"};
  static constexpr std::array<std::string_view, 10> kWeights = {"N", "(N + 1)",   "2",    "$y",      "($y + 1)",
                                                                "3", "($x + 17)", "(-2)", "$x * $y", "($y + 5)"};
  static constexpr std::array<std::string_view, 8> kFactors = {"($x + 17)", "($y + 1)", "(N - $x)",  "(2 * $y + 1)",
                                                               "N",         "3",        "($x + $y)", "($x + 1) ^ 2"};
  static constexpr std::array<std::string_view, 5> kAtLeastOne = {"($x + 2)", "($y + 3)", "(N + 1)", "2", "($x + 1)"};
  static constexpr std::array<std::string_view, 5> kNumbers = {"0", "1", "2", "30", "2305843009213693951"};

  std::size_t below(std::size_t n) { return std::uniform_int_distribution<std::size_t>(0, n - 1)(random_); }
  template <std::size_t Size> std::string pick(const std::array<std::string_view, Size> &pool) {
    return std::string(pool[below(Size)]);
  }
  std::string weight() { return below(3) == 0 ? pick(kWeights) + " * " + pick(kWeights) : pick(kWeights); }
  static std::string sum(const std::string &comparison, const std::vector<std::string> &weights) {
    std::string out;
    for (const std::string &part : weights) {
      out += std::format("{}{} * {}", out.empty() ? "" : " + ", part, comparison);
    }
    return out;
  }
  static std::string product(const std::vector<std::string> &factors) {
    std::string out;
    for (const std::string &factor : factors) {
      out += (out.empty() ? "" : " * ") + factor;
    }
    return out;
  }
  // A factor written apart: its sum's terms swapped, or scaled by 2 with the product's 1/2 left out (a different
  // product, which the reference tells).
  std::string respelled(const std::string &factor) {
    static const std::map<std::string, std::string, std::less<>> apart = {{"($x + 17)", "(17 + $x)"},
                                                                          {"($y + 1)", "(1 + $y)"},
                                                                          {"(N - $x)", "(-$x + N)"},
                                                                          {"($x + $y)", "($y + $x)"},
                                                                          {"(2 * $y + 1)", "(1 + 2 * $y)"}};
    const auto found = apart.find(factor);
    if (found == apart.end()) {
      return factor;
    }
    return below(4) == 0 ? "2 * " + found->second : found->second;
  }

  std::mt19937 random_;
};

TEST(EqualPaths, EveryFastPathAnswersAsTheCanonicalFormsDoInBothOrders) {
  std::map<EqualPath, std::size_t> answered;
  for (std::uint32_t seed = 1; seed <= 600; ++seed) {
    const Setting &setting = kSettings.at(seed % kSettings.size());
    Context ctx(testing::domain_of(setting.domain));
    Formulas formulas;
    const PolyId extent = value_or_fail(ctx.parse(setting.extent));
    const Scope scope({{.name = "x", .extents = {extent}}, {.name = "y", .extents = {extent}}});
    Pairs pairs(seed);
    const auto [left, right] = pairs.next();
    const ExprId a = value_or_fail(parse_formula(formulas, left));
    const ExprId b = value_or_fail(parse_formula(formulas, right));
    const bool reference = value_or_fail(detail::equal_canonical_forms(ctx, formulas, a, b, scope));
    for (const auto &[first, second, text] : {std::tuple{a, b, std::format("{} against {}", left, right)},
                                              std::tuple{b, a, std::format("{} against {}", right, left)}}) {
      const detail::EqualAnswer answer = value_or_fail(detail::equal_answer(ctx, formulas, first, second, scope));
      ++answered[answer.path];
      EXPECT_EQ(answer.equal, reference) << detail::path_name(answer.path) << (answer.cancelled ? ", cancelled" : "")
                                         << ": " << text << " on " << setting.domain;
    }
  }
  for (const EqualPath path : {EqualPath::same_factors, EqualPath::point, EqualPath::product_past_number,
                               EqualPath::normal_products, EqualPath::comparison_products}) {
    EXPECT_GT(answered[path], 0U) << detail::path_name(path) << " answered no pair";
  }
}

} // namespace
} // namespace marble::math
