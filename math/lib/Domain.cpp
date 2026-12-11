#include "marble/math/Domain.h"

#include <algorithm>
#include <format>
#include <optional>

#include "FormulaArena.h"
#include "Lexer.h"
#include "marble/math/Formula.h"
#include "marble/math/Sorting.h"

namespace marble::math {
namespace {

std::string_view trim(std::string_view text) {
  const std::size_t begin = text.find_first_not_of(" \t\n\r");
  if (begin == std::string_view::npos) {
    return {};
  }
  return text.substr(begin, text.find_last_not_of(" \t\n\r") - begin + 1);
}

std::expected<void, Error> check_minimum(std::string_view param, const Integer &value) {
  if (value.sign() < 0) {
    return fail(ErrorCode::domain, std::format("{} >= {}: parameters are natural numbers, so a minimum is at least 0",
                                               param, value.text()));
  }
  return {};
}

} // namespace

bool is_identifier(std::string_view name) {
  return !name.empty() && detail::is_letter(name.front()) &&
         std::ranges::all_of(name, [](char c) { return detail::is_letter(c) || detail::is_digit(c) || c == '_'; });
}

std::expected<Domain, Error> Domain::parse(std::string_view text, const Domain *declarations, std::uint64_t *visits) {
  std::uint64_t uncounted = 0;
  std::uint64_t &visited = visits != nullptr ? *visits : uncounted;
  Domain domain;
  if (trim(text).empty()) {
    return domain;
  }
  // the next comma outside parentheses and brackets (a constraint's formula may hold one: phase(n, 2), t[a, b])
  const auto nextComma = [&](std::size_t from) {
    int depth = 0;
    for (std::size_t i = from; i < text.size(); ++i) {
      ++visited;
      depth += (text[i] == '(' || text[i] == '[') ? 1 : (text[i] == ')' || text[i] == ']') ? -1 : 0;
      if (text[i] == ',' && depth == 0) {
        return i;
      }
    }
    return text.size();
  };
  ankerl::unordered_dense::set<std::string_view> declared;
  if (declarations) {
    for (const Minimum &minimum : declarations->minima()) {
      ++visited;
      declared.insert(minimum.param);
    }
  }
  const auto check_parameter = [&](std::string_view name) -> std::expected<void, Error> {
    ++visited;
    if (declarations && !declared.contains(name)) {
      return fail(
          ErrorCode::domain,
          std::format("undeclared parameter {}. Correct the name or declare the parameter in the domain", name));
    }
    return {};
  };
  ankerl::unordered_dense::map<std::string_view, std::size_t> minimum_indices;
  ankerl::unordered_dense::set<Constraint, decltype([](const Constraint &c) { return structural_hash(c); })> seen;
  for (std::size_t start = 0; start <= text.size();) {
    const std::size_t comma = nextComma(start);
    const std::string_view item = trim(text.substr(start, comma - start));
    start = comma + 1;
    if (item.empty()) {
      return fail(ErrorCode::parse, std::format("domain '{}': an empty constraint", text));
    }
    const std::size_t op = item.rfind(">=");
    const std::string_view lhs = op == std::string_view::npos ? std::string_view() : trim(item.substr(0, op));
    std::optional<Integer> value;
    if (!lhs.empty()) {
      if (std::expected<Integer, Error> read = Integer::from_decimal(trim(item.substr(op + 2))); read.has_value()) {
        value = *std::move(read);
      }
    }
    if (!value.has_value()) {
      return fail(ErrorCode::parse, std::format("domain constraint '{}' is not 'expression >= integer'", item));
    }
    if (is_identifier(lhs)) {
      MARBLE_RETURN_IF_ERROR(check_parameter(lhs));
      MARBLE_RETURN_IF_ERROR(check_minimum(lhs, *value));
      ++visited;
      const auto [it, inserted] = minimum_indices.try_emplace(lhs, domain.minima_.size());
      if (inserted) {
        domain.minima_.push_back({.param = std::string(lhs), .value = *std::move(value)});
      } else {
        Integer &minimum = domain.minima_[it->second].value;
        minimum = std::max(minimum, *value);
      }
      continue;
    }
    Formulas scratch;
    if (!parse_formula(scratch, lhs).has_value()) {
      return fail(ErrorCode::parse, std::format("domain constraint '{}': '{}' is not an expression", item, lhs));
    }
    visited += scratch.arena().entries.size();
    if (declarations) {
      // This arena holds just this expression. Check its parameter leaves even when parsing folded their
      // parent (e.g. p xor p) and the final root no longer reaches them.
      for (const auto &entry : scratch.arena().entries.own()) {
        if (entry.formula.op == FormulaOp::param) {
          MARBLE_RETURN_IF_ERROR(check_parameter(entry.formula.name));
        }
      }
    }
    Constraint c{.expr = std::string(lhs), .bound = *value};
    ++visited;
    if (seen.insert(c).second) {
      domain.constraints_.push_back(std::move(c));
    }
  }
  // The front end already writes names in order. Native requests can declare them in any order.
  visited += domain.minima_.size();
  if (!std::ranges::is_sorted(domain.minima_, {}, &Minimum::param)) {
    marble::sort(domain.minima_, [&](const Minimum &a, const Minimum &b) {
      ++visited;
      return a.param < b.param;
    });
  }
  return domain;
}

std::expected<void, Error> Domain::require_at_least(std::string_view param, const Integer &value) {
  if (!is_identifier(param)) {
    return fail(ErrorCode::misuse, std::format("'{}' is not a parameter name", param));
  }
  MARBLE_RETURN_IF_ERROR(check_minimum(param, value));
  const auto at = std::ranges::lower_bound(minima_, param, std::less<>(), &Minimum::param);
  if (at != minima_.end() && at->param == param) {
    at->value = std::max(at->value, value);
  } else {
    minima_.insert(at, Minimum{.param = std::string(param), .value = value});
  }
  return {};
}

Integer Domain::minimum(std::string_view param) const {
  const auto at = std::ranges::lower_bound(minima_, param, std::less<>(), &Minimum::param);
  if (at != minima_.end() && at->param == param) {
    return at->value;
  }
  return Integer(0);
}

std::string Domain::text() const {
  std::string out;
  for (const Minimum &minimum : minima_) {
    if (!out.empty()) {
      out += ", ";
    }
    out += minimum.param;
    out += " >= ";
    out += minimum.value.text();
  }
  for (const Constraint &c : constraints_) {
    out += out.empty() ? "" : ", ";
    out += c.expr;
    out += " >= ";
    out += c.bound.text();
  }
  return out;
}

} // namespace marble::math
