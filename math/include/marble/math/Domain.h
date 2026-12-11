#pragma once

// A domain: parameters with integer minima k_p >= 0, which is all the decider uses; a parameter the domain does not
// name has minimum 0 (parameters are natural numbers). Its other constraints, expr >= bound for an expression in the
// parameters that is not a single parameter (Range (n − m): n − m >= 1; c^(n − m): n − m >= 0), are kept as written,
// for the procedures that need the domain itself rather than the box of its minima (a target, a witness, an
// existential verdict: the compiler's domainConstraints).

#include <cstdint>
#include <expected>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

#include "marble/math/Error.h"
#include "marble/math/Integer.h"

namespace marble::math {

class Domain {
public:
  struct Minimum {
    std::string param;
    Integer value;

    [[nodiscard]] auto fields() const { return std::tie(param, value); }
    friend bool operator==(const Minimum &a, const Minimum &b) { return a.fields() == b.fields(); }
  };
  struct Constraint {
    std::string expr; // a formula's text in the parameters
    Integer bound;

    [[nodiscard]] auto fields() const { return std::tie(expr, bound); }
    friend bool operator==(const Constraint &a, const Constraint &b) { return a.fields() == b.fields(); }
  };
  Domain() = default;

  // Constraints as text, comma-separated, each "lhs >= integer": a parameter's minimum where lhs is its name ("n >= 1,
  // N >= 2"), else a constraint kept as written ("0 - m + n >= 0"); the empty text is the empty domain.
  // With declarations, every parameter as written (including inside an expression) must name one of their minima.
  // With `visits`, the parse adds to it what it visited: each character it scans for the commas, each formula node of
  // an expression it reads, each name it looks up (among the declarations, the minima before it, the constraints
  // before it), and each comparison of the minima's sort. A count of work, the same in every run and on every
  // platform, for the tests that hold reading a domain to work linear in its text (CompileEntryTest.cpp).
  static std::expected<Domain, Error> parse(std::string_view text, const Domain *declarations = nullptr,
                                            std::uint64_t *visits = nullptr);

  // Raises the minimum of `param` to at least `value`; error.domain when value < 0, error.misuse for a name that is
  // not an identifier.
  std::expected<void, Error> require_at_least(std::string_view param, const Integer &value);

  // The minimum of `param`, 0 when the domain does not name it.
  [[nodiscard]] Integer minimum(std::string_view param) const;
  // The minima, sorted by parameter name in byte order.
  [[nodiscard]] std::span<const Minimum> minima() const { return minima_; }
  // The other constraints, in the order given, each once.
  [[nodiscard]] std::span<const Constraint> constraints() const { return constraints_; }
  // The domain as text, as parse reads it: the minima, then the constraints ("N >= 2, n >= 1, 0 - m + n >= 0").
  [[nodiscard]] std::string text() const;

  [[nodiscard]] auto fields() const { return std::tie(minima_, constraints_); }
  friend bool operator==(const Domain &a, const Domain &b) { return a.fields() == b.fields(); }

private:
  std::vector<Minimum> minima_;
  std::vector<Constraint> constraints_;
};

// An identifier: an ASCII letter, then letters, digits and `_`.
bool is_identifier(std::string_view name);

} // namespace marble::math
