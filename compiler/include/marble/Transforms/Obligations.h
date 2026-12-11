#pragma once

// The obligations of a program: every place its formulas can reach one of
// the conventions (s / 0 = 0, log 0 = 0, a negative power, a shift by a negative amount, a bit position outside the
// operand, a lookup outside its table, a division or reduction by 0, parity of a negative) is a site, and each site has
// an obligation: the convention is not reached at any point of the domain where the site's path condition holds. An
// obligation ends in one of four states (proved, witnessed, undecided, refused), and the report lists them all.

#include <cstddef>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "marble/Dialect/Marble/MarbleOps.h"
#include "marble/math/Error.h"
#include "marble/math/Rational.h"

namespace marble::obligations {

// The conventions, one site each.
enum class Convention : std::uint8_t {
  zeroDenominator,    // s / d: d != 0
  logZero,            // log(d): d != 0
  zeroBasePower,      // s ^ e, a number power: e >= 0 or s != 0
  negativeIndexPower, // c ^ e, an Index power: e >= 0, or c is 1 or -1
  divZero,            // e div m: m != 0
  modZero,            // e mod m: m != 0
  phaseZero,          // phase(e, m): m != 0
  negativeShift,      // e << k, e >> k: k >= 0
  bitPosition,        // bit(e, k): 0 <= k < the width of e's range
  maskPosition,       // a mask 1 << k with e under xor or &: 0 <= k < the width of e's range
  lookupOutside,      // tbl[e]: e is a value of the table's index type
  negativeParity,     // parity(e): e >= 0
};

enum class State : std::uint8_t { proved, witnessed, undecided, refused };

// A point of the domain: the parameters, then the indices (`$i`), each with its value, quoted.
using Witness = std::vector<std::pair<std::string, std::string>>;

// The code of a convention: shift, position, zero, modulus, lookup or parity.
std::string_view code(Convention convention);
// The convention as it is written: "s / 0 = 0", "e div 0 = 0", ...
std::string_view label(Convention convention);
std::string_view name(State state);

// A guard of the program's path conditions, listed once: its bracket as the program writes it, and the
// index of the guard it sits within, the next one outward (always an earlier entry of the table), none for an outermost
// one. A path condition is a guard and every guard it sits within: [N != 7] (within none), then [N != 6] (within 0),
// make the path [N != 7] and [N != 6] of the guard at index 1. The paths of a program share their outer guards, so the
// table grows with the guards written, not with how deep they nest.
struct Guard {
  std::string text;
  std::optional<std::size_t> within;
};

struct Obligation {
  std::string band; // for a lookup: the site written under the guard that bounds it
  Convention convention = Convention::zeroDenominator;
  mlir::Operation *op = nullptr; // the term the site is in, whose location is the site's
  std::string site;              // the site's formula, as text
  std::string requirement;       // what must hold: "i - j != 0"
  // the path condition, by the index of its innermost guard in the guards table; none where no guard holds the site
  std::optional<std::size_t> innermostGuard;
  State state = State::undecided;
  Witness witness;               // for a witnessed site: parameters and indices, quoted
  bool byData = false;           // witnessed with the values given, and not without them (compile's policy)
  std::string reason;            // for an undecided one, what keeps it so
  std::vector<std::string> ends; // for a witnessed one, the polynomials a bound must make at least 0
  std::string suggestion;        // for a witnessed one, the least bound of a parameter that proves it
  std::string guard; // for a witnessed one, a bracket the program can write that keeps it from being reached
  std::optional<math::Error> refusal; // for a refused one, the budget (the refusal's shape)
};

// The obligations of a program in the order of its text, and the guards their path conditions are made of.
struct Analysis {
  std::vector<Guard> guards;
  std::vector<Obligation> obligations;
};

// The brackets of the path condition whose innermost guard is `innermostGuard`, outermost first: [N != 7], [N != 6].
std::vector<std::string> pathCondition(std::span<const Guard> guards, std::optional<std::size_t> innermostGuard);

// What the values are, at eval and compile: an obligation that depends on a const's value or a scalar table's
// entries is undecided at check, decided where they are given.
struct Options {
  bool data = false; // read the scalar tables' entries
  std::map<std::string, math::ExprId>
      consts;        // the consts' values, closed numbers of the dialect's formulas (parseConst)
  std::string bound; // a domain constraint added to the program's: "n >= 3"
};

// The obligations of `program`, in the order of its text. failure() after a diagnostic when the program cannot be read.

// The policy: a witnessed obligation is an error (a lookup, and only that, a warning that shows the band as a
// guard); an undecided or refused one is a warning, an error when `strict`; a proved one is silent. `exploratory` turns
// the errors back into warnings, for exploratory work. `compile` is compile's policy:
// a site witnessed only with the values given, a const's or a scalar table's entries, is a warning, an error when
// `strict`, and the encoding is still produced; check reports such a site undecided, eval an error.
struct Policy {
  bool strict = false;
  bool exploratory = false;
  bool compile = false;
};

// Whether an obligation is an error under the policy, a warning, or nothing.
enum class Severity : std::uint8_t { none, warning, error };
Severity severity(const Obligation &obligation, const Policy &policy);

// The diagnostic of one obligation: its code, the convention, the site and the requirement, the path condition (read
// from `guards`), the witness or the reason or the budget (the refusal shape); a lookup's message ends with the band
// written as a guard.
std::string message(const Obligation &obligation, std::span<const Guard> guards);

// Emits the diagnostic of each obligation that is not proved, at its term, under the policy; true when one is an error.
bool emitDiagnostics(const Analysis &found, const Policy &policy);

// analyze, then the diagnostics under the policy: the report, and whether one is an error. failure() after a
// diagnostic at the program (a refusal while reading it, a broken rule).
struct Checked {
  std::string report;
  bool failed = false;
  bool rejected = false;        // an error without `strict` too: a site witnessed, which check rejects (compile stops)
  std::uint64_t sites = 0;      // the sites found
  std::uint64_t pathGuards = 0; // the guards put into path conditions, each once however shared (a statistic)
  std::uint64_t pathSteps = 0;  // the guards looked at to build and index them: the work of the paths (a statistic)
  // the shared paths looked at to list each guard once: the work of the guards table (a statistic)
  std::uint64_t guardTableSteps = 0;
  std::uint64_t pathReads = 0; // the guards read by the proofs that need a site's whole path (a statistic)
  std::uint64_t mathSteps =
      0; // the steps of marble_math's meter: the witness points tried, the decisions (a statistic)
};
mlir::FailureOr<Checked> check(ProgramOp program, const Options &options, const Policy &policy);

// The report: each guard once, then every site, as JSON, the same bytes for the same program (no address, no time, no
// order but the program's).
std::string reportJson(const Analysis &found);

// The obligations a closed value reaches by itself (1 / (1 - 1), log(1 - 1)), found and decided by the same analysis
// as a program's: that of a program whose one entry is `value`, a formula of `context`'s formulas. failure() after a
// diagnostic.
mlir::FailureOr<Analysis> obligationsOfValue(mlir::MLIRContext &context, math::ExprId value);

// One const's value, an exact number as a program writes it: an integer, a fraction n/d of integers or an exact
// decimal (0.3, -1.25), each read under the compilation's budget (its bits); or an expression of numbers and the
// number functions (sqrt(2) / 3, 1/10 + 2 * im, phase(1, 8)), read by marble_math's formula reader. The value as a
// closed formula of `context`'s formulas, which names no variable, parameter, const or table, and a Value: each
// literal a decimal or n/d. A value that reaches a convention of the total arithmetic itself (1/0, 1/(1 - 1),
// log(1 - 1)) is refused (obligationsOfValue); failure with a message.
std::expected<math::ExprId, std::string> parseConst(mlir::MLIRContext &context, std::string_view name,
                                                    std::string_view value);
// The consts of the `consts` option, "c=1/2, d=phase(1, 8)", its items split at the commas outside parentheses:
// failure with a message.
std::expected<std::map<std::string, math::ExprId>, std::string> parseConsts(mlir::MLIRContext &context,
                                                                            std::string_view text);

} // namespace marble::obligations
