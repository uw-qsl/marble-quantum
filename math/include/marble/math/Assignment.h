#pragma once

// An Assignment gives integer values to parameters and variables, for evaluate and the decider's witnesses.

#include <expected>
#include <span>
#include <string_view>
#include <vector>

#include "marble/math/Error.h"
#include "marble/math/FunctionRef.h"
#include "marble/math/Ids.h"
#include "marble/math/Integer.h"
#include "marble/math/Rational.h"

namespace marble::math {

class Assignment {
public:
  struct Entry {
    SymbolId symbol;
    Integer value;
  };

  // Sets the value of `symbol`, replacing an earlier one.
  void set(SymbolId symbol, Integer value);
  // The value of `symbol`, or nullptr when it has none.
  [[nodiscard]] const Integer *find(SymbolId symbol) const;
  // The entries in the order they were first set: deterministic, independent of ids.
  [[nodiscard]] std::span<const Entry> entries() const { return entries_; }

private:
  std::vector<Entry> entries_;
};

// The value of a table lookup tbl[index]: the callback returns the entry, or 0 when the index is not a value
// of the table's index type.
using TableLookup = FunctionRef<std::expected<Rational, Error>(std::string_view table, std::span<const Integer> index)>;

} // namespace marble::math
