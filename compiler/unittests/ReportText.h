#pragma once

// A report's numbers read from their text in a test. std::sto* aborts the run on a text that is no number ("unknown",
// where no value is known, as under a fault: interval-even-power crashed the compile tests),
// exceptions being off. Here such a text is the test's failure, and its value NaN or 0, which the test's comparisons
// then read: a test fails, never the run.

#include <charconv>
#include <cstdint>
#include <limits>
#include <string_view>
#include <system_error>

#include <gtest/gtest.h>

namespace marble {

inline double reportDecimal(std::string_view text) {
  double out = 0;
  const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), out);
  if (error != std::errc() || end != text.data() + text.size()) {
    ADD_FAILURE() << "a decimal of the report is no number: '" << text << "'";
    return std::numeric_limits<double>::quiet_NaN();
  }
  return out;
}

template <class T = std::uint64_t> T reportInteger(std::string_view text) {
  T out = 0;
  const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), out);
  if (error != std::errc() || end != text.data() + text.size()) {
    ADD_FAILURE() << "an integer of the report is no number: '" << text << "'";
    return 0;
  }
  return out;
}

} // namespace marble
