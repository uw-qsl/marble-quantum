// libFuzzer target: marble_math's text reader. Properties: any input is read or rejected with a diagnostic, never
// crashes; and what is read prints to a text that reads back as the same id and prints the same. A broken property
// aborts, which libFuzzer reports as a finding.

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string_view>
#include <utility>

#include "marble/math/Context.h"

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t *data, std::size_t size) {
  using namespace marble::math;
  // The first byte, when present, picks a domain, so that powers like 2^(n - 1) are read too.
  std::string_view text(reinterpret_cast<const char *>(data), size);
  Domain domain;
  if (!text.empty() && (static_cast<unsigned char>(text.front()) & 1U) != 0) {
    domain = *Domain::parse("n >= 1, N >= 2, M >= 1");
  }
  if (!text.empty()) {
    text.remove_prefix(1);
  }
  // Small limits keep inputs fast and reach every refusal path; text_size stays the default so what is read can be
  // printed.
  const Budget budget{.compilation_steps = 50'000, .value_size = 2'000, .number_bits = 1U << 12U};
  Context ctx(domain, budget);
  const std::expected<PolyId, Error> read = ctx.parse(text);
  if (!read.has_value()) {
    if (read.error().code == ErrorCode::internal || read.error().code == ErrorCode::misuse) {
      std::abort(); // a bug: a rejection is parse, domain or budget_exceeded
    }
    return 0;
  }
  const std::string printed = ctx.text(*read);
  if (printed.starts_with("<not printed: ")) { // past the text budget: a refusal
    return 0;
  }
  const std::expected<PolyId, Error> again = ctx.parse(printed, ctx.sort(*read)); // the text, read as its sort
  if (!again.has_value() && again.error().code == ErrorCode::budget_exceeded) {
    // The compilation's one budget ran out on the second reading; the text must still read back in a fresh Context.
    Context fresh(std::move(domain));
    const std::expected<PolyId, Error> alone = fresh.parse(printed, ctx.sort(*read));
    if (!alone.has_value() || fresh.text(*alone) != printed || fresh.internal_error().has_value()) {
      std::abort();
    }
    return 0;
  }
  if (!again.has_value() || *again != *read || ctx.text(*again) != printed || ctx.internal_error().has_value()) {
    std::abort();
  }
  return 0;
}
