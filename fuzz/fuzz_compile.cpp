// libFuzzer target: the whole compiler (compiler::compile), from a program to its report and circuits. The input is a
// line of target sizes, `n=3,m=4` (each parameter's value; empty for a program with none), a line of the consts'
// values, `c=1/2` (likewise), then the program in the marble dialect's text, as marblec reads it. Property: any input
// compiles, or is rejected or refused with a diagnostic, and never crashes, hangs or leaks. The seeds are the corpus's
// programs at their least sizes (fuzz/compile-seeds, written by tools/compile_seeds.py).

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

#include "marble/compiler/Entry.h"

namespace {

// Small limits on steps, a value's size, a construction's plan and the gates keep each input fast and make every
// refusal path reachable.
constexpr marble::math::Budget kBudget{.compilation_steps = 2'000'000,
                                       .value_size = 20'000,
                                       .construction_plan_size = 20'000,
                                       .circuit_gates = std::uint64_t{1} << 12U};

} // namespace

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t *data, std::size_t size) {
  std::string_view in(reinterpret_cast<const char *>(data), size); // NOLINT: libFuzzer's bytes
  // Reads the next line's comma-separated name=value pairs; a malformed pair is passed on for the compiler to reject.
  const auto pairs = [&](const auto &add) {
    const std::size_t line = in.find('\n');
    if (line == std::string_view::npos) {
      return false;
    }
    for (std::string_view rest = in.substr(0, line); !rest.empty();) {
      const std::size_t comma = rest.find(',');
      const std::string_view pair = rest.substr(0, comma);
      const std::size_t equals = pair.find('=');
      add(std::string(pair.substr(0, equals)),
          equals == std::string_view::npos ? std::string() : std::string(pair.substr(equals + 1)));
      rest = comma == std::string_view::npos ? std::string_view() : rest.substr(comma + 1);
    }
    in.remove_prefix(line + 1);
    return true;
  };
  marble::compiler::CompileRequest request;
  if (!pairs([&](std::string name, std::string value) { request.targets[name].push_back(std::move(value)); }) ||
      !pairs([&](std::string name, std::string value) { request.consts[name] = std::move(value); })) {
    return 0;
  }
  static_cast<void>(marble::compiler::compile(in, request, kBudget));
  return 0;
}
