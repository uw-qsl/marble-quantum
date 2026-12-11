// The names of the files a compilation writes (CircuitFiles.h).

#include "CircuitFiles.h"

#include <algorithm>
#include <cctype>
#include <climits>
#include <cstdint>
#include <format>
#include <limits>
#include <map>
#include <string_view>
#include <utility>

namespace marble::compiler::detail {
namespace {

// A file name's room: the file system's limit on one name (NAME_MAX; Windows' headers have none, and its limit on a
// path component is the same 255). A target's name leaves room for a headline's part and the unitary file's suffix,
// the longest a headline's files add (`.cost.unitary.qasm`).
#ifdef NAME_MAX
constexpr std::size_t kNameMax = NAME_MAX;
#else
constexpr std::size_t kNameMax = 255;
#endif
constexpr std::string_view kCircuitSuffix = ".qasm";
constexpr std::string_view kUnitarySuffix = ".unitary.qasm";
constexpr std::string_view kCostPart = ".cost";
constexpr std::string_view kFrontierPart = ".frontier-";
constexpr std::size_t kStemMax = kNameMax - kCostPart.size() - kUnitarySuffix.size();

// A value past the digits a 64-bit integer holds, as a name writes it: scientific, to a double's significant digits
// (2^1000 is 1.07150860718626e301); the digest after a shortened name keeps two such targets apart.
std::string shortValue(std::string_view value) {
  constexpr std::size_t kWordDigits = std::numeric_limits<std::uint64_t>::digits10 + 1;
  constexpr std::size_t kSignificant = std::numeric_limits<double>::digits10;
  if (value.size() <= kWordDigits ||
      !std::ranges::all_of(value, [](unsigned char c) { return std::isdigit(c) != 0; })) {
    return std::string(value);
  }
  return std::format("{}.{}e{}", value[0], value.substr(1, kSignificant - 1), value.size() - 1);
}

// FNV-1a, 64 bits (its published offset basis and prime): the same name in every transport and on every platform.
std::uint64_t digest(std::string_view text) {
  constexpr std::uint64_t kOffsetBasis = 0xcbf29ce484222325ULL;
  constexpr std::uint64_t kPrime = 0x100000001b3ULL;
  std::uint64_t h = kOffsetBasis;
  for (const unsigned char c : text) {
    h = (h ^ c) * kPrime;
  }
  return h;
}

std::string joined(const std::map<std::string, std::string> &target, std::string (*write)(std::string_view)) {
  std::string out;
  for (const auto &[name, value] : target) {
    out += std::format("{}{}={}", out.empty() ? "" : ",", name, write(value));
  }
  return out;
}

std::string written(std::string_view value) { return std::string(value); }

// The target's digest alone, `target-3f0c...`: the name of a target past the room any other name leaves.
std::string digestName(const std::map<std::string, std::string> &target) {
  return std::format("target-{:016x}", digest(joined(target, written)));
}

// A target's name before its circuits' parts: `m=2,n=5`, `program` for a program with no parameter. A name past the
// room (a size given as a 302-digit integer) writes its long values short and adds its full name's digest:
// `N=1.07150860718626e301-3f0c...`; past even that (many such parameters), the digest alone.
std::string targetName(const std::map<std::string, std::string> &target) {
  const std::string full = joined(target, written);
  if (full.size() <= kStemMax) {
    return full.empty() ? "program" : full;
  }
  const std::string stem = std::format("{}-{:016x}", joined(target, shortValue), digest(full));
  return stem.size() <= kStemMax ? stem : digestName(target);
}

// A circuit's own part of its files' names (CircuitFiles.h): none, `.cost` or `.frontier-k`.
std::string ownPart(const Report &report, const CircuitReport &circuit) {
  if (circuit.headline == costHeadline(report)) {
    return std::string(kCostPart);
  }
  if (circuit.headline.starts_with(kFrontierMark)) {
    return std::format("{}{}", kFrontierPart, std::string_view(circuit.headline).substr(kFrontierMark.size()));
  }
  return {};
}

} // namespace

std::vector<std::optional<CircuitFiles>> circuitFiles(const Report &report) {
  std::vector<std::string> stems;
  stems.reserve(report.targets.size());
  for (const auto &target : report.targets) {
    stems.push_back(targetName(target));
  }
  std::vector<std::optional<CircuitFiles>> out(report.circuits.size());
  std::map<std::pair<std::size_t, std::string>, std::size_t> namesakes; // a target's part, the circuits named so far
  for (std::size_t i = 0; i < report.circuits.size(); ++i) {
    const CircuitReport &circuit = report.circuits[i];
    if (circuit.target >= stems.size()) {
      continue;
    }
    std::string part = ownPart(report, circuit);
    if (const std::size_t before = namesakes[{circuit.target, part}]++; before > 0) {
      part += std::format("-{}", before + 1);
    }
    const std::string &stem = stems[circuit.target];
    const std::string name = stem.size() + part.size() + kUnitarySuffix.size() <= kNameMax
                                 ? stem
                                 : digestName(report.targets[circuit.target]);
    out[i] = CircuitFiles{.circuit = name + part + std::string(kCircuitSuffix),
                          .unitary = name + part + std::string(kUnitarySuffix)};
  }
  return out;
}

} // namespace marble::compiler::detail
