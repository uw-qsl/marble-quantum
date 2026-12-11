// The obligations report: the guards of the program's path conditions, each once with the index of the guard it sits
// within, then every site of the program in the order of its text, each naming the innermost guard of its path,
// as JSON with nothing that varies from run to run so reports can be compared exactly. One line each:
// {"guards": [
//   {"guard": "[N != 7]", "within": null},
//   {"guard": "[N != 6]", "within": 0}
// ], "obligations": [
//   {"location": ..., "state": "proved", "path": 1},
//   {"location": ..., "state": "proved", "path": 0}
// ]}

#include <format>
#include <optional>
#include <string>

#include "marble/Transforms/Obligations.h"
#include "llvm/Support/raw_ostream.h"

namespace marble::obligations {
namespace {

std::string quoted(std::string_view text) {
  std::string out = "\"";
  for (const char c : text) {
    switch (c) {
    case '"':
      out += "\\\"";
      break;
    case '\\':
      out += "\\\\";
      break;
    case '\n':
      out += "\\n";
      break;
    default:
      if (static_cast<unsigned char>(c) < 0x20) {
        out += std::format("\\u{:04x}", static_cast<unsigned>(c));
      } else {
        out += c;
      }
    }
  }
  return out + "\"";
}

// An index of the guards table, or null.
std::string indexOrNull(std::optional<std::size_t> index) {
  return index.has_value() ? std::to_string(*index) : "null";
}

std::string locationOf(mlir::Operation *op) {
  std::string out;
  llvm::raw_string_ostream stream(out);
  op->getLoc().print(stream);
  return out;
}

} // namespace

std::string reportJson(const Analysis &found) {
  std::string out = "{\"guards\": [";
  for (std::size_t i = 0; i < found.guards.size(); ++i) {
    out += std::format("{}\n  {{\"guard\": {}, \"within\": {}}}", i == 0 ? "" : ",", quoted(found.guards[i].text),
                       indexOrNull(found.guards[i].within));
  }
  out += found.guards.empty() ? "], \"obligations\": [" : "\n], \"obligations\": [";
  bool first = true;
  for (const Obligation &o : found.obligations) {
    out += first ? "\n" : ",\n";
    first = false;
    out += std::format("  {{\"location\": {}, \"code\": {}, \"convention\": {}, \"site\": {}, \"obligation\": {}, "
                       "\"state\": {}",
                       quoted(locationOf(o.op)), quoted(code(o.convention)), quoted(label(o.convention)),
                       quoted(o.site), quoted(o.requirement), quoted(name(o.state)));
    out += ", \"path\": " + indexOrNull(o.innermostGuard);
    if (o.state == State::witnessed) {
      out += ", \"witness\": {";
      for (std::size_t i = 0; i < o.witness.size(); ++i) {
        out += (i == 0 ? "" : ", ") + quoted(o.witness[i].first) + ": " + quoted(o.witness[i].second);
      }
      out += '}';
      if (o.byData) {
        out += ", \"by_data\": true";
      }
    }
    if (o.state == State::undecided && !o.reason.empty()) {
      out += ", \"reason\": " + quoted(o.reason);
    }
    if (o.state == State::refused && o.refusal.has_value()) {
      const math::Error &e = *o.refusal; // NOLINT(bugprone-unchecked-optional-access): checked above
      const std::optional<math::RefusalKind> kind = e.kind();
      out += R"(, "refusal": {"kind": )" + quoted(kind.has_value() ? math::name(*kind) : "");
      if (const std::optional<math::Resource> &resource = e.resource(); resource.has_value()) {
        out += ", \"resource\": " + quoted(resource->name);
        if (resource->used.has_value()) {
          out += std::format(", \"used\": {}", *resource->used);
        }
        out += std::format(", \"allowed\": {}", resource->allowed);
      }
      out += ", \"site\": " + quoted(e.site()) + ", \"message\": " + quoted(e.message) + "}";
    }
    out += '}';
  }
  return out + (first ? "]}\n" : "\n]}\n");
}

} // namespace marble::obligations
