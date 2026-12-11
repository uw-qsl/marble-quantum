// libFuzzer target: the #marble.poly attribute parser, reached through MLIR's parser on
//   module attributes {marble.x = #marble.poly<"...">} {}
// with the input as the string. Properties: any input parses or is rejected with a diagnostic, never crashes, and a
// parsed attribute prints and parses back to the same attribute. The dialect has one budget for the whole compilation,
// so the second parse may find it spent; then the printed module must read back, and print the same, in a context of
// its own under a fresh budget of the same size, unless that refuses it too. The budget is small because a text can
// be far larger than its value (a text has no sharing).

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <format>
#include <optional>
#include <string>

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/Parser/Parser.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/raw_ostream.h"

#include "marble/Dialect/Marble/MarbleDialect.h"

namespace {

// The bytes as the body of an MLIR string literal, so that any byte sequence reaches the attribute parser: printable
// characters as they are, the rest as \XX.
std::string escaped(const std::uint8_t *data, std::size_t size) {
  std::string out;
  for (std::size_t i = 0; i < size; ++i) {
    const std::uint8_t c = data[i];
    if (c >= 0x20 && c < 0x7F && c != '"' && c != '\\') {
      out += static_cast<char>(c);
    } else {
      out += std::format("\\{:02X}", c);
    }
  }
  return out;
}

} // namespace

// Small limits keep inputs fast and reach every refusal path; text_size stays the default so the round trip can
// print what it parsed.
constexpr marble::math::Budget kBudget{.compilation_steps = 50'000, .value_size = 2'000, .number_bits = 1U << 12U};

// Puts the context's marble dialect under kBudget, which must be set before the dialect's Context exists.
void load(mlir::MLIRContext &context) {
  if (mlir::failed(context.getOrLoadDialect<marble::MarbleDialect>()->setBudget(kBudget))) {
    std::abort();
  }
}

// The module `source` parsed in a fresh context and printed: empty if rejected, nullopt if the budget refused it.
std::optional<std::string> reprinted(const std::string &source) {
  mlir::DialectRegistry registry;
  marble::registerMarbleDialect(registry);
  mlir::MLIRContext context(registry, mlir::MLIRContext::Threading::DISABLED);
  load(context);
  bool refused = false;
  const mlir::ScopedDiagnosticHandler quiet(&context, [&](mlir::Diagnostic &d) {
    refused = refused || llvm::StringRef(d.str()).contains("(the budget)");
    return mlir::success();
  });
  mlir::OwningOpRef<mlir::ModuleOp> module = mlir::parseSourceString<mlir::ModuleOp>(source, &context);
  std::string printed;
  if (module) {
    llvm::raw_string_ostream stream(printed);
    module->print(stream);
  } else if (refused) {
    return std::nullopt;
  }
  return printed;
}

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t *data, std::size_t size) {
  mlir::DialectRegistry registry;
  marble::registerMarbleDialect(registry);
  mlir::MLIRContext context(registry, mlir::MLIRContext::Threading::DISABLED);
  load(context);
  const mlir::ScopedDiagnosticHandler quiet(&context, [](mlir::Diagnostic &) { return mlir::success(); });
  const std::string source = "module attributes {marble.x = #marble.poly<\"" + escaped(data, size) + "\">} {}";
  mlir::OwningOpRef<mlir::ModuleOp> module = mlir::parseSourceString<mlir::ModuleOp>(source, &context);
  if (!module) {
    return 0;
  }
  std::string printed;
  llvm::raw_string_ostream stream(printed);
  module->print(stream);
  if (printed.find("<not printed: ") != std::string::npos) { // past the text budget: a refusal
    return 0;
  }
  mlir::OwningOpRef<mlir::ModuleOp> again = mlir::parseSourceString<mlir::ModuleOp>(printed, &context);
  if (!again) {
    if (const std::optional<std::string> back = reprinted(printed); back.has_value() && *back != printed) {
      std::abort();
    }
    return 0;
  }
  if ((*again)->getAttr("marble.x") != (*module)->getAttr("marble.x")) {
    std::abort();
  }
  return 0;
}
