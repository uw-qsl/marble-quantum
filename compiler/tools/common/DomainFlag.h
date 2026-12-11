#pragma once

// --marble-domain for the tools whose driver parses the command line after the MLIR context exists (marble-reduce,
// marble-lsp-server), too late to set the dialect's domain; marble-opt instead reads the flag with llvm::cl before it
// builds anything. Here the flag is taken out of the arguments before the driver sees them, and its domain registered.
// A program carries its own domain as an attribute of marble.program and never needs the flag; only a module attribute
// outside a program does (test/attr-domain.mlir).

#include <expected>
#include <format>
#include <string>
#include <string_view>
#include <vector>

#include "marble/math/Domain.h"

namespace marble::tools {

// Parses a --marble-domain text into its minima, or the message of its first problem. A constraint on an expression
// is refused rather than ignored, since the deciders read nothing but the minima.
inline std::expected<math::Domain, std::string> domainFlag(std::string_view text) {
  std::expected<math::Domain, math::Error> domain = math::Domain::parse(text);
  if (!domain.has_value()) {
    return std::unexpected("--marble-domain: " + domain.error().message);
  }
  if (!domain->constraints().empty()) {
    return std::unexpected(std::format("--marble-domain: the flag states minima only, `name >= integer`, not {} >= {}",
                                       domain->constraints().front().expr, domain->constraints().front().bound.text()));
  }
  return *std::move(domain);
}

// Removes "--marble-domain=<text>", "-marble-domain=<text>" and the two-word form from `args` (the program name
// stays first) and parses the text. An empty domain if the flag is absent; the message of the first problem if its
// value is missing or is not a domain's text.
inline std::expected<math::Domain, std::string> takeDomainFlag(std::vector<char *> &args) {
  constexpr std::string_view flag = "marble-domain";
  std::string text;
  std::vector<char *> kept;
  for (std::size_t i = 0; i < args.size(); ++i) {
    std::string_view arg = args[i];
    arg.remove_prefix(arg.starts_with("--") ? 2 : arg.starts_with('-') ? 1 : 0);
    if (i == 0 || !arg.starts_with(flag) || (arg.size() > flag.size() && arg[flag.size()] != '=')) {
      kept.push_back(args[i]);
    } else if (arg.size() > flag.size()) {
      text = arg.substr(flag.size() + 1);
    } else if (i + 1 < args.size()) {
      text = args[++i];
    } else {
      return std::unexpected("--marble-domain: a domain's text is missing");
    }
  }
  args = std::move(kept);
  return domainFlag(text);
}

} // namespace marble::tools
