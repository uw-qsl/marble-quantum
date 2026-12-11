// The entry points that create symbols: parameters, variables, powers and opaque operations, each checked and interned
// so equal symbols share one id. An opaque operation's folds live in Opaque.cpp, binders in Bind.cpp.

#include <algorithm>
#include <array>
#include <format>
#include <string>
#include <utility>

#include "Predicates.h"
#include "Store.h"

namespace marble::math {
namespace {

constexpr std::array<std::pair<OpaqueOp, std::string_view>, 24> kOpNames = {{
    {OpaqueOp::mod, "mod"},       {OpaqueOp::div, "div"},   {OpaqueOp::xor_, "xor"},        {OpaqueOp::and_, "and"},
    {OpaqueOp::shr, "shr"},       {OpaqueOp::shl, "shl"},   {OpaqueOp::parity, "parity"},   {OpaqueOp::floor, "floor"},
    {OpaqueOp::lookup, "lookup"}, {OpaqueOp::isum, "isum"}, {OpaqueOp::iprod, "iprod"},     {OpaqueOp::pow, "pow"},
    {OpaqueOp::value, "value"},   {OpaqueOp::im, "im"},     {OpaqueOp::pi, "pi"},           {OpaqueOp::exp, "exp"},
    {OpaqueOp::log, "log"},       {OpaqueOp::sqrt, "sqrt"}, {OpaqueOp::conj, "conj"},       {OpaqueOp::inv, "inv"},
    {OpaqueOp::eq, "eq"},         {OpaqueOp::lt, "lt"},     {OpaqueOp::slookup, "slookup"}, {OpaqueOp::spow, "spow"},
}};

} // namespace

namespace detail {

std::expected<PolyId, Error> opaque_symbol(Context &ctx, OpaqueOp op, std::vector<PolyId> args, std::string table) {
  return metered(ctx, [&]() -> std::expected<PolyId, Error> {
    return ctx.symbol(intern_symbol(
        ctx, Symbol{.kind = SymbolKind::opaque, .name = std::move(table), .op = op, .args = std::move(args)}));
  });
}

SymbolId param_symbol(Context &ctx, std::string_view name) {
  return intern_symbol(ctx, Symbol{.kind = SymbolKind::param, .name = std::string(name)});
}

} // namespace detail

std::string_view name(OpaqueOp op) {
  for (const auto &[candidate, text] : kOpNames) {
    if (candidate == op) {
      return text;
    }
  }
  return "?";
}

std::optional<OpaqueOp> opaque_op(std::string_view text) {
  for (const auto &[op, candidate] : kOpNames) {
    if (candidate == text) {
      return op;
    }
  }
  return std::nullopt;
}

std::expected<SymbolId, Error> Context::param(std::string_view name) {
  return detail::metered(*this, [&]() -> std::expected<SymbolId, Error> {
    if (!is_identifier(name)) {
      return fail(ErrorCode::misuse, std::format("'{}' is not a parameter name", name));
    }
    return detail::param_symbol(*this, name);
  });
}

std::expected<SymbolId, Error> Context::var(std::string_view name, std::span<const std::uint32_t> path) {
  return detail::metered(*this, [&]() -> std::expected<SymbolId, Error> {
    if (!is_identifier(name)) {
      return fail(ErrorCode::misuse, std::format("'{}' is not a variable name", name));
    }
    if (std::ranges::find(path, 0U) != path.end()) {
      return fail(ErrorCode::misuse,
                  std::format("a component index of ${} is 0; components are numbered from 1", name));
    }
    return detail::intern_symbol(
        *this, Symbol{.kind = SymbolKind::var, .name = std::string(name), .path = {path.begin(), path.end()}});
  });
}

std::expected<PolyId, Error> Context::power(const PowerBase &base, PolyId exponent) {
  return detail::metered(*this, [&]() -> std::expected<PolyId, Error> {
    return detail::power_within(*this, base, exponent, detail::meter_of(*this));
  });
}

std::expected<PolyId, Error> Context::opaque(OpaqueOp op, std::span<const PolyId> args, std::string_view table) {
  return detail::metered(*this, [&]() -> std::expected<PolyId, Error> {
    return detail::opaque_within(*this, op, args, table, detail::meter_of(*this));
  });
}

} // namespace marble::math
