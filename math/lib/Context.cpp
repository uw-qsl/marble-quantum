// The Context's arenas: construction, metering and interning. Interning (hash-consing) gives each distinct symbol,
// monomial and polynomial one id, so equal values compare by id. Inspection is in Inspect.cpp.

#include <algorithm>
#include <atomic>
#include <charconv>
#include <format>
#include <limits>

#include "Cost.h"
#include "Store.h"
#include "marble/math/BudgetCuts.h"

namespace marble::math {
namespace {

// The de Bruijn index of a bound variable's name ("1", "2", ...), or 0 for any other name.
std::uint32_t bound_index(const Symbol &symbol) {
  if (symbol.kind != SymbolKind::var || symbol.name.empty() || symbol.name.front() < '0' || symbol.name.front() > '9') {
    return 0;
  }
  std::uint32_t index = 0;
  std::from_chars(symbol.name.data(), symbol.name.data() + symbol.name.size(), index);
  return index;
}

std::uint32_t free_bound_of(const Context &ctx, const Symbol &symbol) {
  const Context::Store &store = ctx.store();
  if (symbol.kind == SymbolKind::var) {
    return bound_index(symbol);
  }
  std::uint32_t out = 0;
  const bool binder = symbol.kind == SymbolKind::opaque && is_binder(symbol.op);
  for (std::size_t i = 0; i < symbol.args.size(); ++i) {
    std::uint32_t inner = store.polys[symbol.args[i].value()].free_bound;
    if (binder && i + 1 == symbol.args.size()) {
      inner = inner > 0 ? inner - 1 : 0; // the body is under one more binder
    }
    out = std::max(out, inner);
  }
  return out;
}

} // namespace

namespace detail {

std::uint64_t fresh_store_serial() {
  static std::atomic<std::uint64_t> last{0};
  return ++last;
}

} // namespace detail

namespace {

std::unique_ptr<Context::Store> new_store(Domain domain, std::shared_ptr<detail::Metering> metering) {
  auto store = std::make_unique<Context::Store>();
  store->domain = std::move(domain);
  store->metering = std::move(metering);
  return store;
}

// The two zeros, interned first: the index zero is PolyId(0), the scalar zero PolyId(1) (detail::zero).
void intern_zeros(Context &ctx) {
  // Fixed fallback entries keep plain-value builders safe until their enclosing operation observes a refusal.
  ctx.store().symbols.append({}, false);
  ctx.store().monomials.append({}, false);
  detail::intern_zero(ctx, Sort::index);
  detail::intern_zero(ctx, Sort::scalar);
}

} // namespace

Context::Context(Domain domain, const Budget &budget)
    : store_(new_store(std::move(domain), std::make_shared<detail::Metering>(budget))) {
  intern_zeros(*this);
  // a compilation begins here: a note an earlier one on this thread left untaken (it ended on another error first) is
  // not this one's
  (void)detail::take_check_entry_read_outside();
}

Context::Context(Domain domain, Context &sharing) : store_(new_store(std::move(domain), sharing.store_->metering)) {
  intern_zeros(*this);
}

Sort Context::sort(PolyId p) const { return store_->polys[p.value()].sort; }

const Budget &Context::budget() const { return store_->metering->budget; }

void Context::settle_work() const { store_->metering->active().settle_carried_operations(); }

std::uint64_t Context::work_spent() const {
  // A report, which no budget reads: every meter's steps are within its budget, so their total passes 2^64 - 1 only
  // after charges whose work no machine finishes, and it is reported as the largest count then.
  constexpr std::uint64_t kLargest = std::numeric_limits<std::uint64_t>::max();
  return (store_->metering->sizes + store_->metering->meter.spent()).atMost(kLargest).value_or(kLargest);
}

std::uint64_t Context::uncollected_decision_stops() const { return store_->metering->uncollectedDecisionStops; }

std::vector<BudgetRemedy> Context::decision_remedies_since(std::uint64_t before) const {
  std::vector<BudgetRemedy> remedies;
  for (const auto &[remedy, at] : store_->metering->lastDecisionStop)
    if (at > before)
      remedies.push_back(remedy);
  return remedies;
}

std::uint64_t Context::undecided() const { return store_->metering->undecided; }

std::expected<void, Error> Context::spend_products(SaturatingCount count, std::uint64_t bits_a, std::uint64_t bits_b,
                                                   std::string_view what) const {
  return spend_ops(count * detail::product_ops(detail::limbs(bits_a), detail::limbs(bits_b)), what);
}

bool Context::affords_products(SaturatingCount count, std::uint64_t bits_a, std::uint64_t bits_b) const {
  return affords_ops(count * detail::product_ops(detail::limbs(bits_a), detail::limbs(bits_b)));
}

bool Context::affords_products_and_ops(SaturatingCount count, std::uint64_t bits_a, std::uint64_t bits_b,
                                       SaturatingCount ops) const {
  // the two charges carry their fractions of a step into each other, so they pass together exactly where their sum does
  return affords_ops((count * detail::product_ops(detail::limbs(bits_a), detail::limbs(bits_b))) + ops);
}

bool Context::fits_products(SaturatingCount count, std::uint64_t bits_a, std::uint64_t bits_b,
                            std::string_view what) const {
  return fits_ops(count * detail::product_ops(detail::limbs(bits_a), detail::limbs(bits_b)), what);
}

std::expected<void, Error> Context::spend_ops(SaturatingCount ops, std::string_view what) const {
  return detail::meter_of(*this).spend_ops(ops, what);
}

bool Context::affords_ops(SaturatingCount ops) const { return detail::meter_of(*this).affords_ops(ops); }

bool Context::fits_ops(SaturatingCount ops, std::string_view what) const {
  return detail::meter_of(*this).fits_ops(ops, what);
}

std::expected<void, Error> Context::spend_gcds(SaturatingCount count, std::uint64_t bits_a, std::uint64_t bits_b,
                                               std::string_view what) const {
  return spend_ops(count * detail::gcd_ops(detail::limbs(bits_a), detail::limbs(bits_b)), what);
}

const Domain &Context::domain() const { return store_->domain; }

Context::~Context() { // a cut's values go with it
  store_->metering->held -= store_->held;
}

void Context::hold_nodes(std::uint64_t nodes) const { detail::count_held(*this, nodes); }

void Context::keep_storage(std::uint64_t nodes) const {
  [[maybe_unused]] const std::expected<void, Error> kept = detail::charge_storage(*this, nodes);
}

std::expected<void, Error> Context::try_keep_storage(std::uint64_t words) const {
  return detail::charge_storage(*this, words);
}

void Context::release_nodes(std::uint64_t nodes) const {
  store_->metering->held -= nodes;
  store_->held -= nodes;
}

std::uint64_t Context::nodes_held() const { return store_->metering->held; }

std::uint64_t Context::work_left() const { return store_->metering->active().left(); }

// refused, or under a certificate's allowance a cut ended (MeterAllowance): what is made there is the cut's
bool Context::meter_refused() const { return store_->metering->active().exhausted(); }

const std::optional<Error> &Context::meter_refusal() const { return store_->metering->active().refusal(); }

std::uint64_t cuts_read(const Context &ctx) { return ctx.store().metering->cuts_read; }

namespace detail {

Meter &meter_of(const Context &ctx) { return ctx.store().metering->active(); }

void read_a_cut(const Context &ctx) { ++ctx.store().metering->cuts_read; }

// What a compilation keeps is charged to no meter: a meter counts work, and what stops a compilation that holds too
// much is the memory net (compiler/lib/Support/MemoryNet.h), at a share of the memory the process may use. The callers
// that name what they keep (hold_nodes, keep_storage) say where storage is kept; nothing is refused here.
std::expected<void, Error> charge_storage(const Context & /*ctx*/, std::uint64_t /*words*/) { return {}; }

void count_held(const Context &ctx, std::uint64_t nodes) {
  auto &metering = *ctx.store().metering;
  metering.held += nodes;
  ctx.store().held += nodes;
}

SymbolId intern_symbol(Context &ctx, Symbol symbol) {
  if (symbol.kind == SymbolKind::opaque && (symbol.op == OpaqueOp::and_ || symbol.op == OpaqueOp::xor_)) {
    // & and xor commute: their operands in one order (the canonical order, a constant last), so that a & b and b & a
    // are one symbol however each was built (opaque, bind, substitute).
    PolyId &a = symbol.args[0];
    PolyId &b = symbol.args[1];
    const bool a_last = ctx.constant_value(a).has_value();
    if (a_last != ctx.constant_value(b).has_value() ? a_last : ctx.compare(b, a) < 0) {
      std::ranges::swap(a, b);
    }
  }
  Context::Store &store = ctx.store();
  const std::uint64_t hash = structural_hash(symbol);
  if (const std::optional<std::uint32_t> found =
          store.symbols.find(hash, [&](const auto &e) { return e.symbol == symbol; })) {
    return SymbolId(*found);
  }
  if (!development_check_running()) {
    count_held(ctx, 1 + symbol.args.size());
  }
  const std::uint32_t free = free_bound_of(ctx, symbol);
  std::uint32_t depth = 0;
  bool reads_free = symbol.kind == SymbolKind::var && free == 0;
  for (const PolyId arg : symbol.args) {
    depth = std::max(depth, store.polys[arg.value()].depth);
    reads_free = reads_free || store.polys[arg.value()].reads_free;
  }
  return SymbolId(store.symbols.add(hash, Context::Store::SymbolEntry{.symbol = std::move(symbol),
                                                                      .hash = hash,
                                                                      .free_bound = free,
                                                                      .depth = depth + 1,
                                                                      .reads_free = reads_free}));
}

std::optional<SymbolId> find_symbol(const Context &ctx, const Symbol &symbol) {
  const Context::Store &store = ctx.store();
  const std::uint64_t hash = structural_hash(symbol);
  if (const std::optional<std::uint32_t> found =
          store.symbols.find(hash, [&](const Context::Store::SymbolEntry &e) { return e.symbol == symbol; })) {
    return SymbolId(*found);
  }
  return std::nullopt;
}

MonomialId intern_monomial(Context &ctx, std::vector<Factor> factors) {
  Context::Store &store = ctx.store();
  const std::uint64_t hash = hash_mix(0x6D, detail::hash_one(factors));
  if (const std::optional<std::uint32_t> found =
          store.monomials.find(hash, [&](const auto &e) { return e.factors == factors; })) {
    return MonomialId(*found);
  }
  if (!development_check_running()) {
    count_held(ctx, 1 + factors.size());
  }
  std::uint64_t degree = 0;
  bool power = false;
  for (const Factor &factor : factors) {
    degree += factor.exponent;
    power = power || store.symbols[factor.symbol.value()].symbol.kind == SymbolKind::power;
  }
  return MonomialId(store.monomials.add(
      hash, Context::Store::MonomialEntry{
                .factors = std::move(factors), .hash = hash, .degree = degree, .has_power = power}));
}

namespace {
// intern_poly, `checking` whether the entry is a development check's to keep apart (a Context's zeros never are:
// detail::zero reads their ids).
PolyId interned_poly(Context &ctx, std::vector<Term> terms, Sort sort, bool checking) {
  Context::Store &store = ctx.store();
  const std::uint64_t hash = hash_mix(hash_mix(0x70, static_cast<std::uint64_t>(sort)), detail::hash_one(terms));
  if (const std::optional<std::uint32_t> found =
          store.polys.find(hash, [&](const auto &e) { return e.sort == sort && e.terms == terms; }, checking)) {
    return PolyId(*found);
  }
  if (terms.size() > ctx.budget().value_size) { // every value within the budget, however it was built
    meter_of(ctx).over("math.nodes", knobName(Knob::value_size), terms.size(), ctx.budget().value_size,
                       std::format("a polynomial has {} terms, more than {} nodes (the budget)", terms.size(),
                                   ctx.budget().value_size));
    return zero(sort);
  }
  if (!checking) {
    std::uint64_t nodes = 1;
    for (const Term &term : terms) {
      nodes += held_nodes(term.coefficient);
    }
    count_held(ctx, nodes);
  }
  Context::Store::PolyEntry entry{.sort = sort, .hash = hash};
  for (const Term &term : terms) {
    entry.integral = entry.integral && term.coefficient.is_integer();
    const Context::Store::MonomialEntry &monomial = store.monomials[term.monomial.value()];
    entry.has_power = entry.has_power || monomial.has_power;
    for (const Factor &factor : monomial.factors) {
      entry.free_bound = std::max(entry.free_bound, store.symbols[factor.symbol.value()].free_bound);
      entry.reads_free = entry.reads_free || store.symbols[factor.symbol.value()].reads_free;
      entry.depth = std::max(entry.depth, store.symbols[factor.symbol.value()].depth);
    }
  }
  entry.terms = std::move(terms);
  return PolyId(store.polys.add(hash, std::move(entry), checking));
}
} // namespace

PolyId intern_poly(Context &ctx, std::vector<Term> terms, Sort sort) {
  return interned_poly(ctx, std::move(terms), sort, development_check_running());
}

PolyId intern_zero(Context &ctx, Sort sort) { return interned_poly(ctx, {}, sort, false); }

std::expected<void, Error> within_depth(const Context &ctx, std::span<const PolyId> args) {
  for (const PolyId arg : args) {
    if (ctx.store().polys[arg.value()].depth >= kMaxDepth) {
      return meter_of(ctx).over("math.depth", "depth", ctx.store().polys[arg.value()].depth + 1, kMaxDepth,
                                std::format("the expression nests deeper than {} levels", kMaxDepth));
    }
  }
  return {};
}

Rational constant_term(const Context &ctx, PolyId p) {
  const std::span<const Term> terms = ctx.terms(p);
  if (!terms.empty() && ctx.factors(terms.back().monomial).empty()) {
    return terms.back().coefficient; // the constant term comes last
  }
  return Rational(0);
}

std::uint32_t add_exponents(Context &ctx, std::uint32_t a, std::uint32_t b) {
  const std::uint64_t sum = std::uint64_t{a} + b;
  if (sum > kMaxExponent) {
    record_internal(ctx, internal_error("an exponent past 2^32 - 1").error());
    return static_cast<std::uint32_t>(kMaxExponent);
  }
  return static_cast<std::uint32_t>(sum);
}

void record_internal(Context &ctx, Error error) { record_internal(ctx.store(), std::move(error)); }

void record_internal(Context::Store &store, Error error) {
  ++store.internal_errors;
  if (!store.internal_error.has_value()) {
    store.internal_error = error;
  }
  store.latest_internal_error = std::move(error);
}

PolyId recorded(Context &ctx, std::expected<PolyId, Error> value) {
  if (!value.has_value()) {
    record_internal(ctx, std::move(value).error());
    return PolyId(0);
  }
  return *value;
}

} // namespace detail

const std::optional<Error> &Context::internal_error() const {
  if (std::optional<std::string> leaked = detail::take_check_entry_read_outside()) {
    detail::record_internal(*store_, math::internal_error(*std::move(leaked)).error());
  }
  return store_->internal_error;
}

} // namespace marble::math
