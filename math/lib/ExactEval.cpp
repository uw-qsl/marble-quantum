#include "marble/math/ExactEval.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <format>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "llvm/ADT/DenseSet.h"

#include "Cost.h"
#include "ExactEvalRequests.h"
#include "FormulaArena.h"
#include "Metered.h"
#include "marble/math/Canonical.h"
#include "marble/math/Denotation.h"

namespace marble::math {
namespace {

std::unexpected<Error> unnamed(std::string_view what, std::string_view name) {
  return fail(ErrorCode::misuse, std::format("the {} {} has no value at the point", what, name));
}

} // namespace

std::expected<IndexValue, Error> Denoter::index(ExprId e, const Variables &variables) {
  Frame frame{.variables = &variables, .bound = {}};
  return answerOf(index(e, frame));
}

std::expected<XId, Error> Denoter::scalar(ExprId e, const Variables &variables) {
  Frame frame{.variables = &variables, .bound = {}};
  return answerOf(scalar(e, frame));
}

std::expected<std::optional<XId>, Error> Denoter::closedScalar(ExprId e, const Variables &variables) {
  std::expected<XId, Error> value;
  {
    const ClosedOnly closed(closedOnly_);
    declined_ = false;
    Frame frame{.variables = &variables, .bound = {}};
    value = answerOf(scalar(e, frame));
  }
  if (declined_) {
    declined_ = false;
    return std::nullopt;
  }
  if (!value.has_value()) {
    return std::unexpected(std::move(value).error());
  }
  return *value;
}

std::expected<Integer, Error> Denoter::param(std::string_view name) const {
  const auto found = names_.params.find(name);
  if (found == names_.params.end()) {
    return unnamed("parameter", name);
  }
  return found->second;
}

std::expected<IndexValue, Error> Denoter::variable(const Formula &f, const Frame &frame) const {
  IndexValue whole;
  if (f.bound != 0) {
    if (f.bound > frame.bound.size()) {
      return internal_error("a bound variable outside its binders");
    }
    whole = frame.bound[frame.bound.size() - f.bound];
  } else {
    const auto found = frame.variables->find(f.name);
    if (found == frame.variables->end()) {
      return unnamed("variable", f.name);
    }
    whole = found->second;
  }
  if (f.path.empty()) {
    return whole;
  }
  if (f.path.size() != 1 || f.path[0] < 1 || f.path[0] > whole.size()) {
    return fail(ErrorCode::misuse, std::format("the variable {} has no component {}", f.name, f.path[0]));
  }
  return IndexValue{whole[f.path[0] - 1]};
}

Denoter::Step<std::optional<XId>> Denoter::closedSumStep(ExprId e, Frame &frame) {
  if (!frame.bound.empty()) { // inside a binder being visited: e may read its value, which no canonical form holds
    co_return std::nullopt;
  }
  // A sum closes where its canonical form is sure to be a polynomial it can evaluate: built of the ring's operations
  // (sums, differences, negations, products, natural literal powers) on literals, parameters and variables, and of
  // sums over extents of literals and parameters alone, whatever the point (Faulhaber's sums close it). Any other sum
  // (a bracket, a residue, a lookup, a binder's own extent) is visited point by point, as before: its canonical form
  // would keep an atom the evaluation does not take, and its work would be spent for nothing. Its nodes are counted.
  std::uint64_t nodes = 0;
  {
    llvm::DenseSet<std::uint64_t> seen;
    // each node with whether it is an extent, where a binder's variable may not be read
    for (std::vector<std::pair<ExprId, bool>> work = {{e, false}}; !work.empty();) {
      const auto [at, extent] = work.back();
      work.pop_back();
      if (!seen.insert((std::uint64_t{at.value()} << 1U) | (extent ? 1U : 0U)).second) {
        continue;
      }
      ++nodes;
      const Formula &f = node(exprs_.formulas(), at);
      static constexpr std::array kRing{FormulaOp::variable, FormulaOp::integer, FormulaOp::rational, FormulaOp::param,
                                        FormulaOp::add,      FormulaOp::sub,     FormulaOp::neg,      FormulaOp::mul,
                                        FormulaOp::pow,      FormulaOp::sum};
      if (!std::ranges::contains(kRing, f.op) || (extent && f.op == FormulaOp::variable && f.bound != 0) ||
          (extent && f.op == FormulaOp::sum)) {
        co_return std::nullopt;
      }
      if (f.op == FormulaOp::pow) {
        if (const Formula &k = node(exprs_.formulas(), f.args[1]); k.op != FormulaOp::integer || k.number.sign() < 0) {
          co_return std::nullopt;
        }
      }
      for (const ExprId size : f.shape) { // a sum's extents
        work.emplace_back(size, true);
      }
      for (const ExprId arg : f.args) {
        work.emplace_back(arg, extent);
      }
    }
  }
  // The cheaper of the two exact ways, by their counts: the points of the nest of sums e opens directly (sum $1 : Range
  // 2. sum $2 : Range 2. …), whose visits multiply, or a canonical form, whose work is at least the formula's nodes
  // (Σ (a + i) over Range 2 is 2 values).
  SaturatingCount points(1);
  for (const Formula *binder = &node(exprs_.formulas(), e); binder->op == FormulaOp::sum;
       binder = &node(exprs_.formulas(), binder->args.front())) {
    for (const ExprId extent : binder->shape) {
      MARBLE_CO_TRY(value, (co_await openInteger(extent, frame)));
      // an extent proved past every count has that many points (the closed form, its digits never written); another
      // kept open is read by its digits ((9^N − 3^(2N))^2 + 1 is 1)
      if (value.written() == nullptr && pastEveryCount(value)) {
        points = SaturatingCount::pastAnyBudget();
        continue;
      }
      MARBLE_CO_TRY(digits, (co_await digitsOrRead(value, extent, frame)));
      points = points * count_of(digits);
    }
  }
  if (!points.exceeds(nodes)) {
    co_return std::nullopt;
  }
  Context &ctx = exprs_.context();
  const std::expected<PolyId, Error> form = canonical(ctx, exprs_.formulas(), e);
  if (!form.has_value()) {
    if (form.error().code == ErrorCode::budget_exceeded) {
      co_return std::unexpected(form.error());
    }
    co_return std::nullopt; // no form here (a name the canonical form does not take): its points are visited
  }
  // Every symbol of the form, through the arguments of its atoms, given its value: a parameter's, a free variable's
  // component; a sum the form keeps open (isum, iprod) leaves its points to be visited.
  Assignment values;
  std::vector<PolyId> pending{*form};
  llvm::DenseSet<std::uint32_t> seen;
  while (!pending.empty()) {
    const PolyId p = pending.back();
    pending.pop_back();
    if (!seen.insert(p.value()).second) {
      continue;
    }
    for (const Term &term : ctx.terms(p)) {
      for (const Factor &factor : ctx.factors(term.monomial)) {
        const Symbol &symbol = ctx.data(factor.symbol);
        if (symbol.kind == SymbolKind::param) {
          MARBLE_CO_TRY(value, param(symbol.name));
          values.set(factor.symbol, value);
        } else if (symbol.kind == SymbolKind::var) {
          const auto found = frame.variables->find(symbol.name);
          const std::size_t component = symbol.path.empty() ? 0 : symbol.path.front() - 1;
          if (found == frame.variables->end() || symbol.path.size() > 1 ||
              (symbol.path.empty() && found->second.size() != 1) || component >= found->second.size()) {
            co_return std::nullopt;
          }
          values.set(factor.symbol, found->second[component]);
        } else if (symbol.kind == SymbolKind::opaque && (symbol.op == OpaqueOp::isum || symbol.op == OpaqueOp::iprod)) {
          co_return std::nullopt;
        }
        pending.insert(pending.end(), symbol.args.begin(), symbol.args.end());
      }
    }
  }
  // As exact operations first, so that a power past the bits budget stays open where the Denoter keeps powers open
  // (2^n at n = 2^20 is never written out); a form they do not read is the evaluator's number.
  if (std::expected<XId, Error> kept = exprs_.size_at(*form, values, powers_); kept.has_value()) {
    co_return *kept;
  } else if (implementation_fault(kept.error().code)) {
    co_return std::unexpected(std::move(kept).error());
  }
  const std::expected<Rational, Error> value = ctx.evaluate(
      *form, values, [this](std::string_view table, std::span<const Integer> at) { return lookup(table, at); });
  if (!value.has_value()) {
    co_return std::nullopt; // an atom the evaluation does not take (a scalar one): its points are visited
  }
  co_return exprs_.number(*value);
}

Denoter::Step<std::optional<IndexValue>> Denoter::pointsStep(const Formula &binder, Frame &frame) {
  if (closedOnly_) { // closedScalar's reading visits no point
    declined_ = true;
    co_return fail(ErrorCode::misuse, "a binder with no closed form, its points not visited");
  }
  std::vector<Integer> extents;
  for (const ExprId extent : binder.shape) {
    MARBLE_CO_TRY(value, (co_await openInteger(extent, frame)));
    // An extent proved past every count is more points than any work left: refused before its digits are written.
    // Another kept open is read by its digits: its value may be short ((9^N − 3^(2N))^2 + 1 is 1).
    if (value.written() == nullptr && pastEveryCount(value)) {
      co_return detail::meter_of(exprs_.context())
          .work_refusal("an exact binder's points", SaturatingCount::pastAnyBudget());
    }
    MARBLE_CO_TRY(digits, (co_await digitsOrRead(value, extent, frame)));
    extents.push_back(digits);
  }
  for (const Integer &extent : extents) {
    if (extent.sign() <= 0) {
      co_return std::nullopt; // an empty shape: no point
    }
  }
  detail::Meter &meter = detail::meter_of(exprs_.context());
  // Its points are checked against the work left before any is visited, as each spends one, so a binder over 2^100
  // points is refused at once, not after 10^7 of them; the count is exact to 128 bits (count_of), so the refusal names
  // the setting it would need, as a sum's does (Sums.cpp)
  SaturatingCount points(1);
  for (const Integer &extent : extents) {
    points = points * count_of(extent);
  }
  if (points.exceeds(meter.stepsAllowed() - std::min(meter.spent(), meter.stepsAllowed()))) {
    co_return meter.work_refusal("an exact binder's points", points);
  }
  co_return extents;
}

bool Denoter::nextPoint(IndexValue &at, const IndexValue &extents) {
  std::size_t axis = at.size();
  while (axis > 0) { // the next point, the last axis fastest
    --axis;
    at[axis] += Integer(1);
    if (at[axis] < extents[axis]) {
      return true;
    }
    at[axis] = Integer(0);
  }
  return false; // past the last point, or a binder over Unit: one point
}

std::expected<const ExprId *, Error> Denoter::entry(std::string_view table, const IndexValue &at) const {
  const auto found = names_.tables.find(table);
  if (found == names_.tables.end()) {
    return unnamed("table", table);
  }
  const Names::Table &t = found->second;
  if (at.size() != t.extents.size()) {
    return fail(ErrorCode::misuse,
                std::format("the table {} is indexed by {} axes, not {}", table, t.extents.size(), at.size()));
  }
  Integer offset(0);
  for (std::size_t k = 0; k < at.size(); ++k) {
    if (at[k].sign() < 0 || !(at[k] < t.extents[k])) {
      return nullptr; // not a value of the table's index type: the lookup is 0
    }
    offset = offset * t.extents[k] + at[k];
  }
  const std::optional<std::uint64_t> slot = offset.as_natural_at_most(std::numeric_limits<std::uint64_t>::max());
  if (!slot.has_value() || *slot >= t.entries.size()) {
    return internal_error("a table's entries are fewer than its shape's values");
  }
  return &t.entries[static_cast<std::size_t>(*slot)];
}

std::expected<Rational, Error> Denoter::lookup(std::string_view table, std::span<const Integer> at) {
  MARBLE_TRY(slot, entry(table, IndexValue(at.begin(), at.end())));
  if (slot == nullptr) {
    return Rational(0);
  }
  const ReadEntry read{.slot = slot, .scalar = false};
  if (std::optional<Error> cycle = readsItself(read)) {
    return std::unexpected(*std::move(cycle));
  }
  const EntryRead reading(*this, read);
  Frame frame;
  MARBLE_TRY(value, answerOf(integer(*slot, frame)));
  return Rational(value);
}

Denoter::EntryRead::EntryRead(Denoter &denoter, ReadEntry read) : denoter_(denoter) {
  denoter_.entriesBeingRead_.insert(read.slot);
  denoter_.entriesRead_.push_back(read);
}

Denoter::EntryRead::~EntryRead() { // the frames that read entries end in the order they began
  denoter_.entriesBeingRead_.erase(denoter_.entriesRead_.back().slot);
  denoter_.entriesRead_.pop_back();
}

std::optional<Error> Denoter::readsItself(const ReadEntry &read) const {
  if (!entriesBeingRead_.contains(read.slot)) {
    return std::nullopt;
  }
  // the entries from the one read again to the read, at most eight named: the first four and the last three
  constexpr std::size_t kNamed = 8;
  const auto first = std::ranges::find(entriesRead_, read.slot, &ReadEntry::slot);
  const auto from = static_cast<std::size_t>(first - entriesRead_.begin());
  const std::size_t count = entriesRead_.size() - from + 1;
  const auto at = [&](std::size_t k) {
    return entryText(from + k < entriesRead_.size() ? entriesRead_[from + k] : read);
  };
  std::string way = at(0);
  for (std::size_t k = 1; k < count; ++k) {
    if (count > kNamed && k == 4) {
      way += std::format(" reads … {} more …", count - 7);
      k = count - 4;
      continue;
    }
    way += " reads " + at(k);
  }
  return fail(ErrorCode::misuse, "a table's entry reads itself: " + way).error();
}

std::string Denoter::entryText(const ReadEntry &read) const {
  for (const auto &[name, table] : names_.tables) {
    if (table.entries.empty() || read.slot < table.entries.data() ||
        read.slot >= table.entries.data() + table.entries.size()) {
      continue;
    }
    std::vector<std::string> subscripts(table.extents.size());
    auto offset = static_cast<std::uint64_t>(read.slot - table.entries.data());
    for (std::size_t k = table.extents.size(); k > 0; --k) { // the last axis fastest
      const std::uint64_t extent =
          table.extents[k - 1].as_natural_at_most(std::numeric_limits<std::uint64_t>::max()).value_or(1);
      subscripts[k - 1] = std::to_string(offset % extent);
      offset /= extent;
    }
    std::string out = name + (read.scalar ? "{" : "[");
    for (std::size_t k = 0; k < subscripts.size(); ++k) {
      out += (k == 0 ? "" : ", ") + subscripts[k];
    }
    return out + (read.scalar ? "}" : "]");
  }
  return "an entry";
}

bool Denoter::keptOpen(SaturatingCount bits) const {
  return digitsAsked_ == 0 && bits.exceeds(exprs_.open_power_bits());
}

std::expected<Integer, Error> Denoter::digitsOf(const OpenInteger &value) {
  if (const Integer *digits = value.written()) {
    return *digits;
  }
  return internal_error("an index kept open where its digits were asked for");
}

bool Denoter::pastEveryCount(const OpenInteger &value) {
  OpenIntegers counts(exprs_);
  const OpenInteger everyCount{Integer(std::numeric_limits<std::int64_t>::max())};
  return counts.less(everyCount, value) == Truth::yes;
}

std::expected<OpenInteger, Error> Denoter::oneInteger(std::expected<OpenIndex, Error> value) {
  MARBLE_TRY(read, std::move(value));
  if (read.size() != 1) {
    return fail(ErrorCode::misuse, "a tuple where an integer is needed");
  }
  return read[0];
}

std::optional<std::expected<Denoter::OpenIndex, Error>> Denoter::leafIndex(ExprId e, const Frame &frame) const {
  const Formula &f = node(exprs_.formulas(), e);
  if (f.op == FormulaOp::variable) {
    std::expected<IndexValue, Error> value = variable(f, frame);
    if (!value.has_value()) {
      return std::unexpected(std::move(value).error());
    }
    return OpenIndex(value->begin(), value->end());
  }
  if (f.op == FormulaOp::integer) {
    return OpenIndex{OpenInteger(f.number.numerator())};
  }
  if (f.op == FormulaOp::param) {
    std::expected<Integer, Error> value = param(f.name);
    if (!value.has_value()) {
      return std::unexpected(std::move(value).error());
    }
    return OpenIndex{OpenInteger(*std::move(value))};
  }
  return std::nullopt;
}

Denoter::Step<Denoter::OpenIndex> Denoter::openIndexStep(ExprId e, Frame &frame, bool readsDigits) {
  const DigitsAsked asked(digitsAsked_, readsDigits);
  if (std::optional<std::expected<OpenIndex, Error>> leaf = leafIndex(e, frame)) {
    co_return *std::move(leaf); // a variable, an integer, a parameter
  }
  const Formula &f = node(exprs_.formulas(), e);
  const FormulaOp op = f.op;
  OpenIntegers counts(exprs_);
  const auto one = [](OpenInteger v) { return OpenIndex{std::move(v)}; };
  // a result of the open arithmetic, or the failure it kept (the meter's refusal of an expression)
  const auto made = [&](OpenInteger v) -> std::expected<OpenIndex, Error> {
    if (counts.failure().has_value()) {
      return std::unexpected(*counts.failure());
    }
    return OpenIndex{std::move(v)};
  };
  if (op == FormulaOp::add || op == FormulaOp::mul) { // its operands at once: a prefix at a time is quadratic
    std::vector<OpenInteger> operands;
    operands.reserve(f.args.size());
    for (const ExprId a : f.args) {
      MARBLE_CO_TRY(value, (co_await openInteger(a, frame)));
      operands.push_back(value);
    }
    co_return made(op == FormulaOp::add ? counts.sum(operands) : counts.product(operands));
  }
  if (op == FormulaOp::neg) { // a negation of an index formula is one
    MARBLE_CO_TRY(value, (co_await openInteger(f.args[0], frame)));
    co_return made(counts.difference(OpenInteger(), value));
  }
  if (op == FormulaOp::parity) { // its operand floored; of its digits
    MARBLE_CO_TRY(value, (co_await integer(f.args[0], frame)));
    co_return one(denotation::parity(value));
  }
  if (op == FormulaOp::tuple) {
    OpenIndex items;
    for (const ExprId a : f.args) {
      MARBLE_CO_TRY(value, (co_await openIndex(a, frame)));
      items.insert(items.end(), value.begin(), value.end());
    }
    co_return items;
  }
  if (op == FormulaOp::lookup) { // its subscripts may be numbers where an integer is asked of a scalar lookup
    MARBLE_CO_TRY(at, (co_await visit(&Denoter::subscriptsStep, this, std::span<const ExprId>(f.args), frame)));
    if (!at.has_value()) {
      co_return one(Integer(0)); // at a number that is no integer
    }
    MARBLE_CO_TRY(slot, entry(f.name, *at));
    if (slot == nullptr) {
      co_return one(Integer(0));
    }
    const ReadEntry read{.slot = slot, .scalar = false};
    if (std::optional<Error> cycle = readsItself(read)) {
      co_return std::unexpected(*std::move(cycle));
    }
    const EntryRead reading(*this, read);
    Frame tableFrame{.variables = frame.variables, .bound = {}}; // an entry reads the parameters only
    co_return (co_await openIndex(*slot, tableFrame));
  }
  if (op == FormulaOp::project) {
    MARBLE_CO_TRY(value, (co_await openIndex(f.args[0], frame)));
    if (f.path.size() != 1 || f.path[0] < 1 || f.path[0] > value.size()) {
      co_return fail(ErrorCode::misuse, "a projection past its tuple's components");
    }
    co_return one(value[f.path[0] - 1]);
  }
  if (op == FormulaOp::sum || op == FormulaOp::prod) { // its closed form where it has one (ExactBinders.cpp)
    MARBLE_CO_TRY(closed, (co_await visit(&Denoter::closedBinderStep, this, e, frame)));
    if (closed.has_value()) {
      OpenInteger value = counts.of(*closed);
      // a reader of digits takes it only where it is a number: its points are visited for it otherwise
      if (counts.failure().has_value() || value.written() != nullptr || digitsAsked_ == 0) {
        co_return made(std::move(value));
      }
    }
  }
  if (op == FormulaOp::sum || op == FormulaOp::prod) {
    // its points' values, the written ones folded as they come and the open ones added or multiplied once
    OpenInteger digits(Integer(op == FormulaOp::sum ? 0 : 1));
    std::vector<OpenInteger> items;
    MARBLE_CO_TRY(extents, (co_await visit(&Denoter::pointsStep, this, f, frame)));
    if (extents.has_value()) {
      detail::Meter &meter = detail::meter_of(exprs_.context());
      IndexValue at(extents->size(), Integer(0));
      do {
        MARBLE_CO_RETURN_IF_ERROR(meter.spend(1, "an exact binder's point"));
        frame.bound.push_back(at);
        std::expected<OpenInteger, Error> read = co_await openInteger(f.args[0], frame);
        frame.bound.pop_back();
        MARBLE_CO_TRY(value, std::move(read));
        if (value.written() != nullptr) {
          digits = op == FormulaOp::sum ? counts.sum(digits, value) : counts.product(digits, value);
        } else {
          items.push_back(value);
        }
      } while (nextPoint(at, *extents));
    }
    items.push_back(std::move(digits));
    co_return made(op == FormulaOp::sum ? counts.sum(items) : counts.product(items));
  }
  if (f.args.size() != 2 || sort(exprs_.formulas(), e) != Sort::index) {
    co_return fail(ErrorCode::misuse, std::format("{} is not an index formula", name(op)));
  }
  if (op == FormulaOp::mod) {
    MARBLE_CO_TRY(m, (co_await openInteger(f.args[1], frame)));
    if (m.written() == nullptr) { // a modulus kept open: of the values, where the quotient's floor is decided
      MARBLE_CO_TRY(a, (co_await openInteger(f.args[0], frame)));
      if (std::optional<OpenInteger> left = counts.remainder(a, m)) {
        co_return made(std::move(*left));
      }
    }
    MARBLE_CO_TRY(modulus, (co_await digitsOrRead(m, f.args[1], frame))); // not decided from the forms: by the digits
    if (modulus.is_zero()) {
      co_return (co_await openIndex(f.args[0], frame)); // a mod 0 = a
    }
    MARBLE_CO_TRY(r, (co_await visit(&Denoter::residueStep, this, f.args[0], modulus, frame)));
    co_return one(denotation::mod(r, modulus)); // a's residue class decides a mod m: the remainder with m's sign
  }
  if (op == FormulaOp::div) {
    if (sort(exprs_.formulas(), f.args[0]) != Sort::index || sort(exprs_.formulas(), f.args[1]) != Sort::index) {
      // of numbers: floor(Re(a / m))
      MARBLE_CO_TRY(quotient, (co_await visit(&Denoter::dividedStep, this, f.args[0], f.args[1], frame)));
      co_return one(quotient);
    }
    MARBLE_CO_TRY(a, (co_await openInteger(f.args[0], frame)));
    MARBLE_CO_TRY(m, (co_await openInteger(f.args[1], frame)));
    if (a.written() == nullptr || m.written() == nullptr) { // an operand kept open: where the floor is decided
      if (std::optional<OpenInteger> quotient = counts.quotient(a, m)) {
        co_return made(std::move(*quotient));
      }
    }
    // not decided from the forms: by the digits
    MARBLE_CO_TRY(dividend, (co_await digitsOrRead(a, f.args[0], frame)));
    MARBLE_CO_TRY(divisor, (co_await digitsOrRead(m, f.args[1], frame)));
    co_return one(denotation::div(dividend, divisor));
  }
  if (op == FormulaOp::sub) {
    MARBLE_CO_TRY(a, (co_await openInteger(f.args[0], frame)));
    MARBLE_CO_TRY(b, (co_await openInteger(f.args[1], frame)));
    co_return made(counts.difference(a, b));
  }
  if (op == FormulaOp::bit_and || op == FormulaOp::bit_xor) { // of the digits; a number operand floored
    MARBLE_CO_TRY(a, (co_await integer(f.args[0], frame)));
    MARBLE_CO_TRY(b, (co_await integer(f.args[1], frame)));
    co_return one(op == FormulaOp::bit_and ? denotation::bit_and(a, b) : denotation::bit_xor(a, b));
  }
  if (op == FormulaOp::shr || op == FormulaOp::shl || op == FormulaOp::pow) {
    MARBLE_CO_TRY(operand, (co_await openInteger(f.args[0], frame)));
    MARBLE_CO_TRY(b, (co_await integer(f.args[1], frame))); // a count or an exponent is read by its digits
    const Budget &budget = exprs_.context().budget();
    detail::Meter &meter = detail::meter_of(exprs_.context());
    const std::optional<std::uint64_t> k = b.as_natural_at_most(std::numeric_limits<std::uint64_t>::max());
    // A power or a shift up longer than is written out here is kept open, its exponent all that is read; not for a
    // reader of digits, whose power is made as a number is
    if (digitsAsked_ == 0 && op != FormulaOp::shr && b.sign() > 0) {
      const Integer *base = operand.written();
      const bool unit = base != nullptr && base->bits() <= 1; // 0, 1 and -1: a power of them is a number
      // a power past the bits pow_open writes is ExactExprs' to make, as the Denoter's Powers make it (power: where
      // numbers are written it keeps what a number may not hold and writes the rest its own way)
      // (a power that may pass them, by the most bits it can have: whether it does is pow_open's to say, and a
      // power it finds short comes back a number)
      const bool longPower = op == FormulaOp::pow && !unit &&
                             (base == nullptr || !k.has_value() || keptOpen(SaturatingCount(*k) * base->bits()));
      // a shift is a number wherever numbers are written; kept open where powers are, past the bits pow_open writes
      const std::uint64_t most = powers_ == Powers::open ? exprs_.open_power_bits() : budget.number_bits;
      const bool longShift = op == FormulaOp::shl && !operand.is_zero() &&
                             (base == nullptr || !k.has_value() || *k > most || base->bits() > most - *k);
      const XId exponent = exprs_.number(Rational(b));
      if (longPower) {
        co_return made(counts.of(power(counts.expression(operand), exponent)));
      }
      if (longShift) {
        co_return made(counts.product(operand, counts.of(power(exprs_.number(Rational(2)), exponent))));
      }
    }
    // a shift down, a power below 0, or digits asked for: by the digits
    MARBLE_CO_TRY(a, (co_await digitsOrRead(operand, f.args[0], frame)));
    if (op == FormulaOp::pow && k.has_value() && *k > 0 && !fewest_power_bits(a, *k).exceeds(budget.number_bits)) {
      // A power's work is charged before it is made, so a block of large powers cannot pass the held-nodes budget
      // before any charge refuses it. A power past the bits budget is refused at once, uncharged, rather than after
      // steps linear in its exponent.
      const std::uint64_t exponent = *k;
      MARBLE_CO_RETURN_IF_ERROR(meter.spend_ops(
          detail::power_ops(a, a.bits() <= 1 ? SaturatingCount(1) : SaturatingCount(exponent) * a.bits()), "a power"));
    }
    std::expected<Integer, Error> out = op == FormulaOp::shr   ? denotation::shr(a, b, budget)
                                        : op == FormulaOp::shl ? denotation::shl(a, b, budget)
                                                               : denotation::pow(a, b, budget);
    MARBLE_CO_TRY(value, detail::recorded_on(meter, std::move(out)));
    co_return one(value);
  }
  co_return fail(ErrorCode::misuse, std::format("{} is not an index formula", name(op)));
}

} // namespace marble::math
