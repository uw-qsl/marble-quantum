// A residue (c·x + b) mod M computed into a register (StepResidues.h): the modular add of a constant and the run of
// controlled modular adds of c·2^j over x's bits, written by the gadget (circuit::addConstantModulus) and priced by
// the lemmas (the modular adder's, and the exact count of the run over the doubling residues).

#include "Construct/StepResidues.h"

#include <array>
#include <format>
#include <limits>
#include <map>

#include "Construct/Arithmetic.h"
#include "marble/Circuit/Gadgets.h"
#include "marble/Support/Check.h"
#include "marble/math/Denotation.h"
#include "llvm/ADT/DenseMap.h"

namespace marble::construct::steps {
namespace {

using math::Integer;
using math::Rational;
using math::XId;
using Op = marble::declaration::detail::Operation;

constexpr std::uint8_t gatesPass = 1U << static_cast<unsigned>(PricePass::gates);

Value number(math::ExactExprs &exact, std::int64_t value) { return exact.number(Rational(value)); }

// A closed integer, where the exact value is one.
std::optional<Integer> closedInteger(const math::ExactExprs &exact, Value value) {
  const auto number = exact.rational(value);
  if (!number || !number->is_integer())
    return std::nullopt;
  return number->numerator();
}

// ---- the modular adder's price (one add of a closed constant, or the run over the doubling residues) ----

// The next constant c·2^(j+1) mod M from c·2^j mod M.
Integer doubleResidue(const Integer &value, const Integer &modulus) {
  const Integer twice = value + value;
  return twice < modulus ? twice : twice - modulus;
}

// One modular adder of k (an exact value in [0, M)) under `held` controls: its groups, its carries at the peak, and
// beside them its flag.
select::Inventory adder(math::ExactExprs &x, XId k, const Integer &m, unsigned held) {
  const XId zero = x.number(Rational(0));
  select::Inventory one{.width = zero, .ancillas = zero, .temporaries = zero};
  const Temporaries peak = modularAdderLemma(x, x.number(Rational(static_cast<std::int64_t>(math::register_width(m)))),
                                             k, x.number(Rational(m)), zero, x.number(Rational(1)), one);
  select::Inventory out = select::controlled(one, held);
  out.temporaries = peak.laddered;
  out.beside = peak.beside;
  return out;
}

// Residues are nonnegative, so the negative map keys cannot occur in the addition sequence.
struct ResidueKey {
  static Integer getEmptyKey() { return Integer(-1); }
  static Integer getTombstoneKey() { return Integer(-2); }
  static unsigned getHashValue(const Integer &value) { return static_cast<unsigned>(value.hash()); }
  static bool isEqual(const Integer &a, const Integer &b) { return a == b; }
};

// A fixed modulus gives each residue one adder price, regardless of the row width or direction.
struct ResiduePrices {
  std::size_t groups;
  llvm::SmallDenseMap<Integer, std::vector<Integer>, 8, ResidueKey> counts{};
};

// Counts for one run of controlled modular additions. Every nonzero addend writes a controlled comparison CNOT
// and keeps one flag. The maximum carry count and the flag therefore give the peak for the run, under any number
// of external controls. The additive gate groups keep the one-adder lemma's form and controls.
std::expected<std::vector<Integer>, math::Error> additionCounts(math::ExactExprs &x, const Integer &width,
                                                                const Integer &coefficient, const Integer &modulus,
                                                                ResiduePrices &prices) {
  constexpr auto what = "counting a diagonal register's modular additions";
  const auto bits = width.as_natural_at_most(std::numeric_limits<std::uint64_t>::max());
  if (!bits) {
    return math::internal_error("the charged row width exceeds the count representation");
  }
  const std::size_t groups = prices.groups;
  std::vector<Integer> counts(groups + 2, Integer(0));
  Integer addend = math::denotation::mod(coefficient, modulus);
  llvm::SmallDenseMap<Integer, std::uint64_t, 8, ResidueKey> positions;
  std::vector<Integer> residues;
  std::uint64_t start = 0;
  std::uint64_t remaining = 0;
  for (std::uint64_t bit = 0; bit < *bits && !addend.is_zero(); ++bit) {
    const auto [position, first] = positions.try_emplace(addend, bit);
    if (!first) {
      start = position->second;
      remaining = *bits - bit;
      break;
    }
    MARBLE_RETURN_IF_ERROR(x.context().spend_ops(math::SaturatingCount(1), what));
    residues.push_back(addend);
    addend = doubleResidue(addend, modulus);
  }
  const std::uint64_t period = residues.size() - start;
  const auto closedCount = [&](XId value) -> std::expected<Integer, math::Error> {
    if (const auto number = x.rational(value); number && number->is_integer()) {
      return number->numerator();
    }
    return x.count(value, {});
  };
  for (std::size_t bit = 0; bit < residues.size(); ++bit) {
    const auto &residue = residues[bit];
    auto found = prices.counts.find(residue);
    if (found == prices.counts.end()) {
      const auto phase = adder(x, x.number(Rational(residue)), modulus, 1);
      std::vector<Integer> price;
      price.reserve(groups + 1);
      for (const auto &group : phase.groups) {
        MARBLE_TRY(count, closedCount(group.count));
        price.push_back(count);
      }
      MARBLE_TRY(carries, closedCount(phase.temporaries));
      price.push_back(carries);
      found = prices.counts.try_emplace(residue, std::move(price)).first;
    }
    const auto &price = found->second;
    const std::uint64_t repetitions =
        remaining != 0 && bit >= start ? remaining / period + (bit - start < remaining % period) : 0;
    const Integer times = Integer::from_natural(1 + repetitions);
    for (std::size_t group = 0; group < groups; ++group) {
      counts[group] += times * price[group];
    }
    counts[groups] = std::max(counts[groups], price[groups]);
    counts[groups + 1] = Integer(1);
  }
  if (const auto &cut = x.context().meter_refusal()) {
    return std::unexpected(*cut);
  }
  return counts;
}

// The run r ← r + c·2^j mod M under bit j of a register of `width` bits, j = 0 .. width − 1: the one adder's groups
// with their counts summed over the doubling residues (an exact counting function at each size), its largest carries,
// and its flag beside them (none where every addend is 0 mod M).
mlir::FailureOr<select::Inventory> residueAdditions(math::ExactExprs &x, normalize::Queries &queries, XId width,
                                                    const Integer &coefficient, const Integer &modulus) {
  using Key = std::array<Integer, 3>;
  using Counts = std::map<Key, std::vector<Integer>>;
  const auto known = std::make_shared<Counts>();
  const auto adders = std::make_shared<std::map<Integer, ResiduePrices>>();
  const auto countAt = [&x, known,
                        adders](std::span<const Integer> args,
                                const math::Context &) -> std::expected<std::optional<Integer>, math::Error> {
    if (args.size() != 4) {
      return math::internal_error("the modular addition count needs a width, coefficient, modulus and gate slot");
    }
    const Key key{args[0], args[1], args[2]};
    auto found = known->find(key);
    if (found == known->end()) {
      auto prices = adders->find(key[2]);
      if (prices == adders->end()) {
        const auto groups = adder(x, x.number(Rational(0)), key[2], 1).groups.size();
        prices = adders->emplace(key[2], ResiduePrices{.groups = groups}).first;
      }
      auto counts = additionCounts(x, key[0], key[1], key[2], prices->second);
      if (!counts) {
        return std::unexpected(std::move(counts).error());
      }
      found = known->emplace(key, *std::move(counts)).first;
    }
    const auto slot = args[3].as_natural_at_most(found->second.size() - 1);
    if (!slot) {
      return math::internal_error("the modular addition count needs a valid gate slot");
    }
    return found->second[*slot];
  };
  const auto function = x.function("modular-additions", countAt);
  const auto count = [&](std::size_t slot) {
    const std::array<XId, 4> args{width, x.number(Rational(coefficient)), x.number(Rational(modulus)),
                                  x.number(Rational(Integer::from_natural(slot)))};
    return queries.answered(x.call(function, args));
  };
  select::Inventory out = adder(x, x.number(Rational(0)), modulus, 1);
  for (const auto [slot, group] : llvm::enumerate(out.groups)) {
    MARBLE_CHECK(gates, count(slot));
    group.count = *gates;
  }
  MARBLE_CHECK(carries, count(out.groups.size()));
  MARBLE_CHECK(flag, count(out.groups.size() + 1));
  out.temporaries = *carries;
  out.beside = *flag;
  return out;
}

// An inventory priced for one step: its groups appended, its carries the step's temporaries, its flag beside them
// (one stretch of the list: a list with such steps has a run at its root, a step with a block).
void appendStretch(PriceContext &ctx, select::Inventory priced) {
  llvm::append_range(ctx.inventory.groups, priced.groups);
  ctx.inventory.ancillas = ctx.exact.add(ctx.inventory.ancillas, priced.ancillas);
  // The stretch's temporaries are the step's own (a stretch starts at none): its carries as the lemma counts them.
  const XId none = ctx.exact.number(Rational(0));
  ctx.inventory.temporaries = ctx.inventory.temporaries == none
                                  ? priced.temporaries
                                  : ctx.exact.max(ctx.inventory.temporaries, priced.temporaries);
  if (priced.beside)
    ctx.inventory.beside = ctx.inventory.beside ? ctx.exact.max(*ctx.inventory.beside, *priced.beside) : *priced.beside;
}

// ---- add(r, k, M, 0) ----
//   modularAdd   wires[0] = r; values = {k, M}; inverse: the add of −k mod M

mlir::LogicalResult priceModularAdd(PriceContext &ctx, const Step &step, PricePass) {
  auto &x = ctx.exact;
  const auto modulus = closedInteger(x, step.values[1]);
  if (!modulus || modulus->sign() <= 0)
    return ctx.stop(step, "a modular add whose modulus is not a closed positive integer");
  const XId m = step.values[1];
  const XId reduced = x.mod(step.values[0], m);
  const XId k = step.inverse ? x.mod(x.sub(m, reduced), m) : reduced;
  appendStretch(ctx, adder(x, k, *modulus, ctx.controls.count));
  return mlir::success();
}

mlir::LogicalResult writeModularAdd(WriteContext &ctx, const Step &step) {
  MARBLE_CHECK(target, ctx.qubits(step.wires.front()));
  MARBLE_CHECK(constant, ctx.count(step.values[0]));
  MARBLE_CHECK(modulus, ctx.count(step.values[1]));
  circuit::addConstantModulus(ctx.builder(), *target, step.inverse ? Integer(0) - *constant : *constant, *modulus);
  return mlir::success();
}

// ---- the run: repeat(bits j, controlled_by(x.bit(j), add(r, c·2^j, M, 0))) ----
//   residueRun   binder; values = {count, first (0), c, M}; blocks[0] = the body; inverse: values downwards, each add
//                of −c·2^j mod M (its body inverted where built)

mlir::LogicalResult priceResidueRun(PriceContext &ctx, const Step &step, PricePass) {
  auto &x = ctx.exact;
  const auto coefficient = closedInteger(x, step.values[2]);
  const auto modulus = closedInteger(x, step.values[3]);
  if (!coefficient || !modulus || modulus->sign() <= 0)
    return ctx.stop(step, "a run of modular adds whose coefficient and modulus are not closed integers");
  MARBLE_CHECK(run, residueAdditions(x, ctx.queries, step.values[0],
                                     step.inverse ? Integer(0) - *coefficient : *coefficient, *modulus));
  appendStretch(ctx, *std::move(run));
  return mlir::success();
}

mlir::LogicalResult writeByBlocks(WriteContext &ctx, const Step &step) {
  return ctx.internalError(step, "This step is written by the step writer.");
}

mlir::FailureOr<Integer> runIterations(WriteContext &ctx, const Step &step) { return ctx.count(step.values[0]); }

std::unique_ptr<BlockScope> enterRun(WriteContext &, const Step &) { return std::make_unique<BlockScope>(); }

// The operands of add(r, constant, modulus, padded): four, the constant no qubits.
bool isModularAddOfConstant(const StepBuilder &builder, Term node) {
  if (builder.verbOf(node) != Op::addTo || builder.literalOf(node) != 0)
    return false;
  const auto parts = builder.operands(node);
  if (parts.size() != 4)
    return false;
  const auto sort = builder.sortOf(parts[1]);
  return sort == marble::declaration::detail::Sort::index || sort == marble::declaration::detail::Sort::formula;
}

} // namespace

bool acceptsModularAdd(const StepBuilder &builder, Term node) { return isModularAddOfConstant(builder, node); }

mlir::LogicalResult emitModularAdd(StepBuilder &builder, Term node) {
  const auto parts = builder.operands(node);
  const auto target = builder.wires(parts[0]);
  const auto constant = builder.value(parts[1]);
  const auto modulus = builder.value(parts[2]);
  const auto padded = builder.value(parts[3]);
  if (!target || !constant || !modulus || !padded)
    return builder.stop(node, "a modular add whose operands are not resolved");
  if (builder.exact().is_zero(*padded) != math::Truth::yes)
    return builder.stop(node, "a modular add of padded values (its flag held)");
  builder.emit(
      Step{.kind = &modularAdd, .wires = {*target}, .values = {*constant, *modulus}, .source = builder.sourceOf(node)});
  return mlir::success();
}

// The body controlled_by(x.bit(j), add(r, c * power_of_two(j), M, padded)) of a repeat binding j.
bool acceptsResidueRun(const StepBuilder &builder, Term node) {
  const auto parts = builder.operands(node);
  if (parts.size() != 3 || builder.verbOf(parts[0]) != Op::interval || builder.verbOf(parts[2]) != Op::controlled)
    return false;
  const Term binder = parts[1];
  const auto body = builder.operands(parts[2]);
  if (body.size() != 2 || builder.verbOf(body[0]) != Op::wireIs || !isModularAddOfConstant(builder, body[1]))
    return false;
  const auto test = builder.operands(body[0]);
  if (builder.verbOf(test[0]) != Op::qubitAt || builder.operands(test[0])[1] != binder)
    return false;
  const auto constant = builder.operands(body[1])[1];
  if (builder.verbOf(constant) != Op::multiply)
    return false;
  const auto power = builder.operands(constant)[1];
  if (builder.verbOf(power) != Op::power)
    return false;
  const auto bounds = builder.operands(power);
  return builder.verbOf(bounds[0]) == Op::integer && builder.literalOf(bounds[0]) == 2 && bounds[1] == binder;
}

mlir::LogicalResult emitResidueRun(StepBuilder &builder, Term node) {
  auto &exact = builder.exact();
  const auto parts = builder.operands(node);
  const auto bounds = builder.operands(parts[0]);
  const auto first = builder.value(bounds[0]);
  const auto last = builder.value(bounds[1]);
  const auto add = builder.operands(builder.operands(parts[2])[1]);
  const auto coefficient = builder.value(builder.operands(add[1])[0]);
  const auto modulus = builder.value(add[2]);
  if (!first || !last || !coefficient || !modulus)
    return builder.stop(node, "a run of modular adds whose bounds, coefficient or modulus have no exact value");
  if (exact.is_zero(*first) != math::Truth::yes)
    return builder.stop(node, "a run of modular adds over bits that do not start at 0");
  const Binder binder = builder.bind(parts[1]);
  MARBLE_CHECK(body, builder.interpretBlock(parts[2]));
  builder.emit(Step{.kind = &residueRun,
                    .values = {exact.max(number(exact, 0), *last), *first, *coefficient, *modulus},
                    .blocks = {*body},
                    .binder = binder,
                    .source = builder.sourceOf(node)});
  return mlir::success();
}

const StepKind modularAdd{.name = "add a constant modulo",
                          .passes = gatesPass,
                          .price = priceModularAdd,
                          .write = writeModularAdd,
                          .underControls = true};

const StepKind residueRun{.name = "controlled modular adds over a register's bits",
                          .passes = gatesPass,
                          .price = priceResidueRun,
                          .write = writeByBlocks,
                          .enter = enterRun,
                          .iterations = runIterations,
                          .writtenWires = 0};

} // namespace marble::construct::steps
