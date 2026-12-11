// The forms and kinds the arithmetic verbs need beyond the step list's core kinds (StepFormsArithmeticMaps.h). Each
// kind is one gadget (the gather's offset adds, the tight gather's corner gates, the
// exclusive shifts' residue adds, the fibres' and the map's moves, the map's register adds and lookups), priced by the
// lemma that counted it, moved here from the family's own lemma file.

#include "Construct/StepFormsArithmeticMaps.h"

#include <array>
#include <bit>
#include <format>
#include <map>
#include <span>

#include "Construct/Arithmetic.h"
#include "Construct/CircuitWords.h"
#include "Construct/LookupMapPlan.h"
#include "Construct/Registers.h"
#include "marble/Circuit/Gadgets.h"
#include "marble/Support/Check.h"
#include "marble/math/Denotation.h"
#include "llvm/ADT/DenseMap.h"

namespace marble::construct::steps {
namespace {

using circuit::Control;
using circuit::Qubit;
using math::Integer;
using math::Rational;
using math::XId;
namespace words = marble::declaration;
using Op = words::detail::Operation;

constexpr std::uint8_t gatesPass = 1U << static_cast<unsigned>(PricePass::gates);

// ---------------------------------------------------------------------------------------------------------------
// Held qubits: a modular adder's persistent flag, a lookup's addend register. A held qubit stays allocated to the end
// of the circuit, where the writer lists it among the qubits to postselect on 0.
// ---------------------------------------------------------------------------------------------------------------

// A modular adder's flag: held (a form's add, values[at] = 1) or postselected at once (an assign's step, 0).
mlir::LogicalResult holdOrPostselect(WriteContext &ctx, const Step &step, std::size_t at,
                                     const std::optional<mlir::Value> &flag) {
  MARBLE_CHECK(held, ctx.count(step.values[at]));
  if (flag && held->is_zero())
    ctx.builder().postselect(*flag);
  return mlir::success();
}

// ---------------------------------------------------------------------------------------------------------------
// Operand helpers
// ---------------------------------------------------------------------------------------------------------------

XId zero(PriceContext &ctx) { return ctx.exact.number(Rational(0)); }
XId one(PriceContext &ctx) { return ctx.exact.number(Rational(1)); }

// Whether the operation names a list of qubits (the verbs that make one), as opposed to an index or a formula.
bool namesQubits(Verb verb) {
  return verb == Op::qubits || verb == Op::lowest || verb == Op::from || verb == Op::where || verb == Op::temporary ||
         verb == Op::joined || verb == Op::above || verb == Op::below || verb == Op::component ||
         verb == Op::qubitsHolding;
}

bool operandNamesQubits(const StepBuilder &builder, Term node, std::size_t at) {
  const auto operands = builder.operands(node);
  return at < operands.size() && namesQubits(builder.verbOf(operands[at]));
}

// A table add's literal: kind * 8 + steps + 1, plus the modular bit (CircuitWords.h).
struct TableLiteral {
  bool present = false;
  bool modular = false;
  bool listed = false;
  words::TableSteps steps = words::TableSteps::lookup;
};
TableLiteral tableLiteralOf(std::int64_t literal) {
  TableLiteral out;
  if (literal <= 0)
    return out;
  out.present = true;
  const auto unsignedLiteral = static_cast<std::uint64_t>(literal);
  out.modular = (unsignedLiteral & static_cast<std::uint64_t>(words::detail::modularTableBit)) != 0;
  const auto rest =
      static_cast<std::int64_t>((unsignedLiteral & ~static_cast<std::uint64_t>(words::detail::modularTableBit)) - 1);
  out.listed = rest / 8 == static_cast<std::int64_t>(words::detail::TableKind::listed);
  out.steps = static_cast<words::TableSteps>(rest % 8);
  return out;
}

std::optional<std::vector<Value>> readValues(StepBuilder &builder, llvm::ArrayRef<Term> terms) {
  std::vector<Value> out;
  for (const Term term : terms) {
    const auto value = builder.value(term);
    if (!value)
      return std::nullopt;
    out.push_back(*value);
  }
  return out;
}

// The kind's writer called with the qubits of a step's operands, as std::vectors.
mlir::FailureOr<std::vector<Qubit>> qubitsOf(WriteContext &ctx, const Wires &wires) {
  MARBLE_CHECK(qubits, ctx.qubits(wires));
  return std::vector<Qubit>(qubits->begin(), qubits->end());
}

// ---------------------------------------------------------------------------------------------------------------
// copy(constant, q): X on the one bits of the constant
// ---------------------------------------------------------------------------------------------------------------
//   copyConstant   wires[0] = q; values[0] = the constant

// A stretch of one step (the gates of one gadget with the temporaries it holds at its peak): its gates join the
// inventory's totals, and it is a phase of its own for the peak, as select::phased composes the stretches of a lemma.
void addStretch(PriceContext &ctx, select::Inventory stretch) {
  llvm::append_range(ctx.inventory.groups, stretch.groups);
  if (stretch.beside)
    ctx.inventory.beside =
        ctx.inventory.beside ? ctx.exact.max(*ctx.inventory.beside, *stretch.beside) : stretch.beside;
  select::appendPhase(ctx.inventory, std::move(stretch));
}

// under the controls in force (a body of controlled_by(q == v, ...): the core's form):
// one X a one bit, each under them.
mlir::LogicalResult priceCopyConstant(PriceContext &ctx, const Step &step, PricePass) {
  appendUnderControls(ctx, step,
                      {select::GateGroup{.kind = select::GateKind::x, .count = ctx.exact.popcount(step.values[0])}});
  return mlir::success();
}
mlir::LogicalResult writeCopyConstant(WriteContext &ctx, const Step &step) {
  MARBLE_CHECK(k, ctx.count(step.values[0]));
  MARBLE_CHECK(qubits, ctx.qubits(step.wires[0]));
  for (std::size_t bit = 0; bit < qubits->size(); ++bit) {
    if (math::bit(*k, static_cast<unsigned>(bit)))
      ctx.builder().x((*qubits)[bit]);
  }
  return mlir::success();
}

// ---------------------------------------------------------------------------------------------------------------
// add(q, constant, modulus, padded): x += k mod M on the low w(M) qubits of q
// ---------------------------------------------------------------------------------------------------------------
//   addConstantModulus   wires[0] = q; values = {k, M, padded, held}; inverse: the add of -k mod M
//   M a power of 2: the constant adder under the controls in force folded into one (circuit::addConstantUnder);
//   else circuit::addConstantModulo, its flag persistent where `padded` is positive and held.

mlir::LogicalResult priceAddConstantModulus(PriceContext &ctx, const Step &step, PricePass) {
  math::ExactExprs &x = ctx.exact;
  const XId modulus = step.values[1];
  const XId k = step.inverse ? x.mod(x.sub(modulus, step.values[0]), modulus) : step.values[0];
  select::Inventory a{.width = zero(ctx), .ancillas = zero(ctx), .temporaries = zero(ctx)};
  const Temporaries held = cyclicAdderLemma(x, x.width(modulus), k, modulus, step.values[2], 0, one(ctx), a);
  a.temporaries = held.laddered;
  a.beside = held.beside;
  ctx.ancillas.push_back(a.ancillas);
  a.ancillas = zero(ctx);
  addStretch(ctx, std::move(a));
  return mlir::success();
}
mlir::LogicalResult writeAddConstantModulus(WriteContext &ctx, const Step &step) {
  circuit::CircuitBuilder &b = ctx.builder();
  MARBLE_CHECK(k, ctx.count(step.values[0]));
  MARBLE_CHECK(modulus, ctx.count(step.values[1]));
  MARBLE_CHECK(padded, ctx.count(step.values[2]));
  MARBLE_CHECK(qubits, ctx.qubits(step.wires[0]));
  const auto width = static_cast<unsigned>(math::register_width(*modulus));
  if (qubits->size() < width)
    return ctx.internalError(step, "a modular add needs w(M) qubits");
  const llvm::ArrayRef<Qubit> low = llvm::ArrayRef(*qubits).take_front(width);
  const Integer reduced = math::denotation::mod(step.inverse ? Integer(0) - *k : *k, *modulus); // + k mod M, in [0, M)
  if (math::popcount(*modulus) <= 1) { // a cyclic shift: the controls in force folded into one
    circuit::addConstantUnder(b, low, reduced);
  } else if (reduced.sign() > 0) {
    return holdOrPostselect(ctx, step, 3, circuit::addConstantModulo(b, low, reduced, *modulus, padded->sign() > 0));
  }
  return mlir::success();
}

// ---------------------------------------------------------------------------------------------------------------
// add(q, p, modulus, padded): x += v mod M for registers of w(M) qubits (x -= v where inverse)
// ---------------------------------------------------------------------------------------------------------------
//   addRegisterModulusKind   wires[0] = q, wires[1] = p (the same width); values = {M, padded, held}
//   M not a power of 2: circuit::addRegisterModulus, its flag held where padded; else the register adder on those bits
//   (mod 2^w), with the complements around it for the subtraction.

mlir::LogicalResult priceAddRegisterModulus(PriceContext &ctx, const Step &step, PricePass) {
  select::Inventory a{.width = zero(ctx), .ancillas = zero(ctx), .temporaries = zero(ctx)};
  const Temporaries held = registerModularAdderLemma(ctx.exact, ctx.width(step.wires[0]), step.values[0], step.inverse,
                                                     step.values[1], one(ctx), a);
  a.temporaries = held.laddered;
  a.beside = held.beside;
  ctx.ancillas.push_back(a.ancillas);
  a.ancillas = zero(ctx);
  addStretch(ctx, std::move(a));
  return mlir::success();
}

void complement(circuit::CircuitBuilder &b, llvm::ArrayRef<Qubit> qubits, bool on) {
  for (const Qubit q : qubits) {
    if (on)
      b.x(q); // y - R = not(not(y) + R)
  }
}

mlir::LogicalResult writeAddRegisterModulus(WriteContext &ctx, const Step &step) {
  circuit::CircuitBuilder &b = ctx.builder();
  MARBLE_CHECK(modulus, ctx.count(step.values[0]));
  MARBLE_CHECK(padded, ctx.count(step.values[1]));
  MARBLE_CHECK(x, qubitsOf(ctx, step.wires[0]));
  MARBLE_CHECK(v, qubitsOf(ctx, step.wires[1]));
  if (x->size() != v->size())
    return ctx.internalError(step, "a register add's two registers must have the same width");
  if (math::popcount(*modulus) > 1)
    return holdOrPostselect(ctx, step, 2,
                            circuit::addRegisterModulus(b, *x, *v, *modulus, step.inverse, padded->sign() > 0));
  complement(b, *x, step.inverse);
  circuit::addRegister(b, *x, *v);
  complement(b, *x, step.inverse);
  return mlir::success();
}

// ---------------------------------------------------------------------------------------------------------------
// subtract(q, p): q -= p, the complements around the register adder
// ---------------------------------------------------------------------------------------------------------------
//   subtractRegister   wires[0] = q, wires[1] = p (the same width); inverse: the add

mlir::LogicalResult priceSubtractRegister(PriceContext &ctx, const Step &step, PricePass) {
  math::ExactExprs &x = ctx.exact;
  const XId w = ctx.width(step.wires[0]);
  select::Inventory a{.width = zero(ctx), .ancillas = zero(ctx), .temporaries = zero(ctx)};
  a.groups.push_back(select::GateGroup{.kind = select::GateKind::x, .count = x.mul(x.number(Rational(2)), w)});
  a.temporaries = registerAdderLemma(x, w, one(ctx), a);
  addStretch(ctx, std::move(a));
  return mlir::success();
}
mlir::LogicalResult writeSubtractRegister(WriteContext &ctx, const Step &step) {
  circuit::CircuitBuilder &b = ctx.builder();
  MARBLE_CHECK(x, qubitsOf(ctx, step.wires[0]));
  MARBLE_CHECK(v, qubitsOf(ctx, step.wires[1]));
  if (x->size() != v->size())
    return ctx.internalError(step, "a register subtract's two registers must have the same width");
  complement(b, *x, !step.inverse);
  circuit::addRegister(b, *x, *v);
  complement(b, *x, !step.inverse);
  return mlir::success();
}

// ---------------------------------------------------------------------------------------------------------------
// multiply
// ---------------------------------------------------------------------------------------------------------------
//   multiplyOddKind    wires[0] = q; values[0] = u (odd): q = u q mod 2^w in place (circuit::multiplyOdd)
//   multiplyUnitKind   wires[0] = q; values = {c, M}: q = c q mod M in place (circuit::multiplyInPlace)

mlir::LogicalResult priceMultiplyOdd(PriceContext &ctx, const Step &step, PricePass) {
  select::Inventory a{.width = zero(ctx), .ancillas = zero(ctx), .temporaries = zero(ctx)};
  const auto carries = multiplierLemma(ctx.exact, ctx.width(step.wires[0]), step.values[0], one(ctx), a);
  if (!carries)
    return ctx.stop(step, "multiply by an odd constant");
  a.temporaries = *carries;
  addStretch(ctx, std::move(a));
  return mlir::success();
}
mlir::LogicalResult writeMultiplyOdd(WriteContext &ctx, const Step &step) {
  if (step.inverse)
    return ctx.internalError(step, "the inverse of a multiplication by an odd constant is not written");
  MARBLE_CHECK(u, ctx.count(step.values[0]));
  MARBLE_CHECK(x, qubitsOf(ctx, step.wires[0]));
  circuit::multiplyOdd(ctx.builder(), *x, *u);
  return mlir::success();
}
mlir::LogicalResult priceMultiplyUnit(PriceContext &ctx, const Step &step, PricePass) {
  // No exact lemma outside the Fourier tally (FourierLemma.cpp prices its own multiplications).
  return ctx.stop(step, "multiply by a unit modulo M");
}
mlir::LogicalResult writeMultiplyUnit(WriteContext &ctx, const Step &step) {
  if (step.inverse)
    return ctx.internalError(step, "the inverse of a multiplication by a unit is not written");
  MARBLE_CHECK(c, ctx.count(step.values[0]));
  MARBLE_CHECK(modulus, ctx.count(step.values[1]));
  MARBLE_CHECK(x, qubitsOf(ctx, step.wires[0]));
  circuit::multiplyInPlace(ctx.builder(), *x, *c, *modulus);
  return mlir::success();
}

// ---------------------------------------------------------------------------------------------------------------
// add(q, p, table, steps): q += table[value of p]
// ---------------------------------------------------------------------------------------------------------------
//   addTable   wires[0] = q (the destination: its low qubits are the adder's register), wires[1] = p (the register
//              read); values = {M, padded} where modular; payload = TableAdd (the steps, the table's values).
//   equal_values_grouped  the table's nonzero values grouped, a subcube once under the literals its members share,
//                         any other group once per member under all of p's literals
//   each_bit              the table's one entry s, s * 2^b added under p's bit b
//   each_value            ShiftCircuit.cpp: each value r its own constant adder under the literals of [p = r]
//   lookup / each_value_chained   MapLowerRegister.cpp's lookup and per-value forms (lookup_map::plan's phases)

struct TableAdd {
  words::TableSteps steps = words::TableSteps::lookup;
  bool modular = false;
  std::vector<Value> table;
  bool held = true; // the modular adder's flag held to the scope's close, else postselected at once (an assign's)
  friend bool operator==(const TableAdd &, const TableAdd &) = default;
};

bool sameTableAdd(const void *a, const void *b) {
  return *static_cast<const TableAdd *>(a) == *static_cast<const TableAdd *>(b);
}
const TableAdd &tableOf(const Step &step) { return *static_cast<const TableAdd *>(step.payload.get()); }

// The table's values at the target.
mlir::FailureOr<std::vector<Integer>> tableAt(WriteContext &ctx, const TableAdd &table) {
  std::vector<Integer> out;
  out.reserve(table.table.size());
  for (const Value value : table.table) {
    MARBLE_CHECK(at, ctx.count(value));
    out.push_back(*at);
  }
  return out;
}

// The addend into a register of `width` qubits as the plain adder takes it (mod 2^width) or the modular one (mod M, in
// [0, M)); a modular add of 0 adds nothing.
struct Addend {
  Integer k;
  bool nothing = false;
};
Addend addendOf(const Integer &value, unsigned width, const std::optional<Integer> &modulus) {
  if (!modulus)
    return {.k = math::modulo_power2(value, width), .nothing = false};
  const Integer k = math::denotation::mod(value, *modulus);
  return {.k = k, .nothing = k.is_zero()};
}

// One add of `value` into `reg`, under the literals of p given as `own` (the controls in force stay in force).
// Plain: the constant adder under controls folded or not, whichever has fewer ANDs; modular, M not a power of 2: the
// modular adder with the literals in force over every gate, its flag held; M a power of 2: the constant adder under
// the literals.
void addUnder(WriteContext &ctx, llvm::ArrayRef<Qubit> reg, const Integer &value, const std::optional<Integer> &modulus,
              llvm::ArrayRef<Control> own) {
  circuit::CircuitBuilder &b = ctx.builder();
  if (!modulus) {
    circuit::addConstantUnder(b, reg, math::modulo_power2(value, static_cast<unsigned>(reg.size())), own);
    return;
  }
  const llvm::ArrayRef<Qubit> low = reg.take_front(math::register_width(*modulus));
  const Addend a = addendOf(value, static_cast<unsigned>(low.size()), modulus);
  if (a.nothing)
    return;
  if (math::popcount(*modulus) <= 1) {
    circuit::addConstantUnder(b, low, a.k, own);
    return;
  }
  const circuit::CircuitBuilder::Controlled under(b, own);
  (void)circuit::addConstantModulo(b, low, a.k, *modulus, true); // its flag is held
}

mlir::LogicalResult writeTableEachBit(WriteContext &ctx, const Step &step, const std::vector<Integer> &table,
                                      const std::optional<Integer> &modulus, llvm::ArrayRef<Qubit> q,
                                      llvm::ArrayRef<Qubit> p) {
  circuit::CircuitBuilder &b = ctx.builder();
  if (table.empty())
    return mlir::success();
  for (std::size_t bit = 0; bit < p.size(); ++bit) { // the table's one entry s: s * 2^bit under bit `bit` of p
    const Integer value = table.front() * math::power2(bit);
    const circuit::CircuitBuilder::Controlled under(b, {Control{.qubit = p[bit], .value = true}});
    if (!modulus) { // the control in force over every gate of the adder
      circuit::addConstant(b, q, math::modulo_power2(value, static_cast<unsigned>(q.size())));
      continue;
    }
    const llvm::ArrayRef<Qubit> low = q.take_front(math::register_width(*modulus));
    const Addend a = addendOf(value, static_cast<unsigned>(low.size()), modulus);
    if (a.nothing)
      continue;
    if (math::popcount(*modulus) > 1) {
      (void)circuit::addConstantModulo(b, low, a.k, *modulus, true); // its flag is held
    } else {
      circuit::addConstant(b, low, a.k);
    }
  }
  (void)step;
  return mlir::success();
}

mlir::LogicalResult writeTableLookup(WriteContext &ctx, const Step &step, const TableAdd &table,
                                     const std::vector<Integer> &values, const std::optional<Integer> &modulus,
                                     bool padded, llvm::ArrayRef<Qubit> q, llvm::ArrayRef<Qubit> p) {
  circuit::CircuitBuilder &b = ctx.builder();
  const bool perValue = table.steps == words::TableSteps::each_value_chained;
  const auto bits = static_cast<unsigned>(q.size());
  if (bits == 0)
    return mlir::success(); // a zero-width destination has neither operations nor scratch
  // the entry's value as the adder takes it, and whether it does anything: width > 0 and a nonzero value
  std::vector<Addend> entries;
  entries.reserve(values.size());
  for (const Integer &value : values)
    entries.push_back(addendOf(value, bits, modulus));
  const auto active = [&](std::size_t entry) { return !entries[entry].k.is_zero(); };
  const bool modularAddition = modulus && math::popcount(*modulus) > 1;
  static constexpr std::array lookupPhases{lookup_map::Phase::allocateAddend, lookup_map::Phase::lookup,
                                           lookup_map::Phase::addRegister, lookup_map::Phase::lookup};
  static constexpr std::array constantPhases{lookup_map::Phase::addPerValue};
  const std::span<const lookup_map::Phase> phases =
      perValue ? std::span<const lookup_map::Phase>(constantPhases) : std::span<const lookup_map::Phase>(lookupPhases);
  std::vector<Qubit> addend;
  for (const lookup_map::Phase phase : phases) {
    switch (phase) {
    case lookup_map::Phase::allocateAddend: {
      addend = circuit::CircuitBuilder::qubits(b.alloc(bits)); // held: back at 0 after the second lookup
      break;
    }
    case lookup_map::Phase::lookup: {
      const circuit::CircuitBuilder::Uncontrolled off(b);
      for (std::size_t entry = 0; entry < entries.size(); ++entry) {
        if (!active(entry))
          continue;
        circuit::whenEquals(b, p, Integer(static_cast<std::int64_t>(entry)), [&](std::optional<Control> control) {
          for (unsigned bit = 0; bit < bits; ++bit) {
            if (math::bit(entries[entry].k, bit))
              b.x(addend[bit], control ? llvm::ArrayRef<Control>(*control) : llvm::ArrayRef<Control>());
          }
        });
      }
      break;
    }
    case lookup_map::Phase::addRegister:
      if (modularAddition) {
        if (const std::optional<mlir::Value> flag =
                circuit::addRegisterModulus(b, q, addend, *modulus, false, padded)) {
          if (!table.held)
            b.postselect(*flag);
        }
      } else {
        circuit::addRegister(b, q, addend);
      }
      break;
    case lookup_map::Phase::addPerValue:
      for (std::size_t entry = 0; entry < entries.size(); ++entry) {
        if (!active(entry))
          continue;
        circuit::whenEquals(b, p, Integer(static_cast<std::int64_t>(entry)), [&](std::optional<Control> control) {
          if (control)
            circuit::addConstantControlled(b, q, entries[entry].k, *control);
          else
            circuit::addConstant(b, q, entries[entry].k);
        });
      }
      break;
    }
  }
  (void)step;
  return mlir::success();
}

mlir::LogicalResult writeAddTable(WriteContext &ctx, const Step &step) {
  const circuit::CircuitBuilder &b = ctx.builder();
  const TableAdd &table = tableOf(step);
  MARBLE_CHECK(q, qubitsOf(ctx, step.wires[0]));
  MARBLE_CHECK(p, qubitsOf(ctx, step.wires[1]));
  MARBLE_CHECK(values, tableAt(ctx, table));
  std::optional<Integer> modulus;
  bool padded = false;
  if (table.modular) {
    MARBLE_CHECK(m, ctx.count(step.values[0]));
    MARBLE_CHECK(pd, ctx.count(step.values[1]));
    modulus = *m;
    padded = pd->sign() > 0;
  }
  switch (table.steps) {
  case words::TableSteps::each_bit:
    return writeTableEachBit(ctx, step, *values, modulus, *q, *p);
  case words::TableSteps::equal_values_grouped: {
    const auto bits = static_cast<unsigned>(p->size());
    for (const GroupedAdd &group : equalValueGroups(*values, bits)) {
      std::vector<Control> own;
      own.reserve(group.literals.size());
      for (const auto &[bit, value] : group.literals)
        own.push_back(Control{.qubit = (*p)[bit], .value = value});
      addUnder(ctx, *q, group.value, modulus, own);
    }
    return mlir::success();
  }
  case words::TableSteps::each_value:
    for (std::size_t r = 0; r < values->size(); ++r) {
      const std::optional<std::vector<Control>> chosen =
          circuit::equalityLiterals(*p, Integer(static_cast<std::int64_t>(r)));
      if (!chosen)
        return ctx.internalError(step, std::format("The table's value {} is not one of the register's values", r));
      addUnder(ctx, *q, (*values)[r], modulus, *chosen);
    }
    return mlir::success();
  case words::TableSteps::lookup:
  case words::TableSteps::each_value_chained:
    return writeTableLookup(ctx, step, table, *values, modulus, padded, *q, *p);
  }
  (void)b;
  return ctx.internalError(step, "an unknown way of adding a table");
}

// A zero-width fresh register's price: the lemma's ancillas of a lookup's addend.
mlir::LogicalResult priceAddTable(PriceContext &ctx, const Step &step, PricePass) {
  math::ExactExprs &x = ctx.exact;
  const TableAdd &table = tableOf(step);
  const XId z = zero(ctx);
  const XId w = ctx.width(step.wires[0]);
  const XId indexWidth = ctx.width(step.wires[1]);
  const std::optional<XId> modulus = table.modular ? std::optional<XId>(step.values[0]) : std::nullopt;
  const XId padded = table.modular ? step.values[1] : z;
  // The addend as the adder takes it: mod 2^w, or mod M.
  const auto reduced = [&](XId value) {
    return modulus ? x.mod(value, *modulus) : x.mod(value, x.pow(x.number(Rational(2)), w));
  };

  // The nonzero integer values of a constant table, for the groups that depend on them.
  std::vector<Integer> integers;
  const auto constants = [&]() -> bool {
    integers.clear();
    for (const Value value : table.table) {
      const std::optional<Rational> r = x.rational(value);
      if (!r || r->denominator() != Integer(1))
        return false;
      integers.push_back(r->numerator());
    }
    return true;
  };

  switch (table.steps) {
  case words::TableSteps::each_bit: {
    // s * 2^b added with bit b of p in force over every gate of the adder (one control)
    const std::optional<Rational> bits = x.rational(indexWidth);
    if (table.table.empty() || !bits || bits->denominator() != Integer(1))
      return ctx.stop(step, "a table added bit by bit: the register's width must be a constant");
    const auto count = bits->numerator().as_natural_at_most(64).value_or(0);
    for (std::uint64_t bit = 0; bit < count; ++bit) {
      const XId value = x.mul(table.table.front(), x.number(Rational(math::power2(bit))));
      select::Inventory a{.width = z, .ancillas = z, .temporaries = z};
      if (modulus) {
        const Temporaries held = modularAdderLemma(x, x.width(*modulus), reduced(value), *modulus, padded, one(ctx), a);
        a.temporaries = held.laddered;
        a.beside = held.beside;
      } else {
        a.temporaries = adderLemma(x, w, reduced(value), one(ctx), a);
      }
      select::Inventory under = select::controlled(a, 1);
      ctx.ancillas.push_back(a.ancillas);
      under.ancillas = z;
      addStretch(ctx, std::move(under));
    }
    return mlir::success();
  }
  case words::TableSteps::equal_values_grouped: {
    if (!constants() || !x.rational(indexWidth))
      return ctx.stop(step, "a table added by groups of equal values: its values and register must be constants");
    const auto bits = static_cast<unsigned>(x.rational(indexWidth)->numerator().as_natural_at_most(64).value_or(0));
    for (const GroupedAdd &group : equalValueGroups(integers, bits)) {
      const XId k = x.number(Rational(group.value));
      select::Inventory stretch{.width = z, .ancillas = z, .temporaries = z};
      const auto own = static_cast<unsigned>(group.literals.size());
      if (modulus) {
        const Temporaries held =
            cyclicAdderLemma(x, x.width(*modulus), reduced(k), *modulus, one(ctx), own, one(ctx), stretch);
        stretch.temporaries = held.laddered;
        stretch.beside = held.beside;
      } else {
        stretch.beside = adderUnderLemma(x, w, reduced(k), own, one(ctx), stretch);
      }
      ctx.ancillas.push_back(stretch.ancillas);
      stretch.ancillas = z;
      addStretch(ctx, std::move(stretch));
    }
    return mlir::success();
  }
  case words::TableSteps::each_value: {
    // each value its own constant adder under the b literals of [p = r] (nothing where it is 0); the counts are bounds,
    // as main's exclusive shift stated them (its price claimed CountBound)
    ctx.claim = select::CountBound{};
    const auto own = x.rational(indexWidth);
    if (!own)
      return ctx.stop(step, "a table added value by value: the register's width must be a constant");
    for (const Value value : table.table) {
      select::Inventory stretch{.width = z, .ancillas = z, .temporaries = z};
      stretch.beside = adderUnderLemma(x, w, reduced(value),
                                       static_cast<unsigned>(own->numerator().as_natural_at_most(64).value_or(0)),
                                       one(ctx), stretch);
      addStretch(ctx, std::move(stretch));
    }
    return mlir::success();
  }
  case words::TableSteps::lookup:
  case words::TableSteps::each_value_chained: {
    const bool perValue = table.steps == words::TableSteps::each_value_chained;
    std::vector<XId> values;
    values.reserve(table.table.size());
    for (const Value value : table.table)
      values.push_back(reduced(value));
    const lookup_map::ConstructionPlan plan = lookup_map::plan(x, w, indexWidth, modulus, values);
    // the stretches of MapLemma.cpp's lookupStep, one gadget each for the peak
    const auto temporary = [&](XId n) { ctx.workspace.push_back(n); };
    temporary(z);
    for (const lookup_map::Phase phase : plan.phases(perValue)) {
      switch (phase) {
      case lookup_map::Phase::allocateAddend:
        ctx.ancillas.push_back(plan.additionWidth);
        break;
      case lookup_map::Phase::lookup: {
        // One stretch (the lemma's: its gates since the last, with the lookup's temporaries): gates left loose
        // beside the stretches of the adds are not counted with them.
        select::Inventory looked{.width = z, .ancillas = z, .temporaries = plan.lookupTemporaries};
        const auto group = [&](select::GateKind kind, unsigned controls, XId count) {
          looked.groups.push_back(
              select::GateGroup{.kind = kind, .controls = controls, .count = count, .cancels = true});
        };
        for (const lookup_map::Entry &entry : plan.entries) {
          group(select::GateKind::andGate, 0, entry.equalityTemporaries);
          const XId flips = x.mul(entry.active, x.popcount(entry.value));
          group(select::GateKind::x, 1, x.mul(flips, plan.indexHasBits));
          group(select::GateKind::x, 0, x.mul(flips, x.sub(one(ctx), plan.indexHasBits)));
        }
        addStretch(ctx, std::move(looked));
        break;
      }
      case lookup_map::Phase::addRegister: {
        select::Inventory a{.width = z, .ancillas = z, .temporaries = z};
        if (plan.modulus) {
          const Temporaries held =
              registerModularAdderLemma(x, plan.additionWidth, *plan.modulus, false, padded, plan.active, a);
          a.temporaries = held.laddered;
          a.beside = held.beside;
        } else {
          a.temporaries = registerAdderLemma(x, plan.additionWidth, plan.active, a);
        }
        ctx.ancillas.push_back(a.ancillas);
        a.ancillas = z;
        addStretch(ctx, std::move(a));
        break;
      }
      case lookup_map::Phase::addPerValue:
        for (const lookup_map::Entry &entry : plan.entries) {
          select::Inventory a{.width = z, .ancillas = z, .temporaries = z};
          // the fold of the value's literals into one control: in the add's own stretch, as the lemma has it
          a.groups.push_back(select::GateGroup{
              .kind = select::GateKind::andGate, .controls = 0, .count = entry.equalityTemporaries, .cancels = false});
          const XId controlled =
              controlledAdderLemma(x, plan.additionWidth, entry.value, x.mul(entry.active, plan.indexHasBits), a);
          const XId plain = adderLemma(x, plan.additionWidth, entry.value,
                                       x.mul(entry.active, x.sub(one(ctx), plan.indexHasBits)), a);
          a.temporaries = x.add(entry.equalityTemporaries, x.add(controlled, plain));
          addStretch(ctx, std::move(a));
        }
        break;
      }
    }
    return mlir::success();
  }
  }
  return ctx.stop(step, "an unknown way of adding a table");
}

} // namespace

// ---------------------------------------------------------------------------------------------------------------
// The groups of equal values
// ---------------------------------------------------------------------------------------------------------------

std::vector<GroupedAdd> equalValueGroups(std::span<const Integer> values, unsigned bits) {
  std::vector<std::pair<Integer, std::vector<std::uint64_t>>> groups; // a value and its u's
  std::map<Integer, std::size_t> at;
  for (std::size_t u = 0; u < values.size(); ++u) {
    if (values[u].is_zero())
      continue;
    const auto [found, made] = at.try_emplace(values[u], groups.size());
    if (made)
      groups.emplace_back(values[u], std::vector<std::uint64_t>{});
    groups[found->second].second.push_back(u);
  }
  const std::uint64_t every = bits >= 64 ? ~std::uint64_t{0} : (std::uint64_t{1} << bits) - 1;
  const auto literals = [&](std::uint64_t held, std::uint64_t mask) {
    std::vector<std::pair<unsigned, bool>> out;
    for (unsigned bit = 0; bit < bits; ++bit) {
      if (((mask >> bit) & 1U) != 0)
        out.emplace_back(bit, ((held >> bit) & 1U) != 0);
    }
    return out;
  };
  std::vector<GroupedAdd> out;
  for (const auto &[value, members] : groups) {
    std::uint64_t ones = every;
    std::uint64_t any = 0;
    for (const std::uint64_t u : members) {
      ones &= u;
      any |= u;
    }
    const std::uint64_t alike = ~(ones ^ any) & every;
    const auto free = static_cast<unsigned>(bits - std::popcount(alike));
    if (free < 64 && members.size() == (std::uint64_t{1} << free)) {
      out.push_back(GroupedAdd{.value = value, .literals = literals(ones, alike)});
      continue;
    }
    for (const std::uint64_t u : members)
      out.push_back(GroupedAdd{.value = value, .literals = literals(u, every)});
  }
  return out;
}

// ---------------------------------------------------------------------------------------------------------------
// The kinds
// ---------------------------------------------------------------------------------------------------------------

const StepKind addConstantModulus{.name = "add constant modulo",
                                  .passes = gatesPass,
                                  .price = priceAddConstantModulus,
                                  .write = writeAddConstantModulus};
const StepKind addRegisterModulusKind{.name = "add register modulo",
                                      .passes = gatesPass,
                                      .price = priceAddRegisterModulus,
                                      .write = writeAddRegisterModulus};
const StepKind subtractRegister{
    .name = "subtract register", .passes = gatesPass, .price = priceSubtractRegister, .write = writeSubtractRegister};
const StepKind multiplyOddKind{
    .name = "multiply by odd", .passes = gatesPass, .price = priceMultiplyOdd, .write = writeMultiplyOdd};
const StepKind multiplyUnitKind{
    .name = "multiply by unit", .passes = gatesPass, .price = priceMultiplyUnit, .write = writeMultiplyUnit};
const StepKind copyConstant{.name = "copy constant",
                            .passes = gatesPass,
                            .price = priceCopyConstant,
                            .write = writeCopyConstant,
                            .underControls = true};
const StepKind addTable{.name = "add table",
                        .passes = gatesPass,
                        .price = priceAddTable,
                        .write = writeAddTable,
                        .samePayload = sameTableAdd};

// ---------------------------------------------------------------------------------------------------------------
// The forms (listed, one line each, in the arithmetic-maps block of StepVerbs.cpp's table)
// ---------------------------------------------------------------------------------------------------------------
namespace {} // namespace

// add(q, p, modulus, padded)
bool acceptsAddRegisterModulus(const StepBuilder &builder, Term node) {
  return builder.literalOf(node) == 0 && builder.operands(node).size() == 4 && operandNamesQubits(builder, node, 1);
}
mlir::LogicalResult emitAddRegisterModulus(StepBuilder &builder, Term node) {
  const auto operands = builder.operands(node);
  const auto q = builder.wires(operands[0]);
  const auto p = builder.wires(operands[1]);
  const auto values = readValues(builder, operands.drop_front(2));
  if (!q || !p || !values)
    return builder.stop(node, "add register modulo");
  Step step;
  step.kind = &addRegisterModulusKind;
  step.wires = {*q, *p};
  step.values.assign(values->begin(), values->end());
  step.values.push_back(builder.exact().number(Rational(1))); // the flag held
  builder.emit(std::move(step));
  return mlir::success();
}

// add(q, p, table, steps) and add(q, p, table, modulus, padded, steps), a listed table
bool acceptsAddTable(const StepBuilder &builder, Term node) {
  const TableLiteral literal = tableLiteralOf(builder.literalOf(node));
  return literal.present && literal.listed;
}
mlir::LogicalResult emitAddTable(StepBuilder &builder, Term node) {
  const TableLiteral literal = tableLiteralOf(builder.literalOf(node));
  const auto operands = builder.operands(node);
  const std::size_t fixed = literal.modular ? 4 : 2;
  if (operands.size() < fixed)
    return builder.stop(node, "add a table");
  const auto q = builder.wires(operands[0]);
  const auto p = builder.wires(operands[1]);
  const auto leading = readValues(builder, operands.slice(2, fixed - 2));
  const auto table = readValues(builder, operands.drop_front(fixed));
  if (!q)
    return builder.stop(node, "add a table: the register it adds to has no qubits");
  if (!p)
    return builder.stop(node, "add a table: the register that selects the entry has no qubits");
  if (!leading)
    return builder.stop(node, "add a table: its modulus or padding is not a value");
  if (!table)
    return builder.stop(node, "add a table: an entry is not a value");
  Step step;
  step.kind = &addTable;
  // the record's text of a table added value by value: how many pieces (the shifts of an exclusive shift)
  if (literal.steps == words::TableSteps::each_value)
    step.description = std::format("{} pieces", table->size());
  step.wires = {*q, *p};
  step.values.assign(leading->begin(), leading->end());
  step.payload =
      std::make_shared<const TableAdd>(TableAdd{.steps = literal.steps, .modular = literal.modular, .table = *table});
  builder.emit(std::move(step));
  return mlir::success();
}

// subtract(q, p)
bool acceptsSubtract(const StepBuilder &builder, Term node) { return builder.operands(node).size() == 2; }
mlir::LogicalResult emitSubtract(StepBuilder &builder, Term node) {
  const auto operands = builder.operands(node);
  const auto q = builder.wires(operands[0]);
  const auto p = builder.wires(operands[1]);
  if (!q || !p)
    return builder.stop(node, "subtract");
  Step step;
  step.kind = &subtractRegister;
  step.wires = {*q, *p};
  builder.emit(std::move(step));
  return mlir::success();
}

// multiply(q, odd) and multiply(q, unit, modulus)
bool acceptsMultiplyOdd(const StepBuilder &builder, Term node) { return builder.operands(node).size() == 2; }
mlir::LogicalResult emitMultiplyOdd(StepBuilder &builder, Term node) {
  const auto operands = builder.operands(node);
  const auto q = builder.wires(operands[0]);
  const auto u = builder.value(operands[1]);
  if (!q || !u)
    return builder.stop(node, "multiply");
  Step step;
  step.kind = &multiplyOddKind;
  step.wires.push_back(*q);
  step.values.push_back(*u);
  builder.emit(std::move(step));
  return mlir::success();
}
bool acceptsMultiplyUnit(const StepBuilder &builder, Term node) { return builder.operands(node).size() == 3; }
mlir::LogicalResult emitMultiplyUnit(StepBuilder &builder, Term node) {
  const auto operands = builder.operands(node);
  const auto q = builder.wires(operands[0]);
  const auto values = readValues(builder, operands.drop_front());
  if (!q || !values)
    return builder.stop(node, "multiply modulo");
  Step step;
  step.kind = &multiplyUnitKind;
  step.wires.push_back(*q);
  step.values.assign(values->begin(), values->end());
  builder.emit(std::move(step));
  return mlir::success();
}

// copy(constant, q)
bool acceptsCopyConstant(const StepBuilder &builder, Term node) {
  return builder.operands(node).size() == 2 && !operandNamesQubits(builder, node, 0);
}
mlir::LogicalResult emitCopyConstant(StepBuilder &builder, Term node) {
  const auto operands = builder.operands(node);
  const auto k = builder.value(operands[0]);
  const auto q = builder.wires(operands[1]);
  if (!k || !q)
    return builder.stop(node, "copy a constant");
  Step step;
  step.kind = &copyConstant;
  step.wires.push_back(*q);
  step.values.push_back(*k);
  builder.emit(std::move(step));
  return mlir::success();
}

// assign(q, image, steps) and assign(q, image, padded, steps): q becomes image(value of q), in place. The image is a
// chain of steps over the value q holds, read from the outermost operation in (the value it starts from is the
// innermost term); each step is one gadget on q:
//   v ^ k                X on the one bits of k
//   v + k                the constant adder at k mod 2^W (a subtraction is written as the addition of 2^W - k)
//   k - v                X on every qubit, then the constant adder at k + 1 mod 2^W
//   mod(v + k, M)        the modular adder on the low w(M) qubits, its flag postselected at once where `padded`
//   mod(v * u, M)        the odd multiplier on the low w(M) qubits (M a power of 2)
//   v * 2^k              k fresh low qubits: q's register is relabelled, its top k left out
//   v ^ z.value()        a CNOT from each qubit of z onto q's, below the narrower width
//   v +- z.value()       the register adder on q (mod 2^W) or on its low w(M) qubits (mod M), z cut or widened to that
//   mod(v +- z.value(), M)   width by fresh qubits; the modular register adder's flag postselected at once
//   v + value_at(T, z.value())   the table T added by z's value as `steps` says (a lookup, or each value chained),
//   mod(... , M)                 on the low W or w(M) qubits; a subtracted table's values are already negated
// The flags an assign's steps write are postselected at once: an assign returns nothing to its caller.
bool acceptsAssign(const StepBuilder &builder, Term node) {
  const auto count = builder.operands(node).size();
  return count == 2 || count == 3;
}

namespace {

// The lowest `count` qubits of the wires (spans lowest first).
Wires lowestOf(math::ExactExprs &x, const Wires &wires, Value count) {
  const Value nothing = x.number(Rational(0));
  Wires out;
  Value below = nothing;
  for (const Span &span : wires.spans) {
    const Value left = x.max(nothing, x.sub(count, below));
    const Value take = x.neg(x.max(x.neg(span.width), x.neg(left))); // min(span.width, left)
    below = x.add(below, span.width);
    if (const auto known = x.rational(take); known && known->is_zero())
      continue;
    out.spans.push_back(Span{.slot = span.slot, .start = span.start, .width = take});
  }
  return out;
}

Value widthOf(math::ExactExprs &x, const Wires &wires) {
  std::vector<Value> widths;
  for (const Span &span : wires.spans)
    widths.push_back(span.width);
  return widths.empty() ? x.number(Rational(0)) : widths.size() == 1 ? widths.front() : x.add(widths);
}

// One assign: the register's term, its wires now (a shift relabels them), the stated padding and table steps.
struct Assign {
  StepBuilder &builder;
  Term node;      // the assign
  Term register_; // its qubits' term
  Wires q;
  Value padded;
  words::TableSteps table_steps;

  math::ExactExprs &x() { return builder.exact(); }
  Value number(std::int64_t value) { return x().number(Rational(value)); }
  mlir::LogicalResult stop(std::string_view what) { return builder.stop(node, what); }
  // A term's shape for a stop's message: its operation's number (DeclarationTerms.h's Operation) and its operands'.
  // NOLINTNEXTLINE(misc-no-recursion): one level per nesting of the printed term, at most 4 (depth counts down to 0)
  std::string shape(Term term, unsigned depth = 4) {
    std::string out = std::to_string(static_cast<unsigned>(builder.verbOf(term)));
    const auto operands = builder.operands(term);
    if (operands.empty() || depth == 0)
      return out;
    out += '(';
    for (std::size_t at = 0; at < operands.size(); ++at)
      out += (at ? ", " : "") + shape(operands[at], depth - 1);
    return out + ')';
  }
  mlir::LogicalResult stop(std::string_view what, Term term) {
    return builder.stop(node, std::format("{}: {}", what, shape(term)));
  }

  bool closed(Term term) {
    const Verb of = builder.verbOf(term);
    return of == Op::integer || of == Op::exactValue || of == Op::exactNumber;
  }
  void emit(const StepKind &kind, llvm::SmallVector<Wires, 2> wires, std::vector<Value> values, bool inverse = false,
            std::shared_ptr<const void> payload = nullptr) {
    Step step;
    step.kind = &kind;
    step.wires.assign(wires.begin(), wires.end());
    step.values.assign(values.begin(), values.end());
    step.inverse = inverse;
    step.payload = std::move(payload);
    step.source = builder.sourceOf(node);
    builder.emit(std::move(step));
  }

  // z of an addend `z.value()`, else nothing.
  std::optional<Wires> heldBy(Term term) {
    if (builder.verbOf(term) != Op::heldValue)
      return std::nullopt;
    return builder.wires(builder.operands(term).front());
  }

  // q +- (z's value) on its low `bits` qubits, mod `modulus` (2^bits for the plain adder): z cut or widened to `bits`.
  mlir::LogicalResult addRegisterStep(const Wires &z, Value bits, Value modulus, bool minus) {
    Wires addend = lowestOf(x(), z, bits);
    const Value extra = x().max(number(0), x().sub(bits, widthOf(x(), z)));
    if (const auto known = x().rational(extra); !known || !known->is_zero()) {
      const Wires fresh = builder.open(extra, builder.sourceOf(node)); // closed with the scope
      addend.spans.append(fresh.spans.begin(), fresh.spans.end());
    }
    emit(addRegisterModulusKind, {lowestOf(x(), q, bits), std::move(addend)}, {modulus, padded, number(0)}, minus);
    return mlir::success();
  }

  // q + T[z's value] on its low `bits` qubits, mod `modulus` where modular.
  mlir::LogicalResult addTableStep(Term read, Value bits, std::optional<Value> modulus) {
    const auto operands = builder.operands(read);
    const auto z = heldBy(operands.front());
    const auto table = readValues(builder, operands.drop_front());
    if (!z || !table)
      return stop("assign: a table read at something other than the value of qubits");
    std::vector<Value> values;
    if (modulus)
      values = {*modulus, padded};
    emit(addTable, {lowestOf(x(), q, bits), *z}, values, false,
         std::make_shared<const TableAdd>(
             TableAdd{.steps = table_steps, .modular = modulus.has_value(), .table = *table, .held = false}));
    return mlir::success();
  }

  // The step `v op addend` mod `modulus` (none: mod 2^W) where the addend is a register's value or a table's entry.
  std::optional<mlir::LogicalResult> addendStep(Term addend, bool minus, std::optional<Value> modulus) {
    const Value bits = modulus ? x().width(*modulus) : widthOf(x(), q);
    if (const auto z = heldBy(addend))
      return addRegisterStep(*z, bits, modulus ? *modulus : x().pow(number(2), bits), minus);
    if (builder.verbOf(addend) == Op::valueAt) {
      if (minus)
        return stop("assign: a table subtracted (its values are written negated)");
      return addTableStep(addend, bits, modulus);
    }
    return std::nullopt;
  }

  mlir::LogicalResult stepsFor(Term term) {
    return Traversal<mlir::LogicalResult>::run(visit(&Assign::stepsForStep, this, term));
  }

  // The steps of the chain a term is: the operand it starts from first, then its own (each level one step of the
  // traversal, so a long chain is no depth of the native stack).
  Traversal<mlir::LogicalResult> stepsForStep(Term term) {
    const Verb verb = builder.verbOf(term);
    const auto operands = builder.operands(term);
    const auto constant = [&](Term t) { return builder.value(t); };
    const Value full = x().pow(number(2), widthOf(x(), q));
    if (verb == Op::bitXor && operands.size() == 2) {
      MARBLE_CO_CHECK_OK(co_await visit(&Assign::stepsForStep, this, operands[0]));
      if (const auto z = heldBy(operands[1])) { // CNOTs below the narrower width
        const Value both = x().neg(x().max(x().neg(widthOf(x(), *z)), x().neg(widthOf(x(), q))));
        emit(steps::copy, {lowestOf(x(), *z, both), lowestOf(x(), q, both)}, {});
        co_return mlir::success();
      }
      const auto k = constant(operands[1]);
      if (!k)
        co_return stop("assign: an xor operand that is not a constant or the value of qubits", term);
      emit(copyConstant, {q}, {*k});
      co_return mlir::success();
    }
    if ((verb == Op::add || verb == Op::subtract) && operands.size() == 2) {
      const bool minus = verb == Op::subtract;
      if (minus && closed(operands[0]) && !closed(operands[1])) { // k - v: the complement, then + (k + 1)
        MARBLE_CO_CHECK_OK(co_await visit(&Assign::stepsForStep, this, operands[1]));
        const auto k = constant(operands[0]);
        if (!k)
          co_return stop("assign: a reflection about something that is not a constant");
        emit(steps::xGate, {q}, {});
        emit(steps::addConstant, {q}, {x().mod(x().add(*k, number(1)), full)});
        co_return mlir::success();
      }
      if (minus && closed(operands[0]))
        co_return stop("assign: a difference of two constants (no value to start from)");
      MARBLE_CO_CHECK_OK(co_await visit(&Assign::stepsForStep, this, operands[0]));
      if (auto done = addendStep(operands[1], minus, std::nullopt))
        co_return *done;
      const auto k = constant(operands[1]);
      if (!k)
        co_return stop("assign: a sum with an operand that is not a constant, a register's value or a table's", term);
      emit(steps::addConstant, {q}, {x().mod(minus ? x().neg(*k) : *k, full)});
      co_return mlir::success();
    }
    if (verb == Op::modulo && operands.size() == 2) {
      const auto modulus = constant(operands[1]);
      const Term inner = operands[0];
      const Verb of = builder.verbOf(inner);
      if (!modulus || (of != Op::add && of != Op::subtract && of != Op::multiply) ||
          builder.operands(inner).size() != 2)
        co_return stop("assign: a modulus over something that is not a sum or a product, or not a constant", term);
      const auto parts = builder.operands(inner);
      MARBLE_CO_CHECK_OK(co_await visit(&Assign::stepsForStep, this, parts[0]));
      if (of == Op::multiply) { // (v * u) mod M, M a power of 2: the odd multiplier on the low w(M) qubits
        const auto u = constant(parts[1]);
        if (!u)
          co_return stop("assign: a product with an operand that is not a constant", term);
        emit(multiplyOddKind, {lowestOf(x(), q, x().width(*modulus))}, {*u});
        co_return mlir::success();
      }
      if (auto done = addendStep(parts[1], of == Op::subtract, modulus))
        co_return *done;
      const auto k = constant(parts[1]);
      if (!k)
        co_return stop("assign: a modular sum with an operand that is not a constant, a register's value or a table's",
                       term);
      emit(addConstantModulus, {q}, {of == Op::subtract ? x().neg(*k) : *k, *modulus, padded, number(0)});
      co_return mlir::success();
    }
    if (verb == Op::multiply && operands.size() == 2) { // v * 2^k: k fresh low qubits, the top k left out
      MARBLE_CO_CHECK_OK(co_await visit(&Assign::stepsForStep, this, operands[0]));
      const auto factor = constant(operands[1]);
      if (!factor)
        co_return stop("assign: a shift by something that is not a constant", term);
      const Value shift = x().width(*factor); // w(2^k) = k
      Wires now;
      if (const auto known = x().rational(shift); !known || !known->is_zero())
        now = builder.open(shift, builder.sourceOf(node)); // closed with the scope
      const Wires kept = lowestOf(x(), q, x().max(number(0), x().sub(widthOf(x(), q), shift)));
      now.spans.append(kept.spans.begin(), kept.spans.end());
      q = builder.relabel(register_, std::move(now), builder.sourceOf(node));
      co_return mlir::success();
    }
    // the value it starts from: the column component's own, or 0 on fresh qubits
    if (verb == Op::heldValue)
      co_return mlir::success();
    if (closed(term))
      if (const auto start = constant(term))
        if (const auto known = x().rational(*start); known && known->is_zero())
          co_return mlir::success();
    co_return stop("assign: an image no step reads", term);
  }
};

} // namespace

// The description of an assign's chain is its steps' (a fragment's joiner).
mlir::LogicalResult emitAssign(StepBuilder &builder, Term node) {
  const auto operands = builder.operands(node);
  const auto q = builder.wires(operands[0]);
  const auto padded = operands.size() == 3 ? builder.value(operands[2]) : builder.exact().number(Rational(0));
  if (!q || !padded)
    return builder.stop(node, "assign");
  Assign assign{.builder = builder,
                .node = node,
                .register_ = operands[0],
                .q = *q,
                .padded = *padded,
                .table_steps = static_cast<words::TableSteps>(builder.literalOf(node))};
  return assign.stepsFor(operands[1]);
}

} // namespace marble::construct::steps
