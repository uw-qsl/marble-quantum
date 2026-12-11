#pragma once

// The arithmetic gadgets' lemmas: symbolic counts in the parameters, gate for gate as Gadgets.h writes them (the ANDs,
// the X and the CNOTs, so that a controlled form prices them exactly), each returning the peak of its temporaries.
// `times` (0 or 1, an indicator) multiplies every count, for a gadget that runs only at some sizes; k is the constant
// reduced mod 2^w where the gadget reduces it.

#include "Construct/Construction.h"

namespace marble::construct {

// x ← x + k mod 2^w (circuit::addConstant), k in [0, 2^w): nothing at k = 0; else, with s = tz(k), max(0, w − 2 − s)
// ANDs (the carries), w − 1 − s CNOTs (each bit above s takes its carry), and popcount(k) + 2·m X, m the 1 bits of k
// strictly between s and w − 1 (each such carry an OR, negated twice).
math::XId adderLemma(math::ExactExprs &x, math::XId w, math::XId k, math::XId times, select::Inventory &inventory);

// x ← x + [ctl]·k mod 2^w (circuit::addConstantControlled), k in [0, 2^w): max(0, w − 1 − tz(k)) ANDs; CNOTs: as many,
// popcount(k) (the addend's bits), and 10·m (each majority's five, computed and uncomputed), m the 1 bits of k strictly
// between tz(k) and w − 1; nothing at k = 0.
math::XId controlledAdderLemma(math::ExactExprs &x, math::XId w, math::XId k, math::XId times,
                               select::Inventory &inventory);

// x ← u·x mod 2^w (circuit::multiplyOdd), u odd. If t is the least set bit of u − 1, the live adders have
// max(0, w − t) distinct shifts. Their carries form a triangle and each higher set bit contributes once for each
// shift that retains it. Returns their peak live carries and records the same gate counts as controlledAdderLemma.
std::expected<math::XId, math::Error> multiplierLemma(math::ExactExprs &x, math::XId w, math::XId u, math::XId times,
                                                      select::Inventory &inventory);

// x ← x + v mod 2^w for a register v (circuit::addRegister): w − 1 ANDs (the carries) and 10·max(0, w − 2) + w + (w −
// 1) CNOTs (a middle majority's five to compute and five to uncompute, w from v, w − 1 from the carries); the
// temporaries, the carries together, returned.
math::XId registerAdderLemma(math::ExactExprs &x, math::XId w, math::XId times, select::Inventory &inventory,
                             unsigned held = 0);

enum class RegisterComparatorWidth : std::uint8_t { positive, skipZeroWidth };

// flag ⊕= [a ≥ b] for two registers of w bits (circuit::compareAtLeast): w ANDs, 10 max(0, w − 1) + 1 CNOTs, 2 X; the
// temporaries returned. `held` controls of the combinators around it on each gate. Use skipZeroWidth when the caller
// counts only positive-width comparisons and the fixed overheads must retain the width test.
math::XId registerComparatorLemma(math::ExactExprs &x, math::XId w, math::XId times, select::Inventory &inventory,
                                  unsigned held = 0, RegisterComparatorWidth width = RegisterComparatorWidth::positive);

// A modular adder's temporaries at its peak: the AND targets, each with its ladder under the controls in force, and the
// qubits beside them that hold none (a flag, a sum's top bit, a zero). The two are kept apart because the latter take
// no ladder: counted as AND targets, each would be charged one under every control an LCU adds.
struct Temporaries {
  math::XId laddered; // AND targets, each with its ladder under the controls in force
  math::XId beside;   // qubits beside them that hold none (select::Inventory::beside)
};

// x ← x + [controls]·k mod 2^w (circuit::addConstantUnder), k in [0, 2^w), under the controls in force and `own` of its
// own (the caller's, and any the leaf holds in force around it), in the gadget's form (fewer ANDs, then fewer gates):
// adderLemma's gates under the controls where there is no control, no carry, or one carry under one control; else the
// c − 1 ANDs that fold the c controls into one and controlledAdderLemma's counts under that one, its gates taking no
// control in force: its first carry x_tz(k) ∧ the fold (with the fold one Fold::around group, its temporaries held
// only while the add runs; the adder's carry there is that bit itself), the carries above it and the CNOTs from them,
// and k's bits from the fold and each majority's ten CNOTs, where 2^w − k with 2(w − tz(k)) X around it writes fewer
// gates those (x + k = ¬(¬x + (2^w − k)) above tz(k)). Each form's groups by GateGroup::whereControlled, folded from
// one control with two carries or more and from two with one. Nothing at k = 0. Returns its temporaries that hold no
// ladder, the carries above the first (select::Inventory::beside); the fold's and the first carry's are held beside
// them (Fold::around), so that its peak is the circuit's under any number of controls, and adds merged from separate
// terms count one fold, not their sum.
math::XId adderUnderLemma(math::ExactExprs &x, math::XId w, math::XId k, unsigned own, math::XId times,
                          select::Inventory &inventory);

// x ← (x + k) mod M on [0, M), w = w(M) (circuit::addConstantModulo where M is not a power of 2, else the adder of k on
// those bits, which is the same map there), 0 ≤ k < M: nothing at k = 0. Its flag is a temporary beside the carries
// unless `padded` (an indicator: inputs at or past M reach it), then a persistent qubit, added to the ancillas.
Temporaries modularAdderLemma(math::ExactExprs &x, math::XId w, math::XId k, math::XId modulus, math::XId padded,
                              math::XId times, select::Inventory &inventory);

// x ← (x + k) mod M on [0, M), w = w(M), 0 ≤ k < M, under `own` controls of its own and those in force: where M is a
// power of 2, the constant adder under controls (adderUnderLemma); else the modular adder (modularAdderLemma, its flag
// kept where `padded`) with its own controls in force over every gate. Each by the indicator of its case, so that it
// holds at every size; its temporaries the modular adder's, and beside them the constant adder's carries.
Temporaries cyclicAdderLemma(math::ExactExprs &x, math::XId w, math::XId k, math::XId modulus, math::XId padded,
                             unsigned own, math::XId times, select::Inventory &inventory);

// x ← x + v mod M (x − v mod M when `inverse`) for two registers of w = w(M) bits holding values in [0, M)
// (circuit::addRegisterModulus where M is not a power of 2, else the register adder on those bits, mod 2^w, with the
// complements around it for the subtraction): the sum on w + 1 bits, the comparator and the controlled adder with M on
// w + 1 bits, the register comparator on w and an X; the inverse's complements 2(w + 1) X. Each counted by the
// indicator [popcount(M) ≥ 2], so the lemma holds at every size; the flag is a persistent qubit where `padded` (an
// indicator: inputs at or past M reach it). The temporaries' peak returned: the largest gadget's, and the sum's top
// bit, v's zero and the flag beside them.
Temporaries registerModularAdderLemma(math::ExactExprs &x, math::XId w, math::XId modulus, bool inverse,
                                      math::XId padded, math::XId times, select::Inventory &inventory);

} // namespace marble::construct
