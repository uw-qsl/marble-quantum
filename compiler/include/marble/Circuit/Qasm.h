#pragma once

// A circuit as OpenQASM 3, one program per target size, written so that any reader recovers the report's numbers from
// the file alone. The data register and the ancillas are named. Each angle is written so every reader gives it one
// value (QasmAngle.h: reduced exactly, a multiple of π by its rational, any other angle as its correctly rounded
// double; no `const`, integer division or function call), with its exact form in a comment where that is short.
// Controls are `ctrl @` and `negctrl @`, at most one per gate except the AND. A gate under c ≥ 2 controls is
// written as its count assumes it: the c − 1 ANDs that bring the controls to one on temporary qubits (the ladder),
// the gate under that one, the ladder uncomputed backwards; a controlled SWAP is its Fredkin (a CNOT, an AND, a CNOT
// from it, the AND uncomputed, a CNOT). So the file declares the report's qubits and its T is recounted from it. The
// temporary AND is a doubly controlled X onto its fresh qubit, and its uncompute a measurement and a corrected CZ, the
// only measurement. Beside it, the unitary file holds the same gates with each measured uncompute written as its
// unitary (the doubly controlled X again), so every reader can turn it into a matrix. The data output's qubits and the
// qubits to postselect on |0⟩ (every other qubit still held) are listed in comments and returned, with every written
// angle. The same circuit gives the same bytes.

#include <expected>
#include <optional>
#include <string>
#include <vector>

#include "marble/Circuit/Count.h"
#include "marble/math/ExactExpr.h"

namespace marble::circuit {

// An exact form longer than this many characters is left to the report, not written in a comment after its gate.
inline constexpr std::size_t kQasmCommentChars = 64;

// One written angle, in the order of the gates (the counted file's and the unitary file's are one order).
struct QasmAngle {
  std::size_t line = 0; // the gate's line in the counted file, from 1
  std::string gate;     // "ry", "rz", "p", "gphase"
  std::string exact;    // the written angle's exact form (marble_math's text, reading Qasm::expressions' #k): the
                        // reduced angle, or its magnitude where a negative rotation is written between two Paulis
  std::string written;  // the literal written
  bool rotation = true; // a rotation (δ's weight 1/2) or a phase (1)
  math::XId value;      // the written angle, exact
  // The file's literal, retained for optional error bounds without building expressions during writing.
  std::optional<math::Rational> piMultiple;
  std::optional<double> nearest;
};

struct Qasm {
  std::string text;                      // the counted file
  std::string unitary;                   // the unitary file
  std::vector<std::string> input;        // the data input's qubits, lowest bit first, by their QASM names
  std::vector<std::string> output;       // the data output's qubits, lowest bit first, by their QASM names
  std::vector<std::string> postselected; // every other qubit still held, by their QASM names
  std::vector<QasmAngle> angles;
  // the angles' exact forms' shared subexpressions, `#k` and its text, each before its first use
  // (ExactExprs::shared_text): an angle's `exact` reads them
  std::vector<std::pair<std::string, std::string>> expressions;
  std::uint64_t measured = 0; // the counted file's measured uncomputes, each a doubly controlled X in the unitary one
  std::uint64_t qubits = 0;   // the qubits its registers declare
};

// The programs, or the angle an exact decision could not write (its turn, its sign, its nearest double undecided).
std::expected<Qasm, std::string> emitQasm(CircuitOp circuit);

// Costs and gate layers of the counted file, from the same instructions emission visits.
std::expected<Counts, std::string> countWritten(CircuitOp circuit);

// Whether a file can write a closed angle of a rotation (else a phase): its form, turn, sign and literal decided as
// emitQasm decides them (a construction's check before it builds on the angle).
bool writable(math::ExactExprs &x, math::XId angle, bool rotation);

} // namespace marble::circuit
