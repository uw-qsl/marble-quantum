#pragma once

// Lowering the weighted blocks, and a block family's header's steps, at one target size; Lower.cpp lowers the other
// combinators. Each is a step on the shared frames (marble/math/TraversalFrame.h): a part is lowered as a child frame
// of the same traversal, so that blocks nested one inside another take no stack per level.

#include <vector>

#include "Construct/Construction.h"
#include "Select/Realization.h"
#include "marble/math/TraversalFrame.h"

namespace marble::lower {

// The frame that lowers one part (Lower.cpp's step): `in` to `out`, its intermediate registers first from the clean
// qubits.
using LowerPart =
    llvm::function_ref<Traversal<mlir::LogicalResult>(const select::Realization &, llvm::ArrayRef<circuit::Qubit>,
                                                      llvm::ArrayRef<circuit::Qubit>, std::vector<circuit::Qubit>)>;

// The clean qubits that parts run under exclusive controls (an LCU's branches, the blocks' terms) draw their registers
// from: `clean`, topped up with fresh qubits to the most any of `parts` needs past its input of `in` qubits, its
// lemma's data register (its inventory's width) less `in`. Each part acts only where its control selects it, where the
// pool is |0⟩, so they share it, as their lemma counts it once, the widest part's (Inventory's sequence: the largest
// width). failure() after a diagnostic.
mlir::FailureOr<std::vector<circuit::Qubit>> sharedPool(construct::LowerContext &lx,
                                                        llvm::ArrayRef<select::RealizationRef> parts, std::size_t in,
                                                        std::vector<circuit::Qubit> clean);

// The literals whose AND selects the term `code` on the term register: failure() where the code or its control does not
// fit the register (the builder's failure set).
mlir::FailureOr<std::vector<circuit::Control>> termLiterals(circuit::CircuitBuilder &b,
                                                            llvm::ArrayRef<circuit::Qubit> term, std::size_t code);

// Run a block's action under its term code. Both the code and its control must fit the register.
mlir::LogicalResult whenTermSelected(circuit::CircuitBuilder &b, llvm::ArrayRef<circuit::Qubit> term, std::size_t code,
                                     llvm::function_ref<mlir::LogicalResult(circuit::Control)> body);

// The multiplexed Ry of one preparation of the term register on the level register (the angles of a node's Blocks),
// inverted for the left.
mlir::LogicalResult prepareTerms(circuit::CircuitBuilder &b, llvm::ArrayRef<circuit::Qubit> level,
                                 llvm::ArrayRef<circuit::Qubit> term, const std::vector<std::vector<math::XId>> &angles,
                                 bool inverse);

// A block family's header's steps (LowerSteps.cpp) in place of the blocks below: the term register prepared, the
// steps in order on the data register's units, each part under the control of the steps it runs under, unprepared and
// postselected.
Traversal<mlir::LogicalResult> lowerSteps(construct::LowerContext &lx, const select::Realization &p,
                                          llvm::ArrayRef<circuit::Qubit> in, llvm::ArrayRef<circuit::Qubit> out,
                                          std::vector<circuit::Qubit> clean, LowerPart into);

// Σ_k E(r_k, s_k) ⊗ X_k from `in` into `out`: the level register is the registers' first component, highest; the term
// register prepared on the column level, each term X_k under [T = k] with the level moved to r_k, unprepared on the row
// level, T postselected.
Traversal<mlir::LogicalResult> lowerBlocks(construct::LowerContext &lx, const select::Realization &p,
                                           llvm::ArrayRef<circuit::Qubit> in, llvm::ArrayRef<circuit::Qubit> out,
                                           std::vector<circuit::Qubit> clean, LowerPart into);

} // namespace marble::lower
