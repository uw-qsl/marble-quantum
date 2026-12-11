#include "Construct/Construction.h"

#include <array>
#include <set>

#include "Compile/AdditionalDeclarations.h"
#include "Construct/AffinePhase.h"
#include "Construct/BitExponential.h"
#include "Construct/BitProduct.h"
#include "Construct/BoundaryConstruction.h"
#include "Construct/ComparatorDiagonal.h"
#include "Construct/Compression.h"
#include "Construct/CompressionConstruction.h"
#include "Construct/ConstructionAdapter.h"
#include "Construct/DiagonalBitProduct.h"
#include "Construct/ExclusiveShiftsConstruction.h"
#include "Construct/FusedCore.h"
#include "Construct/FusedSum.h"
#include "Construct/IdentityDiagonal.h"
#include "Construct/IntervalDiagonal.h"
#include "Construct/IntervalProductDiagonal.h"
#include "Construct/OrthogonalSum.h"
#include "Construct/PhasePolynomial.h"
#include "Construct/PhasesConstruction.h"
#include "Construct/PredicateDiagonal.h"
#include "Construct/RegisterDiagonal.h"
#include "Construct/SelectedMonomialConstructions.h"
#include "Construct/SymbolConstruction.h"
#include "Construct/TableDiagonal.h"
#include "Construct/TightGatherConstruction.h"
#include "Construct/WalshHadamard.h"
#include "Construct/WalshSumDiagonal.h"

#include "Construct/Characters.h"

#include "Construct/CharactersOverZn.h"
#include "Construct/DenseCircuit.h"
#include "Construct/Diagonal.h"
#include "Construct/EntryLoader.h"
#include "Construct/FibresConstruction.h"
#include "Construct/FourierOverZn.h"
#include "Construct/GatherConstruction.h"
#include "Construct/MapConstruction.h"
#include "Construct/PerValueDiagonal.h"
#include "Construct/RankOne.h"

namespace marble::construct {

std::vector<const Construction *> catalogue() {
  const auto [identity, interval, intervalProduct, predicate, walshHadamard] =
      declaration::constructionsFor(marble::declaration::ConstructionList<
                                    marble::declaration::IdentityDiagonal, marble::declaration::IntervalDiagonal,
                                    marble::declaration::IntervalProductDiagonal,
                                    marble::declaration::PredicateDiagonal, marble::declaration::WalshHadamard>{});
  std::vector<const Construction *> ordered{
      identity,
      interval,
      intervalProduct,
      predicate,
      &declaration::constructionFor<marble::declaration::AffinePhase>(),
      &declaration::constructionFor<marble::declaration::PhasePolynomial>(),
      &declaration::constructionFor<marble::declaration::BitExponential>(),
      &declaration::constructionFor<marble::declaration::RegisterDiagonal>(),
      &declaration::constructionFor<marble::declaration::ComparatorDiagonal>(),
      &declaration::constructionFor<marble::declaration::WalshSumDiagonal>(),
      &declaration::constructionFor<marble::declaration::DiagonalBitProduct>(),
      &declaration::constructionFor<marble::declaration::TableDiagonal>(),
      &declaration::constructionFor<marble::declaration::Map>(),
      &declaration::constructionFor<marble::declaration::FibresShift>(),
      &declaration::constructionFor<marble::declaration::FibresShiftAdjoint>(),
      &declaration::constructionFor<marble::declaration::FibresModulo>(),
      &declaration::constructionFor<marble::declaration::FibresModuloAdjoint>(),
      &declaration::constructionFor<marble::declaration::FibresProjection>(),
      &declaration::constructionFor<marble::declaration::FibresProjectionAdjoint>(),
      &declaration::constructionFor<marble::declaration::Gather>(),
      &declaration::constructionFor<marble::declaration::RankOne>(),
      &declaration::constructionFor<marble::declaration::CharactersOverZn>(),
      &declaration::constructionFor<marble::declaration::FourierOverZn>(),
      walshHadamard,
      &declaration::constructionFor<marble::declaration::BitProduct>(),
      &declaration::constructionFor<marble::declaration::Dense>()};
  llvm::append_range(ordered, additionalConstructions());
  return ordered;
}

std::vector<const Construction *> fallbacks() {
  return {&declaration::constructionFor<marble::declaration::PerValueDiagonal>()};
}

llvm::ArrayRef<const Construction *> dependentFallbacks() {
  static const std::array<const Construction *, 1> constructions{
      &declaration::constructionFor<marble::declaration::EntryLoader>()};
  return constructions;
}

std::vector<std::string> constructionNames() {
  std::set<std::string> names;
  for (const Construction *construction : catalogue()) {
    names.emplace(construction->name());
  }
  for (const Construction *construction : fallbacks()) {
    names.emplace(construction->name());
  }
  for (const Construction *construction : dependentFallbacks()) {
    names.emplace(construction->name());
  }
  for (const Construction *construction : declaration::constructionsFor(SelectedMonomialConstructions{})) {
    names.emplace(construction->name());
  }
  for (const Construction *construction : declaration::constructionsFor(SelectedWordsConstructions{})) {
    names.emplace(construction->name());
  }
  for (const Construction *construction : declaration::constructionsFor(SelectedWindowConstructions{})) {
    names.emplace(construction->name());
  }
  // These instances price leaves made directly by selection.
  const auto selectedParts =
      std::to_array<const Construction *>({&declaration::constructionFor<marble::declaration::Boundary>(),
                                           &declaration::constructionFor<marble::declaration::Compression>(),
                                           &declaration::constructionFor<marble::declaration::ExclusiveShifts>(),
                                           &declaration::constructionFor<marble::declaration::FusedCore>(),
                                           &declaration::constructionFor<marble::declaration::FusedSum>(),
                                           &declaration::constructionFor<marble::declaration::Phases>(),
                                           &declaration::constructionFor<marble::declaration::SymbolConstruction>(),
                                           &declaration::constructionFor<marble::declaration::TightGather>()});
  for (const Construction *construction : selectedParts) {
    names.emplace(construction->name());
  }
  return {names.begin(), names.end()};
}

std::vector<circuit::Qubit> registerOf(circuit::CircuitBuilder &b, llvm::ArrayRef<circuit::Qubit> in,
                                       std::vector<circuit::Qubit> &pool, unsigned width) {
  std::vector<circuit::Qubit> out(in.begin(), in.begin() + std::min<std::size_t>(in.size(), width));
  const std::size_t taken = std::min<std::size_t>(pool.size(), width - out.size());
  out.insert(out.end(), pool.begin(), pool.begin() + static_cast<std::ptrdiff_t>(taken));
  pool.erase(pool.begin(), pool.begin() + static_cast<std::ptrdiff_t>(taken));
  if (out.size() < width) {
    const mlir::Value fresh = b.alloc(width - static_cast<unsigned>(out.size()));
    const std::vector<circuit::Qubit> more = circuit::CircuitBuilder::qubits(fresh);
    out.insert(out.end(), more.begin(), more.end());
  }
  return out;
}

std::vector<circuit::Qubit> outOf(circuit::CircuitBuilder &b, llvm::ArrayRef<circuit::Qubit> in, unsigned outWidth) {
  std::vector<circuit::Qubit> none;
  return registerOf(b, in, none, outWidth);
}

void transfer(circuit::CircuitBuilder &b, llvm::ArrayRef<circuit::Qubit> from, llvm::ArrayRef<circuit::Qubit> to) {
  if (from.size() < to.size()) {
    b.reject(math::internal_error("A register transfer needs a source for each destination").error());
    return;
  }
  std::vector<circuit::Qubit> at(from.begin(), from.end()); // where each value now is
  for (std::size_t k = 0; k < to.size(); ++k) {
    if (at[k] == to[k]) {
      continue;
    }
    b.swap(at[k], to[k]);
    for (std::size_t j = k + 1; j < at.size(); ++j) { // a value that sat on to[k] now sits where at[k] was
      if (at[j] == to[k]) {
        at[j] = at[k];
      }
    }
    at[k] = to[k];
  }
}

} // namespace marble::construct
