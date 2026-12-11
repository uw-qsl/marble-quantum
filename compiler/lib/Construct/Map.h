#pragma once

// The map ⟦c·[x = B(y)]⟧ and its mirror (MapConstruction.h matches and writes the circuit in the verbs, MapMatch.cpp
// reads the pins, MapLeaf.cpp prices the tracks, MapSteps.h has the steps).

#include <limits>
#include <optional>
#include <utility>
#include <vector>

#include "Construct/MapSteps.h"
#include "Construct/RegisterCircuit.h"

namespace marble::construct {

// The column a track starts at; none for a closed constant (its steps ⊕k from fresh |0⟩ qubits).
inline constexpr std::size_t kNoColumn = std::numeric_limits<std::size_t>::max();

// B's steps from one column component (or from a constant).
struct Track {
  std::size_t column = kNoColumn;
  std::vector<Step> steps;
};

// What the pins of a comprehension say, per component: the track that builds each row component, the further tracks
// that must read its value (an equation between column components), the closed constant a column component is pinned
// to, and the factors that read no variable.
struct MapPlan {
  std::vector<std::optional<Track>> rows;
  std::vector<std::vector<Track>> equations;
  std::vector<std::optional<math::ExprId>> pins;
  std::vector<math::ExprId> constants;
};

// MapMatch.cpp: the plan of `comp` read forward (each row component pinned to an image of the column's) or as its
// mirror (each column component pinned to an image of the row's, B = A⁻¹ read off the syntax); nullopt where the pins
// are not a map's. failure() after a diagnostic.
mlir::FailureOr<std::optional<MapPlan>> planOf(MatchContext &cx, const normalize::Term &comp, const normalize::Env &env,
                                               llvm::ArrayRef<math::ExprId> factors, bool mirror);

[[nodiscard]] bool isDiagonalMap(const normalize::Term &entry, const MapPlan &plan);

// MapCover.cpp. The tracks of row component r, the source first.
std::vector<const Track *> tracksOf(const MapPlan &plan, std::size_t r);
// Whether some factor pinned a component: a matrix of constants on shapes of one value (⟦1⟧ on Range 1) is a scalar.
bool anyPin(const MapPlan &plan);
// A component of extent 1 has the one value 0, which a factor that normalization dropped (b.2 = a.2 on Range 1) no
// longer pins: a row component none builds is the constant 0, a column component none uses is pinned to 0.
mlir::FailureOr<bool> pinSingles(MatchContext &cx, const normalize::Term &comp, MapPlan &plan);
// Every row component built, every column component used once (a source, an equated track's, or pinned), and each
// column a step adds kept: the source of a row with no step and no equation.
bool covered(const MapPlan &plan, std::size_t colAxes);

// One track of a row component, priced.
struct TrackMap {
  std::size_t column;     // kNoColumn for a constant
  math::XId columnExtent; // the column component's m; 1 for a constant
  std::vector<PricedStep> steps;
  math::XId padded; // whether the column is padded, so inputs past a modulus reach a modular step: an indicator
  math::XId flag;   // whether its padding flag [y ≥ m] is written: an indicator
  math::XId
      inside; // its own value's row flag (PricedTrack::rowFlag): 0 where the track's image stays in the row extent
};

// One row component: its tracks, W, and the row's flag.
struct AxisMap {
  math::XId rowExtent;
  math::XId width;
  std::vector<TrackMap> tracks; // tracks[0] builds the value; each other reads the same value
  std::size_t host;             // the track whose register becomes the row
  math::XId rowFlag;            // an indicator
};

// A column component pinned to a closed constant.
struct PinMap {
  std::size_t column;
  math::XId columnExtent;
  math::XId k;
  math::XId width;
  math::XId flag; // the circuit's padding flag of the pin's column (0 where `inside`)
  bool inside;    // the pin's value decided inside its column's extent (placed): what the σ₁ facts read
};

struct CoordinateTracks {
  ShapeType rows;
  ShapeType cols;
  std::vector<AxisMap> axes; // per row component
  std::vector<PinMap> pins;
  std::string description;
  bool table = false;
  bool sigma1 = false;
  bool isometry = false;
  bool coisometry = false;
  std::optional<math::XId> rowSum;
  std::optional<math::XId> colSum;
};

// The exact scalar and coordinate layout of a matched partial injection.
struct PreparedMap {
  math::XId scalar;
  std::shared_ptr<const CoordinateTracks> coordinates;
};

mlir::FailureOr<std::optional<PreparedMap>> prepareMap(MatchContext &match, const normalize::Term &entry,
                                                       const normalize::Env &env, const MapPlan &plan);
// MapLeaf.cpp: where each component of a shape starts in its register (the last component lowest), in qubits.
std::vector<math::XId> offsets(math::ExactExprs &x, llvm::ArrayRef<math::PolyId> extents);

} // namespace marble::construct
