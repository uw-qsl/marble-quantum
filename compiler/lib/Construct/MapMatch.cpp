// The pins of a comprehension read as a map's tracks (Map.h): each factor pins one component, of the row (forward) or
// of the column (the mirror), to an image of the other side's, or either side's to a closed constant.

#include "marble/Support/Check.h"
#include <ranges>

#include "Construct/Map.h"
#include "marble/math/Rewrite.h"
#include "marble/math/Sorting.h"

namespace marble::construct {
namespace {

using math::ExprId;

class Planner {
public:
  Planner(MatchContext &cx, const normalize::Term &comp, const normalize::Env &env, bool mirror)
      : cx_(cx), comp_(comp), env_(env), mirror_(mirror), rowAxes_(comp.type.getRows().getSizes().size()),
        colAxes_(comp.type.getCols().getSizes().size()) {
    plan_.rows.resize(rowAxes_);
    plan_.equations.resize(rowAxes_);
    plan_.pins.resize(colAxes_);
    equalColumn_.resize(rowAxes_);
  }

  // The plan, nullopt where a factor is no pin of a map's or the pins do not cover the components once. The factors
  // by how many of the other side's components each reads, fewest first, in their order otherwise: a column a row reads
  // bare is that row's source before a row that reads it beside another chooses its track, whatever the product's
  // order ([x.1 = y.1 ⊕ y.2]·[x.2 = y.1] and its swap one map).
  mlir::FailureOr<std::optional<MapPlan>> run(llvm::ArrayRef<ExprId> written) {
    const std::string &other = mirror_ ? comp_.row : comp_.col;
    struct Read {
      std::size_t others; // the other side's components it reads
      ExprId factor;
      std::vector<math::Axis> axes;
    };
    std::vector<Read> order;
    for (const ExprId f : written) {
      noteEqualComponents(f);
      std::optional<std::vector<math::Axis>> axes = cx_.queries.reads(comp_, env_, f);
      if (!axes) {
        return mlir::failure();
      }
      std::vector<std::vector<std::uint32_t>> components;
      for (const math::Axis &a : *axes) {
        if (a.name == other && !llvm::is_contained(components, a.path)) {
          components.push_back(a.path);
        }
      }
      order.push_back(Read{.others = components.size(), .factor = f, .axes = std::move(*axes)});
    }
    marble::sort(order, {}, &Read::others);
    for (const Read &r : order) {
      const ExprId f = r.factor;
      if (r.axes.empty()) {
        plan_.constants.push_back(f);
        continue;
      }
      std::optional<bool> closed = closedPin(f);
      if (!closed) {
        return mlir::failure();
      }
      if (*closed) {
        if (!fits_) {
          return std::optional<MapPlan>();
        }
        continue;
      }
      std::optional<bool> done = trackPin(f);
      if (!done) {
        return mlir::failure();
      }
      if (!*done) {
        return std::optional<MapPlan>();
      }
    }
    keepCopiedSources();
    const std::optional<bool> single = anyPin(plan_) ? pinSingles(cx_, comp_, plan_) : std::optional(false);
    if (!single) {
      return mlir::failure();
    }
    return covered(plan_, colAxes_) ? std::optional(std::move(plan_)) : std::nullopt;
  }

private:
  // A pin [x.k = y.m], on both sides: the row component and the column's are one value wherever the matrix is not 0.
  void noteEqualComponents(ExprId f) {
    const std::optional<normalize::Queries::Pin> row = cx_.queries.pinOn(f, comp_.row, rowAxes_);
    const std::optional<normalize::Queries::Pin> col = cx_.queries.pinOn(f, comp_.col, colAxes_);
    if (row && col && !row->slot.whole && !col->slot.whole && !equalColumn_[row->slot.axis]) {
      equalColumn_[row->slot.axis] = row->image;
    }
  }

  // `image` with each row component equal to a column's read as that column's, the one register a map keeps: the
  // adjoint's [y.1 = (x.1 + T[x.2]) mod M]·[y.2 = x.2] adds T[y.2]. But `own`, the row component a mirror's track
  // starts at.
  mlir::FailureOr<ExprId> readOnColumns(ExprId image, std::optional<std::size_t> own) {
    std::vector<math::Substitution> by;
    for (std::size_t k = 0; k < rowAxes_; ++k) {
      if (equalColumn_[k] && k != own) {
        by.push_back(math::Substitution{.name = comp_.row, .path = pathOf(k, rowAxes_), .image = *equalColumn_[k]});
      }
    }
    return cx_.queries.answered(math::substitute(cx_.queries.formulas(), image, by, cx_.queries.dialect().getBudget()));
  }

  // Whether f pins a component of either side to a closed index, taken into the plan; fits_ false where it cannot be.
  mlir::FailureOr<bool> closedPin(ExprId f) {
    for (const bool row : {true, false}) {
      const std::string &side = row ? comp_.row : comp_.col;
      const std::size_t axes = row ? rowAxes_ : colAxes_;
      const std::optional<normalize::Queries::Pin> pin = cx_.queries.pinOn(f, side, axes);
      if (!pin.has_value()) {
        continue;
      }
      std::optional<std::vector<math::Axis>> read = cx_.queries.reads(comp_, env_, pin->image);
      if (!read) {
        return mlir::failure();
      }
      if (!read->empty() || math::sort(cx_.queries.formulas(), pin->image) != math::Sort::index) {
        return false;
      }
      if (pin->slot.whole && axes > 1) {
        fits_ = false;
        return true;
      }
      const std::size_t at = pin->slot.whole ? 0 : pin->slot.axis;
      if (row) { // a constant track is the row's source whatever the order of the pins
        std::optional<std::vector<Step>> steps = constant(pin->image);
        if (!steps) {
          return mlir::failure();
        }
        const bool taken = plan_.rows[at].has_value() && plan_.rows[at]->column == kNoColumn;
        if (taken) {
          fits_ = false;
          return true;
        }
        if (plan_.rows[at].has_value()) {
          plan_.equations[at].push_back(std::move(*plan_.rows[at]));
        }
        plan_.rows[at] = Track{.column = kNoColumn, .steps = std::move(*steps)};
      } else if (plan_.pins[at].has_value()) {
        fits_ = false;
      } else {
        plan_.pins[at] = pin->image;
      }
      return true;
    }
    return false;
  }

  std::optional<std::vector<Step>> constant(ExprId k) { return constantSteps(cx_, k); }

  // Whether f is the pin of a component of the pinned side to an image of one of the other's, taken into the plan;
  // false where it is not one. failure() after a diagnostic.
  mlir::FailureOr<bool> trackPin(ExprId f) {
    const std::string &pinned = mirror_ ? comp_.col : comp_.row;
    const std::string &other = mirror_ ? comp_.row : comp_.col;
    const std::size_t pinnedAxes = mirror_ ? colAxes_ : rowAxes_;
    const std::size_t otherAxes = mirror_ ? rowAxes_ : colAxes_;
    const std::optional<normalize::Queries::Pin> pin = cx_.queries.pinOn(f, pinned, pinnedAxes);
    if (!pin.has_value() || (pin->slot.whole && pinnedAxes > 1)) {
      return false;
    }
    const std::size_t at = pin->slot.whole ? 0 : pin->slot.axis; // the pinned side's component (0-based)
    // a forward map reads every equal row component on its column, so that its candidates see them; a mirror's
    // candidates are the row components themselves, each track keeping its own below
    MARBLE_CHECK(image, mirror_ ? mlir::FailureOr<ExprId>(pin->image) : readOnColumns(pin->image, std::nullopt));
    std::vector<std::size_t> candidates;          // the other side's components the image reads, in order
    for (const ExprId e : {pin->image, *image}) { // those it reads only through an equal row last: that row's source
      std::optional<std::vector<math::Axis>> read = cx_.queries.reads(comp_, env_, e);
      if (!read) {
        return mlir::failure();
      }
      for (const math::Axis &a : *read) {
        if (a.name != other) {
          continue;
        }
        if (a.path.empty() != (otherAxes == 1)) {
          return false;
        }
        const std::size_t d = a.path.empty() ? 0 : a.path.front() - 1;
        if (std::ranges::find(candidates, d) == candidates.end()) {
          candidates.push_back(d);
        }
      }
    }
    // the columns no other row reads first, so that a column read beside a kept one is the track's own, the kept one
    // its register ([i.2 = j.2 xor j.1]), and a copy is made only where no column is free
    std::ranges::stable_partition(candidates, [&](std::size_t d) { return mirror_ || !sourced(d, at); });
    for (const std::size_t d : candidates) { // the track goes on from the first that gives steps
      std::optional<ExprId> variable = cx_.build.variable(other, pathOf(d, otherAxes));
      if (!variable) {
        return mlir::failure();
      }
      MARBLE_CHECK(onColumns, mirror_ ? readOnColumns(*image, d) : image);
      std::optional<std::optional<std::vector<Step>>> steps = stepsOf(cx_, comp_, env_, *onColumns, *variable);
      if (!steps) {
        return mlir::failure();
      }
      if (!steps->has_value()) {
        continue;
      }
      std::optional<std::optional<std::vector<Step>>> track = mirror_ ? inverse(**steps, at) : steps;
      if (!track) {
        return mlir::failure();
      }
      if (!track->has_value()) {
        continue;
      }
      if (!mirror_ && sourced(d, at)) { // a column another row reads already: its copy (fan-out), then the steps
        MARBLE_CHECK(copied, copy(d, *variable, std::move(**track)));
        add(at, kNoColumn, std::move(*copied));
        return true;
      }
      add(mirror_ ? d : at, mirror_ ? at : d, std::move(**track));
      return true;
    }
    return false;
  }

  // The mirror's y.at = A(x.d): A one-to-one, and B = A⁻¹ over y.at. A register is a column's component (kept: covered
  // checks it) or a family's index, read alike on both sides.
  mlir::FailureOr<std::optional<std::vector<Step>>> inverse(const std::vector<Step> &steps, std::size_t at) {
    std::optional<bool> oneToOne = injective(cx_, comp_, env_, steps);
    if (!oneToOne) {
      return mlir::failure();
    }
    if (!*oneToOne) {
      return std::optional<std::vector<Step>>();
    }
    std::optional<ExprId> column = cx_.build.variable(comp_.col, pathOf(at, colAxes_));
    if (!column) {
      return mlir::failure();
    }
    return inverseOf(cx_, steps, *column);
  }

  // Whether column component d is the source of a row component other than `row` already.
  [[nodiscard]] bool sourced(std::size_t d, std::size_t row) const {
    for (std::size_t r = 0; r < plan_.rows.size(); ++r) {
      if (r != row && plan_.rows[r].has_value() && plan_.rows[r]->column == d) {
        return true;
      }
    }
    return false;
  }

  // A row's track from column component d that another row keeps: fresh |0⟩ qubits, its value by ⊕ of d's register
  // (CNOTs: the register kept, MapCover.cpp's check), then the steps from d's value.
  mlir::FailureOr<std::vector<Step>> copy(std::size_t d, ExprId variable, std::vector<Step> steps) {
    std::optional<ExprId> zero = cx_.build.integer(0);
    if (!zero) {
      return mlir::failure();
    }
    std::vector<Step> out{Step{
        .kind = StepKind::exclusive,
        .k = *zero,
        .modulus = {},
        .operand = *zero,
        .result = variable,
        .reg = Operand{.family = false, .component = d, .name = {}, .read = {}, .term = variable, .negative = false}}};
    out.insert(out.end(), std::make_move_iterator(steps.begin()), std::make_move_iterator(steps.end()));
    return out;
  }

  // A copy that is the column's value unchanged where its source has steps: the copy the source instead, in place,
  // kept, and the source a copy with its steps, so that the register a copy reads is the column as it came.
  void keepCopiedSources() {
    for (std::size_t r = 0; r < plan_.rows.size(); ++r) {
      std::optional<Track> &copied = plan_.rows[r];
      if (!copied || copied->column != kNoColumn || copied->steps.size() != 1 || !copied->steps[0].reg) {
        continue;
      }
      const std::size_t d = copied->steps[0].reg->component;
      for (std::size_t s = 0; s < plan_.rows.size(); ++s) {
        std::optional<Track> &source = plan_.rows[s];
        if (s == r || !source || source->column != d || source->steps.empty()) {
          continue;
        }
        std::vector<Step> steps = std::move(copied->steps);
        steps.insert(steps.end(), std::make_move_iterator(source->steps.begin()),
                     std::make_move_iterator(source->steps.end()));
        *copied = Track{.column = d, .steps = {}};
        *source = Track{.column = kNoColumn, .steps = std::move(steps)};
        break;
      }
    }
  }

  // Row component `row` from column component `col` by `steps`: its source, or a track that must read the same value.
  void add(std::size_t row, std::size_t col, std::vector<Step> steps) {
    Track track{.column = col, .steps = std::move(steps)};
    if (!plan_.rows[row].has_value()) {
      plan_.rows[row] = std::move(track);
    } else {
      plan_.equations[row].push_back(std::move(track));
    }
  }

  MatchContext &cx_;
  const normalize::Term &comp_;
  const normalize::Env &env_;
  bool mirror_;
  std::size_t rowAxes_;
  std::size_t colAxes_;
  MapPlan plan_;
  bool fits_ = true;
  std::vector<std::optional<ExprId>> equalColumn_; // each row component's equal column component, read as a formula
};

} // namespace

mlir::FailureOr<std::optional<MapPlan>> planOf(MatchContext &cx, const normalize::Term &comp, const normalize::Env &env,
                                               llvm::ArrayRef<ExprId> factors, bool mirror) {
  return Planner(cx, comp, env, mirror).run(factors);
}

// A diagonal: each row component is its own column component's value, unchanged, or a closed constant that the column
// component is equated with (the interval and table classes of the constant diagonal, which loads the same matrix with
// the multiplexed rotations of its table), and nothing else.
bool isDiagonalMap(const normalize::Term &comp, const MapPlan &plan) {
  if (comp.type.getRows() != comp.type.getCols() ||
      std::ranges::any_of(plan.pins, &std::optional<math::ExprId>::has_value)) {
    return false;
  }
  for (std::size_t r = 0; r < plan.rows.size(); ++r) {
    const std::vector<const Track *> tracks = tracksOf(plan, r);
    const auto constants = static_cast<std::size_t>(std::ranges::count(tracks, kNoColumn, &Track::column));
    if (constants > 1 || tracks.size() != constants + 1) { // one column, and at most one constant beside it
      return false;
    }
    for (const Track *c : tracks) {
      if (c->column != kNoColumn && (c->column != r || !c->steps.empty())) {
        return false;
      }
    }
  }
  return true;
}

} // namespace marble::construct
