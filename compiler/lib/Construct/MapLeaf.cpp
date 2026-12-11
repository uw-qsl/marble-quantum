// The map's leaves (Map.h): the plan's tracks priced, a row component's host chosen, the lemma counted (MapLemma.cpp).

#include "marble/Support/Check.h"
#include <array>
#include <map>

#include "Construct/Arithmetic.h"
#include "Construct/Map.h"
#include "Construct/Registers.h"
#include "Select/Combinators.h"

namespace marble::construct {
namespace {

using math::ExprId;
using math::PolyId;
using math::XId;

std::string describe(const CoordinateTracks &data, const math::Formulas &formulas) {
  static constexpr std::array<std::string_view, 7> kSteps{"⊕ k",       "+ k",   "− k",      "k − y",
                                                          "+ k mod M", "· 2^k", "· k mod M"};
  std::string out;
  const auto part = [&](const std::string &text) { out += (out.empty() ? "" : "; ") + text; };
  for (const AxisMap &a : data.axes) {
    std::string row;
    for (const TrackMap &c : a.tracks) {
      const bool constant = c.column == kNoColumn && (c.steps.empty() || !c.steps.front().reg);
      std::string steps = constant ? "k" : "";
      for (const PricedStep &s : c.steps) {
        if (constant) {
          break; // a constant: its one ⊕k (a copy of a kept column reads ⊕ z first)
        }
        std::string text(kSteps[static_cast<std::size_t>(s.kind)]);
        if (s.reg) {
          const std::optional<math::ExprId> read = s.reg->operand.read;
          const math::Formula *f = read ? &math::node(formulas, *read) : nullptr;
          const std::string source = f == nullptr ? "z" : f->op == math::FormulaOp::lookup ? f->name + "[z]" : "f(z)";
          text = s.kind == StepKind::exclusive
                     ? "⊕ " + source
                     : (s.reg->operand.negative ? "− " : "+ ") + source + (s.kind == StepKind::modular ? " mod M" : "");
        }
        steps += (steps.empty() ? "" : ", ") + text;
      }
      if (steps.empty()) {
        steps = "y";
      }
      row += (row.empty() ? "" : " = ") + steps;
    }
    part(row);
  }
  for (std::size_t p = 0; p < data.pins.size(); ++p) {
    part("y = k");
  }
  return out;
}

// Whether the inverse of `steps`, applied to the value `image`, lies in [0, extent): equality with that image alone
// then keeps the track's column inside its shape. Only for steps that are bijections of the register (a modular step is
// one on [0, M) only, and padded inputs reach it).
mlir::FailureOr<bool> confined(MatchContext &cx, const normalize::Term &comp, const normalize::Env &env,
                               const std::vector<Step> &steps, ExprId image, PolyId extent) {
  if (std::ranges::any_of(steps, [](const Step &s) { return s.kind == StepKind::modular; })) {
    return false;
  }
  std::optional<std::optional<std::vector<Step>>> inverse = inverseOf(cx, steps, image);
  if (!inverse) {
    return mlir::failure();
  }
  if (!inverse->has_value()) {
    return false;
  }
  return placed(cx, comp, env, (*inverse)->empty() ? image : (*inverse)->back().result, extent);
}

// The track of the plan that starts the value at the row's offset: the host, whose register is the row's without a
// swap; the source where none does.
std::size_t hostOf(const std::vector<TrackMap> &tracks, XId rowAt, llvm::ArrayRef<XId> colAt) {
  for (std::size_t i = 0; i < tracks.size(); ++i) {
    const TrackMap &c = tracks[i];
    if (c.column != kNoColumn && colAt[c.column] == rowAt &&
        std::ranges::none_of(c.steps, [](const PricedStep &s) { return s.kind == StepKind::shift; })) {
      return i;
    }
  }
  return 0;
}

// What prices a row component whose tracks have no step (a permutation's, each a component copied): its extent, and
// for each track the extent of the column it copies (1 for a constant), whether it is a constant, and the range of the
// value it starts at, as ids. Alike rows are priced alike, their columns aside.
struct StepFreeRow {
  std::uint32_t rowExtent;
  std::vector<std::array<std::uint32_t, 5>> tracks; // column extent, constant, range known, range's ends
  friend auto operator<=>(const StepFreeRow &, const StepFreeRow &) = default;
};

// The plan priced: the data of a leaf (without its route), none where a side condition fails.
mlir::FailureOr<std::shared_ptr<CoordinateTracks>> priceOf(MatchContext &cx, const normalize::Term &comp,
                                                           const normalize::Env &env, const MapPlan &plan,
                                                           llvm::ArrayRef<PolyId> rowExtents,
                                                           llvm::ArrayRef<PolyId> colExtents) {
  math::ExactExprs &x = cx.exact;
  const XId one = x.number(math::Rational(1));
  const std::size_t colAxes = colExtents.size();
  auto data = std::make_shared<CoordinateTracks>();
  data->rows = comp.type.getRows();
  data->cols = comp.type.getCols();
  const std::vector<XId> rowAt = offsets(x, rowExtents);
  const std::vector<XId> colAt = offsets(x, colExtents);
  std::optional<ExprId> zero = cx.build.integer(0);
  if (!zero) {
    return mlir::failure();
  }
  const PolyId unit = cx.queries.context().constant(math::Rational(1));
  const auto padded = [&](PolyId extent) { return x.positive(x.sub(x.popcount(x.size(extent)), one)); };
  // A row whose tracks have no step is priced by its extents and its values' ranges alone (each track's value is a
  // component or a constant), so a row alike in them takes the price of the first, its own columns and host set: the
  // arithmetic is that of the distinct rows, not of every row.
  std::map<StepFreeRow, AxisMap> priceOfAlike;
  const auto stepFreeRow = [&](std::size_t r, const std::vector<const Track *> &tracks,
                               const std::vector<ExprId> &variables) -> mlir::FailureOr<std::optional<StepFreeRow>> {
    StepFreeRow key{.rowExtent = rowExtents[r].value(), .tracks = {}};
    for (std::size_t i = 0; i < tracks.size(); ++i) {
      if (!tracks[i]->steps.empty()) {
        return std::optional<StepFreeRow>();
      }
      const bool constant = tracks[i]->column == kNoColumn;
      MARBLE_CHECK(range, cx.queries.range(comp, env, variables[i]));
      key.tracks.push_back({(constant ? unit : colExtents[tracks[i]->column]).value(), constant ? 1U : 0U,
                            range->has_value() ? 1U : 0U, range->has_value() ? (*range)->lo.value() : 0U,
                            range->has_value() ? (*range)->hi.value() : 0U});
    }
    return std::optional(std::move(key));
  };
  for (std::size_t r = 0; r < plan.rows.size(); ++r) {
    const std::vector<const Track *> tracks = tracksOf(plan, r);
    std::vector<ExprId> variables;
    for (const Track *c : tracks) {
      std::optional<ExprId> v = c->column == kNoColumn ? mlir::FailureOr<ExprId>(*zero)
                                                       : cx.build.variable(comp.col, pathOf(c->column, colAxes));
      if (!v) {
        return mlir::failure();
      }
      variables.push_back(*v);
    }
    MARBLE_CHECK(alike, stepFreeRow(r, tracks, variables));
    if (*alike) {
      if (const auto found = priceOfAlike.find(**alike); found != priceOfAlike.end()) {
        AxisMap axis = found->second;
        for (std::size_t i = 0; i < tracks.size(); ++i) {
          axis.tracks[i].column = tracks[i]->column;
        }
        axis.host = hostOf(axis.tracks, rowAt[r], colAt);
        data->axes.push_back(std::move(axis));
        continue;
      }
    }
    // each track priced, then again at the widest W, so that all of them are W bits
    std::vector<PricedTrack> priced;
    XId floor = x.number(math::Rational(0));
    for (int pass = 0; pass < 2; ++pass) {
      priced.clear();
      std::vector<XId> widths;
      for (std::size_t i = 0; i < tracks.size(); ++i) {
        const PolyId column = tracks[i]->column == kNoColumn ? unit : colExtents[tracks[i]->column];
        std::optional<std::optional<PricedTrack>> p =
            pricedTrack(cx, comp, env, tracks[i]->steps, variables[i], rowExtents[r], column, floor);
        if (!p) {
          return mlir::failure();
        }
        if (!p->has_value()) {
          return std::shared_ptr<CoordinateTracks>();
        }
        widths.push_back((*p)->width);
        priced.push_back(std::move(**p));
      }
      floor = x.max(widths);
    }
    AxisMap axis{.rowExtent = x.size(rowExtents[r]),
                 .width = priced[0].width,
                 .tracks = {},
                 .host = 0,
                 .rowFlag = priced[0].rowFlag};
    const ExprId image = tracks[0]->steps.empty() ? variables[0] : tracks[0]->steps.back().result;
    for (std::size_t i = 0; i < tracks.size(); ++i) {
      const bool constant = tracks[i]->column == kNoColumn;
      const XId pad = constant ? x.number(math::Rational(0)) : padded(colExtents[tracks[i]->column]);
      XId flag = pad;
      if (i > 0 && !constant) { // equal to the value already confined: no flag where the inverse track stays inside
        std::optional<bool> inside = confined(cx, comp, env, tracks[i]->steps, image, colExtents[tracks[i]->column]);
        if (!inside) {
          return mlir::failure();
        }
        flag = *inside ? x.number(math::Rational(0)) : pad;
      }
      axis.tracks.push_back(TrackMap{.column = tracks[i]->column,
                                     .columnExtent = constant ? one : x.size(colExtents[tracks[i]->column]),
                                     .steps = std::move(priced[i].steps),
                                     .padded = pad,
                                     .flag = flag,
                                     .inside = priced[i].rowFlag});
    }
    axis.host = hostOf(axis.tracks, rowAt[r], colAt);
    if (*alike) {
      priceOfAlike.emplace(**alike, axis);
    }
    data->axes.push_back(std::move(axis));
  }
  for (std::size_t c = 0; c < plan.pins.size(); ++c) {
    if (!plan.pins[c].has_value()) {
      continue;
    }
    std::optional<std::vector<Step>> steps = constantSteps(cx, *plan.pins[c]);
    std::optional<std::optional<PricedTrack>> p =
        steps ? pricedTrack(cx, comp, env, *steps, *zero, colExtents[c], colExtents[c], x.number(math::Rational(0)))
              : mlir::FailureOr<std::optional<PricedTrack>>(mlir::failure());
    std::optional<bool> inside = placed(cx, comp, env, *plan.pins[c], colExtents[c]);
    if (!p || !inside) {
      return mlir::failure();
    }
    if (!p->has_value()) {
      return std::shared_ptr<CoordinateTracks>();
    }
    data->pins.push_back(PinMap{.column = c,
                                .columnExtent = x.size(colExtents[c]),
                                .k = (*p)->steps.front().k,
                                .width = (*p)->width,
                                .flag = *inside ? x.number(math::Rational(0)) : padded(colExtents[c]),
                                .inside = *inside});
  }
  return data;
}

} // namespace

// Where each component of a shape starts in its register (the last component lowest), in qubits.
std::vector<math::XId> offsets(math::ExactExprs &x, llvm::ArrayRef<math::PolyId> extents) {
  std::vector<math::XId> out(extents.size(), x.number(math::Rational(0)));
  math::XId below = x.number(math::Rational(0));
  for (std::size_t k = extents.size(); k-- > 0;) { // the last component lowest
    out[k] = below;
    below = x.add(below, x.width(x.size(extents[k])));
  }
  return out;
}

mlir::FailureOr<std::optional<PreparedMap>> prepareMap(MatchContext &cx, const normalize::Term &comp,
                                                       const normalize::Env &env, const MapPlan &plan) {
  math::ExactExprs &x = cx.exact;
  std::optional<std::vector<PolyId>> rowExtents = cx.queries.extents(comp.type.getRows());
  std::optional<std::vector<PolyId>> colExtents = cx.queries.extents(comp.type.getCols());
  std::optional<ExprId> c = cx.build.product(plan.constants);
  if (!rowExtents || !colExtents || !c) {
    return mlir::failure();
  }
  std::optional<std::shared_ptr<CoordinateTracks>> priced = priceOf(cx, comp, env, plan, *rowExtents, *colExtents);
  if (!priced) {
    return mlir::failure();
  }
  if (*priced == nullptr) {
    return std::optional<PreparedMap>{};
  }
  const XId scalar = x.scalar(*c);
  // A register read through a function is two leaves, the lookup and the per-value adders (none under a modulus past
  // powers of 2: the modular register adder's); the frontier keeps what is not dominated at the targets.
  const auto steps = [&](const auto &pred) {
    return std::ranges::any_of((*priced)->axes, [&](const AxisMap &a) {
      return std::ranges::any_of(a.tracks, [&](const TrackMap &track) {
        return std::ranges::any_of(track.steps, [&](const PricedStep &s) { return s.reg.has_value() && pred(*s.reg); });
      });
    });
  };
  const bool table = steps([](const PricedOperand &r) { return r.operand.read.has_value(); }) &&
                     !steps([](const PricedOperand &r) { return r.modular; });
  // The matrix's structure for the σ₁ certificate. Every step is injective in its source (given the columns its
  // registers read, which the plan keeps as rows), and every column component is read or
  // pinned once (MapCover's covered), so a column determines its row (by any track) and a row its column (each track's
  // component by its inverse, the pins by their values): each row and each column has at most one entry, and
  // σ₁ = |c| where one exists: where B is total (one track a row component, its row flag 0: range analysis places B(y)
  // in range) with its pins inside their extents, every column at the pins' values has its entry, and every column
  // where no pin zeroes one (a pin on one value aside): the columns are orthonormal (an isometry, |c| = 1). Every row
  // has its entry where each track is onto its row's extent (a constant on an extent-1 row, the identity from an equal
  // extent, a rotation (y + k) mod M of the row's, the column's and the modulus's M), and the pins are inside their
  // extents: the rows are orthonormal (a co-isometry, |c| = 1; the copy map y = y = y among them).
  const auto zero = [&](XId e) { return x.is_zero(e) == math::Truth::yes; };
  const auto equal = [&](XId p, XId q) { return p == q || x.equals(p, q) == math::Truth::yes; };
  const XId one = x.number(math::Rational(1));
  // A pin is reached only where its value is decided inside its extent; its flag cannot tell, being the circuit's, 0
  // on a power-of-2 extent whatever the value (j.2 == N on Qubits 2 is the zero matrix, not one of σ₁ 1).
  const bool reached = std::ranges::all_of((*priced)->pins, &PinMap::inside);
  const bool total = reached && std::ranges::all_of((*priced)->axes, [&](const AxisMap &a) {
                       return a.tracks.size() == 1 && zero(a.rowFlag);
                     }); // every column at the pins' values has its entry
  const bool everyColumn =
      total && std::ranges::all_of((*priced)->pins, [&](const PinMap &pin) { return equal(pin.columnExtent, one); });
  const auto onto = [&](const AxisMap &a, const TrackMap &t) {
    if (t.column == kNoColumn) {
      return equal(a.rowExtent, one) && zero(a.rowFlag); // the constant 0
    }
    if (t.steps.empty()) {
      return equal(t.columnExtent, a.rowExtent);
    }
    // modular steps of the row's extent, and exclusive-ors (y ⊕ k is one-to-one, and the row flag 0 puts it inside the
    // extent, so the finite set is covered), each of which maps a register of the row's extent onto itself
    return equal(t.columnExtent, a.rowExtent) && std::ranges::all_of(t.steps, [&](const PricedStep &step) {
             return !step.reg && (((step.kind == StepKind::modular || step.kind == StepKind::multiply) &&
                                   equal(step.modulus, a.rowExtent)) ||
                                  (step.kind == StepKind::exclusive && zero(t.inside)));
           });
  };
  const bool everyRow = reached && std::ranges::all_of((*priced)->axes, [&](const AxisMap &a) {
                          return std::ranges::all_of(a.tracks, [&](const TrackMap &t) { return onto(a, t); });
                        });
  const bool unit = equal(x.abs(scalar), one);
  const bool exactNorm = total || everyRow; // c·P, P with an entry: σ₁ = |c| for every c (0 too), a const's among them
  const bool isometry = everyColumn && unit;
  const bool coisometry = everyRow && unit;
  // c·P for such a map: one entry c in every column (row) and no other, the sums c
  const std::optional<XId> columnSum = everyColumn ? std::optional(scalar) : std::nullopt;
  const std::optional<XId> rowSum = everyRow ? std::optional(scalar) : std::nullopt;
  auto &coordinates = **priced;
  coordinates.description = describe(coordinates, cx.queries.formulas());
  coordinates.table = table;
  coordinates.sigma1 = exactNorm;
  coordinates.isometry = isometry;
  coordinates.coisometry = coisometry;
  coordinates.rowSum = rowSum;
  coordinates.colSum = columnSum;
  return std::optional(PreparedMap{.scalar = scalar, .coordinates = std::move(*priced)});
}

} // namespace marble::construct
