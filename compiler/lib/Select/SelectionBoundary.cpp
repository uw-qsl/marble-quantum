// The zero-summand candidate at a product with free boundaries (SelectionAssembly.cpp finds the pattern, here with
// plain maps or masks among the outer factors). An element's class is the set of grid sides it touches. Its corners
// meet the others' at the places of the assembled matrix, and at m ≥ m₀, with m₀ = 2·reach + 2 + the masks' largest
// offsets from the start and from the end, every place's set of (class, corner, corner) already occurs at m₀. So the
// groups are enumerated on a grid of extent min(m, m₀) in each free component, once per regime the targets fall in,
// and the work does not grow with m. Z_c and A come from ZeroSummand.h's class_zero_summand, the middle is
// Σ_c P_c ⊗ dense(k + Z_c) (Construct/Boundary.h), and the outer factors' frontiers are multiplied with it.

#include "marble/Support/Check.h"
#include <algorithm>
#include <map>
#include <set>
#include <span>

#include "Assembly.h"
#include "Selection.h"

namespace marble::select {
namespace {

using math::ExprId;
using math::FormulaOp;
using math::Integer;
using math::Rational;

// A mask's largest offsets, by parameter, from the start (0) and from the end (the parameter) of its grid direction.
struct Ends {
  Integer start{0};
  Integer end{0};
};
using MaskEnds = std::map<std::string, Ends>;

// Adds a mask's offsets to `ends`, where it is boundary-local: each comparison of a target component that carries a
// free direction with a constant c (from the start, |c|) or with that direction's own parameter plus a constant (from
// the end, the constant's modulus); a component that carries none (a type) compared with a constant is local
// anywhere. False for any other reading (another parameter, a type compared with one, two components, a mod, a
// product of anything but brackets): then the classes' regime does not hold. `grid` names, per target component, the
// parameter of the free direction it carries.
bool maskEnds(const math::Formulas &formulas, ExprId root, const std::string &target,
              const std::vector<std::optional<std::string>> &grid, MaskEnds &ends) {
  using Frame = TraversalFrame<ExprId, bool>; // brackets nested at any depth, left to right as written
  return Frame::run(root, [&](ExprId e) -> Frame {
    const math::Formula &f = math::node(formulas, e);
    if (f.op == FormulaOp::logical_not || f.op == FormulaOp::logical_and || f.op == FormulaOp::logical_or ||
        f.op == FormulaOp::mul) {
      for (const ExprId a : f.args) {
        if (!co_await a) {
          co_return false;
        }
      }
      co_return true;
    }
    if (f.op != FormulaOp::eq && f.op != FormulaOp::ne) {
      co_return false;
    }
    // the target's component, and the parameter of the free direction it carries (none for a type)
    const auto component = [&](ExprId v) -> std::optional<std::optional<std::string>> {
      const math::Formula &g = math::node(formulas, v);
      if (g.op != FormulaOp::variable || g.bound != 0 || g.name != target || g.path.size() > 1) {
        return std::nullopt;
      }
      const std::size_t k = g.path.empty() ? 0 : g.path.front() - 1;
      return k < grid.size() ? grid[k] : std::nullopt;
    };
    const auto modulus = [](const Integer &c) { return c < Integer(0) ? -c : c; };
    for (const auto &[a, b] : {std::pair{f.args[0], f.args[1]}, std::pair{f.args[1], f.args[0]}}) {
      const std::optional<std::optional<std::string>> direction = component(a);
      if (!direction) {
        continue;
      }
      const math::Formula &g = math::node(formulas, b);
      if (g.op == FormulaOp::integer) {
        if (*direction) {
          Ends &at = ends[**direction];
          at.start = std::max(at.start, modulus(g.number.numerator()));
        }
        co_return true;
      }
      const bool shifted = (g.op == FormulaOp::add || g.op == FormulaOp::sub) && g.args.size() == 2 &&
                           math::node(formulas, g.args[1]).op == FormulaOp::integer;
      const math::Formula &p = shifted ? math::node(formulas, g.args[0]) : g;
      if (p.op != FormulaOp::param || !*direction || p.name != **direction) {
        co_return false; // a parameter not the direction's own, or compared with a type
      }
      Ends &at = ends[**direction];
      at.end = std::max(at.end, shifted ? modulus(math::node(formulas, g.args[1]).number.numerator()) : Integer(0));
      co_return true;
    }
    co_return false;
  });
}

// p's name where p is a single parameter; none for any other polynomial.
std::optional<std::string> parameterOf(const math::Context &ctx, math::PolyId p) {
  const std::span<const math::Term> terms = ctx.terms(p);
  if (terms.size() != 1 || terms.front().coefficient != Rational(1)) {
    return std::nullopt;
  }
  const std::span<const math::Factor> factors = ctx.factors(terms.front().monomial);
  if (factors.size() != 1 || factors.front().exponent != 1) {
    return std::nullopt;
  }
  const math::Symbol &s = ctx.data(factors.front().symbol);
  return s.kind == math::SymbolKind::param ? std::optional(s.name) : std::nullopt;
}

} // namespace

mlir::FailureOr<bool> Selector::boundaryAssembled(const ProductSite &site, Frontier &out) {
  const math::Context &ctx = seeded_.queries->context();
  const math::Formulas &formulas = seeded_.queries->formulas();
  mlir::FailureOr<std::optional<AssemblyPattern>> pattern =
      assemblyPattern(site.mid, site.extents, site.left, site.right);
  MARBLE_CHECK_OK(pattern);
  if (!pattern->has_value()) {
    return false;
  }
  const AssemblyPattern &assembly = **pattern;
  const std::size_t d = assembly.cells.size();
  // every form free (no modulus) carrying at most one element component, by 1; each component's reach (its largest
  // offset), and its extent a parameter (so that a regime is a value of it)
  std::vector<Integer> reach(d, Integer(0));
  std::vector<bool> carried(d, false);
  const auto read = [&](const Affine &form) {
    const std::optional<std::optional<std::size_t>> one = carriedComponent(form);
    if (form.mod || !one) {
      return false;
    }
    if (*one) {
      carried[**one] = true;
      reach[**one] = std::max(reach[**one], form.offset < Integer(0) ? -form.offset : form.offset);
    }
    return true;
  };
  for (const std::vector<FormPath> *side : {&assembly.rows, &assembly.cols}) {
    for (const FormPath &q : *side) {
      if (!std::ranges::all_of(q.end, read) ||
          !std::ranges::all_of(q.masks, [&](const MaskedForms &m) { return std::ranges::all_of(m.at, read); })) {
        return false;
      }
    }
  }
  BoundaryGrid grid;
  std::vector<std::optional<std::string>> nameOf(d); // an element component's parameter, where the grid is free in it
  for (std::size_t e = 0; e < d; ++e) {
    if (!carried[e]) {
      continue;
    }
    const std::optional<std::string> name = parameterOf(ctx, assembly.cells[e]);
    if (!name) {
      return false; // an extent that is not one parameter: no regime by its value
    }
    grid.free.push_back(e);
    grid.names.push_back(*name);
    nameOf[e] = name;
  }
  if (grid.free.empty()) {
    return false;
  }
  // m₀ by parameter: twice the reach, two more, and the masks' offsets from either end of its direction
  MaskEnds ends;
  for (const std::vector<FormPath> *side : {&assembly.rows, &assembly.cols}) {
    for (const FormPath &q : *side) {
      for (const MaskedForms &m : q.masks) {
        std::vector<std::optional<std::string>> directions; // per target component of the map, its free direction's
        directions.reserve(m.at.size());
        for (const Affine &form : m.at) {
          const std::optional<std::optional<std::size_t>> one = carriedComponent(form);
          directions.push_back(one && *one ? nameOf[**one] : std::nullopt);
        }
        if (!std::ranges::all_of(m.map->masks,
                                 [&](ExprId e) { return maskEnds(formulas, e, m.map->target, directions, ends); })) {
          return false; // a mask that is not boundary-local
        }
      }
    }
  }
  for (std::size_t k = 0; k < grid.free.size(); ++k) {
    const Ends &at = ends[grid.names[k]];
    const Integer m0 = Integer(2) * reach[grid.free[k]] + Integer(2) + at.start + at.end;
    auto [found, made] = grid.threshold.try_emplace(grid.names[k], m0);
    found->second = std::max(found->second, m0);
  }
  // the regimes the targets fall in: each parameter at min(its value, m₀), exact below m₀
  std::set<std::map<std::string, Integer>> regimes;
  for (const math::Names &target : targets_) {
    std::map<std::string, Integer> regime;
    for (const auto &[name, m0] : grid.threshold) {
      const auto v = target.params.find(name);
      if (v == target.params.end()) {
        return false;
      }
      regime[name] = std::min(v->second, m0);
    }
    regimes.insert(std::move(regime));
  }
  // the frame: tight where every gather is a box's (each node reached by 1/√(its elements), the classes' weights
  // those counts, α the middle's), else the padded gather (its overlap at every node, which the outer factors' α
  // carry); one for the site, whatever the regime
  MARBLE_CHECK(frame, tightFrame(site));
  bool built = false;
  for (const std::map<std::string, Integer> &regime : regimes) {
    MARBLE_CHECK(one, boundaryRegime(site, assembly, grid, regime, *frame, out));
    built = built || *one;
  }
  return built;
}

} // namespace marble::select
