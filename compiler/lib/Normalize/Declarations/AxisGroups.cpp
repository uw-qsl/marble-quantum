#include "Normalize/Declarations/Matching.h"
#include "marble/Support/Check.h"

#include "marble/Transforms/Faults.h"
#include "marble/math/Rewrite.h"
#include "llvm/ADT/IntEqClasses.h"
#include "llvm/ADT/ScopeExit.h"

namespace marble::normalize::declaration {
namespace {

struct Components {
  std::vector<std::vector<std::size_t>> parts;
  std::vector<std::ptrdiff_t> of;
};

// The split's axes and the component of each factor.
// The components of comp's axes for the Kronecker split: two axes are linked when one factor reads both, and the axes
// no factor reads form one component. Axes are numbered rows first, then columns; each component lists its axes in
// order, components are ordered by their first axis, and a factor of no axis gets -1 (it goes with the first one).
mlir::FailureOr<Components> componentsOf(Queries &queries, const normalize::Term &comp, const Env &env,
                                         llvm::ArrayRef<math::ExprId> factors) {
  const std::size_t p = comp.type.getRows().getSizes().size();
  const std::size_t n = p + comp.type.getCols().getSizes().size();
  llvm::IntEqClasses linked(static_cast<unsigned>(n));
  const auto unite = [&](std::size_t a, std::size_t b) {
    linked.join(static_cast<unsigned>(a), static_cast<unsigned>(b));
  };
  const auto leader = [&](std::size_t i) -> std::size_t { return linked.findLeader(static_cast<unsigned>(i)); };
  std::vector<std::ptrdiff_t> first(factors.size(), -1); // a factor's first axis
  for (std::size_t f = 0; f < factors.size(); ++f) {
    MARBLE_CHECK(axes, queries.reads(comp, env, factors[f]));
    for (const math::Axis &axis : *axes) {
      const bool row = axis.name == comp.row;
      if (!row && axis.name != comp.col) {
        continue;
      }
      const std::size_t width = row ? p : n - p;
      const std::size_t base = row ? 0 : p;
      const std::size_t firstAxis = axis.path.empty() ? 0 : axis.path.front() - 1U;
      const std::size_t pastLastAxis = axis.path.empty() ? width : std::min(width, firstAxis + 1);
      for (std::size_t j = firstAxis; j < pastLastAxis; ++j) {
        const std::size_t id = base + j;
        if (first[f] < 0) {
          first[f] = static_cast<std::ptrdiff_t>(id);
        } else {
          unite(id, static_cast<std::size_t>(first[f]));
        }
      }
    }
  }
  std::vector<bool> read(n, false);
  for (const std::ptrdiff_t axis : first) {
    if (axis >= 0) {
      read[leader(static_cast<std::size_t>(axis))] = true;
    }
  }
  std::ptrdiff_t unread = -1; // the axes no factor reads: one component, its body 1
  for (std::size_t i = 0; i < n; ++i) {
    if (!read[leader(i)]) {
      if (unread < 0) {
        unread = static_cast<std::ptrdiff_t>(i);
      } else {
        unite(i, static_cast<std::size_t>(unread));
      }
    }
  }
  // A rows-only part and a columns-only part at the same position (u(x.i), v(y.i)) join into one part, their outer
  // product, where that keeps every part's axes in the shapes' order so the split needs no permutation: a guarded
  // block [x.1 = r]·[y.1 = s]·X then splits as E(r, s) ⊗ X rather than Π_r @ (e_r ⊗ X ⊗ e_sᵀ) @ Π_c.
  const auto ordered = [&](const llvm::IntEqClasses &c) { // on each side, parts ranked by first axis come in order
    std::vector<std::optional<std::size_t>> rank(n);
    std::vector<std::size_t> of(n);
    std::size_t next = 0;
    for (std::size_t i = 0; i < n; ++i) {
      auto &part = rank[c.findLeader(static_cast<unsigned>(i))];
      if (!part) {
        part = next++;
      }
      of[i] = *part;
    }
    const auto at = of.begin() + static_cast<std::ptrdiff_t>(p);
    return std::is_sorted(of.begin(), at) && std::is_sorted(at, of.end());
  };
  if (!ordered(linked)) {
    llvm::IntEqClasses paired = linked;
    std::vector<unsigned> sides(n);
    constexpr unsigned rowSide = 1;
    constexpr unsigned columnSide = 2;
    for (std::size_t axis = 0; axis < n; ++axis) {
      sides[leader(axis)] |= axis < p ? rowSide : columnSide;
    }
    for (std::size_t j = 0; j < std::min(p, n - p); ++j) {
      const unsigned a = paired.findLeader(static_cast<unsigned>(j));
      const unsigned b = paired.findLeader(static_cast<unsigned>(p + j));
      if (a != b && sides[a] == rowSide && sides[b] == columnSide) {
        paired.join(a, b);
        sides[paired.findLeader(a)] = rowSide | columnSide;
      }
    }
    if (ordered(paired)) {
      linked = paired;
    }
  }
  Components out;
  std::vector<std::ptrdiff_t> part(n, -1); // a root's part
  for (std::size_t i = 0; i < n; ++i) {    // in axis order, so parts are ordered by their first axis
    const std::size_t r = leader(i);
    if (part[r] < 0) {
      part[r] = static_cast<std::ptrdiff_t>(out.parts.size());
      out.parts.emplace_back();
    }
    out.parts[static_cast<std::size_t>(part[r])].push_back(i);
  }
  for (std::size_t f = 0; f < factors.size(); ++f) {
    out.of.push_back(first[f] < 0 ? -1 : part[leader(static_cast<std::size_t>(first[f]))]);
  }
  return out;
}

// Whether a split would end: not a permutation out of the shapes' order, each factor a pin of one row axis by one
// column axis, which is normal: split, it is its own Π again, without end. In order, the identity splits into I ⊗ ⋯ ⊗
// I with no Π.
mlir::FailureOr<bool> splitEnds(Scope &scope) {
  const auto &comp = scope.entry();
  const std::size_t rows = comp.type.getRows().getSizes().size();
  const std::size_t cols = comp.type.getCols().getSizes().size();
  if (rows != cols) {
    return true;
  }
  const auto *parts = scope.factors(comp.formula, true);
  if (!parts) {
    return mlir::failure();
  }
  if (parts->size() != rows) {
    return true;
  }
  bool inOrder = true;
  for (const math::ExprId factor : *parts) {
    const auto row = scope.queries.pinOn(factor, comp.row, rows);
    const auto col = scope.queries.pinOn(factor, comp.col, cols);
    if (!row || !col || row->slot.whole || col->slot.whole) {
      return true; // not a permutation
    }
    inOrder = inOrder && row->slot.axis == col->slot.axis;
  }
  return inOrder;
}
// The axes of `side` (a variable over `axes` axes) at `ids` (of that side), read in a component by their places
// there.
mlir::FailureOr<math::ExprId> renumbered(Build &build, math::ExprId f, const std::string &side, std::size_t axes,
                                         llvm::ArrayRef<std::size_t> ids) {
  if (ids.size() == axes) {
    return f; // all of them, in order
  }
  std::vector<math::Substitution> substitutions;
  for (std::size_t k = 0; k < ids.size(); ++k) {
    MARBLE_CHECK(image, build.variableAxis(side, k, ids.size()));
    substitutions.push_back(
        math::Substitution{.name = side, .path = {static_cast<std::uint32_t>(ids[k] + 1)}, .image = *image});
  }
  Queries &queries = build.queries();
  return queries.answered(math::substitute(queries.formulas(), f, substitutions, queries.dialect().getBudget()));
}

// `shape`'s axes at `ids`, in that order.
ShapeType sizesAt(const Build &build, ShapeType shape, llvm::ArrayRef<std::size_t> ids) {
  llvm::SmallVector<math::ExprId> sizes;
  for (const std::size_t j : ids) {
    sizes.push_back(shape.getSizes()[j]);
  }
  return build.shape(sizes);
}

// A map from a side's axes in shape order to the same axes in the order `order`: [x.j = y.place(j)] for the rows'
// Π_r (rows first), its mirror for the columns'; nullopt where the order is the shape's.
mlir::FailureOr<std::optional<TermId>> permutation(Build &build, const normalize::Term &comp, ShapeType shape,
                                                   llvm::ArrayRef<std::size_t> order, bool rows) {
  if (std::ranges::is_sorted(order)) {
    return std::optional<TermId>();
  }
  const ShapeType permuted = sizesAt(build, shape, order);
  std::vector<math::ExprId> pins;
  for (std::size_t place = 0; place < order.size(); ++place) {
    const auto at = [](std::size_t j) { return std::vector<std::uint32_t>{static_cast<std::uint32_t>(j + 1)}; };
    const std::size_t moved = compilerFault(CompilerFault::kron_no_perm) ? place : order[place];
    mlir::FailureOr<math::ExprId> x = build.variable(comp.row, at(rows ? moved : place));
    mlir::FailureOr<math::ExprId> y = build.variable(comp.col, at(rows ? place : moved));
    mlir::FailureOr<math::ExprId> pin =
        mlir::failed(x) || mlir::failed(y) ? mlir::FailureOr<math::ExprId>() : build.pin(*x, *y);
    MARBLE_CHECK_OK(pin);
    pins.push_back(*pin);
  }
  MARBLE_CHECK(body, build.product(pins));
  const MatrixType type = rows ? build.type(shape, permuted) : build.type(permuted, shape);
  return build.comp(type, comp.row, comp.col, *body);
}

mlir::FailureOr<TermId> writeKronecker(Build &build, const normalize::Term &term, const Components &parts,
                                       llvm::ArrayRef<math::ExprId> factorsRead) {
  const ShapeType rows = term.type.getRows();
  const ShapeType cols = term.type.getCols();
  const std::size_t p = rows.getSizes().size();
  const std::size_t q = cols.getSizes().size();
  std::vector<std::size_t> rowOrder; // the rows' axes, component by component
  std::vector<std::size_t> colOrder;
  llvm::SmallVector<TermId> pieces;
  std::vector<llvm::SmallVector<math::ExprId>> factorsByPart(parts.parts.size());
  for (const auto [factor, part] : llvm::zip_equal(factorsRead, parts.of)) {
    factorsByPart[part < 0 ? 0 : static_cast<std::size_t>(part)].push_back(factor);
  }
  for (std::size_t c = 0; c < parts.parts.size(); ++c) {
    std::vector<std::size_t> r;
    std::vector<std::size_t> k;
    for (const std::size_t id : parts.parts[c]) {
      (id < p ? r : k).push_back(id < p ? id : id - p);
    }
    std::vector<math::ExprId> factors;
    for (const math::ExprId factor : factorsByPart[c]) {
      mlir::FailureOr<math::ExprId> g = renumbered(build, factor, term.row, p, r);
      g = mlir::failed(g) ? g : renumbered(build, *g, term.col, q, k);
      MARBLE_CHECK_OK(g);
      factors.push_back(*g);
    }
    MARBLE_CHECK(body, build.product(factors));
    MARBLE_CHECK(part,
                 build.comp(build.type(sizesAt(build, rows, r), sizesAt(build, cols, k)), term.row, term.col, *body));
    pieces.push_back(*part);
    rowOrder.insert(rowOrder.end(), r.begin(), r.end());
    colOrder.insert(colOrder.end(), k.begin(), k.end());
  }
  const MatrixType ordered = build.type(sizesAt(build, rows, rowOrder), sizesAt(build, cols, colOrder));
  MARBLE_CHECK(kron, build.join(Kind::kron, ordered, pieces));
  mlir::FailureOr<std::optional<TermId>> left = permutation(build, term, rows, rowOrder, true);
  mlir::FailureOr<std::optional<TermId>> right = permutation(build, term, cols, colOrder, false);
  if (mlir::failed(left) || mlir::failed(right)) {
    return mlir::failure();
  }
  llvm::SmallVector<TermId> product;
  if (left->has_value()) {
    product.push_back(**left);
  }
  product.push_back(*kron);
  if (right->has_value()) {
    product.push_back(**right);
  }
  return build.join(Kind::matmul, term.type, product);
}

} // namespace

namespace {

struct AxisGroups {
  Scope *scope;
  TermId subject;
  const Components *components;
  const std::vector<math::ExprId> *factors;
  math::ExprId written;
};

// The transposed view swaps the names of the two coordinates but keeps the formula.
// Read order-sensitive axis facts and build the split in the original orientation.
// Both views then share the same partition, permutation pins, and written factors.
template <class Read> auto inOriginalScope(Scope &scope, TermId subject, Read &&read) {
  if (scope.entry().kind == Kind::comp && scope.comprehension.value_or(scope.term) == subject) {
    return std::forward<Read>(read)(scope);
  }
  Scope original{.queries = scope.queries, .term = subject, .env = scope.env, .workReason = scope.workReason};
  const llvm::scope_exit saveFailure([&] { scope.failed |= original.failed; });
  return std::forward<Read>(read)(original);
}

std::optional<AxisGroups> axisGroups(const Formula &entry) {
  auto *scope = scopeOf(FrameworkAccess::expression(entry));
  if (!scope) {
    return std::nullopt;
  }
  const auto value = valueOf(*scope, entry);
  auto subject = std::optional(scope->comprehension.value_or(scope->term));
  if (scope->orientation == SubjectOrientation::transposed) {
    subject = scope->answer(scope->queries.terms().transpose(*subject));
  }
  if (!value || !subject) {
    return std::nullopt;
  }
  return inOriginalScope(*scope, *subject, [&](Scope &original) -> std::optional<AxisGroups> {
    const auto *factors = original.factors(*value, false);
    if (!factors) {
      return std::nullopt;
    }
    static const char question = 0;
    const auto read = [&]() -> mlir::FailureOr<llvm::Any> {
      MARBLE_CHECK(parts, componentsOf(original.queries, original.entry(), original.env, *factors));
      return llvm::Any(*std::move(parts));
    };
    const auto *parts = llvm::any_cast<Components>(original.semanticReading(&question, read, value));
    if (!parts) {
      return std::nullopt;
    }
    return AxisGroups{.scope = scope, .subject = *subject, .components = parts, .factors = factors, .written = *value};
  });
}

mlir::FailureOr<TermId> writeKronecker(Build &build, const AxisGroups &groups) {
  auto &scope = *groups.scope;
  return inOriginalScope(scope, groups.subject, [&](Scope &original) -> mlir::FailureOr<TermId> {
    static constexpr char question = 0;
    const auto write = [&]() -> mlir::FailureOr<llvm::Any> {
      MARBLE_CHECK(term, writeKronecker(build, original.entry(), *groups.components, *groups.factors));
      return llvm::Any(*term);
    };
    const auto *saved = llvm::any_cast<TermId>(original.semanticReading(&question, write, groups.written));
    if (!saved) {
      return mlir::failure();
    }
    return scope.orientation == SubjectOrientation::transposed ? build.terms().transpose(*saved)
                                                               : mlir::FailureOr<TermId>(*saved);
  });
}

} // namespace

AxisGrouping groups_of_axes_sharing_a_term(const Formula &entry) {
  const auto grouping = axisGroups(entry);
  if (!grouping) {
    return {};
  }
  const auto &groups = grouping->components->parts;
  auto &scope = *grouping->scope;
  static constexpr char question = 0;
  const bool canWrite = groups.size() >= 2 && inOriginalScope(scope, grouping->subject, [&](Scope &original) {
                          const auto read = [&]() -> mlir::FailureOr<llvm::Any> {
                            MARBLE_CHECK(ends, splitEnds(original));
                            return llvm::Any(*ends);
                          };
                          const auto *answer =
                              llvm::any_cast<bool>(original.semanticReading(&question, read, grouping->written));
                          return answer && *answer;
                        });
  return {.groups = groups, .canWrite = canWrite};
}

bool in_axis_order(const Formula &entry) {
  const auto grouping = axisGroups(entry);
  if (!grouping) {
    return false;
  }
  const auto rowAxes = grouping->scope->queries.terms().at(grouping->subject).type.getRows().getSizes().size();
  std::optional<std::size_t> previousRow;
  std::optional<std::size_t> previousColumn;
  for (const auto &part : grouping->components->parts) {
    for (const auto axis : part) {
      auto &previous = axis < rowAxes ? previousRow : previousColumn;
      if (previous && axis < *previous) {
        return false;
      }
      previous = axis;
    }
  }
  return true;
}

Matrix kron(const Formula &entry, const AxisGrouping &grouping) {
  if (!grouping.canWrite) {
    return {};
  }
  const auto groups = axisGroups(entry);
  if (!groups) {
    return {};
  }
  return deferred_matrix([groups = *groups](Build &build) { return writeKronecker(build, groups); });
}

mlir::FailureOr<std::optional<TermId>> kroneckerFactors(Build &build, TermId input, const Env &env) {
  Scope scope{.queries = build.queries(), .term = input, .env = env};
  const auto groups = axisGroups(readFormula(scope, scope.entry().formula));
  if (!groups) {
    return mlir::failure();
  }
  if (groups->components->parts.size() < 2) {
    return std::optional<TermId>{};
  }
  MARBLE_CHECK(ends, splitEnds(scope));
  if (!*ends) {
    return std::optional<TermId>{};
  }
  return writeKronecker(build, *groups);
}

} // namespace marble::normalize::declaration
