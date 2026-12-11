// What selection reads of a sum of blocks for the block families' headers (SumReading.h). Nothing is added to the
// e-graph.

#include "SumReading.h"

#include <algorithm>
#include <limits>
#include <map>
#include <numeric>
#include <ranges>

#include "CircuitSteps.h"
#include "Combinators.h"
#include "marble/Support/Check.h"
#include "marble/Support/InternalDiagnostic.h"
#include "marble/math/Sorting.h"

namespace marble::select {

using normalize::Kind;

namespace {

// The data register's slot: the smallest period of the blocks' rows (components of size 1 dropped), and how many slots
// a shape is.
class SlotShape {
public:
  SlotShape(const math::Context &ctx, normalize::Queries &queries) : ctx_(ctx), queries_(queries) {}

  // The rows' period; false where the rows have no components of size above 1.
  bool setUnit(ShapeType rows) {
    std::vector<math::PolyId> extents = nontrivial(rows);
    for (std::size_t p = 1; p <= extents.size(); ++p) {
      if (repeats(extents, p)) {
        unit_.assign(extents.begin(), extents.begin() + static_cast<std::ptrdiff_t>(p));
        return true;
      }
    }
    return false;
  }
  // The number of slots of a shape, none where it is not a whole number of them.
  std::optional<unsigned> count(ShapeType shape) {
    const std::vector<math::PolyId> extents = nontrivial(shape);
    if (extents.size() % unit_.size() != 0) {
      return std::nullopt;
    }
    for (std::size_t i = 0; i < extents.size(); ++i) {
      if (extents[i] != unit_[i % unit_.size()]) {
        return std::nullopt;
      }
    }
    return static_cast<unsigned>(extents.size() / unit_.size());
  }
  // The slot's components, from the sizes of `rows`.
  ShapeType shape(ShapeType rows) {
    std::vector<math::ExprId> sizes;
    const std::vector<math::PolyId> extents = extentsOf(rows);
    for (std::size_t i = 0; i < extents.size() && sizes.size() < unit_.size(); ++i) {
      if (!one(extents[i])) {
        sizes.push_back(rows.getSizes()[i]);
      }
    }
    return ShapeType::get(rows.getContext(), sizes);
  }

private:
  [[nodiscard]] bool one(math::PolyId p) const { return ctx_.constant_value(p) == std::optional(math::Rational(1)); }
  std::vector<math::PolyId> extentsOf(ShapeType shape) {
    const std::optional<std::vector<math::PolyId>> extents = queries_.extents(shape);
    return extents ? *extents : std::vector<math::PolyId>();
  }
  std::vector<math::PolyId> nontrivial(ShapeType shape) {
    std::vector<math::PolyId> out;
    for (const math::PolyId p : extentsOf(shape)) {
      if (!one(p)) {
        out.push_back(p);
      }
    }
    return out;
  }
  static bool repeats(const std::vector<math::PolyId> &extents, std::size_t p) {
    if (extents.size() % p != 0) {
      return false;
    }
    for (std::size_t i = p; i < extents.size(); ++i) {
      if (extents[i] != extents[i - p]) {
        return false;
      }
    }
    return true;
  }

  const math::Context &ctx_;
  normalize::Queries &queries_;
  std::vector<math::PolyId> unit_;
};

// The slot of each factor's first slot in a ⊗ of the counts `of`: the last factor lowest.
std::vector<unsigned> offsets(const std::vector<unsigned> &of) {
  std::vector<unsigned> out(of.size());
  unsigned low = 0;
  for (std::size_t i = of.size(); i-- > 0;) {
    out[i] = low;
    low += of[i];
  }
  return out;
}

bool permutation(std::span<const unsigned> target) {
  std::vector<bool> seen(target.size(), false);
  for (const unsigned t : target) {
    if (t >= target.size() || seen[t]) {
      return false;
    }
    seen[t] = true;
  }
  return true;
}

} // namespace

Transpositions transpositions(std::span<const unsigned> target) {
  const auto n = static_cast<unsigned>(target.size());
  std::vector<unsigned> content(n); // the content now at each slot, named by its slot at the start
  std::ranges::iota(content, 0U);
  Transpositions out;
  for (unsigned s = 0; s < n; ++s) {
    while (target[content[s]] != s) {
      const unsigned to = target[content[s]];
      out.emplace_back(s, to);
      std::swap(content[s], content[to]);
    }
  }
  return out;
}

std::optional<SlotLayout> slotLayout(std::span<const SlotCounts> factors, std::optional<std::size_t> lowest) {
  std::vector<unsigned> rows;
  std::vector<unsigned> cols;
  for (const SlotCounts &f : factors) {
    rows.push_back(f.rows);
    cols.push_back(f.cols);
  }
  const unsigned total = std::accumulate(rows.begin(), rows.end(), 0U);
  if (total != std::accumulate(cols.begin(), cols.end(), 0U)) {
    return std::nullopt;
  }
  const unsigned lowestRows = lowest ? rows[*lowest] : 0;
  const unsigned lowestCols = lowest ? cols[*lowest] : 0;
  if (lowestRows > lowestCols) {
    return std::nullopt;
  }
  // the others, in order
  std::vector<std::size_t> rest; // their indices
  std::vector<unsigned> restRows;
  std::vector<unsigned> restCols;
  for (std::size_t i = 0; i < factors.size(); ++i) {
    if (!lowest || i != *lowest) {
      rest.push_back(i);
      restRows.push_back(rows[i]);
      restCols.push_back(cols[i]);
    }
  }
  const std::vector<unsigned> actualCols = offsets(cols);
  const std::vector<unsigned> actualRows = offsets(rows);
  const std::vector<unsigned> restColOffsets = offsets(restCols);
  const std::vector<unsigned> restRowOffsets = offsets(restRows);
  const unsigned restWidth = total - lowestCols; // the others' column slots
  // columns: the actual slot of each factor's local slot a goes to the lowest slots or above them
  std::vector<unsigned> columns(total, 0);
  for (std::size_t i = 0; i < factors.size(); ++i) {
    for (unsigned a = 0; a < cols[i]; ++a) {
      if (lowest && i == *lowest) {
        columns[actualCols[i] + a] = a;
      } else {
        const auto g = static_cast<std::size_t>(std::ranges::find(rest, i) - rest.begin());
        columns[actualCols[i] + a] = lowestCols + restColOffsets[g] + a;
      }
    }
  }
  // rows: the layout's slot of each local slot, to where the ⊗ has it
  std::vector<unsigned> rowTargets(total, 0);
  for (unsigned a = 0; a < lowestRows; ++a) {
    rowTargets[a] = actualRows[*lowest] + a;
  }
  for (std::size_t g = 0; g < rest.size(); ++g) {
    for (unsigned a = 0; a < restRows[g]; ++a) {
      const unsigned u = restRowOffsets[g] + a; // the others' local row slot
      const unsigned from = u < restWidth ? lowestCols + u : lowestRows + (u - restWidth);
      rowTargets[from] = actualRows[rest[g]] + a;
    }
  }
  if (!permutation(columns) || !permutation(rowTargets)) {
    return std::nullopt;
  }
  return SlotLayout{.columns = transpositions(columns), .rows = transpositions(rowTargets)};
}

// A summand with a ⊗ node is read by it (a class also holds its ⊗'s distributed over sums, which are not its summands);
// one with none but a + node is the nested sum's (saturate::flattenSum: each class read once), a class met again on its
// own path is a cycle. A summand of several copies is declined: a sum of blocks' summands are an LCU's branches, one a
// summand, and copies would be equal branches.
std::optional<std::vector<std::vector<saturate::ClassId>>> Selector::productSummands(saturate::ClassId k) {
  const saturate::EGraph &graph = *seeded_.graph;
  const auto productOf = [&](saturate::ClassId s) {
    return std::ranges::find_if(graph.nodes(s), [&](saturate::NodeId m) { return graph.node(m).kind == Kind::kron; });
  };
  for (const saturate::NodeId n : graph.nodes(k)) {
    if (graph.node(n).kind != Kind::add) {
      continue;
    }
    const std::optional<saturate::Flattened> sum =
        saturate::flattenSum(graph, k, graph.node(n), [&](saturate::ClassId s) -> std::optional<saturate::ReadAs> {
          return productOf(s) != graph.nodes(s).end() ? saturate::ReadAs::whole : saturate::ReadAs::open;
        });
    if (!sum || sum->cyclic) {
      continue;
    }
    std::vector<std::vector<saturate::ClassId>> factors;
    for (const saturate::Summand &s : sum->summands) {
      const auto product = productOf(s.k);
      if (s.copies != 1 || product == graph.nodes(s.k).end()) {
        factors.clear(); // a summand twice, or of no ⊗ and no + node
        break;
      }
      factors.push_back(graph.node(*product).children);
    }
    if (factors.size() >= 2) {
      return factors;
    }
  }
  return std::nullopt;
}

Combine &SumReading::combine() const { return selector.combine_; }

construct::MatchContext &SumReading::match() const { return selector.match_; }

mlir::LogicalResult SumReading::fault(std::string_view stage, std::string_view what) const {
  return reportInternalError(selector.seeded_.terms->here(), stage, math::internal_error(what).error());
}

const math::Names &SumReading::fixed() const { return selector.match_.fixed; }

mlir::FailureOr<std::optional<std::vector<SlotProduct>>> SumReading::products() {
  const saturate::EGraph &graph = *selector.seeded_.graph;
  Combine &c = combine();
  SlotShape shapes(c.exact.context(), c.queries);
  const MatrixType selectorType = terms.front().selector;
  const std::size_t levelComponents = selectorType.getRows().getSizes().size();
  const auto without = [&](ShapeType shape) {
    const llvm::ArrayRef<math::ExprId> sizes = shape.getSizes();
    return ShapeType::get(shape.getContext(), sizes.drop_front(levelComponents));
  };
  std::optional<std::vector<SlotProduct>> none; // returned where the sum is not products on whole slots
  if (!shapes.setUnit(without(type.getRows()))) {
    return none;
  }
  const std::optional<unsigned> total = shapes.count(without(type.getRows()));
  if (!total || shapes.count(without(type.getCols())) != total) {
    return none;
  }
  const auto typeOf = [&](saturate::ClassId k) {
    return selector.seeded_.terms->at(graph.node(graph.nodes(k).front()).term).type;
  };
  const auto countsOf = [&](saturate::ClassId k) -> std::optional<SlotCounts> {
    const MatrixType t = typeOf(k);
    const std::optional<unsigned> rows = shapes.count(t.getRows());
    const std::optional<unsigned> cols = shapes.count(t.getCols());
    return rows && cols ? std::optional(SlotCounts{.rows = *rows, .cols = *cols}) : std::nullopt;
  };

  // the products: a term's operands, one of them expanded where it is a sum of ⊗'s with the same slots in each place
  std::vector<std::pair<std::size_t, std::vector<saturate::ClassId>>> expanded;
  for (std::size_t k = 0; k < terms.size(); ++k) {
    const std::vector<saturate::ClassId> &operands = terms[k].operands;
    std::vector<std::vector<saturate::ClassId>> options{operands};
    for (std::size_t i = 0; i < operands.size(); ++i) {
      const std::optional<std::vector<std::vector<saturate::ClassId>>> sums = selector.productSummands(operands[i]);
      if (!sums) {
        continue;
      }
      std::vector<std::vector<saturate::ClassId>> each;
      std::vector<std::pair<unsigned, unsigned>> first; // the first summand's slots, sorted: the others' are the same
      bool whole = true;
      for (std::size_t j = 0; whole && j < sums->size(); ++j) {
        std::vector<std::pair<unsigned, unsigned>> here;
        for (const saturate::ClassId f : (*sums)[j]) {
          const std::optional<SlotCounts> slotsOfFactor = countsOf(f);
          whole = whole && slotsOfFactor.has_value();
          if (slotsOfFactor) {
            here.emplace_back(slotsOfFactor->rows, slotsOfFactor->cols);
          }
        }
        marble::sort(here);
        if (j == 0) {
          first = here;
        }
        whole = whole && here == first;
        std::vector<saturate::ClassId> factors(operands.begin(), operands.begin() + static_cast<std::ptrdiff_t>(i));
        factors.insert(factors.end(), (*sums)[j].begin(), (*sums)[j].end());
        factors.insert(factors.end(), operands.begin() + static_cast<std::ptrdiff_t>(i) + 1, operands.end());
        each.push_back(std::move(factors));
      }
      if (whole) {
        options = std::move(each);
        break;
      }
    }
    for (std::vector<saturate::ClassId> &factors : options) {
      expanded.emplace_back(k, std::move(factors));
    }
  }

  // each factor class once: its member, slots and cost (the cost model's at the least size)
  std::map<std::uint32_t, construct::ChildCircuit> children;
  llvm::DenseMap<const Realization *, SlotCounts> slotCounts;
  const std::size_t least = selector.targetOrder().front();
  for (const auto &product : expanded) {
    for (const saturate::ClassId k : product.second) {
      if (children.contains(graph.find(k).value)) {
        continue;
      }
      const std::optional<SlotCounts> slotsOfClass = countsOf(k);
      if (!slotsOfClass || selector.frontier(k).empty()) {
        return none;
      }
      MARBLE_CHECK(member, selector.blockMember(selector.frontier(k), policy));
      if (*member == nullptr) {
        return none;
      }
      const std::optional<const Values *> v = selector.values(*member);
      if (!v) {
        return mlir::failure();
      }
      const math::Integer cost = c.model.cost((*v)->t[least], (*v)->r[least], (*v)->cliffords[least]);
      children.emplace(graph.find(k).value,
                       construct::ChildCircuit(construct::SelectedChild{.member = *member, .cost = cost}));
      slotCounts.try_emplace(member->get(), *slotsOfClass);
    }
  }
  std::vector<SlotProduct> out;
  for (const auto &[k, classes] : expanded) {
    SlotProduct product{.term = k, .row = terms[k].row, .col = terms[k].col, .scales = terms[k].scales, .factors = {}};
    for (const saturate::ClassId f : classes) {
      product.factors.push_back(children.at(graph.find(f).value));
    }
    out.push_back(std::move(product));
  }
  slot = shapes.shape(without(type.getRows()));
  slots = *total;
  counts = std::move(slotCounts);
  return std::optional(std::move(out));
}

mlir::FailureOr<RealizationRef> SumReading::realize(const construct::ChildCircuit &child) {
  // a class's member as it is; a composition made once its factors are made (each composition once)
  const auto madeOf = [&](const construct::ChildCircuit &at) -> RealizationRef {
    if (at.selected()->member) {
      return at.selected()->member;
    }
    const auto found = std::ranges::find(made, at, &decltype(made)::value_type::first);
    return found == made.end() ? RealizationRef() : found->second;
  };
  Combine &c = combine();
  std::vector<std::pair<const construct::ChildCircuit *, bool>> pending{{&child, false}}; // bool: its factors pushed
  while (!pending.empty()) {
    const auto [at, expanded] = pending.back();
    const construct::SelectedChild *selected = at->selected();
    if (selected == nullptr) {
      return reportInternalError(selector.seeded_.terms->here(), "reading a sum of blocks",
                                 math::internal_error("A block's child must be a selected circuit").error(),
                                 combine().model.name());
    }
    if (madeOf(*at)) {
      pending.pop_back();
      continue;
    }
    if (!expanded) {
      pending.back().second = true;
      for (const construct::ChildCircuit &factor : std::views::reverse(selected->factors)) {
        pending.emplace_back(&factor, false);
      }
      continue;
    }
    pending.pop_back();
    std::vector<RealizationRef> members;
    members.reserve(selected->factors.size());
    for (const construct::ChildCircuit &factor : selected->factors) {
      members.push_back(madeOf(factor));
    }
    RealizationRef part = members.front();
    if (members.size() > 1) {
      ShapeType rows = members.front()->type.getRows();
      ShapeType cols = members.front()->type.getCols();
      for (std::size_t i = 1; i < members.size(); ++i) {
        rows = concat(rows, members[i]->type.getRows());
        cols = concat(cols, members[i]->type.getCols());
      }
      MARBLE_CHECK(product, kron(c, cls, MatrixType::get(type.getContext(), rows, cols), members));
      part = *product;
    }
    for (const math::ExprId f : selected->scales) {
      MARBLE_CHECK(scaled, scale(c, cls, part->type, f, part));
      part = *scaled;
    }
    made.emplace_back(*at, part);
  }
  return madeOf(child);
}

std::optional<unsigned> SumReading::levels() {
  if (levelCount) {
    return levelCount;
  }
  const std::optional<std::optional<std::vector<math::Integer>>> extents =
      selector.fixedExtents(terms.front().selector.getRows());
  const std::optional<std::uint64_t> extent =
      extents && *extents && (*extents)->size() == 1
          ? (**extents)[0].as_natural_at_most(std::numeric_limits<unsigned>::max())
          : std::nullopt;
  if (!extents || !*extents || (*extents)->size() != 1 || (**extents)[0].sign() <= 0 ||
      !selector.outcome_.permits(extent.has_value(), "shared block levels", UnfinishedReason::numberLimit)) {
    return std::nullopt; // the selector's levels, a parameter-free extent (blockEntries read it so)
  }
  levelCount = static_cast<unsigned>(*extent);
  return levelCount;
}

mlir::FailureOr<std::optional<Weighted>> SumReading::weigh(unsigned levels, const std::vector<unsigned> &rows,
                                                           const std::vector<unsigned> &cols,
                                                           const std::vector<math::XId> &alphas) {
  return selector.weigh(levels, rows, cols, alphas);
}

mlir::FailureOr<math::XId> SumParts::subnormalization(const construct::ChildCircuit &child) {
  MARBLE_CHECK(made, reading_.realize(child));
  math::ExactExprs &x = reading_.combine().exact;
  const math::XId alpha = alphaOf(x, **made);
  const std::expected<math::XId, math::Error> fixed = x.at(alpha, reading_.fixed());
  return fixed.has_value() ? *fixed : alpha;
}

std::optional<construct::declaration::UnitCounts> SumParts::units(const construct::ChildCircuit &child) {
  const construct::SelectedChild *selected = child.selected();
  const auto found =
      selected != nullptr && selected->member ? reading_.counts.find(selected->member.get()) : reading_.counts.end();
  if (found == reading_.counts.end()) {
    return std::nullopt;
  }
  return construct::declaration::UnitCounts{.rows = found->second.rows, .columns = found->second.cols};
}

mlir::FailureOr<math::XId> SumParts::unitWidth() {
  return widthOf(reading_.combine().exact, reading_.combine().queries, reading_.slot);
}

mlir::FailureOr<math::XId> SumParts::registerWidth(marble::declaration::Side side) {
  return widthOf(reading_.combine().exact, reading_.combine().queries,
                 side == marble::declaration::Side::rows ? reading_.type.getRows() : reading_.type.getCols());
}

mlir::FailureOr<std::optional<Schur>> SumParts::schurTest(unsigned levels, const std::vector<unsigned> &rows,
                                                          const std::vector<unsigned> &columns,
                                                          const std::vector<math::XId> &weights) {
  MARBLE_CHECK(weighted, reading_.weigh(levels, rows, columns, weights));
  return weighted->has_value() ? std::optional((*weighted)->schur) : std::nullopt;
}

} // namespace marble::select
