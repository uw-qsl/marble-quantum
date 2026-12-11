// A construction read at a class (ClassMatch.h) and the words of constructions with parts (PartsWords.h).

#include "Construct/ClassMatch.h"

#include <algorithm>

#include "Select/SumReading.h"
#include "marble/math/Sorting.h"
#include "marble/math/TraversalFrame.h"

namespace marble::declaration::detail {
struct MatchedSummandAccess {
  static MatchedSummand make(std::size_t position) { return MatchedSummand(position); }
  static std::size_t position(const MatchedSummand &summand) { return summand.position_; }
};
} // namespace marble::declaration::detail

namespace marble::construct::declaration {

namespace typed = marble::declaration;
using typed::detail::Access;
using typed::detail::Operation;
using typed::detail::Sort;

namespace {

// The placeholders of a pattern in the order they first stand in it.
void placeholders(const typed::detail::Arena &terms, NodeId root, std::vector<NodeId> &out) {
  std::vector<NodeId> pending{root};
  llvm::DenseMap<std::size_t, bool> seen;
  while (!pending.empty()) {
    const NodeId at = pending.back();
    pending.pop_back();
    if (!seen.try_emplace(at.position, true).second) {
      continue;
    }
    const auto *node = terms.find(at);
    if (node == nullptr) {
      continue;
    }
    if (node->operation == Operation::slot || node->operation == Operation::eachSlot) {
      out.push_back(at);
      continue;
    }
    const auto operands = terms.operands(*node);
    for (const NodeId operand : llvm::reverse(operands)) {
      pending.push_back(operand); // the first operand read first
    }
  }
}

} // namespace

bool ClassMatch::bind(typed::Matrix pattern, const std::vector<std::vector<ClassValue>> &summands) {
  std::vector<NodeId> slots;
  placeholders(exact_.terms, Access::id(pattern), slots);
  math::ExactExprs &x = exact_.context.exact;
  bound_.clear();
  for (const std::vector<ClassValue> &values : summands) {
    if (values.size() != slots.size()) {
      return false;
    }
    Bound summand;
    for (std::size_t k = 0; k < slots.size(); ++k) {
      const auto *node = exact_.terms.find(slots[k]);
      const ClassValue &value = values[k];
      const bool run = node->operation == Operation::eachSlot;
      if (run != (value.kind == ClassValue::Kind::matrices)) {
        return false;
      }
      switch (value.kind) {
      case ClassValue::Kind::index:
        if (node->sort != Sort::index) {
          return false;
        }
        summand.one.try_emplace(slots[k].position, Access::id(typed::Index(value.index)));
        break;
      case ClassValue::Kind::formula: {
        if (node->sort != Sort::formula) {
          return false;
        }
        std::vector<math::XId> parts;
        parts.reserve(value.factors.size());
        for (const math::ExprId f : value.factors) {
          parts.push_back(x.scalar(f));
        }
        const math::XId product = parts.empty() ? x.number(math::Rational(1)) : x.mul(parts);
        summand.one.try_emplace(slots[k].position, Access::id(formula(product, value.factors)));
        break;
      }
      case ClassValue::Kind::matrix:
        if (node->sort != Sort::matrix || value.matrices.size() != 1) {
          return false;
        }
        summand.one.try_emplace(slots[k].position, Access::id(matrix(value.matrices.front())));
        break;
      case ClassValue::Kind::matrices: {
        std::vector<NodeId> leaves;
        leaves.reserve(value.matrices.size());
        for (const ChildCircuit &child : value.matrices) {
          leaves.push_back(Access::id(matrix(child)));
        }
        summand.runs.try_emplace(slots[k].position, std::move(leaves));
        break;
      }
      }
    }
    bound_.push_back(std::move(summand));
  }
  return true;
}

std::optional<NodeId> ClassMatch::value(std::size_t summand, NodeId placeholder) const {
  if (summand >= bound_.size()) {
    return std::nullopt;
  }
  const auto found = bound_[summand].one.find(placeholder.position);
  return found == bound_[summand].one.end() ? std::nullopt : std::optional(found->second);
}

const std::vector<NodeId> *ClassMatch::values(std::size_t summand, NodeId placeholder) const {
  if (summand >= bound_.size()) {
    return nullptr;
  }
  const auto found = bound_[summand].runs.find(placeholder.position);
  return found == bound_[summand].runs.end() ? nullptr : &found->second;
}

typed::Matrix ClassMatch::matrix(ChildCircuit child) {
  const auto leaf = typed::detail::make<typed::Matrix>(Operation::exactValue, {}, std::source_location::current());
  matrices_.try_emplace(Access::id(leaf).position, std::move(child));
  return leaf;
}

typed::Formula ClassMatch::formula(math::XId value, std::vector<math::ExprId> factors) {
  const typed::Formula leaf = typed::detail::RegisterTermAccess::formula(exact_.exact_number(value));
  factors_.try_emplace(Access::id(leaf).position, std::move(factors));
  return leaf;
}

typed::Qubits ClassMatch::qubits(std::vector<RegisterSpan> spans) {
  const auto leaf = typed::detail::make<typed::Qubits>(Operation::exactValue, {}, std::source_location::current());
  qubits_.try_emplace(Access::id(leaf).position, std::move(spans));
  return leaf;
}

namespace {

// What the readers below look up: the class match and the terms it has reader. Taken by value, as a traversal
// coroutine's parameters are.
struct ClassReader {
  const ClassMatch &match;
  const llvm::DenseMap<std::size_t, std::vector<RegisterSpan>> &qubits;
  const llvm::DenseMap<std::size_t, ChildCircuit> &matrices;
};

Traversal<std::optional<std::vector<RegisterSpan>>> spansStep(ClassReader reader, NodeId qubits);
Traversal<std::optional<math::XId>> amountStep(ClassReader reader, NodeId count);
Traversal<std::optional<ChildCircuit>> childStep(ClassReader reader, NodeId matrix);

Traversal<std::optional<std::vector<RegisterSpan>>> spansStep(ClassReader reader, NodeId qubits) {
  if (const auto found = reader.qubits.find(qubits.position); found != reader.qubits.end()) {
    co_return found->second;
  }
  const auto *node = reader.match.exact().terms.find(qubits);
  if (node == nullptr) {
    co_return std::nullopt;
  }
  const auto operands = reader.match.exact().terms.operands(*node);
  // qubits of found qubits: the lists joined, the lowest of a list, a list from a place on
  math::ExactExprs &x = reader.match.exact().context.exact;
  const auto isZero = [&](math::XId value) {
    const auto known = x.rational(value);
    return known && known->is_zero();
  };
  // Two numbers of qubits are compared as numbers, else as multiples of the class's unit (a unit whose width reads a
  // size may be 0 at one: 1 unit against 2 is then not decided as numbers, and the lists are whole units).
  const auto unit = reader.match.parts().unitWidth();
  const auto units = [&](math::XId qubits) -> std::optional<unsigned> {
    if (mlir::failed(unit)) {
      return std::nullopt;
    }
    constexpr unsigned kMostUnits = 256;
    for (unsigned k = 0; k <= kMostUnits; ++k) {
      const math::XId multiple = x.mul(x.number(math::Rational(static_cast<std::int64_t>(k))), *unit);
      if (qubits == multiple || x.equals(qubits, multiple) == math::Truth::yes) {
        return k;
      }
    }
    return std::nullopt;
  };
  // a ≤ b at every point of the domain, as marble_math decides it: the greater of the two is b. Two widths that read
  // a size (6 + 3n against 20 + 9n) are no numbers to compare, and a maximum folds to the item proved at least the
  // other. Widths are whole numbers, so a < b is a + 1 ≤ b.
  const auto provedAtMost = [&](math::XId a, math::XId b) { return x.max(a, b) == b; };
  const auto atMost = [&](math::XId a, math::XId b) {
    if (a == b || x.equals(a, b) == math::Truth::yes || x.less(a, b) == math::Truth::yes || provedAtMost(a, b)) {
      return true;
    }
    const auto ua = units(a);
    const auto ub = ua ? units(b) : std::nullopt;
    return ua && ub && *ua <= *ub;
  };
  const auto below = [&](math::XId a, math::XId b) {
    if (x.less(a, b) == math::Truth::yes || provedAtMost(x.add(a, x.number(math::Rational(1))), b)) {
      return true;
    }
    const auto ua = units(a);
    const auto ub = ua ? units(b) : std::nullopt;
    return ua && ub && *ua < *ub;
  };
  if (node->operation == Operation::joined) {
    std::vector<RegisterSpan> out;
    for (const NodeId part : operands) {
      const auto spansOfPart = co_await visit(spansStep, reader, part);
      if (!spansOfPart) {
        co_return std::nullopt;
      }
      llvm::append_range(out, *spansOfPart);
    }
    co_return out;
  }
  if ((node->operation == Operation::lowest || node->operation == Operation::from) && operands.size() == 2) {
    const auto list = co_await visit(spansStep, reader, operands[0]);
    const auto count = co_await visit(amountStep, reader, operands[1]);
    if (!list || !count) {
      co_return std::nullopt;
    }
    const bool lowest = node->operation == Operation::lowest;
    std::vector<RegisterSpan> out;
    math::XId left = *count; // still to take (lowest) or to pass (from)
    for (const RegisterSpan &span : *list) {
      if (isZero(span.width)) {
        continue;
      }
      if (isZero(left)) {
        if (!lowest) {
          out.push_back(span);
        }
        continue;
      }
      if (atMost(span.width, left)) { // the whole span is taken, or passed
        if (lowest) {
          out.push_back(span);
        }
        left = x.sub(left, span.width);
        continue;
      }
      if (!below(left, span.width)) {
        co_return std::nullopt; // where the cut falls is not decided
      }
      if (lowest) {
        out.push_back(RegisterSpan{.side = span.side, .start = span.start, .width = left});
      } else {
        out.push_back(
            RegisterSpan{.side = span.side, .start = x.add(span.start, left), .width = x.sub(span.width, left)});
      }
      left = x.number(math::Rational(0));
    }
    co_return isZero(left) ? std::optional(std::move(out)) : std::nullopt; // no more qubits than the list has
  }
  if (node->operation != Operation::qubits) {
    co_return std::nullopt;
  }
  const auto *coordinate = operands.size() == 1 ? reader.match.exact().terms.find(operands.front()) : nullptr;
  if (coordinate == nullptr ||
      (coordinate->operation != Operation::row && coordinate->operation != Operation::column)) {
    co_return std::nullopt;
  }
  const typed::Side side = coordinate->operation == Operation::row ? typed::Side::rows : typed::Side::columns;
  const auto width = reader.match.parts().registerWidth(side);
  if (mlir::failed(width)) {
    reader.match.exact().recordFailure();
    co_return std::nullopt;
  }
  co_return std::vector<RegisterSpan>{RegisterSpan{
      .side = side, .start = reader.match.exact().context.exact.number(math::Rational(0)), .width = *width}};
}

// A number of qubits: a list's width, sums and differences of such, or an exact number.
Traversal<std::optional<math::XId>> amountStep(ClassReader reader, NodeId count) {
  const auto *node = reader.match.exact().terms.find(count);
  if (node == nullptr) {
    co_return std::nullopt;
  }
  math::ExactExprs &x = reader.match.exact().context.exact;
  const auto operands = reader.match.exact().terms.operands(*node);
  if (node->operation == Operation::width && operands.size() == 1) {
    const auto list = co_await visit(spansStep, reader, operands.front());
    if (!list) {
      co_return std::nullopt;
    }
    math::XId total = x.number(math::Rational(0));
    for (const RegisterSpan &span : *list) {
      total = x.add(total, span.width);
    }
    co_return total;
  }
  if ((node->operation == Operation::add || node->operation == Operation::subtract) && operands.size() == 2) {
    const auto a = co_await visit(amountStep, reader, operands[0]);
    const auto b = co_await visit(amountStep, reader, operands[1]);
    if (!a || !b) {
      co_return std::nullopt;
    }
    co_return node->operation == Operation::add ? x.add(*a, *b) : x.sub(*a, *b);
  }
  co_return reader.match.number(Access::value<typed::Formula>(count));
}

Traversal<std::optional<ChildCircuit>> childStep(ClassReader reader, NodeId matrix) {
  if (const auto found = reader.matrices.find(matrix.position); found != reader.matrices.end()) {
    co_return found->second;
  }
  const auto *node = reader.match.exact().terms.find(matrix);
  if (node == nullptr) {
    co_return std::nullopt;
  }
  const auto operands = reader.match.exact().terms.operands(*node);
  // a composition's factors where it is a plain Kronecker product, else the child itself
  const auto factorsOf = [](const ChildCircuit &part) {
    const SelectedChild *selected = part.selected();
    return selected != nullptr && !selected->member && selected->scales.empty() ? selected->factors
                                                                                : std::vector<ChildCircuit>{part};
  };
  if (node->operation == Operation::kronecker && operands.size() == 2) {
    const auto left = co_await visit(childStep, reader, operands[0]);
    const auto right = co_await visit(childStep, reader, operands[1]);
    if (!left || !right) {
      co_return std::nullopt;
    }
    std::vector<ChildCircuit> factors = factorsOf(*left);
    llvm::append_range(factors, factorsOf(*right));
    co_return ChildCircuit(
        SelectedChild{.member = nullptr, .cost = math::Integer(0), .factors = factors, .scales = {}});
  }
  if (node->operation == Operation::scaleMatrix && operands.size() == 2) {
    const std::vector<math::ExprId> *scale = reader.match.writtenFactors(operands[0]);
    auto body = co_await visit(childStep, reader, operands[1]);
    if (!body) {
      co_return std::nullopt; // a matrix no reader found
    }
    if (scale == nullptr) { // a scale no reader found: only 1 leaves the matrix itself
      const auto value = reader.match.number(Access::value<typed::Formula>(operands[0]));
      const auto rational = value ? reader.match.exact().context.exact.rational(*value) : std::nullopt;
      co_return rational && *rational == math::Rational(1) ? body : std::nullopt;
    }
    if (scale->empty()) {
      co_return body; // a scale of 1 as written: none
    }
    const SelectedChild *selected = body->selected();
    if (selected != nullptr && !selected->member) { // a product: its scales follow
      SelectedChild scaled = *selected;
      llvm::append_range(scaled.scales, *scale);
      co_return ChildCircuit(std::move(scaled));
    }
    co_return ChildCircuit(
        SelectedChild{.member = nullptr, .cost = math::Integer(0), .factors = {*body}, .scales = *scale});
  }
  co_return std::nullopt;
}

} // namespace

std::optional<std::vector<RegisterSpan>> ClassMatch::spans(NodeId qubits) const {
  const ClassReader reader{.match = *this, .qubits = qubits_, .matrices = matrices_};
  return Traversal<std::optional<std::vector<RegisterSpan>>>::run(marble::visit(spansStep, reader, qubits));
}

std::optional<math::XId> ClassMatch::amount(NodeId count) const {
  const ClassReader reader{.match = *this, .qubits = qubits_, .matrices = matrices_};
  return Traversal<std::optional<math::XId>>::run(marble::visit(amountStep, reader, count));
}

const std::vector<math::ExprId> *ClassMatch::writtenFactors(NodeId formula) const {
  const auto found = factors_.find(formula.position);
  return found == factors_.end() ? nullptr : &found->second;
}

std::optional<ChildCircuit> ClassMatch::child(NodeId matrix) const {
  const ClassReader reader{.match = *this, .qubits = qubits_, .matrices = matrices_};
  return Traversal<std::optional<ChildCircuit>>::run(marble::visit(childStep, reader, matrix));
}

} // namespace marble::construct::declaration

namespace marble::declaration {

using construct::declaration::ClassMatch;

namespace {

// The match in force; none where a matched sum is read outside the when() of a construction read at a class, the
// author's mistake reported (the header is refused by that message) and every reader answering as for no match.
ClassMatch *activeMatch() {
  ClassMatch *match = ClassMatch::active;
  if (match == nullptr) {
    detail::DeclarationBuild::reportIssue("Read a matched sum only in the when() of a construction read at a class",
                                          std::source_location::current());
  }
  return match;
}

std::optional<math::XId> realizedAlpha(ClassMatch &match, const construct::ChildCircuit &child) {
  const auto alpha = match.parts().subnormalization(child);
  if (mlir::failed(alpha)) {
    match.exact().recordFailure();
    return std::nullopt;
  }
  return alpha;
}

} // namespace

Matrix sum_whose_every_summand_is(Matrix pattern, source_location source) {
  return detail::make<Matrix>(detail::Operation::everySummand, {detail::Access::id(pattern)}, source);
}

Matrix unit_entry(Index r, Index c, source_location source) {
  return entry_comprehension(bracket(row == r) * bracket(column == c), source);
}

Formula MatchedSummand::value_of(const Matched<Formula> &placeholder) const {
  const ClassMatch *match = activeMatch();
  const auto value =
      match != nullptr ? match->value(position_, detail::Access::id(Formula(placeholder))) : std::nullopt;
  return value ? detail::Access::value<Formula>(*value) : Formula(placeholder);
}
Index MatchedSummand::value_of(const Matched<Index> &placeholder) const {
  const ClassMatch *match = activeMatch();
  const auto value = match != nullptr ? match->value(position_, detail::Access::id(Index(placeholder))) : std::nullopt;
  return value ? detail::Access::value<Index>(*value) : Index(placeholder);
}
Matrix MatchedSummand::value_of(const Matched<Matrix> &placeholder) const {
  const ClassMatch *match = activeMatch();
  const auto value = match != nullptr ? match->value(position_, detail::Access::id(Matrix(placeholder))) : std::nullopt;
  return value ? detail::Access::value<Matrix>(*value) : Matrix(placeholder);
}
std::vector<Matrix> MatchedSummand::values_of(const Each<Matrix> &placeholder) const {
  std::vector<Matrix> out;
  const ClassMatch *match = activeMatch();
  if (const auto *values =
          match != nullptr ? match->values(position_, detail::Access::id(Matrix(placeholder))) : nullptr) {
    out.reserve(values->size());
    for (const detail::NodeId value : *values) {
      out.push_back(detail::Access::value<Matrix>(value));
    }
  }
  return out;
}

std::vector<MatchedSummand> matched_summands() {
  std::vector<MatchedSummand> out;
  const ClassMatch *match = activeMatch();
  if (match == nullptr) {
    return out;
  }
  out.reserve(match->summandCount());
  for (std::size_t k = 0; k < match->summandCount(); ++k) {
    out.push_back(detail::MatchedSummandAccess::make(k));
  }
  return out;
}

Matrix kronecker_of(const std::vector<Matrix> &factors) {
  if (factors.empty()) {
    detail::DeclarationBuild::reportIssue("Give kronecker_of one matrix at least", std::source_location::current());
    return Matrix();
  }
  std::optional<Matrix> product(factors.front());
  for (std::size_t k = 1; k < factors.size(); ++k) {
    const Matrix next = kronecker(*product, factors[k]);
    product.emplace(next);
  }
  return *product;
}

bool same(Matrix first, Matrix second) {
  const ClassMatch *found = activeMatch();
  if (found == nullptr) {
    return false;
  }
  const ClassMatch &match = *found;
  const auto a = match.child(detail::Access::id(first));
  const auto b = match.child(detail::Access::id(second));
  return a && b && *a == *b;
}

bool same(Qubits first, Qubits second) {
  const ClassMatch *found = activeMatch();
  if (found == nullptr) {
    return false;
  }
  const ClassMatch &match = *found;
  const auto a = match.spans(detail::Access::id(first));
  const auto b = match.spans(detail::Access::id(second));
  if (!a || !b || a->size() != b->size()) {
    return false;
  }
  for (std::size_t k = 0; k < a->size(); ++k) {
    if ((*a)[k].side != (*b)[k].side || (*a)[k].start != (*b)[k].start || (*a)[k].width != (*b)[k].width) {
      return false;
    }
  }
  return true;
}

bool same(Index first, Index second) {
  const ClassMatch *found = activeMatch();
  if (found == nullptr) {
    return false;
  }
  const ClassMatch &match = *found;
  const auto a = match.number(Formula(first));
  const auto b = match.number(Formula(second));
  if (!a || !b) {
    return false;
  }
  math::ExactExprs &x = match.exact().context.exact;
  return *a == *b || x.equals(*a, *b) == math::Truth::yes;
}

namespace {
// The class's column register split at the block register's width: the block's qubits, or the others.
Qubits registerPart(bool block) {
  ClassMatch *found = activeMatch();
  if (found == nullptr) {
    return column.qubits();
  }
  ClassMatch &match = *found;
  construct::declaration::ClassParts &parts = match.parts();
  math::ExactExprs &x = match.exact().context.exact;
  const auto whole = parts.registerWidth(Side::columns);
  const std::optional<unsigned> levels = parts.blockValues();
  if (mlir::failed(whole) || !levels) {
    match.exact().recordFailure();
    return column.qubits();
  }
  const math::XId zero = x.number(math::Rational(0));
  const math::XId width = x.number(math::Rational(
      static_cast<std::int64_t>(math::register_width(math::Integer(static_cast<std::int64_t>(*levels))))));
  const math::XId rest = x.sub(*whole, width);
  const bool low = parts.blockRegisterIsLowest();
  const construct::declaration::RegisterSpan span =
      block ? construct::declaration::RegisterSpan{.side = Side::columns, .start = low ? zero : rest, .width = width}
            : construct::declaration::RegisterSpan{.side = Side::columns, .start = low ? width : zero, .width = rest};
  return match.qubits({span});
}
} // namespace

Qubits block_register() { return registerPart(true); }
Qubits data_register() { return registerPart(false); }

Index block_positions() {
  ClassMatch *match = activeMatch();
  const std::optional<unsigned> levels = match != nullptr ? match->parts().blockValues() : std::nullopt;
  return Index(levels ? *levels : 0U);
}

bool is_one(Formula value) {
  ClassMatch *match = activeMatch();
  const auto number = match != nullptr ? match->number(value) : std::nullopt;
  if (!number) {
    return false;
  }
  const auto rational = match->exact().context.exact.rational(*number);
  return rational && *rational == math::Rational(1);
}

// subnormalization_of(matrix) where a class is being read (the one definition of the word is beside the register
// reading, RegisterConstructionTerms.cpp, and comes here when a class match is the reading in force).
Formula detail::subnormalizationAtClass(Matrix matrix) {
  ClassMatch *found = activeMatch();
  if (found == nullptr) {
    return 0;
  }
  ClassMatch &match = *found;
  const auto child = match.child(detail::Access::id(matrix));
  const auto alpha = child ? realizedAlpha(match, *child) : std::nullopt;
  if (!alpha) {
    match.exact().recordFailure();
    return 0;
  }
  return match.formula(*alpha);
}

std::vector<Matrix> in_order_of_cost_to_build(const std::vector<Matrix> &matrices) {
  const ClassMatch *found = activeMatch();
  if (found == nullptr) {
    return matrices;
  }
  const ClassMatch &match = *found;
  const auto costOf = [&](const Matrix &m) {
    const auto child = match.child(detail::Access::id(m));
    const construct::SelectedChild *selected = child ? child->selected() : nullptr;
    return selected != nullptr ? selected->cost : math::Integer(0);
  };
  std::vector<std::size_t> order(matrices.size());
  for (std::size_t k = 0; k < order.size(); ++k) {
    order[k] = k;
  }
  marble::sort(order, [&](std::size_t a, std::size_t b) { return costOf(matrices[a]) < costOf(matrices[b]); });
  std::vector<Matrix> out;
  out.reserve(order.size());
  for (const std::size_t k : order) {
    out.push_back(matrices[k]);
  }
  return out;
}

bool costs_nothing_to_build(Matrix matrix) {
  const ClassMatch *match = activeMatch();
  const auto child = match != nullptr ? match->child(detail::Access::id(matrix)) : std::nullopt;
  const construct::SelectedChild *selected = child ? child->selected() : nullptr;
  return selected == nullptr || selected->cost.sign() <= 0;
}

std::optional<SchurTest> schur_test(Index rowCount, const std::vector<Index> &rows, const std::vector<Index> &columns,
                                    const std::vector<Formula> &weights) {
  ClassMatch *found = activeMatch();
  if (found == nullptr) {
    return std::nullopt;
  }
  ClassMatch &match = *found;
  math::ExactExprs &x = match.exact().context.exact;
  const auto natural = [&](Index value) -> std::optional<unsigned> {
    const auto number = match.number(Formula(value));
    const auto rational = number ? x.rational(*number) : std::nullopt;
    if (!rational || !rational->is_integer()) {
      return std::nullopt;
    }
    const auto bounded = rational->numerator().as_natural_at_most(std::numeric_limits<unsigned>::max());
    return bounded ? std::optional(static_cast<unsigned>(*bounded)) : std::nullopt;
  };
  std::vector<unsigned> r;
  std::vector<unsigned> c;
  std::vector<math::XId> w;
  for (std::size_t k = 0; k < weights.size() && k < rows.size() && k < columns.size(); ++k) {
    const auto rowValue = natural(rows[k]);
    const auto columnValue = natural(columns[k]);
    const auto weight = match.number(weights[k]);
    if (!rowValue || !columnValue || !weight) {
      return std::nullopt;
    }
    r.push_back(*rowValue);
    c.push_back(*columnValue);
    w.push_back(*weight);
  }
  const std::optional<unsigned> levels = match.parts().blockValues();
  const std::optional<unsigned> stated = natural(rowCount);
  if (!levels || !stated || *levels != *stated) {
    return std::nullopt;
  }
  const auto tested = match.parts().schurTest(*levels, r, c, w);
  if (mlir::failed(tested)) {
    match.exact().recordFailure();
    return std::nullopt;
  }
  if (!tested->has_value()) {
    return std::nullopt;
  }
  const select::Schur &schur = **tested;
  SchurTest out{.bound = match.formula(x.number(schur.alpha)), .rowFactors = {}, .columnFactors = {}};
  for (std::size_t k = 0; k < r.size(); ++k) {
    out.rowFactors.push_back(match.formula(x.number(schur.p[r[k]])));
    out.columnFactors.push_back(match.formula(x.number(schur.q[c[k]])));
  }
  return out;
}

std::vector<Qubits> places_in_kronecker_product(Qubits qubits, const std::vector<Matrix> &factors,
                                                const std::vector<Matrix> &lowest, Side side) {
  ClassMatch *found = activeMatch();
  if (found == nullptr) {
    return {};
  }
  ClassMatch &match = *found;
  construct::declaration::ClassParts &parts = match.parts();
  math::ExactExprs &x = match.exact().context.exact;
  const auto register_ = match.spans(detail::Access::id(qubits));
  if (!register_ || register_->size() != 1 || factors.empty()) {
    return {};
  }
  const auto unit = parts.unitWidth();
  if (mlir::failed(unit)) {
    match.exact().recordFailure();
    return {};
  }
  // the factors with a circuit, in whole units; a first factor without one (a pattern's matrix such as unit_entry)
  // takes the qubits above them
  const auto childOf = [&](const Matrix &m) { return match.child(detail::Access::id(m)); };
  const bool restFirst = !childOf(factors.front());
  std::vector<select::SlotCounts> counts;
  std::optional<std::size_t> low;
  for (std::size_t k = restFirst ? 1 : 0; k < factors.size(); ++k) {
    const auto child = childOf(factors[k]);
    const auto units = child ? parts.units(*child) : std::nullopt;
    if (!units) {
      return {};
    }
    counts.push_back(select::SlotCounts{.rows = units->rows, .cols = units->columns});
    if (!lowest.empty() && same(factors[k], lowest.front())) {
      low = counts.size() - 1;
    }
  }
  if ((!lowest.empty() && !low) || !select::slotLayout(counts, low)) {
    return {};
  }
  const construct::declaration::RegisterSpan &whole = register_->front();
  const auto unitsAt = [&](unsigned from, unsigned to) {
    return construct::declaration::RegisterSpan{.side = whole.side,
                                                .start =
                                                    x.add(whole.start, x.mul(x.number(math::Rational(from)), *unit)),
                                                .width = x.mul(x.number(math::Rational(to - from)), *unit)};
  };
  const auto sizeOf = [&](const select::SlotCounts &c) { return side == Side::rows ? c.rows : c.cols; };
  // each factor's units: in the product, the last factor lowest; with `lowest`, it at 0 and the others above it in
  // their order (rows past the others' columns wrap into the units `lowest` leaves)
  std::vector<std::vector<construct::declaration::RegisterSpan>> places(counts.size());
  unsigned total = 0;
  for (const auto &c : counts) {
    total += sizeOf(c);
  }
  if (!low) {
    unsigned at = 0;
    for (std::size_t k = counts.size(); k-- > 0;) {
      places[k].push_back(unitsAt(at, at + sizeOf(counts[k])));
      at += sizeOf(counts[k]);
    }
  } else {
    unsigned columns = 0;
    for (const auto &c : counts) {
      columns += c.cols;
    }
    const unsigned lowColumns = counts[*low].cols;
    const unsigned lowRows = counts[*low].rows;
    places[*low].push_back(unitsAt(0, sizeOf(counts[*low])));
    unsigned u = 0; // the others' local unit, in their order with the last lowest
    for (std::size_t k = counts.size(); k-- > 0;) {
      if (k == *low) {
        continue;
      }
      for (unsigned a = 0; a < sizeOf(counts[k]); ++a, ++u) {
        const unsigned at = side == Side::columns      ? lowColumns + u
                            : u < columns - lowColumns ? lowColumns + u
                                                       : lowRows + (u - (columns - lowColumns));
        const construct::declaration::RegisterSpan next = unitsAt(at, at + 1);
        if (!places[k].empty() &&
            x.equals(x.add(places[k].back().start, places[k].back().width), next.start) == math::Truth::yes) {
          places[k].back().width = x.add(places[k].back().width, next.width);
          continue;
        }
        places[k].push_back(next);
      }
    }
  }
  std::vector<Qubits> out;
  if (restFirst) {
    const math::XId below = x.mul(x.number(math::Rational(total)), *unit);
    out.push_back(match.qubits({construct::declaration::RegisterSpan{
        .side = whole.side, .start = x.add(whole.start, below), .width = x.sub(whole.width, below)}}));
  }
  for (auto &spans : places) {
    out.push_back(match.qubits(std::move(spans)));
  }
  return out;
}

} // namespace marble::declaration
