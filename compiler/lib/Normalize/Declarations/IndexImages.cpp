#include "Normalize/Declarations/IndexImages.h"

#include "Normalize/Declarations/Matching.h"
#include "Normalize/RuleBuilds.h"
#include "Normalize/RuleReads.h"
#include "marble/Support/Check.h"
#include "llvm/ADT/DenseSet.h"
#include <algorithm>
#ifndef NDEBUG
#include "Normalize/Terms.h"
#include "llvm/Support/Debug.h"
#endif

namespace marble::normalize::declaration {
namespace {

const std::string &nameOf(const normalize::Term &term, Axis side) { return side == row ? term.row : term.col; }

math::Reading readingOf(Axis side) { return side == row ? math::Reading::row_only : math::Reading::column_only; }

std::size_t axisCount(const Formula &entry, Axis side) {
  const auto *scope = scopeOf(FrameworkAccess::expression(entry));
  if (!scope) {
    return 0;
  }
  const auto type = scope->queries.terms().at(scope->term).type;
  return (side == row ? type.getRows() : type.getCols()).getSizes().size();
}

// The values of `images`, each once: their canonical forms, the key of the value order the images come in (so one
// value written two ways is two neighbours) and of their equality. Nothing where one cannot be read.
std::optional<llvm::SmallVector<math::PolyId>> valuesOf(llvm::ArrayRef<IndexImage> images) {
  llvm::SmallVector<math::PolyId> values;
  for (const auto &image : images) {
    auto *scope = scopeOf(FrameworkAccess::expression(image.value()));
    const auto value = scope ? valueOf(*scope, image.value()) : std::nullopt;
    if (!value) {
      return std::nullopt;
    }
    const auto &term = scope->queries.terms().at(scope->term);
    const auto canonical = scope->answer(scope->queries.canonicalIn(term, scope->env, *value));
    if (!canonical) {
      return std::nullopt;
    }
    if (values.empty() || values.back() != *canonical) {
      values.push_back(*canonical);
    }
  }
  return values;
}

} // namespace

std::vector<IndexImage> IndexImages::read() const {
  const auto entry = entry_.formula();
  const auto side = side_;
  const auto written = parts_as_read(entry);
  auto *scope = scopeOf(FrameworkAccess::expression(written));
  const auto value = scope ? valueOf(*scope, written) : std::nullopt;
  if (!value) {
    return {};
  }
  auto &queries = scope->queries;
  const auto &term = queries.terms().at(scope->term);
  if (*value != term.formula && side == row && is_diagonal(entry_formula())) {
    auto diagonal = readDiagonalImages(entry_formula(), entry);
    if (!diagonal) {
      return {};
    }
    auto &[body, images] = *diagonal;
    for (auto &image : images) {
      image.source_ = body;
    }
    return {std::make_move_iterator(images.begin()), std::make_move_iterator(images.end())};
  }
  static const char rowQuestion = 0;
  static const char columnQuestion = 0;
  const auto read = [&]() -> mlir::FailureOr<llvm::Any> {
    MARBLE_CHECK(parts, indexParts(queries, term, scope->env, *value, readingOf(side)));
#ifndef NDEBUG
    if (llvm::DebugFlag && llvm::isCurrentDebugType("marble-overlaps") && scope->inspect &&
        llvm::any_of(*parts, [](const IndexPart &part) {
          return !part.bare && part.found.hasRange() && part.found.exprs.empty();
        })) {
      const auto map = scope->answer(queries.isMap(term, scope->env));
      const auto diagonal = scope->answer(queries.isDiagonal(term, scope->env));
      if (map && diagonal) {
        llvm::dbgs() << "wait: " << scope->workReason << " | K" << (*map ? "P" : "") << (*diagonal ? "D" : "") << " | "
                     << text(queries.terms(), scope->term) << "\n";
      }
    }
#endif
    return llvm::Any(*std::move(parts));
  };
  const auto *parts = llvm::any_cast<std::vector<IndexPart>>(
      scope->semanticReading(side == row ? &rowQuestion : &columnQuestion, read, value));
  if (!parts || parts->empty()) {
    return {};
  }

  if (std::ranges::all_of(*parts, &IndexPart::bare) ||
      llvm::any_of(*parts, [](const IndexPart &part) { return part.found.exprs.empty(); })) {
    return {};
  }
  std::vector<IndexImage> images;
  images.reserve(parts->size());
  for (const auto &part : *parts) {
    images.push_back(IndexImage(readFormula(*scope, part.expr), part.found));
  }
  return images;
}

std::optional<IndexImage> index_image(const Formula &formula) {
  auto *scope = scopeOf(FrameworkAccess::expression(formula));
  const auto value = scope ? valueOf(*scope, formula) : std::nullopt;
  if (!value) {
    return std::nullopt;
  }
  const auto &term = scope->queries.terms().at(scope->term);
  auto found = scope->answer(extent(scope->queries, term, scope->env, *value));
  if (!found || found->exprs.empty()) {
    return std::nullopt;
  }
  return IndexImage(formula, *std::move(found));
}

llvm::SmallVector<std::uint32_t> IndexImage::inverse_axes(Axis side) const {
  auto *scope = scopeOf(FrameworkAccess::expression(value_));
  const auto value = scope ? valueOf(*scope, value_) : std::nullopt;
  if (!value) {
    return {};
  }
  Build build(scope->queries);
  const auto &term = build.terms().at(scope->term);
  const auto axes = scope->answer(invertedAxes(build, term, scope->env, *value, found_, nameOf(term, side)));
  return axes ? llvm::SmallVector<std::uint32_t>(axes->begin(), axes->end()) : llvm::SmallVector<std::uint32_t>{};
}

bool is_linear(const Formula &formula, Axis side) {
  auto *scope = scopeOf(FrameworkAccess::expression(formula));
  const auto value = scope ? valueOf(*scope, formula) : std::nullopt;
  if (!value) {
    return false;
  }
  const auto &term = scope->queries.terms().at(scope->term);
  return scope->answer(bare(scope->queries, term, scope->env, *value, nameOf(term, side))).value_or(false);
}

Formula parts_as_read(const Formula &formula) {
  auto *scope = scopeOf(FrameworkAccess::expression(formula));
  const auto value = scope ? valueOf(*scope, formula) : std::nullopt;
  if (!value) {
    return {};
  }
  const auto read = scope->formulaReading(parts_as_read, *value, [&]() -> mlir::FailureOr<std::optional<math::ExprId>> {
    auto term = scope->queries.terms().at(scope->term);
    term.formula = *value;
    return partsAsRead(scope->queries, term, scope->env);
  });
  return read ? readFormula(*scope, *read) : Formula{};
}

llvm::SmallVector<Formula> largest_subformulas_of(const Formula &formula, Axis side) {
  auto *scope = scopeOf(FrameworkAccess::expression(formula));
  const auto value = scope ? valueOf(*scope, formula) : std::nullopt;
  if (!value) {
    return {};
  }
  const auto &term = scope->queries.terms().at(scope->term);
  const auto parts = scope->answer(maximalInValueOrder(scope->queries, term, scope->env, *value, readingOf(side)));
  llvm::SmallVector<Formula> result;
  if (parts) {
    for (const auto part : *parts) {
      result.push_back(readFormula(*scope, part));
    }
  }
  return result;
}

llvm::SmallVector<Formula> largest_subformulas_of_operands(const Formula &formula, Axis side) {
  auto *scope = scopeOf(FrameworkAccess::expression(formula));
  const auto value = scope ? valueOf(*scope, formula) : std::nullopt;
  if (!value) {
    return {};
  }
  const auto &term = scope->queries.terms().at(scope->term);
  const auto operands = math::node(scope->queries.formulas(), *value).args; // a copy: the readings below make formulas
  std::vector<math::ExprId> parts;
  llvm::DenseSet<std::uint32_t> seen;
  for (const auto operand : operands) {
    const auto inside = scope->answer(maximal(scope->queries, term, scope->env, operand, readingOf(side)));
    if (!inside) {
      return {};
    }
    for (const auto part : *inside) {
      if (seen.insert(part.value()).second) {
        parts.push_back(part);
      }
    }
  }
  const auto ordered = scope->answer(inValueOrder(scope->queries, term, scope->env, std::move(parts)));
  llvm::SmallVector<Formula> result;
  if (ordered) {
    for (const auto part : *ordered) {
      result.push_back(readFormula(*scope, part));
    }
  }
  return result;
}

Formula read_as(const Formula &formula) {
  auto *scope = scopeOf(FrameworkAccess::expression(formula));
  const auto value = scope ? valueOf(*scope, formula) : std::nullopt;
  if (!value) {
    return {};
  }
  const auto &term = scope->queries.terms().at(scope->term);
  const auto read = scope->answer(scope->queries.asRead(term, scope->env, *value));
  return read ? readFormula(*scope, *read) : Formula{};
}

Formula substitute(const Formula &formula, Coordinate from, Coordinate to) {
  return Formula(std::make_shared<Expression>(Expression{
      .form = Form::formulaSubstitution,
      .operands = {FrameworkAccess::expression(formula), FrameworkAccess::expression(static_cast<Formula>(to))},
      .replacedAxes = {from}}));
}

bool matches(const Formula &factor, Axis side, std::size_t component, const Formula &image) {
  auto *scope = scopeOf(FrameworkAccess::expression(factor));
  const auto factorValue = scope ? valueOf(*scope, factor) : std::nullopt;
  const auto imageValue = scope ? valueOf(*scope, image) : std::nullopt;
  if (!factorValue || !imageValue) {
    return false;
  }
  const auto &term = scope->queries.terms().at(scope->term);
  const auto pin = scope->queries.pinOn(*factorValue, nameOf(term, side), axisCount(factor, side));
  return pin && !pin->slot.whole && pin->slot.axis == component && pin->image == *imageValue;
}

bool reads_only(const Formula &entry, Axis side, llvm::ArrayRef<IndexImage> images) {
  auto *scope = scopeOf(FrameworkAccess::expression(entry));
  const auto value = scope ? valueOf(*scope, entry) : std::nullopt;
  if (!value) {
    return false;
  }
  auto term = scope->queries.terms().at(scope->term);
  term.formula = *value;
  llvm::SmallVector<math::ExprId> expressions;
  for (const auto &image : images) {
    if (const auto part = valueOf(*scope, image.value())) {
      expressions.push_back(*part);
    }
  }
  const auto every =
      scope->answer(partsAreEveryRead(scope->queries, term, scope->env, expressions, nameOf(term, side)));
  return every && ruleConditionHolds(scope->workReason, *every);
}

Matrix index_map(const Formula &entry, Axis side, llvm::ArrayRef<IndexImage> images) {
  if (images.empty()) {
    return {};
  }
  auto *scope = scopeOf(FrameworkAccess::expression(entry));
  const auto &source = images.front().source_.value_or(entry);
  const auto value = scope ? valueOf(*scope, source) : std::nullopt;
  if (!value) {
    return {};
  }
  Build build(scope->queries);
  const auto &term = build.terms().at(scope->term);
  const Terms::At at(build.terms(), build.terms().origin(scope->term));
  const auto subject = scope->answer(build.comp(term.type, term.row, term.col, *value));
  if (!subject) {
    return {};
  }
  Redex match{.term = *subject, .positions = {side == row ? 0U : 1U}};
  for (const auto &image : images) {
    if (const auto part = valueOf(*scope, image.value())) {
      match.formulas.push_back(*part);
      match.found.push_back(image.found_);
    }
  }
  const auto result = scope->answer(buildIndexMap(build, match, scope->env));
  return result ? readMatrix(*scope, *result) : Matrix{};
}

Matrix index_map(const Formula &entry, Axis side, const IndexImages &images) {
  return index_map(entry, side, images.read());
}

std::optional<llvm::SmallVector<std::uint32_t>> IndexImages::inverse_axes(Axis side) const {
  llvm::SmallVector<std::uint32_t> result;
  for (const auto &image : read()) {
    const bool affine = is_linear(image.value(), side);
    const auto axes = image.inverse_axes(side);
    if (axes.empty()) {
      if (!affine) {
        return std::nullopt;
      }
    } else {
      result.push_back(axes.front());
    }
  }
  return result;
}

// The image k of the extraction is paired with the k-th axis of the other side (buildIndexMap pins them so), and the
// rest of the product holds the entry with each image replaced by its register plus the start of its range: it is the
// identity only when each image rises, starts at 0 and is as long as its axis. Each is decided on its own; one that
// is not so decides the answer, one that cannot be read leaves it unknown.
ConditionAnswer IndexImages::fillTheOtherSide() const {
  const std::string_view undecided = "an image of the extraction, its start or its extent cannot be read";
  const auto entry = entry_.formula();
  auto *scope = scopeOf(FrameworkAccess::expression(entry));
  const auto images = read();
  if (!scope || images.empty()) {
    return ConditionAnswer(undecided);
  }
  auto &queries = scope->queries;
  const auto &term = queries.terms().at(scope->term);
  const auto sizes = (side_ == row ? term.type.getCols() : term.type.getRows()).getSizes();
  if (images.size() != sizes.size()) {
    return false;
  }
  bool known = true;
  for (std::size_t j = 0; j < images.size(); ++j) {
    const auto value = valueOf(*scope, images[j].value());
    const auto down =
        value ? scope->answer(decreasing(queries, term, scope->env, *value, nameOf(term, side_))) : std::nullopt;
    if (down.value_or(false)) {
      return false;
    }
    const Found &found = images[j].found_;
    std::optional<math::Rational> start;
    if (found.productRange != nullptr) {
      const auto end = scope->answer(queries.answered(math::constant_value(queries.context(), found.productRange->lo)));
      start = end ? *end : std::nullopt;
    } else if (found.range) {
      start = queries.context().constant_value(found.range->lo);
    }
    const auto equal = found.exprs.empty() ? std::nullopt : scope->equal(found.exprs.front(), sizes[j]);
    if ((start && *start != math::Rational(0)) || (equal && !*equal)) {
      return false;
    }
    known = known && down && start && equal;
  }
  return known ? ConditionAnswer(true) : ConditionAnswer(undecided);
}

bool distinct(const std::optional<llvm::SmallVector<std::uint32_t>> &values) {
  llvm::SmallDenseSet<std::uint32_t, 4> seen;
  return values && llvm::all_of(*values, [&](auto value) { return seen.insert(value).second; });
}

std::vector<IndexImage> IndexImages::factorImages() const {
  const auto entry = entry_.formula();
  const auto side = side_;
  if (!is_bracket(entry)) {
    return read();
  }
  std::vector<IndexImage> result;
  if (reads(entry, side) && !reads(entry, side == row ? column : row)) {
    for (const auto &part : largest_subformulas_of(parts_as_read(entry), side)) {
      if (!is_linear(part, side)) {
        auto image = index_image(part);
        if (image && !image->inverse_axes(side).empty()) {
          result.push_back(*std::move(image));
        }
      }
    }
  }
  return result;
}

FormulaCondition operator==(IndexImages left, IndexImages right) {
  return FormulaCondition([left = std::move(left), right = std::move(right)] {
    const auto first = valuesOf(left.factorImages());
    const auto second = valuesOf(right.factorImages());
    return first && second && *first == *second;
  });
}

bool largest_subformulas_of(Formula body, Axis side,
                            llvm::function_ref<bool(const Formula &, const IndexImage &)> select) {
  auto *scope = scopeOf(FrameworkAccess::expression(body));
  if (!scope) {
    return false;
  }
  auto candidates = largest_subformulas_of(body, side);
  llvm::DenseSet<std::uint32_t> seen;
  for (std::size_t next = 0; next < candidates.size() && !scope->failed; ++next) {
    const Formula candidate = candidates[next];
    if (is_linear(candidate, side)) {
      continue;
    }
    const auto value = valueOf(*scope, candidate);
    if (!value || !seen.insert(value->value()).second) {
      continue;
    }
    if (const auto image = index_image(candidate); image && select(body, *image)) {
      return true;
    }
    for (const auto &part : largest_subformulas_of_operands(candidate, side)) {
      const auto read = read_as(part);
      candidates.push_back(read);
      if (!same_as_written(part, read)) {
        const auto rewritten = substitute(body, {{.from = part, .to = read}});
        if (!rewritten) {
          return false;
        }
        body = *rewritten;
      }
    }
  }
  return false;
}

} // namespace marble::normalize::declaration
