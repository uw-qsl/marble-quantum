#include "Normalize/Declarations/Matching.h"

#include "Support/KeptWords.h"
#include "marble/Support/Check.h"
#include "marble/math/Sorting.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/Support/SaveAndRestore.h"

#include <map>
#include <optional>

namespace marble::normalize::declaration {
namespace {

struct SummandMatch {
  math::ExprId scale;
  TermId body;
  std::uint32_t position;
  std::size_t shared = 0;
  math::Integer copies{1};
};

struct ScaledOperand {
  math::ExprId scale;
  TermId body;
  // The words its fields take where it is kept (Support/KeptWords.h); a field added above is counted here.
  static constexpr std::uint64_t kWords = kKeptWords<decltype(scale)> + kKeptWords<decltype(body)>;
};

mlir::FailureOr<ScaledOperand> splitScale(Queries &queries, TermId term, bool flatten) {
  const auto &terms = queries.terms();
  Build build(queries);
  llvm::SmallVector<math::ExprId> scales;
  auto body = term;
  for (const auto *subject = &terms.at(body); subject->kind == Kind::scale; subject = &terms.at(body)) {
    scales.push_back(subject->formula);
    body = subject->operands.front();
    if (!flatten) {
      break;
    }
  }
  MARBLE_CHECK(coefficient, build.product(scales));
  return ScaledOperand{.scale = *coefficient, .body = body};
}

// The readings of a class's members in the class's order (AvailableMatrices::forEachInOrder): those of the arrivals
// that precede, the last first, then the others as they arrived.
template <class Reading> struct OrderedReadings {
  llvm::SmallVector<Reading, 0> preceding;
  llvm::SmallVector<Reading, 0> following;
  [[nodiscard]] auto inOrder() const { return llvm::concat<const Reading>(llvm::reverse(preceding), following); }
};

template <class Reading> struct SavedChoiceReadings {
  std::size_t next = 0;
  OrderedReadings<Reading> readings;
};

template <class Reading, class Read>
const OrderedReadings<Reading> *readArrivals(Scope &scope, const void *question,
                                             const std::shared_ptr<const AvailableMatrices> &choices, Read &&read) {
  // A feed identifies which class member snapshot and orientation supplied the
  // alternatives. Keep each completed reading with that feed.
  using ByFeed = std::map<std::shared_ptr<const AvailableMatrices>, SavedChoiceReadings<Reading>>;
  const auto *saved = llvm::any_cast<std::shared_ptr<ByFeed>>(
      scope.semanticReading(question, [] { return llvm::Any(std::make_shared<ByFeed>()); }));
  if (!saved) {
    return nullptr;
  }
  const auto [entry, made] = (**saved).try_emplace(choices);
  auto &readings = entry->second;
  // What is kept for the rest of the pass is paid for as storage (Queries::keepMemoEntry): the entry, then each
  // reading.
  std::uint64_t kept = made ? Queries::kMemoEntryWords : 0;
  const llvm::scope_exit pay([&] {
    if (kept != 0) {
      scope.queries.context().keep_storage(kept);
    }
  });
  while (readings.next != choices->arrivals.size()) {
    const auto arrival = choices->arrivals[readings.next];
    ++scope.operandsRead;
    const auto value = read(arrival.term);
    if (scope.failed) {
      return nullptr;
    }
    if (value) {
      (arrival.precedes ? readings.readings.preceding : readings.readings.following).push_back(*value);
      kept += kKeptWords<Reading>;
    }
    ++readings.next;
  }
  return &readings.readings;
}

const OrderedReadings<ScaledOperand> *readScales(Scope &scope, TermId term, bool flatten,
                                                 OrderedReadings<ScaledOperand> &singleton) {
  const auto choices = scope.matrixChoices ? scope.matrixChoices(term, scope.env) : nullptr;
  const auto read = [&](TermId candidate) { return scope.answer(splitScale(scope.queries, candidate, flatten)); };
  if (choices) {
    static constexpr char singleScale = 0;
    static constexpr char allScales = 0;
    return readArrivals<ScaledOperand>(scope, flatten ? &allScales : &singleScale, choices, read);
  }
  if (const auto readTerm = read(term)) {
    singleton.following.push_back(*readTerm);
  }
  return &singleton;
}

struct ProductChoice {
  TermId term;
  llvm::ArrayRef<TermId> operands;
  // The words its fields take where it is kept (Support/KeptWords.h); a field added above is counted here.
  static constexpr std::uint64_t kWords = kKeptWords<decltype(term)> + kKeptWords<decltype(operands)>;
};

const OrderedReadings<ProductChoice> *readProductsOf(Scope &scope, TermId term, Kind operation,
                                                     OrderedReadings<ProductChoice> &singleton) {
  const auto choices = scope.matrixChoices ? scope.matrixChoices(term, scope.env) : nullptr;
  const auto read = [&](TermId candidate) -> std::optional<ProductChoice> {
    const auto &written = scope.queries.terms().at(candidate);
    return written.kind == operation ? std::optional(ProductChoice{.term = candidate, .operands = written.operands})
                                     : std::nullopt;
  };
  if (choices) {
    static constexpr char products = 0;
    static constexpr char tensors = 0;
    return readArrivals<ProductChoice>(scope, operation == Kind::matmul ? &products : &tensors, choices, read);
  }
  if (const auto readTerm = read(term)) {
    singleton.following.push_back(*readTerm);
  }
  return &singleton;
}

struct ProductPattern {
  Kind kind;
  bool leading;
  bool first;
  ExpressionRef common;
};

mlir::FailureOr<MatrixGroup> groupOf(Build &build, const ExpressionRef &scale, const ExpressionRef &body,
                                     std::optional<ProductPattern> product, llvm::ArrayRef<SummandMatch> matches) {
  MatrixGroup group{.scale = scale, .body = body};
  if (!scale->separate) {
    group.scales.push_back({.value = matches.front().scale, .position = matches.front().position});
  }
  if (!body->separate) {
    group.bodies.push_back(matches.front().body);
    group.copies.push_back(std::nullopt);
  }
  if (product) {
    const auto &first = matches.front();
    const llvm::ArrayRef operands(build.terms().at(first.body).operands);
    const auto common = product->leading ? operands.take_front(first.shared) : operands.take_back(first.shared);
    group.common = product->common;
    if (product->first) {
      group.position = first.position;
    }
    llvm::append_range(group.shared, common);
  }
  for (const auto &match : matches) {
    if (scale->separate) {
      group.scales.push_back({.value = match.scale, .position = match.position});
    }
    if (body->separate) {
      auto remainder = match.body;
      if (product) {
        const llvm::ArrayRef operands(build.terms().at(match.body).operands);
        const auto rest = product->leading ? operands.drop_front(match.shared) : operands.drop_back(match.shared);
        MARBLE_CHECK(joined, build.joined(product->kind, rest));
        remainder = *joined;
      }
      group.bodies.push_back(remainder);
      std::optional<math::ExprId> copies;
      if (match.copies != math::Integer(1)) {
        MARBLE_CHECK(count, build.integer(match.copies));
        copies = *count;
      }
      group.copies.push_back(copies);
    }
  }
  return group;
}

std::uint64_t representative(const Scope &scope, TermId matrix) {
  if (scope.matrixClass) {
    if (const auto owner = scope.matrixClass(matrix, scope.env)) {
      return static_cast<std::uint64_t>(*owner) << 1U;
    }
  }
  return (static_cast<std::uint64_t>(matrix.value) << 1U) | 1U;
}

math::Integer groupSize(llvm::ArrayRef<SummandMatch> parts) {
  math::Integer size;
  for (const auto &part : parts) {
    size += part.copies;
  }
  return size;
}

struct GroupPattern {
  ExpressionRef scale;
  ExpressionRef body;
  std::optional<ProductPattern> product;
};

std::optional<GroupPattern> readGroupPattern(const ExpressionRef &aggregate) {
  if (aggregate->form != Form::eachMatrix || aggregate->matrixOperation != Kind::add) {
    return std::nullopt;
  }
  const auto &pattern = aggregate->operands.back();
  if (pattern->form != Form::scale || pattern->operands.front()->form != Form::formula) {
    return std::nullopt;
  }
  const auto &scale = pattern->operands.front();
  auto body = pattern->operands.back();
  std::optional<ProductPattern> product;
  if (body->form == Form::matrixJoin && body->operands.size() == 2) {
    auto first = body->operands.front();
    auto second = body->operands.back();
    const bool firstOnly = first->form == Form::first || second->form == Form::first;
    if (first->form == Form::first) {
      first = first->operands.front();
    }
    if (second->form == Form::first) {
      second = second->operands.front();
    }
    if (first->form != Form::matrix || second->form != Form::matrix || first->separate == second->separate) {
      return std::nullopt;
    }
    product = ProductPattern{.kind = body->matrixOperation,
                             .leading = !first->separate,
                             .first = firstOnly,
                             .common = first->separate ? second : first};
    body = first->separate ? first : second;
  } else if (body->form != Form::matrix || scale->separate == body->separate) {
    return std::nullopt;
  }
  return GroupPattern{.scale = scale, .body = std::move(body), .product = std::move(product)};
}

} // namespace

bool groupedSummandPattern(const Matrix &aggregate) {
  return readGroupPattern(FrameworkAccess::expression(aggregate)).has_value();
}

bool matchMatrixGroups(Scope &scope, const ExpressionRef &sum, llvm::function_ref<bool()> when) {
  const auto &term = scope.queries.terms().at(scope.term);
  if (term.kind != Kind::add || sum->operands.size() != 2) {
    return false;
  }
  const auto &each = sum->operands.front();
  const auto &others = sum->operands.back();
  if (each->form != Form::repeatedMatrix || others->form != Form::matrix) {
    return false;
  }
  const auto &aggregate = each->operands.front();
  const auto pattern = readGroupPattern(aggregate);
  if (!pattern) {
    return false;
  }
  const auto &[scale, body, product] = *pattern;

  std::map<std::uint64_t, llvm::SmallVector<SummandMatch>> groups;
  // A prefix or suffix is identified by extending the preceding one with one factor.
  // The matcher remembers each distinct sequence without copying its previous factors.
  llvm::DenseMap<std::pair<std::uint32_t, std::uint64_t>, std::uint32_t> prefixes;
  const auto append = [&](std::uint64_t key, const SummandMatch &part) {
    auto &members = groups[key];
    if (members.empty() || members.back().position != part.position) {
      members.push_back(part);
    }
  };
  llvm::SmallVector<CountedSummand> summands;
  if (product && scope.flattenedSum) {
    summands = scope.flattenedSum();
  } else {
    for (const auto operand : term.operands) {
      summands.push_back({.term = operand, .copies = math::Integer(1)});
    }
  }
  // The scan below matches each alternative's scale into the pattern's scale, one after another. What the last one
  // left there is no value of any group (it depends on the order of a class's members), so it is put back as it was
  // once the scan is done: a group's values are bound only while that group is read (GroupBindings).
  std::optional<llvm::SaveAndRestore<std::vector<FormulaPart>>> scanned(std::in_place, scale->formulas);
  for (const auto &[position, summand] : llvm::enumerate(summands)) {
    OrderedReadings<ScaledOperand> singleton;
    const auto *choices = readScales(scope, summand.term, scale->separate, singleton);
    if (!choices || scope.failed) {
      return false;
    }
    llvm::SmallDenseSet<std::pair<std::uint64_t, std::uint32_t>, 4> readProducts;
    for (const auto &candidate : choices->inOrder()) {
      scale->formulas.clear();
      if (!matchFormula(scope, candidate.scale, Formula(scale))) {
        if (scope.failed) {
          return false;
        }
        continue;
      }
      const SummandMatch found{
          .scale = candidate.scale, .body = candidate.body, .position = static_cast<std::uint32_t>(position)};
      if (!product) {
        const auto key = scale->separate ? representative(scope, found.body) : found.scale.value();
        if (!scale->separate || key != representative(scope, scope.term))
          append(key, found);
        continue;
      }
      // The same coefficient and body class give the same ordered readings.
      // This also covers an unscaled summand, whose candidate is its body.
      if (!readProducts.insert({representative(scope, found.body), found.scale.value()}).second) {
        continue;
      }
      OrderedReadings<ProductChoice> singleBody;
      const auto *bodies = readProductsOf(scope, found.body, product->kind, singleBody);
      if (!bodies || scope.failed) {
        return false;
      }
      for (const auto &choice : bodies->inOrder()) {
        const auto count = choice.operands.size();
        std::uint32_t key = 0;
        for (std::size_t shared = 1; shared < count; ++shared) {
          const auto operand = choice.operands[product->leading ? shared - 1 : count - shared];
          const auto factor = representative(scope, operand);
          key = prefixes.try_emplace({key, factor}, static_cast<std::uint32_t>(prefixes.size() + 1)).first->second;
          append(key, {.scale = found.scale,
                       .body = choice.term,
                       .position = found.position,
                       .shared = shared,
                       .copies = summand.copies});
          if (product->first) {
            break;
          }
        }
      }
    }
  }
  scanned.reset();
  struct RankedGroup {
    const llvm::SmallVector<SummandMatch> *parts;
    math::Integer size;
    std::uint64_t key;
  };
  llvm::SmallVector<RankedGroup> byCount;
  for (auto &[key, parts] : groups) {
    auto size = groupSize(parts);
    if (size >= math::Integer(2)) {
      byCount.push_back({.parts = &parts, .size = std::move(size), .key = key});
    }
  }
  marble::sort(byCount, [](const auto &left, const auto &right) {
    if (left.size != right.size) {
      return left.size > right.size;
    }
    if (left.parts->front().shared != right.parts->front().shared) {
      return left.parts->front().shared > right.parts->front().shared;
    }
    return left.key < right.key;
  });
  scope.attach(sum);
  scope.attach(scale);
  scope.attach(body);
  scope.attach(others);
  others->grouping = Form::matrixSum;
  others->matrixOperation = Kind::add;
  others->matchedMatrixType = scope.entry().type;
  if (product) {
    scope.attach(product->common);
    product->common->grouping = Form::matrixJoin;
    product->common->matrixOperation = product->kind;
  }

  Build build(scope.queries);
  const auto groupIfAllowed = [&](llvm::ArrayRef<SummandMatch> available) -> std::optional<MatrixGroup> {
    auto candidate = scope.answer(groupOf(build, scale, body, product, available));
    if (!candidate)
      return std::nullopt;
    const GroupBindings bind(*candidate);
    const llvm::SaveAndRestore currentValue(scope.conditionMatrix, body);
    if (!llvm::all_of(body->conditions, [](const FormulaCondition &test) { return test; }))
      return std::nullopt;
    return candidate;
  };
  llvm::SmallVector<TermId> writtenSummands;
  const auto save = [&](llvm::SmallVector<MatrixGroup, 1> selected, llvm::ArrayRef<bool> included) {
    if (selected.empty())
      return true;
    MatrixGroupReading reading{.groups = std::move(selected)};
    if (writtenSummands.empty()) {
      for (const auto &summand : summands) {
        auto part = summand.term;
        if (summand.copies != math::Integer(1)) {
          const auto count = scope.answer(build.integer(summand.copies));
          if (!count)
            return false;
          const auto scaled = scope.answer(build.scale(*count, part));
          if (!scaled)
            return false;
          part = *scaled;
        }
        writtenSummands.push_back(part);
      }
    }
    for (const auto &[position, part] : llvm::enumerate(writtenSummands)) {
      if (!included[position]) {
        reading.remainder.push_back(part);
        if (product && product->first)
          reading.remainderPositions.push_back(position);
      }
    }
    const llvm::SaveAndRestore remainder(others->matrices, reading.remainder);
    const llvm::SaveAndRestore positions(others->matrixPositions, reading.remainderPositions);
    // A reading is judged by its own values: when() is asked with each of its groups bound in turn, as the right side
    // is written, and holds for the reading where it holds for every group.
    const bool holds = llvm::all_of(reading.groups, [&](const MatrixGroup &group) {
      const GroupBindings bind(group);
      return when() && !scope.failed;
    });
    if (holds)
      scope.groupReadings.push_back(std::move(reading));
    return !scope.failed;
  };

  // Prefixes of one product give nested groups. Two distinct readings of one
  // summand can instead put it in unrelated groups. Publish each grouping in
  // that case so a later reading cannot hide a grouping seen earlier.
  llvm::DenseMap<std::uint32_t, TermId> matchedBodies;
  bool hasOverlappingReadings = false;
  if (product) {
    for (const auto &group : byCount) {
      for (const auto &part : *group.parts) {
        const auto [prior, inserted] = matchedBodies.try_emplace(part.position, part.body);
        hasOverlappingReadings |= !inserted && prior->second != part.body;
      }
    }
  }
  llvm::SmallVector<bool> used(summands.size());
  llvm::SmallVector<MatrixGroup, 1> selected;
  for (const auto &group : byCount) {
    llvm::SmallVector<SummandMatch> available;
    for (const auto &part : *group.parts)
      if (!used[part.position])
        available.push_back(part);
    if (groupSize(available) < math::Integer(2) || (product && available.size() != group.parts->size()))
      continue;
    auto candidate = groupIfAllowed(available);
    if (!candidate) {
      if (scope.failed)
        return false;
      continue;
    }
    for (const auto &part : available)
      used[part.position] = true;
    selected.push_back(std::move(*candidate));
  }
  if (!save(std::move(selected), used))
    return false;
  if (hasOverlappingReadings) {
    llvm::SmallVector<bool> included(summands.size());
    for (const auto &group : byCount) {
      auto candidate = groupIfAllowed(*group.parts);
      if (!candidate) {
        if (scope.failed)
          return false;
        continue;
      }
      for (const auto &part : *group.parts)
        included[part.position] = true;
      llvm::SmallVector<MatrixGroup, 1> alternative;
      alternative.push_back(std::move(*candidate));
      if (!save(std::move(alternative), included))
        return false;
      for (const auto &part : *group.parts)
        included[part.position] = false;
    }
  }
  scope.groupRemainder = others;
  return !scope.groupReadings.empty();
}

GroupBindings::GroupBindings(const MatrixGroup &group)
    : scale_(group.scale), body_(group.body), common_(group.common), previousScales_(std::move(scale_->formulas)),
      previousBodies_(std::move(body_->matrices)) {
  scale_->formulas.assign(group.scales.begin(), group.scales.end());
  scale_->firstFormula = 0;
  body_->matrices.assign(group.bodies.begin(), group.bodies.end());
  if (common_) {
    previousCommon_ = std::move(common_->matrices);
    common_->matrices.assign(group.shared.begin(), group.shared.end());
  }
}

GroupBindings::~GroupBindings() {
  scale_->formulas = std::move(previousScales_);
  body_->matrices = std::move(previousBodies_);
  if (common_) {
    common_->matrices = std::move(previousCommon_);
  }
}

} // namespace marble::normalize::declaration
