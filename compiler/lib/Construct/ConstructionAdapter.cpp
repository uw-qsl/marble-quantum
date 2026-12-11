#include "Construct/ConstructionAdapter.h"

#include <format>

#include "Construct/CircuitPlacement.h"
#include "Construct/CircuitTermEquality.h"
#include "Construct/Registers.h"
#include "Construct/StepSymbolic.h"
#include "Select/Combinators.h"
#include "marble/Support/Check.h"
#include "marble/math/GuardSupport.h"
#include "marble/math/TraversalFrame.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/Support/SaveAndRestore.h"

namespace marble::construct::declaration {
namespace {

struct ConstructionSubject {
  normalize::TermId body;
  std::optional<math::ExprId> factor;
};

mlir::FailureOr<std::optional<ConstructionSubject>> splitClosedFactor(MatchContext &match, const normalize::Term &term,
                                                                      const normalize::Env &env) {
  if (term.kind != normalize::Kind::comp) {
    return std::optional<ConstructionSubject>{};
  }
  MARBLE_CHECK(parts, match.queries.factors(term, env, term.formula));
  llvm::SmallVector<math::ExprId> closed;
  llvm::SmallVector<math::ExprId> body;
  auto &formulas = match.queries.formulas();
  for (const auto part : *parts) {
    (math::reads_free(formulas, part) || math::free_bound(formulas, part) != 0 ? body : closed).push_back(part);
  }
  if (closed.empty()) {
    return std::optional<ConstructionSubject>{};
  }
  MARBLE_CHECK(factor, match.build.product(closed));
  if (math::is_one(formulas, *factor)) {
    return std::optional<ConstructionSubject>{};
  }
  MARBLE_CHECK(entry, match.build.product(body));
  normalize::Term subject = term;
  subject.formula = *entry;
  MARBLE_CHECK(id, match.build.terms().make(std::move(subject)));
  const std::optional<math::ExprId> outsideScale =
      math::is_exact_one(formulas, *factor) ? std::nullopt : static_cast<const std::optional<math::ExprId> &>(factor);
  return std::optional(ConstructionSubject{.body = *id, .factor = outsideScale});
}

// A subnormalization that reads a bound found by lowering is found by the list (steps::findsFoundBounds): else alpha
// stays open at every size and selection orders without it (many-body 31: the momentum basis's eigenvalue sum was
// read and not noted). The header's fault, reported as the compiler's.
mlir::LogicalResult checkFoundBound(const MatchContext &match, std::string_view name, const steps::StepList &list,
                                    math::XId alpha) {
  if (match.exact.reads_found(alpha) && !steps::findsFoundBounds(list))
    return match.reportInternalError(name, "The subnormalization reads a bound found by lowering that no step finds: "
                                           "the form that reads the found value notes it");
  return mlir::success();
}

} // namespace

struct ConstructionHost::Data final : LeafData {
  explicit Data(Circuit::Plan placed) : plan(std::move(placed)) {}
  explicit Data(RegisterCircuit placed) : plan(std::move(placed)) {}
  const std::variant<Circuit::Plan, RegisterCircuit> plan;
};

mlir::FailureOr<MatchCandidates> ConstructionHost::matchCandidates(MatchContext &match, const normalize::Term &term,
                                                                   const normalize::Env &env) const {
  if (selectedPart_)
    return MatchCandidates::notApplicable();
  if (buildRegisterMembers_)
    return matchRegisters(match, term, env);
  MARBLE_CHECK(original, match.build.terms().make(term));
  std::optional<select::NotFinished> unfinished;
  bool mayRecoverScale = true;
  MARBLE_CHECK(whole, matchBothDirections(match, *original, env, std::nullopt, unfinished, mayRecoverScale));
  std::vector<Leaf> candidates;
  if (*whole) {
    candidates.push_back(std::move(**whole));
  }
  if (mayRecoverScale && !match.matchingLoaderChild) {
    MARBLE_CHECK(subject, splitClosedFactor(match, term, env));
    if (*subject) {
      MARBLE_CHECK(extracted,
                   matchBothDirections(match, (**subject).body, env, (**subject).factor, unfinished, mayRecoverScale));
      if (*extracted) {
        candidates.push_back(std::move(**extracted));
      }
    }
  }
  if (candidates.empty())
    return unfinished ? MatchCandidates::notFinished(std::move(*unfinished)) : MatchCandidates::notApplicable();
  if (unfinished && match.searchOutcome)
    match.searchOutcome->include(*unfinished);
  return MatchCandidates::finished(std::move(candidates));
}

mlir::LogicalResult
ConstructionHost::readPattern(MatchContext &match, normalize::TermId subject,
                              llvm::function_ref<void(const normalize::declaration::Matrix &)> visit) const {
  if (!buildMembers_)
    return mlir::success();

  Scope scope{.queries = match.queries, .term = subject, .workReason = name()};
  const llvm::SaveAndRestore active(FrameworkAccess::currentScope(), &scope);
  marble::declaration::detail::Arena terms;
  const marble::declaration::detail::DeclarationBuild building(terms);
  normalize::declaration::DeclarationReading reading(scope, terms, match, match.exact);
  const auto read = buildMembers_([&](const Members &members) -> OneMatch {
    const auto pattern = members.lhs();
    if (const auto &issue = terms.issue())
      return match.reportInternalError(printedName_, issue->message, issue->source);
    const Matrix matrix = reading.pattern(marble::declaration::detail::Access::id(pattern));
    if (scope.failed)
      return mlir::failure();
    visit(matrix);
    return std::optional<Leaf>{};
  });
  return mlir::success(mlir::succeeded(read));
}

marble::declaration::ExactNumber RegisterMatch::exact_number(math::XId value) {
  const auto number = marble::declaration::detail::make<marble::declaration::Formula>(
      marble::declaration::detail::Operation::exactNumber, {}, std::source_location::current());
  exactNumbers_.try_emplace(marble::declaration::detail::Access::id(number).position, value);
  return marble::declaration::detail::RegisterTermAccess::number(number);
}

marble::declaration::PlacedCircuit RegisterMatch::placed_registers(RegisterCircuitChoices choices) {
  const auto circuit = marble::declaration::detail::make<marble::declaration::Circuit>(
      marble::declaration::detail::Operation::placedRegisters, {}, std::source_location::current());
  placedCircuits_.try_emplace(marble::declaration::detail::Access::id(circuit).position, std::move(choices));
  return marble::declaration::detail::RegisterTermAccess::placed(circuit);
}

marble::declaration::Index RegisterMatch::exact_index(math::XId value) {
  const auto index = marble::declaration::detail::make<marble::declaration::Index>(
      marble::declaration::detail::Operation::exactNumber, {}, std::source_location::current());
  exactNumbers_.try_emplace(marble::declaration::detail::Access::id(index).position, value);
  return index;
}

// qubits_holding(family_index(...)).
marble::declaration::Index RegisterMatch::family_index(std::string_view family, unsigned component) {
  const auto index = marble::declaration::detail::make<marble::declaration::Index>(
      marble::declaration::detail::Operation::exactNumber, {}, std::source_location::current());
  familyIndices_.try_emplace(marble::declaration::detail::Access::id(index).position,
                             FamilyIndex{.family = std::string(family), .component = component});
  return index;
}

const RegisterMatch::FamilyIndex *RegisterMatch::family_index_of(marble::declaration::detail::NodeId index) const {
  if (!terms.find(index))
    return nullptr;
  const auto found = familyIndices_.find(index.position);
  return found != familyIndices_.end() ? &found->second : nullptr;
}

marble::declaration::Matrix RegisterMatch::found_matrix(std::vector<ChildCircuit> circuits) {
  const auto matrix = marble::declaration::detail::make<marble::declaration::Matrix>(
      marble::declaration::detail::Operation::exactNumber, {}, std::source_location::current());
  foundMatrices_.try_emplace(marble::declaration::detail::Access::id(matrix).position, std::move(circuits));
  return matrix;
}

const std::vector<ChildCircuit> *RegisterMatch::circuits_of(marble::declaration::detail::NodeId matrix) const {
  if (!terms.find(matrix))
    return nullptr;
  const auto found = foundMatrices_.find(matrix.position);
  return found != foundMatrices_.end() ? &found->second : nullptr;
}

marble::declaration::Matrix RegisterMatch::found_value(FoundValue value) {
  const auto matrix = marble::declaration::detail::make<marble::declaration::Matrix>(
      marble::declaration::detail::Operation::exactNumber, {}, std::source_location::current());
  foundValues_.try_emplace(marble::declaration::detail::Access::id(matrix).position, std::move(value));
  return matrix;
}

std::optional<math::XId> RegisterMatch::node_parts_subnormalization(marble::declaration::detail::NodeId matrix) const {
  std::vector<math::XId> factors;
  llvm::SmallVector<marble::declaration::detail::NodeId, 8> waiting{matrix};
  while (!waiting.empty()) {
    const auto term = waiting.pop_back_val();
    const auto *node = terms.find(term);
    if (node == nullptr)
      return std::nullopt;
    if (node->operation == marble::declaration::detail::Operation::multiply) {
      llvm::append_range(waiting, terms.operands(*node));
      continue;
    }
    const FoundValue *found = found_of(term);
    const auto *part = found ? found->as<steps::NodePart>() : nullptr;
    if (part == nullptr || part->index >= nodeParts.size() || !nodeParts[part->index])
      return std::nullopt;
    factors.push_back(*nodeParts[part->index]);
  }
  return context.exact.mul(factors);
}

const FoundValue *RegisterMatch::found_of(marble::declaration::detail::NodeId matrix) const {
  if (!terms.find(matrix))
    return nullptr;
  const auto found = foundValues_.find(matrix.position);
  return found != foundValues_.end() ? &found->second : nullptr;
}

void RegisterMatch::bind_binder(marble::declaration::detail::NodeId binder, math::XId variable) {
  if (terms.find(binder))
    exactNumbers_.insert_or_assign(binder.position, variable);
}

std::optional<math::XId> RegisterMatch::exact_value(marble::declaration::Formula formula) const {
  return exact_value(marble::declaration::detail::Access::id(formula));
}

std::optional<math::XId> RegisterMatch::exact_value(marble::declaration::detail::NodeId root) const {
  using namespace marble::declaration::detail;
  using Frame = TraversalFrame<NodeId, std::optional<math::XId>>;
  auto &exact = context.exact;
  llvm::SmallDenseMap<std::size_t, math::XId, 8> values;
  return Frame::run(root, [&](NodeId term) -> Frame {
    if (const auto found = values.find(term.position); found != values.end())
      co_return found->second;
    const auto *node = terms.find(term);
    if (!node)
      co_return std::nullopt;
    const auto operands = terms.operands(*node);
    if (const auto external = exactNumbers_.find(term.position); external != exactNumbers_.end())
      co_return external->second;
    const auto save = [&](math::XId value) {
      values.try_emplace(term.position, value);
      return value;
    };
    if (node->operation == Operation::integer) {
      const auto literal = math::Integer::from_natural(node->literal.magnitude);
      co_return save(exact.number(node->literal.negative ? math::Rational(-literal) : math::Rational(literal)));
    }
    if (node->operation == Operation::widthOfRange) {
      // The qubits that hold 0 .. the range's last value: the width of its end.
      const auto *range = terms.find(operands.front());
      if (!range || range->operation != Operation::interval)
        co_return std::nullopt;
      const auto end = co_await terms.operands(*range).back();
      if (!end)
        co_return std::nullopt;
      co_return save(exact.width(*end));
    }
    if (node->operation == Operation::size) { // a range's size, end - start
      const auto *range = terms.find(operands.front());
      if (!range || range->operation != Operation::interval)
        co_return std::nullopt;
      const auto ends = terms.operands(*range);
      const auto end = co_await ends.back();
      if (!end)
        co_return std::nullopt;
      if (ends.size() == 1)
        co_return save(*end);
      const auto start = co_await ends.front();
      if (!start)
        co_return std::nullopt;
      co_return save(exact.sub(*end, *start));
    }
    if (node->operation == Operation::piConstant)
      co_return save(exact.pi());
    if (node->operation == Operation::imaginaryUnit)
      co_return save(exact.imag());
    if (operands.empty())
      co_return std::nullopt;
    const auto first = co_await operands.front();
    if (!first)
      co_return std::nullopt;
    // exact_value(v) and as_index(v): v's value, already exact (folded as it is read)
    if (node->operation == Operation::exactValue && operands.size() == 1)
      co_return save(*first);
    if (node->operation == Operation::magnitude)
      co_return save(exact.abs(*first));
    if (node->operation == Operation::argument)
      co_return save(exact.arg(*first));
    if (node->operation == Operation::arccosine)
      co_return save(exact.acos(*first));
    if (node->operation == Operation::valueAt) {
      // The entry at an exact index; at an index that is no number here (a repeat's), no value.
      const auto index = exact.rational(*first);
      const auto entries = operands.drop_front();
      const auto position =
          index && index->is_integer() ? index->numerator().as_natural_at_most(entries.size()) : std::nullopt;
      if (!position || *position >= entries.size())
        co_return std::nullopt;
      const auto chosen = co_await entries[static_cast<std::size_t>(*position)];
      if (!chosen)
        co_return std::nullopt;
      co_return save(*chosen);
    }
    if (operands.size() != 2)
      co_return std::nullopt;
    const auto second = co_await operands.back();
    if (!second)
      co_return std::nullopt;
    if (node->operation == Operation::multiply)
      co_return save(exact.mul(*first, *second));
    if (node->operation == Operation::divide)
      co_return save(exact.quotient(*first, *second));
    if (node->operation == Operation::power)
      co_return save(exact.pow(*first, *second));
    if (node->operation == Operation::add)
      co_return save(exact.add(*first, *second));
    if (node->operation == Operation::subtract)
      co_return save(exact.sub(*first, *second));
    if (node->operation == Operation::modulo)
      co_return save(exact.mod(*first, *second));
    if (node->operation == Operation::fractionOfTurn) // 2 pi n / d, unreduced: its readers take n and d apart
      co_return save(
          exact.mul(exact.mul(exact.number(math::Rational(2)), exact.pi()), exact.quotient(*first, *second)));
    // CircuitWords.h maximum: the larger of two real values.
    if (node->operation == Operation::maximum)
      co_return save(exact.max(*first, *second));
    co_return std::nullopt;
  });
}

const RegisterCircuitChoices *RegisterMatch::choices(marble::declaration::Circuit term) const {
  const auto id = marble::declaration::detail::Access::id(term);
  if (!terms.find(id))
    return nullptr;
  const auto found = placedCircuits_.find(id.position);
  return found != placedCircuits_.end() ? &found->second : nullptr;
}

bool RegisterMatch::readPattern(marble::declaration::EntryPattern expected, std::source_location source) const {
  if (failed_)
    return false;
  if (!pattern || *pattern == expected)
    return true;
  marble::declaration::detail::DeclarationBuild::reportIssue("Read the register entry pattern declared by lhs()",
                                                             source);
  return false;
}

ConstructionHost::RegisterMatches ConstructionHost::matchRegisters(MatchContext &match, const normalize::Term &term,
                                                                   const normalize::Env &env) const {
  if (term.kind != normalize::Kind::comp)
    return MatchCandidates::notApplicable();
  return readRegisterEntry(match, term, env, buildRegisterMembers_);
}

ConstructionHost::RegisterMatches ConstructionHost::matchSelected(MatchContext &match, const normalize::Term &term,
                                                                  const normalize::Env &env,
                                                                  BuildSelectedMembers build) const {
  if (!selectedPart_ || buildRegisterMembers_)
    return match.reportInternalError(printedName_, "Derive from OfferedBySelection to accept a piece from selection");
  return readRegisterEntry(match, term, env, build);
}

ConstructionHost::RegisterMatches ConstructionHost::readRegisterEntry(MatchContext &match, const normalize::Term &term,
                                                                      const normalize::Env &env,
                                                                      BuildSelectedMembers build) const {
  marble::declaration::detail::Arena terms;
  const marble::declaration::detail::DeclarationBuild building(terms);
  RegisterMatch reading(match, term, env, terms);
  const llvm::SaveAndRestore active(RegisterMatch::active, &reading);
  return build(reading, [&](const RegisterMembers &members) { return readRegisters(reading, terms, members); });
}

ConstructionHost::RegisterMatches ConstructionHost::readRegisters(RegisterMatch &reading,
                                                                  const marble::declaration::detail::Arena &terms,
                                                                  const RegisterMembers &members) const {
  namespace typed = marble::declaration;
  const auto fault = [&](std::string_view member, std::string_view expected) -> RegisterMatches {
    return reading.context.reportInternalError(printedName_, std::format("{} must return {}", member, expected));
  };
  const auto checkTerms = [&] {
    if (const auto &issue = terms.issue())
      return reading.context.reportInternalError(printedName_, issue->message, issue->source);
    return mlir::success();
  };
  const auto condition = members.when();
  MARBLE_CHECK_OK(checkTerms());
  if (reading.failed_)
    return mlir::failure();
  const auto *guard = terms.find(typed::detail::Access::id(condition));
  if (!guard || guard->operation != typed::detail::Operation::truth)
    return fault("when()", "the checked answer of the exact entry reader");
  if (guard->literal.magnitude == 0)
    return MatchCandidates::notApplicable();

  if (reading.pattern && !reading.matchedEntryPattern_)
    return fault("when()", "an answer from a match of the register entry pattern declared by lhs()");
  const auto readAlpha = [&]() -> mlir::FailureOr<math::XId> {
    const auto value = reading.exact_value(members.subnormalization());
    MARBLE_CHECK_OK(checkTerms());
    if (!value)
      return reading.context.reportInternalError(
          printedName_, "subnormalization() must return an exact number from the matched entry");
    return *value;
  };
  // Selected plans establish the circuit's inventory before combining it with the bound.
  const bool priceFirst = selectedPart_ && !buildRegisterMembers_;
  math::XId alpha;
  if (!priceFirst) {
    MARBLE_CHECK(value, readAlpha());
    alpha = *value;
  }
  const auto circuit = members.circuit();
  MARBLE_CHECK_OK(checkTerms());
  if (reading.context.checkConstructionRepeatability && members.checkRepeatability) {
    // a development check, charged to no meter (circuit() again, its own placements beside the first's)
    const math::MeterScope check(reading.context.exact.context(), math::ScopeKind::check,
                                 reading.context.queries.checkSteps());
    const auto repeated = members.circuit();
    MARBLE_CHECK_OK(checkTerms());
    const auto *first = reading.choices(circuit);
    const auto *second = reading.choices(repeated);
    if (!check.refusal() && first && (!second || *first != *second))
      return reading.context.reportInternalError(printedName_, kRepeatableCircuitMessage);
  }
  const auto *choices = reading.choices(circuit);
  if (choices && members.sizes && members.sizes())
    return reading.context.reportInternalError(
        printedName_, "accept_at_sizes_where needs a circuit() written in the verbs (CircuitWords.h)");
  RegisterCircuitChoices fromSteps;
  if (!choices) {
    const bool repeat = reading.context.checkConstructionRepeatability && members.checkRepeatability;
    const auto read = readStepChoices(
        reading, circuit, printedName_, detail_,
        repeat ? llvm::function_ref<typed::Circuit()>(members.circuit) : llvm::function_ref<typed::Circuit()>(),
        [&] { return reading.exact_value(members.subnormalization()); },
        members.sizes ? members.sizes() : std::nullopt);
    MARBLE_CHECK_OK(checkTerms());
    if (mlir::failed(read))
      return mlir::failure();
    fromSteps = *read;
    // The header's own text of each circuit, where it states one (description(const Prepared &)).
    if (const auto texts = members.description ? members.description() : std::nullopt) {
      MARBLE_CHECK_OK(checkTerms());
      for (const auto &[position, choice] : llvm::enumerate(fromSteps))
        if (!texts->empty())
          choice.detail = (*texts)[std::min(position, texts->size() - 1)];
    }
    // The header's facts about its matrix, each claimed only where it folds to 1 over the domain (a sum where its
    // value is exact): not decided, not claimed.
    if (const auto facts = members.facts ? members.facts() : std::nullopt) {
      MARBLE_CHECK_OK(checkTerms());
      auto &exact = reading.context.exact;
      const auto holds = [&](const typed::Formula &fact) {
        const auto value = reading.exact_value(fact);
        return value && exact.is_zero(exact.sub(exact.number(math::Rational(1)), *value)) == math::Truth::yes;
      };
      const auto sum = [&](const std::vector<typed::Formula> &sums) -> std::optional<math::XId> {
        return sums.empty() ? std::nullopt : reading.exact_value(sums.front());
      };
      const bool sigma1 = holds(facts->largest_singular_value_is_subnormalization);
      const bool isometry = holds(facts->isometry);
      const bool coisometry = holds(facts->coisometry);
      const auto rowSum = sum(facts->row_sum);
      const auto colSum = sum(facts->column_sum);
      std::vector<Leaf::Bound> lower;
      if (const auto first = sum(facts->first_diagonal_entry_magnitude))
        lower.push_back(Leaf::Bound{.value = *first, .rule = "its entry at x = 0"});
      if (const auto last = sum(facts->last_diagonal_entry_magnitude))
        lower.push_back(Leaf::Bound{.value = *last, .rule = "its entry at x = 2^w − 1"});
      const auto top = sum(facts->largest_singular_value);
      for (auto &choice : fromSteps) {
        // sigma_1 is claimed of the header's subnormalization: a choice at one of its own claims it where the two are
        // the same expression (no decision is asked for it). A known sigma_1 is the subnormalization of the choice
        // that is at that expression, and a lower bound for the others.
        const math::XId own = choice.alpha.value_or(alpha);
        choice.sigma1 = choice.sigma1 || (sigma1 && own == alpha) || (top && own == *top);
        if (top && own != *top)
          choice.lower.push_back(Leaf::Bound{.value = *top, .rule = "its largest entry"});
        choice.lower.insert(choice.lower.end(), lower.begin(), lower.end());
        choice.isometry = choice.isometry || isometry;
        choice.coisometry = choice.coisometry || coisometry;
        if (rowSum)
          choice.rowSum = rowSum;
        if (colSum)
          choice.colSum = colSum;
      }
    }
    choices = &fromSteps;
  }

  std::vector<Leaf> candidates;
  std::vector<const RegisterCircuitChoice *> offered;
  candidates.reserve(choices->size());
  std::optional<select::NotFinished> unfinished;
  // A circuit whose block is the whole unitary on the coordinates (steps::unitaryBlock): the matrix is α times it, so
  // α is σ₁; and an isometry both ways where α is 1, decided below once α is final.
  std::vector<bool> unitaries;
  for (const auto &choice : *choices) {
    MARBLE_CHECK(leaf, placeRegisters(reading.context, alpha, choice, &unfinished));
    if (!*leaf)
      continue; // declined by its plan: not offered
    bool unitary = false;
    if (const auto *plan = choice.circuit.getIf<steps::StepPlan>()) {
      MARBLE_CHECK(whole, steps::unitaryBlock(plan->list, (*leaf)->inventory, reading.entry.type, reading.context.exact,
                                              reading.context.queries));
      unitary = *whole;
    }
    (*leaf)->unitaryCircuit = unitary && !(*leaf)->sigma1;
    (*leaf)->sigma1 = (*leaf)->sigma1 || unitary;
    unitaries.push_back(unitary);
    candidates.push_back(std::move(**leaf));
    offered.push_back(&choice);
  }
  if (candidates.empty() && unfinished)
    return MatchCandidates::notFinished(*std::move(unfinished));
  if (priceFirst) {
    MARBLE_CHECK(value, readAlpha());
    for (const auto &[choice, leaf] : llvm::zip_equal(offered, candidates))
      leaf.alpha = choice->alpha.value_or(*value);
  }
  const math::XId one = reading.context.exact.number(math::Rational(1));
  for (const auto &[unitary, leaf] : llvm::zip_equal(unitaries, candidates)) {
    if (unitary && reading.context.exact.equals(leaf.alpha, one) == math::Truth::yes) {
      leaf.isometry = true;
      leaf.coisometry = true;
    }
  }
  for (const auto &[choice, leaf] : llvm::zip_equal(offered, candidates))
    if (const auto *plan = choice->circuit.getIf<steps::StepPlan>())
      MARBLE_CHECK_OK(checkFoundBound(reading.context, printedName_, plan->list, leaf.alpha));
  return MatchCandidates::finished(std::move(candidates));
}

mlir::FailureOr<std::optional<Leaf>>
ConstructionHost::placeRegisters(MatchContext &match, math::XId alpha, const RegisterCircuitChoice &choice,
                                 std::optional<select::NotFinished> *unfinished) const {
  MARBLE_CHECK(price, choice.circuit.count(match));
  if (price->declined) {
    if (unfinished && price->unfinished && !*unfinished)
      *unfinished = std::move(price->unfinished);
    return std::optional<Leaf>{};
  }
  return std::optional<Leaf>(Leaf{.construction = this,
                                  .alpha = choice.alpha.value_or(alpha),
                                  .inventory = std::move(price->inventory),
                                  .data = std::make_shared<Data>(choice.circuit),
                                  .fallback = choice.fallback,
                                  .detail = choice.detail,
                                  .route = choice.route,
                                  .countClaim = std::move(price->claim),
                                  .sigma1 = choice.sigma1,
                                  .fixedStateFactors = choice.fixedStates,
                                  .isometry = choice.isometry,
                                  .coisometry = choice.coisometry,
                                  .rowSum = choice.rowSum,
                                  .colSum = choice.colSum,
                                  .lower = choice.lower,
                                  .state = choice.state,
                                  .provesFixedDiagonalNorm = choice.provesFixedDiagonalNorm});
}

const RegisterCircuit *ConstructionHost::registerCircuit(const Leaf &leaf) const {
  if (leaf.construction != this || !leaf.data)
    return nullptr;
  return std::get_if<RegisterCircuit>(&static_cast<const Data &>(*leaf.data).plan);
}

mlir::FailureOr<std::optional<Leaf>>
ConstructionHost::matchBothDirections(MatchContext &match, normalize::TermId body, const normalize::Env &env,
                                      std::optional<math::ExprId> factor,
                                      std::optional<select::NotFinished> &unfinished, bool &mayRecoverScale) const {
  bool symmetric = false;
  MARBLE_CHECK(direct, matchSubject(match, body, env, factor, unfinished, false, symmetric, body, mayRecoverScale));
  if (!*direct && !symmetric) {
    MARBLE_CHECK(transposed, match.build.terms().transpose(body));
    if (*transposed != body)
      return matchSubject(match, *transposed, env, factor, unfinished, true, symmetric, body, mayRecoverScale);
  }
  return direct;
}

mlir::FailureOr<std::optional<Leaf>>
ConstructionHost::matchSubject(MatchContext &match, normalize::TermId body, const normalize::Env &env,
                               std::optional<math::ExprId> factor, std::optional<select::NotFinished> &unfinished,
                               bool transpose, bool &symmetric, normalize::TermId represented,
                               bool &mayRecoverScale) const {
  std::optional<ConstructionMatch> capture;
  std::string_view undecided;
  Scope scope{.queries = match.queries,
              .term = body,
              .env = env,
              .workReason = name(),
              .undecidedConstructionReason = &undecided,
              .equivalentOperation = readEquivalentOperation};
  const llvm::SaveAndRestore active(FrameworkAccess::currentScope(), &scope);
  const llvm::SaveAndRestore registerReading(RegisterMatch::active, static_cast<RegisterMatch *>(nullptr));
  const llvm::scope_exit release([&] { (void)scope.releaseBindings(); });
  const auto recordDecline = [&](std::string_view member) {
    if (!undecided.empty() && !scope.failed) {
      const auto subject = std::string(member);
      const auto refusal = math::refuse_undecided("select.undecided-construction-declaration",
                                                  "undecided " + subject + ": " + std::string(undecided));
      auto stopped = select::NotFinished::fromRefusal(std::string(printedName_) + " " + subject, refusal.error());
      stopped.detail = refusal.error().message;
      if (!unfinished)
        unfinished = std::move(stopped);
      else if (match.searchOutcome)
        match.searchOutcome->include(stopped);
    }
    undecided = {};
  };

  namespace typed = marble::declaration;
  typed::detail::Arena terms;
  const typed::detail::DeclarationBuild building(terms);
  normalize::declaration::DeclarationReading reading(scope, terms, match, match.exact);
  return buildMembers_([&](const Members &members) -> OneMatch {
    const auto issue = [&] {
      if (const auto &problem = terms.issue())
        (void)reading.fault(problem->message, problem->source);
      return scope.failed;
    };
    const auto pattern = members.lhs();
    if (issue())
      return mlir::failure();
    const auto left = typed::detail::Access::id(pattern);
    mayRecoverScale = reading.node(reading.operands(left).front()).operation != typed::detail::Operation::asWritten;
    const Matrix matrix = reading.pattern(left);
    if (scope.failed)
      return mlir::failure();
    if (!undecided.empty()) {
      recordDecline("pattern");
      return std::optional<Leaf>{};
    }
    symmetric = reading.symmetricPattern(left);
    if (!matches(scope, matrix, [&] {
          auto captured = scope.captureConstructionMatch();
          const llvm::SaveAndRestore useCapture(scope.constructionMatch, &std::as_const(captured));
          reading.clearMatchViews();
          const auto condition = members.circuitMembers.when();
          if (issue())
            return false;
          symmetric &= reading.symmetricPattern(typed::detail::Access::id(condition));
          const bool enabled = reading.holds(typed::detail::Access::id(condition));
          if (!undecided.empty()) {
            recordDecline("guard");
            return false;
          }
          if (!enabled)
            return false;
          capture.emplace(std::move(captured));
          return true;
        })) {
      if (scope.failed)
        return mlir::failure();
      recordDecline("guard");
      return std::optional<Leaf>{};
    }
    scope.constructionMatch = &*capture;
    const auto normalization = members.circuitMembers.subnormalization();
    if (issue())
      return mlir::failure();
    const auto alpha = reading.normalization(typed::detail::Access::id(normalization), match.build);
    if (!undecided.empty() && !scope.failed) {
      recordDecline("subnormalization");
      return std::optional<Leaf>{};
    }
    if (!alpha) {
      // No exact value and no failure: a reader word of the subnormalization has none for this entry (a maximum over
      // stored values that read a parameter, a bound no form gives): the construction is not offered here, as its
      // writer declined where it could not sample its values.
      if (scope.failed)
        return mlir::failure();
      recordDecline("subnormalization");
      return std::optional<Leaf>{};
    }
    MARBLE_CHECK(rows, select::widthOf(match.exact, match.queries, scope.type().getRows()));
    const auto columns = scope.type().getCols() == scope.type().getRows()
                             ? rows
                             : select::widthOf(match.exact, match.queries, scope.type().getCols());
    MARBLE_CHECK_OK(columns);
    Circuit placement(scope, match.exact, match.exact.max(*rows, *columns), transpose,
                      reading.hasCommonCoordinateLayout());
    const auto circuit = typed::detail::Access::id(members.circuitMembers.circuit());
    if (issue())
      return mlir::failure();
    if (match.checkConstructionRepeatability && members.circuitMembers.checkRepeatability) {
      // a development check, charged to no meter
      const math::MeterScope check(match.exact.context(), math::ScopeKind::check, match.queries.checkSteps());
      if (!sameCircuitOnSecondCall(terms, circuit, members.circuitMembers.circuit) && !check.refusal()) {
        if (issue())
          return mlir::failure();
        return match.reportInternalError(printedName_, kRepeatableCircuitMessage);
      }
    }
    // The header's own realization text, where it states one.
    const auto realization = [&]() -> mlir::FailureOr<std::optional<std::string>> {
      if (members.circuitMembers.description) {
        const auto texts = members.circuitMembers.description();
        if (issue())
          return mlir::failure();
        if (texts && !texts->empty())
          return std::optional(texts->front());
      }
      if (!members.circuitMembers.realization)
        return std::optional<std::string>{};
      const auto description = members.circuitMembers.realization();
      if (issue() || !description)
        return mlir::failure();
      const auto term = typed::detail::Access::id(description->value);
      const auto value = reading.exactValue(term);
      if (!value) {
        if (!scope.failed)
          (void)reading.fault("A realization description needs an exact value", reading.node(term).source);
        return mlir::failure();
      }
      return std::optional(std::format("{}{}{}{}", transpose ? "inverse of " : "", description->before,
                                       match.exact.text(*value), description->after));
    };
    if (!Circuit::reads(reading, circuit)) {
      // Words CircuitPlacement does not read: the circuit is read into the step list. A transposed match is not taken
      // there (its circuit would be the list backwards, which fresh registers and projections do not have).
      if (transpose)
        return std::optional<Leaf>{};
      const auto type = scope.type();
      const bool shared = reading.hasCommonCoordinateLayout() || type.getRows() == type.getCols();
      const auto lists = steps::readPatternSteps(reading, scope, match, terms, circuit, printedName_, fallback_, *rows,
                                                 *columns, shared);
      if (issue() || mlir::failed(lists))
        return mlir::failure();
      if (lists->size() != 1)
        return match.reportInternalError(printedName_, "Write one circuit for a matched pattern");
      MARBLE_CHECK(stated, realization());
      return acceptSteps(match, lists->front(), type, *alpha, represented, factor, std::move(*stated));
    }
    placement.interpret(reading, circuit);
    if (placement.failed() || scope.failed)
      return mlir::failure();
    if (!undecided.empty()) {
      recordDecline("circuit");
      return std::optional<Leaf>{};
    }
    MARBLE_CHECK(stated, realization());
    return accept(match, placement, *alpha, represented, factor, unfinished,
                  std::move(*stated).value_or(std::string(detail_)));
  });
}

mlir::FailureOr<std::optional<Leaf>> ConstructionHost::acceptSteps(MatchContext &match, const steps::StepList &list,
                                                                   MatrixType type, math::XId alpha,
                                                                   normalize::TermId body,
                                                                   std::optional<math::ExprId> factor,
                                                                   std::optional<std::string> realization) const {
  const auto facts = steps::derive(list);
  MARBLE_CHECK_OK(checkFoundBound(match, printedName_, list, alpha));
  RegisterCircuit circuit(std::make_shared<const steps::StepPlan>(steps::StepPlan{.list = list}));
  MARBLE_CHECK(price, circuit.count(match));
  // A step declined the candidate: not offered (the caller keeps the note).
  if (price->declined)
    return std::optional<Leaf>{};
  MARBLE_CHECK(unitary, steps::unitaryBlock(list, price->inventory, type, match.exact, match.queries));
  const bool isometry =
      *unitary && match.exact.equals(alpha, match.exact.number(math::Rational(1))) == math::Truth::yes;
  // The header's realization, else the steps' derived description, else the header's name.
  std::string detail = realization                 ? std::move(*realization)
                       : facts.description.empty() ? std::string(detail_)
                                                   : facts.description;
  return std::optional(Leaf{.construction = this,
                            .alpha = alpha,
                            .inventory = std::move(price->inventory),
                            .data = std::make_shared<Data>(std::move(circuit)),
                            .fallback = facts.fallback || fallback_,
                            .detail = std::move(detail),
                            .countClaim = std::move(price->claim),
                            .sigma1 = facts.sigma1 || *unitary,
                            .unitaryCircuit = *unitary && !facts.sigma1,
                            .fixedStateFactors = facts.fixedStates,
                            .isometry = isometry,
                            .coisometry = isometry,
                            .outsideScale = factor,
                            .representedPiece = body,
                            .provesFixedDiagonalNorm = facts.provesFixedDiagonalNorm});
}

mlir::FailureOr<std::optional<Leaf>> ConstructionHost::accept(MatchContext &match, Circuit &circuit, math::XId alpha,
                                                              normalize::TermId body,
                                                              std::optional<math::ExprId> factor,
                                                              std::optional<select::NotFinished> &unfinished,
                                                              std::string detail) const {
  auto inventory = circuit.count();
  if (!inventory) {
    const auto refusal = math::refuse_undecided("select.open-construction-price",
                                                "compact circuit price unavailable: " + std::string(inventory.error()));
    auto stopped = select::NotFinished::fromRefusal(std::string(printedName_) + " price", refusal.error());
    stopped.detail = refusal.error().message;
    if (!unfinished)
      unfinished = std::move(stopped);
    else if (match.searchOutcome)
      match.searchOutcome->include(stopped);
    return std::optional<Leaf>{};
  }
  const select::CountClaim claim =
      circuit.boundsCounts() ? select::CountClaim(select::CountBound{}) : select::CountClaim(select::ExactCount{});
  MARBLE_CHECK(unitaryBlock, circuit.hasUnitaryBlock());
  const bool isometry =
      *unitaryBlock && match.exact.equals(alpha, match.exact.number(math::Rational(1))) == math::Truth::yes;
  auto data = std::make_shared<Data>(std::move(circuit).takePlan());
  return std::optional(Leaf{.construction = this,
                            .alpha = alpha,
                            .inventory = *std::move(inventory),
                            .data = std::move(data),
                            .detail = std::move(detail),
                            .countClaim = claim,
                            .sigma1 = *unitaryBlock,
                            .unitaryCircuit = *unitaryBlock,
                            .isometry = isometry,
                            .coisometry = isometry,
                            .outsideScale = factor,
                            .representedPiece = body});
}

std::optional<MissingPrice> ConstructionHost::missingPrice(math::ExactExprs &exact, const math::Names &names,
                                                           const Leaf &leaf) const {
  const auto *circuit = registerCircuit(leaf);
  return circuit ? circuit->missingPrice(exact, names) : std::nullopt;
}

std::optional<std::string> ConstructionHost::refusal(math::ExactExprs &exact, normalize::Queries &queries,
                                                     const math::Names &names, const Leaf &leaf) const {
  const auto *circuit = registerCircuit(leaf);
  return circuit ? circuit->refusal(exact, queries, names) : std::nullopt;
}

std::optional<std::string> ConstructionHost::foundRefusal(math::ExactExprs &exact, normalize::Queries &queries,
                                                          const math::Names &names, const Leaf &leaf) const {
  const auto *circuit = registerCircuit(leaf);
  return circuit ? circuit->foundRefusal(exact, queries, names) : std::nullopt;
}

mlir::LogicalResult ConstructionHost::foundBound(LowerContext &lower, const Leaf &leaf, math::Names &found) const {
  const auto *circuit = registerCircuit(leaf);
  return circuit ? circuit->foundBound(lower, found) : mlir::success();
}

mlir::LogicalResult ConstructionHost::lower(LowerContext &lower, const Leaf &leaf, llvm::ArrayRef<circuit::Qubit> in,
                                            llvm::ArrayRef<circuit::Qubit> out) const {
  const auto &data = static_cast<const Data &>(*leaf.data);
  if (const auto *registers = std::get_if<RegisterCircuit>(&data.plan)) {
    MARBLE_CHECK_OK(registers->write(lower, in, out));
  } else {
    const auto &plan = std::get<Circuit::Plan>(data.plan);
    MARBLE_CHECK_OK(Circuit::write(plan, lower, in, out));
    if (plan.sharesCoordinateRegister()) {
      transfer(lower.builder, in, out);
    }
  }
  // A Pattern header's leaf matched with a closed factor taken out of its entry writes the factor's phase.
  if (leaf.outsideScale) {
    return writeScalePhase(lower, *leaf.outsideScale, true);
  }
  return mlir::success();
}

} // namespace marble::construct::declaration
