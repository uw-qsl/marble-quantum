#include "Saturate/Explore.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <utility>

#include "Compile/AdditionalDeclarations.h"
#include "Normalize/RuleAdapter.h"
#include "Saturate/Exploration.h"
#include "Saturate/ExplorationDeclaration.h"
#include "Saturate/ExplorationRules.h"
#include "Saturate/Stencil.h"
#include "Saturate/Summands.h"
#include "Saturate/ZeroClasses.h"
#include "marble/Support/Check.h"
#include "marble/compiler/Report.h"
#include "marble/math/Formula.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SetVector.h"

namespace marble::saturate {
namespace {

using ExcludedRules = std::set<std::string>;

mlir::LogicalResult addRightSides(Exploration &exploration, NodeId id, const ENode &node, const normalize::Rule &rule) {
  Seeded &seeded = exploration.seeded();
  normalize::Queries &queries = *seeded.queries;
  return exploration.attempt(rule.name, [&]() -> mlir::LogicalResult {
    // Exploration takes a rule's right side at a node as it stands, whatever its operands' form.
    MARBLE_CHECK(found, rule.match(queries, node.term, node.scope, normalize::Operands::readAsTheyStand));
    for (const normalize::Redex &redex : found->redexes) {
      const normalize::Terms::At at(*seeded.terms, normalize::matchedAt(queries, rule, redex));
      MARBLE_CHECK(right, normalize::builtAsTheyStand(queries, redex, rule.build(*seeded.build, redex, node.scope)));
      MARBLE_CHECK_OK(exploration.addPieces(*right, node.scope));
      MARBLE_CHECK_OK(exploration.addTo(seeded.graph->classOf(id), *right, node.scope));
    }
    return mlir::success();
  });
}

bool matches(const Seeded &seeded, const ENode &node, exploration::Pattern pattern) {
  if (pattern.kind && node.kind != *pattern.kind) {
    return false;
  }
  if (pattern.body) {
    const auto &term = seeded.terms->at(node.term);
    if (term.operands.empty() || seeded.terms->at(term.operands.front()).kind != *pattern.body) {
      return false;
    }
  }
  return true;
}

bool containsMatchedTerm(const normalize::Terms &terms, normalize::TermId root, normalize::TermId matched,
                         llvm::DenseMap<normalize::TermId, bool> &contains) {
  struct Visit {
    normalize::TermId term;
    std::size_t nextOperand = 0;
  };
  llvm::SmallVector<Visit> pending{{.term = root}};
  while (!pending.empty()) {
    auto &visit = pending.back();
    if (contains.contains(visit.term)) {
      pending.pop_back();
      continue;
    }
    const auto &operands = terms.at(visit.term).operands;
    if (visit.nextOperand < operands.size()) {
      const auto operand = operands[visit.nextOperand];
      if (operand == matched) {
        contains.try_emplace(visit.term, true);
      } else if (const auto known = contains.find(operand); known != contains.end()) {
        if (known->second) {
          contains.try_emplace(visit.term, true);
        } else {
          ++visit.nextOperand;
        }
      } else {
        pending.push_back({.term = operand});
      }
      continue;
    }
    contains.try_emplace(visit.term, false);
    pending.pop_back();
  }
  return contains.lookup(root);
}

struct GuardedAlternatives {
  llvm::SmallVector<normalize::TermId, 1> rightSides;
  bool isZero = false;
  bool matched = false;
};

struct MatchView {
  normalize::TermId subject;
  std::optional<math::Tri> condition;
  bool publish = true;
};

struct RetainedAlternatives {
  std::optional<EGraph::MemberSnapshot> readTo;
  std::shared_ptr<normalize::declaration::AvailableMatrices> terms =
      std::make_shared<normalize::declaration::AvailableMatrices>();
};

struct DeclarationState {
  using QuotientKey = std::pair<std::size_t, std::pair<std::uint32_t, std::size_t>>;
  std::array<llvm::DenseMap<QuotientKey, GuardedAlternatives>, 2> readQuotients;
  OffsetFamiliesByValue familiesByValue;
  using Reader = std::pair<std::uint32_t, std::pair<std::uint32_t, std::size_t>>;
  std::array<llvm::DenseMap<Reader, RetainedAlternatives>, 2> alternatives;
  bool readsGuardedQuotients = false;
};

struct Publication {
  normalize::TermId term;
  std::size_t firstBuilt;
  bool asWritten = true;
};

mlir::LogicalResult publishAlternative(Exploration &exploration, ClassId owner, const ENode &node,
                                       exploration::Pattern pattern, Publication publication) {
  const auto &terms = *exploration.seeded().terms;
  MARBLE_CHECK(adds, exploration.adds(owner, publication.term, node.scope));
  if (!*adds) {
    return mlir::success();
  }
  const auto right = **adds; // the right side, or its spelling without the parts proved zero
  const auto &term = terms.at(right);
  const auto family = [&](normalize::TermId part) { return normalize::isFamily(terms.at(part).kind); };
  const bool opensFamilies =
      node.kind == normalize::Kind::comp &&
      (family(right) || (term.kind == normalize::Kind::add && llvm::all_of(term.operands, family)));
  if (pattern.written || opensFamilies) {
    MARBLE_CHECK_OK(exploration.addNormalized(right, node.scope));
    MARBLE_CHECK_OK(exploration.addTo(owner, right, node.scope));
    if (opensFamilies) {
      MARBLE_CHECK_OK(exploration.addPieces(right, node.scope, publication.firstBuilt));
    }
  } else {
    MARBLE_CHECK_OK(exploration.addPieces(right, node.scope, publication.firstBuilt));
    MARBLE_CHECK_OK(exploration.addTo(owner, right, node.scope));
  }
  return mlir::success();
}

mlir::LogicalResult
addDeclaredRightSides(Exploration &exploration, NodeId id, ClassId owner, const ENode &node,
                      exploration::Pattern pattern, std::string_view rule, DeclarationState &state,
                      llvm::function_ref<void(ClassId)> watch,
                      llvm::function_ref<normalize::Matches(normalize::declaration::Scope &)> findMatches,
                      bool transposed, MatchView &view, std::optional<std::size_t> selectedCase, bool &matched,
                      llvm::SmallVectorImpl<Publication> *pending = nullptr) {
  Seeded &seeded = exploration.seeded();
  const auto orient = [&](normalize::TermId term) -> mlir::FailureOr<normalize::TermId> {
    return transposed ? seeded.terms->transpose(term) : mlir::FailureOr<normalize::TermId>(term);
  };
  if (view.condition && *view.condition != math::Tri::true_) {
    return mlir::success();
  }
  const auto reading = view.subject;
  auto &readQuotients = state.readQuotients[transposed ? 1 : 0];
  std::optional<DeclarationState::QuotientKey> quotientKey;
  if (state.readsGuardedQuotients) {
    const auto key = seeded.queries->irreducibleKey(reading, node.scope);
    quotientKey.emplace(selectedCase.value_or(0), std::pair{key.term, key.environment});
    if (const auto known = readQuotients.find(*quotientKey); known != readQuotients.end()) {
      if (view.publish && !known->second.rightSides.empty()) {
        for (const auto right : known->second.rightSides) {
          MARBLE_CHECK(adds, exploration.adds(owner, right, node.scope));
          if (*adds) {
            MARBLE_CHECK_OK(exploration.addTo(owner, **adds, node.scope));
          }
        }
      }
      if (view.publish && known->second.isZero) {
        markZeroClass(seeded, owner);
      }
      if (!view.publish || !known->second.matched || !known->second.rightSides.empty() || known->second.isZero) {
        matched = known->second.matched;
        return mlir::success();
      }
    }
  }
  const auto reduce = [&](normalize::TermId term, const normalize::Env &env) {
    return seeded.driver->normal(term, env, normalize::ReductionOf::alternative);
  };
  llvm::DenseMap<normalize::TermId, bool> containsMatched;
  bool viewFailed = false;
  const auto readOrientation = [&](normalize::TermId term) -> std::optional<normalize::TermId> {
    const auto view = orient(term);
    viewFailed = viewFailed || mlir::failed(view);
    return view;
  };
  const auto matrixChoices =
      [&](normalize::TermId term,
          const normalize::Env &env) -> std::shared_ptr<const normalize::declaration::AvailableMatrices> {
    const auto &graph = *seeded.graph;
    const auto original = readOrientation(term);
    const auto cls = original ? graph.classOf(*original, env) : std::nullopt;
    if (!cls) {
      return {};
    }
    watch(*cls);
    const auto key = seeded.queries->irreducibleKey(*original, env);
    const auto [entry, made] =
        state.alternatives[transposed ? 1 : 0].try_emplace({id.value, {key.term, key.environment}});
    auto &saved = entry->second;
    const std::size_t arrivedBefore = saved.terms->arrivals.size();
    llvm::SmallVector<normalize::TermId, 1> preceding;
    graph.newMembers(*cls, saved.readTo, [&](NodeId member, bool before) {
      const auto candidate = graph.node(member).term;
      if (!containsMatchedTerm(*seeded.terms, candidate, node.term, containsMatched)) {
        if (const auto view = readOrientation(candidate)) {
          if (before) {
            preceding.push_back(*view);
          } else {
            saved.terms->add(*view);
          }
        }
      }
    });
    for (const auto earlier : llvm::reverse(preceding)) {
      saved.terms->add(earlier, true);
    }
    // kept for the rest of exploration, paid for as storage: a new reader's entry and its members, a word each arrival
    const std::uint64_t kept =
        (made ? normalize::Queries::kMemoEntryWords : 0) + saved.terms->arrivals.size() - arrivedBefore;
    if (kept != 0) {
      seeded.queries->context().keep_storage(kept);
    }
    return saved.terms;
  };
  const auto matrixClass = [&](normalize::TermId term, const normalize::Env &env) {
    const auto original = readOrientation(term);
    const auto cls = original ? seeded.graph->classOf(*original, env) : std::nullopt;
    return cls.transform([&](ClassId known) {
      watch(known);
      return known.value;
    });
  };
  const auto flattenedSum = [&] {
    watch(seeded.graph->find(owner));
    const auto flat = flattenSum(*seeded.graph, owner, node, [&](ClassId child) -> std::optional<ReadAs> {
      watch(child);
      return ReadAs::open;
    });
    llvm::SmallVector<normalize::declaration::CountedSummand> parts;
    if (flat && flat->decomposed) {
      for (const auto &part : flat->summands) {
        // A summand proved to be the zero matrix is no part of the sum's value: a rule given it would write it into
        // its right side again (two copies of a zero part merged into one product, A ⊗ (W + W), then A ⊗ (2W + W),
        // ...), each a new spelling of the same matrix.
        if (isZeroClass(seeded, part.k)) {
          continue;
        }
        if (const auto view = readOrientation(part.term)) {
          parts.push_back({.term = *view, .copies = part.copies});
        }
      }
    }
    return parts;
  };
  const auto publishEquivalent = [&](normalize::TermId source, normalize::TermId right, const normalize::Env &env) {
    const auto firstBuilt = seeded.terms->size();
    MARBLE_CHECK(originalSource, orient(source));
    MARBLE_CHECK(originalRight, orient(right));
    if (const auto sourceClass = seeded.graph->classOf(*originalSource, env)) {
      MARBLE_CHECK(adds, exploration.adds(*sourceClass, *originalRight, env));
      if (!*adds) {
        return mlir::success();
      }
      originalRight = **adds; // the right side, or its spelling without the parts proved zero
    }
    MARBLE_CHECK_OK(exploration.addPieces(*originalSource, env, firstBuilt));
    MARBLE_CHECK_OK(exploration.addPieces(*originalRight, env, firstBuilt));
    MARBLE_CHECK(original, exploration.add(*originalSource, env));
    return exploration.addTo(*original, *originalRight, env);
  };
  normalize::declaration::Scope scope{.queries = *seeded.queries,
                                      .term = reading,
                                      .env = node.scope,
                                      .workReason = rule,
                                      .reduce = reduce,
                                      .matrixChoices = matrixChoices,
                                      .matrixClass = matrixClass,
                                      .flattenedSum = flattenedSum,
                                      .publishEquivalent = publishEquivalent,
                                      .projectFormula = matchPeriodicSum,
                                      .orientation = transposed ? normalize::SubjectOrientation::transposed
                                                                : normalize::SubjectOrientation::asWritten,
                                      .selectedCase = selectedCase,
                                      .caseCondition = &view.condition};
  const auto firstBuilt = seeded.terms->size();
  MARBLE_CHECK(redexes, findMatches(scope));
  if (viewFailed) {
    return mlir::failure();
  }
  matched = !redexes->empty();
  if (!view.publish) {
    if (quotientKey && !scope.sawUndecided && !seeded.queries->context().meter_refusal()) {
      readQuotients.try_emplace(*quotientKey, GuardedAlternatives{.matched = matched});
    }
    return mlir::success();
  }
  GuardedAlternatives alternatives{.matched = matched};
  // Whether the node's class holds the term as written: as a member, or as a right side the as-written view found in
  // this attempt and has yet to add.
  const auto heldAsWritten = [&](normalize::TermId term) {
    const auto known = seeded.graph->classOf(term, node.scope);
    return (known && seeded.graph->find(*known) == seeded.graph->find(owner)) ||
           (pending && llvm::any_of(*pending, [&](const Publication &earlier) {
              return earlier.asWritten && earlier.term == term;
            }));
  };
  for (const auto &redex : *redexes) {
    const mlir::FailureOr<normalize::TermId> written = normalize::builtAsTheyStand(
        *seeded.queries, redex, normalize::declaration::writeRightSide(*seeded.build, redex, node.scope));
    MARBLE_CHECK_OK(written);
    if (viewFailed) {
      return mlir::failure();
    }
    MARBLE_CHECK(result, state.readsGuardedQuotients
                             ? renameOffsetBindersAndDropZeroWeights(seeded, reading, *written, node.scope)
                             : written);
    // In the transposed view, a right side that the class already holds as written says only that the matrix is its
    // own transpose. Its transpose is that member read the other way round, which every rule and construction is
    // offered already: it is no new member.
    if (transposed && heldAsWritten(*result)) {
      continue;
    }
    MARBLE_CHECK(right, orient(*result));
    if (*right == node.term) {
      continue;
    }
    const auto &term = seeded.terms->at(*right);
    if (term.kind == normalize::Kind::comp || term.kind == normalize::Kind::scale) {
      const auto &value = math::node(seeded.queries->formulas(), term.formula);
      if ((value.op == math::FormulaOp::integer || value.op == math::FormulaOp::rational) && value.number.is_zero()) {
        markZeroClass(seeded, owner);
        alternatives.isZero = true;
        continue;
      }
    }
    const Publication publication{.term = *right, .firstBuilt = firstBuilt, .asWritten = !transposed};
    if (pending) {
      pending->push_back(publication);
    } else {
      MARBLE_CHECK_OK(publishAlternative(exploration, owner, node, pattern, publication));
    }
    if (state.readsGuardedQuotients) {
      MARBLE_CHECK_OK(state.familiesByValue.merge(seeded, *right, node.scope));
    }
    if (quotientKey) {
      alternatives.rightSides.push_back(*right);
    }
  }
  if (quotientKey && !scope.sawUndecided && !seeded.queries->context().meter_refusal()) {
    readQuotients.insert_or_assign(*quotientKey, std::move(alternatives));
  }
  return mlir::success();
}

using exploration::ScheduledRule;

template <class Declaration> void addRule(llvm::SmallVectorImpl<ScheduledRule> &rules, Declaration *) {
  rules.push_back(exploration::scheduleDeclaration<Declaration>());
}

template <class Retained, class... Cases> constexpr std::size_t casePosition(normalize::declaration::Cases<Cases...>) {
  constexpr std::array matches{std::same_as<Cases, Retained>...};
  return static_cast<std::size_t>(std::ranges::find(matches, true) - matches.begin());
}

// A header's cases are listed in its Cases<...> option (HeaderTerms.h, CasesOf).
template <class Retained, class... Cases> constexpr std::size_t casePosition(::marble::declaration::Cases<Cases...>) {
  constexpr std::array matches{std::same_as<Cases, Retained>...};
  return static_cast<std::size_t>(std::ranges::find(matches, true) - matches.begin());
}

template <class Declaration> auto listedCases() {
  if constexpr (normalize::declaration::RuleHeader<Declaration>) {
    return normalize::declaration::CasesOf<Declaration>{};
  } else {
    return typename Declaration::cases{};
  }
}

template <class Declaration, class Retained>
void addRule(llvm::SmallVectorImpl<ScheduledRule> &rules, WithGuardedQuotients<Declaration, Retained> *) {
  addRule(rules, static_cast<Declaration *>(nullptr));
  rules.back().readsGuardedQuotients = true;
  rules.back().retainedTransposedCase = casePosition<Retained>(listedCases<Declaration>());
}

template <class Declaration, void (normalize::Queries::*Prepare)()>
void addRule(llvm::SmallVectorImpl<ScheduledRule> &rules, WithReading<Declaration, Prepare> *) {
  addRule(rules, static_cast<Declaration *>(nullptr));
  rules.back().prepare = Prepare;
}

template <class... Declarations>
void addRule(llvm::SmallVectorImpl<ScheduledRule> &rules, RuleList<Declarations...> *) {
  // These declarations read the current comprehension's written formula and operands.
  (rules.push_back({.name = Declarations::name,
                    .pattern = {.kind = normalize::Kind::comp},
                    .asWritten = &normalize::ruleFor<Declarations>}),
   ...);
}

template <class... Stages> auto scheduledRules(RuleList<Stages...>) {
  llvm::SmallVector<ScheduledRule> rules;
  (addRule(rules, static_cast<Stages *>(nullptr)), ...);
  return rules;
}

llvm::ArrayRef<ScheduledRule> schedules() {
  static const auto rules = [] {
    auto builtIn = scheduledRules(ExplorationRules{});
    exploration::registerAdditionalExplorationRules(builtIn);
    return builtIn;
  }();
  return rules;
}

struct ScheduledWork {
  std::size_t nextNode = 0;
  llvm::SetVector<std::uint32_t> changed;
  DeclarationState declarations;
};

// Subscribe to the classes a match inspected. When classes join, both sets of readers
// can see alternatives they could not see before. A queued reader runs once for all
// changes that happen before its next turn.
class ClassReaders {
public:
  explicit ClassReaders(llvm::MutableArrayRef<ScheduledWork> work) : work_(work) {}

  void watch(ClassId owner, std::size_t rule, NodeId node) { readers_[owner.value].insert({rule, node.value}); }

  void merged(ClassId owner, ClassId other) {
    if (const auto from = readers_.find(other.value); from != readers_.end()) {
      auto added = std::move(from->second);
      readers_.erase(from);
      auto &into = readers_[owner.value];
      if (added.size() > into.size()) {
        std::swap(added, into);
      }
      for (const auto reader : added) {
        into.insert(reader);
      }
    }
    dirty_.insert(owner.value);
  }

  void wakeReaders(const EGraph &graph) {
    llvm::SmallSetVector<std::uint32_t, 4> changedClasses;
    for (const auto owner : dirty_) {
      changedClasses.insert(graph.find(ClassId{owner}).value);
    }
    dirty_.clear();
    for (const auto owner : changedClasses) {
      if (const auto at = readers_.find(owner); at != readers_.end()) {
        for (const auto &[rule, node] : at->second) {
          work_[rule].changed.insert(node);
        }
      }
    }
  }

private:
  using Reader = std::pair<std::size_t, std::uint32_t>;
  llvm::DenseMap<std::uint32_t, llvm::SmallSetVector<Reader, 4>> readers_;
  llvm::SmallSetVector<std::uint32_t, 4> dirty_;
  llvm::MutableArrayRef<ScheduledWork> work_;
};

mlir::LogicalResult examine(Exploration &exploration, ClassReaders &readers, const ScheduledRule &rule,
                            ScheduledWork &work, std::size_t position, NodeId id) {
  const auto &seeded = exploration.seeded();
  const auto &graph = *seeded.graph;
  if (!matches(seeded, graph.node(id), rule.pattern)) {
    return mlir::success();
  }
  const ENode node = graph.node(id); // publishing can relocate it
  if (rule.asWritten) {
    return addRightSides(exploration, id, node, *rule.asWritten);
  }
  const auto watch = [&](ClassId owner) { readers.watch(owner, position, id); };
  return exploration.attempt(rule.name, [&] {
    MatchView asWritten{.subject = node.term};
    if (work.declarations.readsGuardedQuotients) {
      // The equality support and denominator are unchanged by exchanging the two coordinates.
      const auto &term = seeded.terms->at(node.term);
      MARBLE_CHECK(quotient, asQuotientOnEqualitySupport(seeded, term, node.scope));
      asWritten.subject = quotient->value_or(node.term);
    }
    std::optional<MatchView> transposed;
    llvm::SmallVector<Publication, 2> pending;
    // The cases of an unordered declaration read the same alternatives before adding their own.
    auto *batch = rule.cases.count != 0 && !rule.cases.stopAfterFirst ? &pending : nullptr;
    // Case order is local to a view: guards and replacements can distinguish the
    // two views even when their left patterns inspect the same operators.
    bool matchedAsWritten = false;
    bool matchedMirrored = false;
    for (std::size_t casePosition = 0; casePosition < std::max(std::size_t{1}, rule.cases.count); ++casePosition) {
      const auto selectedCase = rule.cases.count == 0 ? std::nullopt : std::optional(casePosition);
      if (!rule.cases.stopAfterFirst || !matchedAsWritten) {
        bool matched = false;
        MARBLE_CHECK_OK(addDeclaredRightSides(exploration, id, graph.classOf(id), node, rule.pattern, rule.name,
                                              work.declarations, watch, rule.findMatches, false, asWritten,
                                              selectedCase, matched, batch));
        matchedAsWritten |= matched;
      }
      if (rule.alsoApplyUnderTranspose && (!rule.cases.stopAfterFirst || !matchedMirrored)) {
        if (!transposed) {
          MARBLE_CHECK(subject, seeded.terms->transpose(asWritten.subject));
          transposed.emplace(MatchView{.subject = *subject});
        }
        // The original backward circulant remains available. Hold the new guarded offsets until selection's
        // switch-over.
        transposed->publish =
            !rule.retainedTransposedCase || (selectedCase == rule.retainedTransposedCase && !matchedAsWritten);
        bool matched = false;
        MARBLE_CHECK_OK(addDeclaredRightSides(exploration, id, graph.classOf(id), node, rule.pattern, rule.name,
                                              work.declarations, watch, rule.findMatches, true, *transposed,
                                              selectedCase, matched, batch));
        matchedMirrored |= matched;
      }
      if (rule.cases.stopAfterFirst && matchedAsWritten && (!rule.alsoApplyUnderTranspose || matchedMirrored)) {
        break;
      }
    }
    for (const auto publication : pending) {
      MARBLE_CHECK_OK(publishAlternative(exploration, graph.classOf(id), node, rule.pattern, publication));
    }
    return mlir::success();
  });
}

mlir::LogicalResult run(Seeded &seeded, const ExcludedRules &excluded, compiler::Report &report,
                        llvm::ArrayRef<std::size_t> priority, llvm::ArrayRef<ScheduledRule> rules) {
  llvm::SmallVector<ScheduledWork> work(rules.size());
  llvm::SmallVector<std::size_t> enabled;
  const std::size_t firstCount = report.trace.explorationRules.size();
  for (const auto &[position, rule] : llvm::enumerate(rules)) {
    report.trace.explorationRules.emplace_back(rule.name, 0);
    work[position].declarations.readsGuardedQuotients = rule.readsGuardedQuotients;
    if (rule.prepare && !excluded.contains(std::string(rule.name))) {
      ((*seeded.queries).*rule.prepare)();
    }
  }
  const auto enable = [&](std::size_t position) {
    if (!excluded.contains(std::string(rules[position].name))) {
      enabled.push_back(position);
    }
  };
  if (priority.empty()) {
    for (std::size_t position = 0; position < rules.size(); ++position) {
      enable(position);
    }
  } else {
    llvm::for_each(priority, enable);
  }
  auto &graph = *seeded.graph;
  ClassReaders readers(work);
  Exploration exploration(seeded, report);
  const auto merged = [&](ClassId owner, ClassId other) {
    exploration.joined(owner, other);
    readers.merged(owner, other);
  };
  MARBLE_CHECK_OK(graph.observeMerges(merged, [&] {
    bool haveWork = true;
    while (haveWork && !exploration.atNodeLimit()) {
      haveWork = false;
      for (const std::size_t position : enabled) {
        readers.wakeReaders(graph);
        auto &stage = work[position];
        const auto &rule = rules[position];
        const auto before = graph.nodeCount();
        const auto last = rule.pattern.written ? seeded.writtenNodeCount : before;
        const auto changed = std::exchange(stage.changed, {}).takeVector();
        for (; stage.nextNode < last && !exploration.atNodeLimit(); ++stage.nextNode) {
          const NodeId id{static_cast<std::uint32_t>(stage.nextNode)};
          MARBLE_CHECK_OK(examine(exploration, readers, rule, stage, position, id));
          haveWork = true;
        }
        for (const auto id : changed) {
          if (exploration.atNodeLimit()) {
            break;
          }
          MARBLE_CHECK_OK(examine(exploration, readers, rule, stage, position, NodeId{id}));
          haveWork = true;
        }
        report.trace.explorationRules[firstCount + position].second += graph.nodeCount() - before;
      }
      MARBLE_CHECK(dropped, exploration.dropZeroParts());
      haveWork = haveWork || *dropped;
    }
    return mlir::success();
  }));
  exploration.reportNodeLimit();
  return mlir::success();
}

} // namespace

std::vector<std::string> explorationRuleNames() {
  std::vector<std::string> names;
  for (const auto &rule : schedules()) {
    names.emplace_back(rule.name);
  }
  return names;
}

bool hasExplorationRule(std::string_view name) { return std::ranges::contains(explorationRuleNames(), name); }

mlir::LogicalResult explore(Seeded &seeded, const ExcludedRules &excludedRules, compiler::Report &report) {
  return run(seeded, excludedRules, report, {}, schedules());
}

mlir::LogicalResult exploreInOrder(Seeded &seeded, const ExcludedRules &excludedRules, compiler::Report &report,
                                   llvm::ArrayRef<std::size_t> priority) {
  return run(seeded, excludedRules, report, priority, schedules());
}

mlir::LogicalResult exploration::exploreBesideRegisteredRulesForTesting(Seeded &seeded, compiler::Report &report,
                                                                        const ScheduledRule &rule) {
  llvm::SmallVector<ScheduledRule> rules(schedules().begin(), schedules().end());
  rules.push_back(rule);
  return run(seeded, {}, report, {}, rules);
}

mlir::LogicalResult exploration::exploreDeclarationForTesting(Seeded &seeded, compiler::Report &report,
                                                              const ScheduledRule &rule) {
  return run(seeded, {}, report, {}, rule);
}

} // namespace marble::saturate
