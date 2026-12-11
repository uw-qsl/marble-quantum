#include "Construct/PredicatePlan.h"

#include <algorithm>
#include <map>
#include <string>
#include <tuple>
#include <variant>

#include "llvm/ADT/STLExtras.h"

#include "Construct/Diagonal.h"
#include "Normalize/Declarations/DeclarationReading.h"
#include "marble/Support/Check.h"
#include "marble/math/GuardSupport.h"
#include "marble/math/TraversalFrame.h"

namespace marble::construct {
namespace {

using math::FormulaOp;
using Read = std::variant<bool, std::size_t>;

struct Node {
  enum class Kind : std::uint8_t { literal, all, any };
  Kind kind = Kind::literal;
  bool negated = false;
  std::size_t literal = 0;
  llvm::SmallVector<std::size_t, 2> children;
};

// Keep a flat arena while reading the formula. Consecutive equal connectives
// are flattened only when consumed, so a deep conjunction copies no suffixes.
class PredicateNodes {
public:
  Read negate(Read read) {
    if (const auto *answer = std::get_if<bool>(&read))
      return !*answer;
    auto &node = nodes_[std::get<std::size_t>(read)];
    node.negated = !node.negated;
    return read;
  }

  Read literal(std::size_t bit) {
    nodes_.push_back({.literal = bit});
    return nodes_.size() - 1;
  }

  Read connective(Node::Kind kind, llvm::ArrayRef<Read> parts) {
    const bool absorbing = kind == Node::Kind::any;
    Node result{.kind = kind};
    for (const auto &part : parts) {
      if (const auto *answer = std::get_if<bool>(&part)) {
        if (*answer == absorbing)
          return absorbing;
      } else {
        result.children.push_back(std::get<std::size_t>(part));
      }
    }
    if (result.children.empty())
      return !absorbing;
    if (result.children.size() == 1)
      return result.children.front();
    nodes_.push_back(std::move(result));
    return nodes_.size() - 1;
  }

  [[nodiscard]] bool conjunctive(std::size_t root) const {
    const auto &node = nodes_[root];
    return node.kind == Node::Kind::literal ||
           (node.kind == Node::Kind::all && !node.negated &&
            llvm::all_of(parts(node), [&](std::size_t index) { return nodes_[index].kind == Node::Kind::literal; }));
  }

  void place(std::size_t root, PredicatePlan::Factor &factor) const {
    using Answer = PredicatePlan::Answer;
    using Frame = TraversalFrame<std::size_t, Answer>;
    const auto flip = [](Answer answer, bool negated) {
      answer.value = answer.value != negated;
      return answer;
    };
    factor.answer = Frame::run(root, [&](std::size_t index) -> Frame {
      const auto &node = nodes_[index];
      if (node.kind == Node::Kind::literal) {
        const auto &literal = factor.literals[node.literal];
        co_return flip(Answer{.bit = node.literal, .value = literal.above}, node.negated);
      }
      const bool any = node.kind == Node::Kind::any;
      const auto children = parts(node);
      auto result = flip(co_await children.front(), any);
      for (const auto child : llvm::ArrayRef(children).drop_front()) {
        const auto answer = flip(co_await child, any);
        const auto bit = factor.literals.size() + factor.conjunctions.size();
        factor.conjunctions.push_back({.left = result, .right = answer});
        result = {.bit = bit, .value = true};
      }
      co_return flip(result, any != node.negated);
    });
  }

private:
  [[nodiscard]] llvm::SmallVector<std::size_t> parts(const Node &parent) const {
    auto remaining = llvm::to_vector(llvm::reverse(parent.children));
    llvm::SmallVector<std::size_t> result;
    while (!remaining.empty()) {
      const auto index = remaining.pop_back_val();
      const auto &child = nodes_[index];
      if (child.kind == parent.kind && !child.negated)
        llvm::append_range(remaining, llvm::reverse(child.children));
      else
        result.push_back(index);
    }
    return result;
  }

  std::vector<Node> nodes_;
};

Traversal<mlir::FailureOr<std::optional<Read>>> readFormulaStep(MatchContext &cx, const normalize::Term &comp,
                                                                const normalize::Env &env, math::ExprId e,
                                                                std::vector<Literal> &literals, PredicateNodes &nodes) {
  using Out = std::optional<Read>;
  auto &formulas = cx.queries.formulas();
  const auto guard = math::as_guard_support(formulas, e);
  if (!guard) {
    co_return Out();
  }
  const auto &f = math::node(formulas, guard->predicate);
  const auto withPolarity = [&](Read read) { return guard->negated ? nodes.negate(read) : read; };
  if (f.op == FormulaOp::logical_and || f.op == FormulaOp::logical_or) {
    std::vector<Read> parts;
    for (const math::ExprId a : f.args) {
      mlir::FailureOr<Out> r = (co_await marble::visit(readFormulaStep, cx, comp, env, a, literals, nodes));
      if (mlir::failed(r) || !r->has_value()) {
        co_return r;
      }
      parts.push_back(**r);
    }
    co_return Out(
        withPolarity(nodes.connective(f.op == FormulaOp::logical_and ? Node::Kind::all : Node::Kind::any, parts)));
  }
  math::ExprId comparison = guard->predicate;
  const bool unequal = f.op == FormulaOp::ne;
  if (unequal) { // a != b is not (a == b)
    std::optional<math::ExprId> eq = cx.build.formula(math::Formula{.op = FormulaOp::eq, .args = f.args});
    if (!eq) {
      co_return mlir::failure();
    }
    comparison = *eq;
  } else if (f.op != FormulaOp::eq && f.op != FormulaOp::lt && f.op != FormulaOp::le && f.op != FormulaOp::gt &&
             f.op != FormulaOp::ge) {
    co_return Out();
  }
  MARBLE_CO_CHECK(conjunction, literalsOf(cx, comp, env, comparison));
  if (!conjunction->has_value()) {
    co_return Out();
  }
  Read read = !(*conjunction)->never;
  if (!(*conjunction)->never) {
    std::vector<Read> parts;
    for (const Literal &l : (*conjunction)->literals) {
      parts.emplace_back(nodes.literal(literals.size()));
      literals.push_back(l);
    }
    read = nodes.connective(Node::Kind::all, parts);
  }
  co_return Out(withPolarity(unequal ? nodes.negate(read) : read));
}

mlir::FailureOr<std::optional<Read>> readFormula(MatchContext &cx, const normalize::Term &comp,
                                                 const normalize::Env &env, math::ExprId e,
                                                 std::vector<Literal> &literals, PredicateNodes &nodes) {
  return Traversal<mlir::FailureOr<std::optional<Read>>>::run(
      marble::visit(readFormulaStep, cx, comp, env, e, literals, nodes));
}

// What reading one factor found: its read (none where the factor is no test of comparisons), the comparisons' literals
// and the connectives over them.
struct FactorRead {
  std::optional<Read> read;
  std::vector<Literal> literals;
  PredicateNodes nodes;
};

} // namespace

// The reads of the compilation, by what determines one: the comprehension (its body, type and variables), its
// environment and the factor. The reads of a factor are the same whoever asks (the diagonal's reader, which asks
// whether the factor is decided, and the predicate plan), and many headers ask the same comprehension.
class PredicateReads {
public:
  using Key = std::tuple<std::uint32_t, const void *, std::string, std::string, std::size_t, std::uint32_t>;
  std::map<Key, std::shared_ptr<const FactorRead>> byFactor;
};

namespace {

// factor's read in comp under env, made once: a later ask is answered from what the first found, as a memo of the
// queries is (Queries::remembered): only an answered, decided read is kept, and none while a dev check's questions
// run (math::development_check_running).
mlir::FailureOr<std::shared_ptr<const FactorRead>> readOf(MatchContext &match, const normalize::Term &comp,
                                                          const normalize::Env &env, math::ExprId factor) {
  const math::Context &ctx = match.queries.context();
  const bool keeps = !math::development_check_running();
  PredicateReads::Key key;
  if (keeps) {
    if (!match.predicateReads)
      match.predicateReads = std::make_shared<PredicateReads>();
    key = {comp.formula.value(), comp.type.getAsOpaquePointer(), comp.row, comp.col, match.queries.environmentKey(env),
           factor.value()};
    if (const auto known = match.predicateReads->byFactor.find(key); known != match.predicateReads->byFactor.end())
      return known->second;
  }
  const std::uint64_t undecided = ctx.undecided();
  auto made = std::make_shared<FactorRead>();
  MARBLE_CHECK(read, readFormula(match, comp, env, factor, made->literals, made->nodes));
  made->read = *read;
  if (keeps && !ctx.meter_refused() && ctx.undecided() == undecided)
    match.predicateReads->byFactor.try_emplace(std::move(key), made);
  return std::shared_ptr<const FactorRead>(std::move(made));
}

} // namespace

mlir::FailureOr<std::optional<bool>> decidedOnEveryValue(MatchContext &match, const normalize::Term &entry,
                                                         const normalize::Env &env, math::ExprId factor) {
  MARBLE_CHECK(found, readOf(match, entry, env, factor));
  if ((*found)->read)
    if (const auto *truth = std::get_if<bool>(&*(*found)->read))
      return std::optional(*truth);
  return std::optional<bool>{};
}

mlir::FailureOr<std::optional<PredicatePlan>> readPredicatePlan(MatchContext &match, const normalize::Term &entry,
                                                                const normalize::Env &env,
                                                                llvm::ArrayRef<math::ExprId> factors) {
  using Out = std::optional<PredicatePlan>;
  PredicatePlan plan;
  for (const auto part : factors) {
    PredicatePlan::Factor factor;
    MARBLE_CHECK(found, readOf(match, entry, env, part));
    const auto &read = (*found)->read;
    const auto &nodes = (*found)->nodes;
    factor.literals = (*found)->literals;
    if (!read) {
      MARBLE_CHECK(parity, readComparisonParity(match, entry, env, part));
      if (!*parity)
        return Out();
      plan.factors.push_back({.parity = *std::move(parity)});
      plan.held = std::max(plan.held, std::size_t{1});
      plan.onlyComparisonConjunctions = false;
      continue;
    }
    if (const auto *truth = std::get_if<bool>(&*read)) {
      if (!*truth)
        return Out();
      continue;
    }
    const auto root = std::get<std::size_t>(*read);
    plan.onlyComparisonConjunctions = plan.onlyComparisonConjunctions && nodes.conjunctive(root);
    nodes.place(root, factor);
    plan.held = std::max(plan.held, factor.literals.size() + factor.conjunctions.size());
    plan.factors.push_back(std::move(factor));
  }
  return Out(std::move(plan));
}

} // namespace marble::construct

namespace marble::normalize::declaration {

std::shared_ptr<const construct::PredicatePlan> DeclarationReading::predicateSupport(Term term) {
  return predicatePlan(operands(term).front());
}

std::shared_ptr<const construct::PredicatePlan> DeclarationReading::predicatePlan(Term factors) {
  if (const auto known = predicateSupports_.find(factors.position); known != predicateSupports_.end())
    return known->second;
  const auto save = [&](std::shared_ptr<const construct::PredicatePlan> result) {
    predicateSupports_.try_emplace(factors.position, result);
    return result;
  };
  const auto *weight = weightFactors(factors);
  if (!weight || weight->reading.empty())
    return save(nullptr);
  auto plan = scope_.answer(construct::readPredicatePlan(match_, scope_.entry(), scope_.env, weight->reading));
  if (!plan || !*plan || !closedProduct(factors))
    return save(nullptr);
  return save(std::make_shared<const construct::PredicatePlan>(**std::move(plan)));
}

bool DeclarationReading::testsAreConjunctions(Term factors) {
  const auto plan = predicatePlan(factors);
  return plan && plan->onlyComparisonConjunctions;
}

} // namespace marble::normalize::declaration
