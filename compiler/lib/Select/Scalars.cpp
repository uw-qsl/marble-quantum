// The scalar part of a class (Scalars.h).

#include "Scalars.h"
#include "ClassReadWork.h"

#include <algorithm>

#include "marble/math/ExactEval.h"
#include "llvm/ADT/ScopeExit.h"

namespace marble::select {

using math::Rational;
using normalize::Kind;

Scalars::Scalars(saturate::Seeded &seeded, construct::MatchContext &match) : seeded_(seeded), match_(match) {}

std::optional<std::optional<Rational>> Scalars::part(saturate::ClassId c) {
  return Traversal<std::optional<Answer>>::run(visit(&Scalars::partStep, this, c));
}

Traversal<std::optional<Scalars::Answer>> Scalars::partOfSum(const saturate::ENode &node) {
  Rational sum(0);
  for (const auto child : node.children) {
    ++edgesRead_;
    const auto pure = pureOf(child);
    if (!pure) {
      co_return std::nullopt;
    }
    if (pure->has_value()) {
      sum += **pure;
      continue;
    }
    const auto inner = co_await visit(&Scalars::partStep, this, child);
    if (!inner || !inner->has_value()) {
      co_return inner;
    }
    sum += **inner;
  }
  co_return Answer(std::move(sum));
}

std::optional<Scalars::Answer> Scalars::readPartFromNonSumMembers(saturate::ClassId root) {
  const auto &graph = *seeded_.graph;
  Answer answer;
  for (const auto member : graph.nodes(root)) {
    const auto &node = graph.node(member);
    if (node.kind == Kind::comp) {
      answer = inFormula(seeded_.terms->at(node.term), graph.env(root));
      if (!answer) {
        return std::nullopt;
      }
    } else if (node.kind != Kind::add && !answer) {
      answer.emplace(0);
    }
  }
  return answer;
}

Traversal<std::optional<Scalars::Answer>> Scalars::partStep(saturate::ClassId c) {
  const auto &graph = *seeded_.graph;
  const auto root = graph.find(c);
  if (const auto found = parts_.find(root.value); found != parts_.end()) {
    co_return found->second;
  }
  if (const auto found = componentParts_.find(root.value); found != componentParts_.end()) {
    co_return Answer(found->second);
  }
  const auto component = graph.cyclicComponent(root);
  if (!component.empty()) {
    co_return (co_await visit(&Scalars::partComponent, this, root, component));
  }
  ++classesRead_;
  bool readZeroSum = false;
  for (const auto member : graph.nodes(root)) {
    if (const auto &node = graph.node(member); node.kind == Kind::add) {
      const auto answer = co_await visit(&Scalars::partOfSum, this, std::cref(node));
      if (!answer) {
        co_return std::nullopt;
      }
      if (answer->has_value() && !(*answer)->is_zero()) {
        if (!seeded_.queries->checkCut()) {
          parts_.try_emplace(root.value, *answer);
        }
        co_return answer;
      }
      readZeroSum = readZeroSum || answer->has_value();
    }
  }
  auto answer = readPartFromNonSumMembers(root);
  if (!answer) {
    co_return std::nullopt;
  }
  if (!answer->has_value() && readZeroSum) {
    answer->emplace(0);
  }
  if (!seeded_.queries->checkCut()) {
    parts_.try_emplace(root.value, *answer);
  }
  co_return answer;
}

Traversal<std::optional<Scalars::Answer>> Scalars::partComponent(saturate::ClassId root,
                                                                 llvm::ArrayRef<saturate::ClassId> component) {
  const auto &graph = *seeded_.graph;
  const llvm::scope_exit clearAnswers([&] {
    for (const auto owner : component) {
      componentParts_.erase(owner.value);
    }
  });
  ClassReadWork work(graph, component, edgesRead_);
  classesRead_ += component.size();
  bool failed = false;
  for (const auto owner : component) {
    for (const auto member : graph.nodes(owner)) {
      if (graph.node(member).kind == Kind::add) {
        work.add(member, true, [&](saturate::ClassId child) {
          const auto pure = pureOf(child);
          failed = failed || !pure.has_value();
          return pure && pure->has_value();
        });
      }
    }
  }
  if (failed) {
    co_return std::nullopt;
  }
  const auto publish = [&](saturate::ClassId owner, Rational value) {
    componentParts_.try_emplace(owner.value, std::move(value));
    work.answered(owner);
  };
  llvm::DenseSet<std::uint32_t> zeroSums;
  llvm::SmallVector<saturate::ClassId> fallback(component.begin(), component.end());
  for (std::size_t next = 0;;) {
    while (const auto member = work.next()) {
      const auto owner = graph.classOf(*member);
      if (componentParts_.contains(owner.value)) {
        continue;
      }
      const auto sum = co_await visit(&Scalars::partOfSum, this, std::cref(graph.node(*member)));
      if (!sum) {
        co_return std::nullopt;
      }
      if (!sum->has_value()) {
        continue;
      }
      if ((*sum)->is_zero()) {
        if (zeroSums.insert(owner.value).second) {
          fallback.push_back(owner);
        }
      } else {
        publish(owner, **sum);
      }
    }
    if (next == fallback.size()) {
      break;
    }
    const auto owner = fallback[next++];
    if (componentParts_.contains(owner.value)) {
      continue;
    }
    const auto anchor = readPartFromNonSumMembers(owner);
    if (!anchor) {
      co_return std::nullopt;
    }
    if (anchor->has_value()) {
      publish(owner, **anchor);
    } else if (zeroSums.contains(owner.value)) {
      publish(owner, Rational(0));
    }
  }
  Answer result;
  for (const auto owner : component) {
    Answer answer;
    if (const auto found = componentParts_.find(owner.value); found != componentParts_.end()) {
      answer = std::move(found->second);
    }
    if (!seeded_.queries->checkCut()) {
      parts_.try_emplace(owner.value, answer);
    }
    if (owner == root) {
      result = std::move(answer);
    }
  }
  co_return result;
}

// The closed rational factor of a scale term, nullopt where it is not fixed data or not rational.
std::optional<Rational> Scalars::factorOf(const normalize::Term &scale) {
  math::Denoter denoter(match_.exact, match_.fixed);
  const std::expected<math::XId, math::Error> v = denoter.scalar(scale.formula, {});
  return v.has_value() ? match_.exact.rational(*v) : std::nullopt;
}

// k where the comprehension is the diagonal k·[x = y] of a closed rational weight k (a scalar written inside it).
std::optional<std::optional<Rational>> Scalars::constantDiagonal(const normalize::Term &comp,
                                                                 const normalize::Env &env) {
  const mlir::FailureOr<std::optional<std::vector<math::ExprId>>> weight = seeded_.queries->diagonalWeight(comp, env);
  if (mlir::failed(weight)) {
    return std::nullopt; // after a diagnostic, which must not be read as "not diagonal"
  }
  if (!weight->has_value()) {
    return std::optional<Rational>();
  }
  math::Denoter denoter(match_.exact, match_.fixed);
  Rational k(1);
  for (const math::ExprId factor : **weight) {
    const std::expected<math::XId, math::Error> v = denoter.scalar(factor, {});
    const std::optional<Rational> q = v.has_value() ? match_.exact.rational(*v) : std::nullopt;
    if (!q) {
      return std::optional<Rational>();
    }
    k *= *q;
  }
  return std::optional(k);
}

// The scalar part written inside a comprehension: the sum of k over its formula's top-level summands (through +, −
// and negation) that are k·[x = y]. A matrix written as one comprehension, such as M − [a = b], is not a sum of
// classes, so its scalar part is found only here. 0 where there is none, nullopt after a diagnostic.
std::optional<Rational> Scalars::inFormula(const normalize::Term &comp, const normalize::Env &env) {
  const math::Formulas &formulas = seeded_.queries->formulas();
  Rational out(0);
  std::vector<std::pair<math::ExprId, int>> stack{{comp.formula, 1}};
  while (!stack.empty()) {
    const auto [e, sign] = stack.back();
    stack.pop_back();
    const math::Formula &f = math::node(formulas, e);
    if (f.op == math::FormulaOp::add) {
      for (const math::ExprId a : f.args) {
        stack.emplace_back(a, sign);
      }
    } else if (f.op == math::FormulaOp::sub) {
      stack.emplace_back(f.args[0], sign);
      stack.emplace_back(f.args[1], -sign);
    } else if (f.op == math::FormulaOp::neg) {
      stack.emplace_back(f.args[0], -sign);
    } else if (e != comp.formula) { // a summand: as a comprehension of its own, a constant diagonal or not
      const auto summand = seeded_.build->comp(comp.type, comp.row, comp.col, e);
      if (mlir::failed(summand)) {
        return std::nullopt;
      }
      const std::optional<std::optional<Rational>> k = constantDiagonal(seeded_.terms->at(*summand), env);
      if (!k) {
        return std::nullopt;
      }
      if (k->has_value()) {
        out += Rational(sign) * **k;
      }
    }
  }
  return out;
}

// s where class k holds s·I: a scale of such a class, an identity (1), or a sum of such classes; an empty optional
// for another class; nullopt after a diagnostic.
std::optional<std::optional<Rational>> Scalars::pureOf(saturate::ClassId k) {
  if (const auto found = pures_.find(seeded_.graph->find(k).value); found != pures_.end()) {
    return found->second; // made before: no walk
  }
  return Traversal<std::optional<std::optional<Rational>>>::run(visit(&Scalars::pureOfStep, this, k));
}

Traversal<std::optional<Scalars::Answer>> Scalars::pureOfStep(saturate::ClassId k) {
  const auto &graph = *seeded_.graph;
  const auto root = graph.find(k);
  if (const auto known = pures_.find(root.value); known != pures_.end()) {
    co_return known->second;
  }
  if (const auto known = componentPures_.find(root.value); known != componentPures_.end()) {
    co_return Answer(known->second);
  }
  const auto component = graph.cyclicComponent(root);
  if (!component.empty()) {
    co_return (co_await visit(&Scalars::pureComponent, this, root, component));
  }
  ++classesRead_;
  for (const auto member : graph.nodes(root)) {
    auto answer = co_await visit(&Scalars::pureMember, this, member, root);
    if (!answer) {
      co_return std::nullopt;
    }
    if (answer->has_value()) {
      if (!seeded_.queries->checkCut()) {
        pures_.try_emplace(root.value, *answer);
      }
      co_return answer;
    }
  }
  if (!seeded_.queries->checkCut()) {
    pures_.try_emplace(root.value, std::nullopt);
  }
  co_return Answer();
}

Traversal<std::optional<Scalars::Answer>> Scalars::pureComponent(saturate::ClassId root,
                                                                 llvm::ArrayRef<saturate::ClassId> component) {
  const auto &graph = *seeded_.graph;
  const llvm::scope_exit clearAnswers([&] {
    for (const auto owner : component) {
      componentPures_.erase(owner.value);
    }
  });
  ClassReadWork work(graph, component, edgesRead_);
  classesRead_ += component.size();
  for (const auto owner : component) {
    for (const auto member : graph.nodes(owner)) {
      const auto kind = graph.node(member).kind;
      const bool readsChildren = kind == Kind::scale || kind == Kind::add;
      if (readsChildren || kind == Kind::comp || kind == Kind::kron) {
        work.add(member, readsChildren, [](saturate::ClassId) { return false; });
      }
    }
  }
  while (const auto member = work.next()) {
    const auto owner = graph.classOf(*member);
    if (componentPures_.contains(owner.value)) {
      continue;
    }
    auto answer = co_await visit(&Scalars::pureMember, this, *member, owner);
    if (!answer) {
      co_return std::nullopt;
    }
    if (answer->has_value()) {
      componentPures_.try_emplace(owner.value, **std::move(answer));
      work.answered(owner);
    }
  }
  Answer result;
  for (const auto owner : component) {
    Answer value;
    if (const auto found = componentPures_.find(owner.value); found != componentPures_.end()) {
      value = std::move(found->second);
    }
    if (!seeded_.queries->checkCut()) {
      pures_.try_emplace(owner.value, value);
    }
    if (owner == root) {
      result = std::move(value);
    }
  }
  co_return result;
}

Traversal<std::optional<Scalars::Answer>> Scalars::pureMember(saturate::NodeId member, saturate::ClassId owner) {
  const auto &graph = *seeded_.graph;
  const auto &node = graph.node(member);
  if (node.kind == Kind::scale) {
    ++edgesRead_;
    const auto inner = co_await visit(&Scalars::pureOfStep, this, node.children.front());
    if (!inner || !inner->has_value()) {
      co_return inner;
    }
    const auto factor = factorOf(seeded_.terms->at(node.term));
    co_return factor ? Answer(*factor * **inner) : Answer();
  }
  if (node.kind == Kind::comp || node.kind == Kind::kron) {
    const auto identity = seeded_.queries->isIdentity(node.term, graph.env(owner));
    if (mlir::failed(identity)) {
      co_return std::nullopt;
    }
    if (*identity) {
      co_return Answer(Rational(1));
    }
    if (node.kind == Kind::comp) {
      co_return constantDiagonal(seeded_.terms->at(node.term), graph.env(owner));
    }
  }
  if (node.kind == Kind::add) {
    Rational sum(0);
    for (const auto child : node.children) {
      ++edgesRead_;
      const auto pure = co_await visit(&Scalars::pureOfStep, this, child);
      if (!pure) {
        co_return std::nullopt;
      }
      if (!pure->has_value()) {
        co_return Answer();
      }
      sum += **pure;
    }
    co_return Answer(std::move(sum));
  }
  co_return Answer();
}

} // namespace marble::select
