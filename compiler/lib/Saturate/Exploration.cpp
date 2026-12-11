#include "Saturate/Exploration.h"

#include <limits>

#include "Saturate/Coefficients.h"
#include "marble/Support/Check.h"
#include "marble/math/Sorting.h"
#include "llvm/ADT/DenseSet.h"

namespace marble::saturate {

Exploration::Exploration(Seeded &seeded, compiler::Report &report)
    : seeded_(seeded), report_(report), seedNodes_(seeded.graph->nodeCount()),
      nodeLimit_(seeded.queries->context().budget().exploration_nodes) {
  seeded_.firstExplorationClass = seeded_.graph->idCount();
}

bool Exploration::atNodeLimit() const { return seeded_.graph->nodeCount() - seedNodes_ >= nodeLimit_; }

void Exploration::reportNodeLimit() const {
  if (atNodeLimit()) {
    report_.explorationStopped =
        compiler::ExplorationStop{.limit = std::string(math::knobName(math::Knob::exploration_nodes))};
  }
}

mlir::LogicalResult Exploration::attempt(std::string_view rule, llvm::function_ref<mlir::LogicalResult()> body) {
  if (atNodeLimit()) {
    return mlir::success();
  }
  auto &queries = *seeded_.queries;
  const math::MeterSite site(queries.context(), {.stage = "exploration", .ruleOrConstruction = rule});
  math::MeterAllowance allowance(math::ScopeKind::attempt, queries.context().budget().attempt_steps);
  const normalize::Queries::OptionalWorkScope scope(queries, allowance);
  const mlir::LogicalResult result = scope.cut() ? mlir::failure() : body();
  MARBLE_CHECK_OK(scope.checkFault(seeded_.terms->here(), "exploring an alternative"));
  if (!scope.cut() && mlir::failed(result)) {
    return mlir::success(); // the node limit stopped an insertion, or the attempt declined (Queries.h,
                            // OptionalWorkScope)
  }
  if (scope.pastBudget()) {
    if (const auto &resource = scope.refusal()->resource()) {
      compiler::UnfinishedAttempt unfinished = {
          .attempt = std::string(rule), .reason = resource->name, .advice = resource->remedy.advice()};
      if (reportedAttempts_.insert(unfinished).second) {
        report_.explorationNotFinished.push_back(std::move(unfinished));
      }
    }
  }
  return mlir::success();
}

mlir::FailureOr<ClassId> Exploration::add(normalize::TermId term, const normalize::Env &env) {
  const auto cls = seeded_.graph->addWithinLimit(term, env, [&] { return !atNodeLimit(); });
  if (!cls) {
    return mlir::failure();
  }
  return *cls;
}

mlir::LogicalResult Exploration::addTo(ClassId cls, normalize::TermId term, const normalize::Env &env) {
  MARBLE_CHECK(added, add(term, env));
  seeded_.graph->merge(cls, *added);
  return mlir::success();
}

mlir::LogicalResult Exploration::addNormalized(normalize::TermId term, const normalize::Env &env) {
  MARBLE_CHECK(normal, seeded_.driver->normal(term, env, normalize::ReductionOf::alternative));
  MARBLE_CHECK(cls, add(term, env));
  return addTo(*cls, *normal, env);
}

// Add only each new comprehension and its normal form. The whole right side stays as written.
mlir::LogicalResult Exploration::addPieces(normalize::TermId t, const normalize::Env &env, std::size_t firstBuilt) {
  llvm::SmallVector<std::pair<normalize::TermId, normalize::Env>> pending{{t, env}};
  llvm::DenseSet<std::pair<std::uint32_t, std::size_t>> seen;
  while (!pending.empty()) {
    auto [piece, scope] = pending.pop_back_val();
    if (piece.value < firstBuilt && seeded_.graph->classOf(piece, scope)) {
      continue;
    }
    const auto key = seeded_.queries->irreducibleKey(piece, scope);
    if (!seen.insert({key.term, key.environment}).second) {
      continue;
    }
    const auto &term = seeded_.terms->at(piece);
    if (term.kind == normalize::Kind::comp) {
      MARBLE_CHECK_OK(addNormalized(piece, scope));
      continue;
    }
    const normalize::OperandEnvs operands(*seeded_.terms, term, std::move(scope));
    for (std::size_t i = term.operands.size(); i != 0; --i) {
      pending.emplace_back(term.operands[i - 1], operands.at(i - 1));
    }
  }
  return mlir::success();
}

// One value, a bounded number of members. A rule may write a matrix the class holds already in another spelling:
// around the matrix itself (x + (y − y), (x + y) − y, 1·x, c·(x/c)), or beside a group of summands whose value is
// zero (S and S + Z both spellings of one matrix). Stored as members, such spellings feed every reader again, each
// reading a new spelling (S + 2Z, S + 3Z, ...), without end. So before a right side is imported it is read as a
// combination of classes (its sums and rational scales opened, every other part one class), and it adds no member
//  - when the owner class is among its parts: x = x + R says R is the zero matrix (recorded), and x = c·x + R or a
//    product holding x says nothing new of x;
//  - when it holds parts of total 0, or a multiple of a group recorded zero (the same matrix without them is spelled
//    from the other parts);
//  - when it is a member of the class plus a group: the group is the zero matrix (recorded; a group of one class
//    makes the class zero) and the right side adds nothing;
//  - when it sums the classes a member sums, in another order (that member), or writes a member's combination with
//    more parts (some cancelling, or one split into copies).
// A part decided zero contributes nothing to the value: the right side is read without it, and what remains is
// compared with the members as above (S + kZ reads as S for every k, so such spellings add nothing). What is added,
// where something remains and is not represented, is the right side spelled without its zero parts, never the
// literal one; a right side that is all zero says its class is zero. A member that holds a class proved zero later
// gains, once, its spelling without it (dropZeroParts): a step to fewer parts, so it cannot run on.
// Products are read through their factors: a product whose factors are each one class at a rational multiple is that
// multiple of the product of the classes, where the graph holds it, so a group written inside a product's factors at
// another scale is the same group. A class the graph has proved zero is passed over by the readers of a sum's
// summands (Explore.cpp), so no rule writes it into a right side again.
// A right side that differs from a member only in one class in place of another, at the same coefficient, proves
// those two classes one matrix: they are merged. A right side whose combination equals a member's, with no more
// parts, is a regrouping (like terms, a common scale) and is added. No rule is named: what is compared is the right
// side's classes. Node keys stay as written (a sum's operands in their order): selection reads the order a member
// is written in, so only a publication that repeats a member is turned away.

namespace {

std::size_t saturatingSum(std::size_t a, std::size_t b) {
  return a > std::numeric_limits<std::size_t>::max() - b ? std::numeric_limits<std::size_t>::max() : a + b;
}

} // namespace

void Exploration::accumulate(const Reading &part, const math::Rational &coefficient, Reading &out) {
  for (const auto &[k, c] : part.parts) {
    out.parts[k] += coefficient * c;
  }
  out.own += coefficient * part.own;
  out.occurrences = saturatingSum(out.occurrences, part.occurrences);
  out.fresh = out.fresh || part.fresh;
  out.dropped = out.dropped || part.dropped;
  out.cancelled = out.cancelled || part.cancelled;
}

void Exploration::read(normalize::TermId t, const normalize::Env &env, std::optional<ClassId> owner,
                       const math::Rational &coefficient, Reading &out, bool root) {
  Traversal<bool>::run(marble::visit(&Exploration::readStep, this, t, env, owner, coefficient, out, root));
}

Traversal<bool> Exploration::readStep(normalize::TermId t, normalize::Env env, std::optional<ClassId> owner,
                                      math::Rational coefficient, Reading &out, bool root) {
  // NOLINTNEXTLINE(misc-const-correctness): the step it is passed to fills it
  std::map<std::uint32_t, Reading> known; // sums and scales bind no index: one reading per term in a combination
  accumulate(*co_await marble::visit(&Exploration::readPartStep, this, t, std::move(env), owner, root, known),
             coefficient, out);
  co_return true;
}

// t's reading at coefficient 1, each shared part read once (a chain X_{k+1} = X_k + 2·X_k is 2^k parts as a tree).
Traversal<const Exploration::Reading *> Exploration::readPartStep(normalize::TermId t, normalize::Env env,
                                                                  std::optional<ClassId> owner, bool root,
                                                                  std::map<std::uint32_t, Reading> &known) {
  if (const auto read = known.find(t.value); read != known.end()) {
    co_return &read->second;
  }
  const auto &terms = *seeded_.terms;
  const EGraph &graph = *seeded_.graph;
  const normalize::Term &term = terms.at(t);
  const auto scale =
      term.kind == normalize::Kind::scale ? rationalConstant(seeded_.queries->formulas(), term.formula) : std::nullopt;
  const bool linear = term.kind == normalize::Kind::add || scale;
  Reading out;
  const auto done = [&]() -> const Reading & { return known.emplace(t.value, std::move(out)).first->second; };
  if (!root) {
    if (const auto held = graph.classOf(t, env)) {
      const ClassId k = graph.find(*held);
      ++out.occurrences;
      if (owner && k == *owner) {
        out.own = math::Rational(1);
        co_return &done();
      }
      if (isZeroClass(seeded_, k)) {
        out.dropped = true;
        co_return &done();
      }
      if (!linear) {
        out.parts[k.value] = math::Rational(1);
        co_return &done();
      }
    }
  }
  const normalize::OperandEnvs operands(*seeded_.terms, term, env);
  if (term.kind == normalize::Kind::add) {
    for (std::size_t i = 0; i < term.operands.size(); ++i) {
      accumulate(*co_await marble::visit(&Exploration::readPartStep, this, term.operands[i], operands.at(i), owner,
                                         false, known),
                 math::Rational(1), out);
    }
    co_return &done();
  }
  if (scale) {
    if (scale->is_zero()) {
      out.dropped = true;
      co_return &done();
    }
    accumulate(*co_await marble::visit(&Exploration::readPartStep, this, term.operands.front(), operands.at(0), owner,
                                       false, known),
               *scale, out);
    co_return &done();
  }
  // A product is linear in each factor: one whose factors read as c_k·X_k (one class each, at a rational multiple)
  // is (∏ c_k) times the product of the X_k, where the graph holds that product. So A ⊗ (2·B) and (1/2)·A ⊗ (4·B)
  // are read as multiples of A ⊗ B, and a group of summands written inside a product's factors at another scale is
  // found as the same group.
  if (const auto product = co_await marble::visit(&Exploration::productOfFactorClassesStep, this, t, env)) {
    const ClassId k = graph.find(product->first);
    ++out.occurrences;
    if (owner && k == *owner) {
      out.own += product->second;
    } else if (isZeroClass(seeded_, k)) {
      out.dropped = true;
    } else {
      out.parts[k.value] += product->second;
    }
    co_return &done();
  }
  // A part of its own, new to the graph (or the right side itself): each operand is read as its own combination; a
  // product with a factor that is zero is zero (a part left out), and one with a zero inside a factor is spelled
  // with it.
  out.fresh = true;
  ++out.occurrences;
  bool zeroFactor = false;
  for (std::size_t i = 0; i < term.operands.size(); ++i) {
    const normalize::Env inner = operands.at(i);
    if (root && owner) {
      if (const auto held = graph.classOf(term.operands[i], inner); held && graph.find(*held) == *owner) {
        out.own += 1; // a product holding its own class: the other factors act on it as the identity
        continue;
      }
    }
    Reading operand;
    co_await marble::visit(&Exploration::readStep, this, term.operands[i], inner, std::optional<ClassId>(),
                           math::Rational(1), operand, false);
    settle(operand);
    out.dropped = out.dropped || operand.dropped;
    // A factor whose own parts net out (x with +1 and -1) says nothing of the owner's parts: the product is a new
    // spelling (a gathered one, like I (x) (A + B)), kept as written; a factor that nets out to nothing is zero.
    out.cancelled = out.cancelled || operand.cancelled ||
                    (operand.netted && operand.parts.empty() && operand.own.is_zero() && !operand.fresh);
    zeroFactor = zeroFactor || (operand.dropped && operand.parts.empty() && operand.own.is_zero() && !operand.fresh);
  }
  if (zeroFactor) {
    out.fresh = false;
    out.dropped = true;
  }
  co_return &done();
}

// The factors of a product read through its groups: A ⊗ (B ⊗ C), A ⊗ (c·(B ⊗ C)) and (A ⊗ B) ⊗ C have the factors
// A, B, C (the product is associative, and a scale on a group is a scale on the product), the scales met on the way
// gathered in `coefficient`. A rule that writes a group the graph holds only as the flat product (before ⊗ (2F ⊗
// after)) is read as the flat product.
void Exploration::productFactors(normalize::TermId t, const normalize::Env &env, normalize::Kind kind,
                                 math::Rational &coefficient,
                                 llvm::SmallVectorImpl<std::pair<normalize::TermId, normalize::Env>> &factors) {
  auto &terms = *seeded_.terms;
  llvm::SmallVector<std::pair<normalize::TermId, normalize::Env>> pending{{t, env}};
  while (!pending.empty()) {
    auto [part, scope] = std::move(pending.back());
    pending.pop_back();
    const normalize::Term &term = terms.at(part);
    if (term.kind == kind) {
      const normalize::OperandEnvs operands(terms, term, scope);
      for (std::size_t i = term.operands.size(); i != 0; --i) {
        pending.emplace_back(term.operands[i - 1], operands.at(i - 1));
      }
      continue;
    }
    if (term.kind == normalize::Kind::scale && terms.at(term.operands.front()).kind == kind) {
      if (const auto scale = rationalConstant(seeded_.queries->formulas(), term.formula)) {
        coefficient = coefficient * *scale;
        const normalize::OperandEnvs operands(terms, term, scope);
        pending.emplace_back(term.operands.front(), operands.at(0));
        continue;
      }
    }
    factors.emplace_back(part, std::move(scope));
  }
}

Traversal<std::optional<std::pair<ClassId, math::Rational>>>
Exploration::productOfFactorClassesStep(normalize::TermId t, normalize::Env env) {
  const normalize::Term &term = seeded_.terms->at(t);
  if (term.kind != normalize::Kind::kron && term.kind != normalize::Kind::matmul) {
    co_return std::nullopt;
  }
  const EGraph &graph = *seeded_.graph;
  llvm::SmallVector<std::pair<normalize::TermId, normalize::Env>> factors;
  math::Rational coefficient(1);
  productFactors(t, env, term.kind, coefficient, factors);
  ENode probe{.term = t, .kind = term.kind, .scope = env, .children = {}};
  for (const auto &[factor, scope] : factors) {
    // A factor is c·X for the class X the graph holds the rest of it as (a sum as one class, not as its summands).
    math::Rational multiple(1);
    normalize::TermId inner = factor;
    normalize::Env innerScope = scope;
    while (seeded_.terms->at(inner).kind == normalize::Kind::scale) {
      const normalize::Term &scaled = seeded_.terms->at(inner);
      const auto c = rationalConstant(seeded_.queries->formulas(), scaled.formula);
      if (!c) {
        break;
      }
      const normalize::OperandEnvs operands(*seeded_.terms, scaled, innerScope);
      multiple = multiple * *c;
      inner = scaled.operands.front();
      innerScope = operands.at(0);
    }
    if (const auto held = graph.classOf(inner, innerScope)) {
      const ClassId k = graph.find(*held);
      if (isZeroClass(seeded_, k)) {
        co_return std::nullopt;
      }
      probe.children.push_back(k);
      coefficient = coefficient * multiple;
      continue;
    }
    Reading operand;
    co_await marble::visit(&Exploration::readStep, this, factor, scope, std::optional<ClassId>(), math::Rational(1),
                           operand, false);
    settle(operand);
    if (operand.fresh || operand.dropped || operand.cancelled || !operand.own.is_zero() || operand.parts.size() != 1) {
      co_return std::nullopt;
    }
    probe.children.push_back(graph.find(ClassId{operand.parts.begin()->first}));
    coefficient = coefficient * operand.parts.begin()->second;
  }
  const auto held = graph.holding(probe);
  co_return held ? std::optional(std::pair{*held, coefficient}) : std::nullopt;
}

void Exploration::settle(Reading &reading) const {
  for (auto at = reading.parts.begin(); at != reading.parts.end();) {
    if (at->second.is_zero()) { // parts of total 0
      reading.netted = true;
      at = reading.parts.erase(at);
    } else {
      ++at;
    }
  }
  reading.cancelled = reading.cancelled || holdsZeroGroup(seeded_, reading.parts);
}

const Exploration::Reading &Exploration::memberReading(NodeId member) {
  if (memberReadings_.size() <= member.value) {
    memberReadings_.resize(member.value + 1);
  }
  auto &known = memberReadings_[member.value];
  if (!known) {
    const ENode &node = seeded_.graph->node(member);
    Reading reading;
    read(node.term, node.scope, std::nullopt, math::Rational(1), reading, true);
    known = std::move(reading);
  }
  return *known;
}

mlir::FailureOr<std::optional<normalize::TermId>> Exploration::adds(ClassId cls, normalize::TermId right,
                                                                    const normalize::Env &env) {
  MARBLE_CHECK(added, addsAMember(cls, right, env));
  if (!*added || **added != right) {
    // The spelling is the class's: a later reading of it finds the class (whatever the order rules ran in).
    seeded_.graph->alias(right, env, cls);
  }
  return added;
}

mlir::FailureOr<std::optional<normalize::TermId>>
Exploration::withoutZeroParts(normalize::TermId t, const normalize::Env &env, bool root,
                              std::map<std::uint32_t, std::optional<normalize::TermId>> &known) {
  return Traversal<mlir::FailureOr<std::optional<normalize::TermId>>>::run(
      marble::visit(&Exploration::withoutZeroPartsStep, this, t, env, root, known));
}

Traversal<mlir::FailureOr<std::optional<normalize::TermId>>>
Exploration::withoutZeroPartsStep(normalize::TermId t, normalize::Env env, bool root,
                                  std::map<std::uint32_t, std::optional<normalize::TermId>> &known) {
  using Spelling = std::optional<normalize::TermId>;
  if (const auto read = known.find(t.value); read != known.end()) {
    co_return read->second;
  }
  auto &terms = *seeded_.terms;
  const EGraph &graph = *seeded_.graph;
  const normalize::Term &term = terms.at(t);
  const auto scale =
      term.kind == normalize::Kind::scale ? rationalConstant(seeded_.queries->formulas(), term.formula) : std::nullopt;
  if (!root) {
    if (const auto held = graph.classOf(t, env)) {
      const ClassId k = graph.find(*held);
      if (isZeroClass(seeded_, k)) {
        co_return known.emplace(t.value, Spelling()).first->second;
      }
      if (term.kind != normalize::Kind::add && !scale) {
        co_return known.emplace(t.value, Spelling(t)).first->second;
      }
    }
  }
  if (scale && scale->is_zero()) {
    co_return known.emplace(t.value, Spelling()).first->second;
  }
  MARBLE_CO_CHECK_OK(terms.chargeOperands(term.operands.size()));
  const normalize::OperandEnvs operands(terms, term, env);
  llvm::SmallVector<normalize::TermId, 2> kept;
  bool changed = false;
  for (std::size_t i = 0; i < term.operands.size(); ++i) {
    MARBLE_CO_CHECK(operand, co_await marble::visit(&Exploration::withoutZeroPartsStep, this, term.operands[i],
                                                    operands.at(i), false, known));
    if (!*operand) {
      if (term.kind != normalize::Kind::add) {
        co_return known.emplace(t.value, Spelling()).first->second; // a factor, a body, a scaled matrix that is zero
      }
      changed = true;
      continue;
    }
    changed = changed || **operand != term.operands[i];
    kept.push_back(**operand);
  }
  Spelling result = t;
  if (kept.empty() && !term.operands.empty()) {
    result = std::nullopt; // a sum whose every operand is zero; a term with no operand (a comprehension) is kept
  } else if (kept.size() == 1 && term.kind == normalize::Kind::add) {
    result = kept.front();
  } else if (changed) {
    normalize::Term rebuilt = term;
    rebuilt.operands = std::move(kept);
    MARBLE_CO_CHECK(made, seeded_.terms->make(std::move(rebuilt)));
    result = *made;
  }
  co_return known.emplace(t.value, result).first->second;
}

mlir::FailureOr<std::optional<normalize::TermId>> Exploration::addsAMember(ClassId cls, normalize::TermId written,
                                                                           const normalize::Env &env) {
  using Spelling = std::optional<normalize::TermId>;
  EGraph &graph = *seeded_.graph;
  const ClassId owner = graph.find(cls);
  normalize::TermId right = written; // what is added: the right side, or its spelling without its zero parts
  if (graph.classOf(right, env)) {
    return Spelling(right); // a class of the graph: a merge
  }
  Reading reading;
  read(right, env, owner, math::Rational(1), reading, true);
  settle(reading);
  MARBLE_CHECK_OK(seeded_.terms->chargeOperands(reading.parts.size() + 1));
  if (!reading.own.is_zero()) {
    if (reading.own == math::Rational(1) && !reading.fresh && !reading.dropped && !reading.cancels()) {
      recordZeroGroup(seeded_, reading.parts); // x = x + R: R is the zero matrix
    }
    return Spelling();
  }
  if (reading.cancels()) {
    return Spelling();
  }
  if (reading.dropped) {
    std::map<std::uint32_t, Spelling> known;
    MARBLE_CHECK(without, withoutZeroParts(right, env, true, known));
    if (!*without) { // nothing remains: the class is the zero matrix
      markZeroClass(seeded_, owner);
      return Spelling();
    }
    if (**without == right) {
      return Spelling(); // a zero part that cannot be left out of its spelling: nothing is added
    }
    right = **without;
    if (graph.classOf(right, env)) {
      return Spelling(right); // the matrix is a class of the graph: a merge
    }
    // What is compared with the members from here on is the spelling that would be added, its parts and its count of
    // occurrences: not those of the spelling with the zero parts, whose zero terms (and the wrappers around them) are
    // counted as parts the added spelling does not have.
    reading = Reading();
    read(right, env, owner, math::Rational(1), reading, true);
    settle(reading);
  }
  const auto kind = seeded_.terms->at(right).kind;
  if (kind == normalize::Kind::add) {
    // A sum of the classes a member sums, in another order, is that member.
    const normalize::Term &sum = seeded_.terms->at(right);
    const normalize::OperandEnvs operands(*seeded_.terms, sum, env);
    std::vector<std::uint32_t> summands;
    for (std::size_t i = 0; i < sum.operands.size(); ++i) {
      const auto known = graph.classOf(sum.operands[i], operands.at(i));
      if (!known) {
        summands.clear();
        break;
      }
      summands.push_back(graph.find(*known).value);
    }
    if (!summands.empty()) {
      marble::sort(summands);
      for (const NodeId member : graph.nodes(owner)) {
        const ENode &node = graph.node(member);
        if (node.kind != normalize::Kind::add || node.children.size() != summands.size()) {
          continue;
        }
        std::vector<std::uint32_t> held;
        held.reserve(node.children.size());
        for (const ClassId child : node.children) {
          held.push_back(graph.find(child).value);
        }
        marble::sort(held);
        if (held == summands) {
          return Spelling();
        }
      }
    }
  }
  if (reading.fresh || (kind != normalize::Kind::add && kind != normalize::Kind::scale)) {
    return Spelling(right);
  }
  std::optional<Combination> nearest; // the right side less the member nearest to it
  for (const NodeId member : graph.nodes(owner)) {
    const auto memberKind = graph.node(member).kind;
    if (memberKind != normalize::Kind::add && memberKind != normalize::Kind::scale) {
      continue;
    }
    const Reading &held = memberReading(member);
    if (held.fresh || held.parts.empty()) {
      continue;
    }
    Combination difference = reading.parts;
    bool holdsOwner = false;
    for (const auto &[part, coefficient] : held.parts) {
      const ClassId k = graph.find(ClassId{part});
      holdsOwner = holdsOwner || k == owner;
      difference[k.value] -= coefficient;
    }
    MARBLE_CHECK_OK(seeded_.terms->chargeOperands(held.parts.size() + 1));
    if (holdsOwner) {
      continue;
    }
    std::erase_if(difference, [](const auto &entry) { return entry.second.is_zero(); });
    // The member's combination, written with fewer parts: the right side writes the same classes with more of them
    // (some cancelling, or one split into copies), a spelling a reader would read again into ever longer ones.
    if (difference.empty() && held.occurrences < reading.occurrences) {
      return Spelling();
    }
    if (!nearest || difference.size() < nearest->size()) {
      nearest = std::move(difference);
    }
  }
  if (!nearest || nearest->empty()) {
    return Spelling(right); // a regrouping of a member, or no member to compare with
  }
  if (nearest->size() == 2 && nearest->begin()->second == -nearest->rbegin()->second &&
      graph.merge(ClassId{nearest->begin()->first}, ClassId{nearest->rbegin()->first})) {
    return Spelling(right); // one class in place of another: one matrix
  }
  recordZeroGroup(seeded_, *nearest);
  // The right side is the member plus the group when it holds the group as it stands.
  const bool memberPlusGroup = llvm::all_of(*nearest, [&](const auto &entry) {
    const auto held = reading.parts.find(entry.first);
    return held != reading.parts.end() && held->second == entry.second;
  });
  return memberPlusGroup ? Spelling() : Spelling(right);
}

mlir::FailureOr<bool> Exploration::dropZeroParts() {
  EGraph &graph = *seeded_.graph;
  bool changed = false;
  while (zerosSwept_ < seeded_.zeroLog.size() && !atNodeLimit()) {
    const ClassId zero = graph.find(ClassId{seeded_.zeroLog[zerosSwept_++]});
    std::vector<NodeId> users;
    for (const NodeId user : graph.users(zero)) {
      users.push_back(user);
    }
    for (const NodeId user : users) {
      const ClassId owner = graph.classOf(user);
      const ENode member = graph.node(user); // publishing can relocate it
      if (isZeroClass(seeded_, owner) || member.kind != normalize::Kind::add) {
        continue;
      }
      MARBLE_CHECK_OK(attempt("zero parts", [&]() -> mlir::LogicalResult {
        std::map<std::uint32_t, std::optional<normalize::TermId>> known;
        MARBLE_CHECK(without, withoutZeroParts(member.term, member.scope, true, known));
        if (!*without) {
          markZeroClass(seeded_, owner);
          changed = true;
          return mlir::success();
        }
        if (**without == member.term) {
          return mlir::success();
        }
        const std::size_t before = graph.nodeCount();
        MARBLE_CHECK(adds, this->adds(owner, **without, member.scope));
        if (*adds) {
          MARBLE_CHECK_OK(addTo(graph.classOf(user), **adds, member.scope));
        }
        changed = changed || graph.nodeCount() != before || (*adds).has_value();
        return mlir::success();
      }));
    }
  }
  return changed;
}

void Exploration::joined(ClassId keep, ClassId gone) {
  zeroClassesJoined(seeded_, keep, gone);
  const EGraph &graph = *seeded_.graph;
  for (const NodeId member : graph.nodes(keep)) {
    const ENode &node = graph.node(member);
    if (!llvm::any_of(node.children, [&](ClassId child) { return graph.find(child) == keep; })) {
      continue;
    }
    if (node.kind == normalize::Kind::add) { // x = x + R: R is the zero matrix
      Reading reading;
      read(node.term, node.scope, keep, math::Rational(1), reading, true);
      settle(reading);
      if (reading.own == math::Rational(1) && !reading.fresh && !reading.dropped && !reading.cancels()) {
        recordZeroGroup(seeded_, reading.parts);
      }
    } else if (node.kind == normalize::Kind::scale) { // x = c·x, c ≠ 1: x is the zero matrix
      const auto c = rationalConstant(seeded_.queries->formulas(), seeded_.terms->at(node.term).formula);
      if (c && *c != math::Rational(1)) {
        markZeroClass(seeded_, keep);
      }
    }
  }
}

} // namespace marble::saturate
