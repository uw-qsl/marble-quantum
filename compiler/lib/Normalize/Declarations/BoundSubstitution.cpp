#include "Normalize/Declarations/Matching.h"
#include "marble/Support/Check.h"

#include "Normalize/RuleReads.h"
#include "marble/math/Rewrite.h"
#include "llvm/ADT/DenseMap.h"

namespace marble::normalize::declaration {
namespace {

// A factor a pin changed that is an index power of a literal whose exponent may now be negative can use the number
// power it equals where the pin's guard holds, the diagonal classes' form (Σ k. [k = i − 1]·2^k is
// [0 <= i − 1]·2.0^(i − 1)). A power inside another operation stays an index power, whose value under the false guard
// is its convention. Prove nonnegativity before substitution with the bound index in its range.
mlir::FailureOr<math::ExprId> asNumberPower(Queries &queries, const normalize::Term &comp, const Env &env,
                                            const Env &boundEnv, math::ExprId original, math::ExprId f) {
  const math::Formula power = math::node(queries.formulas(), f);
  if (power.op != math::FormulaOp::pow || math::sort(queries.formulas(), f) != math::Sort::index) {
    return f;
  }
  const math::Formula base = math::node(queries.formulas(), power.args[0]);
  if (base.op != math::FormulaOp::integer) {
    return f;
  }
  const auto natural = queries.atLeastZero(comp, env, power.args[1]);
  MARBLE_CHECK_OK(natural);
  if (natural.value_or(false)) {
    return f;
  }
  const auto &before = math::node(queries.formulas(), original);
  if (before.op != math::FormulaOp::pow) {
    return f;
  }
  MARBLE_CHECK(onDomain, queries.atLeastZero(comp, boundEnv, before.args[1]));
  if (!*onDomain) {
    return f;
  }
  FormulaBuilder make(queries);
  MARBLE_CHECK(number, make.formula(math::Formula{.op = math::FormulaOp::rational, .number = base.number}));
  return make.formula(math::Formula{.op = math::FormulaOp::pow, .args = {*number, power.args[1]}});
}

mlir::FailureOr<math::ExprId> substitute(Queries &queries, math::ExprId value, std::string_view index,
                                         math::ExprId image);

// Substitute the pin chosen by the nearest enclosing subformula that reads an axis. Memoize the result for each
// incoming pin, since the same subformula can occur on both sides and its free variables are shared.
class SideSubstitution {
public:
  SideSubstitution(Queries &queries, const normalize::Term &entry, const Env &env, std::string_view name,
                   math::ExprId rowPin, math::ExprId columnPin)
      : queries_(queries), entry_(entry), env_(env), name_(name), pins_{rowPin, columnPin} {}

  mlir::FailureOr<math::ExprId> apply(math::ExprId root) {
    llvm::SmallVector<Frame> pending{{.value = root}};
    while (!pending.empty()) {
      Frame &frame = pending.back();
      const auto key = position(frame.value, frame.column);
      if (replaced_.contains(key)) {
        pending.pop_back();
        continue;
      }
      if (!frame.formula) {
        if (!names(frame.value)) {
          replaced_.try_emplace(key, frame.value);
          pending.pop_back();
          continue;
        }
        frame.formula = math::node(queries_.formulas(), frame.value);
        if (frame.formula->op == math::FormulaOp::variable && frame.formula->bound == 0) {
          MARBLE_CHECK(value, substitute(queries_, frame.value, name_, pins_[static_cast<std::size_t>(frame.column)]));
          replaced_.try_emplace(key, *value);
          pending.pop_back();
          continue;
        }
        frame.innerColumn = frame.column;
        if (math::sort(queries_.formulas(), frame.value) != math::Sort::tuple) {
          MARBLE_CHECK(reading, queries_.reading(entry_, env_, frame.value));
          if (*reading != math::Reading::closed) {
            frame.innerColumn = *reading == math::Reading::column_only;
          }
        }
      }
      if (frame.next < frame.formula->args.size()) {
        math::ExprId &argument = frame.formula->args[frame.next];
        const auto found = replaced_.find(position(argument, frame.innerColumn));
        if (found == replaced_.end()) {
          pending.push_back({.value = argument, .column = frame.innerColumn});
        } else {
          frame.changed = frame.changed || found->second != argument;
          argument = found->second;
          ++frame.next;
        }
        continue;
      }
      FormulaBuilder make(queries_);
      MARBLE_CHECK(value, frame.changed ? make.formula(std::move(*frame.formula)) : frame.value);
      replaced_.try_emplace(key, *value);
      pending.pop_back();
    }
    return replaced_.at(position(root, false));
  }

private:
  struct Frame {
    math::ExprId value;
    bool column = false;
    std::optional<math::Formula> formula;
    std::size_t next = 0;
    bool innerColumn = false;
    bool changed = false;
  };

  static std::uint64_t position(math::ExprId value, bool columnPin) {
    return (std::uint64_t{value.value()} << 1U) | static_cast<std::uint64_t>(columnPin);
  }

  bool names(math::ExprId root) {
    llvm::SmallVector<std::pair<math::ExprId, bool>> pending{{root, false}};
    while (!pending.empty()) {
      auto &[value, visited] = pending.back();
      if (named_.contains(value.value())) {
        pending.pop_back();
        continue;
      }
      const auto &formula = math::node(queries_.formulas(), value);
      if (!visited) {
        visited = true;
        for (const auto child : formula.args) {
          if (!named_.contains(child.value())) {
            pending.emplace_back(child, false);
          }
        }
        continue;
      }
      bool readsIndex = formula.op == math::FormulaOp::variable && formula.bound == 0 && formula.name == name_;
      for (const auto child : formula.args) {
        readsIndex = readsIndex || named_.at(child.value());
      }
      named_.try_emplace(value.value(), readsIndex);
      pending.pop_back();
    }
    return named_.at(root.value());
  }

  Queries &queries_;
  const normalize::Term &entry_;
  const Env &env_;
  std::string_view name_;
  std::array<math::ExprId, 2> pins_;
  llvm::DenseMap<std::uint64_t, math::ExprId> replaced_;
  llvm::DenseMap<std::uint32_t, bool> named_;
};

mlir::FailureOr<math::ExprId> substitute(Queries &queries, math::ExprId value, std::string_view index,
                                         math::ExprId image) {
  const std::array replacement = {math::Substitution{.name = std::string(index), .image = image}};
  return queries.answered(math::substitute(queries.formulas(), value, replacement, queries.dialect().getBudget()));
}

} // namespace

Formula substitute(const Formula &rest, const Index &index, const Formula &value) {
  const auto &pin = *FrameworkAccess::expression(value);
  const auto &source = *FrameworkAccess::expression(rest);
  auto *active = pin.scope ? pin.scope : scopeOf(FrameworkAccess::expression(rest));
  if (!active) {
    active = FrameworkAccess::currentScope();
  }
  const auto &boundIndex = FrameworkAccess::expression(index)->index;
  if (!active || !boundIndex) {
    return {};
  }
  Scope &scope = *active;
  const auto &bound = *boundIndex;
  const auto replacement = valueOf(scope, value);
  if (!replacement) {
    return {};
  }
  const auto image = *replacement;
  Queries &queries = scope.queries;
  if (pin.boundFormulas().empty() || source.form != Form::formula || !source.operands.empty()) {
    const auto formula = valueOf(scope, rest);
    const auto replaced = formula ? scope.answer(substitute(queries, *formula, bound.name, image)) : std::nullopt;
    return replaced ? readFormula(scope, *replaced) : Formula{};
  }
  const auto &entry = scope.entry();
  Env inner = scope.env;
  inner.push_back({.name = bound.name, .shape = bound.shape});
  std::optional<SideSubstitution> bySide;
  if (pin.otherPin) {
    bySide.emplace(queries, entry, inner, bound.name, pin.primaryPinOnColumn ? *pin.otherPin : image,
                   pin.primaryPinOnColumn ? image : *pin.otherPin);
  }
  llvm::SmallVector<math::ExprId> factors;
  for (const auto &part : source.boundFormulas()) {
    const bool isPin = queries.pinOn(part.value, bound.name, bound.shape.getSizes().size()).has_value();
    auto replaced =
        scope.answer(bySide && !isPin ? bySide->apply(part.value) : substitute(queries, part.value, bound.name, image));
    if (replaced && *replaced != part.value) {
      replaced = scope.answer(asNumberPower(queries, entry, scope.env, inner, part.value, *replaced));
      if (replaced) {
        replaced = scope.answer(solvedPin(queries, entry, scope.env, *replaced));
      }
    }
    if (!replaced) {
      break;
    }
    factors.push_back(*replaced);
  }
  return writtenFactors(scope, factors);
}

} // namespace marble::normalize::declaration
