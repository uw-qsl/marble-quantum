#pragma once

// The helpers of the weight's totals (AnchoredWeight.cpp): formulas made without a diagnostic, what a formula does in
// one variable (its period), and from where on it does it (Eventually).

#include <map>
#include <string>

#include "Construct/Anchored.h"
#include "marble/math/Rewrite.h"
#include "marble/math/TraversalFrame.h"

namespace marble::construct::weight_forms {

using math::ExprId;
using math::FormulaOp;
using math::Integer;

// Formulas made without a diagnostic: an error is none (the weighted leaf is then not made).
class Make {
public:
  explicit Make(MatchContext &cx) : fs_(cx.queries.formulas()), budget_(cx.queries.dialect().getBudget()) {}

  std::optional<ExprId> node(math::Formula f) {
    std::expected<ExprId, math::Error> made = math::formula(fs_, std::move(f), budget_);
    return made ? std::optional(*made) : std::nullopt;
  }
  std::optional<ExprId> integer(const math::Integer &v) {
    return node(math::Formula{.op = FormulaOp::integer, .number = math::Rational(v)});
  }
  std::optional<ExprId> binary(FormulaOp op, ExprId a, ExprId b) {
    return node(math::Formula{.op = op, .args = {a, b}});
  }
  std::optional<ExprId> sum(ExprId body, const std::string &var, ExprId size) {
    std::expected<ExprId, math::Error> bound = math::abstract(fs_, body, var, budget_);
    return bound ? node(math::Formula{.op = FormulaOp::sum, .args = {*bound}, .shape = {size}}) : std::nullopt;
  }

private:
  math::Formulas &fs_;
  const math::Budget &budget_;
};

// What a formula does in one variable, each node once.
class Behaviour {
public:
  Behaviour(const math::Formulas &fs, std::string var, std::uint64_t limit)
      : fs_(fs), var_(std::move(var)), limit_(limit) {}

  // An integer polynomial in the variable (and the parameters): its value shifted by m changes by a multiple of m.
  bool polynomial(ExprId root) {
    if (const auto found = polynomial_.find(root.value()); found != polynomial_.end()) {
      return found->second; // read before: no walk
    }
    using Frame = TraversalFrame<ExprId, bool>; // formulas nested at any depth, each node once
    return Frame::run(root, [&](ExprId e) -> Frame {
      if (const auto found = polynomial_.find(e.value()); found != polynomial_.end()) {
        co_return found->second;
      }
      const math::Formula &f = math::node(fs_, e);
      bool out = false;
      if (f.op == FormulaOp::variable) {
        out = f.name == var_ && f.bound == 0 && f.path.empty();
      } else if (f.op == FormulaOp::integer || f.op == FormulaOp::param) {
        out = true;
      } else if (f.op == FormulaOp::add || f.op == FormulaOp::sub || f.op == FormulaOp::mul || f.op == FormulaOp::neg) {
        out = true;
        for (const ExprId a : f.args) {
          if (!co_await a) {
            out = false;
            break;
          }
        }
      }
      polynomial_.emplace(e.value(), out);
      co_return out;
    });
  }

  // The period of e in the variable by its form: every use of the variable inside (an integer polynomial in it) mod m
  // for a literal m, the period then m, and the rest a function of such parts (their least common multiple): hz[p mod
  // 10] has period 10, ((137p² + 59p + 11) mod 101)/101 − 1/2 has period 101. 1 for a formula that does not read the
  // variable; none where its use is another, or the period passes the cap.
  std::optional<Integer> period(ExprId e) {
    if (const auto found = period_.find(e.value()); found != period_.end()) {
      return found->second; // read before: no walk
    }
    return Traversal<std::optional<Integer>>::run(marble::visit(&Behaviour::periodStep, this, e));
  }

private:
  // period's step on the shared frames, and the period made from the arguments': formulas nested at any depth
  Traversal<std::optional<Integer>> periodStep(ExprId e) {
    if (const auto found = period_.find(e.value()); found != period_.end()) {
      co_return found->second;
    }
    std::optional<Integer> out = co_await marble::visit(&Behaviour::computeStep, this, e);
    period_.emplace(e.value(), out);
    co_return out;
  }
  Traversal<std::optional<Integer>> computeStep(ExprId e) {
    const math::Formula &f = math::node(fs_, e);
    if (f.op == FormulaOp::variable) {
      co_return f.name == var_ ? std::nullopt : std::optional(Integer(1));
    }
    if (f.op == FormulaOp::sum || f.op == FormulaOp::prod || f.op == FormulaOp::conditional) {
      co_return std::nullopt; // a binder: not read here
    }
    if (f.op == FormulaOp::mod && polynomial(f.args[0])) {
      const math::Formula &m = math::node(fs_, f.args[1]);
      if (m.op == FormulaOp::integer && m.number.sign() > 0 && m.number.is_integer() &&
          !math::count_of(m.number.numerator()).exceeds(limit_)) {
        co_return m.number.numerator();
      }
    }
    Integer out(1);
    for (const ExprId a : f.args) {
      const std::optional<Integer> inner = co_await marble::visit(&Behaviour::periodStep, this, a);
      if (!inner) {
        co_return std::nullopt;
      }
      out = math::lcm(out, *inner);
      if (math::count_of(out).exceeds(limit_)) {
        co_return std::nullopt;
      }
    }
    co_return out;
  }

  const math::Formulas &fs_;
  std::string var_;
  std::uint64_t limit_;
  std::map<std::uint32_t, bool> polynomial_;
  std::map<std::uint32_t, std::optional<Integer>> period_;
};

// A formula's values in one variable v ≥ 0 by its form: periodic with a literal period p from a literal threshold T
// on (f(v + p) = f(v) for v ≥ T), each node once. (−1)^e for an integer polynomial e (in the indices and the
// parameters) has p = 2; poly mod m (such a polynomial, m a literal), p = m; a comparison of v itself with an integer
// literal c ([v == c], [v < c], …), T = the first value from which it no longer changes (c + 1, or c for [v < c] and [v
// >= c]); a formula that does not read v, T = 0 and p = 1; any other node whose arguments all have such a form, the
// largest T and the least common multiple of the periods. none for any other use of v, or where T or p passes the cap.
// Example: (−1)^(x + y)·[x == 0] in x has T = 1, p = 2.
struct Pattern {
  Integer threshold;
  Integer period;
};
class Eventually {
public:
  Eventually(const math::Formulas &fs, std::string var, std::uint64_t limit)
      : fs_(fs), var_(std::move(var)), limit_(limit) {}

  std::optional<Pattern> pattern(ExprId e) {
    if (const auto found = memo_.find(e.value()); found != memo_.end()) {
      return found->second; // read before: no walk
    }
    return Traversal<std::optional<Pattern>>::run(marble::visit(&Eventually::patternStep, this, e));
  }

private:
  [[nodiscard]] bool isVar(ExprId e) const {
    const math::Formula &f = math::node(fs_, e);
    return f.op == FormulaOp::variable && f.name == var_ && f.bound == 0 && f.path.empty();
  }
  // An integer polynomial in the indices and the parameters (each an integer): its value shifted by m in v changes by
  // a multiple of m
  bool integerPolynomial(ExprId root) {
    if (const auto found = integer_.find(root.value()); found != integer_.end()) {
      return found->second; // read before: no walk
    }
    using Frame = TraversalFrame<ExprId, bool>; // formulas nested at any depth, each node once
    return Frame::run(root, [&](ExprId e) -> Frame {
      if (const auto found = integer_.find(e.value()); found != integer_.end()) {
        co_return found->second;
      }
      const math::Formula &f = math::node(fs_, e);
      bool out = false;
      if (f.op == FormulaOp::variable) {
        out = f.bound == 0 && f.path.empty();
      } else if (f.op == FormulaOp::integer || f.op == FormulaOp::param) {
        out = true;
      } else if (f.op == FormulaOp::add || f.op == FormulaOp::sub || f.op == FormulaOp::mul || f.op == FormulaOp::neg) {
        out = true;
        for (const ExprId a : f.args) {
          if (!co_await a) {
            out = false;
            break;
          }
        }
      }
      integer_.emplace(e.value(), out);
      co_return out;
    });
  }
  [[nodiscard]] std::optional<Integer> literal(ExprId e) const {
    const math::Formula &f = math::node(fs_, e);
    return f.op == FormulaOp::integer && f.number.is_integer() ? std::optional(f.number.numerator()) : std::nullopt;
  }
  // [v op c] with v the variable on either side and c an integer literal: the threshold from which it is constant
  [[nodiscard]] std::optional<Pattern> comparison(const math::Formula &f) const {
    const bool left = isVar(f.args[0]);
    const std::optional<Integer> c = literal(f.args[left ? 1 : 0]);
    if (!(left || isVar(f.args[1])) || !c) {
      return std::nullopt;
    }
    // the value from which [v op c] is constant: past c for == and != and for v > c, v ≤ c (or c ≥ v, c < v), at c for
    // v < c and v ≥ c (or c > v, c ≤ v)
    const bool atC =
        left ? (f.op == FormulaOp::lt || f.op == FormulaOp::ge) : (f.op == FormulaOp::gt || f.op == FormulaOp::le);
    const Integer from = atC ? *c : *c + Integer(1);
    return Pattern{.threshold = from.sign() > 0 ? from : Integer(0), .period = Integer(1)};
  }

  // pattern's step on the shared frames, and the pattern made from the arguments': formulas nested at any depth
  Traversal<std::optional<Pattern>> patternStep(ExprId e) {
    if (const auto found = memo_.find(e.value()); found != memo_.end()) {
      co_return found->second;
    }
    std::optional<Pattern> out = co_await marble::visit(&Eventually::computeStep, this, e);
    if (out && (math::count_of(out->threshold).exceeds(limit_) || math::count_of(out->period).exceeds(limit_))) {
      out = std::nullopt;
    }
    memo_.emplace(e.value(), out);
    co_return out;
  }
  Traversal<std::optional<Pattern>> computeStep(ExprId e) {
    const math::Formula &f = math::node(fs_, e);
    if (f.op == FormulaOp::variable) {
      co_return isVar(e) ? std::nullopt : std::optional(Pattern{.threshold = Integer(0), .period = Integer(1)});
    }
    if (f.op == FormulaOp::sum || f.op == FormulaOp::prod || f.op == FormulaOp::conditional) {
      co_return std::nullopt; // a binder: not read here
    }
    if (f.op == FormulaOp::pow && f.args.size() == 2 && literal(f.args[0]) == Integer(-1) &&
        integerPolynomial(f.args[1])) {
      co_return Pattern{.threshold = Integer(0), .period = Integer(2)};
    }
    if (f.op == FormulaOp::mod && f.args.size() == 2 && integerPolynomial(f.args[0])) {
      const std::optional<Integer> m = literal(f.args[1]);
      if (m && m->sign() > 0) {
        co_return Pattern{.threshold = Integer(0), .period = *m};
      }
    }
    if ((f.op == FormulaOp::eq || f.op == FormulaOp::ne || f.op == FormulaOp::lt || f.op == FormulaOp::le ||
         f.op == FormulaOp::gt || f.op == FormulaOp::ge) &&
        f.args.size() == 2) {
      if (const std::optional<Pattern> p = comparison(f)) {
        co_return p;
      }
    }
    Pattern out{.threshold = Integer(0), .period = Integer(1)};
    for (const ExprId a : f.args) {
      const std::optional<Pattern> inner = co_await marble::visit(&Eventually::patternStep, this, a);
      if (!inner) {
        co_return std::nullopt;
      }
      out.threshold = out.threshold < inner->threshold ? inner->threshold : out.threshold;
      out.period = math::lcm(out.period, inner->period);
      if (math::count_of(out.period).exceeds(limit_)) {
        co_return std::nullopt;
      }
    }
    co_return out;
  }

  const math::Formulas &fs_;
  std::string var_;
  std::uint64_t limit_;
  std::map<std::uint32_t, bool> integer_;
  std::map<std::uint32_t, std::optional<Pattern>> memo_;
};

} // namespace marble::construct::weight_forms
