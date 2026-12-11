// Exact decisions about expressions that read an algebraic number (ExactAlgebraic.h): the expression as one qqbar,
// built operation by operation, each question a recipe of its own (detail::decided_within), so that equality, sign and
// order are exact (the ball enclosures never prove that two values are equal). Each operation is charged before it
// runs, by the degrees and heights of its operands (Cost.h); past the decision's limit, nullopt: the safe branch.

#include "ExactAlgebraic.h"

#include <algorithm>
#include <set>
#include <vector>

#include "Cost.h"
#include "Metered.h"

namespace marble::math {

// An operation charged to the decision it is made in, false past its limit.
bool ExactExprs::Algebraic::afford(SaturatingCount ops) {
  return detail::meter_of(x.context()).spend_ops(ops, "an algebraic number's exact arithmetic").has_value();
}

bool ExactExprs::Algebraic::reads(XId c, Feature feature) {
  auto &readers = readers_[feature];
  const auto matches = [&](const Node &n) {
    switch (feature) {
    case Feature::algebraic_node:
      return n.op == XOp::algebraic;
    case Feature::sine_or_cosine:
      return n.op == XOp::cos || n.op == XOp::sin;
    case Feature::rational_power:
      return n.op == XOp::pow && x.node(n.args[1]).op == XOp::number;
    case Feature::fractional_power:
      if (const auto exponent = n.op == XOp::pow ? x.rational(n.args[1]) : std::nullopt) {
        return !exponent->is_integer();
      }
      return false;
    case Feature::root_of_unity:
      return n.op == XOp::root;
    case Feature::quotient:
      return n.op == XOp::quotient;
    case Feature::logarithm:
      return n.op == XOp::log;
    }
    return false;
  };
  // each node once, children first, on a stack of its own: a deep graph is no recursion
  if (readers.size() < x.size()) {
    readers.resize(x.size(), -1);
  }
  std::vector<std::pair<XId, std::size_t>> stack{{c, 0}};
  while (!stack.empty()) {
    const XId at = stack.back().first;
    if (readers[at.value] >= 0) {
      stack.pop_back();
      continue;
    }
    const Node &n = x.node(at);
    if (matches(n)) {
      readers[at.value] = 1;
      stack.pop_back();
      continue;
    }
    if (stack.back().second < n.args.size()) {
      const XId child = n.args[stack.back().second++];
      if (readers[child.value] < 0) {
        stack.emplace_back(child, 0);
      }
      continue;
    }
    readers[at.value] = std::ranges::any_of(n.args, [&](XId a) { return readers[a.value] > 0; }) ? 1 : 0;
    stack.pop_back();
  }
  return readers[c.value] > 0;
}

const Qqbar *ExactExprs::Algebraic::value_of(std::uint32_t entry) {
  Entry &e = entries_[entry];
  if (e.known) {
    return &e.value;
  }
  qqbar_srcptr root = entries_[e.source].value.get();
  if (!afford(detail::algebraic_binary_ops(degree_of(root), degree_of(root), height_of(root), height_of(root)))) {
    return nullptr;
  }
  Qqbar v;
  if (e.kind == Kind::re) {
    qqbar_re(v.get(), root);
  } else if (e.kind == Kind::im) {
    qqbar_im(v.get(), root);
  } else {
    qqbar_abs2(v.get(), root);
  }
  e.value = std::move(v);
  e.known = true;
  return &e.value;
}

std::optional<bool> ExactExprs::Algebraic::is_zero(XId c) {
  using Walk = TraversalFrame<XId, std::optional<bool>>;
  return Walk::run(c, [this](XId value) -> Walk {
    if (!reads(value)) {
      co_return std::nullopt;
    }
    const MeterScope scope(x.context(), ScopeKind::decision, x.context().budget().decision_steps);
    if (scope.refusal()) {
      co_return std::nullopt;
    }
    const Node &n = x.node(value);
    std::optional<bool> answer;
    // arctan is zero exactly when its argument is, including after multiplication by a nonzero rational.
    if (n.op == XOp::atan) {
      answer = co_await n.args[0];
    } else if (n.op == XOp::mul && n.args.size() == 2 && x.node(n.args[0]).op == XOp::number &&
               x.node(n.args[1]).op == XOp::atan) {
      answer = co_await x.node(n.args[1]).args[0];
    } else if (const auto number = exact(value)) {
      answer = qqbar_is_zero(number->get()) != 0;
    }
    co_return scope.refusal() ? std::nullopt : answer;
  });
}

std::optional<Qqbar> ExactExprs::Algebraic::phase_value(XId c) {
  return evaluate({.value = c, .operation = Evaluation::phase});
}

// The sum's terms through nested and shared sums (a Walsh transform's butterflies) and number factors, like terms
// collected; the least work of the products checked as each angle is met (each e^(iφ) of degree 2 at least: an angle
// in πQ is folded by its form), so that a Walsh angle of 2^W terms is declined after a few of them, nothing made.
std::optional<ExactExprs::Algebraic::PhaseTerms> ExactExprs::Algebraic::phase_terms(XId c) {
  std::map<std::pair<std::uint32_t, std::uint32_t>, Rational> collected; // by (op, argument)
  PhaseTerms out;
  SaturatingCount least(0);
  SaturatingCount degree(1);
  struct Summand {
    XId value;
    const Rational *coefficient;
  };
  using Collect = TraversalFrame<Summand, bool>;
  const Rational unit(1);
  const bool complete = Collect::run(Summand{.value = c, .coefficient = &unit}, [&](Summand summand) -> Collect {
    const auto [value, coefficient] = summand;
    const Node &n = x.node(value);
    if (n.op == XOp::add) {
      for (const XId operand : n.args) {
        if (!(co_await Summand{.value = operand, .coefficient = coefficient})) {
          co_return false;
        }
      }
      co_return true;
    }
    if (n.op == XOp::mul && n.args.size() == 2 && x.node(n.args[0]).op == XOp::number) {
      const Rational scaled = *coefficient * x.node(n.args[0]).number;
      co_return co_await Summand{.value = n.args[1], .coefficient = &scaled};
    }
    if (n.op == XOp::pi) {
      out.pi += *coefficient;
      co_return true;
    }
    if (n.op != XOp::acos && n.op != XOp::atan && n.op != XOp::arg) {
      co_return false;
    }
    const auto [at, fresh] = collected.try_emplace({static_cast<std::uint32_t>(n.op), n.args[0].value}, Rational(0));
    at->second += *coefficient;
    if (fresh) {
      least = least + detail::algebraic_binary_ops(degree, SaturatingCount(2), 1, 1);
      degree = degree * 2;
    }
    if (!x.context().affords_ops(least)) {
      (void)detail::meter_of(x.context()).work_refusal("an exact angle's algebraic phase");
      co_return false;
    }
    co_return true;
  });
  if (!complete) {
    return std::nullopt;
  }
  for (const auto &[key, k] : collected) {
    if (!k.is_zero()) {
      out.angles.push_back(PhaseTerm{.k = k, .op = static_cast<XOp>(key.first), .arg = XId{key.second}});
    }
  }
  return out;
}

// e^(iφ) of one angle φ of its argument a, a value qqbar holds: a + i·√(1 − a²) for arccos (|a| ≤ 1),
// (1 + i·a)/√(1 + a²) for arctan (a real), a/|a| for arg (1 at 0, arg 0 being 0). Each operation is charged before
// it runs; nullopt past the limit or off the angle's domain.
std::optional<Qqbar> ExactExprs::Algebraic::unit_phase(XOp op, const Qqbar &a) {
  const auto binary = [&](const Qqbar &u, const Qqbar &v) {
    return afford(
        detail::algebraic_binary_ops(degree_of(u.get()), degree_of(v.get()), height_of(u.get()), height_of(v.get())));
  };
  Qqbar one;
  qqbar_one(one.get());
  Qqbar e;
  if (op == XOp::arg) {
    if (qqbar_is_zero(a.get()) != 0) {
      return one;
    }
    Qqbar modulus;
    if (!binary(a, a)) {
      return std::nullopt;
    }
    qqbar_abs(modulus.get(), a.get());
    if (!binary(a, modulus)) {
      return std::nullopt;
    }
    qqbar_div(e.get(), a.get(), modulus.get());
    return e;
  }
  if (qqbar_is_real(a.get()) == 0) {
    return std::nullopt;
  }
  Qqbar i;
  qqbar_i(i.get());
  Qqbar square;
  Qqbar root;
  if (!binary(a, a)) {
    return std::nullopt;
  }
  qqbar_mul(square.get(), a.get(), a.get());
  if (op == XOp::acos) { // a + i·√(1 − a²), |a| ≤ 1
    if (qqbar_cmp_re(square.get(), one.get()) > 0) {
      return std::nullopt; // past 1: a complex arccos
    }
    qqbar_sub(root.get(), one.get(), square.get());
    if (!binary(root, root)) {
      return std::nullopt;
    }
    qqbar_sqrt(root.get(), root.get());
    qqbar_mul(root.get(), root.get(), i.get());
    if (!binary(a, root)) {
      return std::nullopt;
    }
    qqbar_add(e.get(), a.get(), root.get());
    return e;
  }
  qqbar_add(root.get(), one.get(), square.get()); // (1 + i·t)/√(1 + t²)
  if (!binary(root, root)) {
    return std::nullopt;
  }
  qqbar_sqrt(root.get(), root.get());
  Qqbar top;
  qqbar_mul(top.get(), a.get(), i.get());
  qqbar_add(top.get(), top.get(), one.get());
  if (!binary(top, root)) {
    return std::nullopt;
  }
  qqbar_div(e.get(), top.get(), root.get());
  return e;
}

// u^p, charged by |p| products of u's degree and height before it runs; nullopt past the limit.
std::optional<Qqbar> ExactExprs::Algebraic::power_of(Qqbar u, slong p) {
  if (p == 1) {
    return u;
  }
  const std::uint64_t magnitude = p < 0 ? 0 - static_cast<std::uint64_t>(p) : static_cast<std::uint64_t>(p);
  if (!afford(
          detail::algebraic_binary_ops(degree_of(u.get()), degree_of(u.get()), height_of(u.get()), height_of(u.get())) *
          magnitude)) {
    return std::nullopt;
  }
  qqbar_pow_si(u.get(), u.get(), p);
  return u;
}

// e^(iθ) of θ = π·k₀ + Σ kⱼ·φⱼ: each e^(iφ)^k by the principal root of e^(iφ), which is e^(iφ/r) since φ is in
// (−π, π] (arccos's in [0, π], arctan's in (−π/2, π/2), arg's in (−π, π]).
ExactExprs::Algebraic::Frame ExactExprs::Algebraic::phaseFrame(XId c) {
  const std::optional<PhaseTerms> terms = phase_terms(c);
  if (!terms) {
    co_return std::nullopt;
  }
  const auto binary = [&](const Qqbar &a, const Qqbar &b) {
    return afford(
        detail::algebraic_binary_ops(degree_of(a.get()), degree_of(b.get()), height_of(a.get()), height_of(b.get())));
  };
  Qqbar product;
  qqbar_one(product.get());
  if (!terms->pi.is_zero()) { // e^(iπ·k), of degree φ(2r) at most: charged by r
    const std::optional<slong> p = terms->pi.numerator().as_int64_safe_to_add();
    const std::optional<slong> r = terms->pi.denominator().as_int64_safe_to_add();
    if (!p || !r ||
        !afford(detail::algebraic_binary_ops(static_cast<std::uint64_t>(*r), static_cast<std::uint64_t>(*r), 1, 1))) {
      co_return std::nullopt;
    }
    qqbar_exp_pi_i(product.get(), *p, static_cast<ulong>(*r));
  }
  for (const PhaseTerm &t : terms->angles) {
    const std::optional<slong> p = t.k.numerator().as_int64_safe_to_add();
    const std::optional<slong> r = t.k.denominator().as_int64_safe_to_add();
    if (!p || !r) {
      co_return std::nullopt;
    }
    const std::optional<Qqbar> a = co_await Request{.value = t.arg};
    if (!a) {
      co_return std::nullopt;
    }
    std::optional<Qqbar> e = unit_phase(t.op, *a);
    if (!e) {
      co_return std::nullopt;
    }
    if (*r != 1) { // the principal r-th root e^(iφ/r)
      if (!afford(detail::algebraic_binary_ops(degree_of(e->get()), degree_of(e->get()), height_of(e->get()), 1) *
                  static_cast<std::uint64_t>(*r))) {
        co_return std::nullopt;
      }
      qqbar_root_ui(e->get(), e->get(), static_cast<ulong>(*r));
    }
    e = power_of(*std::move(e), *p);
    if (!e || !binary(product, *e)) {
      co_return std::nullopt;
    }
    qqbar_mul(product.get(), product.get(), e->get());
  }
  co_return product;
}

XId ExactExprs::Algebraic::prepared(XId root) {
  using Prepare = TraversalFrame<XId, XId>; // no recursion: a nest of radicals is as deep as its program wrote it
  return Prepare::run(root, [&](XId a) -> Prepare {
    if (const auto found = prepared_.find(a.value); found != prepared_.end()) {
      co_return found->second;
    }
    const auto n = x.node(a); // a copy: building makes nodes
    XId out = a;
    if (without_open_powers(a)) { // no atom to cancel: the algebra reads its digits, which no size grows
      prepared_.emplace(a.value, a);
      co_return a;
    }
    const bool walked = n.op == XOp::add || n.op == XOp::mul || n.op == XOp::quotient || n.op == XOp::abs ||
                        n.op == XOp::conj || n.op == XOp::pow || n.op == XOp::sqrt || n.op == XOp::acos ||
                        n.op == XOp::atan || n.op == XOp::arg;
    if (!walked || x.shared_sum(a)) {
      prepared_.emplace(a.value, out);
      co_return out;
    }
    std::vector<XId> args;
    args.reserve(n.args.size());
    bool changed = false;
    for (const XId arg : n.args) {
      args.push_back(co_await arg);
      changed = changed || args.back() != arg;
    }
    if (n.op == XOp::sqrt) {
      const XId inner = args[0];
      const auto radicand = x.node(inner); // a copy
      // √(c·f) = √c·√f for a rational c > 0 and any f, c the content of the sum's terms: the gcd of their
      // coefficients' numerators over the lcm of their denominators
      Integer top(0);
      Integer bottom(1);
      if (radicand.op == XOp::add && !x.shared_sum(inner)) {
        for (const XId t : radicand.args) {
          const auto &term = x.node(t);
          Rational k(1);
          if (term.op == XOp::number) {
            k = term.number;
          } else if (term.op == XOp::mul && x.node(term.args[0]).op == XOp::number) {
            k = x.node(term.args[0]).number;
          }
          top = gcd(top, math::abs(k.numerator()));
          bottom = lcm(bottom, k.denominator());
        }
      }
      if (top.is_zero() || (top == Integer(1) && bottom == Integer(1))) {
        out = changed ? x.sqrt(inner) : a;
      } else {
        const Rational scale = *Rational::fraction(bottom, top);
        std::vector<XId> scaled;
        scaled.reserve(radicand.args.size());
        for (const XId t : radicand.args) {
          scaled.push_back(x.mul(x.number(scale), t));
        }
        out = x.mul(x.sqrt(x.number(*Rational::fraction(top, bottom))), x.sqrt(x.add(scaled)));
      }
    } else if (changed) {
      if (n.op == XOp::add) {
        out = x.add(args);
      } else if (n.op == XOp::mul) {
        out = x.mul(args);
      } else if (n.op == XOp::quotient) {
        out = x.quotient(args[0], args[1]);
      } else if (n.op == XOp::abs) {
        out = x.abs(args[0]);
      } else if (n.op == XOp::conj) {
        out = x.conj(args[0]);
      } else if (n.op == XOp::acos) {
        out = x.acos(args[0]);
      } else if (n.op == XOp::atan) {
        out = x.atan(args[0]);
      } else if (n.op == XOp::arg) {
        out = x.arg(args[0]);
      } else {
        out = x.pow(args[0], args[1]);
      }
    }
    prepared_.emplace(a.value, out);
    prepared_.emplace(out.value, out); // read again, it stays
    co_return out;
  });
}

bool ExactExprs::Algebraic::without_open_powers(XId c) {
  // by node, each read once; an operand's answer is made before its parent's
  std::vector<std::pair<XId, bool>> pending{{c, false}};
  while (!pending.empty()) {
    const auto [e, expanded] = pending.back();
    pending.pop_back();
    if (open_.contains(e.value)) {
      continue;
    }
    const auto &n = x.node(e);
    if (!expanded) {
      const auto base = n.op == XOp::pow ? x.rational(n.args[0]) : std::nullopt;
      const auto exponent = n.op == XOp::pow ? x.rational(n.args[1]) : std::nullopt;
      if (base && exponent && exponent->is_integer()) {
        open_.emplace(e.value, true); // a number's integer power that stayed a power
        continue;
      }
      pending.emplace_back(e, true);
      for (const XId operand : n.args) {
        if (!open_.contains(operand.value)) {
          pending.emplace_back(operand, false);
        }
      }
      continue;
    }
    bool reads = false;
    for (const XId operand : n.args) {
      reads = reads || open_.at(operand.value);
    }
    open_.emplace(e.value, reads);
  }
  return !open_.at(c.value);
}

// One angle φ of its argument, alone: e^(2iφ), and φ/π where φ is a rational multiple of π. arctan's
// e^(2iφ) = (1 + i·t)/(1 − i·t) takes no root, and a root of unity e^(2πi·h) there, h in [0, 1), is φ = πh, less π past
// π/2 (φ lies in (−π/2, π/2)). arccos's and arg's are e^(iφ)², from e^(iφ): a root of unity e^(iπs) there is φ = πs,
// or π(s − 2) where s > 1 (φ lies in (−π, π]). Remembered by operation and argument where no budget cut it short.
std::optional<ExactExprs::Algebraic::AngleTurn> ExactExprs::Algebraic::angle_turn(XOp op, XId arg) {
  const std::pair key{static_cast<std::uint32_t>(op), arg.value};
  if (const auto found = angles_.find(key); found != angles_.end()) {
    return found->second;
  }
  const BudgetCuts cuts(x.context());
  const auto binary = [&](const Qqbar &u, const Qqbar &v) {
    return afford(
        detail::algebraic_binary_ops(degree_of(u.get()), degree_of(v.get()), height_of(u.get()), height_of(v.get())));
  };
  const auto out = [&]() -> std::optional<AngleTurn> {
    const XId read = prepared(arg);
    if (!without_open_powers(read)) {
      return std::nullopt; // its digits grow with a size: the algebra on them is linear in it
    }
    const std::optional<Qqbar> a = exact(read);
    if (!a) {
      return std::nullopt;
    }
    AngleTurn turn;
    slong p = 0;
    ulong q = 0;
    if (op == XOp::atan) {
      Qqbar i;
      qqbar_i(i.get());
      if (qqbar_is_real(a->get()) == 0 || !binary(*a, i)) {
        return std::nullopt;
      }
      Qqbar top;
      Qqbar bottom;
      qqbar_mul(top.get(), a->get(), i.get());
      qqbar_neg(bottom.get(), top.get());
      qqbar_add_si(top.get(), top.get(), 1);
      qqbar_add_si(bottom.get(), bottom.get(), 1);
      if (!binary(top, bottom)) {
        return std::nullopt;
      }
      qqbar_div(turn.doubled.get(), top.get(), bottom.get());
      if (qqbar_is_root_of_unity(&p, &q, turn.doubled.get()) != 0) {
        const Rational h = *Rational::fraction(Integer(p), Integer(static_cast<std::int64_t>(q)));
        turn.multiple = h * Rational(2) < Rational(1) ? h : h - Rational(1);
      }
      return turn;
    }
    const std::optional<Qqbar> e = unit_phase(op, *a);
    if (!e || !binary(*e, *e)) {
      return std::nullopt;
    }
    if (qqbar_is_root_of_unity(&p, &q, e->get()) != 0) {
      const Rational s = *Rational::fraction(Integer(2 * p), Integer(static_cast<std::int64_t>(q)));
      turn.multiple = Rational(1) < s ? s - Rational(2) : s;
    }
    qqbar_mul(turn.doubled.get(), e->get(), e->get());
    return turn;
  }();
  if (out.has_value() && !cuts.seen()) {
    angles_.emplace(key, *out);
  }
  return out;
}

// Each angle alone first (angle_turn), those that are rational multiples of π folded into π's multiple k₀. What is
// left, θ − πk₀ = u·Σ nⱼφⱼ over the angles that are none, the nⱼ coprime integers (u > 0 the rational kⱼ's greatest
// common divisor), is none where it is one angle, else asks w = e^(2i·Σ nⱼφⱼ) = Π (e^(2iφⱼ))^nⱼ: integer powers only,
// so no root raises a degree. w is a root of unity e^(2πi·s) exactly when θ is a rational multiple of π: θ = πr gives
// w = e^(2πi(r − k₀)/u); w = e^(2πi·s) gives Σ nⱼφⱼ = π(s + j) for an integer j, θ = π(k₀ + u(s + j)).
std::optional<ExactExprs::Algebraic::ScaledTurn> ExactExprs::Algebraic::rational_turn(XId c) {
  if (const auto found = turns_.find(c.value); found != turns_.end()) {
    return found->second;
  }
  const BudgetCuts cuts(x.context());
  const auto out = detail::decided_within(x.context(), [&]() -> std::optional<ScaledTurn> {
    const std::optional<PhaseTerms> terms = phase_terms(c);
    if (!terms || terms->angles.empty()) {
      return std::nullopt; // a rational multiple of π by its form, or another value
    }
    ScaledTurn turn{.pi = terms->pi, .unit = Rational(0)};
    std::vector<std::pair<const PhaseTerm *, Qqbar>> rest; // the angles that are no rational multiple of π
    for (const PhaseTerm &t : terms->angles) {
      std::optional<AngleTurn> alone = angle_turn(t.op, t.arg);
      if (!alone) {
        return std::nullopt;
      }
      if (alone->multiple) {
        turn.pi += t.k * *alone->multiple;
      } else {
        rest.emplace_back(&t, std::move(alone->doubled));
      }
    }
    if (rest.empty()) {
      turn.turn = Rational(0);
      return turn;
    }
    Integer numerators(0);
    Integer denominators(1);
    for (const auto &[t, e] : rest) {
      numerators = gcd(numerators, t->k.numerator());
      denominators = lcm(denominators, t->k.denominator());
    }
    turn.unit = *Rational::fraction(numerators, denominators);
    if (rest.size() == 1) {
      return turn; // a nonzero multiple of an angle that is none
    }
    Qqbar product;
    qqbar_one(product.get());
    for (auto &[t, e] : rest) {
      const std::optional<slong> n = divide(t->k, turn.unit)->numerator().as_int64_safe_to_add();
      std::optional<Qqbar> power = n ? power_of(std::move(e), *n) : std::nullopt;
      if (!power || !afford(detail::algebraic_binary_ops(degree_of(product.get()), degree_of(power->get()),
                                                         height_of(product.get()), height_of(power->get())))) {
        return std::nullopt;
      }
      qqbar_mul(product.get(), product.get(), power->get());
    }
    slong p = 0;
    ulong q = 0;
    if (qqbar_is_root_of_unity(&p, &q, product.get()) != 0) {
      turn.turn = *Rational::fraction(Integer(p), Integer(static_cast<std::int64_t>(q))); // e^(2πi·p/q)
    }
    return turn;
  });
  if (out.has_value() && !cuts.seen()) {
    turns_.emplace(c.value, *out);
  }
  return out;
}

std::optional<XId> ExactExprs::Algebraic::as_exact_expression(XId c) {
  return detail::decided_within(x.context(), [&]() -> std::optional<XId> {
    auto value = exact(c);
    return value ? std::optional(node(*std::move(value))) : std::nullopt;
  });
}

std::optional<int> ExactExprs::Algebraic::sign(XId c) {
  return detail::decided_within(x.context(), [&]() -> std::optional<int> {
    const std::optional<Qqbar> v = exact(c);
    if (!v || qqbar_is_real(v->get()) == 0) {
      return std::nullopt;
    }
    return qqbar_sgn_re(v->get());
  });
}

std::optional<Rational> ExactExprs::Algebraic::turn(XId c) {
  return detail::decided_within(x.context(), [&]() -> std::optional<Rational> {
    const std::optional<Qqbar> v = exact(c);
    if (!v || qqbar_is_zero(v->get()) != 0) {
      return std::nullopt;
    }
    const std::uint64_t d = degree_of(v->get());
    const std::uint64_t h = height_of(v->get());
    // c̄, ζ = c / c̄, its test and c·e^(−πi·p/q): a few operations of c's degree and height
    if (!afford(detail::algebraic_binary_ops(d, d, h, h) * 4)) {
      return std::nullopt;
    }
    Qqbar conjugate;
    Qqbar zeta;
    qqbar_conj(conjugate.get(), v->get());
    qqbar_div(zeta.get(), v->get(), conjugate.get());
    slong p = 0;
    ulong q = 0;
    if (qqbar_is_root_of_unity(&p, &q, zeta.get()) == 0) {
      return std::nullopt; // no rational multiple of π: no power of c is real but its 0th
    }
    Qqbar unit;
    Qqbar real;
    qqbar_exp_pi_i(unit.get(), -p, q);
    qqbar_mul(real.get(), v->get(), unit.get());
    Rational r = *Rational::fraction(Integer(static_cast<std::int64_t>(p)), Integer(static_cast<std::int64_t>(q)));
    if (qqbar_sgn_re(real.get()) < 0) {
      r = r + Rational(1);
    }
    return r; // arg c ≡ π·r (mod 2π); ExactExprs::arg reduces it
  });
}

} // namespace marble::math
