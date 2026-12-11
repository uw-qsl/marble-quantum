#pragma once

// A formula's value at one point of a scope, modulo a prime: what refutes a formula equality without its canonical
// forms (equal, Canonical.cpp). Two formulas whose canonical forms under a scope are equal are equal at every point of
// it (the box of the domain's minima, each variable of the scope below its extent), so values that differ at one such
// point prove that the forms differ; a difference is exact, never a probability.
//   The sample is one point, the same in every run and on every platform: each parameter at its minimum plus a small
// offset fixed by its name, each variable a small value proved below its extent at every point of the box (none where
// not even 0 is: the scope may be empty there), values reduced modulo the Mersenne prime 2^61 - 1 (Residues.h), so that
// each is one machine word. Where the domain's constraints read its parameters, they are
// raised until each holds (lies_in_domain), and equal asks the point only then. Ring operations are computed modulo the
// prime, a comparison's sides exactly. Any other operation, a bound variable, or an inverse of a value the prime
// divides has no value here (nullopt).
//   Values that agree prove nothing, and the caller decides by exact means: the terms the two share cancelled, normal
// products of their factors, then the canonical forms, metered. They agree by chance rarely (Schwartz-Zippel and
// DeMillo-Lipton: two distinct polynomials of degree d agree at a point of a grid of side s with probability at most
// d/s), and by construction where the difference is a multiple of the prime there (q against q + 2^61 - 1), which is
// why the shared terms cancel before any canonical form is read.
//   Work linear in the formula's graph, each node once, and each number charged by its size before it is reduced or
// built: a residue by its digits, a comparison's side in a balanced product tree, quasi-linear in its bits.

#include <cstdint>
#include <expected>
#include <optional>
#include <string>

#include "Store.h"

namespace marble::math::detail {

class PointValues {
public:
  PointValues(Context *ctx, const Formulas *formulas, const Scope *scope, Meter *meter)
      : ctx_(*ctx), formulas_(*formulas), scope_(*scope), meter_(*meter) {}

  // e's value at the point modulo the prime; nullopt where e has none here.
  std::expected<std::optional<std::uint64_t>, Error> modular(ExprId e);
  // Whether the point lies in the domain: true where the domain has no constraint beyond its minima. Otherwise the
  // parameters the constraints read are raised from the point: each constraint that fails there moves a parameter of a
  // term c·p of its own (c > 0) up by its deficit over c, until every constraint holds; false where they do not hold
  // within twice as many rounds as constraints, or a constraint reads anything but parameters or is no polynomial in
  // them (3 - 2 * 0^n >= 1: its text is not read here, which is no error). Asked before modular, whose parameters
  // then have these values.
  std::expected<bool, Error> lies_in_domain();

private:
  using Modular = std::optional<std::uint64_t>;
  using Exact = std::optional<Rational>;
  // e's exact value, where e is a ring operation of numbers, parameters, free variables and powers to a literal
  // natural exponent whose value stays within the budget's bits; nullopt for any other e.
  std::expected<Exact, Error> exact(ExprId e);
  // A parameter's value: its minimum plus an offset fixed by its name, built once and charged by its size.
  std::expected<const Integer *, Error> parameter(const std::string &name);
  // A free variable's value: a small number proved below its extent in the scope at every point of the box, or one
  // fixed by its name where the scope does not bound it; none where not even 0 is proved below its extent.
  std::expected<std::optional<Integer>, Error> variable(const Formula &f);
  // The truth of a comparison at the point, from its sides' exact values; nullopt where a side has none.
  std::expected<std::optional<bool>, Error> holds(const Formula &f);

  Context &ctx_;
  const Formulas &formulas_;
  const Scope &scope_;
  Meter &meter_;
  ankerl::unordered_dense::map<std::uint32_t, Modular> modular_;
  ankerl::unordered_dense::map<std::uint32_t, Exact> exact_;
  ankerl::unordered_dense::map<std::string, Integer> parameters_;
  ankerl::unordered_dense::map<std::string, std::optional<Integer>> variables_; // by name and component
};

} // namespace marble::math::detail
