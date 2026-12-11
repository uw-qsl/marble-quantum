#pragma once

// The formula tests' program, one for every formula test: an arena of formulas, and a Context on the domain d >= 1,
// n >= 1, N >= 1 that declares the index table vel over Range 3 (entries 1, -1, 0), the scalar table w over Range 3,
// and the consts c, J and h; and a scope in which $x, $y and $z range over Range N, $t over Range 3 and $q over
// Range 2^n.

#include <string>
#include <string_view>
#include <vector>

#include <gtest/gtest.h>

#include "TestUtil.h"
#include "marble/math/Canonical.h"
#include "marble/math/Formula.h"
#include "marble/math/Interval.h"
#include "marble/math/Views.h"

namespace marble::math::testing {

class FormulaFixture : public ::testing::Test {
protected:
  void SetUp() override {
    const PolyId three = ctx.constant(Rational(3));
    const std::vector<PolyId> entries = {ctx.constant(Rational(1)), ctx.constant(Rational(-1)), PolyId(0)};
    ASSERT_TRUE(declare_table(ctx, Table{.name = "vel", .sort = Sort::index, .shape = {three}, .entries = entries}));
    ASSERT_TRUE(declare_table(ctx, Table{.name = "w", .sort = Sort::scalar, .shape = {three}}));
    for (const char *name : {"c", "J", "h"}) {
      ASSERT_TRUE(declare_const(ctx, name));
    }
    const PolyId n = ctx.symbol(*ctx.param("N"));
    scope = Scope({{.name = "q", .extents = {testing::read(ctx, "2^n")}},
                   {.name = "t", .extents = {three}},
                   {.name = "x", .extents = {n}},
                   {.name = "y", .extents = {n}},
                   {.name = "z", .extents = {n}}});
  }

  // The scope with the variable `name`'s extents replaced by `extents`, the others as they were.
  void give_extents(std::string_view name, const std::vector<PolyId> &extents) {
    std::vector<Scope::Variable> variables;
    for (const Scope::Variable *variable : scope.variables()) {
      variables.push_back(*variable);
      if (variable->name == name) {
        variables.back().extents = extents;
      }
    }
    scope = Scope(std::move(variables));
  }

  ExprId read(std::string_view source) { return value_or_fail(parse_formula(formulas, source)); }
  [[nodiscard]] std::string print(ExprId e) const { return text(formulas, e); }
  [[nodiscard]] std::vector<std::string> prints(const std::vector<ExprId> &es) const {
    std::vector<std::string> out;
    out.reserve(es.size());
    for (const ExprId e : es) {
      out.push_back(print(e));
    }
    return out;
  }
  // The canonical form's text, under the scope.
  std::string canon(std::string_view source) {
    return ctx.text(value_or_fail(canonical(ctx, formulas, read(source), scope)));
  }
  bool same(std::string_view a, std::string_view b) {
    return value_or_fail(equal(ctx, formulas, read(a), read(b), scope));
  }
  // The range under the scope as "[lo, hi]", or "unknown".
  std::string range(std::string_view source) {
    const std::optional<Interval> r = value_or_fail(interval(ctx, formulas, read(source), scope));
    return r.has_value() ? "[" + ctx.text(r->lo) + ", " + ctx.text(r->hi) + "]" : "unknown";
  }

  Context ctx{domain_of("d >= 1, n >= 1, N >= 1")}; // a program over Range N has N >= 1
  Formulas formulas;
  Scope scope;
};

} // namespace marble::math::testing
