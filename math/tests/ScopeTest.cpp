// A scope (Scope.h) is a list that shares what it extends, and keeps the id the Context that registered it gave it.
// The id is read by that Context alone, never by another; equality and the hash read the variables, not the id; adding
// a variable or dropping the last moves the scope to another node, so it never claims the id of what it was. A name
// reads the first variable of its name. A nest of k scopes, each one variable longer than the one before, holds and
// registers k variables, not k^2, and a scope of any length is freed without a call per variable.

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "FormulaFixture.h"
#include "Predicates.h"
#include "ScopeNodes.h"
#include "Store.h"

namespace marble::math {
namespace {

using testing::value_or_fail;

class Scopes : public ::testing::Test {
protected:
  std::uint32_t idIn(Context &context, const Scope &scope) {
    return value_or_fail(detail::intern_scope(context, scope));
  }
  static std::optional<detail::ScopeRegistration> registration(const Scope &scope) {
    return detail::ScopeNodes::last(scope)->registration();
  }
  Scope::Variable over(const std::string &name, std::string_view extent) {
    return Scope::Variable{.name = name, .extents = {testing::read(ctx, extent)}};
  }
  std::string canonicalText(Context &context, std::string_view source, const Scope &scope) {
    return context.text(
        value_or_fail(canonical(context, formulas, value_or_fail(parse_formula(formulas, source)), scope)));
  }

  Context ctx{testing::domain_of("N >= 2")};
  Formulas formulas;
};

TEST_F(Scopes, ARegisteredScopeIsKnownByTheIdItsContextGaveIt) {
  const Scope scope({over("i", "N"), over("j", "N")});
  EXPECT_FALSE(registration(scope).has_value());
  const std::uint32_t id = idIn(ctx, scope);
  const std::optional<detail::ScopeRegistration> registered = registration(scope);
  ASSERT_TRUE(registered.has_value());
  EXPECT_EQ(registered->context, ctx.store().serial);
  EXPECT_EQ(registered->id, id);
  const std::size_t entries = ctx.store().scopes.size();
  EXPECT_EQ(idIn(ctx, scope), id);
  EXPECT_EQ(ctx.store().scopes.size(), entries); // asked again: no entry made
  // An equal scope built apart is the same entry, and keeps the id from then on.
  const Scope equal({over("i", "N"), over("j", "N")});
  EXPECT_EQ(idIn(ctx, equal), id);
  const std::optional<detail::ScopeRegistration> equalRegistered = registration(equal);
  ASSERT_TRUE(equalRegistered.has_value());
  EXPECT_EQ(equalRegistered->id, id);
  EXPECT_EQ(ctx.store().scopes.size(), entries);
}

TEST_F(Scopes, AnotherContextDoesNotReadTheId) {
  Context other(testing::domain_of("N >= 2"));
  // Extents of the other Context's own: each Context reads its own polynomials.
  const Scope here({over("i", "N")});
  const Scope there({Scope::Variable{.name = "i", .extents = {testing::read(other, "N")}}});
  // The other Context makes entries of its own first, so that the ids the two give differ.
  (void)idIn(other, Scope({Scope::Variable{.name = "a", .extents = {testing::read(other, "3")}}}));
  (void)idIn(other, Scope({Scope::Variable{.name = "b", .extents = {testing::read(other, "5")}}}));
  const std::uint32_t mine = idIn(ctx, here);
  const std::uint32_t theirs = idIn(other, there);
  ASSERT_NE(mine, theirs);
  // The scope registered by one Context and then asked of the other: the other registers it itself.
  EXPECT_EQ(idIn(other, there), theirs);
  EXPECT_NE(ctx.store().serial, other.store().serial);
  const std::optional<detail::ScopeRegistration> registered = registration(there);
  ASSERT_TRUE(registered.has_value());
  EXPECT_EQ(registered->context, other.store().serial);
  // A question of the first Context under a scope the second registered is answered under the first's own entry.
  const Scope again({over("i", "N")});
  (void)idIn(other, Scope({Scope::Variable{.name = "i", .extents = {testing::read(other, "N")}}}));
  EXPECT_EQ(idIn(ctx, again), mine);
  EXPECT_EQ(canonicalText(ctx, "[$i < N]", again), "1");
}

// One scope asked of two Contexts in turn: each answers under its own entry, and the registration the first wrote
// stands, never rewritten by the second (a node is shared, and may be read on several threads): the second finds the
// scope by its content each time.
TEST_F(Scopes, TwoContextsInTurnKeepTheFirstsRegistration) {
  Context other(testing::domain_of("N >= 2"));
  (void)idIn(other, Scope({Scope::Variable{.name = "a", .extents = {testing::read(other, "3")}}})); // ids differ
  const Scope shared({over("i", "N"), over("j", "4")});
  const std::uint32_t mine = idIn(ctx, shared);
  const std::uint32_t theirs = idIn(other, shared);
  ASSERT_NE(mine, theirs);
  for (int round = 0; round < 3; ++round) {
    EXPECT_EQ(idIn(other, shared), theirs) << round;
    EXPECT_EQ(idIn(ctx, shared), mine) << round;
    const std::optional<detail::ScopeRegistration> registered = registration(shared);
    ASSERT_TRUE(registered.has_value());
    EXPECT_EQ(registered->context, ctx.store().serial) << round;
    EXPECT_EQ(registered->id, mine) << round;
  }
  EXPECT_EQ(canonicalText(ctx, "[$j < 4]", shared), "1");
}

#ifndef NDEBUG
// Dropping the last variable of the empty scope is the caller's mistake, stated where it is made (a death test, in a
// suite named for one: tests/test_death_tests_named.py).
TEST(ScopesDeathTest, DroppingFromTheEmptyScopeIsAStatedMistake) {
  Scope empty;
  EXPECT_DEATH(empty.drop_last(), "drop_last of the empty scope");
}
#endif

TEST_F(Scopes, EqualityAndTheHashReadTheVariablesAlone) {
  const Scope registered({over("i", "N"), over("j", "4")});
  (void)idIn(ctx, registered);
  const Scope fresh({over("i", "N"), over("j", "4")});
  EXPECT_FALSE(registration(fresh).has_value());
  EXPECT_TRUE(registered == fresh);
  EXPECT_EQ(registered.hash(), fresh.hash());
  const Scope other({over("i", "N"), over("j", "5")});
  EXPECT_FALSE(registered == other);
  const Scope reordered({over("j", "4"), over("i", "N")});
  EXPECT_FALSE(registered == reordered);
  EXPECT_TRUE(Scope() == Scope());
  EXPECT_EQ(Scope().hash(), Scope().hash());
}

TEST_F(Scopes, AddingOrDroppingAVariableNeverKeepsTheOldId) {
  Scope scope({over("i", "N")});
  const std::uint32_t shorter = idIn(ctx, scope);
  scope.add(over("j", "N"));
  EXPECT_FALSE(registration(scope).has_value()); // a new node: no id yet
  const std::uint32_t longer = idIn(ctx, scope);
  EXPECT_NE(longer, shorter);
  EXPECT_EQ(longer, idIn(ctx, Scope({over("i", "N"), over("j", "N")})));
  scope.drop_last();
  EXPECT_EQ(idIn(ctx, scope), shorter); // the shorter scope's own id, never the longer one's
  EXPECT_EQ(idIn(ctx, scope), idIn(ctx, Scope({over("i", "N")})));
  scope.drop_last();
  EXPECT_TRUE(scope.empty());
  EXPECT_NE(idIn(ctx, scope), shorter);
  EXPECT_EQ(idIn(ctx, scope), idIn(ctx, Scope()));
}

TEST_F(Scopes, ANameReadsTheFirstVariableOfItsName) {
  const Scope scope({over("i", "4"), over("j", "3"), over("i", "N")});
  ASSERT_NE(scope.find("i"), nullptr);
  EXPECT_EQ(scope.find("i")->extents, std::vector<PolyId>{testing::read(ctx, "4")});
  EXPECT_EQ(scope.find("k"), nullptr);
  EXPECT_EQ(scope.size(), 3U);
  EXPECT_EQ(scope.axes_read(), 2U); // $i over 4 and $j over 3: the second $i reads no axis
  EXPECT_EQ(canonicalText(ctx, "[$i < 4]", scope), "1");
  EXPECT_NE(canonicalText(ctx, "[$i < 4]", Scope({over("i", "N"), over("j", "3"), over("i", "4")})), "1");
  const llvm::SmallVector<const Scope::Variable *, 8> variables = scope.variables();
  ASSERT_EQ(variables.size(), 3U);
  EXPECT_EQ(variables[0]->name, "i");
  EXPECT_EQ(variables[1]->name, "j");
  EXPECT_EQ(variables[2]->extents, std::vector<PolyId>{testing::read(ctx, "N")});
}

// A scope a check registers is the check's (ApartTable.h): its entry outlives the check, so the id the check was given
// still names it, while the compilation registers the scope as its own outside, at the id a Context that ran no check
// gives it; the node keeps that registration, never the check's.
TEST_F(Scopes, AScopeOutlivesTheCheckThatRegisteredIt) {
  const Scope scope({over("i", "N"), over("j", "N")});
  std::uint32_t id = 0;
  {
    const MeterScope check(ctx, ScopeKind::check, 1'000'000);
    id = idIn(ctx, scope);
    EXPECT_EQ(canonicalText(ctx, "[$i < N]", scope), "1");
  }
  EXPECT_TRUE(ctx.store().scopes.made_in_a_check(id));
  EXPECT_EQ(ctx.store().scopes[id].scope.variables().size(), 2U);
  EXPECT_FALSE(registration(scope).has_value());
  Context plain(ctx.domain());
  const std::uint32_t own = idIn(ctx, scope);
  EXPECT_EQ(own, idIn(plain, scope));
  const auto registered = registration(scope);
  ASSERT_TRUE(registered.has_value());
  EXPECT_EQ(registered->id, own);
  EXPECT_EQ(canonicalText(ctx, "[$j < N] + [$i < N]", scope), "2");
}

// A nest: each scope the one around it and one more variable, registered and indexed in turn. What the Context holds
// for them grows with the depth, not its square.
TEST_F(Scopes, ANestHoldsWhatItAddsAlone) {
  const auto heldFor = [&](std::size_t depth) {
    Context nest(testing::domain_of("N >= 2"));
    const PolyId extent = testing::read(nest, "N");
    const std::uint64_t before = nest.nodes_held();
    Scope scope;
    for (std::size_t level = 0; level < depth; ++level) {
      scope.add(Scope::Variable{.name = "a" + std::to_string(level), .extents = {extent}});
      (void)value_or_fail(detail::index_scope(nest, scope, detail::meter_of(nest)));
    }
    return nest.nodes_held() - before;
  };
  const std::uint64_t at256 = heldFor(256);
  const std::uint64_t at512 = heldFor(512);
  EXPECT_GT(at256, 0U);
  EXPECT_LE(at512, 2 * at256 + 64) << at256 << " nodes at depth 256, " << at512 << " at 512";
}

// Equal scopes built apart compare equal by their variables, however long; a scope of 200,000 variables is freed
// by a loop (a destructor calling the next one down would need a frame per variable).
TEST_F(Scopes, LongScopesCompareAndFreeWithoutRecursion) {
  constexpr std::size_t kLength = 200'000;
  const PolyId extent = testing::read(ctx, "N");
  Scope first;
  Scope second;
  for (std::size_t level = 0; level < kLength; ++level) {
    first.add(Scope::Variable{.name = "v", .extents = {extent}});
    second.add(Scope::Variable{.name = "v", .extents = {extent}});
  }
  EXPECT_EQ(first.size(), kLength);
  EXPECT_TRUE(first == second);
  second.drop_last();
  second.add(Scope::Variable{.name = "w", .extents = {extent}});
  EXPECT_FALSE(first == second);
  EXPECT_EQ(first.axes_read(), 1U);
}

} // namespace
} // namespace marble::math
