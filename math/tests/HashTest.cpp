// Per-field hash and equality: for every value type, changing any one field changes
// equality and, for a sample of values, the hash. Each test asserts its type's field count, so a field added
// without a case here fails to compile.

#include <algorithm>
#include <functional>
#include <tuple>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>

#include "marble/math/Domain.h"
#include "marble/math/Hash.h"
#include "marble/math/Sign.h"
#include "marble/math/Sorting.h"
#include "marble/math/Symbol.h"

namespace marble::math {
namespace {

template <class T> constexpr std::size_t field_count() {
  return std::tuple_size_v<decltype(std::declval<const T &>().fields())>;
}

// For each sample, each mutation must make a value that differs and hashes differently.
template <class T>
void check_fields(const std::vector<T> &samples, const std::vector<std::function<void(T &)>> &mutations) {
  ASSERT_EQ(mutations.size(), field_count<T>());
  for (const T &sample : samples) {
    EXPECT_EQ(sample, T(sample));
    EXPECT_EQ(structural_hash(sample), structural_hash(T(sample)));
    for (std::size_t field = 0; field < mutations.size(); ++field) {
      T changed = sample;
      mutations[field](changed);
      EXPECT_NE(changed, sample) << "field " << field;
      EXPECT_NE(structural_hash(changed), structural_hash(sample)) << "field " << field;
    }
  }
}

// An Integer's hash is no residue: values 2^64 - 59 apart, which a residue modulo 2^64 would merge, hash apart.
TEST(FieldHash, IntegersInAnArithmeticProgression) {
  const Integer step = *pow(Integer(2), 64, Budget{}) - Integer(59);
  Integer a = *pow(Integer(2), 100, Budget{});
  std::vector<std::uint64_t> hashes;
  for (int i = 0; i < 64; ++i, a += step) {
    hashes.push_back(a.hash());
  }
  marble::sort(hashes);
  EXPECT_EQ(std::ranges::adjacent_find(hashes), hashes.end());
}

TEST(FieldHash, Symbol) {
  static_assert(field_count<Symbol>() == 6);
  const std::vector<Symbol> samples = {
      Symbol{.kind = SymbolKind::param, .name = "N"},
      Symbol{.kind = SymbolKind::var, .name = "j", .path = {2}},
      Symbol{.kind = SymbolKind::power, .prime = Integer(2), .args = {PolyId(3)}},
      Symbol{.kind = SymbolKind::opaque, .name = "vel", .op = OpaqueOp::lookup, .args = {PolyId(1), PolyId(2)}},
  };
  check_fields<Symbol>(
      samples, {
                   [](Symbol &s) { s.kind = s.kind == SymbolKind::param ? SymbolKind::var : SymbolKind::param; },
                   [](Symbol &s) { s.name += 'x'; },
                   [](Symbol &s) { s.path.push_back(7); },
                   [](Symbol &s) { s.prime += Integer(1); },
                   [](Symbol &s) { s.op = s.op == OpaqueOp::mod ? OpaqueOp::div : OpaqueOp::mod; },
                   [](Symbol &s) { s.args.push_back(PolyId(9)); },
               });
}

TEST(FieldHash, FactorAndTerm) {
  static_assert(field_count<Factor>() == 2);
  static_assert(field_count<Term>() == 2);
  check_fields<Factor>({Factor{.symbol = SymbolId(1), .exponent = 2}, Factor{.symbol = SymbolId(0), .exponent = 1}},
                       {
                           [](Factor &f) { f.symbol = SymbolId(f.symbol.value() + 1); },
                           [](Factor &f) { f.exponent += 1; },
                       });
  check_fields<Term>({Term{.coefficient = Rational(3), .monomial = MonomialId(4)},
                      Term{.coefficient = *Rational::fraction(Integer(-1), Integer(2)), .monomial = MonomialId(0)}},
                     {
                         [](Term &t) { t.coefficient += Rational(1); },
                         [](Term &t) { t.monomial = MonomialId(t.monomial.value() + 1); },
                     });
}

TEST(FieldHash, Domain) {
  static_assert(field_count<Domain::Minimum>() == 2);
  static_assert(field_count<Domain::Constraint>() == 2);
  static_assert(field_count<Domain>() == 2);
  check_fields<Domain::Minimum>({Domain::Minimum{.param = "n", .value = Integer(1)}},
                                {
                                    [](Domain::Minimum &m) { m.param = "m"; },
                                    [](Domain::Minimum &m) { m.value += Integer(1); },
                                });
  check_fields<Domain::Constraint>({Domain::Constraint{.expr = "0 - m + n", .bound = Integer(0)}},
                                   {
                                       [](Domain::Constraint &c) { c.expr = "n - m"; },
                                       [](Domain::Constraint &c) { c.bound += Integer(1); },
                                   });
  check_fields<Domain>({*Domain::parse("n >= 1, 0 - m + n >= 0")},
                       {
                           [](Domain &d) { ASSERT_TRUE(d.require_at_least("m", Integer(2)).has_value()); },
                           [](Domain &d) { d = *Domain::parse(d.text() + ", m + n >= 1"); },
                       });
}

TEST(FieldHash, Numbers) {
  for (const std::int64_t value : {0, 1, -1, 7, 1'000'000'007}) {
    EXPECT_NE(Integer(value).hash(), Integer(value + 1).hash());
    EXPECT_NE(Rational(value).hash(), (*Rational::fraction(Integer(2 * value + 1), Integer(2))).hash());
  }
}

// Tri is not a bool.
TEST(Tri, IsNotABool) {
  static_assert(!std::is_convertible_v<Tri, bool>);
  static_assert(std::is_scoped_enum_v<Tri>);
  EXPECT_EQ(name(Tri::unknown), "unknown");
}

} // namespace
} // namespace marble::math
