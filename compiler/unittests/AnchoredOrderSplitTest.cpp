// The order split's refusals (Saturate/OrderSplit.cpp): a comprehension whose
// row is named as a family variable, made outside the family and read inside it (the verifier rejects one inside it),
// is renamed apart before exploration (Transfer.h's renameApart), and the split fires only
// where the body's operands each read one index. The circuit is the operator whatever the split did.

#include "AnchoredFixture.h"

namespace marble::compile::testing {
namespace {

// Σ_k Σ_l A·B with A = X on bit 0, a comprehension whose row variable is named "k" (made outside Σ_k), and B = X on
// bit l: m·Σ_l X_0 X_l
std::string program(const std::string &rowOfA) {
  const std::string type = R"(!marble.matrix<["2^m"], ["2^m"]>)";
  return R"(marble.program "m >= 1" {
    %a = marble.comp ")" +
         rowOfA + R"t(", "j" (#marble.scalar<"[$)t" + rowOfA + R"t( == $j xor 1]">) : )t" + type + R"t(
    %0 = marble.sum "k" : !marble.shape<["m"]> {
      %1 = marble.sum "l" : !marble.shape<["m"]> {
        %b = marble.comp "i", "j2" (#marble.scalar<"[$i == $j2 xor 1 << $l]">) : )t" +
         type + R"t(
        %p = marble.matmul %a, %b : ()t" +
         type + ", " + type + ") -> " + type + R"t(
        marble.yield %p : )t" +
         type + R"t(
      } : )t" +
         type + R"t(
      marble.yield %1 : )t" +
         type + R"t(
    } : )t" +
         type + R"t(
    marble.return %0 : )t" +
         type + "\n}";
}

Matrix oracle(std::int64_t m) {
  return [=](const Value &row, const Value &col) -> std::complex<double> {
    double total = 0;
    for (std::int64_t l = 0; l < m; ++l) {
      total += row[0] == bitxor(bitxor(col[0], 1), pow2(l)) ? 1.0 : 0.0;
    }
    return static_cast<double>(m) * total;
  };
}

// the row variable named k, as the family's: renaming l := k in B would be right, in A it would capture
TEST_F(AnchoredTest, AComprehensionNamedAsAFamilyVariableIsRenamedApart) {
  for (const std::int64_t m : {1, 2, 3}) {
    expectOperator(program("k"), {{"m", m}}, pow2(m), oracle(m));
  }
}

TEST_F(AnchoredTest, ADifferentRowNameIsTheSameOperator) {
  for (const std::int64_t m : {2, 3}) {
    expectOperator(program("i"), {{"m", m}}, pow2(m), oracle(m));
  }
}

// Σ_k Σ_l A_k·B_l·C with C a family of its own over an index named `inner` (Σ over one value of the identity), made
// outside the two sums and read inside them (the verifier rejects one made inside), A = X on bit k and B = X on bit l:
// Σ_k Σ_l X_k X_l
std::string programWithAFamilyInTheBody(const std::string &inner) {
  Program p("m >= 1", "2^m");
  const std::string c = p.sum(inner, "1", [&] { return p.comp("[$i == $j]"); });
  return p.finish(p.sum("k", "m", [&] {
    return p.sum("l", "m", [&] { return p.matmul({p.comp(pauliX("$k")), p.comp(pauliX("$l")), c}); });
  }));
}

Matrix oracleOfPairs(std::int64_t m) {
  return [=](const Value &row, const Value &col) -> std::complex<double> {
    double total = 0;
    for (std::int64_t k = 0; k < m; ++k) {
      for (std::int64_t l = 0; l < m; ++l) {
        total += row[0] == bitxor(bitxor(col[0], pow2(k)), pow2(l)) ? 1.0 : 0.0;
      }
    }
    return total;
  };
}

// The split's right side renames l to k in the body and exchanges them. Where a family of the body's own is named k (or
// l) the renaming would capture it, so it has no value there and the case does not apply: the sum is not split and is
// still the operator. Writing the right side with no body would be a compiler fault ("The right side must build a
// matrix").
TEST_F(AnchoredTest, ABodyWithAFamilyNamedAsAnIndexOfTheSplitIsNotSplit) {
  for (const std::string inner : {"k", "l", "q"}) {
    expectOperator(programWithAFamilyInTheBody(inner), {{"m", 2}}, pow2(2), oracleOfPairs(2));
  }
}

} // namespace
} // namespace marble::compile::testing
