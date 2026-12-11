// A padding flag that a square sum's branch control does not reach (Inventory.h's tolerant; LowerContext::branches)
// a constant diagonal's flags on its input, first, are written without the branch's
// control, since every member of the sum is 0 on padding. Each program at padded sizes, every column simulated against
// its matrix and the lemma equal to the circuit (expectEncodes): the identity beside another member, under a scale,
// in ⊗, in a sum of three, under Σ and ⊕, a product's right factor; and where the flags must keep the control: a
// product's left factor, a sum that is not square, an entry loader's diagonal. The mechanism's costs: InventoryTest's
// ATolerantGroupTakesNoBranch.

#include "CompileFixture.h"

namespace marble::compile::testing {
namespace {

class ToleranceTest : public CompileFixture {
protected:
  // The program `body` (its ops, %0 the result) at N, its headline's realization and T.
  std::pair<std::string, std::string> head(const std::string &body, std::int64_t n) {
    Request request;
    request.lower = false;
    request.targets.push_back({{"N", std::to_string(n)}});
    std::optional<std::unique_ptr<Compiled>> c = compile(program(body), request);
    if (!c || (*c)->report().frontier.empty()) {
      ADD_FAILURE() << diagnostics_;
      return {};
    }
    const compiler::ResultReport &h = (*c)->report().frontier.front();
    return {h.realization, h.t.at.front()};
  }
  static std::string program(const std::string &body) { return "marble.program \"N >= 2\" {\n" + body + "}"; }
};

const std::string kSquare = R"(!marble.matrix<["N"], ["N"]>)";
const std::string kIdentity =
    R"mb(  %i = marble.comp "i", "j" (#marble.scalar<"[$i == $j]">) : !marble.matrix<["N"], ["N"]>
)mb";
const std::string kUpper =
    R"mb(  %u = marble.comp "i", "j" (#marble.scalar<"[$i <= $j] * ($j + 1)">) : !marble.matrix<["N"], ["N"]>
)mb";

std::complex<double> upper(const Value &i, const Value &j) {
  return (i[0] <= j[0] ? 1.0 : 0.0) * static_cast<double>(j[0] + 1);
}
std::complex<double> identity(const Value &i, const Value &j) { return i == j ? 1.0 : 0.0; }

TEST_F(ToleranceTest, TheIdentityBesideAnotherMember) {
  const std::string body = kIdentity + kUpper + "  %s = marble.add %i, %u : (" + kSquare + ", " + kSquare + ") -> " +
                           kSquare + "\n  marble.return %s : " + kSquare + "\n";
  expectEncodes(program(body), {3, 5, 6}, {"N"}, {"N"},
                [](const Value &i, const Value &j) { return identity(i, j) + upper(i, j); });
  EXPECT_NE(head(body, 5).first.find("diagonal⟨identity⟩"), std::string::npos);
}

TEST_F(ToleranceTest, UnderAScaleAndInNestedSums) {
  const std::string scaled = kIdentity + kUpper + "  %m = marble.scale (#marble.scalar<\"-2\">) %i : " + kSquare +
                             "\n  %s = marble.add %u, %m : (" + kSquare + ", " + kSquare + ") -> " + kSquare +
                             "\n  marble.return %s : " + kSquare + "\n";
  expectEncodes(program(scaled), {3, 5}, {"N"}, {"N"},
                [](const Value &i, const Value &j) { return upper(i, j) - 2.0 * identity(i, j); });
  const std::string nested = kIdentity + kUpper +
                             R"(  %l = marble.comp "i", "j" (#marble.scalar<"[$i == $j + 1]">) : )" + kSquare +
                             "\n  %s = marble.add %l, %u, %i : (" + kSquare + ", " + kSquare + ", " + kSquare +
                             ") -> " + kSquare + "\n  marble.return %s : " + kSquare + "\n";
  expectEncodes(program(nested), {3, 6}, {"N"}, {"N"}, [](const Value &i, const Value &j) {
    return (i[0] == j[0] + 1 ? 1.0 : 0.0) + upper(i, j) + identity(i, j);
  });
}

TEST_F(ToleranceTest, InAKronUnderASum) {
  const std::string pair = R"(!marble.matrix<["2", "N"], ["2", "N"]>)";
  const std::string body =
      kIdentity + kUpper +
      "  %x = marble.comp \"i\", \"j\" (#marble.scalar<\"[$i == 1 - $j]\">) : !marble.matrix<[\"2\"], [\"2\"]>\n"
      "  %k = marble.kron %x, %i : (!marble.matrix<[\"2\"], [\"2\"]>, " +
      kSquare + ") -> " + pair + "\n  %w = marble.kron %x, %u : (!marble.matrix<[\"2\"], [\"2\"]>, " + kSquare +
      ") -> " + pair + "\n  %s = marble.add %k, %w : (" + pair + ", " + pair + ") -> " + pair +
      "\n  marble.return %s : " + pair + "\n";
  expectEncodes(program(body), {3, 5}, {"2", "N"}, {"2", "N"}, [](const Value &i, const Value &j) {
    const double x = i[0] == 1 - j[0] ? 1.0 : 0.0;
    return x * (identity(Value{i[1]}, Value{j[1]}) + upper(Value{i[1]}, Value{j[1]}));
  });
}

// The identity as a product's left factor: its flags are on the product's middle, not on the sum's input, so they keep
// the branch's control; the sum of the same matrix with the identity a member costs fewer T.
TEST_F(ToleranceTest, AProductsLeftFactorKeepsTheControl) {
  const std::string product = kIdentity + kUpper + "  %p = marble.matmul %i, %u : (" + kSquare + ", " + kSquare +
                              ") -> " + kSquare + "\n  %s = marble.add %p, %i : (" + kSquare + ", " + kSquare +
                              ") -> " + kSquare + "\n  marble.return %s : " + kSquare + "\n";
  expectEncodes(program(product), {3, 5}, {"N"}, {"N"},
                [](const Value &i, const Value &j) { return upper(i, j) + identity(i, j); });
}

// A sum whose rows and columns differ: a member's rows on the input's qubits are not its columns, so no flag of its is
// tolerated.
TEST_F(ToleranceTest, ASumThatIsNotSquare) {
  const std::string wide = R"(!marble.matrix<["N", "2"], ["N", "3"]>)";
  const std::string body =
      kIdentity +
      "  %r = marble.comp \"i\", \"j\" (#marble.scalar<\"[$i <= $j]\">) : !marble.matrix<[\"2\"], [\"3\"]>\n"
      "  %q = marble.comp \"i\", \"j\" (#marble.scalar<\"$i + $j + 1\">) : !marble.matrix<[\"2\"], [\"3\"]>\n"
      "  %a = marble.kron %i, %r : (" +
      kSquare + R"(, !marble.matrix<["2"], ["3"]>) -> )" + wide + "\n  %b = marble.kron %i, %q : (" + kSquare +
      R"(, !marble.matrix<["2"], ["3"]>) -> )" + wide + "\n  %s = marble.add %a, %b : (" + wide + ", " + wide +
      ") -> " + wide + "\n  marble.return %s : " + wide + "\n";
  expectEncodes(program(body), {3, 5}, {"N", "2"}, {"N", "3"}, [](const Value &i, const Value &j) {
    const double same = i[0] == j[0] ? 1.0 : 0.0;
    return same * ((i[1] <= j[1] ? 1.0 : 0.0) + static_cast<double>(i[1] + j[1] + 1));
  });
}

// Σ and ⊕ around a sum with the identity (the family's register apart from the input), the identity as a product's
// right factor (its flags first, on the product's input), a sum whose member is an entry loader (its diagonal's flags
// after U_R: under the branch): each simulated, the lemma equal to the circuit.
TEST_F(ToleranceTest, FamiliesARightFactorAndTheEntryLoader) {
  const std::string family = "  %f = marble.sum \"a\" : !marble.shape<[\"2\"]> {\n" + kIdentity + kUpper +
                             "    %s = marble.add %i, %u : (" + kSquare + ", " + kSquare + ") -> " + kSquare +
                             "\n    marble.yield %s : " + kSquare + "\n  } : " + kSquare +
                             "\n  marble.return %f : " + kSquare + "\n";
  expectEncodes(program(family), {3, 5}, {"N"}, {"N"},
                [](const Value &i, const Value &j) { return 2.0 * (identity(i, j) + upper(i, j)); });
  const std::string pair = R"(!marble.matrix<["2", "N"], ["2", "N"]>)";
  const std::string select = "  %f = marble.dsum \"a\" : !marble.shape<[\"2\"]> {\n" + kIdentity +
                             R"(    %w = marble.comp "i", "j" (#marble.scalar<"($a + 1) * [$i <= $j]">) : )" + kSquare +
                             "\n    %s = marble.add %i, %w : (" + kSquare + ", " + kSquare + ") -> " + kSquare +
                             "\n    marble.yield %s : " + kSquare + "\n  } : " + pair +
                             "\n  marble.return %f : " + pair + "\n";
  expectEncodes(program(select), {3, 5}, {"2", "N"}, {"2", "N"}, [](const Value &i, const Value &j) {
    return i[0] != j[0]
               ? 0.0
               : identity(Value{i[1]}, Value{j[1]}) + static_cast<double>(i[0] + 1) * (i[1] <= j[1] ? 1.0 : 0.0);
  });
  const std::string right = kIdentity + kUpper + "  %p = marble.matmul %u, %i : (" + kSquare + ", " + kSquare +
                            ") -> " + kSquare + "\n  %s = marble.add %p, %i : (" + kSquare + ", " + kSquare + ") -> " +
                            kSquare + "\n  marble.return %s : " + kSquare + "\n";
  expectEncodes(program(right), {3, 5}, {"N"}, {"N"},
                [](const Value &i, const Value &j) { return upper(i, j) + identity(i, j); });
  const std::string entry = kIdentity +
                            "  %e = marble.comp \"i\", \"j\" (#marble.scalar<\"1 / ($i - $j + 0.5)\">) : " + kSquare +
                            "\n  %s = marble.add %e, %i : (" + kSquare + ", " + kSquare + ") -> " + kSquare +
                            "\n  marble.return %s : " + kSquare + "\n";
  expectEncodes(program(entry), {3, 5}, {"N"}, {"N"}, [](const Value &i, const Value &j) {
    return 1 / (static_cast<double>(i[0] - j[0]) + 0.5) + identity(i, j);
  });
}

} // namespace
} // namespace marble::compile::testing
