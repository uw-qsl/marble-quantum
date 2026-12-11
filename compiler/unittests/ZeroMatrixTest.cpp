// warning[zero-matrix] (Saturate/ZeroClasses.cpp, Compile/Frontier.cpp): the
// program's result, or a piece of the selected realization, decided to be the zero matrix is reported, and its
// realization stays as written (an LCU of X and −X, at α = 2·σ₁(X)); a piece that is not zero is not reported.

#include "CompileFixture.h"

namespace marble::compile::testing {
namespace {

class ZeroMatrixTest : public CompileFixture {
protected:
  static constexpr const char *kType = R"(!marble.matrix<["2"], ["2"]>)";
  // The program on x = [[1, 2], [3, 4]], y = the identity, then `body` (its result %r).
  static std::string program(const std::string &body) {
    return std::string(R"mb(marble.program "" {
    marble.table @t : scalar ["4"] = ["1", "2", "3", "4"]
    %x = marble.comp "i", "j" (#marble.scalar<"@t{$i * 2 + $j}">) : )mb") +
           kType + R"mb(
    %y = marble.comp "i", "j" (#marble.scalar<"[$i == $j]">) : )mb" +
           kType + "\n" + body + "\n    marble.return %r : " + kType + "\n  }";
  }
  // The warnings with code zero-matrix of the compilation at one target (`target`), its failure flag in failed_.
  std::vector<std::string> zeroWarnings(const std::string &text, bool strict = false,
                                        const std::map<std::string, std::string> &target = {}) {
    Request request;
    request.lower = false;
    request.strict = strict;
    request.targets.push_back(target);
    std::optional<std::unique_ptr<Compiled>> c = compile(text, request);
    std::vector<std::string> out;
    if (!c) {
      ADD_FAILURE() << diagnostics_;
      return out;
    }
    failed_ = (*c)->failed();
    realization_ = (*c)->report().frontier.empty() ? "" : (*c)->report().frontier.front().realization;
    for (const compiler::Warning &w : (*c)->report().warnings) {
      if (w.code == "zero-matrix") {
        out.push_back(w.message);
      }
    }
    return out;
  }
  bool failed_ = false;
  std::string realization_;
};

// X − X: the result is the zero matrix, reported once, realized as the LCU of X and −X; the circuit is 0.
TEST_F(ZeroMatrixTest, XMinusX) {
  const std::string text = program(std::string("    %s = marble.scale (#marble.scalar<\"-1\">) %x : ") + kType +
                                   "\n    %r = marble.add %x, %s : (" + kType + ", " + kType + ") -> " + kType);
  const std::vector<std::string> warnings = zeroWarnings(text);
  ASSERT_EQ(warnings.size(), 1U);
  EXPECT_NE(warnings[0].find("the program's result is the zero matrix"), std::string::npos) << warnings[0];
  EXPECT_FALSE(failed_);
  EXPECT_NE(realization_.find('+'), std::string::npos) << realization_; // (a)'s realization: the LCU as written
  expectEncodesAt(text, {}, {2}, {2}, [](const Value &, const Value &) { return 0.0; });
  EXPECT_TRUE(zeroWarnings(text, true).size() == 1U && failed_); // an error under --strict, like every warning
}

// Y·(X − X) + Y on Qubits n, X the cyclic shift (j + 1) mod 2^n or the flip of bit 0: the program, read whole.
std::string zeroInside(std::string_view x) {
  const std::string type = R"(!marble.matrix<["2 ^ n"], ["2 ^ n"]>)";
  return R"mb(marble.program "n >= 1" {
    %x = marble.comp "i", "j" (#marble.scalar<")mb" +
         std::string(x) + R"mb(">) : )mb" + type + R"mb(
    %y = marble.comp "i", "j" (#marble.scalar<"[$i == $j]">) : )mb" +
         type + "\n    %s = marble.scale (#marble.scalar<\"-1\">) %x : " + type + "\n    %z = marble.add %x, %s : (" +
         type + ", " + type + ") -> " + type + "\n    %p = marble.matmul %y, %z : (" + type + ", " + type + ") -> " +
         type + "\n    %r = marble.add %p, %y : (" + type + ", " + type + ") -> " + type +
         "\n    marble.return %r : " + type + "\n  }";
}

// A zero piece inside a larger program: Y·(X − X) + Y with X a cyclic shift. The piece X − X is a class exploration
// decides is zero, and since the zero parts of a right side are left out of what is added (a part proved
// zero never costs), the realization is Y alone: no zero piece is realized as written, and none is reported (the
// warning says "the piece ... is realized as written"). The result is not zero and still encodes. The root case of the
// same warning ("the program's result is the zero matrix ...") is held by WhatIsAndIsNotZero below.
TEST_F(ZeroMatrixTest, AZeroPieceInsideAProgramIsNotRealized) {
  const std::string text = zeroInside("[$i == ($j + 1) mod 2 ^ n]");
  EXPECT_TRUE(zeroWarnings(text, false, {{"n", "2"}}).empty());
  EXPECT_FALSE(failed_);
  expectEncodesAt(text, {{"n", 2}}, {4}, {4}, [](const Value &r, const Value &c) { return r[0] == c[0] ? 1.0 : 0.0; });
}

// With X a flip of bit 0, the whole program is one bit-local window at a fixed position (an anchored family of one
// member), whose matrix is Y: realized so, no zero piece is realized as written, and none is reported.
TEST_F(ZeroMatrixTest, AZeroPieceInsideABitLocalWindowIsNotRealized) {
  const std::string text = zeroInside("[$i == $j xor 1]");
  EXPECT_TRUE(zeroWarnings(text, false, {{"n", "2"}}).empty());
  EXPECT_FALSE(failed_);
  expectEncodesAt(text, {{"n", 2}}, {4}, {4}, [](const Value &r, const Value &c) { return r[0] == c[0] ? 1.0 : 0.0; });
}

// A comprehension whose weight is 0 on its range ([i == j + 2] on Range 2), a zero scale, and the nonzero programs:
// reported or not reported as they are.
TEST_F(ZeroMatrixTest, WhatIsAndIsNotZero) {
  const std::string none = std::string("    %r = marble.add %x, %y : (") + kType + ", " + kType + ") -> " + kType;
  EXPECT_TRUE(zeroWarnings(program(none)).empty());
  const std::string zeroScale = std::string("    %r = marble.scale (#marble.scalar<\"0\">) %x : ") + kType;
  EXPECT_EQ(zeroWarnings(program(zeroScale)).size(), 1U);
  const std::string zeroComp =
      std::string(R"(    %r = marble.comp "i", "j" (#marble.scalar<"[$i == $j + 2]">) : )") + kType;
  EXPECT_EQ(zeroWarnings(program(zeroComp)).size(), 1U);
  const std::string lost = std::string("    %s = marble.scale (#marble.scalar<\"-1\">) %y : ") + kType +
                           "\n    %r = marble.add %x, %y, %s : (" + kType + ", " + kType + ", " + kType + ") -> " +
                           kType;
  EXPECT_TRUE(zeroWarnings(program(lost)).empty()); // X + Y − Y is X
}

} // namespace
} // namespace marble::compile::testing
