// The cost models through compiler::compile (Entry.h), each call its own context: no flag
// and t+r give the same bytes, report and files, on several programs; the same program twice the same bytes under each
// model; the second headline's circuit is the `.cost.qasm` under every model, its headline named by the model's cost;
// compiler::costModel reads a name as the compilation does, and a malformed one is refused with its reason.

#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "marble/compiler/Entry.h"
#include "marble/compiler/Report.h"

namespace marble::compiler {
namespace {

// The 2 × 2 table block and the FEM matrix as `marble core` writes them, the identity, and a periodic stencil.
constexpr const char *kL22 = R"mb(!m = !marble.matrix<["2"], ["2"]>
module {
  marble.program "" {
    marble.table @c : scalar ["2"] = ["0.5", "0.1"]
    %0 = marble.comp "i", "j" (#marble.scalar<"@c{$i} * 2 ^ 1 ^ 2 * -1 ^ 2 + ($i - 1 >> 1) * [$i == $j]">) : !m
    marble.return %0 : !m
  }
})mb";
constexpr const char *kL16 = R"mb(!m = !marble.matrix<["N + 1"], ["N", "2"]>
!m1 = !marble.matrix<["N", "2"], ["N", "2"]>
!m2 = !marble.matrix<["N", "2"], ["N + 1"]>
!m3 = !marble.matrix<["N + 1"], ["N + 1"]>
module {
  marble.program "N >= 1" {
    marble.table @kel : scalar ["2", "2"] = ["1", "-1", "-1", "1"]
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i == $j.1 + $j.2]">) : !m
    %1 = marble.comp "i", "j" (#marble.scalar<"[$i.1 == $j.1] * @kel{$i.2, $j.2}">) : !m1
    %2 = marble.adjoint %0 : !m -> !m2
    %3 = marble.matmul %0, %1, %2 : (!m, !m1, !m2) -> !m3
    marble.return %3 : !m3
  }
})mb";
constexpr const char *kDiagonal = R"(!m = !marble.matrix<["n"], ["n"]>
module {
  marble.program "n >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i == $j]">) : !m
    marble.return %0 : !m
  }
}
)";
constexpr const char *kStencil = R"mb(!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 2" {
    %0 = marble.comp "i", "j" (#marble.scalar<"2 * [$i == $j] - [$j == ($i + 1) mod N] - [$i == ($j + 1) mod N]">) : !m
    marble.return %0 : !m
  }
})mb";

struct Case {
  const char *text;
  std::map<std::string, std::vector<std::string>> targets;
};
const std::vector<Case> &cases() {
  static const std::vector<Case> out{{.text = kL22, .targets = {}},
                                     {.text = kL16, .targets = {{"N", {"1", "2", "3"}}}},
                                     {.text = kDiagonal, .targets = {{"n", {"2", "5"}}}},
                                     {.text = kStencil, .targets = {{"N", {"4", "8"}}}}};
  return out;
}

TEST(CostModelEntry, NoFlagAndTPlusRGiveTheSameBytes) {
  for (const Case &c : cases()) {
    for (const bool lower : {true, false}) {
      const auto none = compile(c.text, {.targets = c.targets, .lower = lower});
      const auto named = compile(c.text, {.targets = c.targets, .lower = lower, .cost = "t+r"});
      ASSERT_TRUE(none.has_value());
      ASSERT_TRUE(named.has_value());
      EXPECT_EQ(none->report, named->report);
      EXPECT_EQ(none->files, named->files);
      EXPECT_EQ(none->diagnostics, named->diagnostics);
      EXPECT_EQ(none->report.find("costModel"), std::string::npos);
      EXPECT_EQ(none->report.find("\"model\""), std::string::npos);
    }
  }
}

TEST(CostModelEntry, EachModelGivesTheSameBytesTwice) {
  for (const char *cost : {"t+r", "t@1e-3", "t@1e-10", "clifford+t@1e-10", "clifford+t@1/1024"}) {
    for (const Case &c : cases()) {
      const auto first = compile(c.text, {.targets = c.targets, .cost = cost});
      const auto second = compile(c.text, {.targets = c.targets, .cost = cost});
      ASSERT_TRUE(first.has_value()) << cost;
      ASSERT_TRUE(second.has_value()) << cost;
      EXPECT_EQ(first->report, second->report) << cost;
      EXPECT_EQ(first->files, second->files) << cost;
    }
  }
}

// The 2 × 2 table block under t@1e-10: dense⟨σ₁⟩ the least α in program.qasm, the sum of products the least α·(T +
// 100·R) in program.cost.qasm; under t+r one result is both, one file.
TEST(CostModelEntry, TheSecondHeadlinesFileUnderAModel) {
  const auto plain = compile(kL22, {});
  const auto fine = compile(kL22, {.cost = "t@1e-10"});
  ASSERT_TRUE(plain.has_value());
  ASSERT_TRUE(fine.has_value());
  const auto counted = [](const CompileResult &r) {
    std::vector<std::string> out;
    for (const auto &[name, text] : r.files) {
      if (!name.ends_with(".unitary.qasm")) {
        out.push_back(name);
      }
    }
    return out;
  };
  EXPECT_EQ(counted(*plain), std::vector<std::string>{"program.qasm"});
  EXPECT_EQ(counted(*fine), (std::vector<std::string>{"program.qasm", "program.cost.qasm"}));
  EXPECT_NE(fine->report.find("\"headline\": \"least α·(T + 100·R)\""), std::string::npos);
  EXPECT_NE(fine->report.find("\"file\": \"program.cost.qasm\""), std::string::npos);
  EXPECT_NE(fine->report.find("\"costModel\": {"), std::string::npos);
}

TEST(CostModelEntry, WideDecimalExponentsCannotChangeSign) {
  for (const std::string_view magnitude :
       {"16777215", "16777216", "16777217", "9223372036854775808", "18446744073709551615", "18446744073709551616"}) {
    for (const auto sign : {"", "+", "-"}) {
      for (const auto mantissa : {"1", "1.0"}) {
        const auto name = std::string("t@") + mantissa + "e" + sign + std::string(magnitude);
        const auto result = costModel(name);
        ASSERT_FALSE(result.has_value()) << name;
        const std::string_view reason =
            std::string_view(sign) == "-" ? "[out of a resource: number_bits:" : "not in (0, 1)";
        EXPECT_NE(result.error().find(reason), std::string::npos) << name << ": " << result.error();
      }
    }
  }
}

TEST(CostModelEntry, AModelIsReadAsTheCompilationReadsIt) {
  const auto plain = costModel("t+r");
  ASSERT_TRUE(plain.has_value());
  EXPECT_EQ(plain->measure, "T + R");
  EXPECT_EQ(plain->headline, std::string(kLeastCost));
  EXPECT_FALSE(plain->epsilon.has_value());
  EXPECT_FALSE(plain->rotationT.has_value());
  EXPECT_FALSE(plain->rotationCliffords.has_value());
  const auto every = costModel("clifford+t@2.5e-7");
  ASSERT_TRUE(every.has_value());
  EXPECT_EQ(every->epsilon, std::optional<std::string>("1/4000000"));
  EXPECT_EQ(every->rotationT, std::optional<std::string>("66")); // 3·log₂(4·10⁶) = 65.79
  EXPECT_EQ(every->rotationCliffords, std::optional<std::string>("67"));
  EXPECT_EQ(every->measure, "T + C + 133·R");
  for (const auto &[name, says] : {std::pair("bogus", "unknown cost model"), std::pair("t@1", "not in (0, 1)"),
                                   std::pair("clifford+t", "needs ε")}) {
    const auto read = costModel(name);
    ASSERT_FALSE(read.has_value()) << name;
    EXPECT_NE(read.error().find(says), std::string::npos) << read.error();
    const auto compiled = compile(kDiagonal, {.targets = {{"n", {"2"}}}, .cost = name});
    ASSERT_FALSE(compiled.has_value()) << name;
    EXPECT_NE(compiled.error().find(says), std::string::npos) << compiled.error();
  }
}

} // namespace
} // namespace marble::compiler
