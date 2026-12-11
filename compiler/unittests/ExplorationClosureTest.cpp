#include <array>
#include <cmath>
#include <cstdint>
#include <format>
#include <numeric>

#include "CompileFixture.h"
#include "RuleClosure.h"
#include "Saturate/ExplorationDeclaration.h"
#include "Saturate/Explore.h"
#include "Saturate/Seed.h"
#include "Saturate/ZeroClasses.h"
#include "Select/Selection.h"
#include "marble/math/Sorting.h"
#include "marble/math/Views.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/MemoryBuffer.h"

namespace marble::compile::testing {
namespace {

using saturate::Seeded;

constexpr std::string_view kMatrix = R"(!marble.matrix<["2 ^ n"], ["2 ^ n"]>)";
constexpr std::string_view kTwo = R"(!marble.matrix<["2"], ["2"]>)";
constexpr std::string_view kPair = R"(!marble.matrix<["2 ^ n", "2"], ["2 ^ n", "2"]>)";

std::string comprehension(std::string_view result, std::string_view entry, std::string_view type = kMatrix) {
  return std::format("  %{} = marble.comp \"i\", \"j\" (#marble.scalar<\"{}\">) : {}\n", result, entry, type);
}

std::string binary(std::string_view result, std::string_view operation, std::string_view left, std::string_view right,
                   std::string_view leftType, std::string_view rightType, std::string_view resultType) {
  return std::format("  %{} = marble.{} %{}, %{} : ({}, {}) -> {}\n", result, operation, left, right, leftType,
                     rightType, resultType);
}

std::string family(std::string_view result, std::string_view index, std::string_view body,
                   std::string_view bodyResult) {
  return std::format("  %{} = marble.sum \"{}\" : !marble.shape<[\"2\"]> {{\n{}  marble.yield %{} : {}\n  }} : {}\n",
                     result, index, body, bodyResult, kMatrix, kMatrix);
}

std::string program(std::string_view body, std::string_view type = kMatrix) {
  return std::format("marble.program \"n >= 6\" {{\n{}  marble.return %out : {}\n}}", body, type);
}

// One distinct bracket to complement in each summand: the normal form's comprehensions each gain one split, so the
// alternatives grow with the brackets, one each, never with the subsets of them.
std::string bracketComplement(int parts) {
  std::string entry = "[$i != $j]";
  for (int part = 1; part < parts; ++part) {
    entry += std::format(" + [$i != ($j + {}) mod (2 ^ n)]", part);
  }
  return program(comprehension("out", entry));
}

std::string bracketSigns(int parts) {
  std::string entry = "[$i == $j xor 1]";
  for (int part = 0; part < parts; ++part) {
    entry += std::format(" * [($i >> {} & 1) == ($j >> {} & 1)]", part, part + 1);
  }
  return program(comprehension("out", entry));
}

std::string windows(int parts) {
  std::string entry = "[$i == $j]";
  for (int part = 1; part <= parts; ++part) {
    entry += std::format(" + {} * [$i == ($j + {}) mod (2 ^ n)]", part + 1, part);
  }
  return program(comprehension("out", entry));
}

std::string earlySplit(int parts) {
  std::string entry;
  for (int part = 0; part <= parts; ++part) {
    if (part > 0) {
      entry += " + ";
    }
    entry += std::format("[$i.1 == {} and $j.1 == 0] * ($i.2 + 2 * $j.2)", part);
  }
  return program(comprehension("out", entry, kPair), kPair);
}

std::string orderSplit(int parts) {
  auto body = comprehension("left", "[$i == ($j + $a) mod (2 ^ n)]");
  std::string right = "[$i == $j] * ($b + 1)";
  for (int part = 1; part < parts; ++part) {
    right += std::format(" * ($b + {})", part + 1);
  }
  body += comprehension("right", right);
  body += binary("product", "matmul", "left", "right", kMatrix, kMatrix, kMatrix);
  return program(family("out", "a", family("inside", "b", body, "product"), "inside"));
}

std::string offsets(int parts) {
  std::string entry = "1 + (($i - $j) mod (2 ^ n))";
  for (int part = 1; part < parts; ++part) {
    entry += std::format(" + [(($i - $j) mod (2 ^ n)) < {}]", part);
  }
  return program(comprehension("out", entry));
}

enum class SumExample : std::uint8_t { merging, commonScale, likeTerms };

std::string matrixSum(int parts, SumExample example) {
  const bool kronecker = example == SumExample::merging;
  const auto type = kronecker ? kPair : kMatrix;
  std::string body;
  if (kronecker) {
    body += comprehension("leading", "[$i == ($j + 1) mod (2 ^ n)]");
  }
  for (int part = 0; part <= parts; ++part) {
    const auto index = std::to_string(part);
    const auto piece = "piece" + index;
    const auto value = "value" + index;
    if (kronecker) {
      body += comprehension(value, std::format("$i + {} * $j", part + 1), kTwo);
      body += binary(piece, "kron", "leading", value, kMatrix, kTwo, type);
    } else {
      const auto entry =
          example == SumExample::commonScale ? std::format("[$i == ($j + {}) mod (2 ^ n)]", part + 1) : "[$i == $j]";
      body += comprehension(value, entry);
      const int coefficient = example == SumExample::commonScale ? 2 : part + 1;
      body += std::format("  %{} = marble.scale (#marble.scalar<\"{}\">) %{} : {}\n", piece, coefficient, value, type);
    }
  }
  std::string operands;
  std::string types;
  for (int part = 0; part <= parts; ++part) {
    if (part > 0) {
      operands += ", ";
      types += ", ";
    }
    operands += std::format("%piece{}", part);
    types += type;
  }
  body += std::format("  %out = marble.add {} : ({}) -> {}\n", operands, types, type);
  return program(body, type);
}

std::string merging(int parts) { return matrixSum(parts, SumExample::merging); }
std::string commonScale(int parts) { return matrixSum(parts, SumExample::commonScale); }
std::string likeTerms(int parts) { return matrixSum(parts, SumExample::likeTerms); }

std::string familyWeights(int parts) {
  std::string entry = "[ $i == ($j + $a) mod (2 ^ n) ]";
  for (int part = 1; part <= parts; ++part) {
    entry += std::format(" * ($a + {})", part);
  }
  return program(family("out", "a", comprehension("value", entry), "value"));
}

// One exponential holding a real part and a turn in each summand: each is tried once as a phase times the exponential
// of its real part, so the alternatives grow with the summands.
std::string phaseExtraction(int parts) {
  std::string entry;
  for (int part = 1; part <= parts; ++part) {
    entry += std::format("{}[$i == ($j + {}) mod (2 ^ n)] * exp((2 * pi * im - {}) * $i / 2 ^ n)",
                         part == 1 ? "" : " + ", part, part);
  }
  return program(comprehension("out", entry));
}

struct Example {
  std::string_view rule;
  std::string (*source)(int);
};

constexpr std::array kExamples{
    Example{.rule = "bracket complement", .source = bracketComplement},
    Example{.rule = "bracket signs", .source = bracketSigns},
    Example{.rule = "windows", .source = windows},
    Example{.rule = "early split", .source = earlySplit},
    Example{.rule = "order split", .source = orderSplit},
    Example{.rule = "offsets", .source = offsets},
    Example{.rule = "merging", .source = merging},
    Example{.rule = "common scale", .source = commonScale},
    Example{.rule = "like terms", .source = likeTerms},
    Example{.rule = "family weights", .source = familyWeights},
    Example{.rule = "phase extraction", .source = phaseExtraction},
};

class ExplorationClosureTest : public CompileFixture, public ::testing::WithParamInterface<Example> {};

TEST_P(ExplorationClosureTest, GeneratedEntriesReachClosureWithinLinearGrowth) {
  const auto &[rule, source] = GetParam();
  constexpr std::array sizes{2, 4, 8, 16, 32, 64};
  constexpr std::array signSizes{16, 32, 64, 128, 256, 512};
  constexpr std::array complementSizes{4, 8, 16, 32, 64, 128};
  // The sign fixture includes shifts below and above the declared minimum
  // width. Use the larger rungs to measure growth after that transition.
  const auto &ladder = rule == "bracket signs" ? signSizes : rule == "bracket complement" ? complementSizes : sizes;
  std::array<std::size_t, sizes.size()> isolatedCounts{};
  std::array<std::size_t, sizes.size()> combinedCounts{};
  std::array<std::uint64_t, sizes.size()> combinedWork{};
  const auto names = saturate::explorationRuleNames();
  auto excluded = std::set<std::string>(names.begin(), names.end());
  ASSERT_EQ(excluded.erase(std::string(rule)), 1U);
  RecordProperty("rule", std::string(rule));
  bool ruleApplied = false;
  for (const auto &[rung, parts] : llvm::enumerate(ladder)) {
    SCOPED_TRACE(std::format("{} with {} parts", rule, parts));
    const auto input = source(parts);
    auto module = mlir::parseSourceString<mlir::ModuleOp>(input, &context_);
    ASSERT_TRUE(module) << diagnostics_ << input;
    std::optional<std::unique_ptr<Seeded>> seeded = saturate::seed(*module->getOps<ProgramOp>().begin(), {});
    ASSERT_TRUE(seeded.has_value());
    const auto initial = (*seeded)->graph->nodeCount();
    compiler::Report trace;
    ASSERT_TRUE(mlir::succeeded(saturate::explore(**seeded, excluded, trace)));
    ASSERT_FALSE(trace.explorationStopped);
    ASSERT_TRUE(trace.explorationNotFinished.empty());
    const std::size_t forms = (*seeded)->graph->nodeCount();
    const auto counted =
        llvm::find_if(trace.trace.explorationRules, [&](const auto &count) { return count.first == rule; });
    ASSERT_NE(counted, trace.trace.explorationRules.end());
    EXPECT_EQ(forms - initial, counted->second);
    ruleApplied |= counted->second > 0;
    isolatedCounts[rung] = forms;
    RecordProperty(std::format("source_{}", parts), input);
    RecordProperty(std::format("forms_{}", parts), static_cast<int>(forms));

    auto sharedModule = mlir::parseSourceString<mlir::ModuleOp>(input, &context_);
    ASSERT_TRUE(sharedModule) << diagnostics_;
    std::optional<std::unique_ptr<Seeded>> shared = saturate::seed(*sharedModule->getOps<ProgramOp>().begin(), {});
    ASSERT_TRUE(shared.has_value());
    compiler::Report fullTrace;
    const auto &math = (*shared)->queries->context();
    math.settle_work();
    const auto before = math.work_spent();
    ASSERT_TRUE(mlir::succeeded(saturate::explore(**shared, {}, fullTrace)));
    math.settle_work();
    combinedWork[rung] = math.work_spent() - before;
    ASSERT_FALSE(fullTrace.explorationStopped);
    ASSERT_TRUE(fullTrace.explorationNotFinished.empty());
    const auto formsTogether = (*shared)->graph->nodeCount();
    combinedCounts[rung] = formsTogether;
    RecordProperty(std::format("forms_together_{}", parts), static_cast<int>(formsTogether));
  }
  // With dyadic rungs, the least-squares slope on the three upper rungs is the
  // log ratio between the extremes divided by the log size ratio.
  const auto slope = [&](const auto &counts) {
    constexpr auto middle = sizes.size() / 2;
    return std::log(static_cast<double>(counts.back()) / static_cast<double>(counts[middle])) /
           std::log(static_cast<double>(ladder.back()) / ladder[middle]);
  };
  // Allow for the integer granularity of a small number of published forms.
  EXPECT_LE(slope(isolatedCounts), 1.1) << ::testing::PrintToString(isolatedCounts);
  EXPECT_LE(slope(combinedCounts), 1.1) << ::testing::PrintToString(combinedCounts);
  EXPECT_LE(slope(combinedWork), 1.1) << ::testing::PrintToString(combinedWork);
  if (rule != "bracket signs") {
    EXPECT_TRUE(ruleApplied);
  }
}

void checkRulePriorities(mlir::MLIRContext &context, llvm::StringRef input) {
  using Result = std::pair<std::vector<std::vector<std::string>>, std::vector<std::string>>;
  const auto explore = [&](llvm::ArrayRef<std::size_t> priority) -> Result {
    auto module = mlir::parseSourceString<mlir::ModuleOp>(input, &context);
    if (!module) {
      ADD_FAILURE() << "could not parse the program";
      return {};
    }
    auto seeded = saturate::seed(*module->getOps<ProgramOp>().begin(), {});
    if (mlir::failed(seeded)) {
      ADD_FAILURE() << "could not seed exploration";
      return {};
    }
    compiler::Report report;
    EXPECT_TRUE(mlir::succeeded(saturate::exploreInOrder(**seeded, {}, report, priority)));
    EXPECT_FALSE(report.explorationStopped);
    EXPECT_TRUE(report.explorationNotFinished.empty());
    return {membersOf(**seeded), frontierOf(**seeded, 8)};
  };
  std::vector<std::size_t> order(saturate::explorationRuleNames().size());
  std::ranges::iota(order, std::size_t{0});
  const auto ordinary = explore(order);
  ASSERT_FALSE(ordinary.first.empty());
  ASSERT_FALSE(ordinary.second.empty());
  const auto check = [&](std::string_view permutation) {
    const auto permuted = explore(order);
    EXPECT_EQ(ordinary.second, permuted.second) << permutation;
    const auto [left, right] = std::ranges::mismatch(ordinary.first, permuted.first);
    EXPECT_EQ(left == ordinary.first.end(), right == permuted.first.end()) << permutation;
    if (left != ordinary.first.end() && right != permuted.first.end()) {
      EXPECT_EQ(*left, *right) << permutation;
    }
  };
  std::ranges::reverse(order);
  check("reversed rule priorities");
  std::ranges::rotate(order, order.begin() + 1);
  check("first rotation of reversed rule priorities");
  std::ranges::rotate(order, order.begin() + std::ssize(order) / 2);
  check("second rotation of reversed rule priorities");
}

TEST_P(ExplorationClosureTest, RulePriorityDoesNotChangeClasses) {
  const auto &[rule, source] = GetParam();
  SCOPED_TRACE(rule);
  checkRulePriorities(context_, source(3));
}

class CorpusExplorationTest : public CompileFixture {};

TEST_F(CorpusExplorationTest, RulePriorityDoesNotChangeClasses) {
  for (const auto *path : {"T01_entry_sum_subtracted.mlir", "W03.mlir", "W09.mlir", "worked/AW26.mlir"}) {
    SCOPED_TRACE(path);
    const auto file = llvm::MemoryBuffer::getFile(std::string(MARBLE_SOURCE_DIR "/compiler/test/normalize/") + path);
    ASSERT_TRUE(file) << file.getError().message();
    checkRulePriorities(context_, (*file)->getBuffer());
  }
}

class BracketSignsClosureTest : public CompileFixture {};

TEST_F(BracketSignsClosureTest, MixedComparisonsDoNotAddSpellingNodes) {
  const auto names = saturate::explorationRuleNames();
  auto excluded = std::set<std::string>(names.begin(), names.end());
  ASSERT_EQ(excluded.erase("bracket signs"), 1U);
  for (const int parts : {1, 2, 4, 8, 16}) {
    SCOPED_TRACE(parts);
    auto module = mlir::parseSourceString<mlir::ModuleOp>(bracketSigns(parts), &context_);
    ASSERT_TRUE(module);
    std::optional<std::unique_ptr<Seeded>> seeded = saturate::seed(*module->getOps<ProgramOp>().begin(), {});
    ASSERT_TRUE(seeded.has_value());
    auto &seed = **seeded;
    const auto compMembers = [&] {
      return llvm::count_if(seed.graph->nodes(seed.root), [&](saturate::NodeId member) {
        return seed.graph->node(member).kind == normalize::Kind::comp;
      });
    };
    const auto before = compMembers();
    compiler::Report trace;
    ASSERT_TRUE(mlir::succeeded(saturate::explore(seed, excluded, trace)));
    ASSERT_FALSE(trace.explorationStopped);
    ASSERT_TRUE(trace.explorationNotFinished.empty());
    EXPECT_EQ(compMembers(), before);
  }
}

class FamilyWeightsThroughSumTest : public CompileFixture {};

TEST_F(FamilyWeightsThroughSumTest, PreservesEachSummandsOwnWeight) {
  auto body = comprehension("first", "($a + 1) * [$i == $j]");
  body += comprehension("second", "($a + 2) * [$i == ($j + 1) mod (2 ^ n)]");
  body += binary("sum", "add", "first", "second", kMatrix, kMatrix, kMatrix);
  auto module = mlir::parseSourceString<mlir::ModuleOp>(program(family("out", "a", body, "sum")), &context_);
  ASSERT_TRUE(module) << diagnostics_;
  std::optional<std::unique_ptr<Seeded>> seeded = saturate::seed(*module->getOps<ProgramOp>().begin(), {});
  ASSERT_TRUE(seeded.has_value());
  auto &seed = **seeded;
  const auto family = llvm::find_if(seed.graph->nodes(seed.root),
                                    [&](saturate::NodeId node) { return seed.graph->node(node).term == seed.written; });
  ASSERT_NE(family, seed.graph->nodes(seed.root).end());
  const auto originalBody = seed.graph->node(*family).children.front();
  const auto names = saturate::explorationRuleNames();
  auto excluded = std::set<std::string>(names.begin(), names.end());
  ASSERT_EQ(excluded.erase("family weights"), 1U);
  compiler::Report trace;
  ASSERT_TRUE(mlir::succeeded(saturate::explore(seed, excluded, trace)));
  const auto isSeparatedSum = [&](saturate::NodeId node) {
    const auto &term = seed.terms->at(seed.graph->node(node).term);
    return term.kind == normalize::Kind::add && llvm::all_of(term.operands, [&](normalize::TermId operand) {
             return seed.terms->at(operand).kind == normalize::Kind::scale;
           });
  };
  EXPECT_TRUE(llvm::any_of(seed.graph->nodes(originalBody), isSeparatedSum));
}

namespace declaration = normalize::declaration;

template <class Orientation, bool HasFallback>
struct DistributesRectangularTensor : declaration::Rule<"distribute rectangular tensor"> {
  struct Tensor : declaration::Case {
    declaration::Matched<declaration::Matrix> a, b, c;
    [[nodiscard]] auto lhs() const { return kron(a, b + c); }
  };

  struct EqualRows : Tensor {
    [[nodiscard]] auto rhs() const { return kron(this->a, this->b) + kron(this->a, this->c); }
    [[nodiscard]] bool when() const { return rows_of(this->a).getSizes() == rows_of(this->b).getSizes(); }
  };

  struct ReverseSummands : Tensor {
    [[nodiscard]] auto rhs() const { return kron(this->a, this->c + this->b); }
  };

  using cases =
      std::conditional_t<HasFallback, declaration::Cases<EqualRows, ReverseSummands>, declaration::Cases<EqualRows>>;
  using transpose = Orientation;
};

TEST(ExplorationOrientation, EachViewChoosesItsOwnCase) {
  mlir::MLIRContext context;
  context.getOrLoadDialect<MarbleDialect>();
  constexpr std::string_view a = R"(!marble.matrix<["2"], ["3"]>)";
  constexpr std::string_view bc = R"(!marble.matrix<["4"], ["3"]>)";
  constexpr std::string_view result = R"(!marble.matrix<["2", "4"], ["3", "3"]>)";
  const auto text =
      program(comprehension("a", "$i+1", a) + comprehension("b", "$j+2", bc) + comprehension("c", "$i+$j+3", bc) +
                  binary("sum", "add", "b", "c", bc, bc, bc) + binary("out", "kron", "a", "sum", a, bc, result),
              result);
  const auto examine = [&](auto selected, bool publishesMirror, bool publishesFallback) {
    auto module = mlir::parseSourceString<mlir::ModuleOp>(text, &context);
    ASSERT_TRUE(module);
    auto seeded = saturate::seed(*module->getOps<ProgramOp>().begin(), {});
    ASSERT_TRUE(mlir::succeeded(seeded));
    // Start with the written graph so normalization's own distribution cannot
    // satisfy the assertion before the exploration rule runs.
    auto &seed = **seeded;
    seed.graph = std::make_unique<saturate::EGraph>(*seed.terms);
    seed.root = seed.graph->add(seed.written, {});
    compiler::Report report;
    const auto schedule = saturate::exploration::scheduleDeclaration<typename decltype(selected)::type>();
    ASSERT_TRUE(mlir::succeeded(saturate::exploration::exploreDeclarationForTesting(**seeded, report, schedule)));
    EXPECT_FALSE(report.explorationStopped);
    const auto &graph = *(*seeded)->graph;
    const auto distributed = [&](auto member) { return graph.node(member).kind == normalize::Kind::add; };
    const auto reversed = [&](auto member) {
      const auto &term = seed.terms->at(graph.node(member).term);
      if (term.kind != normalize::Kind::kron || term.operands.size() != 2) {
        return false;
      }
      const auto &sum = seed.terms->at(term.operands.back());
      const auto &initial = seed.terms->at(seed.written);
      const auto &written = seed.terms->at(initial.operands.back());
      return sum.kind == normalize::Kind::add && sum.operands.size() == 2 &&
             sum.operands.front() == written.operands.back() && sum.operands.back() == written.operands.front();
    };
    const auto members = graph.nodes(seed.root);
    EXPECT_EQ(llvm::any_of(members, distributed), publishesMirror);
    EXPECT_EQ(llvm::any_of(members, reversed), publishesFallback);
  };
  examine(std::type_identity<DistributesRectangularTensor<declaration::OnlyAsWritten, false>>{}, false, false);
  examine(std::type_identity<DistributesRectangularTensor<declaration::OnlyAsWritten, true>>{}, false, true);
  examine(std::type_identity<DistributesRectangularTensor<declaration::AlsoApply, false>>{}, true, false);
  examine(std::type_identity<DistributesRectangularTensor<declaration::AlsoApply, true>>{}, true, true);
}

INSTANTIATE_TEST_SUITE_P(Generated, ExplorationClosureTest, ::testing::ValuesIn(kExamples));

} // namespace
} // namespace marble::compile::testing
