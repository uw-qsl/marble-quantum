#include "Entry/Compilation.h"
#include "Lower/Lower.h"
#include "Select/ExactSelectionBounds.h"
#include "marble/Circuit/Count.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/StringExtras.h"

#include <format>

#include <gtest/gtest.h>

namespace marble::select::exact_selection {
namespace {

class IdentityOffer final : public construct::Construction {
public:
  IdentityOffer(unsigned ancillas, unsigned temporaries) : ancillas_(ancillas), temporaries_(temporaries) {}
  [[nodiscard]] std::string_view name() const override { return "generated identity"; }

  mlir::LogicalResult lower(construct::LowerContext &context, const construct::Leaf &, llvm::ArrayRef<circuit::Qubit>,
                            llvm::ArrayRef<circuit::Qubit>) const override {
    if (ancillas_ != 0) {
      context.builder.postselect(context.builder.alloc(ancillas_));
    }
    if (temporaries_ != 0) {
      context.builder.free(context.builder.temporary(temporaries_));
    }
    return mlir::success();
  }

private:
  unsigned ancillas_;
  unsigned temporaries_;
};

TEST(RequestFloorTest, TheCompletedFloorKeepsEveryReferencePoint) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): each read follows an ASSERT_TRUE that the value is present
  const IdentityOffer useWorkspace(0, 4);
  const IdentityOffer keepAncillas(3, 0);
  const IdentityOffer fallback(1, 4);
  for (const int width : {2, 3, 4, 5}) {
    SCOPED_TRACE(width);
    compiler::detail::Compilation compilation(math::Budget{});
    auto program = compilation.read(std::format(R"mlir(module {{
      marble.program "" {{
        %a = marble.comp "i", "j" (#marble.scalar<"[$i == $j]">) : !marble.matrix<["{0}"], ["{0}"]>
        %b = marble.comp "i", "j" (#marble.scalar<"[$i == $j]">) : !marble.matrix<["2"], ["2"]>
        %t = marble.kron %a, %b, %b : (!marble.matrix<["{0}"], ["{0}"]>, !marble.matrix<["2"], ["2"]>,
             !marble.matrix<["2"], ["2"]>) -> !marble.matrix<["{0}", "2", "2"], ["{0}", "2", "2"]>
        marble.return %t : !marble.matrix<["{0}", "2", "2"], ["{0}", "2", "2"]>
      }}
    }})mlir",
                                                1U << static_cast<unsigned>(width)));
    ASSERT_TRUE(program) << compilation.collected();
    auto seed = saturate::seed(*program, {});
    ASSERT_TRUE(mlir::succeeded(seed));
    auto &seeded = **seed;
    auto &queries = *seeded.queries;
    auto &terms = *seeded.terms;
    const auto tensorTerm = terms.at(seeded.written);
    ASSERT_EQ(tensorTerm.kind, normalize::Kind::kron);
    ASSERT_EQ(tensorTerm.operands.size(), 3U);
    seeded.graph = std::make_unique<saturate::EGraph>(terms);
    seeded.root = seeded.graph->add(seeded.written, {});
    const auto graphComponents = seeded.graph->components();
    ASSERT_TRUE(llvm::all_of(graphComponents, [](const auto &component) { return component.size() == 1; }));

    math::ExactExprs exact(queries.context(), queries.formulas());
    const compile::TargetSet targets({math::Names{}}, {});
    const std::set<std::string, std::less<>> logParams;
    const CostModel model;
    Combine combine{.exact = exact, .queries = queries, .logParams = logParams, .model = model};
    construct::MatchContext match{
        .queries = queries, .build = *seeded.build, .exact = exact, .fixed = targets.fixedNames()};
    Selector selector(seeded, combine, match, targets);
    auto plan = buildPlan(selector, seeded);
    ASSERT_TRUE(mlir::succeeded(plan));
    auto &result = plan->stages[plan->root];
    ASSERT_EQ(result.operands.size(), 1U);
    const auto &top = plan->stages[result.operands.front()];
    const auto &prefix = plan->stages[top.operands.front()];
    auto &last = plan->stages[top.operands.back()];
    auto &first = plan->stages[prefix.operands.front()];
    auto &middle = plan->stages[prefix.operands.back()];
    ASSERT_EQ(top.op, Op::kron);
    ASSERT_EQ(prefix.op, Op::kron);

    const auto number = [&](int value) { return exact.number(math::Rational(value)); };
    const auto makeOffer = [&](const Stage &stage, normalize::TermId term, const IdentityOffer &construction, int width,
                               int ancillas, int peak) {
      return leaf(combine, stage.cls, term, stage.type,
                  {.construction = &construction,
                   .alpha = number(1),
                   .inventory = {.width = number(width), .ancillas = number(ancillas), .temporaries = number(peak)},
                   .countClaim = ExactCount{}});
    };
    const auto firstWithWorkspace = makeOffer(first, tensorTerm.operands[0], useWorkspace, width, 0, 4);
    const auto firstWithAncillas = makeOffer(first, tensorTerm.operands[0], keepAncillas, width, 3, 0);
    const auto small = makeOffer(middle, tensorTerm.operands[1], useWorkspace, 1, 0, 4);
    const auto direct = makeOffer(result, seeded.written, fallback, width + 2, 1, 4);
    first.offers.assign({firstWithWorkspace, firstWithAncillas});
    middle.offers.assign({small});
    last.offers.assign({small});
    result.offers.assign({direct});
    ASSERT_TRUE(mlir::succeeded(selector.values(firstWithWorkspace)));

    const math::Names resolved;
    compiler::ExactSelectionWork work;
    TargetPricing pricing(selector, combine, seeded, 0, resolved, work);
    const auto read = [&](const RealizationRef &realization) {
      auto label = pricing.price(realization, {});
      EXPECT_TRUE(label && *label);
      return label.value().value();
    };
    const auto tensorWith = [&](const RealizationRef &firstChoice) {
      const auto prefixCircuit = assemble(combine, seeded, prefix, {firstChoice, small});
      EXPECT_TRUE(mlir::succeeded(prefixCircuit));
      const auto whole = assemble(combine, seeded, top, {*prefixCircuit, small});
      EXPECT_TRUE(mlir::succeeded(whole));
      return read(*whole);
    };
    const auto usingWorkspace = read(firstWithWorkspace);
    const auto usingAncillas = read(firstWithAncillas);
    const auto other = read(small);
    const auto witness = read(direct);
    const auto cheapest = tensorWith(firstWithWorkspace);
    const auto firstTensor = tensorWith(firstWithAncillas);

    // Each of the first-result objectives selects the first factor with
    // ancillas: alpha, cost and gates tie, and its standalone qubits are lower.
    EXPECT_TRUE(pricing.compare(usingAncillas.price.qubits, usingWorkspace.price.qubits) < 0);
    EXPECT_EQ(pricing.compare(usingAncillas.price.cost, usingWorkspace.price.cost), std::partial_ordering::equivalent);
    EXPECT_EQ(pricing.compare(usingAncillas.price.gates, usingWorkspace.price.gates),
              std::partial_ordering::equivalent);
    EXPECT_EQ(usingAncillas.price.alpha, usingWorkspace.price.alpha);
    EXPECT_TRUE(pricing.compare(witness.price.qubits, firstTensor.price.qubits) < 0);
    EXPECT_TRUE(pricing.compare(cheapest.price.qubits, witness.price.qubits) < 0);
    EXPECT_FALSE(pricing.covers(usingAncillas, usingWorkspace, false, false));
    EXPECT_FALSE(pricing.covers(usingWorkspace, usingAncillas, false, false));

    program->getContext()->getOrLoadDialect<circuit::CircuitDialect>();
    auto &dialect = MarbleDialect::of(program->getContext());
    dialect.setExact(&exact);
    const auto resetExact = llvm::scope_exit([&] { dialect.setExact(nullptr); });
    auto builder = mlir::OpBuilder::atBlockEnd(program->getOperation()->getParentOfType<mlir::ModuleOp>().getBody());
    for (const Label *candidate : {&cheapest, &witness, &firstTensor}) {
      std::optional<std::string> declined;
      math::MeterAllowance allowance(math::ScopeKind::circuit);
      auto written = lower::lower(
          builder, terms.here(), "tensor_use_floor_probe", exact, queries, selector.targets().front(),
          *candidate->realization, allowance, [](circuit::CircuitBuilder &) { return mlir::success(); }, declined);
      ASSERT_TRUE(mlir::succeeded(written)) << compilation.collected();
      ASSERT_FALSE(declined);
      const auto actual = circuit::count(*written);
      EXPECT_EQ(*candidate->price.qubits.written(), math::Integer::from_natural(actual.qubits));
      EXPECT_EQ(actual.gates, 0U);
      (*written).erase();
    }

    const Price firstFloor = pricing.lowerEnvelope(usingWorkspace.price, usingAncillas.price);
    const auto topWidth = pricing.lowerDataWidth(top);
    const auto prefixWidth = pricing.lowerDataWidth(prefix);
    const Price prefixPrice = pricing.joinFloor(firstFloor, other.price, Op::kron, prefixWidth);
    const Price treeFloor = pricing.joinFloor(prefixPrice, other.price, Op::kron, topWidth);
    EXPECT_EQ(pricing.compare(treeFloor.qubits, cheapest.price.qubits), std::partial_ordering::equivalent);

    const auto completed = [&](const math::OpenInteger &dataWidth) {
      const Price missing = pricing.joinFloor(other.price, other.price, Op::kron, dataWidth);
      return pricing.joinFloor(firstFloor, missing, Op::kron, topWidth);
    };
    const Price fromPrefix = completed(prefixWidth);
    const Price fromTop = completed(topWidth);
    const bool prefixDiscards = pricing.strictlyBeatsBound(witness.price, fromPrefix, false);
    const bool topDiscards = pricing.strictlyBeatsBound(witness.price, fromTop, false);

    math::OpenIntegers counts(exact);
    const auto siblingWidth = counts.sum(other.price.width, other.price.width);
    const Price fromSiblings = completed(siblingWidth);
    EXPECT_FALSE(pricing.strictlyBeatsBound(witness.price, fromSiblings, false));
    EXPECT_EQ(pricing.compare(fromSiblings.qubits, cheapest.price.qubits), std::partial_ordering::equivalent);

    for (const auto mode :
         {compiler::ExactSelection::forward, compiler::ExactSelection::reverse, compiler::ExactSelection::shuffle}) {
      for (const bool fewestGates : {false, true}) {
        const auto kept = select(*plan, combine, seeded, pricing, mode, fewestGates);
        ASSERT_TRUE(kept && kept->size() == 1U);
        EXPECT_EQ(pricing.compare(kept->front().price.qubits, cheapest.price.qubits),
                  std::partial_ordering::equivalent);
      }
    }

    EXPECT_EQ(prefixDiscards, width > 2);
    EXPECT_TRUE(topDiscards);
  }
  // NOLINTEND(bugprone-unchecked-optional-access)
}

// Each route records the operand request and the selected source edge, from the request to its asker.
using UseRoute = llvm::ArrayRef<std::pair<RequestId, std::size_t>>;

// Independently walk the individual routes, including several paths to the same completion.
bool everyUse(TargetPricing &prices, const Plan &plan, llvm::ArrayRef<OptionRequest> requests, RequestId request,
              llvm::function_ref<bool(const Use &, UseRoute)> check) {
  llvm::SmallVector<std::pair<RequestId, std::size_t>> pending{{request, 0}};
  while (!pending.empty()) {
    auto &[operand, choice] = pending.back();
    const auto &sources = requests[operand].useSources;
    if (choice == sources.size()) {
      pending.pop_back();
      if (!pending.empty()) {
        ++pending.back().second;
      }
      continue;
    }
    const UseSource &source = sources[choice];
    if (plan.stages[requests[source.parent].stage].op != Op::leaf) {
      pending.emplace_back(source.parent, 0);
      continue;
    }
    Use use{.asker = source.parent, .alternative = requests[operand].stage};
    const auto route = llvm::ArrayRef(pending).drop_back();
    for (const auto &[child, edge] : llvm::reverse(route)) {
      completeUse(prices, plan, requests, use, requests[child].useSources[edge]);
    }
    if (!check(use, route)) {
      return false;
    }
    ++choice;
  }
  return true;
}

// Enumerate every realization through each completed use, retaining the route's
// controls and operand order. This reference walk does not consult kept options.
void checkCompletedUses(llvm::ArrayRef<OptionRequest> requests, llvm::ArrayRef<RequestId> order, const Plan &plan,
                        Combine &combine, const saturate::Seeded &seeded, TargetPricing &pricing) {
  llvm::SmallVector<Labels, 0> all(requests.size());
  const auto append = [&](RequestId request, llvm::ArrayRef<RealizationRef> operands, Labels &into) {
    const auto &entry = requests[request];
    const auto made = assemble(combine, seeded, plan.stages[entry.stage], operands);
    ASSERT_TRUE(mlir::succeeded(made));
    const auto priced = pricing.price(*made, entry.setting.controls);
    ASSERT_TRUE(priced && *priced);
    into.push_back(**priced);
  };
  const auto allowed = [&](RequestId request, const Label &left, const Label &right) {
    return plan.stages[requests[request].stage].op != Op::add || (!left.price.zero && !right.price.zero);
  };
  for (const RequestId request : order) {
    const auto &entry = requests[request];
    const auto &stage = plan.stages[entry.stage];
    auto &realizations = all[request];
    if (stage.op == Op::leaf) {
      for (const auto &offer : stage.offers) {
        auto priced = pricing.price(offer, entry.setting.controls);
        ASSERT_TRUE(priced && *priced);
        realizations.push_back(*std::move(*priced));
      }
      for (const auto input : entry.inputs) {
        llvm::append_range(realizations, all[input]);
      }
    } else if (entry.inputs.size() == 1) {
      for (const auto &value : all[entry.inputs.front()]) {
        append(request, {value.realization}, realizations);
      }
    } else {
      for (const auto &left : all[entry.inputs.front()]) {
        for (const auto &right : all[entry.inputs.back()]) {
          if (allowed(request, left, right)) {
            append(request, {left.realization, right.realization}, realizations);
          }
        }
      }
      for (const auto [side, bypass] : llvm::enumerate(entry.bypass)) {
        if (bypass && llvm::any_of(all[entry.inputs[1 - side]], [](const Label &label) { return label.price.zero; })) {
          llvm::append_range(realizations, all[*bypass]);
        }
      }
    }
  }
  const auto noGreater = [&](const Price &floor, const Price &realization) {
    EXPECT_TRUE(pricing.compare(floor.alpha, realization.alpha) <= 0);
    EXPECT_TRUE(pricing.compare(pricing.scaledCost(floor), pricing.scaledCost(realization)) <= 0);
    for (const auto coordinate :
         {&Price::cost, &Price::gates, &Price::width, &Price::ancillas, &Price::peak, &Price::qubits}) {
      EXPECT_TRUE(pricing.compare(floor.*coordinate, realization.*coordinate) <= 0);
    }
  };
  std::size_t uses = 0;
  for (const RequestId request : order) {
    const auto &entry = requests[request];
    ASSERT_TRUE(entry.floor);
    for (const auto &value : all[request]) {
      noGreater(*entry.floor, value.price);
    }
    bool first = true;
    llvm::SmallVector<std::pair<RequestId, Price>> walked;
    EXPECT_TRUE(everyUse(pricing, plan, requests, request, [&](const Use &use, UseRoute route) {
      const auto floor = completedFloor(pricing, plan.stages[use.alternative], use, *entry.floor);
      walked.emplace_back(use.asker, floor);
      std::optional<Price> cached;
      if (first) {
        EXPECT_TRUE(entry.firstUse);
        if (entry.firstUse) {
          EXPECT_EQ(entry.firstUse->asker, use.asker);
          EXPECT_EQ(entry.firstUse->alternative, use.alternative);
          cached = completedFloor(pricing, plan.stages[entry.firstUse->alternative], *entry.firstUse, *entry.floor);
        }
      }
      first = false;
      Labels values = all[request];
      for (const auto &[operand, edge] : route) {
        const auto &source = requests[operand].useSources[edge];
        if (source.bypass) {
          continue;
        }
        Labels parents;
        for (const auto &value : values) {
          if (!source.sibling) {
            append(source.parent, {value.realization}, parents);
            continue;
          }
          const bool onLeft = requests[source.parent].inputs.front() == operand;
          for (const auto &other : all[*source.sibling]) {
            if (allowed(source.parent, value, other)) {
              const auto &left = onLeft ? value : other;
              const auto &right = onLeft ? other : value;
              append(source.parent, {left.realization, right.realization}, parents);
            }
          }
        }
        values = std::move(parents);
      }
      for (const auto &value : values) {
        noGreater(floor, value.price);
        if (cached) {
          noGreater(*cached, value.price);
        }
        ++uses;
      }
      return true;
    }));
    const auto matches = [&](const std::pair<RequestId, Price> &a, const std::pair<RequestId, Price> &b) {
      return a.first == b.first && a.second.alpha == b.second.alpha && a.second.gates == b.second.gates &&
             a.second.qubits == b.second.qubits && a.second.cost == b.second.cost &&
             a.second.efficient == b.second.efficient && a.second.positive == b.second.positive;
    };
    llvm::SmallVector<std::pair<RequestId, Price>> shared;
    EXPECT_TRUE(everyCompletedUse(pricing, plan, requests, request, [&](const Use &use) {
      shared.emplace_back(use.asker, completedFloor(pricing, plan.stages[use.alternative], use, *entry.floor));
      return true;
    }));
    EXPECT_TRUE(llvm::all_of(
        walked, [&](const auto &a) { return llvm::any_of(shared, [&](const auto &b) { return matches(a, b); }); }));
    EXPECT_TRUE(llvm::all_of(
        shared, [&](const auto &a) { return llvm::any_of(walked, [&](const auto &b) { return matches(a, b); }); }));
  }
  if (requests.size() > 1) {
    EXPECT_GT(uses, 0U);
  }
}

class CompletedUseFloorTest : public ::testing::TestWithParam<unsigned> {};

TEST_P(CompletedUseFloorTest, BoundsEverySmallOrdinaryRealization) {
  const auto matrixType = [](std::string_view rows, std::string_view columns) {
    return std::format("!marble.matrix<[{}], [{}]>", rows, columns);
  };
  const std::string rows = std::format(R"("{}")", GetParam());
  constexpr std::string_view columns = R"("2")";
  const std::string matrix = matrixType(rows, columns);
  const std::string reversed = matrixType(columns, rows);
  const IdentityOffer workspace(0, 2);
  const IdentityOffer ancillas(1, 0);
  for (const Op op : {Op::leaf, Op::matmul, Op::kron, Op::add, Op::scale, Op::sum, Op::dsum}) {
    const bool binary = op == Op::matmul || op == Op::kron || op == Op::add;
    const unsigned longest = op == Op::leaf ? 0U : 3U;
    for (unsigned depth = op == Op::leaf ? 0U : 1U; depth <= longest; ++depth) {
      SCOPED_TRACE(::testing::Message() << static_cast<unsigned>(op) << ' ' << depth);
      std::string type(matrix);
      std::string text = std::format(R"(
        module {{
          marble.program "" {{
            %x0 = marble.comp "i", "j" (#marble.scalar<"[$i == $j]">) : {}
      )",
                                     matrix);
      if (op == Op::matmul && rows != columns) {
        text += std::format(R"(%reversed = marble.comp "i", "j" (#marble.scalar<"[$i == $j]">) : {}
)",
                            reversed);
      }
      std::string previous = "%x0";
      for (unsigned step = 1; step <= (binary && op != Op::add ? 1U : depth); ++step) {
        const auto next = std::format("%x{}", step);
        if (op == Op::add) {
          const auto side = std::format("%side{}", step);
          if (step == 1) {
            text += std::format(R"mb({} = marble.comp "i", "j" (#marble.scalar<"[$i == $j] * 2">) : {})mb"
                                "\n",
                                side, type);
          } else {
            // Sharing the previous sum in both operands keeps its sum stages distinct under MLIR flattening.
            text += std::format("{} = marble.scale (#marble.scalar<\"2\">) {} : {}\n", side, previous, type);
          }
          text += std::format("{} = marble.add {}, {} : ({}, {}) -> {}\n", next, previous, side, type, type, type);
        } else if (binary) {
          const std::string_view operation = op == Op::matmul ? "matmul" : op == Op::kron ? "kron" : "add";
          std::vector<std::string> inputs(depth + 1, previous);
          std::vector<std::string> inputTypes(depth + 1, type);
          if (op == Op::kron) {
            const std::vector<std::string_view> rowAxes(depth + 1, rows);
            const std::vector<std::string_view> columnAxes(depth + 1, columns);
            type = matrixType(llvm::join(rowAxes, ", "), llvm::join(columnAxes, ", "));
          }
          if (op == Op::matmul && rows != columns) {
            for (unsigned i = 1; i <= depth; i += 2) {
              inputs[i] = "%reversed";
              inputTypes[i] = reversed;
            }
            if (depth % 2 != 0) {
              type = matrixType(rows, rows);
            }
          }
          text += std::format("{} = marble.{} {} : ({}) -> {}\n", next, operation, llvm::join(inputs, ", "),
                              llvm::join(inputTypes, ", "), type);
        } else if (op == Op::scale) {
          text += std::format("{} = marble.scale (#marble.scalar<\"2\">) {} : {}\n", next, previous, type);
        } else {
          const std::string_view operation = op == Op::sum ? "sum" : "dsum";
          const std::string inputType = type;
          if (op == Op::dsum) {
            const std::vector<std::string_view> binders(step, columns);
            const std::string prefix = llvm::join(binders, ", ");
            type = matrixType(std::format("{}, {}", prefix, rows), std::format("{}, {}", prefix, columns));
          }
          text += std::format("{} = marble.{} \"k\" : !marble.shape<[\"2\"]> {{ marble.yield {} : {} }} : {}\n", next,
                              operation, previous, inputType, type);
        }
        previous = next;
      }
      text += std::format("marble.return {} : {}\n}}\n}}", previous, type);
      compiler::detail::Compilation compilation(math::Budget{});
      auto program = compilation.read(text);
      ASSERT_TRUE(program) << compilation.collected();
      auto seed = saturate::seed(*program, {});
      ASSERT_TRUE(mlir::succeeded(seed));
      auto &seeded = **seed;
      seeded.graph = std::make_unique<saturate::EGraph>(*seeded.terms);
      seeded.root = seeded.graph->add(seeded.written, {});
      auto &queries = *seeded.queries;
      math::ExactExprs exact(queries.context(), queries.formulas());
      const auto parameter = queries.context().param("N");
      ASSERT_TRUE(parameter);
      const std::int64_t size = GetParam();
      const math::Names resolved{.params = {{"N", math::Integer(size)}}};
      const compile::TargetSet targets({resolved}, {});
      const std::set<std::string, std::less<>> logParams;
      const CostModel model;
      Combine combine{.exact = exact, .queries = queries, .logParams = logParams, .model = model};
      construct::MatchContext match{
          .queries = queries, .build = *seeded.build, .exact = exact, .fixed = targets.fixedNames()};
      Selector selector(seeded, combine, match, targets);
      auto plan = buildPlan(selector, seeded);
      ASSERT_TRUE(mlir::succeeded(plan));
      if (op == Op::add) {
        llvm::SmallVector<unsigned> sumDepth;
        for (const auto &stage : plan->stages) {
          unsigned nested = 0;
          for (const auto operand : stage.operands) {
            nested = std::max(nested, sumDepth[operand]);
          }
          sumDepth.push_back(nested + (stage.op == Op::add ? 1U : 0U));
        }
        ASSERT_EQ(sumDepth[plan->root], depth);
      }
      const auto literal = [&](int n) { return exact.number(math::Rational(n)); };
      const auto offset = exact.sub(exact.size(queries.context().symbol(*parameter)), literal(2));
      const auto sizeAlpha = exact.mul(offset, offset);
      bool offeredSizeAlpha = false;
      bool checkedZeroBypass = false;
      for (auto &leafStage : plan->stages) {
        if (!leafStage.operands.empty()) {
          continue;
        }
        const auto rowWidth = combine.widthOf(leafStage.type.getRows());
        const auto columnWidth = combine.widthOf(leafStage.type.getCols());
        ASSERT_TRUE(mlir::succeeded(rowWidth));
        ASSERT_TRUE(mlir::succeeded(columnWidth));
        const auto width = exact.max(*rowWidth, *columnWidth);
        for (const auto &[construction, ancilla, peak] :
             {std::tuple<const IdentityOffer *, int, int>(&workspace, 0, 2),
              std::tuple<const IdentityOffer *, int, int>(&ancillas, 1, 0)}) {
          leafStage.offers.push_back(
              leaf(combine, leafStage.cls, seeded.written, leafStage.type,
                   {.construction = construction,
                    .alpha = literal(1),
                    .inventory = {.width = width, .ancillas = literal(ancilla), .temporaries = literal(peak)},
                    .countClaim = ExactCount{}}));
        }
        if (op == Op::add && !offeredSizeAlpha) {
          leafStage.offers.push_back(
              leaf(combine, leafStage.cls, seeded.written, leafStage.type,
                   {.construction = &ancillas,
                    .alpha = sizeAlpha,
                    .inventory = {.width = width, .ancillas = literal(1), .temporaries = literal(0)},
                    .countClaim = ExactCount{}}));
          offeredSizeAlpha = true;
        }
        ASSERT_TRUE(mlir::succeeded(selector.values(leafStage.offers.front())));
      }
      for (unsigned extra = 0; extra <= 3; ++extra) {
        for (const bool fewestGates : {false, true}) {
          compiler::ExactSelectionWork work;
          TargetPricing pricing(selector, combine, seeded, 0, resolved, work);
          const auto inspect = [&](llvm::ArrayRef<OptionRequest> requests, llvm::ArrayRef<RequestId> order) {
            checkCompletedUses(requests, order, *plan, combine, seeded, pricing);
            checkedZeroBypass |= llvm::any_of(requests, [](const OptionRequest &request) {
              return llvm::any_of(request.useSources, [](const UseSource &source) { return source.bypass; });
            });
          };
          const auto chosen = selectWithControls(*plan, combine, seeded, pricing, compiler::ExactSelection::forward,
                                                 fewestGates, {.extra = extra, .branches = extra}, inspect);
          ASSERT_TRUE(chosen) << chosen.error().message;
          EXPECT_FALSE(chosen->empty());
        }
      }
      if (op == Op::add) {
        EXPECT_TRUE(offeredSizeAlpha);
        EXPECT_EQ(checkedZeroBypass, size == 2);
      }
    }
  }
}

INSTANTIATE_TEST_SUITE_P(SquareAndRectangular, CompletedUseFloorTest, ::testing::Values(1U, 2U, 4U));

} // namespace
} // namespace marble::select::exact_selection
