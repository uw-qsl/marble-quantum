# The compiler's own C++ unit tests (tools/check.sh runs them with marble_math's): the termination order's ordinals
# (lib/Normalize/Ordinal.h) need nothing of MLIR, only marble_math's Integer, so they are compiled in here directly.
add_executable(marble_compiler_tests
  OrdinalTest.cpp
  OrdinalSharedTest.cpp
  OrdinalMeterTest.cpp
  OrdinalMinusTest.cpp
  ReportTest.cpp
  ../lib/Entry/Report.cpp
  ../lib/Normalize/Ordinal.cpp
  ../lib/Normalize/OrdinalCompare.cpp
  ../lib/Normalize/OrdinalExpand.cpp
  ../lib/Normalize/OrdinalNumber.cpp
  ../lib/Normalize/OrdinalPoly.cpp
  ../lib/Normalize/OrdinalReduce.cpp
  ../lib/Normalize/OrdinalRun.cpp
  ../lib/Normalize/OrdinalTerms.cpp
)
# gtest_main first: LLVMSupport brings Homebrew's include directory, whose googletest would shadow the fetched one
target_link_libraries(marble_compiler_tests PRIVATE gtest_main marble::math LLVMSupport)
target_include_directories(marble_compiler_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../lib/Normalize
                           ${CMAKE_CURRENT_SOURCE_DIR}/../include)
marble_cxx_target(marble_compiler_tests HARNESS)

# Circuits written, counted and simulated.
add_executable(marble_circuit_tests
  CircuitTest.cpp
  GadgetsTest.cpp
  GadgetsRegisterTest.cpp
  GadgetsModularTest.cpp
  SweepTest.cpp
  PassesTest.cpp
  PassesUncontrolWorkTest.cpp
  PassLiteralEpochsTest.cpp
  CircuitCostTest.cpp
)
target_link_libraries(marble_circuit_tests PRIVATE gtest_main marble_circuit)
target_include_directories(marble_circuit_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../lib/Circuit)
marble_cxx_target(marble_circuit_tests HARNESS)

# The pipeline end to end: programs compiled, their circuits simulated against their matrices; its parts, the e-graph.
add_executable(marble_compile_tests
  AuthorDeclarationsTest.cpp
  ../lib/Entry/Report.cpp
  CoupledTest.cpp
  HeaderHostTest.cpp
  HeaderRulesTest.cpp
  SymbolTest.cpp
  BitProductTest.cpp
  BitwiseBracketsTest.cpp
  BracketComplementTest.cpp
  ExplorationClosureTest.cpp
  ExplorationIdentitiesTest.cpp
  MatcherWorkTest.cpp
  OneSidedFactorsWorkTest.cpp
  BracketSignsTest.cpp
  DiagonalRegisterFamilyTest.cpp
  DiagonalRegisterTest.cpp
  PhasePolynomialTest.cpp
  PhaseReadingTest.cpp
  PhaseExtractionTest.cpp
  BlocksTest.cpp
  SharedBlocksTest.cpp
  SharedLayoutTest.cpp
  ClassMatchTest.cpp
  CouplingNodeTest.cpp
  FixedVectorAnglesTest.cpp
  SchurTest.cpp
  ComparatorTest.cpp
  StepListKindsTest.cpp
  TransformsBasesStepsTest.cpp
  PredicateTest.cpp
  CompilePolicyTest.cpp
  CompressionSectorsTest.cpp
  CompressionFramesTest.cpp
  CompressionResidueTest.cpp
  CertifyTest.cpp
  CertifyCharactersTest.cpp
  RoundedScoresTest.cpp
  ValueOrderTest.cpp
  KeptWordsTest.cpp
  CertifyWitnessTest.cpp
  CertifyAlgebraTest.cpp
  CertifyFractionReaderTest.cpp
  CertifyReviewTest.cpp
  CertifyStateTest.cpp
  CertifyVerdictsTest.cpp
  CertifyProvedSignTest.cpp
  CertifyExactOrderTest.cpp
  CertifyEnclosureTextTest.cpp
  TargetValuesTest.cpp
  LatticeSitesTest.cpp
  CompressionTest.cpp
  CompressionWorkTest.cpp
  HeaderAttemptTest.cpp
  GramSchmidtTest.cpp
  RankOneWorkTest.cpp
  CompileTest.cpp
  ConstructionAdmissionTest.cpp
  ConstructionFrameworkTest.cpp
  ConstructionFileTest.cpp
  ConstructionCircuitTest.cpp
  ConstructionPlacedCircuitTest.cpp
  PatternStepsTest.cpp
  LoadedValueReadersTest.cpp
  ConstructionTypedCircuitTest.cpp
  ConstructionShapeTest.cpp
  ConstructionPlanRegressionTest.cpp
  ConstructionPricingTest.cpp
  ConstructionProjectionTest.cpp
  ConstructionRegistryTest.cpp
  LowerNestingTest.cpp
  DeepNestingTest.cpp
  MemoryNetTest.cpp
  NestedVerifyTest.cpp
  DiagnosticPathsTest.cpp
  CostModelTest.cpp
  CostModelCompileTest.cpp
  DenseTest.cpp
  DenseMinorsTest.cpp
  DenseReduceTest.cpp
  DescribeTest.cpp
  EGraphTest.cpp
  LoweringDeclineTest.cpp
  SummandsTest.cpp
  ScalarsTest.cpp
  FallbacksTest.cpp
  FibresTest.cpp
  CharactersTest.cpp
  FourierZnTest.cpp
  FourierCharactersTest.cpp
  FourierTallyTest.cpp
  PhasePolynomialTermsTest.cpp
  FusedCoreTest.cpp
  FusedEdgesTest.cpp
  FusedSumTest.cpp
  SparseDiagonalTest.cpp
  ToleranceTest.cpp
  FoundBoundTest.cpp
  AnchoredDescriptionTest.cpp
  AnchoredHeisenbergTest.cpp
  AnchoredHubbardTest.cpp
  AnchoredStarsTest.cpp
  DiagonalizationClosedTest.cpp
  DiagonalizationTest.cpp
  AnchoredStridesTest.cpp
  AnchoredTest.cpp
  AnchoredTrackerTest.cpp
  AnchoredGatesTest.cpp
  AnchoredRunsTest.cpp
  AnchoredGaugeTest.cpp
  AnchoredOrderSplitTest.cpp
  AnchoredPairingTest.cpp
  AnchoredWeightTest.cpp
  AssemblyTest.cpp
  PhasesTest.cpp
  PhasesPlacementTest.cpp
  WindowsTest.cpp
  ReportOnlyTest.cpp
  OffsetsTest.cpp
  GatherTest.cpp
  TableGatherTest.cpp
  InventoryTest.cpp
  JoinPriceTest.cpp
  ControlledPriceTest.cpp
  OptionRequestTest.cpp
  ExactSelectionCycleTest.cpp
  GrowingGroupsSelectionTest.cpp
  ExactSelectionCycleShapesTest.cpp
  ExactSelectionCycleGrowthTest.cpp
  ExactSelectionRegressionTest.cpp
  ExactSelectionIndexGrowthTest.cpp
  SelectionContentTest.cpp
  SelectionReportingGrowthTest.cpp
  RequestContentTest.cpp
  RequestFloorTest.cpp
  SelectorGrowthTest.cpp
  ResolvedJoinPriceTest.cpp
  CountClaimTest.cpp
  ValuesCheckTargetsTest.cpp
  ValuesRotationCountsTest.cpp
  ConstantAdderUnderTest.cpp
  LikeTermsTest.cpp
  ZeroMatrixTest.cpp
  MagnitudeTest.cpp
  MapFormsTest.cpp
  MapFunctionTest.cpp
  MapMirrorRegisterTest.cpp
  MapRegisterTest.cpp
  MapTest.cpp
  LookupMapPlanTest.cpp
  MovesTest.cpp
  ProductBitsTest.cpp
  PhaseModulusTest.cpp
  QueriesTest.cpp
  QueriesMemoryTest.cpp
  RuleDeclarationsTest.cpp
  RulePositionedValuesTest.cpp
  RuleClosure.cpp
  RuleApplicableSpellingsTest.cpp
  RuleSpellings.cpp
  RuleExamples.cpp
  RulePatternExamples.cpp
  RuleSubjects.cpp
  RuleValues.cpp
  OperandReadsTest.cpp
  WrittenPowersTest.cpp
  SumsTest.cpp
  ShownLocationTest.cpp
  SkylineTest.cpp
  HeadlinesTest.cpp
  SymmetryTest.cpp
  WalshSumControlsTest.cpp
  WalshSumTest.cpp
  WorkTest.cpp
  AngleWorkTest.cpp
  LinearInIndexTest.cpp
  OffsetWorkTest.cpp
  SizeGuardsTest.cpp
  SelectionOutcomeTest.cpp
  SharedAnswersTest.cpp
  TerminationOrderTest.cpp
)
target_link_libraries(marble_compile_tests PRIVATE gtest_main marble_compile marble_support)
target_include_directories(marble_compile_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../lib)
target_compile_options(marble_compile_tests PRIVATE -ftemplate-backtrace-limit=3)
target_compile_definitions(marble_compile_tests PRIVATE MARBLE_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
marble_cxx_target(marble_compile_tests HARNESS)

# Each link of the binary checks the registered headers and fails where one is wrong, so that building this binary
# alone checks them too: each registered construction's circuits on the sample entries (ConstructionRegistryTest.cpp),
# and that the matcher reads every registered rule header (HeaderRulesTest.cpp, EveryRegisteredHeaderIsRead).
add_custom_command(TARGET marble_compile_tests POST_BUILD
  COMMAND marble_compile_tests --gtest_brief=1
          "--gtest_filter=Registered/ConstructionRegistryTest.*:ConstructionRegistryGuard.*"
  COMMAND ${CMAKE_COMMAND} -DTESTS=$<TARGET_FILE:marble_compile_tests>
          -P ${CMAKE_CURRENT_SOURCE_DIR}/CheckRuleHeaderReading.cmake
  COMMENT "Checking the registered construction and rule headers"
  VERBATIM)

# Compile the tutorial declarations and run their end-to-end tests with the ordinary compiler pipeline.
set(tutorials ${PROJECT_SOURCE_DIR}/tutorials)
add_executable(marble_tutorial_tests
  ../lib/Entry/Report.cpp
  TutorialDeclarations.cpp
  RulePropertiesTest.cpp
  RuleContextCost.cpp
  RuleContextLedger.cpp
  RuleWork.cpp
  RuleClosure.cpp
  RuleApplicableSpellingsTest.cpp
  RuleSpellings.cpp
  RuleExamples.cpp
  RuleMatchesJoin.cpp
  RulePatternExamples.cpp
  RuleSubjects.cpp
  RuleValues.cpp
  ${tutorials}/new_rules/01_or_split/OrSplitTest.cpp
  ${tutorials}/new_rules/02_shift_interval/ShiftIntervalTest.cpp
  ${tutorials}/new_constructions/01_shifted_xor/ShiftedXorTest.cpp
  ${tutorials}/new_constructions/02_reflection/ReflectionTest.cpp
)
target_include_directories(marble_tutorial_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}
                           ${CMAKE_CURRENT_SOURCE_DIR}/../lib ${tutorials})
target_compile_definitions(marble_tutorial_tests PRIVATE MARBLE_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
target_link_libraries(marble_tutorial_tests PRIVATE gtest_main marble_compile marble_support)
marble_cxx_target(marble_tutorial_tests HARNESS)
# The context-cost property (RuleContextCost.cpp, about a minute for every registration) is left out of the build's
# run, so that an edit's build stays fast; tools/check.sh runs it with the unit tests (its job "context cost", the same
# filter), and the gates run the whole binary.
set(MARBLE_CONTEXT_COST_TESTS "Registered/RuleProperties.ContextCost/*")
add_custom_command(OUTPUT tutorial-tests-passed
  COMMAND marble_tutorial_tests --gtest_brief=1 "--gtest_filter=-${MARBLE_CONTEXT_COST_TESTS}"
  COMMAND ${CMAKE_COMMAND} -E touch tutorial-tests-passed
  DEPENDS marble_tutorial_tests "${PROJECT_SOURCE_DIR}/tests/ledger/rule_price_differences.tsv"
          "${PROJECT_SOURCE_DIR}/tests/ledger/rule_context_costs.tsv"
  COMMENT "Running MARBLE tutorial tests"
  VERBATIM)
add_custom_target(check-marble-tutorials ALL DEPENDS tutorial-tests-passed)

# The emitted OpenQASM against the simulator (tests/test_qasm.py): random circuits, their text and their blocks.
add_executable(marble_qasm_samples QasmSamples.cpp)
target_link_libraries(marble_qasm_samples PRIVATE marble_circuit)
marble_cxx_target(marble_qasm_samples HARNESS)

# compiler::compile (Entry.h) against whatever compile::compile is linked.
add_executable(marble_entry_tests AngleWritingTest.cpp CircuitFilesTest.cpp CompileEntryTest.cpp CostModelEntryTest.cpp)
target_link_libraries(marble_entry_tests PRIVATE gtest_main marble_compiler)
target_include_directories(marble_entry_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../lib) # Entry/CircuitFiles.h
target_compile_definitions(marble_entry_tests PRIVATE MARBLE_SOURCE_DIR="${PROJECT_SOURCE_DIR}") # the shared r1 files
marble_cxx_target(marble_entry_tests HARNESS)

# tests/test_memory_net.py fixes what the system reports the process may use and places the request's memory, one
# block or many, on its compilation's thread.
add_library(marble_watch_memory_test SHARED WatchMemoryTestLibrary.cpp)
target_include_directories(marble_watch_memory_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../lib) # Support/MemoryHeld.h
target_link_libraries(marble_watch_memory_test PRIVATE ${CMAKE_DL_LIBS})
marble_cxx_target(marble_watch_memory_test HARNESS)

# tests/test_written_chains_linear.py reads the most bytes its child held in live blocks, counted at every allocation
# and free, in place of a peak resident size that depends on what the allocator keeps.
add_library(marble_count_bytes_test SHARED CountBytesInUseTestLibrary.cpp)
marble_cxx_target(marble_count_bytes_test HARNESS)
