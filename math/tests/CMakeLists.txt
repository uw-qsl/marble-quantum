add_executable(marble_math_tests
  AtomSignsTest.cpp
  AtomTableTest.cpp
  BudgetScopeTest.cpp
  BudgetTest.cpp
  BuildFlagsTest.cpp
  CanonicalTest.cpp
  ConjugateTest.cpp
  CostSaturationTest.cpp
  CostTest.cpp
  DecideTest.cpp
  DecidePowersOrderTest.cpp
  DecimalOfAZeroTest.cpp
  DeepestNestingTest.cpp
  EvaluateTest.cpp
  FaulhaberTest.cpp
  ExactDecideTest.cpp
  ExactArgTest.cpp
  ExactLogTest.cpp
  PerfectPowerTest.cpp
  ExactFormalTest.cpp
  ExactRadicalsTest.cpp
  ExactSmallSeriesTest.cpp
  ExactSmallTest.cpp
  ExactEvalTest.cpp
  ExactEvalDepthTest.cpp
  ExactFormsDepthTest.cpp
  ExactBindersTest.cpp
  ExactExprTest.cpp
  ExactMatrixProductTest.cpp
  ExactDomainFormsTest.cpp
  ExactSharedSumsTest.cpp
  ExactPartsTest.cpp
  MeadowTest.cpp
  MeasureTest.cpp
  NumbersTest.cpp
  RealBallTest.cpp
  DyadicTest.cpp
  WalshTransformTest.cpp
  SpectralTest.cpp
  LdlTest.cpp
  ExactTowerTest.cpp
  CutShortAnswersTest.cpp
  ExactAlgebraicTest.cpp
  ExactAtanTest.cpp
  ExactOpenPowersTest.cpp
  OpenIntegerTest.cpp
  CirculantTest.cpp
  ExactChargeTest.cpp
  FloorTest.cpp
  FormulaCostTest.cpp
  FormOrderTest.cpp
  FormulaTest.cpp
  FormulaWalkTest.cpp
  TraversalReleaseTest.cpp
  RationalPolynomialTest.cpp
  RationalSolveTest.cpp
  ZeroClassesTest.cpp
  ZeroSummandTest.cpp
  HashTest.cpp
  SortingTest.cpp
  IntervalFormTest.cpp
  IntervalTest.cpp
  ConstantBasesTest.cpp
  IndexShiftsTest.cpp
  LaurentTest.cpp
  ExactSmallZeroTest.cpp
  MeterAllowanceTest.cpp
  MeterScopeTest.cpp
  CompilationStopTest.cpp
  MeterTest.cpp
  NarrowedScopeTest.cpp
  ScopeTest.cpp
  IntegerNarrowingTest.cpp
  NumberTest.cpp
  PolyFormulaTest.cpp
  PointsTest.cpp
  PointValuesTest.cpp
  PolyTest.cpp
  PowersTest.cpp
  RewriteTest.cpp
  RewriteSortTest.cpp
  RunsTest.cpp
  PowerTest.cpp
  ProductQuestionsTest.cpp
  EqualPathsTest.cpp
  ModularBracketsTest.cpp
  SortTest.cpp
  SquaresTest.cpp
  SumCostTest.cpp
  SummationTest.cpp
  TextSizeTest.cpp
  TextTest.cpp
  VectorsTest.cpp
  VersionTest.cpp
  ViewsTest.cpp
)
# The measure build's self-test (marble/math/Measure.h) exists only where its loop is built.
if(MARBLE_MEASURE_SELFTEST)
  target_sources(marble_math_tests PRIVATE MeasureSelfTest.cpp)
endif()
target_link_libraries(marble_math_tests PRIVATE marble::math gtest_main)
# SummationTest.cpp tests an internal method (math/lib/Polytope.h) directly.
target_include_directories(marble_math_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../lib)
marble_cxx_target(marble_math_tests HARNESS)

# A measurement of the exact expressions on the workloads, run by hand (ExactBench.cpp); not a test.
add_executable(marble_exact_bench ExactBench.cpp)
target_link_libraries(marble_exact_bench PRIVATE marble::math)
marble_cxx_target(marble_exact_bench HARNESS)

# Measures allocations in the traversal alone without replacing allocation in the other tests.
add_executable(marble_traversal_tests
  TraversalAllocationTest.cpp
  TraversalFrameTest.cpp
  TraversalWorkTest.cpp
)
target_link_libraries(marble_traversal_tests PRIVATE marble::math gtest_main)
target_include_directories(marble_traversal_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../lib)
marble_cxx_target(marble_traversal_tests EXCEPTIONS HARNESS)
target_compile_options(marble_traversal_tests PRIVATE -fno-rtti) # match GoogleTest; the cleanup test throws
