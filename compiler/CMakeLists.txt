# mlir-tblgen reads the directory's include path.
include_directories(SYSTEM ${LLVM_INCLUDE_DIRS} ${MLIR_INCLUDE_DIRS})
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_BINARY_DIR}/include)

if(NOT MARBLE_FUZZ)
  # Clang sees native arithmetic and the structure of patterns after C++ overload resolution.
  add_custom_target(check-marble-rule-headers
    COMMAND "${Python_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/tools/check_declaration_ast.py"
            "${CMAKE_BINARY_DIR}/compile_commands.json"
    # A construction's circuit() in the circuit vocabulary (Construct/CircuitWords.h), against its ledger.
    COMMAND "${Python_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/tools/check_declaration_ast.py" --vocabulary
    # The reading side of a construction header (general readers, at most one of the family's own, no internal),
    # against its ledger.
    COMMAND "${Python_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/tools/check_declaration_ast.py" --readers
    # Keep the original contract enforced for the headers still using the legacy rule API.
    COMMAND "${Python_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/tools/check_rule_declarations.py" --header
    # A traversal coroutine starts suspended: a parameter that views or references a temporary reads it after the call.
    COMMAND "${Python_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/tools/check_coroutine_parameters.py" "${PROJECT_SOURCE_DIR}"
    COMMENT "Checking MARBLE author declarations"
    VERBATIM)
endif()

add_subdirectory(include/marble/Dialect/Marble)
add_subdirectory(include/marble/Dialect/Circuit)
add_subdirectory(include/marble/Transforms)
if(TARGET gtest_main)
  add_subdirectory(unittests)
endif()

# The compiler's fault points (Transforms/Faults.h), under every library that has one: the passes, the
# constructions and the circuits' emission.
add_library(marble_faults STATIC lib/Transforms/Faults.cpp)
target_include_directories(marble_faults PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
marble_cxx_target(marble_faults)

# What deep nesting needs around MLIR's own code (Support/DeepNesting.h): a thread whose stack holds MLIR's recursion
# over a text's nesting, and the freeing of nested regions without recursion; and the watcher of that thread
# (Support/CompilationWatch.h): Ctrl-C and the memory net (lib/Support/MemoryNet.h), from what the system says of the
# process's memory (lib/Support/ProcessMemory.h).
add_library(marble_support STATIC lib/Support/DeepNesting.cpp lib/Support/CompilationWatch.cpp lib/Support/MemoryNet.cpp
                                  lib/Support/ProcessMemory.cpp)
target_include_directories(marble_support PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(marble_support PUBLIC marble::mlir marble::math)
marble_cxx_target(marble_support)

# The marble dialect: its attributes and operations.
add_library(marble_dialect STATIC
  lib/Dialect/Marble/MarbleAttrs.cpp
  lib/Dialect/Marble/EqualityOperands.cpp
  lib/Dialect/Marble/MarbleChecks.cpp
  lib/Dialect/Marble/MarbleDialect.cpp
  lib/Dialect/Marble/MarbleOps.cpp
  lib/Dialect/Marble/MarbleShapes.cpp
  lib/Dialect/Marble/MarbleTerms.cpp
  lib/Dialect/Marble/DomainConstraints.cpp
  lib/Dialect/Marble/MarbleTypes.cpp
  lib/Dialect/Marble/MarbleVerify.cpp
)
add_dependencies(marble_dialect MarbleOpsIncGen MarbleAttrsIncGen MarbleTypesIncGen)
target_include_directories(marble_dialect PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_BINARY_DIR}/include)
target_link_libraries(marble_dialect PUBLIC marble::mlir marble::math marble_faults)
marble_cxx_target(marble_dialect)

# The circuit dialect: circuits at one target size, with exact angles.
add_library(circuit_dialect STATIC
  lib/Dialect/Circuit/CircuitDialect.cpp
  lib/Dialect/Circuit/CircuitOps.cpp
)
add_dependencies(circuit_dialect CircuitOpsIncGen CircuitAttrsIncGen CircuitTypesIncGen)
target_link_libraries(circuit_dialect PUBLIC marble_dialect)
marble_cxx_target(circuit_dialect)

# Circuits written, counted, simulated and emitted.
add_library(marble_circuit STATIC
  lib/Circuit/Builder.cpp
  lib/Circuit/Count.cpp
  lib/Circuit/Gadgets.cpp
  lib/Circuit/ComparisonBits.cpp
  lib/Circuit/GadgetsArith.cpp
  lib/Circuit/GadgetsModular.cpp
  lib/Circuit/GadgetsRegister.cpp
  lib/Circuit/GadgetsRotations.cpp
  lib/Circuit/GadgetsWalsh.cpp
  lib/Circuit/GadgetsWalshForms.cpp
  lib/Circuit/GadgetsWalshRelations.cpp
  lib/Circuit/GadgetsState.cpp
  lib/Circuit/GadgetsWeights.cpp
  lib/Circuit/GadgetsSweep.cpp
  lib/Circuit/PassGates.cpp
  lib/Circuit/PassLiteralEpochs.cpp
  lib/Circuit/PassValues.cpp
  lib/Circuit/PassesShare.cpp
  lib/Circuit/PassesUncontrol.cpp
  lib/Circuit/Qasm.cpp
  lib/Circuit/QasmNames.cpp
  lib/Circuit/QasmAngle.cpp
  lib/Circuit/Simulate.cpp
  lib/Circuit/SimulateProgram.cpp
)
target_link_libraries(marble_circuit PUBLIC circuit_dialect)
marble_cxx_target(marble_circuit)

# The passes (--marble-unfold, --marble-normalize) and the test passes, for marble-opt and the entry point. The
# normalization rules and their driver are lib/Normalize.
add_library(marble_transforms STATIC
  lib/Normalize/Applications.cpp
  lib/Normalize/BodyViews.cpp
  lib/Normalize/Build.cpp
  lib/Normalize/Census.cpp
  lib/Normalize/CheckPieces.cpp
  lib/Normalize/CollapseForms.cpp
  lib/Normalize/Declarations/AdditiveProducts.cpp
  lib/Normalize/Declarations/Answers.cpp
  lib/Normalize/Declarations/AxisGroups.cpp
  lib/Normalize/Declarations/BinderMatching.cpp
  lib/Normalize/Declarations/BoundSubstitution.cpp
  lib/Normalize/Declarations/Degree.cpp
  lib/Normalize/Declarations/Dependence.cpp
  lib/Normalize/Declarations/Diagonal.cpp
  lib/Normalize/Declarations/Families.cpp
  lib/Normalize/Declarations/HeaderMatrixReader.cpp
  lib/Normalize/Declarations/HeaderReading.cpp
  lib/Normalize/Declarations/HeaderSources.cpp
  lib/Normalize/Declarations/HeaderConditions.cpp
  lib/Normalize/Declarations/HeaderConstructNames.cpp
  lib/Normalize/Declarations/HeaderTermReader.cpp
  lib/Normalize/Declarations/HeaderTermWords.cpp
  lib/Normalize/Declarations/HeaderValueViews.cpp
  lib/Normalize/Declarations/IndexComparisons.cpp
  lib/Normalize/Declarations/IndexImages.cpp
  lib/Normalize/Declarations/Language.cpp
  lib/Normalize/Declarations/Matching.cpp
  lib/Normalize/Declarations/MatrixGroups.cpp
  lib/Normalize/Declarations/MatrixOccurrences.cpp
  lib/Normalize/Declarations/MatrixViews.cpp
  lib/Normalize/Declarations/Occurrences.cpp
  lib/Normalize/Declarations/OperandReads.cpp
  lib/Normalize/Declarations/FormulaRanges.cpp
  lib/Normalize/Declarations/ProductBounds.cpp
  lib/Normalize/Declarations/SummandBounds.cpp
  lib/Normalize/Declarations/Shapes.cpp
  lib/Normalize/Declarations/Views.cpp
  lib/Normalize/Declarations/MatchingMatrices.cpp
  lib/Normalize/Declarations/Writing.cpp
  lib/Normalize/Driver.cpp
  lib/Normalize/DriverModes.cpp
  lib/Normalize/Equivalence.cpp
  lib/Normalize/IndexMaps.cpp
  lib/Normalize/IndexParts.cpp
  lib/Normalize/IntegerPhase.cpp
  lib/Normalize/LeastCommonDenominator.cpp
  lib/Normalize/Measure.cpp
  lib/Normalize/MeasureCounts.cpp
  lib/Normalize/Normalization.cpp
  lib/Normalize/OneRule.cpp
  lib/Normalize/ReadingChecks.cpp
  lib/Normalize/Order.cpp
  lib/Normalize/Ordinal.cpp
  lib/Normalize/OrdinalCompare.cpp
  lib/Normalize/OrdinalExpand.cpp
  lib/Normalize/OrdinalNumber.cpp
  lib/Normalize/OrdinalPoly.cpp
  lib/Normalize/OrdinalReduce.cpp
  lib/Normalize/OrdinalRun.cpp
  lib/Normalize/OrdinalTerms.cpp
  lib/Normalize/Pieces.cpp
  lib/Normalize/Priorities.cpp
  lib/Normalize/Products.cpp
  lib/Normalize/Queries.cpp
  lib/Normalize/QueriesOf.cpp
  lib/Normalize/QueryViews.cpp
  lib/Normalize/Rules.cpp
  lib/Normalize/SolvedPin.cpp
  lib/Normalize/Terms.cpp
  lib/Normalize/Transfer.cpp
  lib/Normalize/Written.cpp
  lib/Transforms/Cut.cpp
  lib/Transforms/Normalize.cpp
  lib/Transforms/Obligations.cpp
  lib/Transforms/ObligationsBinders.cpp
  lib/Transforms/ObligationsData.cpp
  lib/Transforms/ObligationsMessage.cpp
  lib/Transforms/ObligationsFacts.cpp
  lib/Transforms/ObligationsGuards.cpp
  lib/Transforms/ObligationsGuardTable.cpp
  lib/Transforms/ObligationsNames.cpp
  lib/Transforms/ObligationsProgram.cpp
  lib/Transforms/ObligationsScaleGuards.cpp
  lib/Transforms/ObligationsSuggest.cpp
  lib/Transforms/ObligationsProve.cpp
  lib/Transforms/ObligationsReport.cpp
  lib/Transforms/ObligationsWalk.cpp
  lib/Transforms/ObligationsWitness.cpp
  lib/Transforms/TestPasses.cpp
  lib/Transforms/Unfold.cpp
  lib/Transforms/Unfolder.cpp
  lib/Transforms/UnfolderBuild.cpp
)
add_dependencies(marble_transforms MarblePassesIncGen)
if(TARGET check-marble-rule-headers)
  # The check compiles the declaration headers, which include the dialects' generated headers: generate them first,
  # or a fresh build fails on the missing .inc files.
  add_dependencies(check-marble-rule-headers MarbleOpsIncGen MarbleAttrsIncGen MarbleTypesIncGen CircuitOpsIncGen
                   CircuitAttrsIncGen CircuitTypesIncGen MarblePassesIncGen)
  add_dependencies(marble_transforms check-marble-rule-headers)
endif()
target_include_directories(marble_transforms PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/lib)
target_link_libraries(marble_transforms PUBLIC marble_dialect)
if(MARBLE_ASAN_SELFTEST)
  target_compile_definitions(marble_transforms PRIVATE MARBLE_ASAN_SELFTEST=1)
endif()
# Keep template diagnostics short wherever a rule declaration is instantiated.
target_compile_options(marble_transforms PRIVATE -ftemplate-backtrace-limit=3)
marble_cxx_target(marble_transforms)

# Exploration, selection and lowering: the e-graph and its seeds, the constructions, selection, the
# realizations lowered to circuits, emission and the report.
add_library(marble_compile STATIC
  lib/Certify/Certifier.cpp
  lib/Certify/CertifierApply.cpp
  lib/Certify/CertifierCharacters.cpp
  lib/Certify/CertifierBoxes.cpp
  lib/Certify/CertifierEntries.cpp
  lib/Certify/CertifierMass.cpp
  lib/Certify/UniformSum.cpp
  lib/Certify/CertifierForms.cpp
  lib/Certify/CertifierSymbols.cpp
  lib/Certify/CertifierTrace.cpp
  lib/Certify/CertifierProduct.cpp
  lib/Certify/CertifierRitz.cpp
  lib/Certify/CertifierThresholds.cpp
  lib/Certify/CertifierWitnesses.cpp
  lib/Certify/EntryBrackets.cpp
  lib/Certify/EntryExpand.cpp
  lib/Certify/EntryPolys.cpp
  lib/Certify/EntryTerms.cpp
  lib/Certify/Decided.cpp
  lib/Certify/PowersOfTwo.cpp
  lib/Certify/Ordering.cpp
  lib/Certify/PolySums.cpp
  lib/Certify/ProductState.cpp
  lib/Certify/Ritz.cpp
  lib/Certify/RationalFunction.cpp
  lib/Certify/WitnessForm.cpp
  lib/Certify/Facts.cpp
  lib/Certify/Frequency.cpp
  lib/Certify/Scale.cpp
  lib/Certify/SymbolSup.cpp
  lib/Certify/Tight.cpp
  lib/Certify/Vector.cpp
  lib/Certify/Verdicts.cpp
  lib/Compile/AdditionalDeclarations.cpp
  lib/Compile/Emit.cpp
  lib/Compile/Describe.cpp
  lib/Compile/Frontier.cpp
  lib/Compile/LowerAll.cpp
  lib/Compile/Pipeline.cpp
  lib/Compile/Targets.cpp
  lib/Construct/Catalogue.cpp
  lib/Construct/ClassMatch.cpp
  lib/Construct/ConstructionAdapter.cpp
  lib/Normalize/Declarations/DeclarationConditions.cpp
  lib/Normalize/Declarations/DeclarationReading.cpp
  lib/Construct/CircuitInterpreter.cpp
  lib/Construct/CircuitOperands.cpp
  lib/Construct/CircuitPlacement.cpp
  lib/Construct/CircuitProjection.cpp
  lib/Construct/CircuitPrice.cpp
  lib/Construct/CircuitRepeat.cpp
  lib/Construct/CircuitReduction.cpp
  lib/Construct/CircuitGates.cpp
  lib/Construct/CircuitControls.cpp
  lib/Construct/Characters.cpp
  lib/Construct/SymbolCircuit.cpp
  lib/Construct/FourierLemma.cpp
  lib/Construct/FourierTally.cpp
  lib/Construct/FourierOdd.cpp
  lib/Construct/FourierRead.cpp
  lib/Construct/StepFormsTransformsBases.cpp
  lib/Construct/TransformTerms.cpp
  lib/Construct/Compression.cpp
  lib/Construct/CompressionFrame.cpp
  lib/Construct/SectorCounts.cpp
  lib/Construct/SectorCircuitTerms.cpp
  lib/Construct/DiagonalEntryTerms.cpp
  lib/Construct/WalshSumTerms.cpp
  lib/Construct/BitExponentialTerms.cpp
  lib/Construct/FibreTerms.cpp
  lib/Construct/CompressionPlan.cpp
  lib/Construct/CompressionResidue.cpp
  lib/Construct/CompressionSectors.cpp
  lib/Construct/DenseBlock.cpp
  lib/Construct/FixedMatrixTerms.cpp
  lib/Construct/DenseCore.cpp
  lib/Construct/DenseMinors.cpp
  lib/Construct/DensePlace.cpp
  lib/Construct/DenseReplay.cpp
  lib/Construct/DenseReduce.cpp
  lib/Construct/DenseScaled.cpp
  lib/Construct/SelectedMiddles.cpp
  lib/Construct/StepFormsIndexed.cpp
  lib/Construct/StepFormsManyBody.cpp
  lib/Construct/AssemblyNode.cpp
  lib/Construct/Coupled.cpp
  lib/Construct/Diagonal.cpp
  lib/Construct/DiagonalEntry.cpp
  lib/Construct/CircuitThresholdRotations.cpp
  lib/Construct/ComparisonParity.cpp
  lib/Construct/CoordinatePolynomial.cpp
  lib/Construct/CircuitPredicateProjection.cpp
  lib/Construct/PredicatePlan.cpp
  lib/Construct/ComputedRegisterTerms.cpp
  lib/Construct/DiagonalRegisterPart.cpp
  lib/Construct/DiagonalRegisterRead.cpp
  lib/Construct/EntryLoadTerms.cpp
  lib/Construct/Loader.cpp
  lib/Construct/Arithmetic.cpp
  lib/Construct/BasisCircuitTerms.cpp
  lib/Construct/BasisCoreRead.cpp
  lib/Construct/FusedSides.cpp
  lib/Construct/FusedSumRead.cpp
  lib/Construct/FusedSupport.cpp
  lib/Construct/GatherCircuit.cpp
  lib/Construct/OffsetTerms.cpp
  lib/Construct/GatherLeaf.cpp
  lib/Construct/TightGatherCircuit.cpp
  lib/Construct/Geometric.cpp
  lib/Construct/IntervalBounds.cpp
  lib/Construct/FibresLeaf.cpp
  lib/Construct/FibresMatch.cpp
  lib/Construct/StepFormsArithmeticMaps.cpp
  lib/Construct/StepFormsBlocks.cpp
  lib/Construct/Magnitude.cpp
  lib/Construct/MagnitudeFacts.cpp
  lib/Construct/MagnitudeRange.cpp
  lib/Construct/MapCover.cpp
  lib/Construct/MapInverse.cpp
  lib/Construct/MapLeaf.cpp
  lib/Construct/LookupMapPlan.cpp
  lib/Construct/MapMatch.cpp
  lib/Construct/MapOperands.cpp
  lib/Construct/MapRegister.cpp
  lib/Construct/MapSteps.cpp
  lib/Construct/MapWidth.cpp
  lib/Construct/ModularBitPhases.cpp
  lib/Construct/StepFormsPhasesBits.cpp
  lib/Construct/PhasesRead.cpp
  lib/Construct/Prepare.cpp
  lib/Construct/BitProductTerms.cpp
  lib/Construct/BitProductPhasePrice.cpp
  lib/Construct/BitProductPhases.cpp
  lib/Construct/BitAtoms.cpp
  lib/Construct/BitFactors.cpp
  lib/Construct/BitMatrix.cpp
  lib/Construct/BitAmplitudeRotations.cpp
  lib/Construct/SeparatedEntryTerms.cpp
  lib/Construct/RankOneBounds.cpp
  lib/Construct/Rationals.cpp
  lib/Construct/SparseCounts.cpp
  lib/Construct/SparseDiagonal.cpp
  lib/Construct/SparseDiagonalWrite.cpp
  lib/Construct/PhaseForms.cpp
  lib/Construct/PhasePolynomialTerms.cpp
  lib/Construct/RegisterConstructionTerms.cpp
  lib/Construct/Registers.cpp
  lib/Construct/StateTerm.cpp
  lib/Construct/StepBases.cpp
  lib/Construct/EntryReaderValues.cpp
  lib/Construct/StepFormsLoadedValues.cpp
  lib/Construct/StepList.cpp
  lib/Construct/StepPredicates.cpp
  lib/Construct/StepResidues.cpp
  lib/Construct/StepRegisters.cpp
  lib/Construct/StepSymbolic.cpp
  lib/Construct/StepVerbs.cpp
  lib/Construct/Symmetry.cpp
  lib/Construct/Uniform.cpp
  lib/Construct/Anchored.cpp
  lib/Construct/AnchoredAnchor.cpp
  lib/Construct/AnchoredDense.cpp
  lib/Construct/AnchoredDistinct.cpp
  lib/Construct/AnchoredEntry.cpp
  lib/Construct/AnchoredEntryDigits.cpp
  lib/Construct/AnchoredEntryWindow.cpp
  lib/Construct/AnchoredFuse.cpp
  lib/Construct/AnchoredGates.cpp
  lib/Construct/AnchoredGroup.cpp
  lib/Construct/AnchoredLemma.cpp
  lib/Construct/AnchoredShiftLemma.cpp
  lib/Construct/AnchoredLower.cpp
  lib/Construct/AnchoredLowerWeight.cpp
  lib/Construct/AnchoredLowerFused.cpp
  lib/Construct/AnchoredLowerShifts.cpp
  lib/Construct/AnchoredRead.cpp
  lib/Construct/AnchoredRuns.cpp
  lib/Construct/AnchoredReadComp.cpp
  lib/Construct/AnchoredRegisters.cpp
  lib/Construct/AnchoredShift.cpp
  lib/Construct/AnchoredSymmetry.cpp
  lib/Construct/AnchoredSymmetryRank.cpp
  lib/Construct/AnchoredWeight.cpp
  lib/Construct/AnchoredWeightIntervals.cpp
  lib/Construct/AnchoredWeightRead.cpp
  lib/Construct/AnchoredWords.cpp
  lib/Construct/IndexedConstructionTerms.cpp
  lib/Construct/AnchoredStars.cpp
  lib/Construct/AnchoredStarsCheck.cpp
  lib/Construct/AnchoredStarsLower.cpp
  lib/Construct/AnchoredStarsRead.cpp
  lib/Construct/DiagonalizationClosed.cpp
  lib/Construct/ProductsOfGatesWithEarlierQubitSigns.cpp
  lib/Construct/DiagonalizationTarget.cpp
  lib/Construct/DiagonalizationRead.cpp
  lib/Construct/DiagonalizationTransform.cpp
  lib/Construct/StarsLemma.cpp
  lib/Construct/StarsNetwork.cpp
  lib/Construct/StarsPauli.cpp
  lib/Construct/WalshSumAtoms.cpp
  lib/Construct/WalshSumChecks.cpp
  lib/Construct/WalshSumExpand.cpp
  lib/Construct/WalshSumGroups.cpp
  lib/Construct/WalshSumPlan.cpp
  lib/Construct/WalshSumRead.cpp
  lib/Lower/Lower.cpp
  lib/Lower/LowerBlocks.cpp
  lib/Lower/LowerSteps.cpp
  lib/Saturate/Coefficients.cpp
  lib/Saturate/EGraph.cpp
  lib/Saturate/Exploration.cpp
  lib/Saturate/ExplorationDeclaration.cpp
  lib/Saturate/Explore.cpp
  lib/Saturate/ZeroClasses.cpp
  lib/Saturate/Seed.cpp
  lib/Saturate/Stencil.cpp
  lib/Saturate/Summands.cpp
  lib/Saturate/ClassSymbol.cpp
  lib/Select/Assembly.cpp
  lib/Select/AssemblyNodes.cpp
  lib/Select/ClassMatrix.cpp
  lib/Select/BlocksCombinator.cpp
  lib/Select/BlocksPrepare.cpp
  lib/Select/CircuitSteps.cpp
  lib/Select/SumReading.cpp
  lib/Select/BlockCircuit.cpp
  lib/Select/Combinators.cpp
  lib/Select/TensorRegisterSwaps.cpp
  lib/Select/CostModel.cpp
  lib/Select/CountClaim.cpp
  lib/Select/Inventory.cpp
  lib/Select/Scaled.cpp
  lib/Select/Selection.cpp
  lib/Select/SelectionAssembled.cpp
  lib/Select/SelectionAssembly.cpp
  lib/Select/SelectionFused.cpp
  lib/Select/SelectionFrontier.cpp
  lib/Select/Order.cpp
  lib/Select/SelectionContent.cpp
  lib/Select/ExactSelection.cpp
  lib/Select/ExactSelectionCycles.cpp
  lib/Select/ExactSelectionCycleReport.cpp
  lib/Select/ExactSelectionCycleBounds.cpp
  lib/Select/ExactSelectionBounds.cpp
  lib/Select/ExactSelectionControls.cpp
  lib/Select/ExactSelectionControlFloors.cpp
  lib/Select/ExactSelectionIndex.cpp
  lib/Select/ExactSelectionJoin.cpp
  lib/Select/ExactSelectionPlan.cpp
  lib/Select/ExactSelectionPrice.cpp
  lib/Select/ExactSelectionReference.cpp
  lib/Select/ExactSelectionSeeds.cpp
  lib/Select/ExactSelectionTargetBounds.cpp
  lib/Select/Skyline.cpp
  lib/Select/SelectionBaseline.cpp
  lib/Select/SelectionBound.cpp
  lib/Select/WholeInventory.cpp
  lib/Select/SelectionHeadlines.cpp
  lib/Select/SelectionLeaves.cpp
  lib/Select/SelectionNodes.cpp
  lib/Select/SelectionParts.cpp
  lib/Select/Scalars.cpp
  lib/Select/Schur.cpp
  lib/Select/SchurSupport.cpp
  lib/Select/SelectionAnchored.cpp
  lib/Select/SelectionBlocks.cpp
  lib/Select/SelectionBlocksRead.cpp
  lib/Select/SelectionBlocksWeights.cpp
  lib/Select/ExclusiveRead.cpp
  lib/Select/SelectionExclusive.cpp
  lib/Select/SelectionSums.cpp
  lib/Select/SelectionSymbol.cpp
  lib/Select/SelectionThin.cpp
  lib/Select/SelectionWeighted.cpp
  lib/Select/Pricing.cpp
  lib/Select/SelectionBoundary.cpp
  lib/Select/SelectionBoundaryRegime.cpp
  lib/Select/SelectionBoundaryTight.cpp
  lib/Select/SelectionCoupled.cpp
  lib/Select/SelectionCompressed.cpp
)
target_include_directories(marble_compile PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/lib)
target_link_libraries(marble_compile PUBLIC marble_transforms marble_circuit)
target_compile_options(marble_compile PRIVATE -ftemplate-backtrace-limit=3)
marble_cxx_target(marble_compile)

# The entry point the bindings call (standard types only).
add_library(marble_compiler STATIC
  lib/Entry/CircuitFiles.cpp
  lib/Entry/Compile.cpp
  lib/Entry/Entry.cpp
  lib/Entry/Report.cpp
)
target_include_directories(marble_compiler PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_include_directories(marble_compiler PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/lib) # Select/CostModel.h
add_dependencies(marble_compiler MarblePassesIncGen)
target_link_libraries(marble_compiler PUBLIC marble::math PRIVATE marble_dialect marble_transforms marble_compile
                                                                marble_support)
target_compile_definitions(marble_compiler PRIVATE MARBLE_VERSION="${MARBLE_VERSION}")
marble_cxx_target(marble_compiler)

if(NOT SKBUILD AND NOT MARBLE_FUZZ)
  add_executable(marble-opt tools/marble-opt/marble-opt.cpp)
  target_include_directories(marble-opt PRIVATE tools)
  target_link_libraries(marble-opt PRIVATE marble_transforms marble_dialect circuit_dialect marble_support)
  marble_cxx_target(marble-opt)

  # MLIR's reducer, language server and translation driver, with the dialect.
  add_executable(marble-reduce tools/marble-reduce/marble-reduce.cpp)
  target_include_directories(marble-reduce PRIVATE tools)
  target_link_libraries(marble-reduce PRIVATE marble_transforms marble_dialect)
  marble_cxx_target(marble-reduce)
  add_executable(marble-lsp-server tools/marble-lsp-server/marble-lsp-server.cpp)
  target_include_directories(marble-lsp-server PRIVATE tools)
  target_link_libraries(marble-lsp-server PRIVATE marble_dialect)
  marble_cxx_target(marble-lsp-server)
  add_executable(marblec tools/marblec/marblec.cpp)
  target_link_libraries(marblec PRIVATE marble_compiler LLVMSupport)
  marble_cxx_target(marblec)
  add_executable(marble-translate tools/marble-translate/marble-translate.cpp)
  target_link_libraries(marble-translate PRIVATE marble_circuit marble::mlir)
  marble_cxx_target(marble-translate)
  # Inserted into a test's process, it leaves no free range of addresses as large as MARBLE_ADDRESS_SPACE_LEFT, so that
  # the system refuses a large stack on every platform (tests/test_deep_native_compile.py).
  add_library(marble_reserve_address_space SHARED tools/reserve-address-space/ReserveAddressSpace.cpp)
  marble_cxx_target(marble_reserve_address_space HARNESS)
  add_subdirectory(test)
endif()
