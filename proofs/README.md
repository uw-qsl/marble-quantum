# MARBLE's Lean proofs

The Lean development proves that MARBLE's rewrite rules preserve the matrix and keep forms
well-typed where their side conditions hold. It proves the same for repeated forward applications
in reduction and for applications in either direction in exploration.

The model represents a matrix form by its shapes and its complex entries under an environment
of size parameters and coefficient tables. Entry formulas are mathematical functions. The model
includes entry comprehensions, scaling, addition, matrix and Kronecker products, sums and block
diagonal sums. It models applying a rule within another form, including under a sum. The proofs
cover this semantics and the stated rule side conditions. The compiler's matching, search,
circuit construction and implementation are outside this model.

## Build and check

Install [elan](https://github.com/leanprover/elan), then run these commands from the repository root.
`lean-toolchain` selects Lean v4.35.0, and the Lake manifest pins Mathlib and its dependencies.
Fetch Mathlib's prebuilt artifacts before building.

```sh
cd proofs
lake exe cache get
lake build
scripts/check.sh --final
```

The final check scans the project and tutorial sources for unfinished proofs and native decision procedures. It checks
that each registered or tutorial soundness theorem proves a rule of its own, and audits the axioms of those theorems,
the general rewriting and matrix theorems, and each tutorial's soundness theorem. A rule of its own is declared in the
theorem's namespace, and is not another registered rule under a new name. A rule may reuse another rule's parts and
lemmas, change its side condition, or transpose it. An alias (`def rule := Other.rule`), a renamed copy, or an update of
the name alone is refused, whatever its spelling. This check decides, by definitional equality with every definition
unfolded, and its refusal names the file and line of the rule that repeats another; the compiler's declaration lint is a
fast first pass that catches the common spellings earlier.

## Proofs by rule

Compiler proof files are under `Marble/Rules/`. The theorem names in each row are relative
to the namespace `Marble.Rules.<FileName>`.

| Rule | Lean file | Soundness theorems |
| --- | --- | --- |
| pinned-sum collapse | [`Reduction/PinnedSumCollapse.lean`](Marble/Rules/Reduction/PinnedSumCollapse.lean) | `sound`, `ruleInRange_sound`, `ruleFamily_sound`, `rulePins_sound` |
| inner-sum product | [`Reduction/InnerSumProduct.lean`](Marble/Rules/Reduction/InnerSumProduct.lean) | `sound`, `ruleFamily_sound` |
| sum sinking | [`Reduction/SumSinking.lean`](Marble/Rules/Reduction/SumSinking.lean) | `sound` |
| sum lifting | [`Reduction/SumLifting.lean`](Marble/Rules/Reduction/SumLifting.lean) | `sound` |
| entry sum | [`Reduction/EntrySum.lean`](Marble/Rules/Reduction/EntrySum.lean) | `sound` |
| distribution | [`Reduction/Distribution.lean`](Marble/Rules/Reduction/Distribution.lean) | `sound` |
| exponential split | [`Reduction/ExponentialSplit.lean`](Marble/Rules/Reduction/ExponentialSplit.lean) | `rulePow_sound`, `ruleExp_sound`, `rulePhase_sound` |
| constant extraction | [`Reduction/ConstantExtraction.lean`](Marble/Rules/Reduction/ConstantExtraction.lean) | `sound` |
| scale extraction | [`Reduction/ScaleExtraction.lean`](Marble/Rules/Reduction/ScaleExtraction.lean) | `ruleRow_sound`, `ruleCol_sound` |
| Kronecker split | [`Reduction/KroneckerSplit.lean`](Marble/Rules/Reduction/KroneckerSplit.lean) | `sound`, `ruleFinite_sound`, `ruleReindex_sound` |
| index-map extraction | [`Reduction/IndexMapExtraction.lean`](Marble/Rules/Reduction/IndexMapExtraction.lean) | `ruleRow_sound`, `ruleCol_sound`, `ruleEncodedRow_sound`, `ruleEncodedCol_sound` |
| matrix distribution | [`Reduction/MatrixDistribution.lean`](Marble/Rules/Reduction/MatrixDistribution.lean) | `ruleMulLeft_sound`, `ruleMulRight_sound`, `ruleKron_sound`, `ruleSum_sound`, `ruleKronRight_sound`, `ruleDSum_sound` |
| sum narrowing | [`Reduction/SumNarrowing.lean`](Marble/Rules/Reduction/SumNarrowing.lean) | `ruleMulLeft_sound`, `ruleMulRight_sound`, `ruleKron_sound`, `ruleConst_sound`, `ruleKronLeft_sound`, `ruleDsumKron_sound`, `ruleDsumConst_sound` |
| selector pushing | [`Reduction/SelectorPushing.lean`](Marble/Rules/Reduction/SelectorPushing.lean) | `ruleMul_sound`, `ruleKron_sound`, `ruleKronSwap_sound`, `ruleComp_sound` |
| identity removal | [`Reduction/IdentityRemoval.lean`](Marble/Rules/Reduction/IdentityRemoval.lean) | `ruleLeft_sound`, `ruleRight_sound` |
| scale floating | [`Reduction/ScaleFloating.lean`](Marble/Rules/Reduction/ScaleFloating.lean) | `ruleMulLeft_sound`, `ruleMulRight_sound`, `ruleSum_sound`, `ruleMerge_sound`, `ruleKronLeft_sound`, `ruleKronRight_sound`, `ruleDSum_sound` |
| interchange | [`Reduction/Interchange.lean`](Marble/Rules/Reduction/Interchange.lean) | `sound` |
| scale split | [`Reduction/ScaleSplit.lean`](Marble/Rules/Reduction/ScaleSplit.lean) | `sound` |
| diagonal factors | [`Reduction/DiagonalFactors.lean`](Marble/Rules/Reduction/DiagonalFactors.lean) | `sound` |
| side cut | [`Reduction/SideCut.lean`](Marble/Rules/Reduction/SideCut.lean) | `rulePhase_sound`, `ruleSign_sound`, `rulePhaseFamily_sound`, `ruleComplexSignFamily_sound` |
| bitwise brackets | [`Reduction/BitwiseBrackets.lean`](Marble/Rules/Reduction/BitwiseBrackets.lean) | `sound` |
| image extraction | [`Reduction/ImageExtraction.lean`](Marble/Rules/Reduction/ImageExtraction.lean) | `ruleRow_sound`, `ruleCol_sound`, `ruleRowEncoded_sound`, `ruleColEncoded_sound`, `ruleDiagonalImage_sound` |
| bracket complement | [`Exploration/BracketComplement.lean`](Marble/Rules/Exploration/BracketComplement.lean) | `sound` |
| bracket signs | [`Exploration/BracketSigns.lean`](Marble/Rules/Exploration/BracketSigns.lean) | `sound`, `ruleSigns_sound` |
| windows | [`Exploration/Windows.lean`](Marble/Rules/Exploration/Windows.lean) | `sound`, `ruleShiftSum_sound` |
| early split | [`Exploration/EarlySplit.lean`](Marble/Rules/Exploration/EarlySplit.lean) | `sound`, `ruleReindex_sound` |
| order split | [`Exploration/OrderSplit.lean`](Marble/Rules/Exploration/OrderSplit.lean) | `sound` |
| offsets | [`Exploration/Offsets.lean`](Marble/Rules/Exploration/Offsets.lean) | `sound`, `ruleCyclic_sound`, `ruleTranslation_sound` |
| merging | [`Exploration/Merging.lean`](Marble/Rules/Exploration/Merging.lean) | `ruleMulLeft_sound`, `ruleMulRight_sound`, `ruleKron_sound`, `ruleKronRight_sound` |
| common scale | [`Exploration/CommonScale.lean`](Marble/Rules/Exploration/CommonScale.lean) | `sound` |
| like terms | [`Exploration/LikeTerms.lean`](Marble/Rules/Exploration/LikeTerms.lean) | `ruleCombine_sound`, `ruleDrop_sound` |
| family weights | [`Exploration/FamilyWeights.lean`](Marble/Rules/Exploration/FamilyWeights.lean) | `sound` |
| phase extraction | [`Exploration/PhaseExtraction.lean`](Marble/Rules/Exploration/PhaseExtraction.lean) | `sound` |
| or split (tutorial) | [`01_or_split/OrSplit.lean`](../tutorials/new_rules/01_or_split/OrSplit.lean) | `sound` |
| shift interval (tutorial) | [`02_shift_interval/ShiftInterval.lean`](../tutorials/new_rules/02_shift_interval/ShiftInterval.lean) | `sound` |

[Regrouping](Marble/Rules/Regrouping.lean) proves the associativity and addition commutativity
steps implicit in the matrix notation.
[Kronecker identities](Marble/Rules/Kronecker.lean) prove the merge of two comprehensions,
including identities, and the identity-padded product.
[Finite sums](Marble/Rewriting/FiniteSums.lean) proves splitting and reindexing sums along
bijections. [Transposition](Marble/Rewriting/Transpose.lean) proves that a well-typed form's
transpose denotes the transposed matrix and that every sound rule can be transposed.

## Register a proof

Save the proof under `Marble/Rules/Reduction/` or `Marble/Rules/Exploration/` according to
the rule's phase. Use `namespace Marble.Rules.<FileName>` and a theorem whose name ends
in `sound` and whose type is the rule's `Rule.Sound` proposition. Import the module in
[`Marble/Rules/All.lean`](Marble/Rules/All.lean) and register each soundness theorem with one
entry in its list, for example `⟨_, Rules.BracketComplement.sound⟩`. Lean infers the rule from
the theorem's type. Registration includes it in the soundness theorem for rewriting and in the
axiom audit.

## Axioms

The audit allows only Lean's standard axioms `propext` (propositional extensionality),
`Quot.sound` (soundness of quotients) and `Classical.choice` (classical choice). The final
check also rejects `sorry`, `admit`, `native_decide` and `decide +native`.
