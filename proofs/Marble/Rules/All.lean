import Marble.Rules.Reduction.PinnedSumCollapse
import Marble.Rules.Reduction.InnerSumProduct
import Marble.Rules.Reduction.SumSinking
import Marble.Rules.Reduction.SumLifting
import Marble.Rules.Reduction.EntrySum
import Marble.Rules.Reduction.Distribution
import Marble.Rules.Reduction.ExponentialSplit
import Marble.Rules.Reduction.ConstantExtraction
import Marble.Rules.Reduction.ScaleExtraction
import Marble.Rules.Reduction.KroneckerSplit
import Marble.Rules.Reduction.IndexMapExtraction
import Marble.Rules.Reduction.MatrixDistribution
import Marble.Rules.Reduction.SumNarrowing
import Marble.Rules.Reduction.SelectorPushing
import Marble.Rules.Reduction.IdentityRemoval
import Marble.Rules.Reduction.ScaleFloating
import Marble.Rules.Reduction.Interchange
import Marble.Rules.Reduction.ScaleSplit
import Marble.Rules.Reduction.DiagonalFactors
import Marble.Rules.Reduction.SideCut
import Marble.Rules.Reduction.BitwiseBrackets
import Marble.Rules.Reduction.ImageExtraction
import Marble.Rules.Exploration.BracketComplement
import Marble.Rules.Exploration.BracketSigns
import Marble.Rules.Exploration.Windows
import Marble.Rules.Exploration.EarlySplit
import Marble.Rules.Exploration.OrderSplit
import Marble.Rules.Exploration.Offsets
import Marble.Rules.Exploration.Merging
import Marble.Rules.Exploration.CommonScale
import Marble.Rules.Exploration.LikeTerms
import Marble.Rules.Exploration.FamilyWeights
import Marble.Rules.Exploration.PhaseExtraction
import Marble.Rules.Regrouping
import Marble.Rules.Kronecker

/-!
# All rewrite rules, and the soundness of rewriting for them

`paperRules` lists every rewrite rule of MARBLE (reduction and exploration), together with the rules that regroup and
reorder the operands of `+`, `@` and `⊗` (`Marble.Rules.Regrouping`), which the paper's notation leaves implicit.
`paperRules_sound` proves each of them sound: on a well-typed left side where its side condition holds, the right
side is well-typed and denotes the same matrix. So the paper's theorem on the soundness of rewriting (Section 5.2),
whose one hypothesis is that every rule is sound, holds outright for these rules:

* `reduction_sound_paper`: every form reached from a well-typed program by applying the rules forwards is
  well-typed and denotes the program's matrix at every environment of the size domain;
* `rewriting_sound_typed_paper`: the same for forms reached by applying the rules forwards or backwards to
  well-typed parts, as exploration does;
* `rewriting_sound_paper`: the equality of matrices alone, for forms reached forwards or backwards from any form.
-/

namespace Marble

/-- One entry per soundness theorem. Lean infers the rule from the theorem's type. -/
noncomputable def provedRules : List { R : Rule // R.Sound } :=
  [
    ⟨_, Rules.PinnedSumCollapse.sound⟩,
    ⟨_, Rules.InnerSumProduct.sound⟩,
    ⟨_, Rules.SumSinking.sound⟩,
    ⟨_, Rules.SumLifting.sound⟩,
    ⟨_, Rules.EntrySum.sound⟩,
    ⟨_, Rules.Distribution.sound⟩,
    ⟨_, Rules.ExponentialSplit.rulePow_sound⟩,
    ⟨_, Rules.ExponentialSplit.ruleExp_sound⟩,
    ⟨_, Rules.ExponentialSplit.rulePhase_sound⟩,
    ⟨_, Rules.ConstantExtraction.sound⟩,
    ⟨_, Rules.ScaleExtraction.ruleRow_sound⟩,
    ⟨_, Rules.ScaleExtraction.ruleCol_sound⟩,
    ⟨_, Rules.KroneckerSplit.sound⟩,
    ⟨_, Rules.IndexMapExtraction.ruleRow_sound⟩,
    ⟨_, Rules.IndexMapExtraction.ruleCol_sound⟩,
    ⟨_, Rules.MatrixDistribution.ruleMulLeft_sound⟩,
    ⟨_, Rules.MatrixDistribution.ruleMulRight_sound⟩,
    ⟨_, Rules.MatrixDistribution.ruleKron_sound⟩,
    ⟨_, Rules.MatrixDistribution.ruleSum_sound⟩,
    ⟨_, Rules.MatrixDistribution.ruleKronRight_sound⟩,
    ⟨_, Rules.MatrixDistribution.ruleDSum_sound⟩,
    ⟨_, Rules.SumNarrowing.ruleMulLeft_sound⟩,
    ⟨_, Rules.SumNarrowing.ruleMulRight_sound⟩,
    ⟨_, Rules.SumNarrowing.ruleKron_sound⟩,
    ⟨_, Rules.SumNarrowing.ruleConst_sound⟩,
    ⟨_, Rules.SelectorPushing.ruleMul_sound⟩,
    ⟨_, Rules.SelectorPushing.ruleKron_sound⟩,
    ⟨_, Rules.SelectorPushing.ruleKronSwap_sound⟩,
    ⟨_, Rules.SelectorPushing.ruleComp_sound⟩,
    ⟨_, Rules.IdentityRemoval.ruleLeft_sound⟩,
    ⟨_, Rules.IdentityRemoval.ruleRight_sound⟩,
    ⟨_, Rules.ScaleFloating.ruleMulLeft_sound⟩,
    ⟨_, Rules.ScaleFloating.ruleMulRight_sound⟩,
    ⟨_, Rules.ScaleFloating.ruleSum_sound⟩,
    ⟨_, Rules.ScaleFloating.ruleMerge_sound⟩,
    ⟨_, Rules.ScaleFloating.ruleKronLeft_sound⟩,
    ⟨_, Rules.ScaleFloating.ruleKronRight_sound⟩,
    ⟨_, Rules.ScaleFloating.ruleDSum_sound⟩,
    ⟨_, Rules.Interchange.sound⟩,
    ⟨_, Rules.ScaleSplit.sound⟩,
    ⟨_, Rules.DiagonalFactors.sound⟩,
    ⟨_, Rules.SideCut.rulePhase_sound⟩,
    ⟨_, Rules.SideCut.ruleSign_sound⟩,
    ⟨_, Rules.SideCut.rulePhaseFamily_sound⟩,
    ⟨_, Rules.SideCut.ruleComplexSignFamily_sound⟩,
    ⟨_, Rules.BitwiseBrackets.sound⟩,
    ⟨_, Rules.ImageExtraction.ruleRow_sound⟩,
    ⟨_, Rules.ImageExtraction.ruleCol_sound⟩,
    ⟨_, Rules.ImageExtraction.ruleRowEncoded_sound⟩,
    ⟨_, Rules.ImageExtraction.ruleColEncoded_sound⟩,
    ⟨_, Rules.ImageExtraction.ruleDiagonalImage_sound⟩,
    ⟨_, Rules.BracketComplement.sound⟩,
    ⟨_, Rules.BracketSigns.sound⟩,
    ⟨_, Rules.BracketSigns.ruleSigns_sound⟩,
    ⟨_, Rules.Windows.sound⟩,
    ⟨_, Rules.Windows.ruleShiftSum_sound⟩,
    ⟨_, Rules.EarlySplit.sound⟩,
    ⟨_, Rules.EarlySplit.ruleReindex_sound⟩,
    ⟨_, Rules.OrderSplit.sound⟩,
    ⟨_, Rules.Offsets.sound⟩,
    ⟨_, Rules.Offsets.ruleCyclic_sound⟩,
    ⟨_, Rules.Offsets.ruleTranslation_sound⟩,
    ⟨_, Rules.Merging.ruleMulLeft_sound⟩,
    ⟨_, Rules.Merging.ruleMulRight_sound⟩,
    ⟨_, Rules.Merging.ruleKron_sound⟩,
    ⟨_, Rules.Merging.ruleKronRight_sound⟩,
    ⟨_, Rules.CommonScale.sound⟩,
    ⟨_, Rules.LikeTerms.ruleCombine_sound⟩,
    ⟨_, Rules.LikeTerms.ruleDrop_sound⟩,
    ⟨_, Rules.FamilyWeights.sound⟩,
    ⟨_, Rules.PhaseExtraction.sound⟩,
    ⟨_, Rules.Regrouping.addComm_sound⟩,
    ⟨_, Rules.Regrouping.addAssoc_sound⟩,
    ⟨_, Rules.Regrouping.addAssocRev_sound⟩,
    ⟨_, Rules.Regrouping.mulAssoc_sound⟩,
    ⟨_, Rules.Regrouping.mulAssocRev_sound⟩,
    ⟨_, Rules.Regrouping.kronAssoc_sound⟩,
    ⟨_, Rules.Regrouping.kronAssocRev_sound⟩,
    ⟨_, Rules.KroneckerSplit.ruleFinite_sound⟩,
    ⟨_, Rules.KroneckerSplit.ruleReindex_sound⟩,
    ⟨_, Rules.IndexMapExtraction.ruleEncodedRow_sound⟩,
    ⟨_, Rules.IndexMapExtraction.ruleEncodedCol_sound⟩,
    ⟨_, Rules.InnerSumProduct.ruleFamily_sound⟩,
    ⟨_, Rules.PinnedSumCollapse.ruleInRange_sound⟩,
    ⟨_, Rules.PinnedSumCollapse.ruleFamily_sound⟩,
    ⟨_, Rules.PinnedSumCollapse.rulePins_sound⟩,
    ⟨_, Rules.SumNarrowing.ruleKronLeft_sound⟩,
    ⟨_, Rules.SumNarrowing.ruleDsumKron_sound⟩,
    ⟨_, Rules.SumNarrowing.ruleDsumConst_sound⟩,
    ⟨_, Rules.Kronecker.merge_sound⟩,
    ⟨_, Rules.Kronecker.paddedProduct_sound⟩
  ]

/-- Every registered rule, in declaration order. -/
noncomputable def paperRules : List Rule :=
  provedRules.map Subtype.val

/-- Every registered rule is sound. -/
theorem paperRules_sound : ∀ R ∈ paperRules, R.Sound := by
  intro R hR
  obtain ⟨proved, _, rfl⟩ := List.mem_map.mp hR
  exact proved.property

/-- Every rewrite rule of MARBLE keeps forms well-typed. -/
theorem paperRules_preserveTypes : ∀ R ∈ paperRules, R.PreservesTypes :=
  fun R hR => (paperRules_sound R hR).2

/-- **Soundness of rewriting for MARBLE's rules, for reduction** (the paper's theorem in Section 5.2). Let `P` be a
well-typed program with size domain `D`. Every form `F` reached from `P` by applying MARBLE's rules forwards is
well-typed and denotes the same matrix as `P`, at every environment in `D`. -/
theorem reduction_sound_paper {D : Env → Prop} {P F : Term} (hP : ∀ ρ, D ρ → WellTyped ρ P)
    (hF : Reduces paperRules D P F) : ∀ ρ, D ρ → WellTyped ρ F ∧ den ρ F = den ρ P :=
  reduction_sound paperRules_sound hP hF

/-- **Soundness of rewriting for MARBLE's rules, for exploration** (the paper's theorem in Section 5.2). Let `P` be a
well-typed program with size domain `D`. Every form `F` reached from `P` by applying MARBLE's rules forwards or
backwards to well-typed parts is well-typed and denotes the same matrix as `P`, at every environment in `D`. -/
theorem rewriting_sound_typed_paper {D : Env → Prop} {P F : Term} (hP : ∀ ρ, D ρ → WellTyped ρ P)
    (hF : Rewrites paperRules D P F) : ∀ ρ, D ρ → WellTyped ρ F ∧ den ρ F = den ρ P :=
  rewriting_sound_typed paperRules_sound hP hF

/-- **MARBLE's rules keep the matrix, forwards and backwards.** Every form `F` reached from a form `P` with size
domain `D` by applying MARBLE's rules forwards or backwards to well-typed parts denotes the same matrix as `P` at every
environment in `D`. -/
theorem rewriting_sound_paper {D : Env → Prop} {P F : Term} (hF : Rewrites paperRules D P F) :
    ∀ ρ, D ρ → den ρ F = den ρ P :=
  rewriting_sound (fun R hR => (paperRules_sound R hR).1) hF

end Marble
