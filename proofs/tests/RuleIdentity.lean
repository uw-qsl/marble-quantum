import Marble.Rewriting.RuleIdentity
import Marble.Rewriting.Transpose

/-!
# Which soundness theorems the audit accepts as a rule's own proof

`scripts/check.sh` runs this file. Each case is a namespace holding a rule and its soundness theorem; `#guard_msgs`
states whether the audit accepts it or the message it refuses it with. A tutorial's theorem is checked against the
registry `RuleIdentityTest.registry` (`tutorialRuleProvedBy`); a registry is checked whole (`registeredRuleProofs`).
-/

open Marble

/-- A rule for each tag: both sides are the filling itself, so it is sound with a one-line proof, and different tags
give different rules (their side conditions differ). -/
def RuleIdentityTest.tagged (tag : Nat) : Rule where
  name := "tagged"
  Inst := Term
  lhs := id
  rhs := id
  side := fun _ _ => tag = tag

theorem RuleIdentityTest.tagged_sound (tag : Nat) : (RuleIdentityTest.tagged tag).Sound :=
  ⟨fun _ _ _ _ => rfl, fun _ _ _ typed => typed⟩

namespace RuleIdentityTest.Foreign
def rule : Rule := tagged 1
theorem sound : rule.Sound := tagged_sound _
theorem second_sound : rule.Sound := tagged_sound _
end RuleIdentityTest.Foreign

/-- The registry the tutorial cases are checked against. -/
noncomputable def RuleIdentityTest.registry : List { R : Rule // R.Sound } := [⟨_, RuleIdentityTest.Foreign.sound⟩]

-- A rule of its own namespace, directly or under a local name.
namespace RuleIdentityTest.Own
def rule : Rule := tagged 2
theorem sound : rule.Sound := tagged_sound _
end RuleIdentityTest.Own

#guard_msgs in
run_meta discard <| tutorialRuleProvedBy ``RuleIdentityTest.Own.sound ``RuleIdentityTest.registry

namespace RuleIdentityTest.LocalName
def base : Rule := tagged 3
def rule : Rule := base
theorem sound : rule.Sound := tagged_sound _
end RuleIdentityTest.LocalName

#guard_msgs in
run_meta discard <| tutorialRuleProvedBy ``RuleIdentityTest.LocalName.sound ``RuleIdentityTest.registry

-- Another registered rule's parts, reused with a stronger side condition, with another side condition, or transposed:
-- a rule of its own, which its theorem proves sound.
namespace RuleIdentityTest.Stronger
def rule : Rule where
  name := "stronger"
  Inst := RuleIdentityTest.Foreign.rule.Inst
  lhs := RuleIdentityTest.Foreign.rule.lhs
  rhs := RuleIdentityTest.Foreign.rule.rhs
  side θ ρ := RuleIdentityTest.Foreign.rule.side θ ρ ∧ θ = θ
theorem sound : rule.Sound :=
  ⟨fun θ ρ holds typed => RuleIdentityTest.Foreign.sound.1 θ ρ holds.1 typed,
    fun θ ρ holds typed => RuleIdentityTest.Foreign.sound.2 θ ρ holds.1 typed⟩
end RuleIdentityTest.Stronger

#guard_msgs in
run_meta discard <| tutorialRuleProvedBy ``RuleIdentityTest.Stronger.sound ``RuleIdentityTest.registry

namespace RuleIdentityTest.OtherSide
def rule : Rule := { RuleIdentityTest.Foreign.rule with side := fun _ _ => False }
theorem sound : rule.Sound := ⟨fun _ _ never _ => False.elim never, fun _ _ never _ => False.elim never⟩
end RuleIdentityTest.OtherSide

#guard_msgs in
run_meta discard <| tutorialRuleProvedBy ``RuleIdentityTest.OtherSide.sound ``RuleIdentityTest.registry

namespace RuleIdentityTest.Transposed
noncomputable def rule : Rule := RuleIdentityTest.Foreign.rule.transpose
theorem sound : rule.Sound := Rule.Sound.transpose RuleIdentityTest.Foreign.sound
end RuleIdentityTest.Transposed

#guard_msgs in
run_meta discard <| tutorialRuleProvedBy ``RuleIdentityTest.Transposed.sound ``RuleIdentityTest.registry

-- Another namespace's rule, named directly.
namespace RuleIdentityTest.Direct
theorem sound : RuleIdentityTest.Foreign.rule.Sound := RuleIdentityTest.Foreign.sound
end RuleIdentityTest.Direct

/-- error: RuleIdentityTest.Direct.sound must prove Rule.Sound for a rule declared in RuleIdentityTest.Direct, not
  for RuleIdentityTest.Foreign.rule -/
#guard_msgs (whitespace := lax) in
run_meta discard <| tutorialRuleProvedBy ``RuleIdentityTest.Direct.sound ``RuleIdentityTest.registry

-- The registered rule under another name: an alias, a rename, an update of its name, a copy of every part.
namespace RuleIdentityTest.Alias
def rule : Rule := RuleIdentityTest.Foreign.rule
theorem sound : rule.Sound := RuleIdentityTest.Foreign.sound
end RuleIdentityTest.Alias

/-- error: RuleIdentityTest.Alias.sound proves RuleIdentityTest.Alias.rule, which is the registered rule
  RuleIdentityTest.Foreign.rule (proved by RuleIdentityTest.Foreign.sound) under another name: their metavariables,
  sides and side conditions are definitionally equal. A new rule changes the sides or the side condition of the rules
  it reuses -/
#guard_msgs (whitespace := lax) in
run_meta discard <| tutorialRuleProvedBy ``RuleIdentityTest.Alias.sound ``RuleIdentityTest.registry

namespace RuleIdentityTest.Renamed
def renamed : Rule := RuleIdentityTest.Foreign.rule
def rule : Rule := renamed
theorem sound : rule.Sound := RuleIdentityTest.Foreign.sound
end RuleIdentityTest.Renamed

/-- error: RuleIdentityTest.Renamed.sound proves RuleIdentityTest.Renamed.rule, which is the registered rule
  RuleIdentityTest.Foreign.rule (proved by RuleIdentityTest.Foreign.sound) under another name: their metavariables,
  sides and side conditions are definitionally equal. A new rule changes the sides or the side condition of the rules
  it reuses -/
#guard_msgs (whitespace := lax) in
run_meta discard <| tutorialRuleProvedBy ``RuleIdentityTest.Renamed.sound ``RuleIdentityTest.registry

namespace RuleIdentityTest.Updated
def rule : Rule := { RuleIdentityTest.Foreign.rule with name := "updated" }
theorem sound : rule.Sound := RuleIdentityTest.Foreign.sound
end RuleIdentityTest.Updated

/-- error: RuleIdentityTest.Updated.sound proves RuleIdentityTest.Updated.rule, which is the registered rule
  RuleIdentityTest.Foreign.rule (proved by RuleIdentityTest.Foreign.sound) under another name: their metavariables,
  sides and side conditions are definitionally equal. A new rule changes the sides or the side condition of the rules
  it reuses -/
#guard_msgs (whitespace := lax) in
run_meta discard <| tutorialRuleProvedBy ``RuleIdentityTest.Updated.sound ``RuleIdentityTest.registry

namespace RuleIdentityTest.Copied
def rule : Rule where
  name := "copied"
  Inst := RuleIdentityTest.Foreign.rule.Inst
  lhs := RuleIdentityTest.Foreign.rule.lhs
  rhs := RuleIdentityTest.Foreign.rule.rhs
  side := RuleIdentityTest.Foreign.rule.side
theorem sound : rule.Sound := RuleIdentityTest.Foreign.sound
end RuleIdentityTest.Copied

/-- error: RuleIdentityTest.Copied.sound proves RuleIdentityTest.Copied.rule, which is the registered rule
  RuleIdentityTest.Foreign.rule (proved by RuleIdentityTest.Foreign.sound) under another name: their metavariables,
  sides and side conditions are definitionally equal. A new rule changes the sides or the side condition of the rules
  it reuses -/
#guard_msgs (whitespace := lax) in
run_meta discard <| tutorialRuleProvedBy ``RuleIdentityTest.Copied.sound ``RuleIdentityTest.registry

namespace RuleIdentityTest.LetAlias
def rule : Rule :=
  let original := RuleIdentityTest.Foreign.rule
  original
theorem sound : rule.Sound := RuleIdentityTest.Foreign.sound
end RuleIdentityTest.LetAlias

/-- error: RuleIdentityTest.LetAlias.sound proves RuleIdentityTest.LetAlias.rule, which is the registered rule
  RuleIdentityTest.Foreign.rule (proved by RuleIdentityTest.Foreign.sound) under another name: their metavariables,
  sides and side conditions are definitionally equal. A new rule changes the sides or the side condition of the rules
  it reuses -/
#guard_msgs (whitespace := lax) in
run_meta discard <| tutorialRuleProvedBy ``RuleIdentityTest.LetAlias.sound ``RuleIdentityTest.registry

namespace RuleIdentityTest.IrreducibleAlias
@[irreducible] def rule : Rule := RuleIdentityTest.Foreign.rule
theorem sound : rule.Sound := by unfold rule; exact RuleIdentityTest.Foreign.sound
end RuleIdentityTest.IrreducibleAlias

/-- error: RuleIdentityTest.IrreducibleAlias.sound proves RuleIdentityTest.IrreducibleAlias.rule, which is the
  registered rule RuleIdentityTest.Foreign.rule (proved by RuleIdentityTest.Foreign.sound) under another name: their
  metavariables, sides and side conditions are definitionally equal. A new rule changes the sides or the side
  condition of the rules it reuses -/
#guard_msgs (whitespace := lax) in
run_meta discard <| tutorialRuleProvedBy ``RuleIdentityTest.IrreducibleAlias.sound ``RuleIdentityTest.registry

-- A theorem that proves something else.
namespace RuleIdentityTest.Unrelated
theorem sound : True := trivial
end RuleIdentityTest.Unrelated

/-- error: RuleIdentityTest.Unrelated.sound must have type Rule.Sound, for a rule declared in
  RuleIdentityTest.Unrelated -/
#guard_msgs (whitespace := lax) in
run_meta discard <| tutorialRuleProvedBy ``RuleIdentityTest.Unrelated.sound ``RuleIdentityTest.registry

-- Whole registries: rules of their own are accepted; a rule registered twice, or under two names, is refused.
noncomputable def RuleIdentityTest.honest : List { R : Rule // R.Sound } :=
  [⟨_, RuleIdentityTest.Foreign.sound⟩, ⟨_, RuleIdentityTest.Own.sound⟩, ⟨_, RuleIdentityTest.Stronger.sound⟩,
    ⟨_, RuleIdentityTest.OtherSide.sound⟩, ⟨_, RuleIdentityTest.Transposed.sound⟩]

/-- info: 5 -/
#guard_msgs in
run_meta Lean.logInfo m!"{(← registeredRuleProofs ``RuleIdentityTest.honest).size}"

noncomputable def RuleIdentityTest.twoNames : List { R : Rule // R.Sound } :=
  [⟨_, RuleIdentityTest.Foreign.sound⟩, ⟨_, RuleIdentityTest.Own.sound⟩, ⟨_, RuleIdentityTest.Copied.sound⟩]

/-- error: RuleIdentityTest.Foreign.rule and RuleIdentityTest.Copied.rule, registered by RuleIdentityTest.Foreign.sound
  and RuleIdentityTest.Copied.sound, are the same rule: their metavariables, sides and side conditions are
  definitionally equal. Register a rule once; a new rule changes the sides or the side condition of the rules it
  reuses -/
#guard_msgs (whitespace := lax) in
run_meta discard <| registeredRuleProofs ``RuleIdentityTest.twoNames

noncomputable def RuleIdentityTest.twoTheorems : List { R : Rule // R.Sound } :=
  [⟨_, RuleIdentityTest.Foreign.sound⟩, ⟨_, RuleIdentityTest.Foreign.second_sound⟩]

/-- error: RuleIdentityTest.Foreign.rule is registered twice, by RuleIdentityTest.Foreign.sound and
  RuleIdentityTest.Foreign.second_sound: register a rule once -/
#guard_msgs (whitespace := lax) in
run_meta discard <| registeredRuleProofs ``RuleIdentityTest.twoTheorems

noncomputable def RuleIdentityTest.oneTheoremTwice : List { R : Rule // R.Sound } :=
  [⟨_, RuleIdentityTest.Foreign.sound⟩, ⟨_, RuleIdentityTest.Foreign.sound⟩]

/-- error: Soundness theorem RuleIdentityTest.Foreign.sound is registered more than once -/
#guard_msgs in
run_meta discard <| registeredRuleProofs ``RuleIdentityTest.oneTheoremTwice
