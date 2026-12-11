import Marble.Rewriting.Rule

/-!
# A registered rule is a rule of its own

`Marble/Axioms.lean` audits the axioms of every theorem of the registry `Marble.provedRules`, and `scripts/check.sh`
audits each tutorial's theorem. Before that, the functions below check what each theorem proves, so that no rule
passes on another rule's proof:

* a registered or tutorial theorem `N.t` proves `Rule.Sound R` for a rule `R` declared in the namespace `N`;
* `R` is not another registered rule under a new name. Two rules are the same rule when their metavariables, sides and
  side conditions are definitionally equal, at every transparency; a rule's name is only its label. So an alias
  (`def rule := Other.rule`, also when it is `@[irreducible]`), a rename through other definitions or a `let`, an
  update of the name alone (`{ Other.rule with name := "..." }`) and a copy of every part are refused, however they
  are written. A rule that reuses another rule's parts and changes
  a side or the side condition, or that transposes it, is a rule of its own: its theorem proves it sound, and the
  audit accepts it.

This decides whether two rules are the same rule (the compiler's declaration lint is a fast first pass over the text,
which catches the common spellings of an alias), and a refusal points at the declaration of the rule that repeats
another: in a module the check imports, its file and line begin the message; in the file being checked, the message is
logged at the declaration.
-/

namespace Marble

open Lean Meta

/-- The rule that the theorem `proof` proves sound: the rule `R` of `proof : Rule.Sound R`, which must be declared in
the namespace of `proof`. -/
def ruleProvedBy (proof : Name) : MetaM Name := do
  let .thmInfo info ← getConstInfo proof
    | throwError "{proof} must be a theorem"
  let owner := proof.getPrefix
  let rule ← match_expr info.type with
    | Marble.Rule.Sound proven =>
      let .const name _ := proven
        | throwError "{proof} must prove Rule.Sound for a rule declared in {owner}, not for an expression"
      pure name
    | _ => throwError "{proof} must have type Rule.Sound, for a rule declared in {owner}"
  unless rule.getPrefix == owner do
    throwError "{proof} must prove Rule.Sound for a rule declared in {owner}, not for {rule}"
  pure rule

/-- Where the declaration of `name` is, when it is in a module the current file imports: that module's file under
the Lean project and the declaration's line, such as `Marble/Rules/Reduction/ScaleSplit.lean:12`. -/
def importedDeclarationPlace (name : Name) : MetaM (Option String) := do
  let env ← getEnv
  let some module := env.getModuleIdxFor? name | return none
  let file := "/".intercalate ((env.header.moduleNames[module.toNat]!).components.map (·.toString)) ++ ".lean"
  match ← findDeclarationRanges? name with
  | some ranges => return some s!"{file}:{ranges.range.pos.line}"
  | none => return some file

/-- Throws `message` at the declaration of the rule `name`: in an imported module, with its file and line first
(`importedDeclarationPlace`); in the file being checked, at the declaration itself. -/
def throwAtDeclaration (name : Name) (message : MessageData) : MetaM α := do
  if let some place ← importedDeclarationPlace name then
    throwError m!"{place}: " ++ message
  let some ranges ← findDeclarationRanges? name | throwError message
  let map ← getFileMap
  let position := SourceInfo.synthetic (map.ofPosition ranges.range.pos) (map.ofPosition ranges.range.endPos)
  throwErrorAt (Syntax.atom position "") message

/-- Whether the rules `first` and `second` are the same rule: their metavariables, sides and side conditions are
definitionally equal, every definition unfolded (an irreducible one too). Their names are not compared. -/
def sameRule (first second : Name) : MetaM Bool := do
  let firstRule ← mkConstWithFreshMVarLevels first
  let secondRule ← mkConstWithFreshMVarLevels second
  let same (field : Name) := isDefEq (mkApp (mkConst field) firstRule) (mkApp (mkConst field) secondRule)
  withCurrHeartbeats <| withoutModifyingState <| withTransparency .all <|
    same ``Rule.Inst <&&> same ``Rule.lhs <&&> same ``Rule.rhs <&&> same ``Rule.side

/-- The entries of the registry `registry`, a list of rules each paired with its soundness theorem (as
`Marble.provedRules`), in order: each theorem with the rule it proves, checked to be a named theorem, registered once,
that proves its own rule (`ruleProvedBy`). -/
def registryEntries (registry : Name) : MetaM (Array (Name × Name)) := do
  let .defnInfo definition ← getConstInfo registry
    | throwError "Expected a definition of the registered rules"
  let mut entries := definition.value
  let mut found := #[]
  repeat
    -- Large list literals introduce let bindings between their entries.
    let node ← whnf entries
    match_expr node with
    | List.nil _ => break
    | List.cons _ entry rest =>
      match_expr entry with
      | Subtype.mk _ _ rule proof =>
        let .const name _ := proof
          | throwError "Register each rule with a named soundness theorem"
        let proven ← ruleProvedBy name
        unless rule.isConstOf proven do
          throwError "The registered theorem {name} must prove Rule.Sound for its own rule (found {proven})"
        if found.any (·.1 == name) then
          throwError "Soundness theorem {name} is registered more than once"
        found := found.push (name, proven)
        entries := rest
      | _ => throwError "Expected a rule paired with its soundness theorem"
    | _ => throwError "Expected a list of registered rules"
  pure found

/-- The entries of the registry `registry` (`registryEntries`), checked so that no two of them prove the same rule
(`sameRule`). -/
def registeredRuleProofs (registry : Name) : MetaM (Array (Name × Name)) := do
  let entries ← registryEntries registry
  for later in [0:entries.size] do
    let (laterProof, laterRule) := entries[later]!
    for earlier in [0:later] do
      let (earlierProof, earlierRule) := entries[earlier]!
      if earlierRule == laterRule then
        throwError "{laterRule} is registered twice, by {earlierProof} and {laterProof}: register a rule once"
      if ← sameRule earlierRule laterRule then
        throwAtDeclaration laterRule <|
          m!"{earlierRule} and {laterRule}, registered by {earlierProof} and {laterProof}, are the same " ++
          m!"rule: their metavariables, sides and side conditions are definitionally equal. Register a rule once; " ++
          m!"a new rule changes the sides or the side condition of the rules it reuses"
  pure entries

/-- The rule that the tutorial theorem `proof` proves sound (`ruleProvedBy`), checked not to be the same rule as a
rule of the registry `registry` (`sameRule`). -/
def tutorialRuleProvedBy (proof : Name) (registry : Name) : MetaM Name := do
  let rule ← ruleProvedBy proof
  for (registeredProof, registered) in ← registryEntries registry do
    if ← sameRule registered rule then
      throwAtDeclaration rule <| m!"{proof} proves {rule}, which is the registered rule {registered} (proved by " ++
        m!"{registeredProof}) under another name: their metavariables, sides and side conditions are " ++
        m!"definitionally equal. A new rule changes the sides or the side condition of the rules it reuses"
  pure rule

end Marble
