#ifndef MARBLE_TRANSFORMS_PASSES_TD
#define MARBLE_TRANSFORMS_PASSES_TD

include "mlir/Pass/PassBase.td"

def MarbleUnfold : Pass<"marble-unfold", "::marble::ProgramOp"> {
  let summary = "Push adjoints and transposes down to the comprehensions";
  let description = [{
    M† and Mᵀ by their recursive definitions: through +, ⊗, @ (in reverse order), Σ and ⊕ and scale, to
    the comprehensions, where † swaps the binders and conjugates the body and ᵀ swaps the binders. The program is
    rebuilt from what its result reads, each value's swap of each kind once in each block that reads it and a binder's
    body once for each form it is read in, its size counted first: past the budget of expanded trees it is refused
    before anything is built. add, matmul and kron stay flattened.
  }];
  let statistics = [
    Statistic<"flattenOperationsVisited", "flatten-operations-visited", "Program operations visited during flattening">,
    Statistic<"flattenOperandsPlaced", "flatten-operands-placed", "Operands placed in the flat operand lists">,
  ];
  let dependentDialects = ["::marble::MarbleDialect"];
}

def MarbleNormalize : Pass<"marble-normalize", "::marble::ProgramOp"> {
  let summary = "Rewrite the program's result to its normal form";
  let description = [{
    The result term, irreducible under the normalization rules, applied by its strategy: a term's
    operands first; inside a comprehension, and a family standing directly over one, the comprehension's rules in
    order; at a matrix operation with normal operands, the matrix rules. The terms are rewritten as an immutable graph
    (lib/Normalize/Terms.h), each made once, and exported once normal, each in the binder whose index it reads; add,
    matmul and kron are flattened after. Run after --marble-unfold, on the program's domain (the cut's).
  }];
  let options = [
    Option<"innerSumProduct", "inner-sum-product", "bool", /*default=*/"true",
           "Apply the inner-sum product">,
    Option<"forkCheck", "fork-check", "bool", /*default=*/"::marble::kDevChecks",
           "At every term reached, take every other rule application too and compare the normal forms by ≈; "
           "on by default in the builds with assertions">,
    Option<"randomSeed", "random-seed", "std::uint64_t", /*default=*/"0",
           "Apply the rules in a random order of rule and position, the same for one seed; 0, the "
           "strategy">,
    Option<"checkSteps", "check-steps", "std::uint64_t", /*default=*/"0",
           "The steps of marble_math work each dev check may take in its meter scope, past which it ends inconclusive; "
           "0, the larger of the work budget and its default">,
    Option<"enforceTerminationOrder", "enforce-termination-order", "bool", /*default=*/"false",
           "A rule application that does not lower the termination order is an internal error naming the rule, not a "
           "counted miss (order-misses); the order is a development advisory, checked only in the builds with "
           "assertions: without them the option is accepted and does nothing">,
  ];
  let statistics = [
    Statistic<"terms", "terms", "The terms normalization made">,
    Statistic<"operands", "operands", "The operands of every term it built, made or found: its work (6.5)">,
    Statistic<"mathSteps", "math-steps", "The steps marble_math's meter counted: decisions, canonical forms, ranges">,
    Statistic<"orderSteps", "order-steps", "The work of the dev check's comparisons of the termination order: terms read, monomials reduced, numbers built (0 without assertions)">,
    Statistic<"orderMisses", "order-misses", "The rule applications that did not lower the termination order, a development advisory: counted, each an error under enforce-termination-order (0 without assertions)">,
  ];
  let dependentDialects = ["::marble::MarbleDialect"];
}

def MarbleCut : Pass<"marble-cut", "::marble::ProgramOp"> {
  let summary = "Raise the program's domain to the least target sizes";
  let description = [{
    The cut, minima as a domain text ("N >= 8, n >= 3"): each names a parameter of the program, whose minimum becomes
    at least it. Run before --marble-normalize, whose side conditions then decide on the cut domain.
  }];
  let options = [
    Option<"cut", "cut", "std::string", /*default=*/"\"\"", "The least target sizes, as a domain's text">,
  ];
  let dependentDialects = ["::marble::MarbleDialect"];
}

def MarbleApplyRule : Pass<"marble-apply-rule", "::marble::ProgramOp"> {
  let summary = "Apply one normalization rule wherever it matches, with no strategy";
  let description = [{
    The rule named, once at each term the result reaches, operands first, wherever it matches and its side condition
    holds; its right sides are not normalized. A rule's soundness must not depend on which rules ran before it, so
    the denotation is the program's whatever the term. Run after --marble-unfold.
  }];
  let options = [
    Option<"rule", "rule", "std::string", /*default=*/"\"\"", "The rule's name, as the table has it">,
  ];
  let statistics = [
    Statistic<"applied", "applied", "The terms the rule rewrote">,
  ];
  let dependentDialects = ["::marble::MarbleDialect"];
}

def MarbleVerifyNormal : Pass<"marble-verify-normal", "::marble::ProgramOp"> {
  let summary = "Refuse a result that a normalization rule still applies to";
  let description = [{
    Every term the result reaches, under its families: a rule of the table that matches it with its side condition
    holding is an error naming the rule and the term. The program is left as it is.
  }];
  let options = [
    Option<"innerSumProduct", "inner-sum-product", "bool", /*default=*/"true",
           "Whether the inner-sum product is one of the rules (as --marble-normalize's option)">,
  ];
  let dependentDialects = ["::marble::MarbleDialect"];
}

def MarblePieces : Pass<"marble-pieces", "::marble::ProgramOp"> {
  let summary = "Check that a normal form's comprehensions are normal-form pieces";
  let description = [{
    Each comprehension the result reaches: a diagonal, a map or its mirror, or one that reads its row and column only
    through bare axes. Each that is not is a remark naming the part whose unknown range kept index-map extraction from
    it; one that no failed side condition explains is an error. The program is left as it is.
  }];
  let dependentDialects = ["::marble::MarbleDialect"];
}

def MarbleObligations : Pass<"marble-obligations", "::marble::ProgramOp"> {
  let summary = "The obligations of the conventions the program can reach, with their states";
  let description = [{
    Every site of the program's formulas where one of the language's conventions can be reached (s / 0 = 0, log 0 = 0, a negative
    power, a shift by a negative amount, a bit position outside the operand, a lookup outside its table, a division or
    reduction by 0, parity of a negative) has an obligation: the convention is not reached at any point of the domain where
    the site's path condition holds. Each ends proved, witnessed (a point, quoted), undecided, or refused (a budget cut it
    short). Run on the program as written, before --marble-unfold; the program is not changed; the report is JSON.
  }];
  let options = [
    Option<"report", "report", "std::string", /*default=*/"\"\"", "The file the JSON report of every site is written to">,
    Option<"data", "data", "bool", /*default=*/"false",
           "Read the scalar tables' entries (eval and compile): at check an obligation they decide is undecided">,
    Option<"strict", "strict", "bool", /*default=*/"false", "An undecided or refused obligation is an error">,
    Option<"exploratory", "exploratory", "bool", /*default=*/"false",
           "Witnessed obligations are warnings too, for exploratory work">,
    Option<"consts", "consts", "std::string", /*default=*/"\"\"",
           "The consts' values, \"c=1/2, d=3\" (eval and compile): at check an obligation they decide is undecided">,
    Option<"compile", "compile", "bool", /*default=*/"false",
           "Compile's policy: an obligation witnessed only with the values given is a warning">,
  ];
  let statistics = [
    Statistic<"sites", "sites", "The sites of the conventions it found">,
    Statistic<"pathGuards", "path-guards",
              "The guards it put into path conditions, each once however many sites' paths share it">,
    Statistic<"pathSteps", "path-steps",
              "The guards it looked at to build the paths and to index them for the proofs: the work of the paths">,
    Statistic<"pathReads", "path-reads",
              "The guards read by the proofs that try every guard of a site's path: its assumptions, its witness search">,
    Statistic<"guardTableSteps", "guard-table-steps",
              "The shared paths it looked at to list each guard once in the report: the work of the guards table">,
    Statistic<"mathSteps", "math-steps", "The steps marble_math's meter counted: witness points tried, decisions">,
  ];
  let dependentDialects = ["::marble::MarbleDialect"];
}

#endif // MARBLE_TRANSFORMS_PASSES_TD
