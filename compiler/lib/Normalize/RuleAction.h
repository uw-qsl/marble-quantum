#pragma once

// A rule application as an MLIR action. The driver runs each application of the strategy through the context's action
// handler, tagged by its rule's name, so that --log-actions-to lists a program's applications in order,
// --mlir-debug-counter skips or counts the applications of one rule ("scale extraction-skip=1"), and an action
// breakpoint stops at one. An application the handler does not run counts as one the rule did not make, and the
// strategy goes on to the next rule. The -debug-only trace works independently of this.

#include <string>

#include "mlir/IR/Action.h"

#include "Rule.h"
#include "Terms.h"

namespace marble::normalize {

class RuleApplication : public mlir::tracing::Action {
public:
  RuleApplication(llvm::ArrayRef<mlir::IRUnit> units, const Rule &rule, TermId at)
      : Action(mlir::TypeID::get<RuleApplication>(), units), rule_(rule), at_(at) {}

  [[nodiscard]] llvm::StringRef getTag() const override { return {rule_.name.data(), rule_.name.size()}; }
  void print(llvm::raw_ostream &os) const override { os << "the rule `" << rule_.name << "` at t" << at_.value; }
  static bool classof(const mlir::tracing::Action *action) {
    return action->getActionID() == mlir::TypeID::get<RuleApplication>();
  }

private:
  const Rule &rule_;
  TermId at_;
};

} // namespace marble::normalize

MLIR_DECLARE_EXPLICIT_TYPE_ID(marble::normalize::RuleApplication)
