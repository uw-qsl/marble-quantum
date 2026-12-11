#include "Compile/AdditionalDeclarations.h"
#include "Construct/ConstructionAdapter.h"
#include "Saturate/ExplorationDeclaration.h"
#include "Saturate/Rules/BracketComplement.h"

#include <iterator>

#include <gtest/gtest.h>

#include "PlantedRuleFaults.h"
#include "new_constructions/01_shifted_xor/ShiftedXor.h"
#include "new_constructions/02_reflection/Reflection.h"

llvm::ArrayRef<const marble::construct::Construction *> marble::construct::additionalConstructions() {
  static const auto constructions = declaration::constructionsFor(
      marble::declaration::ConstructionList<marble::declaration::ShiftedXor, marble::declaration::Reflection>{});
  return constructions;
}

void marble::saturate::exploration::registerAdditionalExplorationRules(llvm::SmallVectorImpl<ScheduledRule> &rules) {
  const auto position =
      llvm::find_if(rules, [](const ScheduledRule &rule) { return rule.name == BracketComplement::name; });
  ASSERT_NE(position, rules.end());
  const auto tutorials = withTestRules([]<class... Declarations>(RuleList<Declarations...>) {
    return llvm::SmallVector<ScheduledRule>{scheduleDeclaration<Declarations>()...};
  });
  rules.insert(std::next(position), tutorials.begin(), tutorials.end());
}
