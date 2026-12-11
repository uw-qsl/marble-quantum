#pragma once

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"

namespace marble::construct {

class Construction;
llvm::ArrayRef<const Construction *> additionalConstructions();

} // namespace marble::construct

namespace marble::saturate::exploration {

struct ScheduledRule;
void registerAdditionalExplorationRules(llvm::SmallVectorImpl<ScheduledRule> &rules);

} // namespace marble::saturate::exploration
