#include "Compile/AdditionalDeclarations.h"

// The tutorial test executable supplies its own definitions. The compiler ships only the built-in declarations.
llvm::ArrayRef<const marble::construct::Construction *> marble::construct::additionalConstructions() { return {}; }

void marble::saturate::exploration::registerAdditionalExplorationRules(llvm::SmallVectorImpl<ScheduledRule> &) {}
