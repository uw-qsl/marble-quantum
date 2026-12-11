#pragma once

#include "Rules/RuleList.h"
#include "new_rules/01_or_split/OrSplit.h"
#include "new_rules/02_shift_interval/ShiftInterval.h"

namespace marble::saturate::exploration {
using TutorialRules = RuleList<OrSplit, ShiftInterval>;
} // namespace marble::saturate::exploration
