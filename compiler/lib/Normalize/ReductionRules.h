#pragma once

#include "Normalize/Declarations/RuleOrder.h"
#include "Normalize/Rules/ConstantExtraction.h"
#include "Normalize/Rules/Distribution.h"
#include "Normalize/Rules/EntrySum.h"
#include "Normalize/Rules/ExponentialSplit.h"
#include "Normalize/Rules/IdentityRemoval.h"
#include "Normalize/Rules/IndexMapExtraction.h"
#include "Normalize/Rules/InnerSumProduct.h"
#include "Normalize/Rules/Interchange.h"
#include "Normalize/Rules/KroneckerSplit.h"
#include "Normalize/Rules/MatrixDistribution.h"
#include "Normalize/Rules/PinnedSumCollapse.h"
#include "Normalize/Rules/ScaleExtraction.h"
#include "Normalize/Rules/ScaleFloating.h"
#include "Normalize/Rules/SelectorPushing.h"
#include "Normalize/Rules/SumLifting.h"
#include "Normalize/Rules/SumNarrowing.h"
#include "Normalize/Rules/SumSinking.h"
#include "Rules/RuleList.h"

namespace marble::normalize {

using FormulaSumReductionRules = RuleList<PinnedSumCollapse, InnerSumProduct, SumLifting>;
using EntrySumReductionRules = RuleList<EntrySum, Distribution>;
using ExponentialReductionRules = RuleList<ExponentialSplit>;
using ConstantReductionRules = RuleList<ConstantExtraction>;
using ScaleExtractionRules = RuleList<ScaleExtraction>;
using AxisReductionRules = RuleList<KroneckerSplit, IndexMapExtraction>;
using EntryReductionGroups =
    RuleList<FormulaSumReductionRules, RuleList<SumSinking>, EntrySumReductionRules, ExponentialReductionRules,
             ConstantReductionRules, ScaleExtractionRules, AxisReductionRules>;
using EntryReductionRules = decltype(declaration::flattenRuleLists(EntryReductionGroups{}));
using MatrixReductionRules =
    RuleList<MatrixDistribution, SumNarrowing, SelectorPushing, IdentityRemoval, ScaleFloating, Interchange>;
using ReductionRules = RuleList<EntryReductionRules, MatrixReductionRules>;

} // namespace marble::normalize
