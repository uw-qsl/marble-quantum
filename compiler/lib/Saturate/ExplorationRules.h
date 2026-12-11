#pragma once

#include "Normalize/Rules/BitwiseBrackets.h"
#include "Normalize/Rules/DiagonalFactors.h"
#include "Normalize/Rules/ImageExtraction.h"
#include "Normalize/Rules/KroneckerSplit.h"
#include "Normalize/Rules/ScaleExtraction.h"
#include "Normalize/Rules/ScaleSplit.h"
#include "Normalize/Rules/SideCut.h"
#include "Rules/RuleList.h"
#include "Saturate/Rules/BracketComplement.h"
#include "Saturate/Rules/BracketSigns.h"
#include "Saturate/Rules/CommonScale.h"
#include "Saturate/Rules/EarlySplit.h"
#include "Saturate/Rules/FamilyWeights.h"
#include "Saturate/Rules/LikeTerms.h"
#include "Saturate/Rules/Merging.h"
#include "Saturate/Rules/Offsets.h"
#include "Saturate/Rules/OrderSplit.h"
#include "Saturate/Rules/PhaseExtraction.h"
#include "Saturate/Rules/Windows.h"

namespace marble::saturate {

// Read guarded reciprocals through their difference, once per equivalent support in each class.
template <class Rule, class PublishedCase> struct WithGuardedQuotients {};

// A declaration can require a reading to be available from the start of exploration.
template <class Rule, void (normalize::Queries::*Prepare)()> struct WithReading {};

// Priority determines which forms are reached first, and affects the forms found only at the node limit.
using ComprehensionExplorationRules =
    RuleList<normalize::SideCut, normalize::BitwiseBrackets, normalize::ScaleExtraction, normalize::DiagonalFactors,
             normalize::ScaleSplit, normalize::KroneckerSplitByAxes, normalize::ImageExtraction>;

// Tried after the others: the part of an exponential's exponent that is a turn, taken out as a phase.
using LateExplorationRules = RuleList<exploration::PhaseExtraction>;

using ExplorationRules =
    RuleList<exploration::BracketComplement,
             WithReading<exploration::BracketSigns, &normalize::Queries::enableComparisonSigns>, exploration::Windows,
             exploration::EarlySplit, ComprehensionExplorationRules, exploration::OrderSplit,
             WithGuardedQuotients<exploration::Offsets, exploration::OffsetsOfACirculant>, exploration::Merging,
             exploration::CommonScale, exploration::LikeTerms, exploration::FamilyWeights, LateExplorationRules>;

} // namespace marble::saturate
