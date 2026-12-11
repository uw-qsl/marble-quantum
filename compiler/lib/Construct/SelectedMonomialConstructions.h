#pragma once

#include "Construct/AnchoredWindowConstruction.h"
#include "Construct/AnchoredWordsConstruction.h"
#include "Construct/ConstructionAdapter.h"
#include "Construct/DiagonalizationConstruction.h"
#include "Construct/StarsConstruction.h"

namespace marble::construct {

using SelectedMonomialConstructions =
    marble::declaration::ConstructionList<marble::declaration::Stars, marble::declaration::Diagonalization>;
// The anchored family's two circuits, offered after the list's in this order: they are printed under the family's
// one name, and a list's names are distinct.
using SelectedWordsConstructions = marble::declaration::ConstructionList<marble::declaration::AnchoredWords>;
using SelectedWindowConstructions = marble::declaration::ConstructionList<marble::declaration::AnchoredWindow>;

} // namespace marble::construct
