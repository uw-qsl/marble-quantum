// The names of the conventions and states: the code of a diagnostic, the label of the convention, the state's word.

#include "marble/Transforms/Obligations.h"

namespace marble::obligations {

std::string_view code(Convention convention) {
  switch (convention) {
  case Convention::zeroDenominator:
  case Convention::logZero:
  case Convention::zeroBasePower: // a number power s ^ e: reported with the zero conventions
    return "zero";
  case Convention::divZero:
  case Convention::modZero:
  case Convention::phaseZero:
    return "modulus";
  case Convention::negativeShift:
    return "shift";
  case Convention::bitPosition:
  case Convention::maskPosition:
    return "position";
  case Convention::lookupOutside:
    return "lookup";
  case Convention::negativeParity:
    return "parity";
  case Convention::negativeIndexPower:
    return "power";
  }
  return "zero";
}

std::string_view label(Convention convention) {
  switch (convention) {
  case Convention::zeroDenominator:
    return "s / 0 = 0";
  case Convention::logZero:
    return "log 0 = 0";
  case Convention::zeroBasePower:
    return "a negative power of 0, 1/0 = 0";
  case Convention::divZero:
    return "e div 0 = 0";
  case Convention::modZero:
    return "e mod 0 = e";
  case Convention::phaseZero:
    return "phase(e, 0) = 1";
  case Convention::negativeShift:
    return "a shift by a negative amount reverses";
  case Convention::bitPosition:
    return "a bit position outside the operand";
  case Convention::maskPosition:
    return "a mask position outside the operand";
  case Convention::lookupOutside:
    return "a lookup outside its table is 0";
  case Convention::negativeParity:
    return "parity of |e|";
  case Convention::negativeIndexPower:
    return "an Index power at a negative exponent is 0";
  }
  return "";
}

std::string_view name(State state) {
  switch (state) {
  case State::proved:
    return "proved";
  case State::witnessed:
    return "witnessed";
  case State::undecided:
    return "undecided";
  case State::refused:
    return "refused";
  }
  return "undecided";
}

} // namespace marble::obligations
