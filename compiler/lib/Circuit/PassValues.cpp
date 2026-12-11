// The passes' tracking of each qubit's value as an affine form over GF(2) (PassValues.h).

#include "PassValues.h"

#include <algorithm>
#include <cassert>
#include <iterator>

namespace marble::circuit::passes {

const Form &Values::form(const Qubit &q) const {
  const auto found = forms_.find(keyOf(q));
  assert(found != forms_.end() && "a qubit's form asked before it was seen");
  return found->second;
}

void Values::see(const Gate &g) {
  const auto seen = [&](const Qubit &q) { forms_.try_emplace(keyOf(q), fresh()); };
  for (const Qubit &q : g.targets) {
    seen(q);
  }
  for (const Control &c : g.controls) {
    seen(c.qubit);
  }
}

void Values::renew(const Qubit &q) { forms_[keyOf(q)] = fresh(); }

Form Values::fresh() { return Form{.one = false, .symbols = {symbols_++}}; }

void Values::apply(const Gate &g) {
  if (diagonal(g.kind) || g.targets.empty()) {
    return;
  }
  if (g.kind == Kind::x && g.controls.size() <= 1) { // t ⊕= 1, or t ⊕= c (⊕ 1 under a control on |0⟩)
    Form out = form(g.targets.front());
    out.one = !out.one;
    if (g.controls.size() == 1) {
      const Control &c = g.controls.front();
      const Form &control = form(c.qubit);
      out.one = (out.one != control.one) != c.value;
      std::vector<std::uint64_t> sum;
      std::ranges::set_symmetric_difference(out.symbols, control.symbols, std::back_inserter(sum));
      out.symbols = std::move(sum);
    }
    forms_[keyOf(g.targets.front())] = std::move(out);
    return;
  }
  if (g.kind == Kind::swap && g.controls.empty()) {
    std::swap(forms_[keyOf(g.targets[0])], forms_[keyOf(g.targets[1])]);
    return;
  }
  for (const Qubit &q : g.targets) {
    forms_[keyOf(q)] = fresh();
  }
}

} // namespace marble::circuit::passes
