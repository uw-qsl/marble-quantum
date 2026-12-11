// A diagonal on few codes: a decision tree computes each code's indicator, and codes of one value share a class, so
// each distinct value costs one rotation.

#include "Construct/SparseDiagonal.h"

#include <algorithm>
#include <map>

#include "Construct/SparseCounts.h"
#include "marble/Circuit/Gadgets.h"

namespace marble::construct {

using math::Truth;
using math::XId;
using Node = SparseDiagonal::Node;

namespace {

// The decision tree over the codes, most significant bit first. At a node, a bit that every code below it agrees on
// narrows it by one AND (the first level by the literal alone); otherwise the next bit splits the codes, the 0 side by
// one AND and the 1 side by the XOR of the node and that AND (its parent's codes less the 0 side's). Folded, the root
// is the controls in force (Node::enable), and each of its children is an AND of it, never an XOR, as it is no qubit.
class Tree {
public:
  Tree(SparseDiagonal &d, const std::vector<std::uint64_t> &codes) : d_(d), codes_(codes), leaves_(codes.size()) {}

  std::vector<Node> leaves(unsigned width, bool folded) {
    std::vector<std::size_t> all(codes_.size());
    for (std::size_t k = 0; k < all.size(); ++k) {
      all[k] = k;
    }
    std::vector<unsigned> bits;
    for (unsigned bit = width; bit-- > 0;) {
      bits.push_back(bit);
    }
    build(folded ? std::optional(Node{.enable = true}) : std::nullopt, all, bits);
    return leaves_;
  }

private:
  Node set(bool xorOf, Node a, Node b) {
    d_.steps.push_back(SparseDiagonal::Step{.xorOf = xorOf, .a = a, .b = b});
    return Node{.literal = false, .bit = 0, .value = false, .step = d_.steps.size() - 1};
  }
  [[nodiscard]] bool bitOf(std::size_t k, unsigned bit) const { return ((codes_[k] >> bit) & 1U) != 0; }

  // `node` nullopt: the root, every code.
  // NOLINTNEXTLINE(misc-no-recursion): one level per bit of a std::uint64_t code, each level one bit fewer: at most 64
  void build(std::optional<Node> node, const std::vector<std::size_t> &codes, std::vector<unsigned> bits) {
    if (bits.empty()) { // one code (they are distinct): its leaf
      leaves_[codes.front()] = *node;
      return;
    }
    for (std::size_t k = 0; k < bits.size(); ++k) {
      const bool value = bitOf(codes.front(), bits[k]);
      if (std::ranges::all_of(codes, [&](std::size_t c) { return bitOf(c, bits[k]) == value; })) {
        const Node literal{.literal = true, .bit = bits[k], .value = value, .step = 0};
        bits.erase(bits.begin() + static_cast<std::ptrdiff_t>(k));
        build(node ? set(false, *node, literal) : literal, codes, std::move(bits));
        return;
      }
    }
    const unsigned bit = bits.front();
    bits.erase(bits.begin());
    std::vector<std::size_t> zero;
    std::vector<std::size_t> one;
    for (const std::size_t c : codes) {
      (bitOf(c, bit) ? one : zero).push_back(c);
    }
    const Node low{.literal = true, .bit = bit, .value = false, .step = 0};
    const Node high{.literal = true, .bit = bit, .value = true, .step = 0};
    const Node first = node ? set(false, *node, low) : low;
    const Node second = !node ? high : node->enable ? set(false, *node, high) : set(true, *node, first);
    build(first, zero, bits);
    build(second, one, bits);
  }

  SparseDiagonal &d_;
  const std::vector<std::uint64_t> &codes_;
  std::vector<Node> leaves_;
};

// Groups the leaves into d's classes, one per value where equality is decided; a value not decided equal to another's
// gets its own class, which is correct either way at the cost of one more rotation. false where |v| = A is not
// decided. A value's class is found by its form and a rational's by its number, and only values that are neither are
// compared with one another, so K distinct rationals cost no K² decisions.
bool classify(math::ExactExprs &x, SparseDiagonal &d, const std::vector<Node> &leaves, const std::vector<XId> &values,
              XId bound, bool complex) {
  std::map<std::uint32_t, std::size_t> byForm;     // a value's node, its class
  std::map<math::Rational, std::size_t> byNumber;  // a rational value, its class
  std::vector<std::pair<XId, std::size_t>> others; // the classes of values that are no rational
  for (std::size_t k = 0; k < values.size(); ++k) {
    const XId v = values[k];
    const std::optional<math::Rational> number = x.rational(v);
    std::optional<std::size_t> found;
    if (const auto f = byForm.find(v.value); f != byForm.end()) {
      found = f->second;
    } else if (const auto n = number ? byNumber.find(*number) : byNumber.end(); n != byNumber.end()) {
      found = n->second;
    } else if (!number) {
      const auto o = std::ranges::find_if(others, [&](const auto &c) { return x.equals(v, c.first) == Truth::yes; });
      found = o != others.end() ? std::optional(o->second) : std::nullopt;
    }
    if (found.has_value()) {
      d.classes[*found].leaves.push_back(leaves[k]);
      byForm.emplace(v.value, *found);
      continue;
    }
    const std::size_t index = d.classes.size();
    byForm.emplace(v.value, index);
    if (number) {
      byNumber.emplace(*number, index);
    } else {
      others.emplace_back(v, index);
    }
    const bool real = !complex || x.is_real(v) == Truth::yes;
    const XId magnitude = real ? v : x.abs(v);
    const Truth full = x.equals(magnitude, bound);
    if (full == Truth::unknown) {
      return false;
    }
    SparseDiagonal::Class c{.leaves = {leaves[k]}, .angle = std::nullopt, .phase = std::nullopt};
    if (full == Truth::no) { // Ry(2·arccos(a) − π)|1⟩ = a|0⟩ + …, a = v/A (|v|/A where complex)
      c.angle = x.sub(x.mul(x.number(math::Rational(2)), x.acos(x.quotient(magnitude, bound))), x.pi());
    }
    if (!real) {
      c.phase = x.arg(v);
    }
    d.classes.push_back(std::move(c));
  }
  return true;
}

// The tree over `in` and the classes of its values; none where classify() decides none.
std::optional<SparseDiagonal> treeOf(math::ExactExprs &x, const TreeInput &in, XId bound, bool complex, bool folded) {
  SparseDiagonal d{
      .width = 0, .adders = in.adders, .features = in.features, .folded = folded, .steps = {}, .classes = {}};
  std::vector<std::uint64_t> codes;
  std::vector<XId> vs;
  for (const auto &[code, v] : in.values) {
    codes.push_back(code);
    vs.push_back(v);
  }
  if (!classify(x, d, Tree(d, codes).leaves(in.width, folded), vs, bound, complex)) {
    return std::nullopt;
  }
  return d;
}

// The ANDs written under no control: the adders' and the tree's, except the folded ones.
std::size_t andsOf(const SparseDiagonal &d) {
  return d.adders.size() + static_cast<std::size_t>(std::ranges::count_if(d.steps, [](const SparseDiagonal::Step &s) {
           return !s.xorOf && !SparseDiagonal::folds(s);
         }));
}

// The gates that take the controls in force where the root is not folded: each class's rotation, and its phase.
std::size_t classGates(const SparseDiagonal &d) {
  std::size_t out = 0;
  for (const SparseDiagonal::Class &c : d.classes) {
    out += c.phase ? 2 : 1;
  }
  return out;
}

} // namespace

std::vector<SparseDiagonal> sparseDiagonal(math::ExactExprs &x, const std::vector<math::Integer> &extents,
                                           const std::vector<std::pair<std::uint64_t, XId>> &values, XId bound,
                                           bool complex, std::uint64_t nodes) {
  unsigned width = 0;
  for (const math::Integer &m : extents) {
    width += static_cast<unsigned>(math::register_width(m)); // each stored code fits in 64 bits
  }
  if (width == 0 || values.empty()) {
    return {}; // one code: the loader's single rotation
  }
  // each input's tree, folded where the root's children (one or two) are fewer than the classes' gates
  const auto formOf = [&](const TreeInput &in) -> std::optional<SparseDiagonal> {
    std::optional<SparseDiagonal> d = treeOf(x, in, bound, complex, false);
    if (!d) {
      return std::nullopt;
    }
    std::optional<SparseDiagonal> folded = treeOf(x, in, bound, complex, true);
    if (folded &&
        static_cast<std::size_t>(std::ranges::count_if(folded->steps, SparseDiagonal::folds)) < classGates(*folded)) {
      d = std::move(folded);
    }
    d->width = width;
    return d;
  };
  std::vector<SparseDiagonal> out;
  std::optional<SparseDiagonal> direct =
      formOf(TreeInput{.adders = {}, .features = {}, .width = width, .values = values});
  if (!direct) {
    return {};
  }
  if (const std::optional<TreeInput> counts = countedInput(x, extents, values, nodes)) {
    std::optional<SparseDiagonal> c = formOf(*counts);
    if (c && andsOf(*c) < andsOf(*direct)) {
      out.push_back(*std::move(c));
    }
  }
  out.push_back(*std::move(direct));
  return out;
}

select::Inventory sparseDiagonalLemma(math::ExactExprs &x, const SparseDiagonal &d) {
  const auto n = [&](std::size_t v) { return x.number(math::Rational(static_cast<std::int64_t>(v))); };
  using select::GateGroup;
  using select::GateKind;
  // r's X, under the controls in force, before anything of the tree is live; then the tree
  select::Inventory first{.groups = {GateGroup{.kind = GateKind::x, .count = n(1)}}, // r's amplitude 0
                          .width = n(0),
                          .ancillas = n(0),
                          .temporaries = n(0)};
  select::Inventory inventory{.width = n(0), .ancillas = n(0), .temporaries = n(0)};
  const std::size_t ands = andsOf(d); // the adders' and the tree's
  const auto folds = static_cast<std::size_t>(std::ranges::count_if(d.steps, SparseDiagonal::folds));
  const auto xors = static_cast<std::size_t>(std::ranges::count_if(d.steps, [](const auto &s) { return s.xorOf; }));
  const auto inPlaces =
      static_cast<std::size_t>(std::ranges::count_if(d.steps, [&](const auto &s) { return d.inPlace(s); }));
  std::size_t cnots = 4 * (xors - inPlaces) + 2 * inPlaces; // a sibling's CNOTs (two, or one in place), and to undo
  for (const SparseDiagonal::Adder &a : d.adders) {
    cnots += a.full ? 10 : 2; // five for a full adder, one for a half, and as many to uncompute
  }
  // the carries, the tree's (the folded ones live by their groups, the XORs in place none)
  std::size_t held = d.adders.size() + d.steps.size() - folds - inPlaces;
  for (const SparseDiagonal::Class &c : d.classes) {
    if (c.leaves.size() > 1) {
      cnots += 2 * c.leaves.size();
      ++held;
    }
  }
  if (ands > 0) {
    inventory.groups.push_back(GateGroup{.kind = GateKind::andGate, .count = n(ands), .cancels = true});
  }
  if (folds > 0) {
    inventory.groups.push_back(GateGroup{.kind = GateKind::andGate, .count = n(1), .fold = select::Fold::conjunction});
    inventory.groups.push_back(GateGroup{.kind = GateKind::andGate, .count = n(folds), .fold = select::Fold::child});
  }
  if (cnots > 0) {
    inventory.groups.push_back(GateGroup{.kind = GateKind::x, .controls = 1, .count = n(cnots), .cancels = true});
  }
  for (const SparseDiagonal::Class &c : d.classes) { // under the controls in force, or (folded) the root's
    inventory.groups.push_back(GateGroup{.kind = c.angle ? GateKind::ry : GateKind::x,
                                         .controls = 1,
                                         .angle = c.angle,
                                         .count = n(1),
                                         .cancels = d.folded});
    if (c.phase) {
      inventory.groups.push_back(
          GateGroup{.kind = GateKind::gphase, .controls = 1, .angle = c.phase, .count = n(1), .cancels = d.folded});
    }
  }
  inventory.temporaries = n(held);
  return select::phased(x, {std::move(first), std::move(inventory)}, {}, n(0), n(0));
}

} // namespace marble::construct
