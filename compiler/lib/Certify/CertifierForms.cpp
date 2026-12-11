// The σ₁ certificate's witness forms (Certifier.h): yᴴMx for a pair of witnesses, folded over one
// e-node of each class that sums in closed form, else x pushed through the class's matrix, and memoized by (class,
// left, right).

#include "Certify/Certifier.h"
#include "Certify/WitnessForm.h"

namespace marble::certify {

using math::PolyId;
using math::XId;

std::optional<std::vector<PolyId>> Certifier::extentsOf(saturate::ClassId c) {
  return extents_.get(selector_.canonical(c), [&]() -> std::optional<std::vector<PolyId>> {
    const saturate::EGraph &graph = selector_.graph();
    normalize::Queries &queries = selector_.queries();
    for (const saturate::NodeId n : graph.nodes(c)) { // every node of a class has its shapes: the first's
      const normalize::Term &term = queries.terms().at(graph.node(n).term);
      std::optional<std::vector<PolyId>> rows = queries.extents(term.type.getRows());
      std::optional<std::vector<PolyId>> cols = queries.extents(term.type.getCols());
      if (rows && cols && *rows == *cols && !rows->empty()) {
        return rows; // a matrix on equal ranges: x serves both sides
      }
      return std::nullopt;
    }
    return std::nullopt;
  });
}

std::optional<Form> Certifier::form(saturate::ClassId c, const Witness &left, const Witness &right) {
  return Traversal<std::optional<Form>>::run(visit(&Certifier::formStep, this, c, left, right));
}

Traversal<std::optional<Form>> Certifier::formStep(saturate::ClassId c, const Witness &left, const Witness &right) {
  // a cycle through c (the same form asked while it is made) gives none
  auto asked = std::pair(selector_.canonical(c), key(left) + "|" + key(right));
  if (std::optional<std::optional<Form>> known = forms_.known(asked)) {
    co_return *std::move(known);
  }
  auto making = forms_.making(std::move(asked));
  std::optional<Form> made = co_await visit(&Certifier::makeFormStep, this, c, left, right);
  making.keep(made, made.has_value()); // a failure kept where it read no form still being made (as a push's)
  co_return made;
}

Traversal<std::optional<Form>> Certifier::makeFormStep(saturate::ClassId c, const Witness &left, const Witness &right) {
  const saturate::EGraph &graph = selector_.graph();
  const normalize::Queries &queries = selector_.queries();
  std::optional<Form> out;
  // a member a push reaches and no closed form does: a product, or a comprehension whose entries read only with its
  // small components given values (a table at such an index); one whose entries read whole is summed, or declined
  bool pushed = false;
  for (const saturate::NodeId n : graph.nodesOnePerKey(c)) { // a form reads a node's operands by their classes alone
    const saturate::ENode &e = graph.node(n);
    const normalize::Term &term = queries.terms().at(e.term);
    pushed = pushed || e.kind == normalize::Kind::matmul;
    if (e.kind == normalize::Kind::comp) {
      const std::optional<Entries> entries = entriesFor(n, {});
      pushed = pushed || !entries;
      const std::optional<XId> numerator = entries ? bilinear(x_, failures_, *entries, left, right) : std::nullopt;
      if (numerator) {
        out = Form{.numerator = *numerator, .from = entries->from};
      }
    } else if (e.kind == normalize::Kind::scale) {
      const std::optional<Form> body = co_await visit(&Certifier::formStep, this, e.children.front(), left, right);
      if (body) {
        out = Form{.numerator = x_.mul(x_.scalar(term.formula), body->numerator), .from = body->from};
      }
    } else if (e.kind == normalize::Kind::add || e.kind == normalize::Kind::kron) {
      // a sum: each summand on the same vectors; a ⊗: each factor on its components' profiles, the values multiplied
      const bool sum = e.kind == normalize::Kind::add;
      std::vector<XId> parts;
      Thresholds from;
      std::size_t at = 0;
      for (const saturate::ClassId k : e.children) {
        std::optional<Form> part;
        if (sum) {
          part = co_await visit(&Certifier::formStep, this, k, left, right);
        } else if (const std::optional<std::vector<PolyId>> shape = extentsOf(k);
                   shape && at + shape->size() <= left.size()) {
          const auto slice = [&](const Witness &w) {
            return Witness(w.begin() + static_cast<std::ptrdiff_t>(at),
                           w.begin() + static_cast<std::ptrdiff_t>(at + shape->size()));
          };
          part = co_await visit(&Certifier::formStep, this, k, slice(left), slice(right));
          at += shape->size();
        }
        if (!part) {
          parts.clear();
          break;
        }
        parts.push_back(part->numerator);
        from = laterOf(std::move(from), part->from);
      }
      if (!parts.empty() && (sum || at == left.size())) {
        out = Form{.numerator = sum ? x_.add(parts) : x_.mul(parts), .from = std::move(from)};
      }
    }
    if (out) {
      break; // any member denotes the class's matrix: one that sums in closed form gives the value
    }
  }
  if (!out && pushed) { // no member in closed form: x pushed through the class's matrix
    out = throughPush(c, left, right);
  }
  co_return out;
}

} // namespace marble::certify
