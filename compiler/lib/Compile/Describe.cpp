// A realization's text for the report (Frontier.h's describe): the tree as written; when sharing keeps it smaller, or
// the tree is past the text budget, each part that two parents reach is labelled once and referred to after, so the
// text grows like the graph.

#include <algorithm>
#include <format>
#include <map>
#include <set>

#include "Compile/Frontier.h"
#include "Construct/Coupled.h"
#include "Construct/Prepare.h"
#include "marble/math/CompactScalar.h"
#include "marble/math/TraversalFrame.h"

namespace marble::compile {
namespace {

using select::Op;
using select::Realization;
using select::RealizationRef;

// The walkers below run on the shared frames: a product's realization nests one level per factor.
using PartFrame = TraversalFrame<const Realization *, std::monostate>;

// The realization's nodes as a tree, a part that k parents reach counted k times: a count (math::SaturatingCount), as
// a graph of n nodes makes a tree of up to 2^n.
math::SaturatingCount treeSize(const Realization &p, std::map<const Realization *, math::SaturatingCount> &memo) {
  using Frame = TraversalFrame<const Realization *, math::SaturatingCount>;
  return Frame::run(&p, [&](const Realization *node) -> Frame {
    if (const auto found = memo.find(node); found != memo.end()) {
      co_return found->second;
    }
    math::SaturatingCount out(1);
    for (const RealizationRef &part : node->parts) {
      out = out + co_await part.get();
    }
    memo.emplace(node, out);
    co_return out;
  });
}

// The parts that two or more parents reach (a part twice in one parent counts twice), leaves aside.
void sharedParts(const Realization &p, std::map<const Realization *, unsigned> &reached,
                 std::set<const Realization *> &shared) {
  (void)PartFrame::run(&p, [&](const Realization *node) -> PartFrame {
    for (const RealizationRef &part : node->parts) {
      if (++reached[part.get()] == 1) {
        co_await part.get();
      } else if (part->op != Op::leaf) {
        shared.insert(part.get());
      }
    }
    co_return std::monostate{};
  });
}

// The text, appended to `out`, a shared part labelled #k=… where it is first written and #k where it is used again
// (none where `shared` is empty: the tree as it is). Each part is written in place, so the text costs its own length.
void write(const Realization &p, math::ExactExprs &x, const std::set<const Realization *> &shared,
           std::map<const Realization *, std::size_t> &labels, std::string &out, bool forOrder) {
  (void)PartFrame::run(&p, [&](const Realization *node) -> PartFrame {
    const Realization &q = *node;
    if (forOrder && q.scalePhaseFollowsBody) {
      co_await q.parts.front().get();
      co_return std::monostate{};
    }
    std::string label;
    if (shared.contains(&q)) {
      if (const auto found = labels.find(&q); found != labels.end()) {
        out += std::format("#{}", found->second);
        co_return std::monostate{};
      }
      label = std::format("#{}=", labels.emplace(&q, labels.size() + 1).first->second);
    }
    switch (q.op) {
    case Op::leaf:
      out += std::format("{}⟨{}⟩", q.leaf->construction->name(), q.leaf->detail);
      break;
    case Op::matmul:
    case Op::kron:
    case Op::add: {
      const std::string_view between = q.op == Op::matmul ? " @ " : q.op == Op::kron ? " ⊗ " : " + ";
      out += label + "(";
      for (std::size_t k = 0; k < q.parts.size(); ++k) {
        out += k == 0 ? "" : between;
        co_await q.parts[k].get();
      }
      out += ')';
      break;
    }
    case Op::sum:
      out +=
          std::format("{}Σ{} {}. ", label, q.prepare ? (q.prepare->ratio ? "⟨geometric⟩" : "⟨interval⟩") : "", q.var);
      co_await q.parts[0].get();
      break;
    case Op::dsum:
      out += std::format("{}⊕ {}. ", label, q.var);
      co_await q.parts[0].get();
      break;
    case Op::scale:
      out += std::format("{}{} · ", label, x.text(math::factored_scalar(x, q.factor)));
      co_await q.parts[0].get();
      break;
    case Op::blocks:
      if (q.blocks.shared) { // each part where the steps run it, with the codes' blocks (r, s) it serves
        out += std::format("{}blocks⟨Schur, A = {}, shared⟩(", label, x.decimal(q.blocks.alpha, kAlphaDigits));
        const std::vector<select::PartUse> uses = select::partUses(q.blocks.steps);
        for (std::size_t k = 0; k < uses.size(); ++k) {
          // a part a layout brought to the lowest units is the piece the codes share, another a residual
          out += std::format("{}{}: ", k == 0 ? "" : ", ", uses[k].step->lowest ? "piece" : "residual");
          co_await q.parts[uses[k].step->part].get();
          out += " serves";
          for (const unsigned code : uses[k].codes) {
            out += std::format(" ({}, {})", q.blocks.rows[code], q.blocks.cols[code]);
          }
        }
      } else {
        out += std::format("{}blocks⟨Schur, A = {}{}⟩(", label, x.decimal(q.blocks.alpha, kAlphaDigits),
                           q.blocks.low ? ", low" : "");
        for (std::size_t k = 0; k < q.parts.size(); ++k) {
          out += std::format("{}({}, {}): ", k == 0 ? "" : ", ", q.blocks.rows[k], q.blocks.cols[k]);
          co_await q.parts[k].get();
        }
      }
      out += ')';
      break;
    case Op::coupled:
      out += std::format("{}coupled⟨{} × {}, {}⟩(", label, q.coupling->out, q.coupling->in,
                         q.coupling->core.bound ? "A ≥ σ₁" : "σ₁");
      co_await q.parts[0].get();
      out += ')';
      break;
    }
    co_return std::monostate{};
  });
}

// A node's name in the compile trace's glossary (frontend/marble_quantum/trace.py): its construction's, or its
// combinator's symbol as written() writes it.
std::string_view partName(const Realization &p) {
  switch (p.op) {
  case Op::leaf:
    return p.leaf->construction->name();
  case Op::matmul:
    return "@";
  case Op::kron:
    return "⊗";
  case Op::add:
    return "+";
  case Op::sum:
    return "Σ";
  case Op::dsum:
    return "⊕";
  case Op::scale:
    return "·";
  case Op::blocks:
    return "blocks";
  case Op::coupled:
    return "coupled";
  }
  return "";
}

void collectParts(const Realization &p, std::set<const Realization *> &seen, std::vector<std::string> &out) {
  (void)PartFrame::run(&p, [&](const Realization *node) -> PartFrame {
    if (!seen.insert(node).second) {
      co_return std::monostate{};
    }
    if (const std::string_view name = partName(*node); std::ranges::find(out, name) == out.end()) {
      out.emplace_back(name);
    }
    for (const RealizationRef &part : node->parts) {
      co_await part.get();
    }
    co_return std::monostate{};
  });
}

} // namespace

std::vector<std::string> partsOf(const Realization &p) {
  std::set<const Realization *> seen;
  std::vector<std::string> out;
  collectParts(p, seen, out);
  return out;
}

static std::string description(const Realization &p, math::ExactExprs &x, bool forOrder) {
  std::map<const Realization *, math::SaturatingCount> sizes;
  std::set<const Realization *> shared;
  const auto tree = treeSize(p, sizes);
  // A graph spelling needs one definition per node and at most one reference per edge.
  std::size_t graph = sizes.size();
  for (const auto &[node, size] : sizes) {
    graph += node->parts.size();
  }
  if (tree.exceeds(graph) || tree.exceeds(x.context().budget().text_size)) {
    std::map<const Realization *, unsigned> reached;
    sharedParts(p, reached, shared);
  }
  std::map<const Realization *, std::size_t> labels;
  std::string out;
  write(p, x, shared, labels, out, forOrder);
  return out;
}

std::string describe(const Realization &p, math::ExactExprs &x) { return description(p, x, false); }

std::string describeForOrder(const Realization &p, math::ExactExprs &x) { return description(p, x, true); }

} // namespace marble::compile
