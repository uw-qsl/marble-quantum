// Reading a class as a circulant (ClassSymbol.h) by walking its nodes, memoized per class.

#include "Saturate/ClassSymbol.h"

#include <algorithm>

#include "Saturate/Stencil.h"
#include "marble/math/BudgetCuts.h"

namespace marble::saturate {

using math::XId;

namespace {

// The later of two sizes from which, by parameter (the certificate's laterOf).
std::map<std::string, math::Integer> later(std::map<std::string, math::Integer> from,
                                           const std::map<std::string, math::Integer> &other) {
  for (const auto &[name, least] : other) {
    auto [at, made] = from.try_emplace(name, least);
    if (!made && at->second < least) {
      at->second = least;
    }
  }
  return from;
}

} // namespace

std::optional<ClassSymbol> ClassSymbols::of(ClassId c) {
  return Traversal<std::optional<ClassSymbol>>::run(visit(&ClassSymbols::ofStep, this, c));
}

Traversal<std::optional<ClassSymbol>> ClassSymbols::ofStep(ClassId c) {
  const std::uint32_t key = graph_.find(c).value;
  if (const auto found = symbols_.find(key); found != symbols_.end()) {
    co_return found->second;
  }
  if (std::ranges::contains(reading_, key)) {
    co_return std::nullopt; // a cycle through c
  }
  reading_.push_back(key);
  const math::BudgetCuts cuts(x_.context()); // a symbol read under a budget's cut is read again with room
  const EGraph &graph = graph_;
  normalize::Queries &queries = queries_;
  const std::uint64_t cap = x_.context().budget().stencil_polynomial_terms;
  std::optional<ClassSymbol> out;
  for (const NodeId n : graph.nodes(c)) {
    const ENode &e = graph.node(n);
    const normalize::Term &term = queries.terms().at(e.term);
    if (e.kind == normalize::Kind::comp) {
      mlir::FailureOr<std::optional<std::map<math::Integer, math::Rational>>> stencil =
          readStencil(queries, term, e.scope);
      std::optional<std::vector<math::PolyId>> extents = queries.extents(term.type.getRows());
      if (mlir::failed(stencil) || !stencil->has_value() || !extents || extents->size() != 1) {
        continue;
      }
      ClassSymbol sym{.moduli = *extents, .terms = {}, .from = {}};
      for (const auto &[delta, coefficient] : **stencil) {
        sym.terms.emplace(std::vector<math::Integer>{delta}, x_.number(coefficient));
      }
      out = std::move(sym);
    } else if (e.kind == normalize::Kind::kron || e.kind == normalize::Kind::add) {
      std::vector<ClassSymbol> parts;
      for (const ClassId k : e.children) {
        std::optional<ClassSymbol> part = co_await visit(&ClassSymbols::ofStep, this, k);
        if (!part) {
          break;
        }
        parts.push_back(*std::move(part));
      }
      if (parts.size() != e.children.size() || parts.empty()) {
        continue;
      }
      ClassSymbol sym = parts.front();
      bool same = true;
      for (std::size_t i = 1; i < parts.size() && same; ++i) {
        const ClassSymbol &q = parts[i];
        sym.from = later(std::move(sym.from), q.from); // the parts' thresholds
        if (e.kind == normalize::Kind::add) {          // the same moduli: the symbols add
          same = q.moduli == sym.moduli;
          for (const auto &[d, c2] : q.terms) {
            auto [at, made] = sym.terms.try_emplace(d, c2);
            if (!made) {
              at->second = x_.add(at->second, c2);
            }
          }
          continue;
        }
        if (sym.terms.size() * q.terms.size() > cap) {
          same = false; // more terms than a value's nodes: no symbol by this node
          break;
        }
        ClassSymbol product{.moduli = sym.moduli,
                            .terms = {},
                            .from = sym.from}; // ⊗: the components side by side, the symbols multiply
        product.moduli.insert(product.moduli.end(), q.moduli.begin(), q.moduli.end());
        for (const auto &[left, cl] : sym.terms) {
          for (const auto &[right, cr] : q.terms) {
            std::vector<math::Integer> d = left;
            d.insert(d.end(), right.begin(), right.end());
            product.terms.emplace(std::move(d), x_.mul(cl, cr));
          }
        }
        sym = std::move(product);
      }
      if (same) {
        out = std::move(sym);
      }
    } else if (e.kind == normalize::Kind::scale) {
      std::optional<ClassSymbol> body = co_await visit(&ClassSymbols::ofStep, this, e.children.front());
      if (!body) {
        continue;
      }
      // a coefficient scaled level after level is one power of the factor, its exponent a bit longer each time: a
      // product that wrote its digits out would write a number as long as the chain is deep at every level
      const XId factor = x_.scalar(term.formula);
      for (auto &[d, c2] : body->terms) {
        c2 = x_.mul_open(factor, c2);
      }
      out = std::move(body);
    }
    if (out) {
      break;
    }
  }
  reading_.pop_back();
  if (cuts.seen()) {
    co_return out;
  }
  co_return symbols_.emplace(key, std::move(out)).first->second;
}

} // namespace marble::saturate
