#include "Terms.h"
#include "marble/Dialect/Marble/MatrixTranspose.h"

#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/Hashing.h"
#include "llvm/ADT/STLExtras.h"

#include "marble/Support/Check.h"
#include "marble/Support/InternalDiagnostic.h"
#include "marble/math/BudgetStops.h"
#include "marble/math/Context.h"
#include "marble/math/Rewrite.h"
#include "marble/math/TraversalFrame.h"

namespace marble::normalize {
namespace {

// A memo's entry, or a set's node: its links and a small key and value, about this many words.
constexpr std::uint64_t kIndicesEntryWords = 10;
// The words a term keeps besides its operands and the nodes it is counted as holding (one and one an operand): its
// record (kind, type, formula, three names, shape), its entry in the index by hash and its origin.
constexpr std::uint64_t kTermRecordWords = 20;

std::uint64_t hashOf(const Term &t) {
  llvm::hash_code h = llvm::hash_combine(static_cast<int>(t.kind), t.type.getAsOpaquePointer(), t.formula.value(),
                                         t.row, t.col, t.var, t.shape.getAsOpaquePointer());
  for (const TermId operand : t.operands) {
    h = llvm::hash_combine(h, operand.value);
  }
  return static_cast<std::uint64_t>(h);
}

bool same(const Term &a, const Term &b) {
  return a.kind == b.kind && a.type == b.type && a.operands == b.operands && a.formula == b.formula && a.row == b.row &&
         a.col == b.col && a.var == b.var && a.shape == b.shape;
}

} // namespace

mlir::LogicalResult Terms::refusal(const math::Error &error) const {
  if (math::implementation_fault(error.code)) {
    return reportInternalError(here_, "normalizing the term", error);
  }
  if (error.code != math::ErrorCode::budget_exceeded || !math::development_check_running()) {
    writeRefusal(error.message);
  }
  return mlir::failure();
}

void Terms::writeRefusal(llvm::StringRef message) const {
  if (refusalsHeld_ != 0 || written_.insert(message).second) {
    mlir::emitError(here_) << "cannot normalize: " << message;
  }
}

Terms::~Terms() {
  if (nodesHeld_ != 0) {
    MarbleDialect::of(here_.getContext()).math().release_nodes(nodesHeld_);
  }
}

mlir::LogicalResult Terms::chargeOperands(std::size_t count) const {
  const auto &context = MarbleDialect::of(here_.getContext()).math();
  const auto spent = context.spend_ops(math::SaturatingCount(count), "building matrix terms and operands");
  return spent ? mlir::success() : refusal(spent.error());
}

mlir::FailureOr<TermId> Terms::make(Term term) {
  MARBLE_CHECK_OK(chargeOperands(term.operands.size() + 1)); // hash the operands and prepare a term
  // Flatten ordinary Kronecker products for matching. A writer can retain
  // product groups that are reused across several right-side operands.
  const bool nested = term.kind == Kind::kron && llvm::any_of(term.operands, [&](TermId operand) {
                        return terms_[operand.value].kind == Kind::kron;
                      });
  term.keepsKroneckerGroups = nested && term.keepsKroneckerGroups;
  if (nested && !term.keepsKroneckerGroups) {
    llvm::SmallVector<TermId, 2> factors;
    for (const TermId operand : term.operands) {
      const Term &factor = terms_[operand.value];
      if (factor.kind == Kind::kron && !factor.keepsKroneckerGroups) {
        MARBLE_CHECK_OK(chargeOperands(factor.operands.size()));
        llvm::append_range(factors, factor.operands);
      } else {
        MARBLE_CHECK_OK(chargeOperands(1));
        factors.push_back(operand);
        term.keepsKroneckerGroups |= factor.keepsKroneckerGroups;
      }
    }
    term.operands = std::move(factors);
  }
  operandsBuilt_ += term.operands.size();
  const std::uint64_t hash = hashOf(term);
  if (const auto bucket = index_.find(hash); bucket != index_.end()) {
    for (const std::uint32_t found : bucket->second) {
      MARBLE_CHECK_OK(chargeOperands(term.operands.size() + 1));
      if (same(terms_[found], term)) {
        return TermId{found};
      }
    }
  }
  const std::uint64_t nodes = term.operands.size() + 1;
  MarbleDialect::of(here_.getContext()).math().hold_nodes(nodes);
  MarbleDialect::of(here_.getContext()).math().keep_storage(kTermRecordWords); // paid for as storage, as the nodes are
  nodesHeld_ += nodes;
  auto &bucket = index_[hash];
  bucket.push_back(static_cast<std::uint32_t>(terms_.size()));
  terms_.push_back(std::move(term));
  origins_.push_back(here_);
  return TermId{bucket.back()};
}

mlir::FailureOr<TermId> Terms::transpose(TermId term) {
  using Frame = TraversalFrame<TermId, mlir::FailureOr<TermId>>;
  // The traversal keeps one view per term, including shared product groups.
  return Frame::run(term, [&](TermId id) -> Frame {
    if (const auto previous = transposed_.find(id.value); previous != transposed_.end()) {
      co_return previous->second;
    }
    auto view = at(id);
    for (auto &operand : view.operands) {
      MARBLE_CO_CHECK(transposed, co_await operand);
      operand = *transposed;
    }
    view.type = transposedType(view.type);
    if (view.kind == Kind::comp) {
      std::swap(view.row, view.col);
    } else if (view.kind == Kind::matmul) {
      std::ranges::reverse(view.operands);
    }
    const At atSource(*this, origin(id));
    MARBLE_CO_CHECK(result, make(std::move(view)));
    transposed_.try_emplace(id.value, *result);
    transposed_.try_emplace(result->value, id);
    co_return *result;
  });
}

llvm::SmallVector<TermId> Terms::kroneckerFactors(TermId t) const {
  llvm::SmallVector<TermId> factors;
  llvm::SmallVector<TermId> pending{t}; // the next factor last
  while (!pending.empty()) {
    const TermId next = pending.pop_back_val();
    const Term &term = at(next);
    if (term.kind == Kind::kron) {
      llvm::append_range(pending, llvm::reverse(term.operands));
    } else {
      factors.push_back(next);
    }
  }
  return factors;
}

const std::set<std::string> &Terms::indices(TermId t) {
  if (const auto found = indices_.find(t.value); found != indices_.end()) {
    return found->second;
  }
  using Frame = TraversalFrame<TermId, const std::set<std::string> *>;
  return *Frame::run(t, [&](TermId current) -> Frame {
    if (const auto found = indices_.find(current.value); found != indices_.end()) {
      co_return &found->second;
    }
    const Term &term = terms_[current.value];
    std::set<std::string> out;
    if (term.kind == Kind::comp || term.kind == Kind::scale) {
      for (std::string &name :
           math::free_variables(MarbleDialect::of(term.type.getContext()).formulas(), term.formula)) {
        out.insert(std::move(name));
      }
      if (term.kind == Kind::comp) {
        out.erase(term.row);
        out.erase(term.col);
      }
    }
    for (const TermId operand : term.operands) {
      const auto &inner = *(co_await operand);
      out.insert(inner.begin(), inner.end());
    }
    if (isFamily(term.kind)) {
      out.erase(term.var);
    }
    // a memo entry kept for the rest of the pass, with a set node for each index: storage the compilation pays for
    MarbleDialect::of(here_.getContext()).math().keep_storage(kIndicesEntryWords * (1 + out.size()));
    co_return &indices_.try_emplace(current.value, std::move(out)).first->second;
  });
}

namespace {

class TermText {
public:
  TermText(const Terms &terms, TermId t) : terms_(terms) {
    std::vector<TermId> work = {t};
    while (!work.empty()) { // each term's uses within what t reaches
      const TermId u = work.back();
      work.pop_back();
      for (const TermId operand : terms.at(u).operands) {
        if (++uses_[operand] == 1) {
          work.push_back(operand);
        }
      }
    }
  }

  void write(TermId t, std::string &out) {
    using Frame = TraversalFrame<TermId, std::monostate>;
    (void)Frame::run(t, [&](TermId current) -> Frame {
      const Term &term = terms_.at(current);
      const std::string name = "t" + std::to_string(current.value);
      if (term.kind != Kind::comp && uses_.lookup(current) >= 2) {
        if (!written_.insert(current).second) {
          out += name;
          co_return std::monostate{};
        }
        out += name + "=";
      }
      const MarbleDialect &dialect = MarbleDialect::of(term.type.getContext());
      const auto shape = [&](ShapeType s) {
        std::string sizes = "[";
        for (const math::ExprId size : s.getSizes()) {
          sizes += (sizes.size() > 1 ? ", " : "") + dialect.text(size);
        }
        return sizes + "]";
      };
      switch (term.kind) {
      case Kind::comp: {
        // a side over Unit (no sizes) has one index value, the empty tuple: it is printed without its binder's name,
        // which for a row or a column alone is one the front end made up (a row alone reads as the unit column)
        const auto side = [&](const std::string &binder, ShapeType s) {
          return s.getSizes().empty() ? shape(s) : binder + ":" + shape(s);
        };
        out += "⟦" + dialect.text(term.formula) + " | " + side(term.row, term.type.getRows()) + ", " +
               side(term.col, term.type.getCols()) + "⟧";
        break;
      }
      case Kind::scale:
        out += "(" + dialect.text(term.formula) + ")·";
        co_await term.operands.front();
        break;
      case Kind::sum:
      case Kind::dsum:
        out += (term.kind == Kind::sum ? "Σ " : "⊕ ") + term.var + ":" + shape(term.shape) + ". ";
        co_await term.operands.front();
        break;
      case Kind::add:
      case Kind::matmul:
      case Kind::kron:
        out += '(';
        for (std::size_t i = 0; i < term.operands.size(); ++i) {
          out += i == 0 ? "" : term.kind == Kind::add ? " + " : term.kind == Kind::matmul ? " @ " : " ⊗ ";
          co_await term.operands[i];
        }
        out += ')';
        break;
      }
      co_return std::monostate{};
    });
  }

private:
  const Terms &terms_;
  llvm::DenseMap<TermId, unsigned> uses_;
  llvm::DenseSet<TermId> written_;
};

} // namespace

std::string text(const Terms &terms, TermId t) {
  std::string out;
  TermText(terms, t).write(t, out);
  return out;
}

} // namespace marble::normalize
