#include "ClassMatrix.h"
#include "ClassReadWork.h"
#include "marble/Support/InternalDiagnostic.h"
#include "marble/math/CheckForCompilationStop.h"

#include <algorithm>

#include "Construct/Registers.h"
#include "marble/math/ExactEval.h"
#include "marble/math/TraversalFrame.h"
#include "llvm/ADT/ScopeExit.h"

namespace marble::select {
namespace {

using construct::RMatrix;
using construct::RVector;
using math::Rational;
using normalize::Kind;

} // namespace

ClassMatrices::ClassMatrices(saturate::Seeded &seeded, construct::MatchContext &match)
    : seeded_(seeded), match_(match), budget_(match.queries.context().budget().construction_plan_size) {}

std::optional<NotFinished> ClassMatrices::pastNodes(math::SaturatingCount count) const {
  if (!count.exceeds(budget_))
    return std::nullopt;
  return NotFinished::forPlanSize("class matrix", count, budget_);
}

// Counts the rational entries scanned or updated outside exact-expression arithmetic.
std::optional<NotFinished> ClassMatrices::charge(math::SaturatingCount count) {
  work_ = work_ + count;
  return pastNodes(work_);
}

RMatrix ClassMatrices::made(std::size_t rows, std::size_t cols) {
  peak_ = std::max<std::uint64_t>(peak_, rows * cols);
  return RMatrix(rows, RVector(cols, Rational(0)));
}

std::optional<MatrixAnswer> ClassMatrices::comprehension(const saturate::ENode &e) {
  const normalize::Term &comp = seeded_.terms->at(e.term);
  // A comprehension's matrix depends only on its formula, its variables and its shapes (besides the program's fixed
  // data), so all classes holding a copy of the same comprehension share one evaluation.
  const Written key{comp.formula.value(), comp.row, comp.col, comp.type.getRows().getAsOpaquePointer(),
                    comp.type.getCols().getAsOpaquePointer()};
  if (const auto found = written_.find(key); found != written_.end()) {
    return found->second;
  }
  std::optional<MatrixAnswer> out = evaluated(comp);
  if (out.has_value() && !std::holds_alternative<NotFinished>(*out) && !seeded_.queries->checkCut()) {
    const RMatrix *matrix = std::get_if<RMatrix>(&*out);
    writtenHeld_ += matrix != nullptr ? matrix->size() * (matrix->empty() ? 0 : matrix->front().size()) : 0;
    if (writtenHeld_ >
        match_.queries.context().budget().class_matrix_cache_entries) { // bounded by Budget::construction_plan_size
                                                                        // entries in all, like the class memo
      written_.clear();
      writtenHeld_ = 0;
    }
    written_.emplace(key, *out);
  }
  return out;
}

std::optional<MatrixAnswer> ClassMatrices::evaluated(const normalize::Term &comp) {
  std::vector<std::vector<math::Integer>> extents;
  for (const ShapeType shape : {comp.type.getRows(), comp.type.getCols()}) {
    const std::optional<std::vector<math::PolyId>> polys = seeded_.queries->extents(shape);
    if (!polys) {
      return std::nullopt;
    }
    extents.emplace_back();
    for (const math::PolyId p : *polys) {
      const std::optional<Rational> m = match_.queries.context().constant_value(p);
      if (!m.has_value() || !m->is_integer()) {
        return NoMatrix{};
      }
      extents.back().push_back(m->numerator());
    }
  }
  math::SaturatingCount entries(1);
  for (const auto &shape : extents) {
    for (const math::Integer &extent : shape) {
      const auto value = extent.as_natural_at_most(std::numeric_limits<std::uint64_t>::max());
      if (!value || *value == 0)
        return NotFinished{
            .attempt = "class matrix", .reason = UnfinishedReason::sizeLimit, .remedy = matrixExtentLimit(extent)};
      entries = entries * *value;
    }
  }
  if (const auto stop = pastNodes(entries))
    return *stop;
  const mlir::FailureOr<std::vector<construct::Stored>> storedRows =
      construct::storedValuesOrReportedFault(seeded_.terms->here(), "reading a class's matrix", extents[0]);
  const mlir::FailureOr<std::vector<construct::Stored>> storedCols =
      construct::storedValuesOrReportedFault(seeded_.terms->here(), "reading a class's matrix", extents[1]);
  if (mlir::failed(storedRows) || mlir::failed(storedCols)) {
    return std::nullopt;
  }
  const std::vector<construct::Stored> &rows = *storedRows;
  const std::vector<construct::Stored> &cols = *storedCols;
  RMatrix out = made(rows.size(), cols.size());
  math::Denoter denoter(match_.exact, match_.fixed);
  for (std::size_t i = 0; i < rows.size(); ++i) {
    for (std::size_t j = 0; j < cols.size(); ++j) {
      const math::Denoter::Variables at{{comp.row, rows[i].value}, {comp.col, cols[j].value}};
      const std::expected<math::XId, math::Error> v = denoter.scalar(comp.formula, at);
      if (!v.has_value()) {
        if (seeded_.queries->checkCut()) {
          return NotFinished::fromRefusal("class matrix", v.error());
        }
        if (v.error().code == math::ErrorCode::misuse) {
          return NoMatrix{}; // it reads a parameter, not fixed data
        }
        (void)reportInternalError(seeded_.terms->here(), "evaluating a matrix to compress", v.error(), {}, {},
                                  "cannot evaluate a matrix to compress: ");
        return std::nullopt;
      }
      std::optional<Rational> q = match_.exact.rational(*v);
      if (!q) {
        if (match_.queries.context().meter_refused())
          return NotFinished::fromRefusal("class matrix", *match_.queries.context().meter_refusal());
        return NoMatrix{}; // an entry is not rational
      }
      out[i][j] = *std::move(q);
    }
  }
  return MatrixAnswer(std::move(out));
}

Traversal<std::optional<MatrixAnswer>> ClassMatrices::memberStep(saturate::NodeId n, saturate::ClassId c) {
  const saturate::EGraph &graph = *seeded_.graph;
  const saturate::ENode &e = graph.node(n);
  if (!graph.env(c).empty()) {
    co_return NoMatrix{}; // under a family
  }
  if (e.kind == Kind::comp) {
    co_return comprehension(e);
  }
  if (e.kind != Kind::add && e.kind != Kind::matmul && e.kind != Kind::kron && e.kind != Kind::scale) {
    co_return NoMatrix{};
  }
  std::vector<RMatrix> parts;
  for (const saturate::ClassId child : e.children) {
    ++edgesRead_;
    std::optional<MatrixAnswer> m = co_await visit(&ClassMatrices::ofStep, this, child);
    if (!m) {
      co_return std::nullopt;
    }
    auto *matrix = std::get_if<RMatrix>(&*m);
    if (matrix == nullptr) {
      co_return m;
    }
    parts.push_back(std::move(*matrix));
  }
  RMatrix out = std::move(parts.front());
  if (e.kind == Kind::scale) {
    const math::Denoter::Variables none;
    math::Denoter denoter(match_.exact, match_.fixed);
    const std::expected<math::XId, math::Error> v = denoter.scalar(seeded_.terms->at(e.term).formula, none);
    const std::optional<Rational> factor = v.has_value() ? match_.exact.rational(*v) : std::nullopt;
    if (!factor) {
      if (match_.queries.context().meter_refused())
        co_return NotFinished::fromRefusal("class matrix", *match_.queries.context().meter_refusal());
      if (!v && v.error().code != math::ErrorCode::misuse)
        co_return NotFinished::fromRefusal("class matrix", v.error());
      co_return NoMatrix{};
    }
    for (RVector &row : out) {
      for (Rational &entry : row) {
        entry *= *factor;
      }
    }
    co_return MatrixAnswer(std::move(out));
  }
  for (std::size_t k = 1; k < parts.size(); ++k) {
    const RMatrix &next = parts[k];
    if (e.kind == Kind::add) {
      if (const auto stop = charge(math::SaturatingCount(out.size()) * out.front().size()))
        co_return *stop;
      for (std::size_t i = 0; i < out.size(); ++i) {
        for (std::size_t j = 0; j < out[i].size(); ++j) {
          out[i][j] += next[i][j];
          if (!math::check_for_compilation_stop(match_.queries.context())) {
            co_return std::nullopt;
          }
        }
      }
    } else if (e.kind == Kind::matmul) {
      // Sparse product: each nonzero entry of `out` multiplies only the nonzero entries of the matching row of
      // `next`, so a product with a diagonal or rank-one factor costs its nonzeros rather than n³. The product's size
      // is checked and the scan of `next` charged before anything is made, so even an outer product of two vectors
      // cannot allocate past the budget.
      const std::size_t inner = next.size();
      const std::size_t cols = next.front().size();
      if (const auto stop = pastNodes(math::SaturatingCount(out.size()) * cols))
        co_return *stop;
      if (const auto stop = charge(math::SaturatingCount(inner) * cols))
        co_return *stop;
      std::vector<std::vector<std::size_t>> nonzero(inner);
      for (std::size_t t = 0; t < inner; ++t) {
        for (std::size_t j = 0; j < cols; ++j) {
          if (!math::check_for_compilation_stop(match_.queries.context())) {
            co_return std::nullopt;
          }
          if (!next[t][j].is_zero()) {
            nonzero[t].push_back(j);
          }
        }
      }
      RMatrix product = made(out.size(), cols);
      for (std::size_t i = 0; i < out.size(); ++i) {
        for (std::size_t t = 0; t < inner; ++t) {
          if (out[i][t].is_zero()) {
            continue;
          }
          if (const auto stop = charge(math::SaturatingCount(nonzero[t].size())))
            co_return *stop;
          for (const std::size_t j : nonzero[t]) {
            if (!math::check_for_compilation_stop(match_.queries.context())) {
              co_return std::nullopt;
            }
            product[i][j] += out[i][t] * next[t][j];
          }
        }
      }
      out = std::move(product);
    } else { // kron: the first operand's index is the more significant
      const std::size_t r2 = next.size();
      const std::size_t c2 = next.front().size();
      const auto entries = math::SaturatingCount(out.size()) * r2 * out.front().size() * c2;
      if (const auto stop = pastNodes(entries))
        co_return *stop;
      if (const auto stop = charge(entries))
        co_return *stop;
      RMatrix product = made(out.size() * r2, out.front().size() * c2);
      for (std::size_t i = 0; i < out.size(); ++i) {
        for (std::size_t j = 0; j < out[i].size(); ++j) {
          for (std::size_t p = 0; p < r2; ++p) {
            for (std::size_t q = 0; q < c2; ++q) {
              if (!math::check_for_compilation_stop(match_.queries.context())) {
                co_return std::nullopt;
              }
              product[i * r2 + p][j * c2 + q] = out[i][j] * next[p][q];
            }
          }
        }
      }
      out = std::move(product);
    }
  }
  co_return MatrixAnswer(std::move(out));
}

std::optional<MatrixAnswer> ClassMatrices::of(saturate::ClassId c) {
  if (graphRevision_ != seeded_.graph->revision()) {
    graphRevision_ = seeded_.graph->revision();
    memo_.clear();
    held_ = 0;
  }
  if (const auto found = memo_.find(seeded_.graph->find(c).value); found != memo_.end()) {
    return found->second;
  }
  work_ = math::SaturatingCount(0);
  attemptAnswers_.clear();
  return Traversal<std::optional<MatrixAnswer>>::run(visit(&ClassMatrices::ofStep, this, c));
}

void ClassMatrices::remember(saturate::ClassId owner, const MatrixAnswer &answer, bool dependsOnAttempt) {
  if (seeded_.queries->checkCut()) {
    return;
  }
  const auto *matrix = std::get_if<RMatrix>(&answer);
  const auto *unfinished = std::get_if<NotFinished>(&answer);
  if (dependsOnAttempt || (unfinished && unfinished->reason != UnfinishedReason::cycle)) {
    // An attempt can spend its remaining work before this class is read.
    attemptAnswers_.try_emplace(owner.value, answer);
    return;
  }
  if (matrix) {
    held_ += matrix->size() * (matrix->empty() ? 0 : matrix->front().size());
  }
  if (held_ > match_.queries.context().budget().class_matrix_cache_entries) {
    memo_.clear();
    held_ = 0;
  }
  memo_.try_emplace(owner.value, answer);
}

Traversal<std::optional<MatrixAnswer>> ClassMatrices::ofStep(saturate::ClassId c) {
  const saturate::EGraph &graph = *seeded_.graph;
  const auto root = graph.find(c);
  if (const auto found = memo_.find(root.value); found != memo_.end()) {
    co_return found->second;
  }
  if (const auto found = componentAnswers_.find(root.value); found != componentAnswers_.end()) {
    co_return found->second;
  }
  if (const auto found = attemptAnswers_.find(root.value); found != attemptAnswers_.end()) {
    co_return found->second;
  }
  const auto component = graph.cyclicComponent(root);
  if (!component.empty()) {
    co_return (co_await visit(&ClassMatrices::readCyclicComponent, this, root, component));
  }
  ++classesRead_;
  MatrixAnswer result = NoMatrix{};
  for (const auto member : graph.nodes(root)) {
    auto answer = co_await visit(&ClassMatrices::memberStep, this, member, root);
    if (!answer) {
      co_return std::nullopt;
    }
    if (std::holds_alternative<RMatrix>(*answer)) {
      result = *std::move(answer);
      break;
    }
    if (std::holds_alternative<NotFinished>(*answer)) {
      result = *std::move(answer);
    }
  }
  remember(root, result);
  co_return result;
}

Traversal<std::optional<MatrixAnswer>> ClassMatrices::readCyclicComponent(saturate::ClassId root,
                                                                          llvm::ArrayRef<saturate::ClassId> component) {
  const auto &graph = *seeded_.graph;
  const llvm::scope_exit clearAnswers([&] {
    for (const auto owner : component) {
      componentAnswers_.erase(owner.value);
    }
  });
  ClassReadWork work(graph, component, edgesRead_);
  llvm::DenseMap<std::uint32_t, NotFinished> unfinished;
  classesRead_ += component.size();
  for (const auto owner : component) {
    if (!graph.env(owner).empty()) {
      continue;
    }
    for (const auto member : graph.nodes(owner)) {
      const auto kind = graph.node(member).kind;
      const bool readsChildren = kind == Kind::scale || kind == Kind::add || kind == Kind::matmul || kind == Kind::kron;
      if (readsChildren || kind == Kind::comp) {
        work.add(member, readsChildren, [](saturate::ClassId) { return false; });
      }
    }
  }
  while (const auto member = work.next()) {
    const auto owner = graph.classOf(*member);
    if (componentAnswers_.contains(owner.value)) {
      continue;
    }
    auto answer = co_await visit(&ClassMatrices::memberStep, this, *member, owner);
    if (!answer) {
      co_return std::nullopt;
    }
    if (std::holds_alternative<RMatrix>(*answer)) {
      componentAnswers_.try_emplace(owner.value, *std::move(answer));
      work.answered(owner);
    } else if (auto *stopped = std::get_if<NotFinished>(&*answer)) {
      unfinished.insert_or_assign(owner.value, std::move(*stopped));
    }
  }
  MatrixAnswer result = NoMatrix{};
  for (const auto owner : component) {
    MatrixAnswer answer = NoMatrix{};
    if (const auto found = componentAnswers_.find(owner.value); found != componentAnswers_.end()) {
      answer = std::move(found->second);
    } else if (const auto stopped = unfinished.find(owner.value); stopped != unfinished.end()) {
      answer = std::move(stopped->second);
    } else if (llvm::any_of(graph.nodes(owner), [&](auto member) { return work.blocked(member); })) {
      if (unfinished.empty()) {
        answer = NotFinished{.attempt = "class matrix", .reason = UnfinishedReason::cycle};
      } else {
        // A blocked recipe might become ready when the refused dependency is retried.
        answer = unfinished.begin()->second;
      }
    }
    remember(owner, answer, !unfinished.empty() && !std::holds_alternative<RMatrix>(answer));
    if (owner == root) {
      result = std::move(answer);
    }
  }
  co_return result;
}

} // namespace marble::select
