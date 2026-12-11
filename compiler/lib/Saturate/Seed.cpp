#include "Saturate/Seed.h"

#include <set>

#include "Normalize/Transfer.h"
#include "marble/Dialect/Marble/MarbleOps.h"

namespace marble::saturate {

mlir::FailureOr<std::unique_ptr<Seeded>> seed(ProgramOp program, const normalize::Options &options) {
  const math::MeterSite workSite(MarbleDialect::of(program.getContext()).math(), {.stage = "normalization"});
  auto out = std::make_unique<Seeded>();
  auto result = mlir::cast<ReturnOp>(program.getBody().front().getTerminator());
  out->terms = std::make_unique<normalize::Terms>(program.getLoc());
  if (mlir::failed(normalize::renameApart(program))) { // as normalization imports it (Transfer.h)
    return mlir::failure();
  }
  const std::optional<normalize::TermId> imported = normalize::importTerm(*out->terms, result.getValue());
  if (!imported) {
    return mlir::failure();
  }
  std::optional<normalize::Queries> queries = normalize::Queries::of(program, *out->terms, options.innerSumProduct);
  if (!queries) {
    return mlir::failure();
  }
  out->queries = std::make_unique<normalize::Queries>(*std::move(queries));
  out->build = std::make_unique<normalize::Build>(*out->queries);
  out->driver = std::make_unique<normalize::Driver>(*out->build, options);
  normalize::Driver &driver = *out->driver;
  const std::optional<normalize::TermId> written = driver.written(*imported, {});
  if (!written) {
    return mlir::failure();
  }
  const std::optional<normalize::TermId> normal = driver.normal(*written, {}, normalize::ReductionOf::program);
  if (!normal) {
    return mlir::failure();
  }
  out->written = *written;
  out->normal = *normal;
  out->graph = std::make_unique<EGraph>(*out->terms);
  const ClassId root = out->graph->add(*written, {});
  out->writtenNodeCount = out->graph->nodeCount();
  out->root = out->graph->merge(root, out->graph->add(*normal, {})).value_or(root); // both under no family: one class
  // Every subterm of M joins its normal form, not M alone: a written L = S + f1 inside E ⊗ P ⊗ L then also stands as
  // its sum of normal pieces, which merging can factor (I_G ⊗ B), where NF(M) has L only multiplied out over the
  // blocks. Each subterm's normal form is the driver's, memoized from computing NF(M).
  std::set<normalize::ScopedTerm> seen;
  std::vector<std::pair<normalize::TermId, normalize::Env>> pending{{*written, {}}};
  while (!pending.empty()) {
    auto [t, env] = std::move(pending.back());
    pending.pop_back();
    if (!seen.insert(normalize::scopedTerm(*out->terms, t, env)).second) {
      continue;
    }
    const normalize::Term term = out->terms->at(t); // a copy: normalizing makes terms
    std::optional<normalize::TermId> nf = driver.normal(t, env, normalize::ReductionOf::program);
    if (!nf) {
      return mlir::failure();
    }
    out->graph->merge(out->graph->add(t, env), out->graph->add(*nf, env));
    for (const normalize::TermId operand : term.operands) {
      normalize::Env inner = env;
      if (normalize::isFamily(term.kind)) {
        inner.push_back(
            normalize::Family{.name = term.var, .shape = term.shape, .sum = term.kind == normalize::Kind::sum});
      }
      pending.emplace_back(operand, std::move(inner));
    }
  }
  out->root = out->graph->find(out->root);
  return out;
}

} // namespace marble::saturate
