// --marble-cut: raises each parameter's minimum in the program's domain to its least requested target size, before
// normalization, so the normal form is the program's matrix at least at those sizes.

#include "marble/Transforms/Passes.h"
#include "marble/Transforms/Programs.h"

#include <format>

#include "marble/Dialect/Marble/MarbleDialect.h"
#include "marble/math/Domain.h"

namespace marble {

#define GEN_PASS_DEF_MARBLECUT
#include "marble/Transforms/Passes.h.inc"

std::expected<void, std::string> cutDomain(ProgramOp program,
                                           llvm::ArrayRef<std::pair<std::string, math::Integer>> targets) {
  std::expected<math::Domain, math::Error> domain = math::Domain::parse(program.getDomain());
  if (!domain.has_value()) {
    return std::unexpected(
        std::format("the program's domain \"{}\": {}", program.getDomain().str(), domain.error().message));
  }
  for (const auto &[name, least] : targets) {
    if (std::ranges::none_of(domain->minima(), [&](const math::Domain::Minimum &m) { return m.param == name; })) {
      return std::unexpected(std::format("the target {} = {}: {} is not a parameter of the program, whose domain is "
                                         "\"{}\"",
                                         name, least.text(), name, program.getDomain().str()));
    }
    if (std::expected<void, math::Error> raised = domain->require_at_least(name, least); !raised.has_value()) {
      return std::unexpected(std::format("the target {} = {}: {}", name, least.text(), raised.error().message));
    }
  }
  program.setDomain(domain->text());
  return {};
}

namespace {

struct CutPass : impl::MarbleCutBase<CutPass> {
  using MarbleCutBase::MarbleCutBase;

  void runOnOperation() final {
    ProgramOp program = getOperation();
    std::expected<math::Domain, math::Error> targets = math::Domain::parse(cut);
    if (!targets.has_value()) {
      program.emitOpError() << "cannot read the cut \"" << cut << "\": " << targets.error().message;
      return signalPassFailure();
    }
    if (!targets->constraints().empty()) { // a cut raises minima: a constraint on an expression would be ignored
      program.emitOpError() << "cannot read the cut \"" << cut
                            << "\": a cut states minima only, `name >= integer`, not "
                            << targets->constraints().front().expr
                            << " >= " << targets->constraints().front().bound.text();
      return signalPassFailure();
    }
    std::vector<std::pair<std::string, math::Integer>> least;
    for (const math::Domain::Minimum &m : targets->minima()) {
      least.emplace_back(m.param, m.value);
    }
    if (std::expected<void, std::string> done = cutDomain(program, least); !done.has_value()) {
      program.emitOpError() << done.error();
      signalPassFailure();
    }
  }
};

} // namespace
} // namespace marble
