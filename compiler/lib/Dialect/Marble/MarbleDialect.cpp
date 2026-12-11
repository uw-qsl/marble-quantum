#include "marble/Support/InternalDiagnostic.h"
#include "marble/compiler/Entry.h"
#include "marble/math/ExactExpr.h"
#include "marble/math/Version.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Config/llvm-config.h"

#include "marble/Dialect/Marble/MarbleDialect.h"

#include <format>
#include <memory>

#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/OpImplementation.h"

#include "marble/Dialect/Marble/MarbleAttrs.h"
#include "marble/Dialect/Marble/MarbleOps.h"
#include "marble/Dialect/Marble/MarbleTypes.h"

#include "marble/Dialect/Marble/MarbleDialect.cpp.inc"

namespace marble {
namespace {

constexpr llvm::StringLiteral kInternalErrorCode = "error.internal";

// Sets the budget and domain when the dialect loads (registerMarbleDomain).
class DomainExtension : public mlir::DialectExtension<DomainExtension, MarbleDialect> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(DomainExtension)

  DomainExtension(math::Domain domain, math::Budget budget) : domain_(std::move(domain)), budget_(budget) {}

  void apply(mlir::MLIRContext *context, MarbleDialect *dialect) const final {
    if (mlir::failed(dialect->setBudget(budget_)) || mlir::failed(dialect->setDomain(domain_))) {
      mlir::emitError(mlir::UnknownLoc::get(context)) << "the marble dialect's domain is set twice";
    }
  }

private:
  math::Domain domain_;
  math::Budget budget_;
};

// Formulas and matrix types print once, at the top, under an alias, wherever they are used, so the printed text grows
// with the program rather than with each repetition of a large formula.
class MarbleAsmInterface : public mlir::OpAsmDialectInterface {
public:
  using OpAsmDialectInterface::OpAsmDialectInterface;

  AliasResult getAlias(mlir::Attribute attr, llvm::raw_ostream &os) const final {
    if (mlir::isa<IndexAttr, ScalarAttr>(attr)) {
      os << 'f';
      return AliasResult::OverridableAlias;
    }
    return AliasResult::NoAlias;
  }
  AliasResult getAlias(mlir::Type type, llvm::raw_ostream &os) const final {
    if (mlir::isa<MatrixType>(type)) {
      os << 'm';
      return AliasResult::OverridableAlias;
    }
    return AliasResult::NoAlias;
  }
};

} // namespace

void MarbleDialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "marble/Dialect/Marble/MarbleOps.cpp.inc"
      >();
  registerAttributes();
  registerTypes();
  addInterfaces<MarbleAsmInterface>();
}

std::expected<math::Context *, math::Error> MarbleDialect::contextFor(llvm::StringRef domain) {
  const std::string_view key(domain.data(), domain.size());
  if (const auto found = domainContexts.find(key); found != domainContexts.end()) {
    return &found->second;
  }
  std::uint64_t visits = 0;
  std::expected<math::Domain, math::Error> parsed = math::Domain::parse(key, nullptr, &visits);
  countVerificationVisits(visits);
  return parsed.transform([&](const math::Domain &domain) {
    return &domainContexts.try_emplace(std::string(key), domain, math()).first->second;
  });
}

mlir::LogicalResult MarbleDialect::setDomain(const math::Domain &domain) {
  if (mathContext.has_value()) {
    return mlir::failure();
  }
  mathContext.emplace(domain, budget);
  return mlir::success();
}

mlir::LogicalResult MarbleDialect::setBudget(const math::Budget &limits) {
  if (mathContext.has_value()) {
    return mlir::failure();
  }
  budget = limits;
  return mlir::success();
}

math::Context &MarbleDialect::math() {
  if (!mathContext.has_value()) {
    mathContext.emplace(math::Domain(), budget);
  }
  return *mathContext;
}

std::expected<math::PolyId, math::Error> MarbleDialect::read(llvm::StringRef text) {
  return math().parse(std::string_view(text.data(), text.size()), math::Sort::scalar); // index sort decided elsewhere
}

void registerMarbleDialect(mlir::DialectRegistry &registry) { registry.insert<MarbleDialect>(); }

void registerMarbleDomain(mlir::DialectRegistry &registry, math::Domain domain, math::Budget budget) {
  registry.addExtension(mlir::TypeID::get<DomainExtension>(),
                        std::make_unique<DomainExtension>(std::move(domain), budget));
}

std::string compiler::version() { return std::format("{} (MLIR {})", math::release_version(), LLVM_VERSION_STRING); }

mlir::LogicalResult reportInternalError(mlir::Location where, std::string_view stage, const math::Error &error,
                                        std::string_view model, std::span<const math::Names> targets,
                                        std::string_view prefix) {
  const std::string_view message = error.message;
  if (!math::implementation_fault(error.code)) {
    return mlir::emitError(where) << prefix << message;
  }
  if (error.outside_stop != math::OutsideStop::none) {
    // A stop asked from outside the compilation (math/CompilationStop.h): it ends the compilation as a fault does, so
    // its diagnostic is marked as one (no optional scope absorbs it), but no mistake of the compiler: its message,
    // which says where it stopped and what to do, stands alone.
    auto diagnostic = mlir::emitError(where);
    diagnostic.getUnderlyingDiagnostic()->getMetadata().emplace_back(kInternalErrorCode);
    return diagnostic << message;
  }
  std::vector<std::string> sizes;
  sizes.reserve(targets.size());
  for (const auto &target : targets) {
    std::vector<std::string> bindings;
    bindings.reserve(target.params.size());
    for (const auto &[parameter, value] : target.params) {
      bindings.push_back(std::format("{}={}", parameter, value.text()));
    }
    sizes.push_back(bindings.empty() ? "parameter-free" : llvm::join(bindings, ", "));
  }
  const auto &b = MarbleDialect::of(where.getContext()).getBudget();
  std::vector<std::string> limits;
  limits.reserve(math::budgetKnobs.size() + 1);

  for (const math::BudgetKnob &field : math::budgetKnobs)
    limits.push_back(std::format("{}={}", field.name, field.value(b)));
  limits.push_back(std::format("tau={}", b.tau));
  auto diagnostic = mlir::emitError(where);
  diagnostic.getUnderlyingDiagnostic()->getMetadata().emplace_back(kInternalErrorCode);
  return diagnostic << std::format(
             "{}: MARBLE found a compiler fault during {}. {}\n"
             "Your program is not at fault. Please report the smallest program that still shows the fault, its "
             "imports, "
             "and this diagnostic.\nMARBLE {}. Target sizes: {}. Cost model: {}.\n"
             "Budget: {}.",
             std::string_view(kInternalErrorCode), stage, error.message, compiler::version(),
             sizes.empty() ? "none" : llvm::join(sizes, "; "), model.empty() ? "none" : model,
             llvm::join(limits, ", "));
}

mlir::LogicalResult reportInternalError(mlir::Operation *op, std::string_view stage, const math::Error &error,
                                        std::string_view prefix) {
  if (math::implementation_fault(error.code)) {
    return reportInternalError(op->getLoc(), stage, error);
  }
  const std::string_view message = error.message;
  return op->emitOpError() << prefix << message;
}

mlir::LogicalResult reportHeaderFault(mlir::Location where, std::string_view message) {
  auto diagnostic = mlir::emitError(where);
  diagnostic.getUnderlyingDiagnostic()->getMetadata().emplace_back(kInternalErrorCode);
  return diagnostic << message;
}

bool isCompilerFault(mlir::Diagnostic &diagnostic) {
  return llvm::any_of(diagnostic.getMetadata(), [](const mlir::DiagnosticArgument &arg) {
    return arg.getKind() == mlir::DiagnosticArgument::DiagnosticArgumentKind::String &&
           arg.getAsString() == kInternalErrorCode;
  });
}

} // namespace marble
