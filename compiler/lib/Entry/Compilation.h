#pragma once

// One compilation of the entry points (Entry.cpp, Compile.cpp): an MLIR context with the marble and circuit dialects
// under the compilation's budget, single-threaded because a marble_math Context is, its diagnostics rendered as
// marble-opt renders them, and its program. Internal to lib/Entry.

#include <algorithm>
#include <expected>
#include <format>
#include <memory>
#include <optional>
#include <string>
#include <type_traits>

#include "marble/Support/DeepNesting.h"
#include "marble/Support/InternalDiagnostic.h"
#include "marble/Support/ShownLocation.h"
#include "mlir/IR/AttrTypeSubElements.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassInstrumentation.h"
#include "mlir/Pass/PassManager.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Config/llvm-config.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/raw_ostream.h"

#include "marble/Dialect/Circuit/CircuitDialect.h"
#include "marble/Dialect/Marble/MarbleDialect.h"
#include "marble/Dialect/Marble/MarbleOps.h"
#include "marble/Dialect/Marble/MarbleTypes.h"
#include "marble/Transforms/Obligations.h"
#include "marble/Transforms/Passes.h"
#include "marble/Transforms/Programs.h"
#include "marble/math/CheckForCompilationStop.h"
#include "marble/math/Domain.h"
#include "marble/math/Formula.h"
#include "marble/math/Integer.h"

namespace marble::compiler::detail {

// The name the program's text has in the entry points' diagnostics (`<marble>:3:5: error: ...`).
inline constexpr llvm::StringLiteral kProgramBuffer = "<marble>";

// `compilation()`, the entry point's work on `text`, run on a thread whose stack holds MLIR's recursion over the text's
// nesting (Support/DeepNesting.h): its result; or, where the system will not give that stack, the located refusal.
template <class Work> std::invoke_result_t<Work> onStackForNesting(std::string_view text, Work &&compilation) {
  std::optional<std::invoke_result_t<Work>> out;
  std::expected<void, std::string> ran =
      runOnStackForNesting(text, kProgramBuffer, [&] { out.emplace(std::forward<Work>(compilation)()); });
  if (!ran.has_value()) {
    return std::unexpected(std::move(ran.error()));
  }
  return *std::move(out);
}

inline mlir::DialectRegistry registry() {
  mlir::DialectRegistry out;
  registerMarbleDialect(out);
  registerCircuitDialect(out);
  return out;
}

// Refuses, at its operation, each formula or value whose text is past the dialect's text budget. The text is measured
// on the graph before printing, so what the entry points print never holds the marker that the printer, which cannot
// fail, writes in its place. Each attribute and type is measured once.
inline mlir::LogicalResult printable(mlir::ModuleOp module) {
  MarbleDialect &dialect = MarbleDialect::of(module.getContext());
  const std::uint64_t limit = dialect.getBudget().text_size;
  mlir::Operation *at = nullptr;
  bool fits = true;
  const auto check = [&](const math::TextSize &size, std::string_view what) {
    if (size.tree.exceeds(limit)) {
      fits = false;
      const std::optional<std::string> nodes = size.tree.decimal();
      at->emitError() << what << "'s text would be a tree of "
                      << (nodes ? "at least " + *nodes : std::string("more than can be counted")) << " nodes on "
                      << size.dag << " distinct ones, past the text budget of " << limit
                      << math::refusal_text("compiler.text", math::knobName(math::Knob::text_size), size.tree, limit);
    }
  };
  const auto formula = [&](math::ExprId e, std::string_view what) {
    check(math::text_size(dialect.formulas(), e), what);
  };
  mlir::AttrTypeWalker walker;
  walker.addWalk([&](IndexAttr attr) { formula(attr.getId(), "an index formula"); });
  walker.addWalk([&](ScalarAttr attr) { formula(attr.getId(), "a scalar formula"); });
  walker.addWalk([&](PolyAttr attr) { check(dialect.math().text_size(attr.getId()), "a polynomial"); });
  walker.addWalk([&](ShapeType shape) {
    for (const math::ExprId size : shape.getSizes()) {
      formula(size, "a shape's size");
    }
  });
  module.walk([&](mlir::Operation *op) { // an integer or a rational is one term: its bits are budgeted when read
    at = op;
    walker.walk(op->getAttrDictionary());
    for (const mlir::Type type : op->getResultTypes()) {
      walker.walk(type);
    }
  });
  return mlir::success(fits);
}

// One compilation: an MLIR context with the marble dialect under the compilation's budget, single-threaded since a
// marble_math Context is, its diagnostics rendered as marble-opt renders them, and its program.
class Compilation {
public:
  explicit Compilation(const math::Budget &budget, std::string_view cost = {})
      : cost_(cost), handler_(sources_, &context_, stream_), observe_(&context_, [&](mlir::Diagnostic &diagnostic) {
          if (diagnostic.getSeverity() == mlir::DiagnosticSeverity::Error) {
            sawError_ = true;
          }
          // Rendered here, as the source manager's handler renders a diagnostic: at the location shown, then the
          // uses it was reached through ("called from", innermost first, at most as many as that handler lists),
          // then its notes (ShownLocation.h). That handler walks a term's origin as a tree, in work exponential in
          // the depth of the rewriting that made the term.
          mlir::Location at = diagnostic.getLocation();
          render(at, diagnostic.str(), diagnostic.getSeverity(), true);
          for (unsigned listed = 0; listed < kCallersListed; ++listed) {
            const std::optional<mlir::Location> caller = callerOf(at);
            if (!caller) {
              break;
            }
            at = *caller;
            render(at, "called from", mlir::DiagnosticSeverity::Note, true);
          }
          for (const mlir::Diagnostic &note : diagnostic.getNotes()) {
            // the source line once for notes at one location
            render(note.getLocation(), note.str(), note.getSeverity(), note.getLocation() != at);
            at = note.getLocation();
          }
          return mlir::success();
        }) {
    if (mlir::failed(context_.getOrLoadDialect<MarbleDialect>()->setBudget(budget))) {
      // This context loads its own new dialect before reading the source or creating a math context.
      llvm_unreachable("a fresh dialect holds no Context, so it takes a budget");
    }
  }
  Compilation(const Compilation &) = delete;
  Compilation &operator=(const Compilation &) = delete;
  // The module freed innermost first (eraseNestedOperations): MLIR's own freeing would call itself per level of nesting
  // and walk again what is below each level.
  ~Compilation() {
    if (module_) {
      eraseNestedOperations(module_->getOperation());
    }
  }

  // The module read and verified (the parser verifies it), holding one program; or the diagnostics.
  std::expected<ProgramOp, std::string> read(std::string_view text) {
    const math::Context &account = MarbleDialect::of(&context_).math();
    constexpr std::string_view stage = "reading and verifying the program";
    const math::MeterSite site(account, {.stage = stage});
    const auto refused = [&](const math::Error &error) {
      (void)reportInternalError(mlir::FileLineColLoc::get(&context_, kProgramBuffer, 1, 1), stage, error, cost_);
      return std::unexpected(collected());
    };
    // MLIR has no progress callback for generic operations or tokens. Reserve one operation per source byte
    // before copying the buffer or asking MLIR to build any IR. Custom MARBLE operations also check for stops.
    if (const auto paid = account.spend_ops(math::SaturatingCount(text.size()), "reading MLIR program text"); !paid) {
      return refused(paid.error());
    }
    sources_.AddNewSourceBuffer(llvm::MemoryBuffer::getMemBufferCopy(text, kProgramBuffer), llvm::SMLoc());
    module_ = mlir::parseSourceFile<mlir::ModuleOp>(sources_, &context_);
    if (const auto stopped = math::check_for_compilation_stop(account); !stopped && !sawError_) {
      return refused(stopped.error());
    }
    if (!module_) {
      return std::unexpected(failure("reading the module"));
    }
    const auto programs = module_->getOps<ProgramOp>();
    if (!llvm::hasSingleElement(programs)) {
      mlir::emitError(module_->getLoc())
          << "the module holds one marble.program per compilation. Include exactly one marble.program in the module";
      return std::unexpected(collected());
    }
    return *programs.begin();
  }

  // The module after the passes `fill` adds and `then` (its program's work after them), printed; or the diagnostics.
  template <class Fill, class Then = mlir::LogicalResult (*)(ProgramOp)>
  std::expected<std::string, std::string> run(Fill &&fill, Then &&then = [](ProgramOp) { return mlir::success(); }) {
    mlir::PassManager passes(&context_);
    passes.addInstrumentation(std::make_unique<FailedPass>(*this));
    fill(passes);
    if (mlir::failed(passes.run(*module_)) || mlir::failed(then(*module_->getOps<ProgramOp>().begin())) ||
        mlir::failed(printable(*module_))) {
      return std::unexpected(failure("processing the program"));
    }
    std::string out;
    llvm::raw_string_ostream os(out);
    module_->print(os);
    os << '\n'; // as marble-opt prints it
    return out;
  }

  std::string failure(std::string_view stage = "compilation") {
    if (!sawError_) {
      mlir::Location loc = mlir::UnknownLoc::get(&context_);
      if (module_) {
        const auto programs = module_->getOps<ProgramOp>();
        loc = programs.empty() ? module_->getLoc() : (*programs.begin()).getLoc();
      }
      missingError(loc, stage);
    }
    return collected();
  }

  // The compilation's math Context, whose meter charges its work.
  math::Context &math() { return MarbleDialect::of(&context_).math(); }

  // The diagnostics so far, errors and warnings, as MLIR renders them.
  std::string collected() {
    stream_.flush();
    return diagnostics_;
  }

private:
  static constexpr unsigned kCallersListed = 10; // MLIR's source-manager handler's own limit

  void render(mlir::Location at, const llvm::Twine &message, mlir::DiagnosticSeverity severity, bool withSourceLine) {
    mlir::Location shown = at;
    if (const std::optional<mlir::FileLineColLoc> file = shownLocation(at).file) {
      shown = *file;
    } else if (llvm::isa<mlir::FusedLoc>(at)) {
      shown = mlir::UnknownLoc::get(&context_); // no file location under it: none to print, however it is fused
    }
    handler_.emitDiagnostic(shown, message, severity, withSourceLine);
  }

  void missingError(mlir::Location where, std::string_view stage) {
    if (!sawError_) {
      (void)reportInternalError(
          where, stage,
          math::internal_error("The stage returned failure and emitted 0 errors. At least 1 error was expected.")
              .error(),
          cost_);
    }
  }

  class FailedPass final : public mlir::PassInstrumentation {
  public:
    explicit FailedPass(Compilation &compilation) : compilation_(compilation) {}
    void runAfterPassFailed(mlir::Pass *pass, mlir::Operation *op) final {
      compilation_.missingError(op->getLoc(), pass->getArgument().empty() ? pass->getName() : pass->getArgument());
    }

  private:
    Compilation &compilation_;
  };

  bool sawError_ = false;
  std::string cost_;
  mlir::MLIRContext context_{registry(), mlir::MLIRContext::Threading::DISABLED};
  std::string diagnostics_;
  llvm::raw_string_ostream stream_{diagnostics_};
  llvm::SourceMgr sources_;
  mlir::SourceMgrDiagnosticHandler handler_;
  mlir::ScopedDiagnosticHandler observe_;
  mlir::OwningOpRef<mlir::ModuleOp> module_;
};

} // namespace marble::compiler::detail
