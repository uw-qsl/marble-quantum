// A diagnostic at a term's origin is rendered in work that follows the origin's distinct locations, however many
// times they are shared: an origin is the fused location of the origins it was rewritten from, and read as a tree it
// has a path for every sharing (2^k of them k rewrites deep).

#include <cstddef>
#include <string>

#include "Entry/Compilation.h"
#include "marble/Support/ShownLocation.h"
#include "marble/math/Budget.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/MLIRContext.h"
#include "llvm/ADT/Twine.h"
#include "gtest/gtest.h"

namespace marble {
namespace {

constexpr std::string_view kProgram = R"mlir(module {
  marble.program "" {
    %id = marble.comp "i", "j" (#marble.scalar<"[$i == $j]">) : !marble.matrix<["2"], ["2"]>
    marble.return %id : !marble.matrix<["2"], ["2"]>
  }
})mlir";

// An origin `depth` rewrites deep in which every level reads the level below twice (as a rule's match and as its
// operand), under a name of its own as a rule's is: 2·depth + 1 distinct locations over `leaf`, 2^depth paths to it.
mlir::Location rewritten(mlir::MLIRContext &context, mlir::Location leaf, std::size_t depth) {
  mlir::Location at = leaf;
  for (std::size_t level = 0; level < depth; ++level) {
    const mlir::Location operand =
        mlir::FusedLoc::get(&context, {at}, mlir::StringAttr::get(&context, "operand " + llvm::Twine(level)));
    at = mlir::FusedLoc::get(&context, {at, operand}, mlir::StringAttr::get(&context, "rule " + llvm::Twine(level)));
  }
  return at;
}

// Each distinct location is read once: where no file location is under an origin the whole of it is read, and that is
// its 2·depth + 1 locations, at every depth of a ladder; with a file location beside it, that one is found after them.
TEST(ShownLocation, AnOriginSharedAtEveryLevelIsReadOncePerLocation) {
  mlir::MLIRContext context;
  const mlir::Location nowhere = mlir::UnknownLoc::get(&context);
  const mlir::FileLineColLoc file = mlir::FileLineColLoc::get(&context, "written.mb", 3, 7);
  for (const std::size_t depth : {1U, 8U, 64U, 512U, 4096U}) {
    const mlir::Location deep = rewritten(context, nowhere, depth);
    const ShownLocation none = shownLocation(deep);
    EXPECT_FALSE(none.file.has_value());
    EXPECT_EQ(none.read, (2 * depth) + 1) << depth;
    const ShownLocation after =
        shownLocation(mlir::FusedLoc::get(&context, {deep, file}, mlir::StringAttr::get(&context, "last")));
    ASSERT_TRUE(after.file.has_value());
    EXPECT_EQ(*after.file, file);
    EXPECT_EQ(after.read, (2 * depth) + 3) << depth;
  }
}

// The first file location in the order of the parts is the one shown, through a name and a fused location.
TEST(ShownLocation, TheFirstFileLocationInOrderIsShown) {
  mlir::MLIRContext context;
  const mlir::FileLineColLoc first = mlir::FileLineColLoc::get(&context, "first.mb", 1, 2);
  const mlir::FileLineColLoc second = mlir::FileLineColLoc::get(&context, "second.mb", 5, 6);
  const mlir::Location named = mlir::NameLoc::get(mlir::StringAttr::get(&context, "a name"), first);
  const mlir::Location inner = mlir::FusedLoc::get(&context, {mlir::UnknownLoc::get(&context), named}, {});
  const ShownLocation shown = shownLocation(mlir::FusedLoc::get(&context, {inner, second}, {}));
  ASSERT_TRUE(shown.file.has_value());
  EXPECT_EQ(*shown.file, first);
  EXPECT_EQ(shownLocation(second).read, 1U);
}

// A compilation's warning and error at an origin 200 rewrites deep are rendered as those at its file location are,
// a note with them: read as a tree the origin has 2^200 paths.
TEST(ShownLocation, ACompilationRendersADiagnosticAtADeepOriginAsAtItsFileLocation) {
  const auto rendered = [](std::size_t depth) {
    compiler::detail::Compilation compilation(math::Budget{});
    auto program = compilation.read(kProgram);
    if (!program.has_value()) {
      return program.error();
    }
    const mlir::Location at = rewritten(*program->getContext(), program->getLoc(), depth);
    mlir::emitWarning(at) << "a warning at an origin";
    mlir::emitError(at).attachNote(at) << "its note";
    return compilation.collected();
  };
  const std::string flat = rendered(0);
  EXPECT_NE(flat.find("warning: a warning at an origin"), std::string::npos) << flat;
  EXPECT_NE(flat.find("note: its note"), std::string::npos) << flat;
  EXPECT_EQ(rendered(200), flat);
}

} // namespace
} // namespace marble
