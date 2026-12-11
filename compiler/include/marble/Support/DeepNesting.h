#pragma once

// MLIR's parser, verifier, printer and walks call themselves once per level of nesting (a region inside a region, an
// attribute or a type inside another), and so does the freeing of an operation's regions: a program nested a few
// thousand levels deep would end the process on an ordinary thread's stack. So each compilation runs on a thread of its
// own whose stack is sized from the deepest nesting of its text, which one pass over the text finds: the room the work
// takes at no nesting, and room for each level. Memory follows the depth and no depth is refused; where the system will
// not give a thread that stack, the compilation ends with a located message saying so, and never starts.

#include <cstdint>
#include <expected>
#include <string>
#include <string_view>

#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/StringRef.h"

namespace mlir {
class Operation;
} // namespace mlir

namespace marble {

// The deepest nesting of brackets ({, [, ( and <) in a text of MLIR's syntax, outside its string literals and its
// comments, and the offset of the opening bracket where that depth is first reached: `a {b [c] {d}}` nests 2 deep,
// first at the `[`. The arrow `->` and `>=` close nothing, and a closing bracket with nothing open is passed over, so
// that any text, even one that does not parse, has a nesting.
struct TextNesting {
  std::uint64_t depth = 0;
  std::size_t deepestOffset = 0;
};
TextNesting nestingOf(std::string_view text);

// The stack a thread needs for MLIR's work on a text nested `depth` deep: the stack every compilation had before it ran
// on a thread of its own, and room for MLIR's calls on each level; the largest size where that would overflow.
std::uint64_t stackForNesting(std::uint64_t depth);

// `work` run to its end on a new thread with a stack of at least `bytes`, this thread waiting for it and watching it
// meanwhile (Ctrl-C and the memory net, Support/CompilationWatch.h), and, once the thread is gone after a compilation
// the memory net stopped, asking the allocator to give free memory back; the system's reason where it will not create
// that thread (the stack too large to reserve, threads run out), and `work` not run.
std::expected<void, std::string> runOnThreadWithStack(std::uint64_t bytes, llvm::function_ref<void()> work);

// `work` run to its end on a new thread with the stack MLIR's work on `text` needs (stackForNesting of nestingOf);
// where the system will not give it, the refusal, rendered as MLIR renders an error at the deepest point of the buffer
// named `bufferName`, and `work` not run.
std::expected<void, std::string> runOnStackForNesting(std::string_view text, llvm::StringRef bufferName,
                                                      llvm::function_ref<void()> work);

// The refusal runOnStackForNesting gives where the system will not create a thread with a stack of `bytes` for `text`,
// nested as `nesting` says, for `reason`.
std::string stackRefusal(std::string_view text, llvm::StringRef bufferName, TextNesting nesting, std::uint64_t bytes,
                         std::string_view reason);

// Every operation nested in `root` erased, the innermost first, after every operand among them is dropped: `root` keeps
// its regions and blocks, emptied. Freeing `root` then neither calls itself per level nor walks again what is below
// each level, as MLIR's own freeing does (a region's destructor drops the references of its whole subtree, at every
// level: quadratic in the nesting).
void eraseNestedOperations(mlir::Operation *root);

} // namespace marble
