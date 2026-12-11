// marblec: the compiler as a command. It reads a program of the marble dialect (what `marble core` prints) from a
// file or from stdin, compiles it at the target sizes it is given, and writes report.json and one .qasm per target
// size into a directory; `marble compile` gives the same bytes from the front end.
//
//   marblec [-p n=5 -p n=6 -p m=2] [-c t=0.3] [--strict] [--lenient] [--no-lower] [--cost MODEL] [-o DIR] [FILE]
//
// -p names a parameter's target size (repeat it for several, or write n=5,6; the target sizes are the product), -c a
// const's exact value, --cost the cost model the second headline ranks by (t+r, the default; t@ε; clifford+t@ε).
// The files are named from the target: `m=2,n=5.qasm`. The diagnostics go to stderr; the exit status is 1 if the
// compilation failed (an error, or a warning under --strict) or a file could not be written, 2 for a malformed command
// line or an unreadable input (an unknown cost model, a -p without `=`).

#include <filesystem>
#include <fstream>
#include <string>

#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/raw_ostream.h"

#include "marble/compiler/Entry.h"

namespace {

namespace cl = llvm::cl;

cl::opt<std::string> input(cl::Positional, cl::desc("<file>"), cl::init("-"));
cl::list<std::string> parameters("p", cl::desc("a parameter's target size, n=5 (repeatable; n=5,6 too)"),
                                 cl::value_desc("name=size"));
cl::list<std::string> consts("c", cl::desc("a const's value, an exact decimal, t=0.3 (repeatable)"),
                             cl::value_desc("name=value"));
cl::opt<bool> strict("strict", cl::desc("every warning an error"));
cl::opt<bool> lenient("lenient", cl::desc("every error of the obligations a warning"));
cl::opt<bool> noLower("no-lower", cl::desc("the realization, its costs and its verdicts only: no circuit is written"));
cl::list<std::string> withoutRules("without-rule",
                                   cl::desc("leave an exploration rule out, to measure what it adds (repeatable)"),
                                   cl::value_desc("name"));
cl::opt<std::string> directory("o", cl::desc("the directory of the files (default: the current one)"), cl::init("."),
                               cl::value_desc("DIR"));
cl::opt<std::string> cost("cost",
                          cl::desc("the cost model: t+r (the default), t@ε or clifford+t@ε, ε the accuracy of each "
                                   "rotation's synthesis (1e-10, 1/1024)"),
                          cl::init("t+r"), cl::value_desc("MODEL"));

// name=value, split at the first `=`; false for anything else.
bool split(llvm::StringRef text, std::string &name, std::string &value) {
  const auto [left, right] = text.split('=');
  name = left.str();
  value = right.str();
  return !left.empty() && text.contains('=');
}

int usage(const std::string &message) {
  llvm::errs() << "marblec: " << message << "\n";
  return 2;
}

} // namespace

int main(int argc, const char *const *argv) {
  cl::ParseCommandLineOptions(argc, argv, "marblec: compile a program of the marble dialect to OpenQASM 3\n");
  if (const auto model = marble::compiler::costModel(cost); !model.has_value()) {
    return usage("--cost " + cost + ": " + model.error());
  }
  marble::compiler::CompileRequest request{
      .strict = strict, .exploratory = lenient, .lower = !noLower, .frontier = {}, .cost = cost};
  request.withoutRules.assign(withoutRules.begin(), withoutRules.end());
  for (const std::string &text : parameters) {
    std::string name;
    std::string values;
    if (!split(text, name, values)) {
      return usage("-p " + text + ": expected name=size");
    }
    llvm::SmallVector<llvm::StringRef> sizes;
    llvm::StringRef(values).split(sizes, ',');
    for (const llvm::StringRef size : sizes) {
      request.targets[name].push_back(size.str());
    }
  }
  for (const std::string &text : consts) {
    std::string name;
    std::string value;
    if (!split(text, name, value)) {
      return usage("-c " + text + ": expected name=value");
    }
    request.consts[name] = value;
  }
  llvm::ErrorOr<std::unique_ptr<llvm::MemoryBuffer>> buffer = llvm::MemoryBuffer::getFileOrSTDIN(input);
  if (!buffer) {
    return usage(input + ": " + buffer.getError().message());
  }
  const auto result = marble::compiler::compile((*buffer)->getBuffer(), request);
  if (!result.has_value()) {
    llvm::errs() << result.error() << "\n";
    return 1;
  }
  llvm::errs() << result->diagnostics;
  if (!result->familySizeNote.empty()) {
    llvm::outs() << result->familySizeNote << "\n";
  }
  const std::filesystem::path out = directory.getValue();
  std::error_code error;
  std::filesystem::create_directories(out, error); // the overload that reports, not throws: exceptions are off
  if (error) {
    llvm::errs() << "marblec: cannot create " << out.string() << ": " << error.message() << "\n";
    return 1;
  }
  // Each file is written whole, or the failure is named and the exit status is 1: no failed write passes silently.
  const auto write = [&](const std::filesystem::path &path, const std::string &text) {
    std::ofstream file(path);
    file << text;
    file.close();
    if (!file) {
      llvm::errs() << "marblec: cannot write " << path.string() << "\n";
      return false;
    }
    return true;
  };
  bool written = write(out / "report.json", result->report);
  for (const auto &[name, text] : result->files) { // each size's circuit and its unitary file
    written = write(out / name, text) && written;
  }
  return result->failed || !written ? 1 : 0;
}
