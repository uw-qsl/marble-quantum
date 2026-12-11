#pragma once

// The analysis behind --marble-obligations (marble/Transforms/Obligations.h): the walk over a program's formulas that
// finds the sites and their path conditions (ObligationsProgram.cpp, ObligationsWalk.cpp; held as shared paths, which
// the report's guards table lists, in ObligationsGuardTable.cpp), the proofs
// (ObligationsGuards.cpp from the path, ObligationsFacts.cpp from the site's own facts, ObligationsProve.cpp the
// decision) and the witness search (ObligationsWitness.cpp and ObligationsSearch.h). Internal to lib/Transforms.

#include <cctype>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/ImmutableSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"

#include "marble/Transforms/Obligations.h"
#include "marble/math/Canonical.h"
#include "marble/math/Decide.h"
#include "marble/math/ExactExpr.h"
#include "marble/math/Interval.h"
#include "marble/math/Rewrite.h"
#include "marble/math/TraversalFrame.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/Support/Allocator.h"

namespace marble::obligations {

// Whether e is the integer literal `value`.
inline bool isInteger(const math::Formulas &formulas, math::ExprId e, std::int64_t value) {
  const math::Formula &f = math::node(formulas, e);
  return f.op == math::FormulaOp::integer && f.number == math::Rational(value);
}

// Whether a formula's text names `name`, whole.
inline bool mentions(std::string_view text, std::string_view name) {
  const auto word = [](char c) { return std::isalnum(static_cast<unsigned char>(c)) != 0 || c == '_'; };
  for (std::size_t at = text.find(name); at != std::string_view::npos; at = text.find(name, at + 1)) {
    const std::size_t end = at + name.size();
    if ((at == 0 || !word(text[at - 1])) && (end == text.size() || !word(text[end]))) {
      return true;
    }
  }
  return false;
}

// Whether `holds` is true of e or of a formula under it, each read once.
template <typename Holds> bool anyFormula(const math::Formulas &formulas, math::ExprId e, Holds holds) {
  llvm::DenseSet<std::uint32_t> seen;
  std::vector<math::ExprId> todo{e};
  while (!todo.empty()) {
    const math::ExprId x = todo.back();
    todo.pop_back();
    if (seen.insert(x.value()).second) {
      const math::Formula &f = math::node(formulas, x);
      if (holds(f)) {
        return true;
      }
      todo.insert(todo.end(), f.args.begin(), f.args.end());
    }
  }
  return false;
}

// Whether an operation makes a closed number of numbers: the numbers and the number functions; a variable, a
// parameter, a const, a lookup, a condition or an integer operation does not (ObligationsData.cpp).
bool isNumberOperation(math::FormulaOp op);

using ClosedNumbers = llvm::DenseMap<std::uint32_t, std::optional<math::ExprId>>;
using AvailableNumberLeaf = llvm::function_ref<bool(const math::Formula &)>;
using ClosedNumberRead = llvm::function_ref<std::expected<math::ExprId, math::Error>(
    math::ExprId, const math::Formula &, llvm::ArrayRef<math::ExprId>)>;
std::expected<std::optional<math::ExprId>, math::Error> readClosedNumber(const math::Formulas &formulas,
                                                                         math::ExprId root, ClosedNumbers &known,
                                                                         AvailableNumberLeaf isAvailableLeaf,
                                                                         ClosedNumberRead read = {});

// Whether a convention's operand must not be 0, where the others' must be at least 0.
inline bool mustNotBeZero(Convention c) {
  return c == Convention::zeroDenominator || c == Convention::logZero || c == Convention::divZero ||
         c == Convention::modZero || c == Convention::phaseZero;
}

// Whether e is the literal 1 or -1, whose every power is an integer.
inline bool isUnit(const math::Formulas &formulas, math::ExprId e) {
  const math::Formula &f = math::node(formulas, e);
  return isInteger(formulas, e, 1) || isInteger(formulas, e, -1) ||
         (f.op == math::FormulaOp::neg && isInteger(formulas, f.args[0], 1));
}

// A site, the same in an analysis with the values given and one without them: its path condition read from the
// analysis's own guards table.
using SiteKey = std::tuple<mlir::Operation *, Convention, std::string, std::vector<std::string>>;
inline SiteKey keyOf(const Obligation &o, std::span<const Guard> guards) {
  return {o.op, o.convention, o.site, pathCondition(guards, o.innermostGuard)};
}

// The domain the obligations are decided on (ObligationsProgram.cpp), and each witnessed error's advice
// (ObligationsSuggest.cpp).
std::string checkedDomain(ProgramOp program, const Options &options);
void suggest(ProgramOp program, const Options &options, const Policy &policy, Analysis &found);

// A set of ids (of guards, of polynomials) shared between the paths that extend one another: adding to it keeps the old
// set, in time logarithmic in its size (LLVM's persistent AVL tree).
using SharedIds = llvm::ImmutableSet<std::uint32_t>;

// A path condition held once however many sites share it: its innermost guard and the path it sits within. Paths are
// interned (Analyzer::extended), so the paths a walk builds form one tree, equal paths are one node, and what is asked
// of a path is answered along that tree, once per node: the report's guards table, whether a guard is on the path, the
// differences its comparisons rule out. [N != 7] then [N != 6] is {[N != 6], within {[N != 7], within none}}, depth 2.
struct SharedPath {
  math::ExprId guard;
  const SharedPath *within;
  std::uint32_t depth; // the guards of the path
  SharedIds guards;    // the guards of the path, as a set
};

// The guards of `path`, outermost first: what a proof that needs every guard of a site reads (its assumptions, its
// witness search), in time linear in the path.
std::vector<math::ExprId> guardsOf(const SharedPath *path);

// A site found: where, what and under which conditions, before it is decided.
struct Site {
  Convention convention = Convention::zeroDenominator;
  mlir::Operation *op = nullptr;
  math::ExprId node;                  // the site's formula
  std::vector<math::ExprId> operands; // by convention: [d], [k], [exponent, base], [k, e], or a lookup's arguments
  std::string table;                  // a lookup's table
  const SharedPath *path = nullptr;   // brackets that must hold, one each, shared (guardsOf lists them)
  math::Scope scope;                  // the variables of the formula and of the guards that reach it
  // the part of `path` the scales around its operation give (placeScaleGuards), and the scope it was placed under: the
  // site's own before the formula's binders opened, the same for every site of the operation's formula
  const SharedPath *scalePath = nullptr;
  std::uint32_t scalePathScope = 0;
};

class Analyzer {
public:
  Analyzer(ProgramOp program, Options options) : program_(program), options_(std::move(options)) {}
  mlir::FailureOr<Analysis> run();
  [[nodiscard]] std::uint64_t pathGuards() const { return pathGuards_; }
  [[nodiscard]] std::uint64_t pathSteps() const { return pathSteps_; }
  [[nodiscard]] std::uint64_t guardTableSteps() const { return guardTableSteps_; }
  [[nodiscard]] std::uint64_t pathReads() const { return pathReads_; }
  [[nodiscard]] std::uint64_t mathSteps() const { return ctx_ != nullptr ? ctx_->work_spent() : 0; }

private:
  // ObligationsProgram.cpp
  mlir::LogicalResult setup();
  mlir::LogicalResult declare();
  mlir::FailureOr<std::vector<math::PolyId>> extents(ShapeType shape);
  mlir::LogicalResult walkTerms();
  // ObligationsScaleGuards.cpp: the brackets of the scales every use of op's matrix goes through, each placed in scope
  // at a site in `scope` (a scale inside a sum that the site is outside of reads its binder under a fresh variable,
  // which the witness search chooses): where one is false, the matrix is multiplied by 0. The guards are a shared path;
  // the binders they rename are a list shared the same way, innermost first, each once.
  struct RenamedBinder {
    mlir::Operation *binder;
    const RenamedBinder *outer;
  };
  struct ScaleGuards {
    const SharedPath *guards = nullptr;
    const RenamedBinder *renamed = nullptr;
  };
  ScaleGuards appendScaleGuards(ScaleGuards outer, llvm::ArrayRef<math::ExprId> added,
                                llvm::ArrayRef<mlir::Operation *> renamed);
  const RenamedBinder *withBinders(const RenamedBinder *outer, llvm::ArrayRef<mlir::Operation *> binders);
  // The renamed binders, outermost first.
  llvm::SmallVector<mlir::Operation *, 2> bindersOf(const RenamedBinder *renamed);
  Traversal<mlir::FailureOr<ScaleGuards>> scaleGuards(mlir::Operation *op, mlir::Region *scope);
  // The site's path from the guards of its operation's matrix, and the fresh variables its guards read in its scope.
  mlir::LogicalResult placeScaleGuards(Site &site);
  mlir::FailureOr<std::vector<math::ExprId>> scaleCondition(ScaleOp scale);
  mlir::FailureOr<math::ExprId> guardAt(mlir::Region *scope, ScaleOp scale, math::ExprId guard,
                                        llvm::SmallVectorImpl<mlir::Operation *> &renamed);
  mlir::FailureOr<const SharedPath *> joinedGuards(llvm::ArrayRef<const SharedPath *> uses);
  // The longest path both extend (their last common node), walking only what they do not share.
  const SharedPath *commonPath(const SharedPath *a, const SharedPath *b);
  llvm::DenseSet<std::uint32_t> unwritten_; // the guards scales imply: that a factor is not 0
  [[nodiscard]] std::expected<math::ExprId, math::Error> made(const math::Formula &f) const {
    return math::formula(*formulas_, f, dialect_->getBudget());
  }
  // ObligationsWalk.cpp
  Traversal<mlir::LogicalResult> visit(Site &frame, math::ExprId e);
  Traversal<mlir::LogicalResult> visitProduct(Site &frame, std::span<const math::ExprId> factors);
  void record(const Site &frame, Convention convention, math::ExprId node, std::vector<math::ExprId> operands,
              std::string table = {});
  Traversal<mlir::FailureOr<bool>> bitSite(Site &frame, math::ExprId e);
  bool hasSites(math::ExprId e);
  [[nodiscard]] mlir::FailureOr<std::vector<math::ExprId>> bracketsOf(math::ExprId e);
  const SharedPath *joined(const SharedPath *path, std::span<const math::ExprId> more);
  mlir::FailureOr<math::ExprId> negated(math::ExprId bracket);
  Traversal<mlir::LogicalResult> openBinder(Site &frame, math::ExprId e);
  // The program's own failure: a refusal while reading it.
  mlir::LogicalResult fail(const math::Error &error);
  template <class T> mlir::FailureOr<T> refuse(const std::expected<T, math::Error> &value) {
    return value.has_value() ? mlir::FailureOr<T>(*value) : (void(fail(value.error())), mlir::FailureOr<T>());
  }
  // ObligationsGuardTable.cpp: the shared paths, and the report's guards table they are listed in.
  // `path` with `guard` inside it, the one node of that path.
  const SharedPath *extended(const SharedPath *path, math::ExprId guard);
  // `path` with `guards` inside it, in order (the guards a join appended).
  const SharedPath *extended(const SharedPath *path, std::span<const math::ExprId> guards);
  // The index in the guards table of the innermost guard of `path` the program wrote (none: no such guard), entering
  // what the table lacks; each node is read once over the whole analysis, so the table's work is linear in the nodes.
  std::optional<std::size_t> innermostGuard(const SharedPath *path);
  // The table's entry for a guard written `text` within the entry `within`, the same entry for the same pair.
  std::size_t guardEntry(std::optional<std::size_t> within, std::string text);

  llvm::BumpPtrAllocator scaleGuardPaths_;
  // The shared sets, made before and released after everything that holds one.
  SharedIds::Factory sharedIds_{/*canonicalize=*/false};
  // The shared paths, interned by (the path a guard sits within, the guard).
  llvm::SpecificBumpPtrAllocator<SharedPath> sharedPathStorage_;
  llvm::DenseMap<std::pair<const SharedPath *, std::uint32_t>, const SharedPath *> sharedPaths_;
  // The report's guards table; each shared path listed, by the index of its innermost guard the program wrote; the
  // entries within none, and the entries within each entry, by text (each guard listed once within its outer one).
  std::vector<Guard> guards_;
  llvm::DenseMap<const SharedPath *, std::optional<std::size_t>> listedPaths_;
  llvm::StringMap<std::size_t> outermostGuards_;
  std::vector<llvm::StringMap<std::size_t>> guardsWithin_;
  std::uint64_t guardTableSteps_ = 0; // shared paths looked at to list them (a statistic)
  // The scopes the sites are read under, each once by value, and guardedBy's index per (node, scope).
  std::vector<math::Scope> scopes_;
  llvm::DenseMap<std::uint64_t, llvm::SmallVector<std::uint32_t, 1>> scopesByHash_;
  llvm::DenseMap<std::pair<const SharedPath *, std::uint32_t>, SharedIds> ruledOut_;
  llvm::DenseMap<std::pair<mlir::Region *, mlir::Operation *>, ScaleGuards> scaleGuards_;
  llvm::DenseMap<mlir::Operation *, std::vector<math::ExprId>> scaleConditions_;
  llvm::DenseMap<mlir::Operation *, std::size_t> binderNumbers_;
  // A sum's binder read outside the sum: its fresh variable and the scope entry that declares it (guardAt).
  struct BinderAlias {
    math::ExprId variable;
    math::Scope::Variable declared;
  };
  llvm::DenseMap<const mlir::Operation *, BinderAlias> binderAliases_;

  // ObligationsProve.cpp
  std::expected<Obligation, math::Error> decide(const Site &site);
  std::string bandOf(const Site &site);
  std::string writableGuard(const Site &site, const std::string &requirement);
  std::vector<std::string> endsOf(const Site &site);

  // ObligationsGuards.cpp
  // The guards of the site's path, outermost first, for a proof that tries every one of them (its assumptions, its
  // witness search): read whole, counted in pathReads_.
  std::vector<math::ExprId> wholePath(const Site &site);
  std::expected<bool, math::Error> provedNonneg(const Site &site, math::ExprId e);
  bool guardedBy(const Site &site, math::ExprId d);
  // The id of a scope, the same for equal scopes (scopes_ holds the scope of an id).
  std::uint32_t scopeKey(const math::Scope &scope);
  // The differences a - b and b - a that the comparisons of the guards of `path` below `outermost` rule out (a != b,
  // a < b, a > b, a conjunction's parts), under the scope `key`, added to `outer` (those of `outermost`'s): guardedBy's
  // index, made once per (node, scope) along the shared paths.
  SharedIds ruledOut(const SharedPath *path, const SharedPath *outermost, SharedIds outer, std::uint32_t key);

  // The polynomials the path condition makes >= 0 (a < b gives b - a - 1), and whether q >= 0 follows from one of them.
  std::vector<math::PolyId> assumptions(const Site &site);
  std::expected<bool, math::Error> followsFromThePath(const Site &site, math::PolyId q);

  // ObligationsFacts.cpp
  enum class Nonzero : std::uint8_t { yes, no, unknown, data };
  // The exact expressions of closed values (consts' values, closed operands), made when first asked.
  std::unique_ptr<math::ExactExprs> exact_;
  // A closed value as its exact value decides it: 0, a real value's sign, nonzero and not real, nonzero (whether it
  // is real undecided), or undecided. The one decider of every question about a closed value (nonzero, provedNonneg,
  // reachedByValue, and the const values used by the site); one a budget cut short is that budget's refusal, never an
  // answer.
  enum class Exactly : std::uint8_t { zero, positive, negative, nonreal, nonzero, undecided };
  std::map<std::uint32_t, Exactly> exactly_; // by formula: each closed value decided once
  // Whether e is a closed number: a number operation at every node, so the same value at every point; each formula
  // node read once however many sites share it. With `parameters`, a parameter is allowed too: e is closed once the
  // parameters' values are written in (a witness point's).
  ClosedNumbers closed_;
  ClosedNumbers closedAtPoint_;
  bool closedNumber(math::ExprId e, bool parameters = false);
  std::expected<Exactly, math::Error> exactly(math::ExprId closed);
  // Its answer to "is it not 0": yes, no or unknown.
  std::expected<Nonzero, math::Error> exactlyNonzero(math::ExprId closed);
  std::expected<Nonzero, math::Error> nonzero(const Site &site, math::ExprId e);
  // The site with its closed operands written as their exact values where those reach its convention (0 for a
  // denominator, a 0 base under a negative exponent), so that the witness search reads them; none otherwise.
  std::expected<std::optional<Site>, math::Error> reachedByValue(const Site &site);
  // nonzero's step on the shared frames: formulas nested at any depth.
  Traversal<std::expected<Nonzero, math::Error>> nonzeroStep(const Site &site, math::ExprId e);
  std::expected<bool, math::Error> provedNonzero(const Site &site, math::ExprId e);
  std::expected<bool, math::Error> fitsBelow(const Site &site, math::PolyId bound, math::ExprId e);
  std::expected<bool, math::Error> indicesInside(const Site &site, const math::Table &table,
                                                 std::span<const math::ExprId> indices);
  std::expected<bool, math::Error> provedPosition(const Site &site);
  std::expected<bool, math::Error> provedLookup(const Site &site);

  // ObligationsWitness.cpp
  std::expected<std::optional<Witness>, math::Error> witness(const Site &site, std::string &why);

  // Shared.
  // A formula as the program writes it, for the report and the messages.
  [[nodiscard]] std::string text(math::ExprId e) const {
    return math::source_text(*formulas_, e, dialect_->getBudget(), shown_);
  }
  std::expected<math::PolyId, math::Error> canon(const Site &site, math::ExprId e);
  std::expected<math::PolyId, math::Error> canon(const math::Scope &scope, math::ExprId e);
  // ObligationsData.cpp
  std::expected<math::ExprId, math::Error> data(math::ExprId e);
  // data's step on the shared frames: formulas nested at any depth.
  Traversal<std::expected<math::ExprId, math::Error>> dataStep(math::ExprId e);
  std::expected<math::ExprId, math::Error> lookupAsSum(const math::Formula &rebuilt, TableOp op);
  // The range of e with the data given.
  std::expected<std::optional<math::Interval>, math::Error> rangeOf(const Site &site, math::ExprId e);

  ProgramOp program_;
  const Options options_; // a copy, so that no caller's options must outlive the analysis
  MarbleDialect *dialect_ = nullptr;
  math::Formulas *formulas_ = nullptr;
  std::unique_ptr<math::Context> own_;
  math::Context *ctx_ = nullptr;
  std::vector<Site> sites_;
  std::map<std::string, mlir::Operation *> tables_;
  // the domain's irregular constraints (domainConstraints that the minima do not imply), each as a room e − bound,
  // at least 0 on the domain: Range (a − b)'s a − b − 1, Range (2^(a − b) + 1)'s a − b
  std::vector<math::PolyId> rooms_;
  std::uint64_t opened_ = 0;
  std::uint64_t open_ = 0; // the formula binders open around the node being walked: the level of the next
  // Every name the program gives a variable (comprehensions' and families'): an opened binder's name is none of them
  // and no other opened binder's, so it can never clash with a variable of a later comprehension.
  std::set<std::string> written_;
  // The displayed names of variables introduced for formula binders (`sum#1`) or scale guards (`q#2`).
  math::VariableNames shown_;
  std::uint64_t pathGuards_ = 0; // guards built into paths, each once however shared (a statistic)
  std::uint64_t pathSteps_ = 0;  // guards looked at to build and index them: the work of the paths (a statistic)
  std::uint64_t pathReads_ = 0;  // guards read by the proofs that need a site's whole path (a statistic)
  std::map<std::uint32_t, math::ExprId> dataMemo_;
  std::unordered_map<std::uint32_t, bool> sitesBelow_;                   // hasSites
  llvm::DenseSet<std::pair<std::uint32_t, const SharedPath *>> visited_; // the formulas walked in this term, by path
};

} // namespace marble::obligations
