#pragma once

#include <map>
#include <optional>
#include <set>
#include <string_view>
#include <utility>
#include <vector>

#include "Saturate/Seed.h"
#include "Saturate/ZeroClasses.h"
#include "marble/compiler/Report.h"
#include "marble/math/TraversalFrame.h"
#include "llvm/ADT/STLFunctionalExtras.h"

namespace marble::saturate {

// Publishes exploration alternatives into a seeded graph and records any incomplete attempts.
class Exploration {
public:
  Exploration(Seeded &seeded, compiler::Report &report);

  [[nodiscard]] bool atNodeLimit() const;
  void reportNodeLimit() const;
  [[nodiscard]] Seeded &seeded() const { return seeded_; }

  // Run one rule at one node. A meter cut is recorded and visiting continues.
  mlir::LogicalResult attempt(std::string_view rule, llvm::function_ref<mlir::LogicalResult()> body);

  // Import children first, up to the graph limit. When the limit is reached, imported subterms remain in the graph.
  mlir::FailureOr<ClassId> add(normalize::TermId term, const normalize::Env &env);
  mlir::LogicalResult addTo(ClassId cls, normalize::TermId term, const normalize::Env &env);
  mlir::LogicalResult addNormalized(normalize::TermId term, const normalize::Env &env);
  mlir::LogicalResult addPieces(normalize::TermId term, const normalize::Env &env, std::size_t firstBuilt = 0);

  // The member a rule's right side, published into owner's class, adds, if any (Exploration.cpp, "One value, a bounded
  // number of members"): the right side, or the right side spelled without its parts proved zero. Asked before
  // anything of it is imported. What it proves on the way is recorded.
  mlir::FailureOr<std::optional<normalize::TermId>> adds(ClassId owner, normalize::TermId right,
                                                         const normalize::Env &env);
  // Every member that holds a class proved zero since the last call gains, once, its spelling without the zero part
  // (unless a member has that value already). Whether any member was added or any class joined.
  mlir::FailureOr<bool> dropZeroParts();
  // After two classes joined, keep surviving: a member that now holds its own class proves the rest of it zero.
  void joined(ClassId keep, ClassId gone);

private:
  // A matrix read as a combination of the classes of its parts: its sums and rational scales opened, every other part
  // one class, or a part not in the graph yet.
  struct Reading {
    Combination parts;      // classes found, each with its coefficient, none 0
    math::Rational own;     // the coefficient of the owner class among the parts
    bool fresh = false;     // a part not in the graph yet
    bool dropped = false;   // a part decided zero was left out of parts: the right side holds it in a spelling
    bool cancelled = false; // a recorded zero group held: its spelling is not rebuilt
    bool netted = false;    // parts of total 0 were left out of parts (x written with +1 and -1)
    [[nodiscard]] bool cancels() const { return cancelled || netted; }
    std::size_t occurrences = 0; // the parts as written, each time it is written
  };
  void read(normalize::TermId term, const normalize::Env &env, std::optional<ClassId> owner,
            const math::Rational &coefficient, Reading &out, bool root);
  static void accumulate(const Reading &part, const math::Rational &coefficient, Reading &out);
  // The walks below run on the shared frames (marble/math/TraversalFrame.h): a term is as deep as the user's program.
  Traversal<bool> readStep(normalize::TermId term, normalize::Env env, std::optional<ClassId> owner,
                           math::Rational coefficient, Reading &out, bool root);
  Traversal<const Reading *> readPartStep(normalize::TermId term, normalize::Env env, std::optional<ClassId> owner,
                                          bool root, std::map<std::uint32_t, Reading> &known);
  void settle(Reading &reading) const;
  mlir::FailureOr<std::optional<normalize::TermId>> addsAMember(ClassId owner, normalize::TermId right,
                                                                const normalize::Env &env);
  // t spelled without its parts proved zero (a summand dropped, a factor's summands dropped); nullopt when t is zero.
  mlir::FailureOr<std::optional<normalize::TermId>>
  withoutZeroParts(normalize::TermId t, const normalize::Env &env, bool root,
                   std::map<std::uint32_t, std::optional<normalize::TermId>> &known);
  Traversal<mlir::FailureOr<std::optional<normalize::TermId>>>
  withoutZeroPartsStep(normalize::TermId t, normalize::Env env, bool root,
                       std::map<std::uint32_t, std::optional<normalize::TermId>> &known);
  const Reading &memberReading(NodeId member);
  // A product (⊗ or @) whose factors read as c_k·X_k, one class each: the class of the product of the X_k, where the
  // graph holds it, and ∏ c_k. Otherwise nullopt.
  void productFactors(normalize::TermId t, const normalize::Env &env, normalize::Kind kind, math::Rational &coefficient,
                      llvm::SmallVectorImpl<std::pair<normalize::TermId, normalize::Env>> &factors);
  Traversal<std::optional<std::pair<ClassId, math::Rational>>> productOfFactorClassesStep(normalize::TermId t,
                                                                                          normalize::Env env);

  Seeded &seeded_;
  compiler::Report &report_;
  std::size_t seedNodes_;
  std::size_t zerosSwept_ = 0; // of seeded_.zeroLog
  std::uint64_t nodeLimit_;
  std::set<compiler::UnfinishedAttempt> reportedAttempts_;
  std::vector<std::optional<Reading>> memberReadings_; // by node, its parts as imported (found when read)
};

} // namespace marble::saturate
