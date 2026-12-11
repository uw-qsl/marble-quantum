#include "Normalize/Declarations/Matching.h"

#include "marble/Support/Check.h"
#include "marble/math/Formula.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/Support/SaveAndRestore.h"

namespace marble::normalize::declaration {
namespace {

struct Subject {
  TermId term;
  Env env;
};

llvm::SmallVector<Subject> subjectsOf(const Matrix &root, const Scope &scope) {
  llvm::SmallVector<Subject> subjects;
  for (const auto term : FrameworkAccess::expression(root)->matrices) {
    const auto &lexical = FrameworkAccess::expression(root)->environment;
    const auto &env = lexical ? *lexical : scope.env;
    const auto choices = scope.matrixChoices ? scope.matrixChoices(term, env) : nullptr;
    if (choices) {
      choices->forEachInOrder([&](TermId choice) { subjects.push_back({.term = choice, .env = env}); });
    } else {
      subjects.push_back({.term = term, .env = env});
    }
  }
  return subjects;
}

// Whether the rule may read every term `body` holds now (readOperand): finding a pattern inside one reads it.
bool readsWhatItHolds(Scope &scope, const Matrix &body) {
  return llvm::all_of(FrameworkAccess::expression(body)->matrices,
                      [&](TermId term) { return readOperand(scope, term, ReadFor::anything); });
}

bool allRequiredPartsBound(const Scope &scope) {
  for (const auto &weak : scope.bindings) {
    if (const auto placeholder = weak.lock(); placeholder && placeholder->form == Form::formula &&
                                              (!placeholder->conditions.empty() || !placeholder->readings.empty()) &&
                                              placeholder->boundFormulas().empty() && !placeholder->index) {
      return false;
    }
  }
  return true;
}

struct Replaced {
  bool matched;
  TermId term;
  bool equivalent = true;
  std::optional<math::ExprId> factor;

  [[nodiscard]] mlir::FailureOr<TermId> scaled(Build &build) const {
    return factor ? build.scale(*factor, term) : mlir::FailureOr<TermId>(term);
  }
};

mlir::FailureOr<Replaced> readOccurrence(Build &build, const Scope &outer, const Subject &subject,
                                         const Matrix &pattern, const Matrix *replacement) {
  Scope scope{.queries = build.queries(),
              .term = subject.term,
              .env = subject.env,
              .workReason = outer.workReason,
              .reduce = outer.reduce,
              .matrixChoices = outer.matrixChoices};
  const llvm::SaveAndRestore active(FrameworkAccess::currentScope(), &scope);
  const llvm::scope_exit reset([&] { static_cast<void>(scope.releaseBindings()); });
  const bool found = matches(scope, pattern, [&] { return allRequiredPartsBound(scope); });
  if (scope.failed) {
    return mlir::failure();
  }
  if (!found || !replacement) {
    return Replaced{.matched = found, .term = subject.term};
  }
  MARBLE_CHECK(right, write(build, scope, *replacement));
  if (!outer.publishEquivalent || *right == subject.term) {
    return Replaced{.matched = true, .term = *right, .equivalent = *right == subject.term};
  }
  // Compare two spellings of a scaled entry by comparing their entries in the same scope.
  const auto &original = build.terms().at(subject.term);
  const auto &changed = build.terms().at(*right);
  if (original.kind == Kind::comp && changed.kind == Kind::scale) {
    const auto &body = build.terms().at(changed.operands.front());
    if (body.kind == Kind::comp && body.type == original.type && body.row == original.row && body.col == original.col) {
      MARBLE_CHECK(entry, build.product({changed.formula, body.formula}));
      MARBLE_CHECK(equal, scope.queries.equal(original, scope.env, original.formula, *entry));
      if (*equal) {
        return Replaced{.matched = true, .term = changed.operands.front(), .factor = changed.formula};
      }
    }
  }
  return Replaced{.matched = true, .term = *right, .equivalent = false};
}

mlir::FailureOr<Replaced> matrixOccurrences(Build &build, const Scope &scope, Subject subject, const Matrix &pattern,
                                            const Matrix *replacement) {
  using Key = std::pair<std::uint32_t, std::size_t>;
  const auto keyOf = [&](TermId term, const Env &env) {
    const auto key = build.queries().irreducibleKey(term, env);
    return Key(key.term, key.environment);
  };
  struct Visit {
    Subject subject;
    Key key;
    std::optional<OperandEnvs> operandEnvs;
    llvm::SmallVector<TermId> operands;
    llvm::SmallVector<math::ExprId> factors;
    bool checked = false;
    bool childrenEquivalent = true;
  };
  const auto &queries = build.queries();
  const auto root = keyOf(subject.term, subject.env);
  llvm::SmallVector<Visit> pending{{.subject = std::move(subject), .key = root}};
  llvm::DenseMap<Key, Replaced> finished;
  while (!pending.empty()) {
    auto &visit = pending.back();
    if (!visit.checked) {
      visit.checked = true;
      MARBLE_CHECK(read, readOccurrence(build, scope, visit.subject, pattern, replacement));
      if (read->matched) {
        if (!replacement) {
          return *read;
        }
        finished.try_emplace(visit.key, *read);
        pending.pop_back();
        continue;
      }
    }
    const auto &term = queries.terms().at(visit.subject.term);
    if (visit.operands.size() < term.operands.size()) {
      if (!visit.operandEnvs) {
        visit.operandEnvs.emplace(queries.terms(), term, visit.subject.env);
      }
      const auto position = visit.operands.size();
      const auto operand = term.operands[position];
      auto env = visit.operandEnvs->at(position);
      const auto key = keyOf(operand, env);
      if (const auto known = finished.find(key); known != finished.end()) {
        const auto &child = known->second;
        const bool canLift = term.kind == Kind::matmul || term.kind == Kind::kron || term.kind == Kind::scale;
        const bool lift = canLift && child.factor.has_value();
        if (lift) {
          visit.factors.push_back(*child.factor);
        }
        MARBLE_CHECK(writtenOperand, lift ? mlir::FailureOr<TermId>(child.term) : child.scaled(build));
        visit.operands.push_back(*writtenOperand);
        visit.childrenEquivalent &= known->second.equivalent;
      } else {
        pending.push_back({.subject = {.term = operand, .env = std::move(env)}, .key = key});
      }
      continue;
    }

    const bool changed = !visit.factors.empty() || !std::ranges::equal(visit.operands, term.operands);
    auto right = visit.subject.term;
    if (changed) {
      auto rewritten = term;
      rewritten.operands.assign(visit.operands.begin(), visit.operands.end());
      MARBLE_CHECK(made, build.terms().make(std::move(rewritten)));
      right = *made;
    }
    std::optional<math::ExprId> factor;
    if (!visit.factors.empty()) {
      MARBLE_CHECK(product, build.product(visit.factors));
      factor = *product;
    }
    finished.try_emplace(
        visit.key,
        Replaced{.matched = changed, .term = right, .equivalent = visit.childrenEquivalent, .factor = factor});
    pending.pop_back();
  }
  return finished.find(root)->second;
}

} // namespace

bool contains(const Matrix &body, const Matrix &pattern) {
  auto *scope = scopeOf(FrameworkAccess::expression(body));
  if (!scope || !readsWhatItHolds(*scope, body)) {
    return false;
  }
  Build build(scope->queries);
  for (auto &subject : subjectsOf(body, *scope)) {
    const auto found = scope->answer(matrixOccurrences(build, *scope, std::move(subject), pattern, nullptr));
    if (!found || found->matched) {
      return found.has_value();
    }
  }
  return false;
}

Matrix substitute(const Matrix &body, const Matrix &pattern, const Matrix &replacement) {
  auto *scope = scopeOf(FrameworkAccess::expression(body));
  if (!scope) {
    return body;
  }
  if (!readsWhatItHolds(*scope, body)) {
    return {};
  }
  Build build(scope->queries);
  std::optional<TermId> result;
  for (auto &subject : subjectsOf(body, *scope)) {
    const auto anchor = subject.term;
    const auto env = subject.env;
    const auto rewritten = scope->answer(matrixOccurrences(build, *scope, std::move(subject), pattern, &replacement));
    if (!rewritten) {
      return {};
    }
    if (rewritten->matched) {
      auto scaled = scope->answer(rewritten->scaled(build));
      if (!scaled) {
        return {};
      }
      if (rewritten->equivalent && scope->publishEquivalent && *scaled != anchor) {
        if (scope->reduce) {
          const auto normal = scope->answer(scope->reduce(rewritten->term, env));
          if (!normal) {
            return {};
          }
          if (rewritten->factor) {
            if (mlir::failed(scope->publishEquivalent(rewritten->term, *normal, env))) {
              scope->failed = true;
              return {};
            }
          } else {
            scaled = *normal;
          }
        }
        if (mlir::failed(scope->publishEquivalent(anchor, *scaled, env))) {
          scope->failed = true;
          return {};
        }
      }
      if (!result) {
        result = *scaled;
      }
      if (!scope->publishEquivalent) {
        break;
      }
    }
  }
  if (!result) {
    return body;
  }
  Matrix term = readMatrix(*scope, *result);
  FrameworkAccess::expression(term)->environment = FrameworkAccess::expression(body)->environment;
  return term;
}

} // namespace marble::normalize::declaration
