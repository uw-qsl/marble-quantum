#include "Normalize/Declarations/Matching.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/Support/SaveAndRestore.h"

namespace marble::normalize::declaration {
namespace {

Formula conditionFormula() {
  auto *scope = FrameworkAccess::currentScope();
  return scope && scope->conditionFormula ? readFormula(*scope, *scope->conditionFormula) : Formula{};
}

std::optional<llvm::StringRef> nameOf(const Index &index) {
  const auto &bound = FrameworkAccess::expression(index)->index;
  return bound ? std::optional<llvm::StringRef>(bound->name) : std::nullopt;
}

llvm::StringRef nameOf(const Scope &scope, Coordinate coordinate) {
  return static_cast<Axis>(coordinate) == Axis::row ? scope.entry().row : scope.entry().col;
}

bool axesSatisfy(const Formula &formula,
                 llvm::function_ref<bool(const Scope &, llvm::ArrayRef<math::Axis>)> satisfies) {
  auto *scope = scopeOf(FrameworkAccess::expression(formula));
  if (!scope) {
    // A literal cannot depend on an index.
    const auto active = FrameworkAccess::currentScope();
    return active && FrameworkAccess::expression(formula)->literal && satisfies(*active, {});
  }
  const auto value = valueOf(*scope, formula);
  if (!value) {
    return false;
  }
  if (scope->boundEnvironment || scope->comprehension) {
    const auto &environment = scope->boundEnvironment ? *scope->boundEnvironment : scope->env;
    const auto axes = scope->answer(scope->queries.reads(scope->entry(), environment, *value));
    return axes && satisfies(*scope, *axes);
  }
  const auto axes = scope->reads(*value);
  return axes && satisfies(*scope, *axes);
}

bool hasAxis(llvm::ArrayRef<math::Axis> axes, llvm::StringRef name) {
  return llvm::any_of(axes, [&](const math::Axis &axis) { return axis.name == name; });
}

} // namespace

// A requirement's question, asked of one value at a time (each factor an Each may take, in each attempt). The pattern's
// placeholders that hold a value keep it while the question is asked; those the answer fills are emptied again, so
// that the next value is asked on its own and Formula{} stands for any formula every time. Were they kept, a later
// value would be asked whether it is written with the values an earlier one had, and !matches(bracket(Formula{}))
// would accept every bracket after the first.
FormulaCondition matches(const Formula &pattern) {
  return FormulaCondition([pattern] {
    auto *scope = FrameworkAccess::currentScope();
    const auto &expected = FrameworkAccess::expression(pattern);
    if (scope && scope->selectedPart && expected->position) {
      return scope->selectedPart == expected.get();
    }
    if (!scope || !scope->conditionFormula) {
      return matches(conditionFormula(), pattern);
    }
    return matchFormula(*scope, *scope->conditionFormula, pattern, /*retainBindings=*/false);
  });
}

FormulaCondition matches(const Matched<Formula> &part, const Formula &pattern) {
  return FormulaCondition([&part, pattern] { return matches(static_cast<const Formula &>(part), pattern); });
}

FormulaCondition can_be_written_as(const Formula &pattern) {
  return FormulaCondition([pattern] { return can_be_written_as(conditionFormula(), pattern); });
}

FormulaCondition depends_on(FormulaOperand formula, Coordinate coordinate) {
  return FormulaCondition([formula = std::move(formula), coordinate] {
    return axesSatisfy(formula.formula(), [&](const Scope &scope, llvm::ArrayRef<math::Axis> axes) {
      return hasAxis(axes, nameOf(scope, coordinate));
    });
  });
}

FormulaCondition depends_on(FormulaOperand formula, const Index &index) {
  return FormulaCondition([formula = std::move(formula), &index] {
    const auto name = nameOf(index);
    return name && axesSatisfy(formula.formula(),
                               [&](const Scope &, llvm::ArrayRef<math::Axis> axes) { return hasAxis(axes, *name); });
  });
}

FormulaCondition depends_on(const Matrix &matrix, const Index &index) {
  return FormulaCondition([matrix, &index] { return reads(matrix, index); });
}

FormulaCondition depends_on(const Each<Matrix> &parts, const Index &index) { return reads(parts, index); }

FormulaCondition is_identity(const Each<Matrix> &parts) {
  return FormulaCondition([&parts](bool any) {
    const auto test = [](const Matrix &part) { return is_identity(part); };
    return any ? llvm::any_of(parts, test) : llvm::all_of(parts, test);
  });
}

llvm::SmallVector<Matrix> where(const Each<Matrix> &parts, const FormulaCondition &condition) {
  auto &expression = *FrameworkAccess::expression(parts);
  llvm::SmallVector<Matrix> selected;
  auto *scope = expression.scope;
  if (!scope) {
    return selected;
  }
  auto allParts = std::exchange(expression.matrixParts, {});
  const llvm::scope_exit restore([&] { expression.matrixParts = std::move(allParts); });
  for (const auto &part : allParts) {
    if (!charge(*scope, 1)) {
      break;
    }
    expression.matrixParts.assign(1, part);
    if (condition) {
      selected.push_back(part);
    }
  }
  return selected;
}

Each<Formula> where(const Each<Formula> &parts, const FormulaCondition &condition) {
  auto &expression = *FrameworkAccess::expression(parts);
  auto *scope = scopeOf(FrameworkAccess::expression(parts));
  if (!scope) {
    return Each<Formula>();
  }
  llvm::SmallVector<Formula> selected;
  const llvm::SaveAndRestore active(FrameworkAccess::currentScope(), scope);
  auto allParts = std::exchange(expression.formulaParts, {});
  auto allValues = std::exchange(expression.formulas, {});
  const auto start = expression.firstFormula;
  const llvm::SaveAndRestore first(expression.firstFormula, std::size_t{0});
  const llvm::scope_exit restore([&] {
    expression.formulaParts = std::move(allParts);
    expression.formulas = std::move(allValues);
  });
  for (const auto &[part, value] :
       llvm::zip_equal(llvm::ArrayRef(allParts).drop_front(start), llvm::ArrayRef(allValues).drop_front(start))) {
    if (!charge(*scope, 1)) {
      break;
    }
    expression.formulaParts.assign(1, part);
    expression.formulas.assign(1, value);
    const llvm::SaveAndRestore current(scope->conditionFormula, std::optional(value.value));
    const llvm::SaveAndRestore selectedPart(scope->selectedPart,
                                            static_cast<const Expression *>(FrameworkAccess::expression(part).get()));
    if (condition) {
      selected.push_back(part);
    }
  }
  return Each<Formula>(std::move(selected));
}

FormulaCondition depends_on(Coordinate coordinate) {
  return FormulaCondition(reads(static_cast<Axis>(coordinate)),
                          [coordinate] { return static_cast<bool>(depends_on(conditionFormula(), coordinate)); });
}

FormulaCondition depends_on(const Index &index) {
  return FormulaCondition(reads(index), [&index] {
    const auto *scope = FrameworkAccess::currentScope();
    if (scope && scope->conditionMatrix) {
      return reads(Matrix(scope->conditionMatrix), index);
    }
    return static_cast<bool>(depends_on(conditionFormula(), index));
  });
}

FormulaCondition depends_on_no_index_except(const Index &index) {
  return FormulaCondition([&index] {
    const auto name = nameOf(index);
    return name && axesSatisfy(conditionFormula(), [&](const Scope &, llvm::ArrayRef<math::Axis> axes) {
             return llvm::all_of(axes, [&](const math::Axis &axis) { return axis.name == *name; });
           });
  });
}

FormulaCondition depends_on_no_index_except(Coordinate coordinate) {
  return FormulaCondition([coordinate] {
    return axesSatisfy(conditionFormula(), [&](const Scope &scope, llvm::ArrayRef<math::Axis> axes) {
      const auto name = nameOf(scope, coordinate);
      return llvm::all_of(axes, [&](const math::Axis &axis) { return axis.name == name; });
    });
  });
}

IndexDependence::operator FormulaCondition() const {
  return FormulaCondition(Reading{.axis = any_index, .required = expected}, [expected = expected] {
    return static_cast<bool>(IndexDependence{.expected = expected}(conditionFormula()));
  });
}

FormulaCondition IndexDependence::operator()(FormulaOperand formula) const {
  return operator()(std::move(formula), {});
}

FormulaCondition IndexDependence::operator()(std::initializer_list<Coordinate> coordinates) const {
  return (*this)(FormulaOperand(std::function<Formula()>(conditionFormula)), coordinates);
}

FormulaCondition IndexDependence::operator()(FormulaOperand formula,
                                             std::initializer_list<Coordinate> coordinates) const {
  return FormulaCondition([formula = std::move(formula), coordinates = llvm::SmallVector<Coordinate, 2>(coordinates),
                           expected = expected](bool any) {
    const auto satisfies = [&](const Formula &part) {
      return axesSatisfy(part, [&](const Scope &scope, llvm::ArrayRef<math::Axis> axes) {
        const bool hasDependence =
            coordinates.empty()
                ? !axes.empty()
                : llvm::any_of(coordinates, [&](auto coordinate) { return hasAxis(axes, nameOf(scope, coordinate)); });
        return hasDependence == expected;
      });
    };
    const auto value = formula.formula();
    const auto &expression = *FrameworkAccess::expression(value);
    if (expression.separate) {
      const auto &parts = expression.formulaParts;
      return any ? llvm::any_of(parts, satisfies) : llvm::all_of(parts, satisfies);
    }
    return satisfies(value);
  });
}

} // namespace marble::normalize::declaration
