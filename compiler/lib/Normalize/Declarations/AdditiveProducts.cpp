#include "Normalize/Declarations/HeaderReadingSupport.h"

#include "Normalize/RuleBuilds.h"
#include "marble/Support/Check.h"
#include "marble/math/AdditiveProducts.h"
#include "marble/math/Canonical.h"

namespace marble::normalize::declaration {
namespace {

std::optional<bool> intervalProductsFit(Scope &scope, llvm::ArrayRef<Formula> sums) {
  auto &queries = scope.queries;
  auto &context = queries.context();
  auto &formulas = queries.formulas();
  const auto environment = scope.answer(queries.scopeOf(scope.entry(), scope.env));
  if (!environment) {
    return std::nullopt;
  }
  // On a proved diagonal its pin makes the column index the row's: sums of either read as sums of one index.
  const auto &entry = scope.entry();
  const auto weight = scope.answer(queries.diagonalWeight(entry, scope.env));
  const bool pinned = weight && *weight && entry.row != entry.col;
  llvm::SmallVector<math::SummandsOfCanonicalFactors> parts;
  for (const auto &sum : sums) {
    auto value = valueOf(scope, sum);
    if (value && pinned) {
      Build build(queries);
      value = scope.answer(renamed(build, *value, entry.col, entry.row));
    }
    const auto *summands = value ? scope.summands(*value) : nullptr;
    if (!summands) {
      return std::nullopt;
    }
    auto &sumParts = parts.emplace_back();
    for (const auto summand : *summands) {
      const auto *factors = scope.factors(summand);
      if (!factors) {
        return std::nullopt;
      }
      auto &factorForms = sumParts.emplace_back();
      for (const auto factor : *factors) {
        const auto form = math::canonical(context, formulas, factor, *environment);
        if (!form) {
          return std::nullopt;
        }
        factorForms.push_back(*form);
      }
    }
  }
  return math::interval_products_fit(context, *environment, parts);
}

bool isIndicatorSum(const Formula &sum) {
  return std::ranges::all_of(summands_of(sum), [](const Formula &summand) {
    return std::ranges::all_of(factors_of(summand), [](const Formula &factor) {
      return matches(factor, bracket(Formula{})) || !reads(factor, any_index);
    });
  });
}

// The written check for sums whose supports the math query cannot compare.
bool writtenProductsFit(llvm::ArrayRef<Formula> sums, const Formula *summandPattern = nullptr) {
  const bool indicators = !summandPattern && isIndicatorSum(sums.front());
  llvm::SmallVector<Formula> products = summands_of(sums.front());
  for (const Formula &sum : sums.drop_front()) {
    const auto summands = summands_of(sum);
    llvm::SmallVector<Formula> next;
    for (const Formula &left : products) {
      for (const Formula &right : summands) {
        const Formula product = left * right;
        Formula counted = product;
        if (indicators) {
          const Constant constants{does_not_read(any_index)};
          counted = Formula{};
          matches(product, constants * counted);
        }
        // A product proved zero is not a term. Every other product is one, whether or not it is proved nonzero:
        // the question has one side, and leaving it unanswered does not leave the rule's attempt undecided.
        const bool zero = proves(product == 0).decide(false, math::Tri::true_).truth == math::Tri::true_;
        if (!zero && !std::ranges::contains(next, counted)) {
          next.push_back(std::move(counted));
          if (next.size() >= products.size() + summands.size()) {
            return false;
          }
        }
      }
    }
    products = std::move(next);
  }
  return !summandPattern ||
         llvm::all_of(products, [&](const Formula &part) { return can_be_written_as(part, *summandPattern); });
}

bool multiplyOutAdditively(llvm::ArrayRef<Formula> sums) {
  if (sums.size() <= 1) {
    return true;
  }
  auto *scope = scopeOf(FrameworkAccess::expression(sums.front()));
  if (!scope) {
    return false;
  }
  if (const auto fits = intervalProductsFit(*scope, sums)) {
    return *fits;
  }
  return !scope->failed && !scope->queries.context().meter_refusal() && writtenProductsFit(sums);
}

} // namespace

bool can_be_written_as(const Each<Formula> &parts, const Formula &pattern) {
  const auto &expression = *FrameworkAccess::expression(pattern);
  if (expression.form == Form::eachSum && expression.operands.size() == 2 && expression.operands.front()->separate) {
    const auto &body = expression.operands.back();
    if (body == expression.operands.front() && body->form == Form::formula && body->category == FormulaCategory::any &&
        body->conditions.empty() && body->readings.empty() && body->operands.empty()) {
      return multiplyOutAdditively(llvm::ArrayRef(parts.begin(), parts.end()));
    }
    if (parts.size() <= 1) {
      return parts.size() == 1 && can_be_written_as(parts.front(), pattern);
    }
    const Formula expected(body);
    return writtenProductsFit(llvm::ArrayRef(parts.begin(), parts.end()), &expected);
  }
  return can_be_written_as(product(parts), pattern);
}

namespace header_reading {

bool isSumOfScaledBrackets(const Formula &value) { return summands_of(value).size() >= 2 && isIndicatorSum(value); }

bool multipliesOutIntoFewTerms(const Each<Formula> &values) {
  return multiplyOutAdditively(llvm::ArrayRef(values.begin(), values.end()));
}

} // namespace header_reading

} // namespace marble::normalize::declaration
