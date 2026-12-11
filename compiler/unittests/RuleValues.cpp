#include "RuleValues.h"

#include "Construct/Registers.h"
#include "marble/math/TraversalFrame.h"

namespace marble::normalize::testing {
namespace {

using math::ExpressionMatrix;
using Values = std::expected<ExpressionMatrix, math::Error>;

class Evaluator {
public:
  Evaluator(const Terms &terms, math::ExactExprs &exact, const math::Names &names)
      : terms_(terms), exact_(exact), denoter_(exact, names) {}

  Traversal<Values> matrix(TermId root, const math::Denoter::Variables &variables) {
    const auto &term = terms_.at(root);
    if (term.kind == Kind::comp) {
      co_return entry(term, variables);
    }
    if (isFamily(term.kind)) {
      MARBLE_CO_TRY(points, coordinates(term.shape));
      ExpressionMatrix result;
      auto nested = variables;
      for (const auto &point : points) {
        nested[term.var] = point.value;
        ExpressionMatrix body;
        MARBLE_CO_ASSIGN_OR_RETURN(
            body, (co_await visit(&Evaluator::matrix, this, term.operands.front(), std::cref(nested))));
        if (result.empty()) {
          result = std::move(body);
        } else if (term.kind == Kind::sum) {
          MARBLE_CO_ASSIGN_OR_RETURN(result, added(std::move(result), body));
        } else {
          const auto leftWidth = result.front().size();
          const auto totalWidth = leftWidth + body.front().size();
          for (auto &row : result) {
            row.resize(totalWidth, exact_.number(math::Rational(0)));
          }
          for (const auto &row : body) {
            auto &joined = result.emplace_back(leftWidth, exact_.number(math::Rational(0)));
            llvm::append_range(joined, row);
          }
        }
      }
      co_return result;
    }
    ExpressionMatrix result;
    MARBLE_CO_ASSIGN_OR_RETURN(result,
                               (co_await visit(&Evaluator::matrix, this, term.operands.front(), std::cref(variables))));
    if (term.kind == Kind::scale) {
      MARBLE_CO_TRY(scale, denoter_.scalar(term.formula, variables));
      for (auto &row : result) {
        for (auto &value : row) {
          value = exact_.mul(scale, value);
        }
      }
    }
    for (const auto operand : llvm::ArrayRef(term.operands).drop_front()) {
      MARBLE_CO_TRY(next, (co_await visit(&Evaluator::matrix, this, operand, std::cref(variables))));
      switch (term.kind) {
      case Kind::matmul: {
        MARBLE_CO_ASSIGN_OR_RETURN(result, math::matrix_product(exact_, result, next));
        break;
      }
      case Kind::add: {
        MARBLE_CO_ASSIGN_OR_RETURN(result, added(std::move(result), next));
        break;
      }
      case Kind::kron:
        result = tensor(result, next);
        break;
      case Kind::comp:
      case Kind::scale:
      case Kind::sum:
      case Kind::dsum:
        co_return math::internal_error("Unexpected operands in generated matrix");
      }
    }
    co_return result;
  }

private:
  std::expected<std::vector<construct::Stored>, math::Error> coordinates(ShapeType shape) {
    std::vector<math::Integer> extents;
    for (const auto size : shape.getSizes()) {
      MARBLE_TRY(extent, denoter_.index(size, {}));
      if (extent.size() != 1 || extent.front().sign() <= 0) {
        return math::internal_error("Generated matrix has an invalid extent");
      }
      extents.push_back(extent.front());
    }
    return construct::storedValuesIfEncodable(extents);
  }

  Values entry(const Term &term, math::Denoter::Variables variables) {
    MARBLE_TRY(rows, coordinates(term.type.getRows()));
    MARBLE_TRY(columns, coordinates(term.type.getCols()));
    ExpressionMatrix result;
    for (const auto &row : rows) {
      auto &entries = result.emplace_back();
      variables[term.row] = row.value;
      for (const auto &column : columns) {
        variables[term.col] = column.value;
        MARBLE_TRY(value, denoter_.scalar(term.formula, variables));
        entries.push_back(value);
      }
    }
    return result;
  }

  Values added(ExpressionMatrix left, const ExpressionMatrix &right) {
    if (left.size() != right.size() || left.front().size() != right.front().size()) {
      return math::internal_error("Generated sum has incompatible shapes");
    }
    for (auto [a, b] : llvm::zip_equal(left, right)) {
      for (auto [x, y] : llvm::zip_equal(a, b)) {
        x = exact_.add(x, y);
      }
    }
    return left;
  }

  ExpressionMatrix tensor(const ExpressionMatrix &left, const ExpressionMatrix &right) {
    ExpressionMatrix result;
    for (const auto &a : left) {
      for (const auto &b : right) {
        auto &row = result.emplace_back();
        for (const auto x : a) {
          for (const auto y : b) {
            row.push_back(exact_.mul(x, y));
          }
        }
      }
    }
    return result;
  }

  const Terms &terms_;
  math::ExactExprs &exact_;
  math::Denoter denoter_;
};

} // namespace

std::expected<math::ExpressionMatrix, math::Error> ruleValue(const Terms &terms, TermId term, math::ExactExprs &exact,
                                                             const math::Names &names) {
  Evaluator evaluate(terms, exact, names);
  const math::Denoter::Variables variables;
  return Traversal<Values>::run([&] { return evaluate.matrix(term, variables); });
}

::testing::AssertionResult sameRuleValue(const Terms &terms, TermId left, TermId right, math::ExactExprs &exact,
                                         const math::Names &names) {
  const auto expected = ruleValue(terms, left, exact, names);
  const auto actual = ruleValue(terms, right, exact, names);
  if (!expected || !actual) {
    return ::testing::AssertionFailure() << "Check the generated extents and bindings. Exact evaluation failed. "
                                         << (!expected ? expected.error().message : actual.error().message);
  }
  if (terms.at(left).type != terms.at(right).type || expected->size() != actual->size() ||
      expected->front().size() != actual->front().size()) {
    return ::testing::AssertionFailure() << "Exact soundness failed. Build the right side with the left side's shape.";
  }
  for (std::size_t row = 0; row < expected->size(); ++row) {
    for (std::size_t column = 0; column < (*expected)[row].size(); ++column) {
      const auto a = (*expected)[row][column];
      const auto b = (*actual)[row][column];
      const auto equal = exact.equals(a, b);
      if (equal != math::Truth::yes) {
        return ::testing::AssertionFailure()
               << (equal == math::Truth::no ? "Exact soundness failed" : "Exact equality was undecided")
               << " at entry (" << row << ", " << column << "). The left side gives " << exact.text(a)
               << " and the right side gives " << exact.text(b)
               << ". Check the operands against the hypotheses in the rule's proof.\n"
               << text(terms, left) << "\n"
               << text(terms, right);
      }
    }
  }
  return ::testing::AssertionSuccess();
}

} // namespace marble::normalize::testing
