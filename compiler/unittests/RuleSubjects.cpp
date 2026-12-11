#include "RuleSubjects.h"

#include <gtest/gtest.h>

namespace marble::normalize::testing {
namespace {

// What `result` holds; where it holds nothing (the call that made it failed), a test failure and T{}, so that the test
// fails instead of crashing.
template <class T> T valueOrFail(std::optional<T> result) {
  if (!result.has_value()) {
    ADD_FAILURE() << "the call that makes this value failed";
    return T{};
  }
  return *std::move(result);
}

std::optional<TermId> comprehension(Build &build, MatrixType type, std::string_view entry) {
  const std::optional<math::ExprId> body =
      build.queries().answered(math::parse_formula(build.queries().formulas(), entry));
  if (!body) {
    return std::nullopt;
  }
  return build.comp(type, "row", "column", *body);
}

struct FormulaSample {
  std::string_view text;
  bool row = false;
  bool column = false;
  bool isNumber = false;
  bool isIntegral = true;
  bool isVariable = false;
  bool family = false;
};

constexpr std::array kSamples = {
    FormulaSample{.text = "3", .isNumber = true},
    FormulaSample{.text = "1", .isNumber = true},
    FormulaSample{.text = "-2", .isNumber = true},
    FormulaSample{.text = "0.5", .isNumber = true, .isIntegral = false},
    // Numbers written otherwise: 0 and 1 as differences that hold the row but read no index by value. A header that
    // asks how a value is written (matches(value, 0)) reads these apart from 0 and 1.
    FormulaSample{.text = "$row - $row", .isNumber = true},
    FormulaSample{.text = "$row + 1 - $row", .isNumber = true},
    FormulaSample{.text = "$row", .row = true, .isVariable = true},
    FormulaSample{.text = "$column", .column = true, .isVariable = true},
    FormulaSample{.text = "$row * $column", .row = true, .column = true},
    FormulaSample{.text = "$row + 2", .row = true},
    FormulaSample{.text = "$column + 2", .column = true},
};

bool fits(const declaration::Expression &placeholder, const FormulaSample &sample) {
  using declaration::Axis;
  using declaration::FormulaCategory;
  if ((placeholder.category == FormulaCategory::number && !sample.isNumber) ||
      (placeholder.category == FormulaCategory::index && !sample.isVariable) ||
      (placeholder.category == FormulaCategory::integral && !sample.isIntegral)) {
    return false;
  }
  return std::ranges::all_of(placeholder.readings, [&](const declaration::Reading &reading) {
    if (!reading.index.expired()) {
      return reading.required == sample.family;
    }
    switch (reading.axis) {
    case Axis::row:
      return reading.required == sample.row;
    case Axis::column:
      return reading.required == sample.column;
    case Axis::any_index:
      return reading.required == (sample.row || sample.column || sample.family);
    }
    std::unreachable();
  });
}

struct Filling {
  const declaration::Expression *placeholder;
  std::string_view text;
};

std::vector<Filling> defaultFillings(const declaration::ExpressionRef &pattern) {
  using declaration::Form;
  std::vector<Filling> result;
  std::vector<declaration::ExpressionRef> pending{pattern};
  while (!pending.empty()) {
    const auto expression = std::move(pending.back());
    pending.pop_back();
    if (expression->form == Form::formula || expression->form == Form::eachSum) {
      if (expression->operands.empty() || expression->form == Form::eachSum) {
        const auto &role = expression->form == Form::eachSum ? *expression->operands.front() : *expression;
        const auto found =
            std::ranges::find_if(kSamples, [&](const FormulaSample &sample) { return fits(role, sample); });
        result.push_back({.placeholder = expression.get(), .text = found == kSamples.end() ? "" : found->text});
        continue;
      }
    }
    pending.insert(pending.end(), expression->operands.rbegin(), expression->operands.rend());
  }
  return result;
}

} // namespace

void exerciseDeclaredConditions(Build &build, MatrixType type, const declaration::Matrix &pattern) {
  const Env lexical{{.name = "family", .shape = type.getRows()}};
  const auto check = [&](const declaration::Expression &role, const FormulaSample &sample) {
    const auto term = comprehension(build, type, sample.text);
    ASSERT_TRUE(term.has_value());
    const declaration::Formula probe;
    declaration::FrameworkAccess::expression(probe)->category = role.category;
    declaration::FrameworkAccess::expression(probe)->readings = role.readings;
    declaration::Scope scope{.queries = build.queries(), .term = *term, .env = lexical};
    EXPECT_EQ(matches(scope, entry_comprehension(probe), [] { return true; }), fits(role, sample)) << sample.text;
    EXPECT_FALSE(scope.failed);
  };
  for (const Filling &filling : defaultFillings(declaration::FrameworkAccess::expression(pattern))) {
    const auto &element = *filling.placeholder;
    const auto &role = element.form == declaration::Form::eachSum ? *element.operands.front() : element;
    if (llvm::none_of(role.readings, [](const auto &reading) { return !reading.index.expired(); })) {
      for (const auto &sample : kSamples) {
        check(role, sample);
      }
      check(role, {.text = "$family", .isVariable = true, .family = true});
    }
  }
}

namespace {

struct InputExpression {
  declaration::ExpressionRef pattern;
  std::vector<std::string> parts;
  std::size_t next = 0;
};

std::string filledFormula(const declaration::ExpressionRef &pattern, llvm::ArrayRef<Filling> fillings) {
  using declaration::Form;
  std::vector<InputExpression> pending{{.pattern = pattern}};
  while (!pending.empty()) {
    auto &frame = pending.back();
    const auto &expression = *frame.pattern;
    const auto filled = std::ranges::find(fillings, &expression, &Filling::placeholder);
    std::string written;
    if (filled != fillings.end()) {
      written = filled->text;
      if (expression.form == Form::eachSum) {
        // Two independent terms fill one Each. Mixed, one-sided and closed choices all occur below.
        if (written.empty()) {
          written = "($row + $column)";
        } else {
          written.insert(0, "(");
          written += " + $row + $column)";
        }
      }
    } else if (expression.literal) {
      written = std::to_string(*expression.literal);
    } else if (frame.next < expression.operands.size()) {
      pending.push_back({.pattern = expression.operands[frame.next++]});
      continue;
    } else if (frame.parts.empty()) {
      written = "";
    } else if (expression.form == Form::formulaProduct || expression.form == Form::formulaSum) {
      for (const auto &part : frame.parts) {
        if (!written.empty()) {
          written += expression.form == Form::formulaProduct ? " * " : " + ";
        }
        written += "(" + part + ")";
      }
    } else {
      written = frame.parts.front();
    }
    pending.pop_back();
    if (pending.empty()) {
      return written;
    }
    if (!written.empty()) {
      pending.back().parts.push_back(std::move(written));
    }
  }
  return {};
}

} // namespace

std::optional<std::vector<TermId>> generatedTerms(Build &build, MatrixType type, const declaration::Matrix &pattern) {
  using declaration::Form;
  const auto &root = declaration::FrameworkAccess::expression(pattern);
  std::vector<TermId> terms;
  llvm::SmallVector<declaration::ExpressionRef> pending{root};
  bool hasBinder = false;
  while (!pending.empty()) {
    const auto expression = std::move(pending.back());
    pending.pop_back();
    hasBinder = hasBinder || expression->form == Form::indexSum ||
                (expression->form == Form::matrixFamily && expression->operands.back()->form == Form::comprehension);
    llvm::append_range(pending, expression->operands);
  }
  if (hasBinder) {
    const auto size = math::text(build.queries().formulas(), type.getRows().getSizes().front());
    for (const auto body :
         {"[$family == $row] * ($family + $column)", "[$row == $family] * [$family == $column] * ($family + $column)",
          "[$family == $row + 1] * ($family + $column)", "[$family <= $row] * ($family + $column)",
          "($family + $row) * ($family + $column)", "($family + $row) * ($column + 1)",
          "($family + 1) * ($row + $column)", "$family + $row + $column", "$row + $column", "1"}) {
      const bool family = root->form == Form::matrixFamily;
      const auto term =
          comprehension(build, type, family ? std::string(body) : "sum $family : Range (" + size + "). " + body);
      if (!term) {
        return std::nullopt;
      }
      terms.push_back(family ? valueOrFail(build.family(Kind::sum, "family", type.getRows(), *term)) : *term);
    }
    return terms;
  }
  if (root->form == Form::eachMatrix && root->matrixOperation == Kind::matmul) {
    std::vector<TermId> samples;
    for (const std::string_view entry : {"[$row == $column]", "[$row <= $column]", "$row + 2 * $column"}) {
      const auto factor = comprehension(build, type, entry);
      if (!factor) {
        return std::nullopt;
      }
      samples.push_back(*factor);
    }
    for (const TermId first : samples) {
      for (const TermId middle : samples) {
        for (const TermId last : samples) {
          terms.push_back(valueOrFail(build.join(Kind::matmul, type, {first, middle, last})));
        }
      }
    }
    const std::optional<math::ExprId> scale = build.integer(2);
    if (!scale) {
      return std::nullopt;
    }
    for (const TermId sample : samples) {
      terms.push_back(valueOrFail(build.joined(Kind::matmul, {valueOrFail(build.scale(*scale, sample)), sample})));
    }
    return terms;
  }
  if (root->form == Form::matrixJoin || root->form == Form::matrixFamily || root->form == Form::eachMatrix ||
      root->form == Form::scale) {
    const auto first = comprehension(build, type, "[$row <= $column]");
    const auto second = comprehension(build, type, "$row + 2 * $column");
    if (!first || !second) {
      return std::nullopt;
    }
    const TermId sum = valueOrFail(build.join(Kind::add, type, {*first, *second}));
    const std::optional<math::ExprId> scale = build.integer(2);
    if (!scale) {
      return std::nullopt;
    }
    const TermId scaled = valueOrFail(build.scale(*scale, *second));
    if (root->form == Form::scale) {
      return std::vector{scaled, valueOrFail(build.scale(*scale, scaled))};
    }
    if (root->form == Form::eachMatrix) {
      return std::vector{valueOrFail(build.joined(root->matrixOperation, {*first, *second})),
                         valueOrFail(build.joined(root->matrixOperation, {*first, scaled}))};
    }
    if (root->form == Form::matrixJoin) {
      const auto patternParts = declaration::operands(root, Form::matrixJoin);
      if (llvm::any_of(patternParts, [](const declaration::ExpressionRef &part) {
            return part->form == Form::first && part->operands.front()->form == Form::matrixJoin;
          })) {
        const TermId left = valueOrFail(build.joined(Kind::kron, {*first, *second}));
        const TermId right = valueOrFail(build.joined(Kind::kron, {*second, *first}));
        const auto other = comprehension(build, build.terms().at(left).type, "1");
        if (!other) {
          return std::nullopt;
        }
        return std::vector{valueOrFail(build.joined(Kind::matmul, {left, right})),
                           valueOrFail(build.joined(Kind::matmul, {*other, right}))};
      }
      for (const TermId left : {*first, sum}) {
        for (const TermId middle : {*second, sum}) {
          for (const TermId right : {*first, sum}) {
            terms.push_back(valueOrFail(build.joined(root->matrixOperation, {left, middle, right})));
          }
        }
      }
    } else {
      for (const TermId body : {*first, sum, scaled}) {
        terms.push_back(valueOrFail(build.family(root->matrixOperation, "family", type.getRows(), body)));
      }
      // A family over a collection can still read its index after an unread family has been narrowed.
      const auto &bodyPattern = *root->operands.back();
      if (bodyPattern.form == Form::eachMatrix) {
        const auto dependent = comprehension(build, type, "[$family == $row] * ($column + $family)");
        if (!dependent) {
          return std::nullopt;
        }
        if (bodyPattern.acceptSingleton) {
          terms.push_back(valueOrFail(build.family(root->matrixOperation, "family", type.getRows(), *dependent)));
        }
        for (const auto &parts : {std::array{*first, *dependent}, std::array{*dependent, scaled}}) {
          const auto body =
              valueOrFail(bodyPattern.matrixOperation == Kind::add ? build.join(Kind::add, type, parts)
                                                                   : build.joined(bodyPattern.matrixOperation, parts));
          terms.push_back(valueOrFail(build.family(root->matrixOperation, "family", type.getRows(), body)));
        }
      }
    }
    return terms;
  }
  auto fillings = defaultFillings(root);
  const auto add = [&] {
    const auto body = filledFormula(root, fillings);
    if (body.empty()) {
      return true;
    }
    const auto term = comprehension(build, type, body);
    if (!term) {
      return false;
    }
    terms.push_back(*term);
    return true;
  };
  if (!add()) {
    return std::nullopt;
  }
  // Use each presence choice of the declared placeholders. Then vary every value of each
  // role, including the values that miss its conditions.
  const auto defaults = fillings;
  std::vector<std::vector<Filling>> choices{{}};
  for (const Filling &filling : defaults) {
    const std::size_t existing = choices.size();
    for (std::size_t index = 0; index < existing; ++index) {
      choices.push_back(choices[index]);
      choices[index].push_back(filling);
      choices.back().push_back({.placeholder = filling.placeholder, .text = ""});
    }
  }
  for (const auto &choice : choices) {
    fillings = choice;
    if (!add()) {
      return std::nullopt;
    }
    for (auto &filling : fillings) {
      if (filling.text.empty()) {
        continue;
      }
      const std::string_view original = filling.text;
      for (const auto &sample : kSamples) {
        filling.text = sample.text;
        if (!add()) {
          return std::nullopt;
        }
      }
      filling.text = original;
    }
  }
  // A product may have just one nonempty factor even when it has many placeholders.
  if (root->form == Form::comprehension) {
    for (const auto &sample : kSamples) {
      const auto term = comprehension(build, type, sample.text);
      if (!term) {
        return std::nullopt;
      }
      terms.push_back(*term);
    }
  }
  return terms;
}

std::optional<std::vector<TermId>> adversarialEntryTerms(Build &build, MatrixType type, bool symbolic) {
  std::vector<TermId> terms;
  const auto addEntry = [&](std::string_view entry) {
    const auto term = comprehension(build, type, entry);
    if (term)
      terms.push_back(*term);
    return term.has_value();
  };
  const bool scalarCoordinates = type.getRows().getSizes().size() == 1 && type.getCols().getSizes().size() == 1;
  if (!std::ranges::all_of(kSamples, [&](const FormulaSample &sample) {
        return (!scalarCoordinates && sample.text.contains('$')) || addEntry(sample.text);
      }))
    return std::nullopt;
  if (!scalarCoordinates) {
    if (type.getRows().getSizes().size() == type.getCols().getSizes().size() &&
        !addEntry("[$row.1 == $column.1] * [$row.2 == $column.2] * (1 + [$row.1 < 2 or $column.2 < 2])"))
      return std::nullopt;
    if (type.getRows().getSizes().size() == 1 && !addEntry("[$row == $column.1 + $column.2]"))
      return std::nullopt;
    if (type.getCols().getSizes().size() == 1 && !addEntry("[$column == $row.1 + $row.2]"))
      return std::nullopt;
    // a tuple projection (map with fibres): the output keeps one component of the input, the others are free
    if (type.getRows().getSizes().size() == 1 && type.getCols().getSizes().size() >= 2 &&
        (!addEntry("[$row == $column.1]") || !addEntry("[$row == $column.2]")))
      return std::nullopt;
    if (type.getCols().getSizes().size() == 1 && type.getRows().getSizes().size() >= 2 &&
        (!addEntry("[$column == $row.1]") || !addEntry("[$column == $row.2]")))
      return std::nullopt;
    return terms;
  }

  for (const std::string_view entry : {
           "[$row == $column]",
           "[$column == $row]",
           "-2 * [$row == $column]",
           "phase(1,4) * [$row == $column]",
           "[$row == $column] * phase(2 * $row + 1, 5)",
           "phase($column * $column + 1, 4) * [$column == $row]",
           "[$row == $column] * phase($row * $row + $row + 1, 5)",
           "[$row == $column] * (1 + ($row & 3) ^ 2)",
           "[$column == $row] * (1 + ($column mod 3) ^ 2)",
           "[$row == $column] * (1 + parity($row & 3) + (($row >> 1) & 1))",
           "phase($row * $column, 2)",
           "phase($row * $column, 3)",
           "phase($column * $row, 4)",
           "phase(-($row * $column), 5)",
           "[$row < $column]",
           "[$row <= $column]",
           "[$row == $column + 1]",
           "[$column == $row + 1]",
           "[$row == 2 * $column]",
           "[$row == $column div 2]",
           "[$column == $row div 2]",
           "[$column == 2 * $row]",
           "[$row == $column mod 2]",
           "[$column == $row mod 2]",
           "[$row == 3 - $column]",
           "[$column == 3 - $row]",
           "[$row == ($column xor ($column >> 1))]",
           "(-1)^parity($row & $column)",
           "(-1)^parity($column & $row)",
           "(-1)^parity(($row + 1) & $column)",
           "[$row == $column] * (1 - 2 * [($row & 3) == 1])",
           "[$row == $column] * (1 - 2 * [($column & 3) == 2])",
           "[$row == $column] * (2 + [$row < 1] - [$column < 1])",
           "[$row == $column] * ([$row < 1] + [$row < 2])",
           "([$row < 1] + [$row < 2]) * [$column == $row]",
           "[$row == $column] * ([$row < 2] - [$row < 1])",
           "[$row == $column] * (-[$row < 1] + [$row < 2])",
           "[$row == $column] * ([$row < 1] - [$row < 1])",
           "[$row == $column] * [$row < 2 or $row >= 3]",
           "[$row == $column] * [$row < 2] * [$column >= 1]",
           "[$row == $column] * [$row < 2] * [$row >= 1]",
           "[$column == $row] * [$column < 2] * [$column >= 1]",
           "[$row == $column] * ([$row < 2] + 2 * [$row >= 2]) * (3 * [$row < 3] + [$row >= 3])",
           "[$row == $column] * ([$row < 2] + 2 * [$row >= 2]) * (3 * [$column < 3] - [$column >= 3])",
           "[$row == $column] * (1 + $row)",
           "[$row == $column] * (2 ^ $column)",
           "[$row == $column] * (prod $bit : Range (2). (-1) ^ (($row >> $bit) & 1))",
           "[$row == $column] * (prod $bit : Range (3). 0.5 ^ (($column >> $bit) & 1))",
           "prod $bit : Range (2). (1 - 2 * [(($row >> $bit) & 1) == (($column >> $bit) & 1)])",
           "prod $bit : Range (3). (1 + [($column >> $bit) == ($row >> $bit)])",
           "sum $family : Range (2). [$row == $family] * [$family == $column] * ($family + 1)",
           "sum $family : Range (2). ([$family == $column] * [$row == $family] + [$row == $family])",
       }) {
    if (!addEntry(entry))
      return std::nullopt;
  }
  if (symbolic &&
      !std::ranges::all_of(std::array{"phase($row * $column, 2 ^ bits)", "phase($row * $column, 2 ^ (bits + 1))",
                                      "[$row == $column] * ((($row div 2) mod 2) ^ 2)",
                                      "[$column == $row] * (sum $bit : Range bits. (($column >> $bit) & 1))",
                                      "[$row == $column] * (sum $bit : Range bits. (($row >> $bit) & 1)) ^ 2"},
                           addEntry))
    return std::nullopt;
  return terms;
}

} // namespace marble::normalize::testing
