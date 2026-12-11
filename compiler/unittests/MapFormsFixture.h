#pragma once

// The fixture of the map forms' tests: a comprehension ⟦formula | a : rows, b : cols⟧ on
// shapes of several components, compiled at a target, its headline checked to be the map at α = 1 exactly, its lemma
// counted against the circuit (expectCounted), and its circuit simulated against the matrix on every column.

#include "CompileFixture.h"

namespace marble::compile::testing {

using Point = std::map<std::string, std::int64_t>;

// The sizes of a shape as the core text writes them: `"2^n", "3"`; none for Unit.
inline std::string shapeText(const std::vector<std::string> &sizes) {
  std::string out;
  for (const std::string &s : sizes) {
    out += (out.empty() ? "" : ", ") + std::string("\"") + s + "\"";
  }
  return out;
}

// The declaration of an index table, as the core text writes it.
inline std::string table(const std::string &name, const std::vector<std::int64_t> &entries) {
  std::string out;
  for (const std::int64_t e : entries) {
    out += (out.empty() ? "" : ", ") + std::string("\"") + std::to_string(e) + "\"";
  }
  return "    marble.table @" + name + " : index [\"" + std::to_string(entries.size()) + "\"] = [" + out + "]\n";
}

class MapFormsTest : public CompileFixture {
protected:
  // ⟦formula | a : rows, b : cols⟧ with `tables` declared before it, on the domain.
  static std::string program(const std::string &formula, const std::vector<std::string> &rows,
                             const std::vector<std::string> &cols, const std::string &tables = "",
                             const std::string &domain = "n >= 0") {
    const std::string type = "!marble.matrix<[" + shapeText(rows) + "], [" + shapeText(cols) + "]>";
    return "marble.program \"" + domain + "\" {\n" + tables + "    %0 = marble.comp \"a\", \"b\" (#marble.scalar<\"" +
           formula + "\">) : " + type + "\n    marble.return %0 : " + type + "\n  }";
  }

  // ⟦a⟧ + ⟦b⟧, two comprehensions on a : rows, b : cols, with `tables` declared before them: every gate of a leaf takes
  // the branch's control, so the counts of CNOTs, swaps and the cancelling lookups are priced as the circuit writes
  // them.
  static std::string sumProgram(const std::string &first, const std::string &second,
                                const std::vector<std::string> &rows, const std::vector<std::string> &cols,
                                const std::string &tables = "") {
    const std::string type = "!marble.matrix<[" + shapeText(rows) + "], [" + shapeText(cols) + "]>";
    return "marble.program \"n >= 0\" {\n" + tables + "    %0 = marble.comp \"a\", \"b\" (#marble.scalar<\"" + first +
           "\">) : " + type + "\n    %1 = marble.comp \"a\", \"b\" (#marble.scalar<\"" + second + "\">) : " + type +
           "\n    %2 = marble.add %0, %1 : (" + type + ", " + type + ") -> " + type +
           "\n    marble.return %2 : " + type + "\n  }";
  }

  // The report of the program at `params`, lowering off.
  std::optional<compiler::ResultReport> headlineReport(const std::string &text, const Point &params) {
    Request request;
    request.lower = false;
    std::map<std::string, std::string> target;
    for (const auto &[name, value] : params) {
      target.emplace(name, std::to_string(value));
    }
    request.targets.push_back(std::move(target));
    mlir::FailureOr<std::unique_ptr<Compiled>> compiled = compile(text, request);
    if (mlir::failed(compiled) || (*compiled)->report().frontier.empty()) {
      return std::nullopt;
    }
    return (*compiled)->report().frontier[0];
  }

  // The headline is the map (no entry loader) at α = 1, and its circuit is `matrix` on rows × cols at `params`.
  void expectMap(const std::string &text, const Point &params, const std::vector<std::int64_t> &rows,
                 const std::vector<std::int64_t> &cols, const Matrix &matrix) {
    const std::optional<compiler::ResultReport> head = headlineReport(text, params);
    ASSERT_TRUE(head.has_value()) << diagnostics_;
    EXPECT_EQ(head->realization.rfind("map⟨", 0), 0U) << head->realization;
    EXPECT_EQ(head->alpha.at.front(), "1") << head->realization;
    expectEncodesAt(text, params, rows, cols, matrix);
  }

  // ⊕ or Σ over a family `shape` of ⟦formula | i, j : Qubits n⟧, with `tables` declared before it.
  static std::string family(const std::string &kind, const std::vector<std::string> &shape, const std::string &formula,
                            const std::string &tables, bool sum = false) {
    const std::string body = "!marble.matrix<[\"2^n\"], [\"2^n\"]>";
    const std::string whole =
        sum ? body : "!marble.matrix<[" + shapeText(shape) + ", \"2^n\"], [" + shapeText(shape) + ", \"2^n\"]>";
    return "marble.program \"n >= 0\" {\n" + tables + "    %0 = marble." + kind + " \"a\" : !marble.shape<[" +
           shapeText(shape) + "]> {\n      %1 = marble.comp \"i\", \"j\" (#marble.scalar<\"" + formula +
           "\">) : " + body + "\n      marble.yield %1 : " + body + "\n    } : " + whole +
           "\n    marble.return %0 : " + whole + "\n  }";
  }

  // The headline holds the map and no loader, whatever combinators are around it; its circuit is `matrix`.
  void expectMapInside(const std::string &text, const Point &params, const std::vector<std::int64_t> &rows,
                       const std::vector<std::int64_t> &cols, const Matrix &matrix) {
    const std::optional<compiler::ResultReport> head = headlineReport(text, params);
    ASSERT_TRUE(head.has_value()) << diagnostics_;
    EXPECT_NE(head->realization.find("map⟨"), std::string::npos) << head->realization;
    EXPECT_EQ(head->realization.find("loader"), std::string::npos) << head->realization;
    expectEncodesAt(text, params, rows, cols, matrix);
  }

  // The circuit is `matrix` and the headline is not the map.
  void expectOtherwise(const std::string &text, const Point &params, const std::vector<std::int64_t> &rows,
                       const std::vector<std::int64_t> &cols, const Matrix &matrix) {
    const std::optional<compiler::ResultReport> head = headlineReport(text, params);
    ASSERT_TRUE(head.has_value()) << diagnostics_;
    EXPECT_NE(head->realization.rfind("map⟨", 0), 0U) << head->realization;
    expectEncodesAt(text, params, rows, cols, matrix);
  }
};

inline std::int64_t floorMod(std::int64_t a, std::int64_t m) { return ((a % m) + m) % m; }

} // namespace marble::compile::testing
