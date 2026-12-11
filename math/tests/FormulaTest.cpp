// Formula trees and their text: stored as written, uniqued, bound variables up to
// renaming, and printing and reading round-trip.

#include <string>
#include <vector>

#include "FormulaFixture.h"

namespace marble::math {
namespace {

using testing::value_or_fail;
using FormulaTrees = testing::FormulaFixture;

// Reading then printing gives the printed text; printing then reading gives the same id.
TEST_F(FormulaTrees, PrintingAndReadingRoundTrip) {
  const std::vector<std::string_view> kTexts = {
      "($i + 1) * ($j + 2)",
      "$x.1 - 2 * $x.2 + N",
      "($i + 1) mod 2 ^ n",
      "-@J * (sum $1 : Range n. (1 - 2 * ($x >> $1 & 1)) * [$x == $y])",
      "-@h * (sum $1 : Range n. [$y == $x xor 1 << $1])",
      "@w{$a.1} * @w{$a.2} * (1 + 3 * (@vel[$a.1] * @vel[$b.1] + @vel[$a.2] * @vel[$b.2]))",
      "1 - [($a.1, $a.2) == ($b.1, $b.2)]",
      "phase($i * $j, N) / sqrt(N)",
      "exp(-(($i - $j) mod 2 ^ n))",
      "prod $1 : Range n. (if (($i >> $1) & 1) == (($j >> $1) & 1) then 1 - @J else @J)",
      "[not ($i == 1 or $j < 2) and $k != 3]",
      "0.25 * conj(im) + pi - log(2.5e-3)",
      "(-1) ^ ($i + $j) + 2 ^ -$i + -3",
      "sum $1 : Range N * Range 3. sum $2 : Range (2 ^ n + 1). $1.1 * $2 + $1.2",
      "($i div 3) * 2 + ($i mod 3)",
      "parity($i xor $j) + ($i, $j).2",
      "sum $1 : Range (@t[0]) * Range ((2, 3).1) * Range ((sum $1 : Range N. $1)). $1.1",
  };
  for (const std::string_view source : kTexts) {
    const ExprId e = read(source);
    const std::string printed = print(e);
    EXPECT_EQ(read(printed), e) << source << " -> " << printed;
    EXPECT_EQ(print(read(printed)), printed);
  }
}

// xor's group identities fold when a formula is made (a pin [$i == $j xor $j xor 1 << $k] is
// 1 << $k, rank one, no operator on $j's bits): a xor a is 0, a xor 0 is a, (a xor b) xor b is a, either side; nothing
// else changes.
TEST_F(FormulaTrees, XorCancelsItsOperands) {
  EXPECT_EQ(print(read("$j xor $j")), "0");
  EXPECT_EQ(print(read("$j xor $j xor 1 << $k")), "1 << $k");
  EXPECT_EQ(print(read("(1 << $k) xor $j xor $j")), "1 << $k");
  EXPECT_EQ(print(read("$j xor ((1 << $k) xor $j)")), "1 << $k");
  EXPECT_EQ(print(read("$j xor 0")), "$j");
  EXPECT_EQ(print(read("0 xor $j")), "$j");
  EXPECT_EQ(read("$j xor (1 << $k) xor $j xor $j"), read("(1 << $k) xor $j")); // three reads of $j are one
  EXPECT_EQ(print(read("$j xor 1 << $k")), "$j xor 1 << $k");
  EXPECT_EQ(print(read("$i xor $j")), "$i xor $j"); // distinct operands stay
  EXPECT_EQ(print(read("($i xor $j) xor $k")), "$i xor $j xor $k");
  // of a number they are of its floor, which the formula writes (0 xor -(1/2) is -1, the floor of -1/2)
  EXPECT_EQ(print(read("$j / 2 xor 0")), "$j / 2 div 1");
  EXPECT_EQ(print(read("0 xor $j / 2")), "$j / 2 div 1");
  EXPECT_EQ(print(read("$j / 2 xor $k xor $k")), "$j / 2 div 1");
  EXPECT_EQ(print(read("$j / 2 xor $j / 2")), "0");
  EXPECT_EQ(sort(formulas, read("$j / 2 xor 0")), Sort::index);
}

// An integer operation's number operand is written as its floor, x div 1, so that a reader of its operands reads
// integers (a shift by the scalar n / 2 is refused); an integer operand
// is as written, and div and the lookups read numbers by their own rules.
TEST_F(FormulaTrees, FloorTheNumberOperandsOfIntegerOperations) {
  EXPECT_EQ(print(read("$j >> N / 2 & 1")), "$j >> N / 2 div 1 & 1");
  EXPECT_EQ(print(read("1 << sqrt(2)")), "1 << sqrt(2) div 1");
  EXPECT_EQ(print(read("parity($i / 2)")), "parity($i / 2 div 1)");
  EXPECT_EQ(print(read("$i / 2 & $j * 1.5")), "$i / 2 div 1 & $j * 1.5 div 1");
  EXPECT_EQ(print(read("$i xor @c")), "$i xor @c div 1");
  EXPECT_EQ(print(read("$i >> 1 & 1")), "$i >> 1 & 1");
  EXPECT_EQ(print(read("($i / 2) div 3")), "$i / 2 div 3");
  EXPECT_EQ(print(read("@t[$i / 2]")), "@t[$i / 2]");
  EXPECT_EQ(read("$i / 2 & 1"), read("($i / 2 div 1) & 1")); // one formula: the floor written or not
}

// A formula is stored as written, never as its expansion: a product of two sums
// prints as written.
TEST_F(FormulaTrees, AreStoredAsWritten) {
  EXPECT_EQ(print(read("($i + 1) * ($j + 2)")), "($i + 1) * ($j + 2)");
  EXPECT_EQ(print(read("1 - 2 * bit_unused")), "1 - 2 * bit_unused");
  EXPECT_EQ(node(formulas, read("($i + 1) * ($j + 2)")).op, FormulaOp::mul);
}

// Hash-consing: one tree for one formula, however it was built; sums and products flatten; a negated literal is one.
TEST_F(FormulaTrees, ATreeBuiltInTwoOrdersIsOne) {
  const ExprId i = value_or_fail(formula(formulas, Formula{.op = FormulaOp::variable, .name = "i"}));
  const ExprId one = value_or_fail(formula(formulas, Formula{.number = Rational(1)}));
  const ExprId j = value_or_fail(formula(formulas, Formula{.op = FormulaOp::variable, .name = "j"}));
  const ExprId left = value_or_fail(formula(formulas, Formula{.op = FormulaOp::add, .args = {i, one}}));
  const ExprId nested = value_or_fail(formula(formulas, Formula{.op = FormulaOp::add, .args = {left, j}}));
  EXPECT_EQ(nested, read("$i + 1 + $j"));
  EXPECT_EQ(node(formulas, nested).args.size(), 3U);
  EXPECT_EQ(read("-3"), value_or_fail(formula(formulas, Formula{.number = Rational(-3)})));
  EXPECT_NE(read("$i + $j"), read("$j + $i")); // as written: equal by formula equality, not as trees
}

// Bound variables are compared up to renaming.
TEST_F(FormulaTrees, BoundVariablesAreComparedUpToRenaming) {
  EXPECT_EQ(read("sum $k : Range N. $k * $x"), read("sum $t : Range N. $t * $x"));
  EXPECT_EQ(read("sum $a : Range N. sum $b : Range M. $a + $b"), read("sum $u : Range N. sum $v : Range M. $u + $v"));
  EXPECT_NE(read("sum $a : Range N. sum $b : Range N. $a"), read("sum $a : Range N. sum $b : Range N. $b"));
  EXPECT_EQ(print(read("sum $k : Range N. sum $k : Range M. $k")), "sum $1 : Range N. sum $2 : Range M. $2");
}

struct Rejection {
  const char *text;
  const char *message;
};

TEST_F(FormulaTrees, MalformedTextAndSortErrorsAreRejected) {
  const std::vector<Rejection> kRejections = {
      {.text = "$i +", .message = "expected a formula"},
      {.text = "[$i]", .message = "expected a comparison"},
      {.text = "nope[$i]", .message = "names its table as @nope"},
      {.text = "@vel($i)", .message = "unexpected '('"},
      {.text = "$1 + 1", .message = "outside any binder"},
      {.text = "sum $k : Range N * Range 2. $k", .message = "does not name a component"},
      {.text = "sum $k : Range ($x). $k", .message = "reading no variable"},
      {.text = "[($i, $j) < (1, 2)]", .message = "not a number"},
      {.text = "($i, $j) div 2", .message = "not a number"},
      {.text = "[($i, $j) == 1]", .message = "tuples of one length"},
      {.text = "frob($i)", .message = "unknown operation 'frob'"},
      {.text = "2 + sum $k : Range N. $k", .message = "never an operand"},
      {.text = "@ J", .message = "'@' is not followed by a name"},
      {.text = "($i, 2).1.5", .message = "numbered by a natural number, not 1.5"},
      {.text = "sum $k : Range (-3). 1", .message = "Range -3 is empty"},
      {.text = "sum $k : Range 0. 1", .message = "Range 0 is empty"},
      {.text = "sum $^1 : Range N. 1", .message = "expected a variable to bind"},
  };
  for (const Rejection &rejection : kRejections) {
    const std::expected<ExprId, Error> e = parse_formula(formulas, rejection.text);
    ASSERT_FALSE(e.has_value()) << rejection.text << " was accepted as " << print(*e);
    EXPECT_EQ(e.error().code, ErrorCode::parse) << rejection.text;
    EXPECT_NE(e.error().message.find(rejection.message), std::string::npos)
        << rejection.text << ": " << e.error().message;
  }
  const std::string deep = std::string(500, '(') + "$i" + std::string(500, ')');
  const std::expected<ExprId, Error> nested = parse_formula(formulas, deep);
  ASSERT_FALSE(nested.has_value());
  EXPECT_EQ(nested.error().code, ErrorCode::budget_exceeded); // a limit, as formula()'s
  EXPECT_NE(nested.error().message.find("nests deeper"), std::string::npos);
}

// One depth limit for trees built and read, so that whatever formula() builds prints a text that reads back: a chain
// of 990 minus signs is refused when built, as its text would be by the reader's 400 levels.
// Every numeric operation takes numbers: the floor, bitwise and shift operations, parity, a
// subscript and a comparison of numbers are formulas, and their sorts say which values are integers by their form.
// A power is an integer where its base and exponent both are (its exponent a natural, as the front end decides);
// else the number power. A remainder and an index table's entry are integers where their operands are.
TEST_F(FormulaTrees, NumbersAreOperandsOfEveryNumericOperation) {
  for (const auto &[text, want] : std::initializer_list<std::pair<const char *, Sort>>{
           {"[$i == 1] div 2", Sort::index},
           {"exp($i) & 1", Sort::index},
           {"($i / 2) xor 1", Sort::index},
           {"($i / 2) >> 1", Sort::index},
           {"parity($i / 2)", Sort::index},
           {"@vel[$i / 2]", Sort::scalar}, // [$i / 2 an integer] times
           {"@vel[$i div 2]", Sort::index},
           {"$i mod 2", Sort::index},
           {"($i / 2) mod 1", Sort::scalar},
           {"$i mod (1 / 2)", Sort::scalar},
           {"[$i / 2 < 1]", Sort::scalar},
           {"[$i / 2 == $j]", Sort::scalar},
           {"[sqrt($i) <= 2]", Sort::scalar},
           {"phase($i / 2, 3)", Sort::scalar},
           {"@w{$i / 2}", Sort::scalar},
           {"$i ^ ($j - 1)", Sort::index},
           {"$i ^ (1 / 2)", Sort::scalar},
           {"2.0 ^ ($j - 1)", Sort::scalar},
           {"$i ^ 0.5", Sort::scalar},
           {"$i ^ sqrt(2)", Sort::scalar},
           {"sum $k : Range N. $k / 2", Sort::scalar},
       }) {
    const std::expected<ExprId, Error> e = parse_formula(formulas, text);
    ASSERT_TRUE(e.has_value()) << text << ": " << e.error().message;
    EXPECT_EQ(sort(formulas, *e), want) << text;
  }
}

TEST_F(FormulaTrees, EveryFormulaBuiltReadsBack) {
  ExprId e = read("$i");
  std::expected<ExprId, Error> deeper = e;
  int depth = 0;
  for (; deeper.has_value(); ++depth) {
    e = *deeper;
    deeper = formula(formulas, Formula{.op = FormulaOp::neg, .args = {e}});
  }
  EXPECT_GT(depth, 300);
  EXPECT_EQ(deeper.error().code, ErrorCode::budget_exceeded);
  EXPECT_EQ(value_or_fail(parse_formula(formulas, print(e))), e);
  // A long finite decimal reads back when its reduced value fits number_bits.
  const Rational tiny = *Rational::fraction(Integer(1), *pow(Integer(2), 1'000'001, Budget{}));
  const ExprId literal = value_or_fail(formula(formulas, Formula{.op = FormulaOp::rational, .number = tiny}));
  EXPECT_EQ(value_or_fail(parse_formula(formulas, print(literal))), literal);
  const Rational small = *Rational::fraction(Integer(1), *pow(Integer(2), 20, Budget{}));
  EXPECT_EQ(print(value_or_fail(formula(formulas, Formula{.op = FormulaOp::rational, .number = small}))),
            "0.00000095367431640625");
}

TEST_F(FormulaTrees, DecimalBudgetCountsTheReducedNumeratorAndDenominator) {
  const Budget budget{.number_bits = 10};
  for (const std::string_view text : {"99e2", "-1.024e3", "0.0001", "-0.0009765625"}) {
    const auto refused = parse_formula(formulas, text, budget);
    ASSERT_FALSE(refused.has_value()) << text;
    EXPECT_EQ(refused.error().code, ErrorCode::budget_exceeded) << text;
    EXPECT_NE(refused.error().message.find("number_bits"), std::string::npos) << text;
  }
  for (const std::string_view text : {"1.023e3", "-1e2", "0.001953125", "-0.125", "0e999999999999999999999"}) {
    EXPECT_EQ(value_or_fail(parse_formula(formulas, text, budget)), read(text));
  }
}

// Each defined form unfolds to its one-line definition.
TEST_F(FormulaTrees, DefinedFormsUnfold) {
  const std::vector<std::pair<std::string_view, std::string_view>> kDefinitions = {
      {"-$i", "-1 * $i"},
      {"$i - $j", "$i + -1 * $j"},
      {"$i mod $m", "$i + -1 * $m * ($i div $m)"},
      {"$i xor $j", "$i + $j + -2 * ($i & $j)"},
      {"[$i <= $j]", "1 + -1 * [$j < $i]"},
      {"[$i != $j]", "1 + -1 * [$i == $j]"},
      {"[$i > $j]", "[$j < $i]"},
      {"[$i >= $j]", "1 + -1 * [$i < $j]"},
      {"[not $i == 1]", "1 + -1 * [$i == 1]"},
      {"[$i == 1 and $j == 2]", "[$i == 1] * [$j == 2]"},
      {"[$i == 1 or $j == 2]", "[$i == 1] + [$j == 2] + -1 * [$i == 1] * [$j == 2]"},
      {"0.25", "1 / 4"},
      {"im", "sqrt(-1)"},
      {"pi", "-1 * im * log(-1)"},
      {"phase($i, N)", "exp(2 * pi * im * $i / N)"},
      {"if $i == 1 then @J else @h", "[$i == 1] * @J + (1 + -1 * [$i == 1]) * @h"},
  };
  for (const auto &[form, definition] : kDefinitions) {
    EXPECT_EQ(print(value_or_fail(unfold(formulas, read(form)))), definition) << form;
  }
  EXPECT_EQ(value_or_fail(unfold(formulas, read("$i + 1"))), read("$i + 1")); // a primitive is its own
}

// formula() checks what the reader does: a leaf takes no argument, a node sets only the fields its operation reads
// (else two nodes print alike), and a binder's variable is named by its components; a variable bound outside the
// printed formula, $^k, reads back.
TEST_F(FormulaTrees, FormulaChecksWhatTheReaderDoes) {
  const ExprId x = read("$x");
  const ExprId n = read("N");
  const ExprId m = read("M");
  const auto bound = [&](std::vector<std::uint32_t> path) {
    return value_or_fail(formula(formulas, Formula{.op = FormulaOp::variable, .bound = 1, .path = std::move(path)}));
  };
  const std::vector<Formula> kMalformed = {
      Formula{.op = FormulaOp::integer, .args = {x}, .number = Rational(3)},
      Formula{.op = FormulaOp::add, .args = {x, n}, .name = "y"},
      Formula{.op = FormulaOp::param, .name = "N", .path = {1}},
      Formula{.op = FormulaOp::sum, .args = {bound({5})}, .shape = {n, m}},
      Formula{.op = FormulaOp::sum, .args = {bound({})}, .shape = {n, m}},
      Formula{.op = FormulaOp::sum, .args = {bound({1})}, .shape = {n}},
  };
  for (const Formula &f : kMalformed) {
    const std::expected<ExprId, Error> e = formula(formulas, f);
    ASSERT_FALSE(e.has_value()) << print(*e);
    EXPECT_EQ(e.error().code, ErrorCode::misuse) << e.error().message;
  }
  const ExprId outside = value_or_fail(formula(formulas, Formula{.op = FormulaOp::variable, .bound = 2}));
  const ExprId sum = value_or_fail(formula(formulas, Formula{.op = FormulaOp::sum, .args = {outside}, .shape = {n}}));
  EXPECT_EQ(print(sum), "sum $1 : Range N. $^1");
  EXPECT_EQ(read(print(sum)), sum);
}

// The arena knows no declarations: @vel[$i, $j] reads, and the Context that answers questions about it refuses it.
TEST_F(FormulaTrees, TheContextChecksTheDeclarations) {
  EXPECT_TRUE(check_declared(ctx, formulas, read("@vel[$i] * @w{$i} + @c")).has_value());
  const std::vector<std::pair<std::string_view, std::string_view>> kUndeclared = {
      {"@vel[$i, $j]", "@vel is not a declared index table over 2 axes"},
      {"@w[$i]", "@w is not a declared index table over 1 axes"},
      {"@vel{$i}", "@vel is not a declared scalar table"},
      {"1 + @nope", "@nope is not a declared const"},
  };
  for (const auto &[source, message] : kUndeclared) {
    const std::expected<void, Error> checked = check_declared(ctx, formulas, read(source));
    ASSERT_FALSE(checked.has_value()) << source;
    EXPECT_NE(checked.error().message.find(message), std::string::npos) << checked.error().message;
    EXPECT_EQ(canonical(ctx, formulas, read(source)).error().code, ErrorCode::misuse) << source;
  }
}

// A shape's size is a size of the language, as the front end reads one: index-map
// extraction's κ = ((N - 1) div N) + 1 must read back too.
TEST_F(FormulaTrees, ASizeIsWhatTheLanguageWritesAsOne) {
  for (const std::string_view size :
       {"N", "3", "0 - 1", "N - 1", "2 * N * N", "2 ^ n", "2 ^ (n + 1) - 1", "N ^ 2", "2 ^ (n ^ 2 * (N - 1) ^ 3)",
        "N ^ N", "N ^ 2 + 190 * N ^ 18 - (20 * N ^ 19)", "0 ^ n",
        // s^k, a size to a whole-number literal power
        "(N - 1) ^ 2", "(N - 1) ^ 500 + 1", "(n + 1) ^ 3 * N", "((N - 1) ^ 2) ^ 3", "(2 ^ n - 1) ^ 2", "(N - 1) ^ 0"}) {
    EXPECT_TRUE(is_size(formulas, read(size))) << size;
  }
  for (const std::string_view other :
       {"(N - 1) div N + 1", "N mod 2", "2 ^ 2 ^ n", "-1 + N", "-N", "N / 2", "$i", "@c", "N xor 1", "N >> 1",
        "parity(N)", "@t[N]", "(N, N).1", "sum $1 : Range N. $1", "2.5", "2 ^ (N div 2)",
        // s^k needs a size s and a whole-number literal k
        "(N - 1) ^ N", "(N - 1) ^ (1 + 1)", "(N - 1) ^ -1", "(N / 2) ^ 2", "($i + 1) ^ 2"}) {
    EXPECT_FALSE(is_size(formulas, read(other))) << other;
  }
  // shared subformulas once: k squares (e + 1) * (e + 1) nested are a tree of 2^k nodes
  ExprId e = read("N");
  for (int k = 0; k < 64; ++k) {
    const ExprId plus = value_or_fail(formula(formulas, Formula{.op = FormulaOp::add, .args = {e, read("1")}}));
    e = value_or_fail(formula(formulas, Formula{.op = FormulaOp::mul, .args = {plus, plus}}));
  }
  EXPECT_TRUE(is_size(formulas, e));
}

} // namespace
} // namespace marble::math
