#include "Compile/Targets.h"
#include "marble/Support/Check.h"

#include <algorithm>
#include <format>
#include <iterator>
#include <span>

#include "marble/Dialect/Marble/DomainConstraints.h"
#include "marble/Dialect/Marble/MarbleDialect.h"
#include "marble/Transforms/Obligations.h"
#include "marble/math/Decide.h"
#include "marble/math/Domain.h"

namespace marble::compile {
namespace {

mlir::InFlightDiagnostic refuse(ProgramOp program, const std::string &message) {
  return mlir::emitError(program.getLoc()) << message;
}

// A target's value, read under the program's budget.
mlir::FailureOr<math::Integer> sizeOf(ProgramOp program, const std::string &name, const std::string &text) {
  std::expected<math::Integer, std::string> value =
      targetSize(name, text, MarbleDialect::of(program->getContext()).getBudget());
  if (!value.has_value()) {
    return refuse(program, value.error());
  }
  return *std::move(value);
}

} // namespace

std::expected<math::Integer, std::string> targetSize(std::string_view name, std::string_view text,
                                                     const math::Budget &budget) {
  if (text.empty() || !std::ranges::all_of(text, [](char c) { return c >= '0' && c <= '9'; })) {
    return std::unexpected(std::format("the target {} = {}: a size is a natural number, in decimal digits. Supply a "
                                       "nonnegative --target value (-p in marblec)",
                                       name, text));
  }
  std::expected<math::Integer, math::Error> value = math::Integer::from_decimal(text, budget);
  if (!value.has_value()) {
    return std::unexpected(
        std::format("the target {} = {}: {}. Use a smaller --target value (-p in marblec) or raise {}", name, text,
                    value.error().message, math::knobName(math::Knob::number_bits)));
  }
  return *std::move(value);
}

mlir::FailureOr<Given> readRequest(ProgramOp program, const Request &request) {
  std::expected<math::Domain, math::Error> domain = math::Domain::parse(program.getDomain());
  if (!domain.has_value()) {
    return refuse(program, "cannot read the program's domain: " + domain.error().message);
  }
  Given out;
  std::expected<select::CostModel, std::string> cost =
      select::CostModel::parse(request.cost, MarbleDialect::of(program->getContext()).getBudget());
  if (!cost.has_value()) {
    return refuse(program, cost.error());
  }
  out.cost = *std::move(cost);
  std::vector<std::map<std::string, std::string>> targets = request.targets;
  if (targets.empty() && domain->minima().empty()) {
    targets.emplace_back(); // no parameter: one size
  }
  if (targets.empty()) {
    return refuse(program, "compile needs a target size, a value for each parameter (--target)");
  }
  MARBLE_CHECK(fixed, givenConstraints(program, *domain));
  for (const std::map<std::string, std::string> &target : targets) {
    std::map<std::string, math::Integer> values;
    for (const auto &[name, text] : target) {
      if (!std::ranges::any_of(domain->minima(), [&](const math::Domain::Minimum &m) { return m.param == name; })) {
        return refuse(program, std::format("the target {} = {}: the program has no parameter {}", name, text, name));
      }
      std::optional<math::Integer> value = sizeOf(program, name, text);
      if (!value) {
        return mlir::failure();
      }
      const math::Integer &least = std::ranges::find(domain->minima(), name, &math::Domain::Minimum::param)->value;
      if (*value < least) {
        return refuse(program, std::format("the target {} = {} is outside the program's domain, {} >= {}", name, text,
                                           name, least.text()));
      }
      values.emplace(name, *value);
    }
    for (const math::Domain::Minimum &m : domain->minima()) {
      if (!values.contains(m.param)) {
        return refuse(program, std::format("a target size gives no value to the parameter {}", m.param));
      }
    }
    for (const math::Domain::Minimum &m : fixed->minima()) {
      const math::Integer &value =
          values.at(m.param); // givenConstraints validated membership and every parameter has a value
      if (value != m.value) {
        return refuse(program, std::format("the target {} = {}: the program gives {} = {}", m.param, value.text(),
                                           m.param, m.value.text()));
      }
    }
    out.targets.push_back(std::move(values));
  }
  for (const math::Domain::Minimum &m : domain->minima()) {
    math::Integer least = out.targets.front().at(m.param);
    for (const std::map<std::string, math::Integer> &target : out.targets) {
      least = std::min(least, target.at(m.param));
    }
    out.minima.emplace_back(m.param, least);
  }
  std::expected<std::map<std::string, math::ExprId>, std::string> consts = readConsts(program, request.consts);
  if (!consts.has_value()) {
    return refuse(program, consts.error());
  }
  out.consts = *std::move(consts);
  for (ConstOp c : program.getOps<ConstOp>()) {
    if (!out.consts.contains(c.getSymName().str())) {
      return refuse(program, std::format("the const {0} has no value: compile reads every const's (-c {0}=VALUE)",
                                         c.getSymName().str()));
    }
  }
  return out;
}

std::expected<std::map<std::string, math::ExprId>, std::string>
readConsts(ProgramOp program, const std::map<std::string, std::string> &given) {
  std::set<std::string, std::less<>> declared;
  for (ConstOp c : program.getOps<ConstOp>()) {
    declared.insert(c.getSymName().str());
  }
  std::map<std::string, math::ExprId> out;
  for (const auto &[name, text] : given) {
    if (!declared.contains(name)) {
      return std::unexpected(std::format("the const {} = {}: the program has no const {}", name, text, name));
    }
    std::expected<math::ExprId, std::string> value = obligations::parseConst(*program->getContext(), name, text);
    if (!value.has_value()) {
      return std::unexpected(value.error());
    }
    out.emplace(name, *value);
  }
  return out;
}

namespace {

// A table's entries, each a formula.
std::vector<math::ExprId> entriesOf(TableOp table) {
  std::vector<math::ExprId> out;
  for (const mlir::Attribute entry : table.getEntries()) {
    const auto index = mlir::dyn_cast<IndexAttr>(entry);
    out.push_back(index ? index.getId() : mlir::cast<ScalarAttr>(entry).getId());
  }
  return out;
}

// The program's tables into `names`, their extents at the parameters `names` holds.
mlir::LogicalResult addTables(ProgramOp program, math::ExactExprs &x, normalize::Queries &queries, math::Names &names) {
  for (TableOp table : program.getOps<TableOp>()) {
    std::optional<std::vector<math::PolyId>> extents = queries.extents(table.getShape());
    if (!extents) {
      return mlir::failure();
    }
    math::Names::Table t;
    for (const math::PolyId m : *extents) {
      std::expected<math::Integer, math::Error> size = x.count(x.size(m), names);
      if (!size.has_value()) {
        return refuse(program,
                      std::format("cannot size the table {}: {}", table.getSymName().str(), size.error().message));
      }
      t.extents.push_back(*size);
    }
    t.entries = entriesOf(table);
    names.tables.emplace(table.getSymName().str(), std::move(t));
  }
  return mlir::success();
}

} // namespace

mlir::FailureOr<TargetSet> targetSetOf(ProgramOp program, math::ExactExprs &x, normalize::Queries &queries,
                                       const Given &given) {
  // declared once per program, so a table lookup is a fixed value where every entry is (ExactExprs::declare_table)
  for (TableOp table : program.getOps<TableOp>()) {
    x.declare_table(table.getSymName().str(), entriesOf(table));
  }
  math::Names fixed; // a table's entries are literal, so its shape is too
  for (const auto &[name, value] : given.consts) {
    fixed.consts.emplace(name, x.scalar(value));
  }
  MARBLE_CHECK_OK(addTables(program, x, queries, fixed));
  std::vector<math::Names> sizes;
  for (const std::map<std::string, math::Integer> &target : given.targets) {
    math::Names names;
    names.params.insert(target.begin(), target.end());
    for (const auto &[name, value] : given.consts) {
      names.consts.emplace(name, x.scalar(value));
    }
    MARBLE_CHECK_OK(addTables(program, x, queries, names));
    sizes.push_back(std::move(names));
  }
  return TargetSet(std::move(sizes), std::move(fixed));
}

mlir::FailureOr<bool> checkDomain(ProgramOp program, math::ExactExprs &x, normalize::Queries &queries,
                                  const TargetSet &targets) {
  math::Context &ctx = queries.context();
  bool box = true;
  // Every constraint the sizes put on the parameters, including a binder's extent inside a formula (else a Σ over
  // Range (n − m) at n = m would read the closed form of a sum over Range (−1), α = −4) and a power's exponent
  // (Range (2^(n − m) + 1) is 1 at n < m, where the box could hold a false "not bounded" witness).
  MARBLE_CHECK(constraints, domainConstraints(program));
  // Exponent constraints first: where an exponent is negative the size reading its power is not an integer, so the
  // target is refused by the exponent's rule, as outside the domain, before the size is evaluated.
  std::ranges::stable_partition(*constraints,
                                [](const DomainConstraint &c) { return c.kind == DomainConstraint::Kind::exponent; });
  for (const DomainConstraint &c : *constraints) {
    MARBLE_CHECK(room, queries.answered(roomOf(ctx, queries.formulas(), c)));
    // what the constraint reads, as the program writes it, and the rule it states, for a refusal
    const auto what = [&] {
      using Kind = DomainConstraint::Kind;
      const std::string text = math::text(queries.formulas(), c.expr);
      return c.kind == Kind::size       ? std::format("the size {}", text)
             : c.kind == Kind::exponent ? std::format("the exponent {}", text)
                                        : text;
    };
    const auto rule = [&] {
      using Kind = DomainConstraint::Kind;
      return c.kind == Kind::size ? std::string("a size is at least 1")
             : c.kind == Kind::exponent
                 ? std::string("a power's exponent in a size is at least 0")
                 : std::format("the domain needs {} >= {}", math::text(queries.formulas(), c.expr), c.bound.text());
    };
    for (const TargetId k : targets.ids()) {
      MARBLE_CHECK(found, targets.names(k, program.getLoc()));
      const math::Names &names = **found;
      // as an expression: past the bits budget a power of 2 stays open (a register of 2^(2^100) values is reported,
      // not built), and the comparison is decided by the exact decider
      std::expected<math::XId, math::Error> at = x.at(x.size(*room), names, math::Powers::open);
      if (!at.has_value()) {
        return refuse(program, std::format("cannot evaluate {} at the target: {}", what(), at.error().message));
      }
      const std::optional<math::Rational> value = x.rational(*at);
      if (!value.has_value() && x.less(*at, x.number(math::Rational(0))) != math::Truth::no) {
        return refuse(program,
                      std::format("cannot decide that {} is at least {} at the target", what(), c.bound.text()));
      }
      if (value.has_value() && value->sign() < 0) {
        std::string target;
        for (const auto &[name, v] : names.params) {
          target += std::format("{}{} = {}", target.empty() ? "" : ", ", name, v.text());
        }
        return refuse(program, std::format("the target {} is outside the program's domain: {} is {} there, and {}",
                                           target, what(), (*value + math::Rational(c.bound)).text(), rule()));
      }
    }
    // the box of the minima is the domain where every constraint is proved on it; undecided, it may not be
    box = box && provedOnTheBox(ctx, *room);
  }
  return box;
}

mlir::FailureOr<std::set<std::string, std::less<>>> logParams(ProgramOp program, normalize::Queries &queries) {
  // A parameter p is log-scale when log₂ N ≥ p − c for a constant c, N the result's rows or columns, so that a cost
  // polynomial in p is polylog in N (a load over L sites in Qubits (2·L·L)) wherever else p sizes a shape. It is
  // decided, not read off the form: an extent m of N has a factor b^E with b ≥ 2 on the domain, m ≥ b^E, and
  // E ≥ p − c. The form alone would take L in d^L at d = 1 and n in Qubits (n·m) at m = 0, calling an α that grows
  // with L bounded. Range (2^(n − K)) is log-scale in n with c = K.
  const auto result =
      mlir::cast<MatrixType>(mlir::cast<ReturnOp>(program.getBody().front().getTerminator()).getValue().getType());
  math::Context &ctx = queries.context();
  // whether a − b ≥ 0 on the domain; under `bounded`, whether a − b + c ≥ 0 with c the magnitude of a − b's negative
  // constant term (a − b bounded below)
  const auto decided = [&](math::PolyId a, math::PolyId b, bool bounded) {
    std::expected<math::PolyId, math::Error> gap = ctx.sub(a, b);
    for (const math::Term &t : gap ? ctx.terms(*gap) : std::span<const math::Term>()) {
      if (bounded && ctx.factors(t.monomial).empty() && t.coefficient.sign() < 0) {
        gap = ctx.sub(*gap, ctx.constant(t.coefficient));
        break;
      }
    }
    const std::expected<math::Tri, math::Error> sign = gap ? math::nonneg(ctx, *gap) : std::unexpected(gap.error());
    return sign.has_value() && *sign == math::Tri::true_;
  };
  std::set<std::string, std::less<>> out;
  for (const ShapeType shape : {result.getRows(), result.getCols()}) {
    std::optional<std::vector<math::PolyId>> extents = queries.extents(shape);
    if (!extents) {
      return mlir::failure();
    }
    for (const math::PolyId m : *extents) {
      for (const math::Term &term : ctx.terms(m)) {
        for (const math::Factor &factor : ctx.factors(term.monomial)) {
          const math::Symbol &s = ctx.data(factor.symbol);
          const bool base = s.kind == math::SymbolKind::power &&
                            (s.name.empty() || ctx.domain().minimum(s.name) >= math::Integer(2)); // a prime, or d ≥ 2
          if (!base || !decided(m, ctx.symbol(factor.symbol), false)) {
            continue;
          }
          for (const math::Term &e : ctx.terms(s.args.front())) {
            for (const math::Factor &f : ctx.factors(e.monomial)) {
              if (const math::Symbol &p = ctx.data(f.symbol);
                  p.kind == math::SymbolKind::param && decided(s.args.front(), ctx.symbol(f.symbol), true)) {
                out.insert(p.name);
              }
            }
          }
        }
      }
    }
  }
  return out;
}

mlir::FailureOr<std::set<std::string, std::less<>>> sizeParams(ProgramOp program, normalize::Queries &queries) {
  const auto result =
      mlir::cast<MatrixType>(mlir::cast<ReturnOp>(program.getBody().front().getTerminator()).getValue().getType());
  const math::Context &ctx = queries.context();
  // the parameters inside any symbol of N's extents, such as a power's exponent (Range (2^p − 1): N ≥ 2^(p − 1))
  std::set<std::string, std::less<>> inside;
  std::vector<std::pair<math::PolyId, bool>> todo; // a polynomial, and whether it is inside a symbol
  for (const ShapeType shape : {result.getRows(), result.getCols()}) {
    std::optional<std::vector<math::PolyId>> extents = queries.extents(shape);
    if (!extents) {
      return mlir::failure();
    }
    for (const math::PolyId m : *extents) {
      todo.emplace_back(m, false);
    }
  }
  std::set<std::pair<std::uint32_t, bool>> seen;
  while (!todo.empty()) {
    const auto [p, nested] = todo.back();
    todo.pop_back();
    if (!seen.emplace(p.value(), nested).second) {
      continue;
    }
    for (const math::Term &term : ctx.terms(p)) {
      for (const math::Factor &factor : ctx.factors(term.monomial)) {
        const math::Symbol &s = ctx.data(factor.symbol);
        if (s.kind == math::SymbolKind::param && nested) {
          inside.insert(s.name);
        }
        for (const math::PolyId arg : s.args) {
          todo.emplace_back(arg, true);
        }
      }
    }
  }
  std::set<std::string, std::less<>> out;
  for (const math::Domain::Minimum &p : ctx.domain().minima()) { // the program's parameters, every one
    if (!inside.contains(p.param)) {
      out.insert(p.param);
    }
  }
  return out;
}

} // namespace marble::compile
