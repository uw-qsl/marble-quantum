// The box of the witness search and the walk over it (WitnessBox.h): the values each parameter and variable takes,
// and an odometer over their product that evaluates each variable's extent afresh at every parameter point.

#include "WitnessBox.h"

#include <algorithm>
#include <format>
#include <limits>
#include <set>
#include <utility>

#include "Evaluator.h"
#include "marble/math/Formula.h"

namespace marble::math::detail {

Assignment witness_at(const LocalVariables &variables, const std::vector<Integer> &values) {
  Assignment out;
  for (std::size_t i = 0; i < variables.params.size(); ++i) {
    out.set(variables.params[i], values[i]);
  }
  return out;
}

Box make_box(const Context &ctx, LocalVariables variables, std::uint64_t terms, std::span<const Integer> extra,
             const Assignment *fixed, bool ends) {
  Box box{.variables = std::move(variables), .ends = ends};
  std::set<Integer> values;
  for (std::int64_t k = 0; k < kWitnessWidth; ++k) {
    values.emplace(k);
  }
  values.insert(extra.begin(), extra.end());
  std::erase_if(values, [](const Integer &v) { return v.sign() < 0; });
  box.tried.assign(values.begin(), values.end());
  std::uint64_t points = 1;
  const auto count = [&](std::uint64_t n) {
    points *= n;
    box.searched = box.searched && points * std::max<std::uint64_t>(1, terms) <= kMaxWitnessTerms;
  };
  for (std::size_t i = 0; i < box.variables.params.size(); ++i) {
    const Integer *given = fixed != nullptr ? fixed->find(box.variables.params[i]) : nullptr;
    if (box.variables.variable(i)) {
      box.pinned.push_back(given != nullptr ? std::optional(*given) : std::nullopt);
      count(given != nullptr ? 1 : box.tried.size() + (ends ? 2 : 0));
      continue;
    }
    std::vector<Integer> each;
    if (given != nullptr) {
      each.push_back(*given);
    } else {
      const Integer least = ctx.domain().minimum(ctx.data(box.variables.params[i]).name);
      for (std::int64_t k = 0; k < kWitnessWidth; ++k) {
        each.push_back(least + Integer(k));
      }
    }
    count(each.size());
    box.parameters.push_back(std::move(each));
  }
  return box;
}

std::expected<Rational, Error> declared_lookup(const Context &ctx, const Assignment &at, Meter &meter,
                                               std::string_view name, std::span<const Integer> index) {
  const Table *table = find_table(ctx, name);
  if (table == nullptr || table->entries.empty() || table->shape.size() != index.size()) {
    return fail(ErrorCode::misuse, std::format("no entries of {} to evaluate", name));
  }
  Integer flat(0);
  for (std::size_t k = 0; k < index.size(); ++k) {
    Evaluator evaluator(&ctx, &at, {}, &meter);
    MARBLE_TRY(size, evaluator.poly(table->shape[k]));
    if (index[k].sign() < 0 || Rational(index[k]) >= size) {
      return Rational(0);
    }
    flat = flat * size.numerator() + index[k];
  }
  const std::optional<std::uint64_t> slot = flat.as_natural_at_most(std::numeric_limits<std::uint64_t>::max());
  if (!slot.has_value() || *slot >= table->entries.size()) {
    return Rational(0);
  }
  Evaluator evaluator(&ctx, &at, {}, &meter);
  return evaluator.poly(table->entries[static_cast<std::size_t>(*slot)]);
}

namespace {

// The values variable `i` takes at the parameters of `at`: those of the box below its extent there (a Range of the
// scope, evaluated at the point's parameters, which may be empty on the box: Range (m n) at m = 0), or 0
// alone for a variable the scope does not give. Empty where there is none; nullopt where the extent cannot be
// evaluated.
std::expected<std::optional<std::vector<Integer>>, Error>
candidates(const Context &ctx, const Box &box, std::size_t i, const Assignment &at, const Scope &scope, Meter &meter) {
  const std::size_t v = i - box.variables.parameters;
  const Symbol &data = ctx.data(box.variables.params[i]);
  const Scope::Variable *bound = scope.find(data.name);
  const std::optional<std::size_t> axis = bound != nullptr ? component(data, bound->extents.size()) : std::nullopt;
  std::vector<Integer> out;
  if (!axis.has_value()) { // the scope gives it no extent: it is 0
    const std::optional<Integer> &pinned = box.pinned[v];
    if (!pinned.has_value() || pinned->is_zero()) { // NOLINT(bugprone-unchecked-optional-access): checked first
      out.emplace_back(0);
    }
    return std::optional(std::move(out));
  }
  Evaluator evaluator(&ctx, &at, {}, &meter);
  const std::expected<Rational, Error> extent = evaluator.poly(bound->extents[*axis]);
  if (!extent.has_value()) {
    if (extent.error().code == ErrorCode::budget_exceeded) {
      return meter.refuse(extent.error());
    }
    return std::optional<std::vector<Integer>>(); // an extent cannot be evaluated here
  }
  std::set<Integer> values(box.tried.begin(), box.tried.end());
  if (box.ends) { // the last two values below the extent
    const Integer top = floor(*extent) - (extent->is_integer() ? Integer(1) : Integer(0));
    values.insert(top);
    values.insert(top - Integer(1));
  }
  if (const std::optional<Integer> &pinned = box.pinned[v]; pinned.has_value()) {
    values = {pinned.value()}; // a value the caller fixed is kept wherever it is below the extent
  }
  for (const Integer &value : values) {
    if (value.sign() >= 0 && Rational(value) < extent.value()) {
      out.push_back(value);
    }
  }
  return std::optional(std::move(out));
}

} // namespace

std::expected<Walk, Error> walk_points(const Context &ctx, const Box &box, const Scope &scope, Meter &meter,
                                       FunctionRef<std::expected<bool, Error>(const Assignment &)> visit) {
  const std::size_t parameters = box.variables.parameters;
  const std::size_t count = box.variables.params.size();
  std::vector<std::size_t> place(parameters, 0);
  std::vector<Integer> values(count);
  while (true) {
    for (std::size_t i = 0; i < parameters; ++i) {
      values[i] = box.parameters[i][place[i]];
    }
    const Assignment base = witness_at(box.variables, values); // stale variables are harmless: extents read none
    std::vector<std::vector<Integer>> each;
    bool any = true;
    for (std::size_t i = parameters; i < count; ++i) {
      MARBLE_TRY(options, candidates(ctx, box, i, base, scope, meter));
      if (!options.has_value()) {
        return Walk::abandoned;
      }
      any = any && !options->empty();
      each.push_back(options.value());
    }
    std::vector<std::size_t> at(each.size(), 0);
    while (any) {
      for (std::size_t j = 0; j < each.size(); ++j) {
        values[parameters + j] = each[j][at[j]];
      }
      const Assignment point = witness_at(box.variables, values);
      MARBLE_TRY(stop, visit(point));
      if (stop) {
        return Walk::stopped;
      }
      bool wrapped = true;
      for (std::size_t j = each.size(); j-- > 0;) {
        if (++at[j] < each[j].size()) {
          wrapped = false;
          break;
        }
        at[j] = 0;
      }
      if (wrapped) {
        break;
      }
    }
    bool wrapped = true; // every parameter went back to its first value: the box is done
    for (std::size_t i = parameters; i-- > 0;) {
      if (++place[i] < box.parameters[i].size()) {
        wrapped = false;
        break;
      }
      place[i] = 0;
    }
    if (wrapped) {
      return Walk::done;
    }
  }
}

} // namespace marble::math::detail
