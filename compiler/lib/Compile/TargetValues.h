#pragma once

// The sizes a compile request asks for, as identities (Targets.h makes them, once per compile: targetSetOf).
// TargetSet holds them, with the names that are the same at every size; TargetId names one of them; TargetValues keeps
// one value per size of one set, read by TargetId. A size is never read by its place in the request ("the first",
// index 0, "the last"): the order a request lists its sizes in decides nothing (a report only prints them in it), and a
// policy that needs one size names it by its value (TargetSet::byValue, largest).

#include <cstddef>
#include <memory>
#include <optional>
#include <ranges>
#include <type_traits>
#include <utility>
#include <vector>

#include "marble/Support/InternalDiagnostic.h"
#include "marble/math/ExactExpr.h"
#include "marble/math/Sorting.h"

namespace marble::compile {

class TargetSet;
template <typename T> class TargetValues;

// The identity of one requested size of one TargetSet. Example: the request n = 3, 1 has two, one for n = 3 and one
// for n = 1. Made only by its set, so no caller writes one from a number; it remembers its set, and values of another
// set refuse it. Compared for equality only, since the place it was made from is the request's order.
class TargetId {
public:
  friend bool operator==(TargetId, TargetId) = default;

private:
  friend class TargetSet;
  TargetId(const void *set, std::size_t slot) : set_(set), slot_(slot) {}
  const void *set_; // the set it belongs to, by identity only (never read through)
  std::size_t slot_;
};

// The sizes of one compile request, and the names the same at every size (the consts' values and the tables:
// fixedNames). Made once from the request and shared: a copy is a handle to the same sizes, so every TargetValues of
// the compile, and every id, belongs to one set. Example: the request n = 3, 1 with the const c = 1/2.
class TargetSet {
public:
  // `sizes`: each size's Names (its parameters, the consts, the tables), as the request lists them; `fixed`: the
  // consts and tables alone, no parameter.
  TargetSet(std::vector<math::Names> sizes, math::Names fixed) : shared_(std::make_shared<Shared>()) {
    shared_->sizes = std::move(sizes);
    shared_->fixed = std::move(fixed);
    for (std::size_t slot = 0; slot < shared_->sizes.size(); ++slot) {
      shared_->byValue.push_back(TargetId(shared_.get(), slot));
    }
    // each parameter by its name, then its value (Names hold their parameters in a map)
    marble::sort(shared_->byValue, [&](TargetId a, TargetId b) {
      return shared_->sizes[a.slot_].params < shared_->sizes[b.slot_].params;
    });
  }

  [[nodiscard]] std::size_t size() const { return shared_->sizes.size(); }
  [[nodiscard]] bool empty() const { return shared_->sizes.empty(); }
  // The sizes, in the order the request lists them: the order a report prints them in, which no choice reads.
  [[nodiscard]] auto ids() const {
    return std::views::iota(std::size_t{0}, size()) |
           std::views::transform([set = shared_.get()](std::size_t slot) { return TargetId(set, slot); });
  }
  // The sizes from the least to the largest by value (their parameters compared by name, then value), and the largest:
  // a choice made at one size is made at the same size whichever order the request lists them in.
  [[nodiscard]] const std::vector<TargetId> &byValue() const { return shared_->byValue; }
  [[nodiscard]] std::optional<TargetId> largest() const {
    return empty() ? std::nullopt : std::optional(shared_->byValue.back());
  }
  // The consts' values and the tables, no parameter: where a value is read that reads no size.
  [[nodiscard]] const math::Names &fixedNames() const { return shared_->fixed; }
  // Whether k is one of these sizes.
  [[nodiscard]] bool owns(TargetId k) const { return k.set_ == shared_.get() && k.slot_ < size(); }

  // One value for each size, made from its names and its place in the request.
  template <typename F> [[nodiscard]] auto valuesOf(F make) const {
    using T = std::decay_t<std::invoke_result_t<F &, const math::Names &, std::size_t>>;
    std::vector<T> out;
    out.reserve(size());
    for (std::size_t place = 0; place < size(); ++place) {
      out.push_back(make(std::as_const(shared_->sizes[place]), place));
    }
    return TargetValues<T>(*this, std::move(out));
  }
  // Values listed in the request's order (selection's arrays, which are read by place, not as
  // TargetValues), as values of these sizes: the boundary where a place becomes an identity, so none unless there is
  // exactly one value per size.
  template <typename T> [[nodiscard]] std::optional<TargetValues<T>> fromListed(std::vector<T> listed) const {
    return listed.size() == size() ? std::optional(TargetValues<T>(*this, std::move(listed))) : std::nullopt;
  }
  // The sizes' Names in the order the request lists them, for selection's arrays (read by place) and lowering, until
  // they move to TargetValues.
  [[nodiscard]] const std::vector<math::Names> &listed() const { return shared_->sizes; }
  // k's place in the request's list, for selection's scopes (read by place): checked, as every read of an id is.
  [[nodiscard]] mlir::FailureOr<std::size_t> placeOf(TargetId k, mlir::Location where) const {
    if (!owns(k)) {
      return reportInternalError(where, "reading a target size",
                                 math::internal_error("A size of another request was read here").error(), {}, listed());
    }
    return k.slot_;
  }
  // A size's Names: its parameters' values, the consts and the tables.
  [[nodiscard]] mlir::FailureOr<const math::Names *> names(TargetId k, mlir::Location where) const {
    const auto place = placeOf(k, where);
    if (mlir::failed(place)) {
      return mlir::failure();
    }
    return &shared_->sizes[*place];
  }

private:
  template <typename T> friend class TargetValues;
  struct Shared {
    std::vector<math::Names> sizes;
    math::Names fixed;
    std::vector<TargetId> byValue;
  };
  std::shared_ptr<Shared> shared_;
};

// One value per size of one TargetSet, read by TargetId (an id of another set is refused). Made by the set
// (valuesOf, fromListed) or from other values of it (mapped). Example: α at n = 3 and at n = 1 for the request n =
// 3, 1.
template <typename T> class TargetValues {
  static_assert(!std::is_same_v<T, bool>, "std::vector<bool> holds no references: keep a std::optional instead");

public:
  [[nodiscard]] mlir::FailureOr<const T *> at(TargetId k, mlir::Location where) const {
    const auto place = set_.placeOf(k, where);
    if (mlir::failed(place)) {
      return mlir::failure();
    }
    return &values_[*place];
  }
  [[nodiscard]] mlir::FailureOr<T *> at(TargetId k, mlir::Location where) {
    const auto place = set_.placeOf(k, where);
    if (mlir::failed(place)) {
      return mlir::failure();
    }
    return &values_[*place];
  }
  [[nodiscard]] const TargetSet &sizes() const { return set_; }
  [[nodiscard]] auto ids() const { return set_.ids(); }
  // One value for each of these sizes, f of the value here: the same set.
  template <typename F> [[nodiscard]] auto mapped(F f) const {
    return set_.valuesOf([&](const math::Names &, std::size_t place) { return f(values_[place]); });
  }

private:
  friend class TargetSet;
  TargetValues(TargetSet set, std::vector<T> values) : set_(std::move(set)), values_(std::move(values)) {}
  TargetSet set_;
  std::vector<T> values_;
};

} // namespace marble::compile
