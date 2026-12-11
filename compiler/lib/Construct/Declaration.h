#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include "Construct/CircuitWords.h"
#include "Normalize/Declarations/RuleShape.h"
#include "llvm/ADT/ArrayRef.h"

namespace marble::construct::declaration {
class RegisterMatch;
}

namespace marble::declaration {

// A realization label with one exact value, such as {"shift by ", distance, ""}.
struct RealizationDescription {
  std::string_view before;
  Index value;
  std::string_view after;
};

template <std::size_t FamilySize, std::size_t NameSize> struct ConstructionNames {
  FixedString<FamilySize> family;
  FixedString<NameSize> name;
  // The construction is the circuit of last resort for any entry: its circuit is priced by the lemma that bounds it.
  bool fallback = false;
};
template <class Family, class Name>
  requires(std::is_array_v<Family> && std::is_array_v<Name>)
ConstructionNames(const Family &, const Name &, bool = false)
    -> ConstructionNames<std::extent_v<Family>, std::extent_v<Name>>;

// A named construction, for example Construction<{.family = "diagonal", .name = "predicate"}>.
template <ConstructionNames Names> struct Construction {
  static constexpr std::string_view family = Names.family.view();
  static constexpr std::string_view name = Names.name.view();
  static constexpr bool fallback = Names.fallback;
  static constexpr auto printedName = [] {
    constexpr std::string_view opening = "⟨";
    constexpr std::string_view closing = "⟩";
    std::array<char, family.size() + opening.size() + name.size() + closing.size()> text{};
    auto next = text.begin();
    for (const auto part : {family, opening, name, closing})
      next = std::ranges::copy(part, next).out;
    return text;
  }();
};

// A construction of a selected part, such as a normalized factor of a matrix product.
struct OfferedBySelection {};

enum class EntryPattern : std::uint8_t;

namespace detail {
struct EntryRegistersAccess;
struct RegisterTermAccess;
} // namespace detail

// The row and column registers of the offered entry, read within when().
class EntryRegisters {
public:
  EntryRegisters(const EntryRegisters &) = delete;
  EntryRegisters &operator=(const EntryRegisters &) = delete;

private:
  friend struct detail::EntryRegistersAccess;
  explicit EntryRegisters(construct::declaration::RegisterMatch &match) : match_(match) {}

  construct::declaration::RegisterMatch &match_;
};

// An exact scalar read from a register entry or built from exact numbers, such as |c| * 2^(n/2).
class ExactNumber {
public:
  template <detail::Integer Integer> ExactNumber(Integer number) : formula_(number) {}

  friend ExactNumber abs(ExactNumber value) { return ExactNumber(abs(value.formula_)); }
  friend ExactNumber operator*(ExactNumber left, ExactNumber right) {
    return ExactNumber(left.formula_ * right.formula_);
  }
  friend ExactNumber operator/(ExactNumber left, ExactNumber right) {
    return ExactNumber(left.formula_ / right.formula_);
  }
  friend ExactNumber power(ExactNumber base, ExactNumber exponent) {
    return ExactNumber(power(base.formula_, exponent.formula_));
  }
  // The same exact value as a formula, for a Prepared that holds formulas.
  operator Formula() const { return formula_; }

private:
  friend struct detail::RegisterTermAccess;
  explicit ExactNumber(Formula formula) : formula_(formula) {}

  Formula formula_;
};

// A circuit on an entry's registers, such as a padded permutation.
class PlacedCircuit {
private:
  friend struct detail::RegisterTermAccess;
  explicit PlacedCircuit(Circuit circuit) : circuit_(circuit) {}

  Circuit circuit_;
};

namespace detail {
struct AcceptedAccess;

struct RegisterTermAccess {
  static ExactNumber number(Formula formula) { return ExactNumber(formula); }
  static Formula formula(ExactNumber number) { return number.formula_; }
  // A header that returns a Formula / Circuit is read as one returning an ExactNumber / PlacedCircuit is.
  static Formula formula(Formula formula) { return formula; }
  static Circuit circuit(Circuit circuit) { return circuit; }
  static PlacedCircuit placed(Circuit circuit) { return PlacedCircuit(circuit); }
  static PlacedCircuit unavailableCircuit() { return placed(Access::value<Circuit>({})); }
  static Circuit circuit(PlacedCircuit placed) { return placed.circuit_; }
};
} // namespace detail

// A prepared value from when(), or an empty answer when the construction declines.
template <class Prepared> class [[nodiscard]] Accepted {
public:
  Accepted() = default;
  Accepted(Prepared prepared) : prepared_(std::optional<Prepared>(std::move(prepared))) {}
  Accepted(Prepared prepared, Condition condition)
      : prepared_(std::optional<Prepared>(std::move(prepared))), condition_(condition) {}
  explicit Accepted(std::vector<Prepared> alternatives) : prepared_(std::move(alternatives)) {}

private:
  friend struct detail::AcceptedAccess;
  template <class Value> friend Accepted<std::remove_cvref_t<Value>> accept_at_sizes_where(Condition, Value &&);
  Accepted(Prepared prepared, std::optional<Condition> condition, std::optional<Condition> sizes)
      : prepared_(std::optional<Prepared>(std::move(prepared))), condition_(std::move(condition)),
        sizes_(std::move(sizes)) {}
  std::variant<std::optional<Prepared>, std::vector<Prepared>> prepared_;
  std::optional<Condition> condition_;
  // Where the target's sizes must satisfy a condition for the construction to apply (accept_at_sizes_where).
  std::optional<Condition> sizes_;
};

// The framework proves a symbolic condition before it reads the prepared values.
template <class Prepared>
[[nodiscard]] Accepted<std::remove_cvref_t<Prepared>> accept_if(Condition condition, Prepared &&prepared) {
  return {std::forward<Prepared>(prepared), condition};
}

// The prepared value, applicable only at the target sizes where the condition holds: sizes compared with bounds,
// `size == bound` or `size >= bound`, joined by && (such as m >= 4 && n == 2). At any other size the construction has
// no price, and the record names the first comparison that fails there ("the construction requires n = 2 (here 3)").
template <class Value>
[[nodiscard]] Accepted<std::remove_cvref_t<Value>> accept_at_sizes_where(Condition sizes, Value &&prepared) {
  return Accepted<std::remove_cvref_t<Value>>(std::forward<Value>(prepared), std::nullopt, sizes);
}

namespace detail {

struct AcceptedAccess {
  template <class Prepared> static std::optional<Condition> sizes(const Accepted<Prepared> &answer) {
    return answer.sizes_;
  }
  template <class Prepared> static Condition condition(const Accepted<Prepared> &answer) {
    if (answer.condition_)
      return *answer.condition_;
    return !values(answer).empty();
  }

  template <class Prepared> static llvm::ArrayRef<Prepared> values(const Accepted<Prepared> &answer) {
    if (const auto *one = std::get_if<std::optional<Prepared>>(&answer.prepared_))
      return *one ? llvm::ArrayRef<Prepared>(**one) : llvm::ArrayRef<Prepared>{};
    return std::get<std::vector<Prepared>>(answer.prepared_);
  }
};

template <class Header>
concept HasSubnormalization = requires(const Header &header) {
  { header.subnormalization() } -> std::same_as<Formula>;
  memberOwner<Formula>(&Header::subnormalization);
};
template <class Header>
concept HasCircuit = requires(const Header &header) {
  { header.circuit() } -> std::same_as<Circuit>;
  memberOwner<Circuit>(&Header::circuit);
};

template <class Header>
concept HasFromSelection = requires { typename Header::FromSelection; };

template <class Header>
concept HasPrepared = requires { typename Header::Prepared; };

template <class Header, class... Arguments>
concept HasAcceptedWhen = HasPrepared<Header> && requires {
  static_cast<Accepted<typename Header::Prepared> (Header::*)(Arguments...) const>(&Header::when);
};

template <class Header>
concept ReadsEntryRegisters = HasAcceptedWhen<Header, EntryRegisters>;

template <class Header>
concept AcceptsFromSelection =
    HasFromSelection<Header> && HasAcceptedWhen<Header, EntryRegisters, const typename Header::FromSelection &>;

template <class Header>
concept HasEntryPattern = requires(const Header &header) {
  { header.lhs() } -> std::same_as<EntryPattern>;
  { memberOwner<EntryPattern>(&Header::lhs) } -> std::same_as<std::type_identity<Header>>;
};

template <class Header, bool OnRegisters = false> consteval bool checkPreparedMembers() {
  using Prepared = typename Header::Prepared;
  if constexpr (!std::is_class_v<Prepared> || !std::is_aggregate_v<Prepared> || !std::move_constructible<Prepared>) {
    static_assert(std::is_class_v<Prepared> && std::is_aggregate_v<Prepared> && std::move_constructible<Prepared>,
                  "Declare Prepared as a struct with plain value members.");
    return false;
  } else if constexpr (OnRegisters) {
    if constexpr (
        !requires { static_cast<ExactNumber (Header::*)(const Prepared &) const>(&Header::subnormalization); } &&
        !requires { static_cast<Formula (Header::*)(const Prepared &) const>(&Header::subnormalization); }) {
      static_assert(false, "Declare Formula subnormalization(const Prepared &) const for an exact register reading.");
      return false;
    } else if constexpr (
        !requires { static_cast<PlacedCircuit (Header::*)(const Prepared &) const>(&Header::circuit); } &&
        !requires { static_cast<Circuit (Header::*)(const Prepared &) const>(&Header::circuit); }) {
      static_assert(false, "Declare Circuit circuit(const Prepared &) const for an exact register reading.");
      return false;
    }
  } else if constexpr (!requires {
                         static_cast<Formula (Header::*)(const Prepared &) const>(&Header::subnormalization);
                       }) {
    static_assert(false, "Declare Formula subnormalization(const Prepared &) const.");
    return false;
  } else if constexpr (!requires { static_cast<Circuit (Header::*)(const Prepared &) const>(&Header::circuit); }) {
    static_assert(false, "Declare Circuit circuit(const Prepared &) const and return a circuit term.");
    return false;
  }
  return true;
}

template <class Header> consteval bool checkConstruction() {
  if constexpr (std::derived_from<Header, OfferedBySelection>) {
    if constexpr (requires(const Header &header) { header.lhs(); } || requires { &Header::lhs; }) {
      static_assert(false, "a construction offered by selection has no lhs(): selection hands it its piece");
      return false;
    } else if constexpr (!HasFromSelection<Header>) {
      static_assert(false, "Declare FromSelection for the input selection hands to when().");
      return false;
    } else if constexpr (!AcceptsFromSelection<Header>) {
      static_assert(false,
                    "Take FromSelection in Accepted<Prepared> when(EntryRegisters, const FromSelection &) const.");
      return false;
    } else {
      return checkPreparedMembers<Header, true>();
    }
  } else if constexpr (HasFromSelection<Header>) {
    static_assert(false, "Derive from OfferedBySelection when declaring FromSelection.");
    return false;
  } else if constexpr (ReadsEntryRegisters<Header> || HasEntryPattern<Header>) {
    if constexpr (!HasEntryPattern<Header>) {
      static_assert(false, "Declare EntryPattern lhs() const for the exact register reading.");
      return false;
    } else if constexpr (!ReadsEntryRegisters<Header>) {
      static_assert(false, "Declare Accepted<Prepared> when(EntryRegisters) const for an exact register reading.");
      return false;
    } else {
      return checkPreparedMembers<Header, true>();
    }
  } else if constexpr (!HasLeftSide<Header>) {
    static_assert(false, "Declare Pattern lhs() const.");
    return false;
  } else if constexpr (HasPrepared<Header>) {
    if constexpr (!HasAcceptedWhen<Header>) {
      static_assert(
          false, "Return Accepted<Prepared> from when() const (or take EntryRegisters for an exact register reading).");
      return false;
    } else {
      return checkPreparedMembers<Header>();
    }
  } else if constexpr (!HasSubnormalization<Header>) {
    static_assert(false, "Declare Formula subnormalization() const.");
    return false;
  } else if constexpr (!HasCircuit<Header>) {
    static_assert(false, "Declare Circuit circuit() const and return a circuit term.");
    return false;
  } else {
    return checkCondition<Header>();
  }
}

} // namespace detail
// An ordered group of named headers, for example ConstructionList<Identity, Walsh>.
template <class... Headers> struct ConstructionList {
  static_assert((detail::checkConstruction<Headers>() && ...));
  static_assert(
      [] {
        constexpr std::array<std::string_view, sizeof...(Headers)> names{
            std::string_view(Headers::printedName.data(), Headers::printedName.size())...};
        for (std::size_t index = 0; index < names.size(); ++index)
          for (std::size_t earlier = 0; earlier < index; ++earlier)
            if (names[index] == names[earlier])
              return false;
        return true;
      }(),
      "two constructions in this list print the same name");
};

} // namespace marble::declaration
