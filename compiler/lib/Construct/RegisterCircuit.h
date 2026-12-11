#pragma once

#include "Construct/ChildCircuit.h"
#include "Construct/Construction.h"
#include "Construct/Declaration.h"
#include "llvm/ADT/DenseMap.h"

namespace marble::construct {

inline bool operator==(const Leaf::Bound &first, const Leaf::Bound &second) {
  return first.value == second.value && first.rule == second.rule;
}

} // namespace marble::construct

namespace marble::construct::steps {
class StepList;
} // namespace marble::construct::steps

namespace marble::construct::declaration {

struct RegisterCircuitPrice {
  select::Inventory inventory;
  select::CountClaim claim;
  // The plan declined the candidate at match (a step list's PriceContext::decline): not offered, as a refused when();
  // `unfinished` keeps the note that a larger budget might offer it.
  std::optional<std::string> declined;
  std::optional<select::NotFinished> unfinished;
};

// A closed register circuit over exact operands, such as a permutation with padded inputs.
// The plan is immutable and is read once for the symbolic price and again at each written target.
class RegisterCircuit {
public:
  template <class Plan>
  explicit RegisterCircuit(std::shared_ptr<const Plan> plan)
      : plan_(std::move(plan)), planType_(&typeOf<Plan>), count_([](const void *data, MatchContext &match) {
          return priceRegisterCircuit(*static_cast<const Plan *>(data), match);
        }),
        write_([](const void *data, LowerContext &lower, llvm::ArrayRef<circuit::Qubit> input,
                  llvm::ArrayRef<circuit::Qubit> output) {
          return writeRegisterCircuit(*static_cast<const Plan *>(data), lower, input, output);
        }),
        equal_([](const void *a, const void *b) {
          if constexpr (std::equality_comparable<Plan>)
            return *static_cast<const Plan *>(a) == *static_cast<const Plan *>(b);
          return false;
        }),
        target_(&targetFor<Plan>) {}

  [[nodiscard]] mlir::FailureOr<RegisterCircuitPrice> count(MatchContext &match) const {
    return count_(plan_.get(), match);
  }
  [[nodiscard]] mlir::LogicalResult write(LowerContext &lower, llvm::ArrayRef<circuit::Qubit> input,
                                          llvm::ArrayRef<circuit::Qubit> output) const {
    return write_(plan_.get(), lower, input, output);
  }

  [[nodiscard]] std::optional<MissingPrice> missingPrice(math::ExactExprs &exact, const math::Names &names) const {
    return target_->missingPrice(plan_.get(), exact, names);
  }
  [[nodiscard]] std::optional<std::string> refusal(math::ExactExprs &exact, normalize::Queries &queries,
                                                   const math::Names &names) const {
    return target_->refusal(plan_.get(), exact, queries, names);
  }
  [[nodiscard]] std::optional<std::string> foundRefusal(math::ExactExprs &exact, normalize::Queries &queries,
                                                        const math::Names &names) const {
    return target_->foundRefusal(plan_.get(), exact, queries, names);
  }
  [[nodiscard]] mlir::LogicalResult foundBound(LowerContext &lower, math::Names &found) const {
    return target_->foundBound(plan_.get(), lower, found);
  }

  friend bool operator==(const RegisterCircuit &a, const RegisterCircuit &b) {
    return a.planType_ == b.planType_ && (a.plan_ == b.plan_ || a.equal_(a.plan_.get(), b.plan_.get()));
  }

  template <class Plan> [[nodiscard]] const Plan *getIf() const {
    return planType_ == &typeOf<Plan> ? static_cast<const Plan *>(plan_.get()) : nullptr;
  }

private:
  struct TargetReaders {
    std::optional<MissingPrice> (*missingPrice)(const void *, math::ExactExprs &, const math::Names &);
    std::optional<std::string> (*refusal)(const void *, math::ExactExprs &, normalize::Queries &, const math::Names &);
    std::optional<std::string> (*foundRefusal)(const void *, math::ExactExprs &, normalize::Queries &,
                                               const math::Names &);
    mlir::LogicalResult (*foundBound)(const void *, LowerContext &, math::Names &);
  };

  template <class Plan>
  static std::optional<std::string> writeRefusal(const void *value, math::ExactExprs &exact,
                                                 normalize::Queries &queries, const math::Names &names) {
    const auto &plan = *static_cast<const Plan *>(value);
    if constexpr (requires { plan.refusal(exact, queries, names); })
      return plan.refusal(exact, queries, names);
    return std::nullopt;
  }

  template <class Plan>
  static inline const TargetReaders targetFor{
      .missingPrice = [](const void *value, math::ExactExprs &exact,
                         const math::Names &names) -> std::optional<MissingPrice> {
        const auto &plan = *static_cast<const Plan *>(value);
        if constexpr (requires { plan.missingPrice(exact, names); })
          return plan.missingPrice(exact, names);
        else
          return std::nullopt;
      },
      .refusal = writeRefusal<Plan>,
      .foundRefusal = [](const void *value, math::ExactExprs &exact, normalize::Queries &queries,
                         const math::Names &names) -> std::optional<std::string> {
        const auto &plan = *static_cast<const Plan *>(value);
        if constexpr (requires { plan.foundRefusal(exact, queries, names); })
          return plan.foundRefusal(exact, queries, names);
        return writeRefusal<Plan>(value, exact, queries, names);
      },
      .foundBound =
          [](const void *value, LowerContext &lower, math::Names &found) {
            const auto &plan = *static_cast<const Plan *>(value);
            if constexpr (requires { plan.foundBound(lower, found); })
              return plan.foundBound(lower, found);
            return mlir::success();
          }};

  // The address is a type identity even in a build without RTTI.
  template <class Plan> static inline const char typeOf = 0;
  std::shared_ptr<const void> plan_;
  const char *planType_;
  mlir::FailureOr<RegisterCircuitPrice> (*count_)(const void *, MatchContext &);
  mlir::LogicalResult (*write_)(const void *, LowerContext &, llvm::ArrayRef<circuit::Qubit>,
                                llvm::ArrayRef<circuit::Qubit>);
  bool (*equal_)(const void *, const void *);
  const TargetReaders *target_;
};

struct RegisterCircuitChoice {
  RegisterCircuit circuit;
  std::string detail;
  bool sigma1 = false;
  bool isometry = false;
  bool coisometry = false;
  std::optional<math::XId> rowSum;
  std::optional<math::XId> colSum;
  std::vector<StateTerm> state;

  bool provesFixedDiagonalNorm = false;
  std::optional<FixedStateFactors> fixedStates;
  bool fallback = false;
  std::string route;
  std::optional<math::XId> alpha;
  std::vector<Leaf::Bound> lower;

  friend bool operator==(const RegisterCircuitChoice &, const RegisterCircuitChoice &) = default;
};

using RegisterCircuitChoices = llvm::SmallVector<RegisterCircuitChoice, 2>;

class RegisterMatch;
// A circuit() written in CircuitWords.h's verbs on an entry's registers, read into the step list: one choice per
// alternative (StepRegisters.cpp). `rebuild` builds the circuit again for the repeatability check (null: none);
// `subnormalization` reads the header's subnormalization for the alternative being priced; `sizes` is the condition
// of accept_at_sizes_where (none: the construction applies at every size), read into the plan's size premises.
[[nodiscard]] mlir::FailureOr<RegisterCircuitChoices>
readStepChoices(RegisterMatch &reading, marble::declaration::Circuit circuit, std::string_view printedName,
                std::string_view detail, llvm::function_ref<marble::declaration::Circuit()> rebuild,
                llvm::function_ref<std::optional<math::XId>()> subnormalization,
                std::optional<marble::declaration::Condition> sizes);

// The same reading for a construction selection composes as a node around parts it chose: the circuit as its one step
// list (no alternatives), the exact angles its rotations turn by evaluated in a first step that writes nothing, so
// that an angle with no value at a size declines the node before any gate is written.
[[nodiscard]] mlir::FailureOr<std::shared_ptr<const steps::StepList>>
readNodeSteps(RegisterMatch &reading, marble::declaration::Circuit circuit, std::string_view printedName);

// Price of the operations that surround each of several alternatives.
struct RegisterPartsPrice {
  std::vector<select::Inventory> before;
  std::vector<select::Inventory> after;
  llvm::SmallVector<math::XId, 2> held;
};

// A value a reader of the entry found and a term holds (a matrix with known entries
// held as what its readers computed, such as its unitary completion at a bound, or a Pauli matrix's letters), typed
// without RTTI: as<T>() gives it back only as the type it was stored as. Equal to another holding the same object.
// Its type may answer, as a register circuit plan does, where it cannot be written at a target (refusal,
// foundRefusal), its found bound there (foundBound) and why it has no price there (missingPrice): members of T with
// those names and RegisterCircuit's plan signatures; a step list asks every found value it reads (StepPlan).
class FoundValue {
public:
  template <class T> [[nodiscard]] static FoundValue of(T value) {
    return sharing(std::make_shared<const T>(std::move(value)));
  }
  // The found value of an object another holder keeps: equal to every found value made from the same pointer. A
  // form that reads a part of a found value and notes it for the list shares it this way, so that reading the same
  // circuit again notes an equal value.
  template <class T> [[nodiscard]] static FoundValue sharing(std::shared_ptr<const T> value) {
    FoundValue found;
    found.tag_ = &tagOf<T>;
    found.value_ = std::move(value);
    found.target_ = &targetFor<T>;
    return found;
  }
  template <class T> [[nodiscard]] const T *as() const {
    return tag_ == &tagOf<T> ? static_cast<const T *>(value_.get()) : nullptr;
  }
  friend bool operator==(const FoundValue &a, const FoundValue &b) { return a.tag_ == b.tag_ && a.value_ == b.value_; }

  [[nodiscard]] std::optional<MissingPrice> missingPrice(math::ExactExprs &exact, const math::Names &names) const {
    return target_ ? target_->missingPrice(value_.get(), exact, names) : std::nullopt;
  }
  [[nodiscard]] std::optional<std::string> refusal(math::ExactExprs &exact, normalize::Queries &queries,
                                                   const math::Names &names) const {
    return target_ ? target_->refusal(value_.get(), exact, queries, names) : std::nullopt;
  }
  [[nodiscard]] std::optional<std::string> foundRefusal(math::ExactExprs &exact, normalize::Queries &queries,
                                                        const math::Names &names) const {
    return target_ ? target_->foundRefusal(value_.get(), exact, queries, names) : std::nullopt;
  }
  [[nodiscard]] mlir::LogicalResult foundBound(LowerContext &lower, math::Names &found) const {
    return target_ ? target_->foundBound(value_.get(), lower, found) : mlir::success();
  }

private:
  struct TargetReaders {
    std::optional<MissingPrice> (*missingPrice)(const void *, math::ExactExprs &, const math::Names &);
    std::optional<std::string> (*refusal)(const void *, math::ExactExprs &, normalize::Queries &, const math::Names &);
    std::optional<std::string> (*foundRefusal)(const void *, math::ExactExprs &, normalize::Queries &,
                                               const math::Names &);
    mlir::LogicalResult (*foundBound)(const void *, LowerContext &, math::Names &);
  };
  template <class T>
  static std::optional<std::string> refusalOf(const void *value, math::ExactExprs &exact, normalize::Queries &queries,
                                              const math::Names &names) {
    const auto &held = *static_cast<const T *>(value);
    if constexpr (requires { held.refusal(exact, queries, names); })
      return held.refusal(exact, queries, names);
    return std::nullopt;
  }
  template <class T>
  static inline const TargetReaders targetFor{
      .missingPrice = [](const void *value, math::ExactExprs &exact,
                         const math::Names &names) -> std::optional<MissingPrice> {
        const auto &held = *static_cast<const T *>(value);
        if constexpr (requires { held.missingPrice(exact, names); })
          return held.missingPrice(exact, names);
        else
          return std::nullopt;
      },
      .refusal = refusalOf<T>,
      .foundRefusal = [](const void *value, math::ExactExprs &exact, normalize::Queries &queries,
                         const math::Names &names) -> std::optional<std::string> {
        const auto &held = *static_cast<const T *>(value);
        if constexpr (requires { held.foundRefusal(exact, queries, names); })
          return held.foundRefusal(exact, queries, names);
        return refusalOf<T>(value, exact, queries, names);
      },
      .foundBound =
          [](const void *value, LowerContext &lower, math::Names &found) {
            const auto &held = *static_cast<const T *>(value);
            if constexpr (requires { held.foundBound(lower, found); })
              return held.foundBound(lower, found);
            return mlir::success();
          }};
  template <class T> static constexpr char tagOf = 0;
  const void *tag_ = nullptr;
  std::shared_ptr<const void> value_;
  const TargetReaders *target_ = nullptr;
};

// The original entry and its exact readings. A checked header can read this entry without rebuilding it.
class RegisterMatch {
public:
  MatchContext &context;
  const normalize::Term &entry;
  const normalize::Env &environment;
  std::optional<marble::declaration::EntryPattern> pattern;
  static inline thread_local RegisterMatch *active = nullptr;

  RegisterMatch(MatchContext &match, const normalize::Term &term, const normalize::Env &env,
                const marble::declaration::detail::Arena &arena)
      : context(match), entry(term), environment(env), terms(arena) {}

  void recordFailure() { failed_ = true; }
  [[nodiscard]] bool failed() const { return failed_; }
  [[nodiscard]] marble::declaration::ExactNumber exact_number(math::XId value);
  [[nodiscard]] marble::declaration::PlacedCircuit placed_registers(RegisterCircuitChoices choices);
  // A matrix found from the entry or handed by selection, held as the value its readers computed (FoundValue).
  [[nodiscard]] marble::declaration::Matrix found_value(FoundValue value);
  [[nodiscard]] const FoundValue *found_of(marble::declaration::detail::NodeId matrix) const;
  // A binder term (a repeat's index) reads as this exact value in exact_value (the step list's exact parameter).
  void bind_binder(marble::declaration::detail::NodeId binder, math::XId variable);
  [[nodiscard]] std::optional<math::XId> exact_value(marble::declaration::Formula formula) const;
  [[nodiscard]] std::optional<math::XId> exact_value(marble::declaration::detail::NodeId term) const;
  // An Index bound to an exact value found from the entry.
  [[nodiscard]] marble::declaration::Index exact_index(math::XId value);
  // An enclosing family's index (its component, the innermost family of the name) as an Index term, and the
  // family and component a term names (qubits_holding reads them).
  struct FamilyIndex {
    std::string family;
    unsigned component = 0;
  };
  [[nodiscard]] marble::declaration::Index family_index(std::string_view family, unsigned component);
  [[nodiscard]] const FamilyIndex *family_index_of(marble::declaration::detail::NodeId index) const;
  // The parts selection composes a node's construction around (part_chosen_by_selection), by index: the
  // subnormalization of the circuit chosen for each, none where it is not chosen yet.
  std::vector<std::optional<math::XId>> nodeParts;
  // The subnormalization of a part of the node, or of a product of its parts (the product of theirs); none for
  // another matrix or a part not chosen yet.
  [[nodiscard]] std::optional<math::XId> node_parts_subnormalization(marble::declaration::detail::NodeId matrix) const;
  // A matrix found from the entry, held as its admitted circuits, best first (circuit_of reads them).
  [[nodiscard]] marble::declaration::Matrix found_matrix(std::vector<ChildCircuit> circuits);
  [[nodiscard]] const std::vector<ChildCircuit> *circuits_of(marble::declaration::detail::NodeId matrix) const;
  // Which admitted circuit subnormalization_of(matrix) reads: the first, or the alternative being priced.
  std::size_t candidate = 0;
  [[nodiscard]] const RegisterCircuitChoices *choices(marble::declaration::Circuit term) const;
  [[nodiscard]] mlir::FailureOr<const RegisterPartsPrice *>
  pricePartsOnce(const void *coordinates, llvm::function_ref<mlir::FailureOr<RegisterPartsPrice>()> count) {
    if (const auto priced = sharedPrices_.find(coordinates); priced != sharedPrices_.end())
      return &priced->second;
    auto price = count();
    if (mlir::failed(price))
      return mlir::failure();
    return &sharedPrices_.try_emplace(coordinates, *std::move(price)).first->second;
  }
  const marble::declaration::detail::Arena &terms;
  [[nodiscard]] bool readPattern(marble::declaration::EntryPattern expected, std::source_location source) const;
  void confirmPatternMatch() { matchedEntryPattern_ = true; }

private:
  friend class ConstructionHost;
  llvm::SmallDenseMap<std::size_t, math::XId, 2> exactNumbers_;
  llvm::SmallDenseMap<std::size_t, FoundValue, 1> foundValues_;
  llvm::SmallDenseMap<std::size_t, RegisterCircuitChoices, 2> placedCircuits_;
  llvm::SmallDenseMap<const void *, RegisterPartsPrice, 2> sharedPrices_;
  llvm::SmallDenseMap<std::size_t, std::vector<ChildCircuit>, 1> foundMatrices_;
  llvm::SmallDenseMap<std::size_t, FamilyIndex, 1> familyIndices_; //
  bool failed_ = false;
  bool matchedEntryPattern_ = false;
};

} // namespace marble::construct::declaration

namespace marble::declaration::detail {

struct EntryRegistersAccess {
  static EntryRegisters view(construct::declaration::RegisterMatch &match) { return EntryRegisters(match); }
  static construct::declaration::RegisterMatch &reading(const EntryRegisters &subject) { return subject.match_; }
};

} // namespace marble::declaration::detail
