#pragma once

#include <iterator>

#include "Construct/Construction.h"
#include "Construct/Declaration.h"
#include "Construct/MatrixFacts.h"
#include "Construct/RegisterCircuit.h"

namespace marble::normalize::declaration {
class Matrix;
}

namespace marble::construct::steps {
class StepList;
}

namespace marble::construct::declaration {

class Circuit;

// A construction's author members share one declaration arena.
class ConstructionHost final : public construct::Construction {
public:
  struct RegisterMembers {
    llvm::function_ref<marble::declaration::Condition()> when;
    llvm::function_ref<marble::declaration::Formula()> subnormalization;
    llvm::function_ref<marble::declaration::Circuit()> circuit;
    bool checkRepeatability = false;
    llvm::function_ref<std::optional<marble::declaration::RealizationDescription>()> realization = nullptr;
    // The header's optional description(const Prepared &): the record's text of each circuit it writes, in the order
    // of its alternatives (one text: every circuit's); null, or none: the steps' own, else the header's name.
    llvm::function_ref<std::optional<std::vector<std::string>>()> description = nullptr;
    // The condition of accept_at_sizes_where (null, or none: every size).
    llvm::function_ref<std::optional<marble::declaration::Condition>()> sizes = nullptr;
    // The header's optional facts(const Prepared &) about its matrix (null, or none: it claims none).
    llvm::function_ref<std::optional<marble::declaration::MatrixFacts>()> facts = nullptr;
  };

  struct Members {
    llvm::function_ref<marble::declaration::Pattern()> lhs;
    RegisterMembers circuitMembers;
  };

  using OneMatch = mlir::FailureOr<std::optional<Leaf>>;
  using ReadMembers = llvm::function_ref<OneMatch(const Members &)>;
  using BuildMembers = OneMatch (*)(ReadMembers);
  using RegisterMatches = mlir::FailureOr<MatchCandidates>;
  using ReadRegisterMembers = llvm::function_ref<RegisterMatches(const RegisterMembers &)>;
  using BuildSelectedMembers = llvm::function_ref<RegisterMatches(RegisterMatch &, ReadRegisterMembers)>;
  using BuildRegisterMembers = RegisterMatches (*)(RegisterMatch &, ReadRegisterMembers);

  // `fallback`: the header's descriptor says `.fallback` (the circuit of last resort for any entry).
  ConstructionHost(std::string_view family, std::string_view detail, std::string_view printedName,
                   BuildMembers buildMembers, bool fallback = false)
      : family_(family), detail_(detail), printedName_(printedName), buildMembers_(buildMembers), fallback_(fallback) {}

  ConstructionHost(std::string_view family, std::string_view detail, std::string_view printedName,
                   BuildRegisterMembers buildMembers, bool fallback = false)
      : family_(family), detail_(detail), printedName_(printedName), buildRegisterMembers_(buildMembers),
        fallback_(fallback) {}

  ConstructionHost(std::string_view family, std::string_view detail, std::string_view printedName)
      : family_(family), detail_(detail), printedName_(printedName), selectedPart_(true) {}

  [[nodiscard]] std::string_view name() const final { return family_; }
  [[nodiscard]] const ConstructionHost *declaredHeader() const final { return this; }

  // Give the generated checks a pattern while its declaration arena is alive.
  mlir::LogicalResult readPattern(MatchContext &match, normalize::TermId subject,
                                  llvm::function_ref<void(const normalize::declaration::Matrix &)> visit) const;

  mlir::FailureOr<MatchCandidates> matchCandidates(MatchContext &match, const normalize::Term &term,
                                                   const normalize::Env &env) const final;
  mlir::LogicalResult lower(LowerContext &lower, const Leaf &leaf, llvm::ArrayRef<circuit::Qubit> in,
                            llvm::ArrayRef<circuit::Qubit> out) const final;

  std::optional<MissingPrice> missingPrice(math::ExactExprs &exact, const math::Names &names,
                                           const Leaf &leaf) const final;
  std::optional<std::string> refusal(math::ExactExprs &exact, normalize::Queries &queries, const math::Names &names,
                                     const Leaf &leaf) const final;
  std::optional<std::string> foundRefusal(math::ExactExprs &exact, normalize::Queries &queries,
                                          const math::Names &names, const Leaf &leaf) const final;
  mlir::LogicalResult foundBound(LowerContext &lower, const Leaf &leaf, math::Names &found) const final;

  // The choice's leaf; none where its plan declined the candidate (`unfinished` then takes the plan's note).
  [[nodiscard]] mlir::FailureOr<std::optional<Leaf>>
  placeRegisters(MatchContext &match, math::XId alpha, const RegisterCircuitChoice &choice,
                 std::optional<select::NotFinished> *unfinished = nullptr) const;
  [[nodiscard]] const RegisterCircuit *registerCircuit(const Leaf &leaf) const;
  RegisterMatches matchSelected(MatchContext &match, const normalize::Term &term, const normalize::Env &env,
                                BuildSelectedMembers build) const;

private:
  struct Data;
  RegisterMatches matchRegisters(MatchContext &match, const normalize::Term &term, const normalize::Env &env) const;
  RegisterMatches readRegisterEntry(MatchContext &match, const normalize::Term &term, const normalize::Env &env,
                                    BuildSelectedMembers build) const;
  RegisterMatches readRegisters(RegisterMatch &reading, const marble::declaration::detail::Arena &terms,
                                const RegisterMembers &members) const;
  OneMatch matchBothDirections(MatchContext &match, normalize::TermId body, const normalize::Env &env,
                               std::optional<math::ExprId> factor, std::optional<select::NotFinished> &unfinished,
                               bool &mayRecoverScale) const;
  OneMatch matchSubject(MatchContext &match, normalize::TermId body, const normalize::Env &env,
                        std::optional<math::ExprId> factor, std::optional<select::NotFinished> &unfinished,
                        bool transpose, bool &symmetric, normalize::TermId represented, bool &mayRecoverScale) const;
  OneMatch accept(MatchContext &match, Circuit &circuit, math::XId alpha, normalize::TermId body,
                  std::optional<math::ExprId> factor, std::optional<select::NotFinished> &unfinished,
                  std::string detail) const;
  // The leaf of a Pattern header whose circuit is read into the step list.
  OneMatch acceptSteps(MatchContext &match, const steps::StepList &list, MatrixType type, math::XId alpha,
                       normalize::TermId body, std::optional<math::ExprId> factor,
                       std::optional<std::string> realization) const;

  const std::string_view family_;
  const std::string_view detail_;
  const std::string_view printedName_;
  const BuildMembers buildMembers_ = nullptr;
  const BuildRegisterMembers buildRegisterMembers_ = nullptr;
  const bool selectedPart_ = false;
  const bool fallback_ = false;
};

// The descriptor's `.fallback`, where the header's descriptor has the field.
template <class Header> constexpr bool fallbackOf() {
  if constexpr (requires { Header::fallback; })
    return static_cast<bool>(Header::fallback);
  else
    return false;
}

// Prepared lives with the matcher callback. Both readers borrow the same accepted value.
template <class Header, class Read, class When>
decltype(auto) readCircuitMembers(const Header &header, Read &&read, When &&when) {
  namespace typed = marble::declaration;
  if constexpr (!std::same_as<std::invoke_result_t<When &&>, typed::Condition>) {
    using Prepared = typename Header::Prepared;
    std::optional<typed::Accepted<Prepared>> answer;
    const auto prepared = [&]() -> const Prepared * {
      if (!answer)
        return nullptr;
      const auto values = typed::detail::AcceptedAccess::values(*answer);
      if (values.size() > 1)
        typed::detail::DeclarationBuild::reportIssue(
            "Return multiple prepared values only for a piece offered by selection", std::source_location::current());
      return values.empty() ? nullptr : &values.front();
    };
    const auto readPrepared = [&]<class Result>(auto &&readValue, std::type_identity<Result>) -> std::optional<Result> {
      if (const auto *value = prepared()) {
        auto result = std::forward<decltype(readValue)>(readValue)(*value);
        using MemberResult = std::remove_cv_t<decltype(result)>;
        if constexpr (std::same_as<MemberResult, typed::ExactNumber>)
          return typed::detail::RegisterTermAccess::formula(result);
        else if constexpr (std::same_as<MemberResult, typed::PlacedCircuit>)
          return typed::detail::RegisterTermAccess::circuit(result);
        else
          return result;
      }
      typed::detail::DeclarationBuild::reportIssue("Read the construction only after when() accepts",
                                                   std::source_location::current());
      return std::nullopt;
    };
    const auto guard = [&]() -> typed::Condition {
      const auto &accepted = answer.emplace(std::forward<When>(when)());
      if (!prepared())
        return false;
      return typed::detail::AcceptedAccess::condition(accepted);
    };
    const auto subnormalization = [&] {
      return readPrepared([&](const Prepared &value) { return header.subnormalization(value); },
                          std::type_identity<typed::Formula>{})
          .value_or(typed::detail::Access::value<typed::Formula>({}));
    };
    const auto circuit = [&] {
      return readPrepared([&](const Prepared &value) { return header.circuit(value); },
                          std::type_identity<typed::Circuit>{})
          .value_or(typed::detail::Access::value<typed::Circuit>({}));
    };
    const auto sizes = [&]() -> std::optional<typed::Condition> {
      return answer ? typed::detail::AcceptedAccess::sizes(*answer) : std::nullopt;
    };
    const auto facts = [&]() -> std::optional<typed::MatrixFacts> {
      if constexpr (requires { header.facts(std::declval<const Prepared &>()); })
        return readPrepared([&](const Prepared &value) { return header.facts(value); },
                            std::type_identity<typed::MatrixFacts>{});
      else
        return std::nullopt;
    };
    const auto realization = [&]() -> std::optional<typed::RealizationDescription> {
      if constexpr (requires { header.realization(std::declval<const Prepared &>()); })
        return readPrepared([&](const Prepared &value) { return header.realization(value); },
                            std::type_identity<typed::RealizationDescription>{});
      else
        return std::nullopt;
    };
    const auto description = [&]() -> std::optional<std::vector<std::string>> {
      if constexpr (requires { header.description(std::declval<const Prepared &>()); })
        return readPrepared([&](const Prepared &value) { return header.description(value); },
                            std::type_identity<std::vector<std::string>>{});
      else
        return std::nullopt;
    };
    // NOLINTNEXTLINE(misc-const-correctness): assigned below where the header has a realization or description
    ConstructionHost::RegisterMembers members{.when = guard,
                                              .subnormalization = subnormalization,
                                              .circuit = circuit,
                                              .checkRepeatability = true,
                                              .sizes = sizes,
                                              .facts = facts};
    if constexpr (requires { header.realization(std::declval<const Prepared &>()); })
      members.realization = realization;
    if constexpr (requires { header.description(std::declval<const Prepared &>()); })
      members.description = description;
    return std::forward<Read>(read)(members);
  } else {
    return std::forward<Read>(read)(
        ConstructionHost::RegisterMembers{.when = when,
                                          .subnormalization = [&] { return header.subnormalization(); },
                                          .circuit = [&] { return header.circuit(); }});
  }
}

template <class Header, class Read, class When>
decltype(auto) readMembers(const Header &header, Read &&read, When &&when) {
  return readCircuitMembers(
      header,
      [&](const ConstructionHost::RegisterMembers &members) {
        const auto lhs = [&] { return header.lhs(); };
        if constexpr (requires { header.realization(); }) {
          if (!members.realization) {
            const auto realization = [&]() -> std::optional<marble::declaration::RealizationDescription> {
              return header.realization();
            };
            auto described = members;
            described.realization = realization;
            return std::forward<Read>(read)(ConstructionHost::Members{.lhs = lhs, .circuitMembers = described});
          }
        }
        return std::forward<Read>(read)(ConstructionHost::Members{.lhs = lhs, .circuitMembers = members});
      },
      std::forward<When>(when));
}

template <class Header> const ConstructionHost &constructionFor() {
  namespace typed = marble::declaration;
  static_assert(typed::detail::checkConstruction<Header>());
  constexpr std::string_view printedName(Header::printedName.data(), Header::printedName.size());
  if constexpr (typed::detail::HasFromSelection<Header>) {
    static const ConstructionHost construction(Header::family, Header::name, printedName);
    return construction;
  } else if constexpr (typed::detail::ReadsEntryRegisters<Header>) {
    static const ConstructionHost construction(
        Header::family, Header::name, printedName,
        [](RegisterMatch &match, ConstructionHost::ReadRegisterMembers read) {
          const Header header;
          match.pattern = header.lhs();
          return readCircuitMembers(header, read,
                                    [&] { return header.when(typed::detail::EntryRegistersAccess::view(match)); });
        },
        fallbackOf<Header>());
    return construction;
  } else {
    static const ConstructionHost construction(
        Header::family, Header::name, printedName,
        [](ConstructionHost::ReadMembers read) {
          const Header header;
          return readMembers(header, read, [&] { return header.when(); });
        },
        fallbackOf<Header>());
    return construction;
  }
}

template <class Header>
mlir::FailureOr<std::vector<Leaf>> selectedLeaves(MatchContext &match, const normalize::Term &term,
                                                  const normalize::Env &env,
                                                  const typename Header::FromSelection &input) {
  namespace typed = marble::declaration;
  auto found = constructionFor<Header>().matchSelected(
      match, term, env, [&](RegisterMatch &reading, ConstructionHost::ReadRegisterMembers read) {
        const Header header;
        const auto answer = header.when(typed::detail::EntryRegistersAccess::view(reading), input);
        const auto prepared = typed::detail::AcceptedAccess::values(answer);
        if (prepared.empty())
          return read({.when = []() -> typed::Condition { return false; }});
        std::vector<Leaf> leaves;
        for (const auto &value : prepared) {
          auto alternative =
              read({.when = [&] { return typed::detail::AcceptedAccess::condition(answer); },
                    .subnormalization =
                        [&] { return typed::detail::RegisterTermAccess::formula(header.subnormalization(value)); },
                    .circuit = [&] { return typed::detail::RegisterTermAccess::circuit(header.circuit(value)); },
                    .checkRepeatability = true,
                    .description = [&]() -> std::optional<std::vector<std::string>> {
                      if constexpr (requires { header.description(value); })
                        return header.description(value);
                      else
                        return std::nullopt;
                    },
                    .sizes = [&] { return typed::detail::AcceptedAccess::sizes(answer); },
                    // a selected header's facts() are claimed as a header's are
                    .facts = [&]() -> std::optional<typed::MatrixFacts> {
                      if constexpr (requires { header.facts(value); })
                        return header.facts(value);
                      else
                        return std::nullopt;
                    }});
          if (mlir::failed(alternative))
            return ConstructionHost::RegisterMatches(mlir::failure());
          if (auto placed = std::move(*alternative).take(reading.context.searchOutcome))
            llvm::append_range(leaves, std::ranges::subrange(std::make_move_iterator(placed->begin()),
                                                             std::make_move_iterator(placed->end())));
        }
        return ConstructionHost::RegisterMatches(MatchCandidates::finished(std::move(leaves)));
      });
  if (mlir::failed(found))
    return mlir::failure();
  auto leaves = std::move(*found).take(match.searchOutcome);
  return leaves ? *std::move(leaves) : std::vector<Leaf>{};
}

template <class Header>
mlir::FailureOr<std::optional<Leaf>> selectedLeaf(MatchContext &match, const normalize::Term &term,
                                                  const normalize::Env &env,
                                                  const typename Header::FromSelection &input) {
  auto leaves = selectedLeaves<Header>(match, term, env, input);
  if (mlir::failed(leaves))
    return mlir::failure();
  if (leaves->empty())
    return std::optional<Leaf>{};
  if (leaves->size() != 1)
    return match.reportInternalError(std::string_view(Header::printedName.data(), Header::printedName.size()),
                                     "Return one placed register circuit for a selected matrix");
  return std::optional(std::move(leaves->front()));
}

template <class... Headers> auto constructionsFor(marble::declaration::ConstructionList<Headers...>) {
  return std::array<const construct::Construction *, sizeof...(Headers)>{&constructionFor<Headers>()...};
}

} // namespace marble::construct::declaration
