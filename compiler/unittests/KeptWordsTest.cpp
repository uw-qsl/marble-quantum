// The words a compilation keeps (Support/KeptWords.h) are stated for each kind of thing kept, never read from the bytes
// a type takes under one standard library: the same compilation takes the same steps on every platform. A string, a map
// or a function takes more bytes under one library than another; its words here are its kind's, everywhere.
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

#include <gtest/gtest.h>

#include "Select/CountClaim.h"
#include "Select/Inventory.h"
#include "Support/KeptWords.h"
#include "llvm/ADT/DenseMap.h"

namespace marble::select {
namespace {

// Whether a kind's words are stated (a kind stated nowhere is a compile error where it is counted).
template <class T>
concept Counted = requires { KeptWordsOf<T>::value; };

struct Unstated {
  int field = 0;
};
struct Stated {
  std::string name;
  std::optional<math::XId> id;
  static constexpr std::uint64_t kWords = kKeptWords<decltype(name)> + kKeptWords<decltype(id)>;
};
struct Empty {};

TEST(KeptWords, EachKindIsStatedAndCompositesAreTheSumsOfTheirParts) {
  // scalars and exact numbers
  static_assert(kKeptWords<bool> == 1 && kKeptWords<std::uint32_t> == 1 && kKeptWords<const Unstated *> == 1);
  static_assert(kKeptWords<math::XId> == 1 && kKeptWords<math::ExprId> == 1 && kKeptWords<math::Integer> == 1);
  static_assert(kKeptWords<math::Rational> == 2 && kKeptWords<math::Dyadic> == 4 && kKeptWords<math::OpenInteger> == 2);
  // containers by their own words, whatever they hold, and whatever the library lays them out as
  static_assert(kKeptWords<std::string> == 3 && kKeptWords<std::vector<Tally>> == 3);
  static_assert(kKeptWords<std::map<std::string, Tally>> == 3 && kKeptWords<std::unordered_map<int, int>> == 3);
  static_assert(kKeptWords<std::shared_ptr<const Tally>> == 2 && kKeptWords<std::unique_ptr<Tally>> == 1);
  // composites: the sums of their parts, an optional's flag and a variant's index beside them
  static_assert(kKeptWords<std::optional<math::XId>> == 2);
  static_assert(kKeptWords<std::pair<const std::pair<unsigned, unsigned>, math::XId>> == 3);
  static_assert(kKeptWords<std::tuple<std::uint64_t, std::uint32_t, std::uint32_t>> == 3);
  static_assert(kKeptWords<std::variant<CountBound, ExactCount, ExactCountWhere>> == 4);
  static_assert(kKeptWords<Stated> == 5 && kKeptWords<const Stated> == 5 && kKeptWords<Empty> == 0);
  static_assert(kKeptWords<Tally> == 19 && kKeptWords<Registers> == 8 && kKeptWords<GateCost> == 7);
  // an open-addressed map's entry is its value; a node's entry adds the node's links
  static_assert(kKeptWords<llvm::DenseMap<std::uint64_t, Registers>::value_type> == 9);
  static_assert(kTreeEntryWords<std::pair<const std::pair<unsigned, unsigned>, Tally>> == 25);
  static_assert(kHashEntryWords<std::pair<const Unstated *const, Stated>> == 9);
  // a kind stated nowhere has no words to read
  static_assert(Counted<Stated> && !Counted<Unstated> && !Counted<std::function<void()>>);
  SUCCEED();
}

} // namespace
} // namespace marble::select
