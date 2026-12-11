#pragma once

// The words a compiler's kept storage takes, as math::Context counts what a compilation keeps (keep_storage,
// try_keep_storage: each word charged the price of building it). The words are stated for each kind of thing kept, the
// same on every platform, and never read from the bytes a type takes on one: a string, a map or a function takes more
// bytes under one standard library than under another, and a compilation takes the same steps, is refused at the same
// budgets and prints the same report wherever it runs. The kinds (kKeptWords<T>):
// - a scalar (an exact integer's handle, an id, a count, a flag, an enumerator, a pointer, an MLIR type): one word; an
//   exact rational two (its numerator and denominator); a dyadic four (its exponent, its size and two words of digits);
// - a pair, a tuple or a structure: the words of its fields. A structure states them as its kWords, beside its fields,
//   so that a field added there is counted there; an empty one takes none;
// - an optional: its value's words and one for whether it holds one; a variant: its largest alternative's and one;
// - a shared pointer: two words (the object's and its block's); a unique pointer one; a view of an array two;
// - a vector, a string, a list, an ordered or a hashed container: its own three words; its entries are counted where
//   they are kept: an entry of an ordered container (std::map, std::set) with the three links and the color its node
//   keeps beside its value (kTreeEntryWords), of a hashed one (std::unordered_map) with its node's link and hash and
//   its bucket's pointer (kHashEntryWords), of an open-addressed one (llvm::DenseMap) its value's words alone.
// A kind stated nowhere is a compile error where it is counted. Example: an entry of a
// std::map<std::pair<unsigned, unsigned>, Tally>, a Tally's fields taking 19 words, takes 2 + 19 + 4 = 25 words.

#include "marble/math/Dyadic.h"
#include "marble/math/ExactExpr.h"
#include "marble/math/Ids.h"
#include "marble/math/Integer.h"
#include "marble/math/OpenInteger.h"
#include "marble/math/Rational.h"
#include "mlir/IR/Types.h"
#include "llvm/ADT/ArrayRef.h"

#include <algorithm>
#include <concepts>
#include <cstdint>
#include <list>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

namespace marble {

// The words a T takes where it is kept (above), each kind stated by a specialization below.
template <class T> struct KeptWordsOf;
template <class T> inline constexpr std::uint64_t kKeptWords = KeptWordsOf<std::remove_cv_t<T>>::value;

namespace kept_detail {
template <std::uint64_t N> using Words = std::integral_constant<std::uint64_t, N>;
// A container's own words: the pointer to its entries, its size and its room (or its two ends and its size).
inline constexpr std::uint64_t kContainerWords = 3;
template <class T>
concept Scalar =
    std::is_arithmetic_v<T> || std::is_enum_v<T> || std::is_pointer_v<T> || std::derived_from<T, mlir::Type>;
template <class T>
concept States = requires {
  { T::kWords } -> std::convertible_to<std::uint64_t>;
};
template <class T>
concept NamedPair = !States<T> && std::derived_from<T, std::pair<typename T::first_type, typename T::second_type>> &&
                    !std::same_as<T, std::pair<typename T::first_type, typename T::second_type>>;
} // namespace kept_detail

template <kept_detail::Scalar T> struct KeptWordsOf<T> : kept_detail::Words<1> {};
template <kept_detail::States T> struct KeptWordsOf<T> : kept_detail::Words<T::kWords> {};
template <class T>
  requires(std::is_empty_v<T> && !kept_detail::States<T>)
struct KeptWordsOf<T> : kept_detail::Words<0> {};
template <> struct KeptWordsOf<math::XId> : kept_detail::Words<1> {};
template <class Tag> struct KeptWordsOf<math::Id<Tag>> : kept_detail::Words<1> {};
template <> struct KeptWordsOf<math::Integer> : kept_detail::Words<1> {};
template <> struct KeptWordsOf<math::Rational> : kept_detail::Words<2> {};
template <> struct KeptWordsOf<math::Dyadic> : kept_detail::Words<4> {};
template <> struct KeptWordsOf<math::OpenInteger> : kept_detail::Words<2> {}; // its digits and its expression
template <class A, class B> struct KeptWordsOf<std::pair<A, B>> : kept_detail::Words<kKeptWords<A> + kKeptWords<B>> {};
// a pair under another name, as an llvm::DenseMap keeps its entries
template <kept_detail::NamedPair T>
struct KeptWordsOf<T> : KeptWordsOf<std::pair<typename T::first_type, typename T::second_type>> {};
template <class... Ts> struct KeptWordsOf<std::tuple<Ts...>> : kept_detail::Words<(kKeptWords<Ts> + ... + 0)> {};
template <class T> struct KeptWordsOf<std::optional<T>> : kept_detail::Words<kKeptWords<T> + 1> {};
template <class... Ts>
struct KeptWordsOf<std::variant<Ts...>> : kept_detail::Words<std::max({kKeptWords<Ts>...}) + 1> {};
template <class T> struct KeptWordsOf<std::shared_ptr<T>> : kept_detail::Words<2> {};
template <class T, class D> struct KeptWordsOf<std::unique_ptr<T, D>> : kept_detail::Words<1> {};
template <class T> struct KeptWordsOf<llvm::ArrayRef<T>> : kept_detail::Words<2> {};
template <class... Ts> struct KeptWordsOf<std::vector<Ts...>> : kept_detail::Words<kept_detail::kContainerWords> {};
template <class... Ts>
struct KeptWordsOf<std::basic_string<Ts...>> : kept_detail::Words<kept_detail::kContainerWords> {};
template <class... Ts> struct KeptWordsOf<std::list<Ts...>> : kept_detail::Words<kept_detail::kContainerWords> {};
template <class... Ts> struct KeptWordsOf<std::map<Ts...>> : kept_detail::Words<kept_detail::kContainerWords> {};
template <class... Ts> struct KeptWordsOf<std::set<Ts...>> : kept_detail::Words<kept_detail::kContainerWords> {};
template <class... Ts>
struct KeptWordsOf<std::unordered_map<Ts...>> : kept_detail::Words<kept_detail::kContainerWords> {};
template <class... Ts>
struct KeptWordsOf<std::unordered_set<Ts...>> : kept_detail::Words<kept_detail::kContainerWords> {};

// An entry of a node-based ordered container (std::map, std::set): its value, and its node's three links and color.
inline constexpr std::uint64_t kTreeLinkWords = 4;
template <class Value> inline constexpr std::uint64_t kTreeEntryWords = kKeptWords<Value> + kTreeLinkWords;
// An entry of a node-based hashed container (std::unordered_map, std::unordered_set): its value, its node's link to the
// next and its hash, and its bucket's pointer.
inline constexpr std::uint64_t kHashLinkWords = 3;
template <class Value> inline constexpr std::uint64_t kHashEntryWords = kKeptWords<Value> + kHashLinkWords;
// The block a shared pointer's object is kept in beside it (std::make_shared): its two counts and what frees it.
inline constexpr std::uint64_t kSharedBlockWords = 3;

} // namespace marble
