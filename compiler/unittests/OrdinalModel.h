#pragma once

// The brute-force model of the ordinals for OrdinalTest.cpp: the Cantor normal form expanded, the operations as the
// textbook has them. It is the oracle of the lazy comparison; nothing of the compiler is in it.

#include <algorithm>
#include <compare>
#include <cstdint>
#include <utility>
#include <vector>

#include "marble/math/Integer.h"

namespace marble::normalize {

using math::Integer;

// The model: the normal form, expanded, with the exponent a model too; the operations as the textbook has them.
struct Model {
  std::vector<std::pair<Model, Integer>> terms; // exponents decreasing

  // Declared here and defaulted after the class. The model contains itself through std::pair, and a standard
  // library that asks how a pair's members are constructed while it lays the pair out (libstdc++ does) would be led
  // back into this class's implicit members, which need the pair complete.
  Model();
  Model(const Model &);
  Model(Model &&) noexcept;
  Model &operator=(const Model &);
  Model &operator=(Model &&) noexcept;
  ~Model();

  static Model natural(std::int64_t n) {
    Model m;
    if (n > 0) {
      m.terms.push_back({Model{}, Integer(n)});
    }
    return m;
  }
  // NOLINTNEXTLINE(misc-no-recursion): a test's values, nested no deeper than its generator's fixed depth
  friend std::strong_ordering operator<=>(const Model &a, const Model &b) {
    for (std::size_t i = 0; i < std::min(a.terms.size(), b.terms.size()); ++i) {
      if (const auto e = a.terms[i].first <=> b.terms[i].first; e != std::strong_ordering::equal) {
        return e;
      }
      if (const auto c = a.terms[i].second <=> b.terms[i].second; c != std::strong_ordering::equal) {
        return c;
      }
    }
    return a.terms.size() <=> b.terms.size();
  }
  friend bool operator==(const Model &a, const Model &b) { return (a <=> b) == std::strong_ordering::equal; }
  void insert(const Model &e, const Integer &c) {
    auto at = terms.begin();
    while (at != terms.end() && at->first > e) {
      ++at;
    }
    if (at != terms.end() && at->first == e) {
      at->second += c;
    } else {
      terms.insert(at, {e, c});
    }
  }
  friend Model operator+(const Model &a, const Model &b) {
    Model out = a;
    for (const auto &[e, c] : b.terms) {
      out.insert(e, c);
    }
    return out;
  }
  friend Model operator*(const Model &a, const Model &b) {
    Model out;
    for (const auto &[e, c] : a.terms) {
      for (const auto &[f, d] : b.terms) {
        out.insert(e + f, c * d);
      }
    }
    return out;
  }
  static Model omega(const Model &e) {
    Model out;
    if (e.terms.empty()) {
      return natural(1);
    }
    out.terms.push_back({e, Integer(1)});
    return out;
  }
  [[nodiscard]] Integer finite() const {
    return !terms.empty() && terms.back().first.terms.empty() ? terms.back().second : Integer(0);
  }
  [[nodiscard]] Model minus(const Integer &n) const {
    Model out = *this;
    out.terms.back().second -= n;
    if (out.terms.back().second.is_zero()) {
      out.terms.pop_back();
    }
    return out;
  }
};

inline Model::Model() = default;
// NOLINTNEXTLINE(misc-no-recursion): a test's values, nested no deeper than its generator's fixed depth
inline Model::Model(const Model &) = default;
inline Model::Model(Model &&) noexcept = default;
// NOLINTNEXTLINE(misc-no-recursion): a test's values, nested no deeper than its generator's fixed depth
inline Model &Model::operator=(const Model &) = default;
inline Model &Model::operator=(Model &&) noexcept = default;
inline Model::~Model() = default;

} // namespace marble::normalize
