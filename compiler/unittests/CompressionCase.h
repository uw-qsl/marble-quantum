#pragma once

// The programs of CompressionTest.cpp: a matrix A₀ + c·I on a parameter-free shape written as a table lookup and a
// scalar identity, the oracle's σ₁, F1, and the small integer vectors the cases are built from.

#include <cmath>
#include <set>

#include "CompileFixture.h"

namespace marble::compile::testing {

using Table = std::vector<std::vector<std::int64_t>>; // N × N, rows and columns in stored order (the last axis fastest)

inline const std::vector<double> kW{0.25, 0.25, 1};
inline const std::vector<double> kVel{1, -1, 0};

inline std::string shapeOf(const std::vector<std::int64_t> &extents) {
  std::string out;
  for (const std::int64_t m : extents) {
    out += (out.empty() ? "\"" : ", \"") + std::to_string(m) + "\"";
  }
  return out;
}

inline std::string program(const std::string &weight, const std::string &shape, const std::string &tables = "") {
  return "marble.program \"\" {\n" + tables + "    %0 = marble.comp \"a\", \"b\" (#marble.scalar<\"" + weight +
         "\">) : !marble.matrix<[" + shape + "], [" + shape + "]>\n    marble.return %0 : !marble.matrix<[" + shape +
         "], [" + shape + "]>\n  }";
}

inline constexpr const char *kF1 =
    "@w{$a.1} * @w{$a.2} * @w{$a.3} * (1 + 3 * (@vel[$a.1] * @vel[$b.1] + @vel[$a.2] * "
    "@vel[$b.2] + @vel[$a.3] * @vel[$b.3])) - [($a.1, $a.2, $a.3) == ($b.1, $b.2, $b.3)]";
inline const std::string kF1Tables = R"mb(    marble.table @vel : index ["3"] = ["1", "-1", "0"]
    marble.table @w : scalar ["3"] = ["1 / 4", "1 / 4", "1"]
)mb";

inline double f1(const Value &a, const Value &b) {
  double dot = 0;
  for (std::size_t k = 0; k < 3; ++k) {
    dot += kVel[a[k]] * kVel[b[k]];
  }
  return kW[a[0]] * kW[a[1]] * kW[a[2]] * (1 + 3 * dot) - (a == b ? 1.0 : 0.0);
}

// A table `m` of the N² entries of `a0` read at (row, column), and the weight @m{…} + c·[a == b]; the matrix is
// a0 + c·I on the stored values.
struct Case {
  std::vector<std::int64_t> extents;
  Table a0;
  std::int64_t c = 0;

  [[nodiscard]] std::size_t count() const {
    std::size_t n = 1;
    for (const std::int64_t m : extents) {
      n *= static_cast<std::size_t>(m);
    }
    return n;
  }
  [[nodiscard]] std::size_t index(const Value &v) const {
    std::size_t out = 0;
    for (std::size_t k = 0; k < extents.size(); ++k) {
      out = out * static_cast<std::size_t>(extents[k]) + static_cast<std::size_t>(v[k]);
    }
    return out;
  }
  [[nodiscard]] double at(const Value &r, const Value &c2) const {
    const std::size_t i = index(r);
    const std::size_t j = index(c2);
    return static_cast<double>(a0[i][j]) + (i == j ? static_cast<double>(c) : 0.0);
  }
  // The scalar part written as `parts` summands c/parts·I (c divisible by parts), not merged by normalization.
  std::size_t parts = 1;

  [[nodiscard]] std::string text() const { return program(weight(), shapeOf(extents), tables()); }
  // The weight's text and the table it reads: the comprehension a lattice program puts beside I on Qubits n.
  [[nodiscard]] std::string tables() const {
    const std::size_t n = count();
    std::string values;
    for (const std::vector<std::int64_t> &row : a0) {
      for (const std::int64_t v : row) {
        values += (values.empty() ? "\"" : ", \"") + std::to_string(v) + "\"";
      }
    }
    return "    marble.table @m : scalar [\"" + std::to_string(n * n) + "\"] = [" + values + "]\n";
  }
  [[nodiscard]] std::string weight() const {
    const std::size_t n = count();
    const auto flat = [&](const std::string &var) {
      std::string out;
      for (std::size_t k = 0; k < extents.size(); ++k) {
        const std::string digit = extents.size() == 1 ? "$" + var : "$" + var + "." + std::to_string(k + 1);
        out = out.empty() ? digit : "(" + out + ") * " + std::to_string(extents[k]) + " + " + digit;
      }
      return out;
    };
    std::string same;
    if (extents.size() == 1) {
      same = "[$a == $b]";
    } else {
      std::string left;
      std::string right;
      for (std::size_t k = 0; k < extents.size(); ++k) {
        left += (k > 0 ? ", $a." : "$a.") + std::to_string(k + 1);
        right += (k > 0 ? ", $b." : "$b.") + std::to_string(k + 1);
      }
      same = "[(" + left + ") == (" + right + ")]";
    }
    std::string text = "@m{(" + flat("a") + ") * " + std::to_string(n) + " + " + flat("b") + "}";
    for (std::size_t k = 0; c != 0 && k < parts; ++k) {
      const std::int64_t each =
          c / static_cast<std::int64_t>(parts) + (k == 0 ? c % static_cast<std::int64_t>(parts) : 0);
      text += (each < 0 ? " - " : " + ") + std::to_string(std::abs(each)) + " * " + same;
    }
    return text;
  }
  [[nodiscard]] double sigma1() const {
    const std::size_t n = count();
    std::vector<std::vector<double>> a(n, std::vector<double>(n));
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j < n; ++j) {
        a[i][j] = static_cast<double>(a0[i][j]) + (i == j ? static_cast<double>(c) : 0.0);
      }
    }
    return norm(a);
  }
  // σ₁ as the root of the largest eigenvalue of MᵀM, by Jacobi's cyclic method: the test's oracle (a power method from
  // a fixed start misses a top singular vector the start is orthogonal to, as a sector's odd vectors are).
  static double norm(const std::vector<std::vector<double>> &m) {
    const std::size_t n = m.size();
    std::vector<std::vector<double>> g(n, std::vector<double>(n, 0.0));
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j < n; ++j) {
        for (std::size_t k = 0; k < n; ++k) {
          g[i][j] += m[k][i] * m[k][j];
        }
      }
    }
    for (int sweep = 0; sweep < 60; ++sweep) {
      double off = 0;
      for (std::size_t p = 0; p < n; ++p) {
        for (std::size_t q = p + 1; q < n; ++q) {
          off += g[p][q] * g[p][q];
        }
      }
      if (off < 1e-24) {
        break;
      }
      for (std::size_t p = 0; p < n; ++p) {
        for (std::size_t q = p + 1; q < n; ++q) {
          if (std::abs(g[p][q]) < 1e-300) {
            continue;
          }
          const double theta = (g[q][q] - g[p][p]) / (2 * g[p][q]);
          const double t = (theta >= 0 ? 1.0 : -1.0) / (std::abs(theta) + std::sqrt(theta * theta + 1));
          const double c = 1 / std::sqrt(t * t + 1);
          const double s = t * c;
          for (std::size_t k = 0; k < n; ++k) {
            const double gp = g[k][p];
            const double gq = g[k][q];
            g[k][p] = c * gp - s * gq;
            g[k][q] = s * gp + c * gq;
          }
          for (std::size_t k = 0; k < n; ++k) {
            const double gp = g[p][k];
            const double gq = g[q][k];
            g[p][k] = c * gp - s * gq;
            g[q][k] = s * gp + c * gq;
          }
        }
      }
    }
    double top = 0;
    for (std::size_t i = 0; i < n; ++i) {
      top = std::max(top, g[i][i]);
    }
    return std::sqrt(top);
  }
};

inline Table outer(const std::vector<std::int64_t> &u, const std::vector<std::int64_t> &v) {
  Table out(u.size(), std::vector<std::int64_t>(v.size()));
  for (std::size_t i = 0; i < u.size(); ++i) {
    for (std::size_t j = 0; j < v.size(); ++j) {
      out[i][j] = u[i] * v[j];
    }
  }
  return out;
}

inline Table sum(Table a, const Table &b) {
  for (std::size_t i = 0; i < a.size(); ++i) {
    for (std::size_t j = 0; j < a.size(); ++j) {
      a[i][j] += b[i][j];
    }
  }
  return a;
}

// A deterministic vector of small integers (-2 to 2) with a few repeats, seeded.
inline std::vector<std::int64_t> vec(std::size_t n, std::uint32_t seed) {
  std::vector<std::int64_t> out(n);
  std::uint32_t state = seed * 2654435761U + 12345U;
  for (std::int64_t &v : out) {
    state = state * 1664525U + 1013904223U;
    v = static_cast<std::int64_t>((state >> 16) % 5) - 2;
  }
  return out;
}

// Four mutually orthogonal integer vectors of length n ≥ 12 (k = 0 to 3), their squared norms 10, 10, 4 and 4: a
// ±1 pattern on the first four values, and on the tail (1, 2), (−2, 1) at values 10 and 11 for the first two.
inline std::vector<std::int64_t> orthogonal(std::size_t n, std::size_t k) {
  static const std::int64_t head[4][4] = {{1, 1, 1, 1}, {1, -1, 1, -1}, {1, 1, -1, -1}, {1, -1, -1, 1}};
  std::vector<std::int64_t> out(n, 0);
  for (std::size_t i = 0; i < 4; ++i) {
    out[i] = head[k][i];
  }
  if (k == 0) {
    out[10] = 1;
    out[11] = 2;
  } else if (k == 1) {
    out[10] = -2;
    out[11] = 1;
  }
  return out;
}

inline std::vector<std::int64_t> kron(const std::vector<std::int64_t> &a, const std::vector<std::int64_t> &b) {
  std::vector<std::int64_t> out;
  for (const std::int64_t x : a) {
    for (const std::int64_t y : b) {
      out.push_back(x * y);
    }
  }
  return out;
}

} // namespace marble::compile::testing
