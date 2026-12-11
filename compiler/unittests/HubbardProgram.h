#pragma once

// The Hubbard model on an L × L torus in Majorana form (eval/programs/hubbard_torus_majorana.mb), as the anchored
// families' tests write it, and its column oracle (eval/oracles.py's hubbard_column, ported): AnchoredHubbardTest
// (term by term) and AnchoredStarsTest (the stars).

#include "AnchoredFixture.h"
#include "ReportText.h"

namespace marble::compile::testing {

// The term-by-term route's member of a frontier (each family by its Pauli words): the least α, ties by T + R,
// of those that use neither the stars nor the diagonalization anywhere (the headline rule; the diagonalization is also
// a summand: "(diagonalization⟨4 terms⟩ + anchored⟨Pauli words⟩)").
inline std::optional<compiler::ResultReport> termByTerm(const std::vector<compiler::ResultReport> &frontier) {
  std::optional<compiler::ResultReport> best;
  const auto key = [](const compiler::ResultReport &r) {
    return std::pair(reportDecimal(r.alpha.decimal.front()),
                     reportDecimal(r.t.at.front()) + reportDecimal(r.r.at.front()));
  };
  for (const compiler::ResultReport &r : frontier) {
    if (r.realization.contains("stars⟨") || r.realization.contains("diagonalization⟨") ||
        r.alpha.decimal.front() == compiler::kUnknown || r.t.at.front() == compiler::kUnknown) {
      continue;
    }
    if (!best || key(r) < key(*best)) {
      best = r;
    }
  }
  return best;
}

// The program's parts, each a test's variation of the model (AnchoredStarsTest's readings that are no stars).
struct HubbardForm {
  std::string dx = R"("1", "-1", "0", "0")";
  std::string dy = R"("0", "0", "1", "-1")";
  std::string hop = "-@t / 2 * im";
  std::string mode = "$s * L * L + MX * L + MY"; // MX, MY: the site's digits there
  std::string size = "2 ^ (2 * L * L)";
  std::string sites = "L"; // the families' site extent
  bool bothLanes = true;   // the interaction Z(↑)Z(↓); else Z(↑) alone
  bool interaction = true; // false: the hopping alone
  std::string lanes = "2"; // the hopping's spins
  std::string terms = "4"; // the stencil's terms (the tables' length and the sum over d)
  bool reversed = false;   // γ1(q)·γ0(p), the hop written the other way round
};

inline std::string hubbardOf(const HubbardForm &f) {
  const std::string decls = "  marble.const @t\n  marble.const @u\n  marble.table @dx : index [\"" + f.terms +
                            "\"] = [" + f.dx + "]\n  marble.table @dy : index [\"" + f.terms + "\"] = [" + f.dy + "]\n";
  Program p("L >= 1", f.size, decls);
  const auto replaced = [](std::string entry, const std::string &key, const std::string &value) {
    for (std::size_t k = entry.find(key); k != std::string::npos; k = entry.find(key, k + value.size())) {
      entry.replace(k, key.size(), value);
    }
    return entry;
  };
  const auto modeAt = [&](const std::string &s, const std::string &x, const std::string &y) {
    return replaced(replaced(replaced(f.mode, "$s", s), "MX", x), "MY", y);
  };
  const std::string zbelow = "(-1) ^ parity($j & (1 << MODE) - 1) * [$i == $j]";
  const std::string here = modeAt("$s", "$x", "$y");
  const std::string there = modeAt("$s", "(($x + @dx[$d]) mod L)", "(($y + @dy[$d]) mod L)");
  const std::string hop = p.sum("s", f.lanes, [&] {
    return p.sum("x", f.sites, [&] {
      return p.sum("y", f.sites, [&] {
        return p.sum("d", f.terms, [&] {
          const std::string gamma0 = p.comp(replaced(zbelow, "MODE", here));
          const std::string x0 = p.comp(pauliX(here));
          const std::string gamma1 = p.comp(replaced(zbelow, "MODE", there));
          const std::string y1 = p.comp(pauliY(there));
          return p.scale(f.hop, f.reversed ? p.matmul({gamma1, y1, gamma0, x0}) : p.matmul({gamma0, x0, gamma1, y1}));
        });
      });
    });
  });
  if (!f.interaction) {
    return p.finish(hop);
  }
  const std::string site = p.sum("x", f.sites, [&] {
    return p.sum("y", f.sites, [&] {
      std::vector<std::string> zs{p.comp(pauliZ(modeAt("0", "$x", "$y")))};
      if (f.bothLanes) {
        zs.push_back(p.comp(pauliZ(modeAt("1", "$x", "$y"))));
      }
      return p.scale("@u / 4", zs.size() == 1 ? zs.front() : p.matmul(zs));
    });
  });
  return p.finish(p.add({hop, site}));
}

inline std::string hubbard() { return hubbardOf({}); }

// eval/oracles.py hubbard_column: column c as {row: entry}, on basis states
inline std::map<std::int64_t, std::complex<double>> column(std::int64_t l, double t, double u, std::int64_t c) {
  std::map<std::int64_t, std::complex<double>> out;
  const auto below = [](std::int64_t v, std::int64_t p) {
    return std::popcount(static_cast<std::uint64_t>(v) & static_cast<std::uint64_t>(pow2(p) - 1)) % 2;
  };
  const auto mode = [&](std::int64_t s, std::int64_t x, std::int64_t y) { return (s * l * l) + (x * l) + y; };
  for (std::int64_t s = 0; s < 2; ++s) {
    for (std::int64_t x = 0; x < l; ++x) {
      for (std::int64_t y = 0; y < l; ++y) {
        for (const auto &[dx, dy] :
             std::vector<std::pair<std::int64_t, std::int64_t>>{{1, 0}, {-1, 0}, {0, 1}, {0, -1}}) {
          const std::int64_t p = mode(s, x, y);
          const std::int64_t q = mode(s, (x + dx + l) % l, (y + dy + l) % l);
          std::complex<double> phase(0, (bitOf(c, q) + below(c, q)) % 2 == 0 ? 1.0 : -1.0);
          const std::int64_t c1 = bitxor(c, pow2(q));
          phase *= below(c1, p) % 2 == 0 ? 1.0 : -1.0;
          out[bitxor(c1, pow2(p))] += std::complex<double>(0, -t / 2) * phase;
        }
      }
    }
  }
  for (std::int64_t x = 0; x < l; ++x) {
    for (std::int64_t y = 0; y < l; ++y) {
      out[c] += (u / 4) * zOf(c, mode(0, x, y)) * zOf(c, mode(1, x, y));
    }
  }
  return out;
}

} // namespace marble::compile::testing
