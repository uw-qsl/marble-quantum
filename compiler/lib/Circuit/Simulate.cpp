#include "marble/Circuit/Simulate.h"

#include <algorithm>
#include <cmath>
#include <format>

#include <ankerl/unordered_dense.h>

#include "SimulateProgram.h"
#include "marble/Dialect/Marble/MarbleDialect.h"
#include "marble/math/Sorting.h"

namespace marble::circuit {
namespace {

using simulation::Amplitude;
using simulation::Key;
using simulation::kMaxBlockEntriesWidth;
using simulation::kMaxBlockWidth;
using simulation::kMaxQubits;
using simulation::Program;
using simulation::Step;
using simulation::StepWithKeys;

// A basis state of a circuit whose qubits take at most `Bits` positions: every operation on a key costs a word for
// each 64 of its bits, so a column keeps keys only as wide as its circuit needs (16 qubits: one word, not the eight of
// kMaxQubits).
template <std::size_t Bits> using KeyOf = std::bitset<Bits>;

// The sparse state: its basis states with their amplitudes, each basis state once, in no order that matters.
template <std::size_t Bits> struct Entry {
  KeyOf<Bits> key;
  Amplitude amplitude;
};
template <std::size_t Bits> using State = std::vector<Entry<Bits>>;

constexpr double kZero = 1e-15; // an amplitude below it is dropped from the sparse state (rounding, not a decision)

using Nonzeros = std::vector<std::pair<math::Integer, Amplitude>>;

// A basis state's two amplitudes under a gate that mixes its target's values, as they are gathered.
template <std::size_t Bits> struct MixedPair {
  KeyOf<Bits> withoutTarget;
  Amplitude atZero = 0.0;
  Amplitude atOne = 0.0;
};

template <std::size_t Bits> KeyOf<Bits> narrowed(const Key &wide) {
  KeyOf<Bits> out;
  for (std::size_t p = 0; p < Bits; ++p) {
    out.set(p, wide.test(p));
  }
  return out;
}

// What a gate does to its target, read off its matrix: a diagonal keeps it, an X with phases flips it, any other gate
// mixes its two values.
template <std::size_t Bits> bool keepsTheTarget(const StepWithKeys<Bits> &s) {
  return s.m[1] == Amplitude(0.0) && s.m[2] == Amplitude(0.0);
}
template <std::size_t Bits> bool flipsTheTarget(const StepWithKeys<Bits> &s) {
  return s.m[0] == Amplitude(0.0) && s.m[3] == Amplitude(0.0);
}

// Whether a step maps each basis state to one basis state times a phase and checks nothing: a diagonal gate or an X
// with phases, under any controls; a swap; a global phase. (An AND moves basis states too, but checks its target.)
template <std::size_t Bits> bool movesOrPhases(const StepWithKeys<Bits> &s) {
  return s.kind == Step::Kind::swap || s.kind == Step::Kind::gphase ||
         (s.kind == Step::Kind::unitary && (keepsTheTarget(s) || flipsTheTarget(s)));
}

// A run: two steps or more in a row that each move or phase basis states, the positions they read (their controls and
// targets), and those they change (the targets of the X's and swaps). What a run does to a basis state depends on the
// positions it reads alone. A loader's uniformly controlled rotation is such a run: a CNOT onto the target, an Rz on
// it, a thousand times over, its frequent controls the column's qubits (the same in every basis state of a column),
// on a state whose basis states differ in qubits the run never reads or reads rarely.
template <std::size_t Bits> struct Run {
  std::size_t begin = 0;
  std::size_t end = 0;
  KeyOf<Bits> reads;
  KeyOf<Bits> changes;
};

// The circuit as each of its columns runs it, made once for all of them: its steps with keys of `Bits` bits; dead[k],
// the positions that no step from k on changes or frees and that are not the output's (a basis state holding 1 there
// is projected away at the end and never maps to one that is not, so a column drops it at once); the output's; and
// the runs, in order.
template <std::size_t Bits> struct ColumnProgram {
  std::vector<StepWithKeys<Bits>> steps;
  std::vector<KeyOf<Bits>> dead;
  KeyOf<Bits> outputMask;
  std::vector<Run<Bits>> runs;
};

template <std::size_t Bits> ColumnProgram<Bits> columnProgramOf(const Program &program) {
  ColumnProgram<Bits> out;
  out.steps.reserve(program.steps.size());
  for (const Step &s : program.steps) {
    out.steps.push_back(StepWithKeys<Bits>{.kind = s.kind,
                                           .controlMask = narrowed<Bits>(s.controlMask),
                                           .controlValue = narrowed<Bits>(s.controlValue),
                                           .a = s.a,
                                           .b = s.b,
                                           .m = s.m,
                                           .freed = narrowed<Bits>(s.freed)});
  }
  for (const unsigned p : program.output) {
    out.outputMask.set(p);
  }
  out.dead.resize(out.steps.size());
  KeyOf<Bits> touched = out.outputMask;
  for (std::size_t k = out.steps.size(); k-- > 0;) {
    const StepWithKeys<Bits> &s = out.steps[k];
    if (s.kind == Step::Kind::free) {
      touched |= s.freed;
    } else if (s.kind != Step::Kind::gphase) {
      touched.set(s.a);
      if (s.kind == Step::Kind::swap) {
        touched.set(s.b);
      }
    }
    out.dead[k] = ~touched;
  }
  for (std::size_t k = 0; k < out.steps.size();) {
    Run<Bits> run{.begin = k, .end = k, .reads = {}, .changes = {}};
    for (; run.end < out.steps.size() && movesOrPhases(out.steps[run.end]); ++run.end) {
      const StepWithKeys<Bits> &s = out.steps[run.end];
      run.reads |= s.controlMask;
      if (s.kind != Step::Kind::gphase) {
        run.reads.set(s.a);
      }
      if (s.kind == Step::Kind::swap) {
        run.reads.set(s.b);
        run.changes.set(s.a);
        run.changes.set(s.b);
      } else if (s.kind == Step::Kind::unitary && !keepsTheTarget(s)) {
        run.changes.set(s.a);
      }
    }
    if (run.end - run.begin >= 2) {
      out.runs.push_back(run);
    }
    k = std::max(run.end, k + 1);
  }
  return out;
}

// The matrix of a gate on one qubit applied after another, both row-major 2 × 2.
std::array<Amplitude, 4> product(const std::array<Amplitude, 4> &after, const std::array<Amplitude, 4> &before) {
  return {(after[0] * before[0]) + (after[1] * before[2]), (after[0] * before[1]) + (after[1] * before[3]),
          (after[2] * before[0]) + (after[3] * before[2]), (after[2] * before[1]) + (after[3] * before[3])};
}

// The steps of a run as one column's state takes them, into `out`. A control on a position that the run never changes
// and where every basis state of the state holds the same value (`agreed`; the values those of `values`) is read
// once: the step dropped where the control fails, the control removed where it holds. Then the steps in a row that act
// on one target with no control left, as on every basis state, are one step, their matrices' product (a diagonal or an
// X with phases, as each of them; a global phase between them multiplies it). So a run whose frequent controls are a
// column's qubits becomes, for that column, the steps that read where its basis states differ and one step between.
template <std::size_t Bits>
void stepsForState(const ColumnProgram<Bits> &program, const Run<Bits> &run, const KeyOf<Bits> &agreed,
                   const KeyOf<Bits> &values, std::vector<StepWithKeys<Bits>> &out) {
  out.clear();
  bool joinable = false; // out.back() acts on one target with no control: the next such step on it joins it
  for (std::size_t k = run.begin; k < run.end; ++k) {
    const StepWithKeys<Bits> &s = program.steps[k];
    const KeyOf<Bits> known = s.controlMask & agreed;
    if ((values & known) != (s.controlValue & known)) {
      continue;
    }
    const bool alone = (s.controlMask & ~known).none() && s.kind != Step::Kind::swap;
    if (alone && joinable && s.kind == Step::Kind::gphase) {
      for (Amplitude &entry : out.back().m) {
        entry *= s.m[0];
      }
      continue;
    }
    if (alone && joinable && s.kind == Step::Kind::unitary && s.a == out.back().a) {
      out.back().m = product(s.m, out.back().m);
      continue;
    }
    out.push_back(s);
    out.back().controlMask &= ~known;
    out.back().controlValue &= ~known;
    joinable = alone && s.kind == Step::Kind::unitary;
  }
}

// What a run does to the basis states that hold `pattern` on the positions it reads, through its steps as a column
// takes them (stepsForState): the values it leaves there, and the product of the phases its steps multiply them by,
// formed in the steps' order (`phased` false where no step multiplied them: their amplitudes are left as they are).
template <std::size_t Bits> struct RunOnPattern {
  KeyOf<Bits> pattern;
  Amplitude phase = 1.0;
  bool phased = false;
};
template <std::size_t Bits>
RunOnPattern<Bits> runOnPattern(const std::vector<StepWithKeys<Bits>> &steps, const KeyOf<Bits> &pattern) {
  RunOnPattern<Bits> out{.pattern = pattern};
  for (const StepWithKeys<Bits> &s : steps) {
    if ((out.pattern & s.controlMask) != s.controlValue) {
      continue;
    }
    if (s.kind == Step::Kind::swap) {
      const bool first = out.pattern.test(s.a);
      out.pattern.set(s.a, out.pattern.test(s.b));
      out.pattern.set(s.b, first);
      continue;
    }
    out.phased = true;
    if (s.kind == Step::Kind::gphase) {
      out.phase *= s.m[0];
      continue;
    }
    const bool one = out.pattern.test(s.a);
    if (keepsTheTarget(s)) {
      out.phase *= one ? s.m[3] : s.m[0];
    } else {
      out.phase *= one ? s.m[1] : s.m[2];
      out.pattern.flip(s.a);
    }
  }
  return out;
}

// One column: the input's basis state run through the steps as a sparse state, checking the circuit's own contracts
// as it goes. Its nonzero entries (row, amplitude) are read off the sparse final state in row order, never from a
// vector of every row, whose count can be far past memory.
//
// A step changes the state where it stands, by what its gate does to a basis state: a gate that only moves basis
// states (an X under any controls, a swap, an AND: a bijection of the basis states) rewrites keys; a diagonal gate
// multiplies amplitudes; only a gate that mixes its target's two values (a Hadamard, a rotation) gathers the pairs of
// basis states that differ in the target and writes each pair's two sums. Each amplitude a mixing gate writes has at
// most two contributions, and IEEE addition commutes, so the result does not depend on the order the state is held in.
//
// A run (Run) is not a pass over the state a gate. Its steps are first taken as the column's state takes them
// (stepsForState: G steps read once); what it does to a basis state depends on the positions it reads alone, so it is
// walked once for each pattern the state holds there, and each basis state then takes its pattern's values and phase in
// one pass. G gates over k basis states holding p patterns, of which g read where the basis states differ, cost G + k +
// p·g, not G·k. A phase is the product of the gates' phases, multiplied in once where step by step each gate multiplied
// the amplitude: the same value up to rounding, a few units of EPS a gate.
template <std::size_t Bits>
std::expected<Nonzeros, std::string> column(const Program &compiled, const ColumnProgram<Bits> &program,
                                            const math::Integer &input, std::uint64_t support, std::uint64_t &writes) {
  KeyOf<Bits> start;
  for (unsigned k = 0; k < compiled.input.size(); ++k) {
    start.set(compiled.input[k], math::bit(input, k));
  }
  State<Bits> state{Entry<Bits>{.key = start, .amplitude = 1.0}};
  const std::vector<KeyOf<Bits>> &dead = program.dead;
  const KeyOf<Bits> &outputMask = program.outputMask;
  const auto on = [](const StepWithKeys<Bits> &s, const KeyOf<Bits> &key) {
    return (key & s.controlMask) == s.controlValue;
  };
  std::size_t at = 0;
  // The state loses its dead branches, and after a gate that mixes two amplitudes, those it left at rounding level. A
  // gate that only moves basis states or multiplies them by phases (a unitary's diagonal or antidiagonal entries have
  // modulus 1) leaves every amplitude its size and changes only positions it touches, which are not dead before it: so
  // after such a gate the state is read only where positions died since it was last read (dead[k] only grows with k).
  const KeyOf<Bits> *cleanOf = nullptr; // the dead positions the state holds none of
  const auto keep = [&](const bool afterMixing) {
    const KeyOf<Bits> &gone = at + 1 < dead.size() ? dead[at + 1] : dead.back();
    if (!afterMixing && cleanOf != nullptr && *cleanOf == gone) {
      return;
    }
    std::erase_if(state, [&](const Entry<Bits> &entry) {
      return (afterMixing && !(std::abs(entry.amplitude) > kZero)) || (entry.key & gone).any();
    });
    cleanOf = &gone;
  };
  std::vector<MixedPair<Bits>> pairs;                                                      // of the mixing gate at hand
  ankerl::unordered_dense::map<KeyOf<Bits>, std::uint32_t, std::hash<KeyOf<Bits>>> pairOf; // a pair's place in `pairs`
  std::vector<StepWithKeys<Bits>> steps;    // the run at hand, as this column's state takes it
  std::vector<RunOnPattern<Bits>> patterns; // of the run at hand
  ankerl::unordered_dense::map<KeyOf<Bits>, std::uint32_t, std::hash<KeyOf<Bits>>> patternOf; // its place in `patterns`
  auto run = program.runs.begin();
  for (; at < program.steps.size(); ++at) {
    const StepWithKeys<Bits> &s = program.steps[at];
    if (support != 0 && state.size() > support) {
      return std::unexpected(std::format("the state holds more than {} basis states (the support budget)", support));
    }
    if (run != program.runs.end() && run->begin == at && state.empty()) { // nothing for the run to act on
      at = run->end - 1;
      ++run;
      continue;
    }
    if (run != program.runs.end() && run->begin == at) {
      KeyOf<Bits> differ; // the positions where two basis states of the state differ
      for (const Entry<Bits> &entry : state) {
        differ |= entry.key ^ state.front().key;
      }
      writes += state.size();
      stepsForState(program, *run, run->reads & ~run->changes & ~differ, state.front().key, steps);
      writes += run->end - run->begin;
      patterns.clear();
      patternOf.clear();
      writes += state.size();
      for (Entry<Bits> &entry : state) {
        const KeyOf<Bits> pattern = entry.key & run->reads;
        const auto [found, fresh] = patternOf.try_emplace(pattern, static_cast<std::uint32_t>(patterns.size()));
        if (fresh) {
          patterns.push_back(runOnPattern(steps, pattern));
          writes += steps.size();
        }
        const RunOnPattern<Bits> &after = patterns[found->second];
        entry.key = (entry.key & ~run->reads) | after.pattern;
        if (after.phased) {
          entry.amplitude *= after.phase;
        }
      }
      at = run->end - 1;
      ++run;
      keep(false);
      continue;
    }
    writes += state.size();
    KeyOf<Bits> bit;
    bit.set(s.a);
    switch (s.kind) {
    case Step::Kind::unitary: {
      const bool keeps = keepsTheTarget(s);
      if (keeps || flipsTheTarget(s)) {
        for (Entry<Bits> &entry : state) {
          if (!on(s, entry.key)) {
            continue;
          }
          const bool one = entry.key.test(s.a);
          if (keeps) {
            entry.amplitude *= one ? s.m[3] : s.m[0];
          } else {
            entry.amplitude *= one ? s.m[1] : s.m[2];
            entry.key ^= bit;
          }
        }
        keep(false);
        break;
      }
      // Mixing: the entries the gate acts on leave the state and come back as their pairs' sums.
      pairs.clear();
      pairOf.clear();
      std::size_t kept = 0;
      for (const Entry<Bits> &entry : state) {
        if (!on(s, entry.key)) {
          state[kept++] = entry;
          continue;
        }
        const KeyOf<Bits> withoutTarget = entry.key & ~bit;
        const auto [found, fresh] = pairOf.try_emplace(withoutTarget, static_cast<std::uint32_t>(pairs.size()));
        if (fresh) {
          pairs.push_back(MixedPair<Bits>{.withoutTarget = withoutTarget});
        }
        (entry.key.test(s.a) ? pairs[found->second].atOne : pairs[found->second].atZero) = entry.amplitude;
      }
      state.resize(kept);
      for (const MixedPair<Bits> &pair : pairs) {
        state.push_back(
            Entry<Bits>{.key = pair.withoutTarget, .amplitude = (s.m[0] * pair.atZero) + (s.m[1] * pair.atOne)});
        state.push_back(
            Entry<Bits>{.key = pair.withoutTarget | bit, .amplitude = (s.m[2] * pair.atZero) + (s.m[3] * pair.atOne)});
      }
      keep(true);
      break;
    }
    case Step::Kind::gphase:
      for (Entry<Bits> &entry : state) {
        entry.amplitude *= on(s, entry.key) ? s.m[0] : 1.0;
      }
      break;
    case Step::Kind::swap:
      for (Entry<Bits> &entry : state) {
        if (on(s, entry.key)) {
          const bool first = entry.key.test(s.a);
          entry.key.set(s.a, entry.key.test(s.b));
          entry.key.set(s.b, first);
        }
      }
      keep(false);
      break;
    case Step::Kind::andGate:
    case Step::Kind::unand:
      for (Entry<Bits> &entry : state) {
        const bool set = entry.key.test(s.a);
        if (s.kind == Step::Kind::andGate ? set : set != on(s, entry.key)) {
          return std::unexpected(s.kind == Step::Kind::andGate ? "an AND's target is not |0⟩"
                                                               : "an AND's uncompute meets a wrong value");
        }
        if (on(s, entry.key)) {
          entry.key ^= bit;
        }
      }
      keep(false);
      break;
    case Step::Kind::free:
      for (const Entry<Bits> &entry : state) {
        if ((entry.key & s.freed).any()) {
          return std::unexpected("a temporary is not |0⟩ when it is freed");
        }
      }
      break;
    }
  }
  // ⟨r on the output, 0 on every other qubit still held|: one basis state at most for each r.
  Nonzeros out;
  for (const Entry<Bits> &entry : state) {
    if ((entry.key & ~outputMask).any()) {
      continue; // postselected away
    }
    math::Integer r(0);
    for (unsigned k = 0; k < compiled.output.size(); ++k) {
      if (entry.key.test(compiled.output[k])) {
        r = r + math::power2(k);
      }
    }
    out.emplace_back(std::move(r), entry.amplitude);
  }
  marble::sort(out, [](const auto &a, const auto &b) { return a.first < b.first; });
  return out;
}

// The circuit's program, or why it is refused: no circuit (a refused size leaves the CircuitOp null, never to be
// read), or, for a whole block, a data register past 64 qubits, as its rows and columns index by 64 bits; a column
// may have any width.
std::expected<Program, std::string> programOf(CircuitOp circuit, bool whole) {
  if (!circuit) {
    return std::unexpected("no circuit: the size was refused");
  }
  std::expected<Program, std::string> program =
      simulation::compile(circuit, MarbleDialect::of(circuit.getContext()).exact());
  if (whole && program.has_value() &&
      (program->input.size() >= kMaxBlockWidth || program->output.size() >= kMaxBlockWidth)) {
    return std::unexpected("a data register past 64 qubits");
  }
  return program;
}

// Each column of `columns` run with keys of `Bits` bits, at least the circuit's positions, into `out`.
template <std::size_t Bits>
std::expected<void, std::string> runColumns(const Program &compiled, llvm::ArrayRef<math::Integer> columns,
                                            std::uint64_t support, Columns &out) {
  const ColumnProgram<Bits> program = columnProgramOf<Bits>(compiled);
  for (const math::Integer &c : columns) {
    if (c.sign() < 0 || c.bits() > out.colWidth) {
      return std::unexpected(std::format("column {} past the input's 2^{} columns", c.text(), out.colWidth));
    }
    std::expected<Nonzeros, std::string> nonzero = column<Bits>(compiled, program, c, support, out.writes);
    if (!nonzero) {
      return std::unexpected(std::format("column {}: {}", c.text(), nonzero.error()));
    }
    out.nonzeros.push_back(*std::move(nonzero));
  }
  return {};
}

} // namespace

std::expected<Columns, std::string> simulateColumns(CircuitOp circuit, llvm::ArrayRef<math::Integer> columns,
                                                    std::uint64_t support) {
  std::expected<Program, std::string> program = programOf(circuit, false);
  if (!program.has_value()) {
    return std::unexpected(program.error());
  }
  Columns out{.rowWidth = static_cast<unsigned>(program->output.size()),
              .colWidth = static_cast<unsigned>(program->input.size()),
              .nonzeros = {},
              .writes = 0};
  const unsigned positions = program->positions;
  std::expected<void, std::string> ran = positions <= 64    ? runColumns<64>(*program, columns, support, out)
                                         : positions <= 128 ? runColumns<128>(*program, columns, support, out)
                                         : positions <= 256 ? runColumns<256>(*program, columns, support, out)
                                                            : runColumns<kMaxQubits>(*program, columns, support, out);
  if (!ran.has_value()) {
    return std::unexpected(ran.error());
  }
  return out;
}

std::expected<Block, std::string> simulate(CircuitOp circuit, llvm::ArrayRef<std::uint64_t> columns) {
  std::expected<Program, std::string> program = programOf(circuit, true);
  if (!program.has_value()) {
    return std::unexpected(program.error());
  }
  const std::size_t width = program->input.size() + program->output.size();
  if (width > kMaxBlockEntriesWidth) {
    return std::unexpected(std::format("a block of 2^{} entries, past the 2^{} the simulator holds: simulate it by "
                                       "columns (simulateColumns)",
                                       width, kMaxBlockEntriesWidth));
  }
  std::vector<std::uint64_t> all(columns.begin(), columns.end());
  if (all.empty()) {
    for (std::uint64_t c = 0; c < std::uint64_t{1} << program->input.size(); ++c) {
      all.push_back(c);
    }
  }
  std::vector<math::Integer> asked;
  asked.reserve(all.size());
  for (const std::uint64_t c : all) {
    asked.emplace_back(static_cast<std::int64_t>(c)); // below 2^26: the block's columns
  }
  std::expected<Columns, std::string> run = simulateColumns(circuit, asked);
  if (!run.has_value()) {
    return std::unexpected(run.error());
  }
  Block block{.rows = std::uint64_t{1} << run->rowWidth,
              .cols = std::uint64_t{1} << run->colWidth,
              .entries = {},
              .writes = run->writes};
  block.entries.assign(block.rows * block.cols, 0.0);
  for (std::size_t k = 0; k < all.size(); ++k) {
    for (const auto &[r, amplitude] : run->nonzeros[k]) {
      const std::optional<std::uint64_t> row = r.as_natural_at_most(block.rows - 1);
      if (!row) {
        return std::unexpected("a simulated row past the block's rows");
      }
      block.entries[(*row * block.cols) + all[k]] = amplitude;
    }
  }
  return block;
}

} // namespace marble::circuit
