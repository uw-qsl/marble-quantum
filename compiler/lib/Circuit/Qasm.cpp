// Writes a circuit as OpenQASM 3, twice: the counted file, whose gates are exactly those the counts price (AND ladders
// spelled out, uncomputes measured), and the unitary file, the same gates with each uncompute unitary so that any
// reader can turn it into a matrix. Registers are named in one pass first (QasmNames.h), then the gates are written in
// order. The data output's qubits are listed in a comment; every other qubit still held is postselected.

#include "marble/Circuit/Qasm.h"

#include "GateCosts.h"
#include "QasmAngle.h"
#include "QasmNames.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <format>
#include <map>
#include <ranges>
#include <set>
#include <unordered_map>
#include <unordered_set>

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/TypeSwitch.h"

#include "marble/Dialect/Marble/MarbleDialect.h"

namespace marble::circuit {
namespace {

constexpr std::string_view kMeasured = "m"; // the bit the AND uncompute measures into
constexpr std::string_view kOutputComment = "// output, lowest bit first: ";
constexpr std::string_view kPostselectComment = "// postselect on |0>: ";

using qasm::Names;

class Emitter {
public:
  Emitter(CircuitOp circuit, math::ExactExprs &exact, PreparedAngles &angles)
      : circuit_(circuit), exact_(exact), angles_(angles) {}

  std::expected<Qasm, std::string> run() {
    names_ = qasm::nameRegisters(circuit_);
    Qasm out{.text = {},
             .unitary = {},
             .input = names_.input,
             .output = names_.output,
             .postselected = names_.postselected,
             .angles = {},
             .expressions = {},
             .measured = 0,
             .qubits = 0};
    for (const bool unitary : {false, true}) {
      std::string text = "OPENQASM 3.0;\ninclude \"stdgates.inc\";\n";
      text += comment(kOutputComment, names_.output) + comment(kPostselectComment, names_.postselected);
      for (const auto &[name, width] : names_.declared) {
        text += std::format("qubit[{}] {};\n", width, name);
        out.qubits += unitary ? 0 : width;
      }
      text += names_.measures && !unitary ? std::format("bit {};\n", kMeasured) : "";
      unitary_ = unitary;
      line_ = static_cast<std::size_t>(std::ranges::count(text, '\n'));
      for (mlir::Operation &op : circuit_.getBody().front()) {
        std::expected<std::string, std::string> line = gate(&op);
        if (!line.has_value()) {
          return std::unexpected(line.error());
        }
        text += *line;
        line_ += static_cast<std::size_t>(std::ranges::count(*line, '\n'));
      }
      (unitary ? out.unitary : out.text) = std::move(text);
    }
    // every angle's exact form, shared subexpressions written once, so the text grows like the graph, not its tree
    std::vector<math::XId> values;
    values.reserve(records_.size());
    for (const QasmAngle &a : records_) {
      values.push_back(a.value);
    }
    math::ExactExprs::SharedText shared = exact_.shared_text(values);
    for (std::size_t k = 0; k < records_.size(); ++k) {
      records_[k].exact = std::move(shared.roots[k]);
    }
    out.expressions = std::move(shared.definitions);
    out.angles = std::move(records_);
    out.measured = measured_;
    return out;
  }

  std::expected<Counts, std::string> count() {
    counts_.emplace(exact_);
    names_ = qasm::nameRegisters(circuit_);
    for (const auto &[name, width] : names_.declared) {
      counts_->counts.qubits += width;
    }
    std::uint64_t visits = 0;
    for (mlir::Operation &op : circuit_.getBody().front()) {
      const auto before = counts_->counts.gates;
      if (auto written = gate(&op); !written) {
        return std::unexpected(std::move(written).error());
      }
      visits += counts_->counts.gates != before ? 1U : 0U;
    }
    // The writer visits one lowered instruction before expanding its gate statements.
    angles_.setInstructionVisits(visits);
    return counts_->counts;
  }

private:
  static std::string comment(std::string_view head, const std::vector<std::string> &qubits) {
    std::string out(head);
    for (std::size_t k = 0; k < qubits.size(); ++k) {
      out += (k > 0 ? ", " : "") + qubits[k];
    }
    return out + (qubits.empty() ? "(none)\n" : "\n");
  }
  std::string qubit(Qubit q) { return names_.of[q.reg][q.bit]; }

  // A control by its qubit's name, since the ladder's temporaries exist only in the file, with no register in the IR.
  struct Wire {
    std::string name;
    bool value = true;
  };
  llvm::SmallVector<Wire, 3> wires(llvm::ArrayRef<Control> controls) {
    llvm::SmallVector<Wire, 3> out;
    for (const Control &c : controls) {
      out.push_back(Wire{.name = qubit(c.qubit), .value = c.value});
    }
    return out;
  }

  // The controls as modifiers, one per run of the same value (`ctrl(2) @ negctrl @ `); operands() lists their qubits.
  static std::string modifiers(llvm::ArrayRef<Wire> controls) {
    std::string out;
    for (std::size_t i = 0; i < controls.size();) {
      std::size_t j = i;
      while (j < controls.size() && controls[j].value == controls[i].value) {
        ++j;
      }
      const std::string word = controls[i].value ? "ctrl" : "negctrl";
      out += j - i == 1 ? word : std::format("{}({})", word, j - i);
      out += " @ ";
      i = j;
    }
    return out;
  }
  static std::string operands(llvm::ArrayRef<std::string> targets, llvm::ArrayRef<Wire> controls) {
    std::string out;
    const auto add = [&](const std::string &q) { out += (out.empty() ? "" : ", ") + q; };
    for (const Wire &c : controls) {
      add(c.name);
    }
    for (const std::string &q : targets) {
      add(q);
    }
    return out;
  }

  static std::string_view spelling(GateCode code) {
    constexpr std::array<std::string_view, 13> words{"x",   "z",    "cz", "h",  "s", "sdg",   "t",
                                                     "tdg", "swap", "ry", "rz", "p", "gphase"};
    return words[static_cast<std::size_t>(code)];
  }

  // The counted file's instructions are the only events that contribute written gates and gate layers.
  std::string instruction(GateCode code, llvm::ArrayRef<std::string> targets, llvm::ArrayRef<Wire> cs = {},
                          std::string_view angle = {}, const WrittenAngle *value = nullptr,
                          std::string_view indent = {}) {
    if (counts_) {
      ++counts_->counts.gates;
      if (cs.size() == 2) { // the temporary AND
        counts_->ands(1, false);
      } else {
        math::XId applied;
        if (value != nullptr && (code != GateCode::globalPhase || !cs.empty())) {
          const auto [at, fresh] = applied_.try_emplace(value->exact.value, value->exact);
          if (fresh && !value->piMultiple) {
            at->second = readInDoubles(exact_, value->piMultiple, value->nearest);
          }
          applied = at->second;
        }
        counts_->add(code, cs.size(), applied);
      }
      if (!targets.empty() || !cs.empty()) {
        std::uint64_t layer = condition_;
        for (const auto &target : targets) {
          layer = std::max(layer, layers_[target]);
        }
        for (const auto &control : cs) {
          layer = std::max(layer, layers_[control.name]);
        }
        ++layer;
        for (const auto &target : targets) {
          layers_[target] = layer;
        }
        for (const auto &control : cs) {
          layers_[control.name] = layer;
        }
        counts_->counts.depth = std::max(counts_->counts.depth, layer);
      }
      return {};
    }
    const std::string list = operands(targets, cs);
    return std::format("{}{}{}{}{}{};\n", indent, modifiers(cs), spelling(code),
                       angle.empty() ? "" : std::format("({})", angle), list.empty() ? "" : " ", list);
  }

  template <class Gate> llvm::SmallVector<std::string, 2> targetsOf(Gate g) {
    llvm::SmallVector<std::string, 2> targets;
    targets.reserve(Gate::kTargets);
    for (unsigned k = 0; k < Gate::kTargets; ++k) {
      targets.push_back(qubit(target(g, k)));
    }
    return targets;
  }

  // A negative rotation is its magnitude between two X gates. A full turn is a global phase, or a Z on the
  // control, with two X gates if the control is negative.
  template <class Gate>
  std::expected<std::string, std::string> angled(Gate g, GateCode code, bool rotation, llvm::ArrayRef<Wire> cs) {
    if (!g.getAngle()) {
      return std::unexpected("a rotation without an angle");
    }
    const auto found = angles_.read(exact_, g.getAngle()->getId(), rotation);
    if (!found) {
      return std::unexpected(found.error());
    }
    const WrittenAngle &a = **found;
    if (a.fullTurn) {
      if (cs.empty()) {
        if (!counts_) {
          record(QasmAngle{.line = line_ + 1,
                           .gate = "gphase",
                           .exact = {},
                           .written = "pi",
                           .rotation = false,
                           .value = exact_.pi(),
                           .piMultiple = math::Rational(1)});
        }
        return instruction(GateCode::globalPhase, {}, {}, "pi");
      }
      const Wire &last = cs.back();
      std::string line;
      if (!last.value) {
        line += instruction(GateCode::x, {last.name});
      }
      line += instruction(GateCode::z, {last.name}, cs.drop_back());
      if (!last.value) {
        line += instruction(GateCode::x, {last.name});
      }
      return line;
    }
    const auto targets = targetsOf(g);
    std::string line;
    if (a.negative) {
      line += instruction(GateCode::x, {targets.front()});
    }
    std::string body = instruction(code, targets, cs, a.text, &a);
    if (!counts_) {
      // Keep a negated shared angle as one node rather than distributing its sign over its terms.
      const math::XId magnitude = !a.negative    ? a.exact
                                  : a.piMultiple ? exact_.mul(exact_.number(*a.piMultiple), exact_.pi())
                                                 : exact_.butterfly(exact_.number(math::Rational(0)), a.exact, true);
      const std::string &shown = note(magnitude, a);
      if (!shown.empty()) {
        body.insert(body.size() - 1, " // " + shown);
      }
      record(QasmAngle{.line = line_ + prefix_ + (a.negative ? 2 : 1),
                       .gate = std::string(spelling(code)),
                       .exact = {},
                       .written = a.text,
                       .rotation = rotation,
                       .value = magnitude,
                       .piMultiple = a.piMultiple,
                       .nearest = a.nearest});
    }
    line += body;
    if (a.negative) {
      line += instruction(GateCode::x, {targets.front()});
    }
    return line;
  }

  // A written angle, recorded in the counted file's pass (the unitary file's angles are the same, in the same order).
  void record(QasmAngle a) {
    if (!unitary_) {
      records_.push_back(std::move(a));
    }
  }

  // Whether a short form reads a Walsh angle of many values (ExactExprs::walsh_angles): its list of angles is the
  // report's to state once, under its expressions; the file writes no comment for it, as for any long form. The form is
  // at most kQasmCommentChars long, so the walk is too.
  [[nodiscard]] bool readsWalshAngle(math::XId c) const {
    const std::optional<std::uint32_t> walsh = exact_.registered("walsh_angle");
    if (!walsh) {
      return false;
    }
    std::vector<math::XId> pending{c};
    while (!pending.empty()) {
      const math::ExactExprs::Node &n = exact_.node(pending.back());
      pending.pop_back();
      if (n.op == math::XOp::call && n.leaf == *walsh) {
        return true;
      }
      pending.insert(pending.end(), n.args.begin(), n.args.end());
    }
    return false;
  }

  // An angle's exact form for the comment after its gate, where its tree is short (none for a multiple of π, which the
  // literal already is), worked out once per angle. Only here, where the form is short, is a negative angle's
  // magnitude folded; the recorded value keeps −θ as one node.
  const std::string &note(math::XId magnitude, const WrittenAngle &a) {
    const auto [at, made] = notes_.try_emplace(magnitude.value);
    if (made && !a.piMultiple.has_value() &&
        !exact_.text_size(magnitude, kQasmCommentChars).tree.exceeds(kQasmCommentChars) &&
        !readsWalshAngle(magnitude)) {
      if (std::string text = exact_.text(a.negative ? exact_.neg(a.exact) : magnitude);
          text.size() <= kQasmCommentChars) {
        at->second = std::move(text);
      }
    }
    return at->second;
  }

  // A computed AND is a doubly controlled X. Its counted uncompute measures after H, then corrects the
  // phase and resets the measured wire. The unitary file uses another doubly controlled X.
  std::string andLines(const std::string &target, const Wire &a, const Wire &b, bool compute) {
    const std::array<Wire, 2> cs{a, b};
    if (compute || unitary_) {
      return instruction(GateCode::x, {target}, cs);
    }
    ++measured_;
    std::string out = instruction(GateCode::h, {target});
    if (counts_) {
      condition_ = layers_[target];
    } else {
      out += std::format("{} = measure {};\nif ({}) {{\n", kMeasured, target, kMeasured);
    }
    const auto flips = [&] {
      for (const Wire &c : cs) {
        if (!c.value) {
          out += instruction(GateCode::x, {c.name}, {}, {}, nullptr, "  ");
        }
      }
    };
    flips();
    out += instruction(GateCode::cz, {a.name, b.name}, {}, {}, nullptr, "  ");
    flips();
    out += instruction(GateCode::x, {target}, {}, {}, nullptr, "  ");
    condition_ = 0;
    if (!counts_) {
      out += "}\n";
    }
    return out;
  }

  // A gate under c ≥ 2 controls is written as the count prices it: c − 1 ANDs on temporaries (the ladder, named by
  // Names::ladders) fold the controls into one, the gate runs under that one, and the ladder is uncomputed backwards.
  // `body` writes the gate under the controls it is given, with the spare temporary a controlled SWAP's Fredkin AND
  // takes. A gate under at most one control is written as it is.
  using GateBody = llvm::function_ref<std::expected<std::string, std::string>(llvm::ArrayRef<Wire>, std::string_view)>;
  std::expected<std::string, std::string> laddered(mlir::Operation *op, llvm::ArrayRef<Control> controls,
                                                   GateBody body) {
    auto cs = wires(controls);
    static const std::vector<std::string> kNone;
    const auto found = names_.ladders.find(op);
    const std::vector<std::string> &temps = found == names_.ladders.end() ? kNone : found->second;
    std::string before;
    const std::size_t folds = cs.empty() ? 0 : cs.size() - 1;
    assert(folds <= temps.size() && "a gate's ladder has the temporaries nameRegisters gave it");
    const auto beforeFold = [&](std::size_t i) { return i == 0 ? cs.front() : Wire{.name = temps[i - 1]}; };
    for (std::size_t i = 0; i < folds; ++i) {
      before += andLines(temps[i], beforeFold(i), cs[i + 1], true);
    }
    const std::string spare = folds < temps.size() ? temps[folds] : std::string();
    const Wire last{.name = folds == 0 ? std::string() : temps[folds - 1]};
    prefix_ = static_cast<std::size_t>(std::ranges::count(before, '\n'));
    const std::expected<std::string, std::string> inner =
        body(folds == 0 ? llvm::ArrayRef(cs) : llvm::ArrayRef(last), spare);
    prefix_ = 0;
    if (!inner) {
      return inner;
    }
    before += *inner;
    for (std::size_t i = folds; i-- > 0;) {
      before += andLines(temps[i], beforeFold(i), cs[i + 1], false);
    }
    return before;
  }

  template <class Gate> std::expected<std::string, std::string> plain(mlir::Operation *op, Gate g, GateCode code) {
    return laddered(op, controls(g),
                    [&](llvm::ArrayRef<Wire> cs, std::string_view) { return instruction(code, targetsOf(g), cs); });
  }
  template <class Gate>
  std::expected<std::string, std::string> turned(mlir::Operation *op, Gate g, GateCode code, bool rotation) {
    return laddered(op, controls(g),
                    [&](llvm::ArrayRef<Wire> cs, std::string_view) { return angled(g, code, rotation, cs); });
  }

  // A controlled SWAP is three CNOTs with a temporary AND and its uncompute.
  std::expected<std::string, std::string> swapped(mlir::Operation *op, SwapOp g) {
    return laddered(op, controls(g), [&](llvm::ArrayRef<Wire> cs, std::string_view spare) {
      const std::string a = qubit(target(g, 0));
      const std::string b = qubit(target(g, 1));
      if (cs.empty()) {
        return instruction(GateCode::swap, {a, b});
      }
      const std::string temporary(spare);
      const Wire first{.name = a};
      const Wire second{.name = b};
      std::string line = instruction(GateCode::x, {a}, second);
      line += andLines(temporary, cs.front(), first, true);
      line += instruction(GateCode::x, {b}, {Wire{.name = temporary}});
      line += andLines(temporary, cs.front(), first, false);
      line += instruction(GateCode::x, {a}, second);
      return line;
    });
  }

  std::expected<std::string, std::string> gate(mlir::Operation *op) {
    return llvm::TypeSwitch<mlir::Operation *, std::expected<std::string, std::string>>(op)
        .Case<XOp>([&](XOp g) { return plain(op, g, GateCode::x); })
        .Case<ZOp>([&](ZOp g) { return plain(op, g, GateCode::z); })
        .Case<HOp>([&](HOp g) { return plain(op, g, GateCode::h); })
        .Case<SOp>([&](SOp g) { return plain(op, g, GateCode::s); })
        .Case<SdgOp>([&](SdgOp g) { return plain(op, g, GateCode::sdg); })
        .Case<TOp>([&](TOp g) { return plain(op, g, GateCode::t); })
        .Case<TdgOp>([&](TdgOp g) { return plain(op, g, GateCode::tdg); })
        .Case<SwapOp>([&](SwapOp g) { return swapped(op, g); })
        .Case<RyOp>([&](RyOp g) { return turned(op, g, GateCode::ry, true); })
        .Case<RzOp>([&](RzOp g) { return turned(op, g, GateCode::rz, true); })
        .Case<PhaseOp>([&](PhaseOp g) { return turned(op, g, GateCode::phase, false); })
        .Case<GPhaseOp>([&](GPhaseOp g) { return turned(op, g, GateCode::globalPhase, false); })
        .Case<AndOp>([&](AndOp g) -> std::expected<std::string, std::string> {
          const auto cs = wires(controls(g));
          return andLines(qubit(target(g, 0)), cs[0], cs[1], true);
        })
        .Case<UnandOp>([&](UnandOp g) -> std::expected<std::string, std::string> {
          const auto cs = wires(controls(g));
          return andLines(qubit(target(g, 0)), cs[0], cs[1], false);
        })
        .Default([](mlir::Operation *) -> std::expected<std::string, std::string> { return std::string(); });
  }

  CircuitOp circuit_;
  math::ExactExprs &exact_;
  Names names_;
  bool unitary_ = false;
  std::size_t line_ = 0;   // the lines written so far
  std::size_t prefix_ = 0; // the lines of a gate's ladder written before the gate itself
  PreparedAngles &angles_;
  std::unordered_map<std::uint32_t, std::string> notes_; // by the written angle's value: its comment, or none
  std::vector<QasmAngle> records_;
  std::uint64_t measured_ = 0;
  std::optional<GateCosts> counts_;
  llvm::StringMap<std::uint64_t> layers_;
  llvm::DenseMap<std::uint32_t, math::XId> applied_;
  std::uint64_t condition_ = 0;
};

} // namespace

std::expected<const WrittenAngle *, std::string> PreparedAngles::read(math::ExactExprs &x, math::XId angle,
                                                                      bool rotation) {
  const std::uint64_t key = (std::uint64_t{angle.value} << 1U) | (rotation ? 1U : 0U);
  if (const auto found = written_.find(key); found != written_.end()) {
    return &found->second;
  }
  auto value = writeAngle(x, angle, rotation);
  if (!value) {
    return std::unexpected(std::move(value).error());
  }
  return &written_.try_emplace(key, *std::move(value)).first->second;
}

std::expected<Qasm, std::string> emitQasm(CircuitOp circuit) {
  PreparedAngles angles;
  return emitQasm(circuit, angles);
}

std::expected<Qasm, std::string> emitQasm(CircuitOp circuit, PreparedAngles &angles) {
  if (!circuit) { // a size refused (Simulate.cpp's programOf)
    return std::unexpected("no circuit: the size was refused");
  }
  return Emitter(circuit, MarbleDialect::of(circuit.getContext()).exact(), angles).run();
}

std::expected<Counts, std::string> countWritten(CircuitOp circuit) {
  PreparedAngles angles;
  return countWritten(circuit, angles);
}

std::expected<Counts, std::string> countWritten(CircuitOp circuit, PreparedAngles &angles) {
  if (!circuit) {
    return std::unexpected("no circuit: the size was refused");
  }
  return Emitter(circuit, MarbleDialect::of(circuit.getContext()).exact(), angles).count();
}

} // namespace marble::circuit
