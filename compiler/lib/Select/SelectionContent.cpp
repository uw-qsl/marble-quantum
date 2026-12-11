#include "SelectionContent.h"

#include <algorithm>
#include <cstddef>
#include <expected>
#include <memory>
#include <string_view>
#include <utility>
#include <variant>

#include "Construct/Coupled.h"
#include "Construct/Prepare.h"
#include "Construct/StepBases.h"
#include "marble/math/Formula.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/raw_ostream.h"

namespace marble::select {
namespace {

// Lengths delimit strings and sequences, so no reserved character is needed inside a field.
void field(llvm::raw_ostream &out, std::string_view value) { out << value.size() << ":" << value; }

// A scalar recovered from an entry belongs to the construction's content.
// A scale written around a matrix keeps its own operation order.
Op contentOperation(const Realization &realization) {
  return realization.scalePhaseFollowsBody ? realization.parts.front()->op : realization.op;
}

std::string textOf(mlir::Type type) {
  std::string text;
  if (type) {
    llvm::raw_string_ostream out(text);
    type.print(out);
  }
  return text;
}

// The comparer's own work, in the meter's operations (a step being 1,024 of them): a byte of a candidate's fields or
// of a type's text written, a formatted number or a copied name, about 2 ns; a type, a value or a formula kept; for
// two candidates compared, a word of their fields or one pair of the things they keep read; and a pair of their parts
// pushed, popped and looked up among those seen. What ordering two forms reads, marble_math charges.
constexpr std::uint64_t kFieldByteOps = 4;
constexpr std::uint64_t kKeptValueOps = 16;
constexpr std::uint64_t kComparedPairOps = 2;
constexpr std::uint64_t kPartPairOps = 8;
constexpr std::uint64_t kBytesInAWord = 8;

} // namespace

void SelectionContent::charge(math::SaturatingCount ops) const {
  if (exact_.context().meter_refused()) {
    return;
  }
  const std::expected<void, math::Error> charged = exact_.context().spend_ops(ops, "ordering equal candidates");
  static_cast<void>(charged);
}

const LocalContent &SelectionContent::localContent(const Realization &realization) const {
  if (realization.localContent) {
    return *realization.localContent;
  }
  auto written = std::make_unique<LocalContent>();
  LocalContent &content = *written;
  llvm::raw_string_ostream out(content.fieldsWithMarks);
  // A mark among the fields, and what it stands for kept beside them with the mark's place: a type (none too), an
  // exact value (the unavailable value too) or a formula.
  const auto keep = [&](decltype(LocalContent::Kept::what) what, std::string_view mark) {
    content.kept.push_back({.place = static_cast<std::size_t>(out.tell()), .what = what});
    out << mark;
  };
  const auto keepType = [&](ShapeType shape) { keep(mlir::Type(shape), "t;"); };
  const auto keepValue = [&](math::XId value) { keep(value, ";"); };
  const auto keepFormula = [&](math::ExprId formula) { keep(formula, "f;"); };
  keepType(realization.type.getRows());
  keepType(realization.type.getCols());
  field(out, realization.var);
  keepType(realization.shape);
  if (realization.op == Op::scale) {
    keepFormula(realization.factor);
    out << realization.scalePhaseFollowsBody << ";";
  }
  const auto inventory = [&](const auto &value) {
    keepValue(value.width);
    keepValue(value.ancillas);
    keepValue(value.temporaries);
    if (value.beside) {
      keepValue(*value.beside);
    }
    out << value.groups.size() << ":";
    for (const auto &gate : value.groups) {
      out << static_cast<unsigned>(gate.kind) << "," << gate.controls << "," << gate.inForce << ","
          << static_cast<unsigned>(gate.fold) << "," << gate.cancels << gate.holdsOnly << gate.tolerant
          << gate.unclassified << "," << static_cast<unsigned>(gate.occurs) << "," << gate.keepsQubit << ",";
      if (gate.whereControlled) {
        out << gate.whereControlled->from << "," << gate.whereControlled->folded;
      }
      out << ";";
      keepValue(gate.count);
      if (gate.angle) {
        keepValue(*gate.angle);
      }
    }
  };
  if (realization.leaf) {
    const auto &leaf = *realization.leaf;
    const auto &piece = terms_.at(realization.piece);
    field(out, leaf.construction->name());
    field(out, leaf.detail);
    field(out, piece.row);
    field(out, piece.col);
    if (piece.kind == normalize::Kind::comp) {
      keepFormula(piece.formula);
    }
    keepValue(leaf.alpha);
    inventory(leaf.inventory);
    for (const auto &phase : leaf.inventory.phases) {
      out << phase.phases << ":";
      inventory(phase);
    }
  }
  out << static_cast<bool>(realization.prepare) << ";";
  if (realization.prepare) {
    const auto &prepare = *realization.prepare;
    keepValue(prepare.lo);
    keepValue(prepare.count);
    out << prepare.ratio.has_value() << prepare.phase.has_value() << ";";
    if (prepare.ratio) {
      keepValue(*prepare.ratio);
    }
    if (prepare.phase) {
      keepValue(*prepare.phase);
    }
    out << prepare.table.size() << ":";
    for (const auto value : prepare.table) {
      keepValue(value);
    }
    out << prepare.amplitudes.size() << ":";
    for (const auto value : prepare.amplitudes) {
      keepValue(value);
    }
  }
  const auto swaps = [&](const auto &transpositions) {
    out << transpositions.size() << ":";
    for (const auto &[first, second] : transpositions) {
      out << first << "," << second << ";";
    }
  };
  if (realization.op == Op::blocks) {
    const auto &blocks = realization.blocks;
    out << blocks.low << blocks.shared << "," << blocks.levelWidth << "," << blocks.termWidth << ";";
    keepValue(blocks.carries);
    keepValue(blocks.alpha);
    for (const auto value : blocks.rows) {
      out << value << ",";
    }
    out << ";";
    for (const auto value : blocks.cols) {
      out << value << ",";
    }
    out << ";";
    const auto span = [&](const QubitSpan &qubits) {
      keepValue(qubits.start);
      keepValue(qubits.width);
    };
    out << blocks.steps.size() << ":"; // each list's length, then its steps, each followed by its body
    forEachStep(blocks.steps, [&](const CircuitStep &step, unsigned) {
      out << static_cast<unsigned>(step.kind) << "," << step.part << "," << step.lowest << "," << step.shift.text()
          << ":";
      for (const auto code : step.codes) {
        out << code << ",";
      }
      out << ";";
      span(step.first);
      span(step.second);
      span(step.third);
      out << step.body.size() << ":";
    });
    for (const auto &angles : {&blocks.prepare, &blocks.unprepare}) {
      out << angles->size() << ":";
      for (const auto &level : *angles) {
        out << level.size() << ":";
        for (const auto angle : level) {
          keepValue(angle);
        }
      }
    }
  }
  if (realization.coupling) {
    const auto &coupling = *realization.coupling;
    out << coupling.in << "," << coupling.out << "," << coupling.width << "," << coupling.core.d << ";";
    keepValue(coupling.core.alpha);
    for (const auto *rotations : {&coupling.right->rotations, &coupling.left->rotations, &coupling.core.rotations}) {
      out << rotations->size() << ":";
      for (const auto &rotation : *rotations) {
        out << rotation.at << "," << rotation.bit << "," << static_cast<unsigned>(rotation.gate) << ";";
        keepValue(rotation.angle);
        swaps(rotation.before);
      }
    }
    swaps(coupling.core.after);
  }
  inventory(realization.own);
  // Charged once written: its size is the realization's own, which the compilation already holds.
  charge((math::SaturatingCount(content.fieldsWithMarks.size()) * kFieldByteOps) +
         (math::SaturatingCount(content.kept.size()) * kKeptValueOps));
  if (realization.storageCharged) { // a cache filled on a kept realization is paid for as it is filled
    exact_.context().keep_storage(content.words());
  }
  realization.localContent = std::move(written);
  return *realization.localContent;
}

std::strong_ordering SelectionContent::compareKept(const LocalContent::Kept &left,
                                                   const LocalContent::Kept &right) const {
  if (const auto order = left.what.index() <=> right.what.index(); order != 0) {
    return order;
  }
  if (const auto *value = std::get_if<math::XId>(&left.what)) {
    return exact_.order_by_forms(*value, std::get<math::XId>(right.what));
  }
  if (const auto *formula = std::get_if<math::ExprId>(&left.what)) {
    const math::ExprId other = std::get<math::ExprId>(right.what);
    if (*formula == other) { // a formula is made once
      return std::strong_ordering::equal;
    }
    // Two formulas, by their texts with their lengths first: the order a candidate's one text gave them, which the
    // published results keep. A text past the text budget says only its size.
    const auto lengthAndText = [&](math::ExprId written) {
      const std::string text = math::text(exact_.formulas(), written, exact_.context().budget());
      return std::to_string(text.size()) + ":" + text;
    };
    const std::string leftText = lengthAndText(*formula);
    const std::string rightText = lengthAndText(other);
    charge(math::SaturatingCount(leftText.size() + rightText.size()) * kFieldByteOps);
    return leftText <=> rightText;
  }
  const mlir::Type leftType = std::get<mlir::Type>(left.what);
  const mlir::Type rightType = std::get<mlir::Type>(right.what);
  if (leftType == rightType) { // a type is made once: one type, or none on both sides
    return std::strong_ordering::equal;
  }
  const std::string leftText = textOf(leftType);
  const std::string rightText = textOf(rightType);
  charge(math::SaturatingCount(leftText.size() + rightText.size()) * kFieldByteOps);
  return leftText <=> rightText;
}

std::strong_ordering SelectionContent::compareLocal(const LocalContent &left, const LocalContent &right) const {
  const std::string_view leftFields = left.fieldsWithMarks;
  const std::string_view rightFields = right.fieldsWithMarks;
  const auto common = static_cast<std::size_t>(std::ranges::mismatch(leftFields, rightFields).in1 - leftFields.begin());
  std::size_t pairsRead = 1 + (common / kBytesInAWord);
  // The two texts are written alike as far as they agree, so what the two keep at the marks in that part pairs up.
  // The first pair that differs comes before the texts' own first difference, and decides.
  std::strong_ordering order = std::strong_ordering::equal;
  for (std::size_t at = 0; order == 0 && at < left.kept.size() && at < right.kept.size() &&
                           left.kept[at].place < common && right.kept[at].place == left.kept[at].place;
       ++at) {
    ++pairsRead;
    order = compareKept(left.kept[at], right.kept[at]);
  }
  if (order == 0) {
    order = leftFields.substr(common) <=> rightFields.substr(common);
  }
  charge(math::SaturatingCount(pairsRead) * kComparedPairOps);
  return order;
}

std::strong_ordering SelectionContent::compare(const Realization &left, const Realization &right) const {
  using Pair = std::pair<const Realization *, const Realization *>;
  llvm::SmallVector<Pair> pending{{&left, &right}};
  llvm::DenseSet<Pair> seen;
  while (!pending.empty()) {
    const auto [a, b] = pending.pop_back_val();
    if (a == b || !seen.insert({a, b}).second) {
      continue;
    }
    if (const auto order = contentOperation(*a) <=> contentOperation(*b); order != 0) {
      return order;
    }
    if (const auto order = a->op <=> b->op; order != 0) {
      return order;
    }
    if (const auto order = compareLocal(localContent(*a), localContent(*b)); order != 0) {
      return order;
    }
    if (const auto order = a->parts.size() <=> b->parts.size(); order != 0) {
      return order;
    }
    charge(math::SaturatingCount(a->parts.size()) * kPartPairOps);
    for (std::size_t part = a->parts.size(); part > 0; --part) {
      pending.emplace_back(a->parts[part - 1].get(), b->parts[part - 1].get());
    }
  }
  return std::strong_ordering::equal;
}

} // namespace marble::select
