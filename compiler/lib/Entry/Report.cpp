// The report as JSON (compiler/Report.h): every field in the order of its declaration, one value to a line, two spaces
// to a level, maps in key order, strings escaped, an optional absent as null. Deterministic: nothing but the report
// is read.

#include "marble/compiler/Report.h"
#include "marble/math/BudgetKnobs.h"

#include <algorithm>
#include <format>
#include <functional>
#include <ranges>

namespace marble::compiler {
namespace {

constexpr std::string_view kIndent = "  ";

std::string quoted(std::string_view text) {
  std::string out = "\"";
  for (const char c : text) {
    switch (c) {
    case '"':
      out += "\\\"";
      break;
    case '\\':
      out += "\\\\";
      break;
    case '\n':
      out += "\\n";
      break;
    case '\r':
      out += "\\r";
      break;
    case '\t':
      out += "\\t";
      break;
    case '\b':
      out += "\\b";
      break;
    case '\f':
      out += "\\f";
      break;
    default:
      out +=
          static_cast<unsigned char>(c) < 0x20 ? std::format("\\u{:04x}", static_cast<unsigned>(c)) : std::string(1, c);
    }
  }
  return out + '"';
}

// An object or an array being written: its entries one to a line, the closing bracket at the level of the opening.
class Block {
public:
  Block(std::string &out, char open, char close, std::size_t depth) : out_(out), close_(close), depth_(depth) {
    out_ += open;
  }
  Block(const Block &) = delete;
  Block &operator=(const Block &) = delete;
  ~Block() {
    if (count_ > 0) {
      out_ += '\n' + indent(depth_);
    }
    out_ += close_;
  }
  // The next entry begins: a comma after the last, a line, and `key: ` for an object's.
  std::string &entry(std::string_view key = {}) {
    out_ += count_++ > 0 ? ",\n" : "\n";
    out_ += indent(depth_ + 1);
    if (!key.empty()) {
      out_ += quoted(key) + ": ";
    }
    return out_;
  }
  [[nodiscard]] std::size_t depth() const { return depth_ + 1; }

private:
  static std::string indent(std::size_t depth) {
    std::string out;
    for (std::size_t i = 0; i < depth; ++i) {
      out += kIndent;
    }
    return out;
  }
  std::string &out_;
  char close_;
  std::size_t depth_;
  std::size_t count_ = 0;
};

void strings(Block &parent, std::string_view key, const std::vector<std::string> &items) {
  Block list(parent.entry(key), '[', ']', parent.depth());
  for (const std::string &item : items) {
    list.entry() += quoted(item);
  }
}

void cost(Block &parent, std::string_view key, const CostReport &c) {
  std::string &out = parent.entry(key);
  Block object(out, '{', '}', parent.depth());
  object.entry("expression") += quoted(c.expression);
  strings(object, "at", c.at);
  strings(object, "decimal", c.decimal);
}

// An array of one entry a size, in the order of the targets: `write` writes that size's certificate's value into it.
template <typename Write>
void eachSize(Block &parent, std::string_view key, const std::vector<CertificateReport> &certificates, Write write) {
  Block list(parent.entry(key), '[', ']', parent.depth());
  for (const CertificateReport &c : certificates) {
    write(list, c);
  }
}

// The thresholds a bound or a claim holds from, as an object of each parameter's least value.
void thresholds(std::string &entry, std::size_t depth, const auto &from) {
  Block object(entry, '{', '}', depth);
  for (const auto &[name, least] : from) {
    object.entry(name) += quoted(least);
  }
}

// A bound at each size: each of its fields an array over the sizes.
void bound(Block &parent, std::string_view key, const std::vector<CertificateReport> &certificates,
           const BoundReport CertificateReport::*which) {
  Block object(parent.entry(key), '{', '}', parent.depth());
  const auto of = [&](const CertificateReport &c) -> const BoundReport & { return c.*which; };
  eachSize(object, "expression", certificates, [&](Block &l, const auto &c) { l.entry() += quoted(of(c).expression); });
  eachSize(object, "rule", certificates,
           [&](Block &l, const auto &c) { l.entry() += of(c).rule.empty() ? "null" : quoted(of(c).rule); });
  eachSize(object, "validFrom", certificates,
           [&](Block &l, const auto &c) { thresholds(l.entry(), l.depth(), of(c).validFrom); });
  eachSize(object, "at", certificates, [&](Block &l, const auto &c) { l.entry() += quoted(of(c).at); });
  eachSize(object, "decimal", certificates, [&](Block &l, const auto &c) { l.entry() += quoted(of(c).decimal); });
  eachSize(object, "ball", certificates, [&](Block &l, const auto &c) { l.entry() += quoted(of(c).ball); });
  eachSize(object, "also", certificates, [&](Block &l, const auto &c) {
    Block also(l.entry(), '[', ']', l.depth());
    for (const AlsoReport &a : of(c).also) {
      Block item(also.entry(), '{', '}', also.depth());
      item.entry("rule") += quoted(a.rule);
      item.entry("decimal") += quoted(a.decimal);
    }
  });
}

void blocker(Block &parent, const Blocker &b) {
  Block object(parent.entry(), '{', '}', parent.depth());
  object.entry("piece") += quoted(b.piece);
  object.entry("fallback") += quoted(b.fallback);
  object.entry("tPlusRUpperBound") += quoted(b.tPlusRUpperBound);
  object.entry("route") += quoted(b.route);
}

void result(Block &parent, const ResultReport &r) {
  Block object(parent.entry(), '{', '}', parent.depth());
  object.entry("realization") += quoted(r.realization);
  strings(object, "parts", r.parts);
  object.entry("headline") += r.headline.empty() ? "null" : quoted(r.headline);
  cost(object, "alpha", r.alpha);
  object.entry("alphaFoundByLowering") += r.alphaFound ? "true" : "false";
  cost(object, "t", r.t);
  cost(object, "r", r.r);
  cost(object, "qubits", r.qubits);
  cost(object, "gates", r.gates);
  cost(object, "alphaCost", r.alphaCost);
  if (r.model) { // a cost model other than t+r (the default's report has no entry)
    Block model(object.entry("model"), '{', '}', object.depth());
    cost(model, "cost", r.model->cost);
    cost(model, "synthesisT", r.model->synthesisT);
    for (const auto &[key, c] :
         {std::pair("cliffords", &r.model->cliffords), std::pair("synthesisCliffords", &r.model->synthesisCliffords)}) {
      if (c->has_value()) {
        cost(model, key, **c);
      } else {
        model.entry(key) += "null";
      }
    }
  }
  object.entry("efficient") += r.efficient ? "true" : "false";
  strings(object, "countsAre", r.countsAre);
  {
    Block blockers(object.entry("blockers"), '[', ']', object.depth());
    for (const Blocker &b : r.blockers) {
      blocker(blockers, b);
    }
  }
  {
    Block verdict(object.entry("alphaPolylog"), '{', '}', object.depth());
    verdict.entry("verdict") += quoted(r.alphaPolylog);
    verdict.entry("cause") += r.alphaPolylogCause.empty() ? "null" : quoted(r.alphaPolylogCause);
  }
  if (!r.excludedAtSize.empty()) {
    Block slots(object.entry("excludedAtSize"), '[', ']', object.depth());
    for (const auto &reason : r.excludedAtSize)
      slots.entry() += reason ? quoted(*reason) : "null";
  }
  // the σ₁ certificate: each field an array over the sizes, in the targets' order (each size certified on its own)
  const std::vector<CertificateReport> &cs = r.certificates;
  bound(object, "lo", cs, &CertificateReport::lo);
  bound(object, "hi", cs, &CertificateReport::hi);
  {
    Block ratio(object.entry("ratio"), '{', '}', object.depth());
    eachSize(ratio, "low", cs, [](Block &l, const CertificateReport &c) { l.entry() += quoted(c.ratioLow); });
    eachSize(ratio, "high", cs, [](Block &l, const CertificateReport &c) { l.entry() += quoted(c.ratioHigh); });
  }
  const auto orNull = [](const std::string &text) { return text.empty() ? std::string("null") : quoted(text); };
  {
    Block verdicts(object.entry("verdicts"), '{', '}', object.depth());
    {
      Block tight(verdicts.entry("tight"), '{', '}', verdicts.depth());
      eachSize(tight, "verdict", cs, [](Block &l, const auto &c) { l.entry() += quoted(c.verdicts.tight); });
      eachSize(tight, "constant", cs, [&](Block &l, const auto &c) { l.entry() += orNull(c.verdicts.constant); });
      eachSize(tight, "witness", cs, [&](Block &l, const auto &c) { l.entry() += orNull(c.verdicts.tightWitness); });
      // r ≤ constant for the parameters at least these
      eachSize(tight, "from", cs,
               [](Block &l, const auto &c) { thresholds(l.entry(), l.depth(), c.verdicts.tightFrom); });
      if (std::ranges::any_of(cs, [](const auto &c) { return !c.verdicts.earlierTightClaims.empty(); })) {
        eachSize(tight, "also", cs, [](Block &l, const auto &c) {
          Block claims(l.entry(), '[', ']', l.depth());
          for (const TightClaimReport &claim : c.verdicts.earlierTightClaims) {
            Block proof(claims.entry(), '{', '}', claims.depth());
            proof.entry("constant") += quoted(claim.constant);
            thresholds(proof.entry("from"), proof.depth(), claim.from);
          }
        });
      }
    }
    {
      Block bounded(verdicts.entry("bounded"), '{', '}', verdicts.depth());
      eachSize(bounded, "verdict", cs, [](Block &l, const auto &c) { l.entry() += quoted(c.verdicts.bounded); });
      eachSize(bounded, "witness", cs, [&](Block &l, const auto &c) { l.entry() += orNull(c.verdicts.witness); });
    }
    if (std::ranges::any_of(cs, [](const auto &c) { return !c.stoppedBy.empty(); })) {
      eachSize(verdicts, "stoppedBy", cs, [](Block &row, const auto &c) { strings(row, {}, c.stoppedBy); });
    }
    eachSize(verdicts, "tried", cs, [](Block &row, const auto &c) { strings(row, {}, c.verdicts.tried); });
  }
}

void circuit(Block &parent, const CircuitReport &c) {
  Block object(parent.entry(), '{', '}', parent.depth());
  object.entry("target") += std::to_string(c.target);
  object.entry("headline") += quoted(c.headline);
  object.entry("file") += c.file.has_value() ? quoted(*c.file) : "null";
  object.entry("unitaryFile") += c.unitaryFile.has_value() ? quoted(*c.unitaryFile) : "null";
  object.entry("t") += std::to_string(c.t);
  object.entry("r") += std::to_string(c.r);
  object.entry("qubits") += std::to_string(c.qubits);
  object.entry("gates") += std::to_string(c.gates);
  object.entry("depth") += std::to_string(c.depth);
  {
    Block passes(object.entry("afterPasses"), '{', '}', object.depth());
    passes.entry("t") += std::to_string(c.afterPasses.t);
    passes.entry("r") += std::to_string(c.afterPasses.r);
    passes.entry("qubits") += std::to_string(c.afterPasses.qubits);
    passes.entry("gates") += std::to_string(c.afterPasses.gates);
    passes.entry("depth") += std::to_string(c.afterPasses.depth);
  }
  if (c.model) { // a cost model other than t+r
    Block model(object.entry("model"), '{', '}', object.depth());
    for (const auto &[key, counts] :
         {std::pair("built", &c.model->built), std::pair("afterPasses", &c.model->afterPasses)}) {
      Block entry(model.entry(key), '{', '}', model.depth());
      entry.entry("cliffords") += counts->cliffords ? std::to_string(*counts->cliffords) : "null";
      entry.entry("cost") += quoted(counts->cost); // decimal text, like every cost, as it may pass 2^53
    }
  }
  object.entry("unitaryT") += std::to_string(c.unitaryT);
  object.entry("refusal") += c.refusal.has_value() ? quoted(*c.refusal) : "null";
  {
    Block refused(object.entry("notWritten"), '[', ']', object.depth());
    for (const NotWritten &n : c.notWritten) {
      Block entry(refused.entry(), '{', '}', refused.depth());
      entry.entry("realization") += quoted(n.realization);
      entry.entry("reason") += quoted(n.reason);
    }
  }
  if (c.writtenInstead) {
    Block instead(object.entry("writtenInstead"), '{', '}', object.depth());
    instead.entry("realization") += quoted(c.writtenInstead->realization);
    instead.entry("alpha") += quoted(c.writtenInstead->alpha);
    instead.entry("alphaExact") += quoted(c.writtenInstead->alphaExact);
  } else {
    object.entry("writtenInstead") += "null";
  }
  {
    Block layout(object.entry("layout"), '{', '}', object.depth());
    strings(layout, "columns", c.columns);
    strings(layout, "rows", c.rows);
    strings(layout, "columnShape", c.columnShape);
    strings(layout, "rowShape", c.rowShape);
    // A column's qubit that is no row's (a wide matrix's) starts holding its input bit and is postselected on 0, so
    // it is listed apart from the ancillas, which start in |0⟩ and are postselected on 0. The ANDs' temporaries are
    // measured within the circuit and are neither.
    const auto column = [&](const std::string &q) { return std::ranges::contains(c.columns, q); };
    // std::ranges::to as a call on the view, not as the last stage of the pipe: clang does not compile the pipe form
    // with libstdc++ 14 (Linux), and the two are the same collection.
    strings(layout, "postselectedColumns",
            std::ranges::to<std::vector<std::string>>(c.postselected | std::views::filter(column)));
    Block ancillas(layout.entry("ancillas"), '{', '}', layout.depth());
    ancillas.entry("start") += quoted("0");
    ancillas.entry("postselectedOn") += quoted("0");
    strings(ancillas, "qubits",
            std::ranges::to<std::vector<std::string>>(c.postselected | std::views::filter(std::not_fn(column))));
  }
  {
    Block angles(object.entry("angles"), '[', ']', object.depth());
    for (const AngleReport &a : c.angles) {
      Block entry(angles.entry(), '{', '}', angles.depth());
      entry.entry("line") += std::to_string(a.line);
      entry.entry("gate") += quoted(a.gate);
      entry.entry("exact") += quoted(a.exact);
      entry.entry("written") += quoted(a.written);
    }
  }
  {
    Block expressions(object.entry("expressions"), '[', ']', object.depth());
    for (const auto &[name, exact] : c.expressions) {
      Block entry(expressions.entry(), '{', '}', expressions.depth());
      entry.entry("name") += quoted(name);
      entry.entry("exact") += quoted(exact);
    }
  }
  if (!c.errorBounds) {
    object.entry("delta") += "null";
    object.entry("normalizedError") += "null";
    return;
  }
  const auto writeError = [&](std::string_view key, const auto &bound) {
    Block entry(object.entry(key), '{', '}', object.depth());
    entry.entry("printed") += quoted(bound.printed);
    entry.entry("doubles") += quoted(bound.doubles);
  };
  writeError("delta", c.errorBounds->scaled);
  writeError("normalizedError", c.errorBounds->normalized);
}

void exactSelection(Block &root, const std::vector<ExactSelectionTarget> &targets) {
  Block results(root.entry("exactSelection"), '[', ']', root.depth());
  for (const auto &target : targets) {
    Block object(results.entry(), '{', '}', results.depth());
    const auto points = [&](std::string_view name, const std::vector<ExactSelectionPoint> &entries) {
      Block list(object.entry(name), '[', ']', object.depth());
      for (const auto &point : entries) {
        Block entry(list.entry(), '{', '}', list.depth());
        entry.entry("realization") += quoted(point.realization);
        entry.entry("alpha") += quoted(point.alpha);
        entry.entry("alphaCost") += quoted(point.alphaCost);
        entry.entry("t") += quoted(point.t);
        entry.entry("r") += quoted(point.r);
        entry.entry("qubits") += quoted(point.qubits);
        entry.entry("gates") += quoted(point.gates);
        entry.entry("cliffords") += quoted(point.cliffords);
        entry.entry("efficient") += point.efficient ? "true" : "false";
        entry.entry("countsAreExact") += point.countsAreExact ? "true" : "false";
      }
    };
    points("frontier", target.frontier);
    points("headlines", target.headlines);
    if (target.stopped) {
      object.entry("stopped") += quoted(*target.stopped);
    }
    if (target.alphaInterval) {
      Block interval(object.entry("alphaInterval"), '{', '}', object.depth());
      interval.entry("lower") += quoted(target.alphaInterval->lower);
      interval.entry("upper") += quoted(target.alphaInterval->upper);
      interval.entry("message") += quoted(target.alphaInterval->message);
    }
    Block work(object.entry("work"), '{', '}', object.depth());
    work.entry("states") += std::to_string(target.work.states);
    work.entry("prices") += std::to_string(target.work.prices);
    work.entry("pairCapacity") += std::to_string(target.work.pairCapacity);
    work.entry("pairOffers") += std::to_string(target.work.pairOffers);
    work.entry("bounds") += std::to_string(target.work.bounds);
    work.entry("indexVisits") += std::to_string(target.work.indexVisits);
    work.entry("labels") += std::to_string(target.work.labels);
    work.entry("checked") += std::to_string(target.work.checked);
    work.entry("steps") += std::to_string(target.work.steps);
  }
}

} // namespace

std::string toJson(const Report &report) {
  std::string out;
  {
    Block root(out, '{', '}', 0);
    {
      Block targets(root.entry("targets"), '[', ']', root.depth());
      for (const auto &target : report.targets) {
        Block object(targets.entry(), '{', '}', targets.depth());
        for (const auto &[name, value] : target) {
          object.entry(name) += quoted(value);
        }
      }
    }
    if (!report.exactSelection.empty()) {
      exactSelection(root, report.exactSelection);
    }
    thresholds(root.entry("leastRequestedSizes"), root.depth(), report.leastRequestedSizes);
    if (report.costModel) { // a cost model other than t+r (the default's report has no entry)
      const CostModelReport &m = *report.costModel;
      Block model(root.entry("costModel"), '{', '}', root.depth());
      model.entry("name") += quoted(m.name);
      model.entry("epsilon") += quoted(m.epsilon);
      model.entry("measure") += quoted(m.measure);
      model.entry("headline") += quoted(m.headline);
      model.entry("rotationT") += quoted(m.rotationT);
      model.entry("rotationCliffords") += m.rotationCliffords ? quoted(*m.rotationCliffords) : "null";
    }
    {
      Block frontier(root.entry("frontier"), '[', ']', root.depth());
      for (const ResultReport &r : report.frontier) {
        result(frontier, r);
      }
    }
    {
      Block circuits(root.entry("circuits"), '[', ']', root.depth());
      for (const CircuitReport &c : report.circuits) {
        circuit(circuits, c);
      }
    }
    {
      Block warnings(root.entry("warnings"), '[', ']', root.depth());
      for (const Warning &w : report.warnings) {
        Block object(warnings.entry(), '{', '}', warnings.depth());
        object.entry("code") += quoted(w.code);
        object.entry("message") += quoted(w.message);
      }
    }
    strings(root, "refusals", report.refusals);
    root.entry("obligations") += report.obligations.empty() ? "null" : report.obligations;
    if (report.explorationStopped) {
      Block stop(root.entry("explorationStopped"), '{', '}', root.depth());
      stop.entry("limit") += quoted(report.explorationStopped->limit);
    }
    if (!report.sizeHints.empty())
      strings(root, "sizeHints", report.sizeHints);
    const auto unfinished = [&](std::string_view field, const std::vector<UnfinishedAttempt> &items) {
      Block attempts(root.entry(field), '[', ']', root.depth());
      for (const auto &[attempt, reason, advice] : items) {
        Block entry(attempts.entry(), '{', '}', attempts.depth());
        entry.entry("attempt") += quoted(attempt);
        entry.entry("reason") += quoted(reason);
        entry.entry("advice") += quoted(advice);
      }
    };
    if (!report.explorationNotFinished.empty()) {
      unfinished("explorationNotFinished", report.explorationNotFinished);
    }
    unfinished("selectionNotFinished", report.selectionNotFinished);
    {
      Block work(root.entry("work"), '{', '}', root.depth());
      report.work.forEachCount(
          [&](std::string_view name, std::uint64_t count) { work.entry(name) += std::to_string(count); });
    }
    if (!report.measured.empty()) { // the measure build's census (MeasuredStage): its totals, then each stage
      Block measure(root.entry("measure"), '{', '}', root.depth());
      std::uint64_t count = 0;
      std::uint64_t steps = 0;
      for (const MeasuredStage &stage : report.measured) {
        count += stage.count;
        steps += stage.steps;
      }
      measure.entry("count") += std::to_string(count);
      measure.entry("steps") += std::to_string(steps);
      Block stages(measure.entry("stages"), '[', ']', measure.depth());
      for (const MeasuredStage &stage : report.measured) {
        Block entry(stages.entry(), '{', '}', stages.depth());
        entry.entry("stage") += quoted(stage.stage);
        entry.entry("count") += std::to_string(stage.count);
        entry.entry("steps") += std::to_string(stage.steps);
      }
    }
    {
      Block trace(root.entry("trace"), '{', '}', root.depth());
      {
        Block rules(trace.entry("rules"), '{', '}', trace.depth());
        for (const auto &[name, count] : report.trace.rules) {
          rules.entry(name) += std::to_string(count);
        }
      }
      Block explorationRules(trace.entry("explorationRules"), '{', '}', trace.depth());
      for (const auto &[name, nodes] : report.trace.explorationRules) {
        explorationRules.entry(name) += std::to_string(nodes);
      }
    }
  }
  return out + '\n';
}

} // namespace marble::compiler
