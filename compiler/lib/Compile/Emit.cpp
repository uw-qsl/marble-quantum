// The compile entry point (Compile.h): compile every circuit, then write each as OpenQASM 3 while the compilation that
// owns its exact angles is still alive, and complete its report entry (postselected qubits, register layout, written
// angles, and the certified angle errors). A circuit whose text cannot be written (an angle whose turn, sign or
// nearest double is undecided) is refused the way lowering refuses a size: no file, the reason in its entry, a
// `lowering` warning, an error under --strict.

#include "marble/Support/Check.h"
#include "marble/Support/InternalDiagnostic.h"
#include <charconv>
#include <cmath>
#include <format>
#include <limits>

#include "Circuit/QasmAngle.h"
#include "marble/Circuit/Count.h"
#include "marble/Circuit/Qasm.h"
#include "marble/Dialect/Marble/MarbleDialect.h"
#include "marble/compiler/Compile.h"
#include "marble/math/BudgetStops.h"
#include "marble/math/Dyadic.h"

namespace marble::compile {
namespace {

// The distance between the written and exact blocks is at most Σ c·|θ − θ̂| over the gates, where c is 1/2
// for a rotation and 1 for a phase. The reader takes the literal exactly as written or in doubles.
std::optional<math::XId> sumAngleErrors(math::ExactExprs &x, const std::vector<circuit::QasmAngle> &angles,
                                        bool inDoubles) {
  const math::XId half = x.number(*math::Rational::fraction(math::Integer(1), math::Integer(2)));
  std::vector<math::XId> terms;
  for (const circuit::QasmAngle &a : angles) {
    // A butterfly keeps θ − θ̂ as one node, so an angle that is a transform's shared sum is not flattened into its n
    // terms (n² terms over n angles). A literal equal to its angle contributes exactly 0.
    const math::XId written = inDoubles ? circuit::readInDoubles(x, a.piMultiple, a.nearest)
                                        : circuit::readAsPrinted(x, a.written, a.piMultiple);
    if (x.context().meter_refused()) {
      return std::nullopt;
    }
    if (written == a.value) {
      continue;
    }
    const math::XId error = x.abs(x.butterfly(a.value, written, true));
    terms.push_back(a.rotation ? x.mul(half, error) : error);
    if (x.context().meter_refused()) {
      return std::nullopt;
    }
  }
  return x.add(terms);
}

// Whether a decimal text (digits, a point, an exponent) is at most the greatest double. Its order of magnitude
// decides wherever it can: 10 to the text's exponent is written out only for a value within a few digits of the
// limit, never for an exponent that is itself a large number. Example: "3.6e+483" is past it by its exponent alone.
bool withinTheDoubles(std::string_view decimal) {
  constexpr std::int64_t kLargestExponent = std::numeric_limits<double>::max_exponent10; // 10^308 is a double
  constexpr std::int64_t kFar = 1'000'000'000'000;                                       // past any text's length
  const std::size_t mark = decimal.find_first_of("eE");
  const std::string_view mantissa = decimal.substr(0, mark);
  if (mantissa.starts_with('-') || mantissa.find_first_of("123456789") == std::string_view::npos) {
    return true; // negative or zero
  }
  std::int64_t exponent = 0;
  if (mark != std::string_view::npos) {
    std::string_view written = decimal.substr(mark + 1);
    const bool down = written.starts_with('-');
    if (down || written.starts_with('+')) {
      written.remove_prefix(1);
    }
    std::int64_t size = 0;
    const std::from_chars_result read = std::from_chars(written.data(), written.data() + written.size(), size);
    size = read.ec == std::errc() && size < kFar ? size : kFar; // an exponent past kFar decides as kFar does
    exponent = down ? -size : size;
  }
  const std::size_t point = mantissa.find('.');
  const auto wholeDigits = static_cast<std::int64_t>(point == std::string_view::npos ? mantissa.size() : point);
  const std::int64_t pastThePoint = static_cast<std::int64_t>(mantissa.size()) - wholeDigits;
  if (exponent + wholeDigits <= kLargestExponent) {
    return true; // below 10^308
  }
  if (exponent - pastThePoint > kLargestExponent) {
    return false; // at least 10^309
  }
  const math::Rational largest = *math::Rational::of_double(std::numeric_limits<double>::max());
  return circuit::decimalValue(decimal) <= largest;
}

// An enclosure's upper end as a decimal at least as large, or "unknown" without a finite enclosure or past the
// doubles' range (the report's reader of this text is a double's): the ball's exact upper end rounded up to a double
// (the text is an output). A value at the doubles' limit can have an enclosure a hair above it: there the value's own
// decimal rounded up decides, printed where it is within the range.
std::string upperBoundText(math::ExactExprs &x, math::XId value) {
  constexpr int kDigits = 17; // a double's, so both forms print as many
  const std::optional<math::RealBall> ball = x.real_ball(value);
  if (!ball) {
    return "unknown";
  }
  const double end = math::Dyadic::upper_end(*ball).to_double(math::Dyadic::Round::up);
  if (!std::isfinite(end)) {
    const std::string exact = x.decimal(value, kDigits, math::ExactExprs::Round::up);
    return exact != "unknown" && withinTheDoubles(exact) ? exact : "unknown";
  }
  // The shortest decimal that reads back as the upper end may lie below it; the next double's text lies above it.
  std::string text = std::format("{}", end);
  const math::Rational upper = *math::Rational::of_double(end);
  if (circuit::decimalValue(text) < upper) {
    const double next = std::nextafter(end, std::numeric_limits<double>::infinity());
    // The greatest finite double is an integer, so its exact text is a decimal too.
    return std::isfinite(next) ? std::format("{}", next) : upper.text();
  }
  return text;
}

} // namespace

using WrittenAngles = std::vector<std::vector<circuit::QasmAngle>>;

static mlir::LogicalResult writeCircuits(ProgramOp program, const Request &request, Compiled &held, Output &out,
                                         WrittenAngles &writtenAngles) {
  compiler::Report &report = held.report();
  math::ExactExprs &x = MarbleDialect::of(program->getContext()).exact();
  out.qasm.assign(report.circuits.size(), "");
  out.unitary.assign(report.circuits.size(), "");
  writtenAngles.resize(report.circuits.size());
  for (std::size_t i = 0; i < report.circuits.size(); ++i) { // one circuit per headline and target size
    compiler::CircuitReport &entry = report.circuits[i];
    if (entry.refusal.has_value()) {
      continue; // lowering refused this size (its budget)
    }
    math::BudgetStops::Causes writingStops;
    std::optional<math::Error> writeCut;
    auto qasm = [&] {
      const math::BudgetStops stops(x.context(), writingStops);
      math::WorkSite site = held.circuitSite(i);
      site.stage = "writing circuit files";
      const math::MeterSite workSite(x.context(), site);
      math::MeterAllowance circuitWork(math::ScopeKind::circuit);
      const math::MeterScope scope(x.context(), circuitWork);
      auto written = [&]() -> std::expected<circuit::Qasm, std::string> {
        const auto operations = math::SaturatingCount(held.angles(i).instructionVisits()) + entry.afterPasses.qubits;
        if (const auto paid = x.context().spend_ops(operations, "writing circuit instructions"); !paid) {
          return std::unexpected(paid.error().message);
        }
        return circuit::emitQasm(held.circuits()[i], held.angles(i));
      }();
      writeCut = scope.refusal();
      return written;
    }();
    if (writeCut && math::implementation_fault(writeCut->code)) {
      return reportInternalError(program.getLoc(), "writing a circuit's file", *writeCut);
    }
    if (writeCut || !qasm) { // refused like a lowering refusal
      std::string reason = writeCut ? writeCut->message : qasm.error();
      for (const auto &[field, cause] : writingStops) {
        if (const std::string advice = cause.advice(); !advice.empty() && !reason.contains(advice)) {
          reason += " " + advice;
        }
      }
      const std::string message =
          std::format("no file written at target {} ({}): {}", entry.target, entry.headline, reason);
      entry.refusal = message;
      report.warnings.push_back(compiler::Warning{.code = "lowering", .message = message});
      (request.strict ? mlir::emitError(program.getLoc()) : mlir::emitWarning(program.getLoc())) << message;
      out.failed = out.failed || request.strict;
      continue;
    }
    if (qasm->qubits != entry.afterPasses.qubits) { // the registers must be exactly the qubits counted (QasmNames.cpp)
      return reportInternalError(
          mlir::cast<ReturnOp>(program.getBody().front().getTerminator()).getValue().getLoc(),
          "writing a circuit's file",
          math::internal_error(std::format("The file at target {} must declare the {} qubits counted, found {}",
                                           entry.target, entry.afterPasses.qubits, qasm->qubits))
              .error());
    }
    entry.postselected = qasm->postselected;
    entry.columns = qasm->input;
    entry.rows = qasm->output;
    entry.unitaryT = entry.afterPasses.t + circuit::kAndT * qasm->measured;
    for (const circuit::QasmAngle &a : qasm->angles) {
      entry.angles.push_back(
          compiler::AngleReport{.line = a.line, .gate = a.gate, .exact = a.exact, .written = a.written});
    }
    entry.expressions = qasm->expressions;
    out.qasm[i] = qasm->text;
    out.unitary[i] = qasm->unitary;

    writtenAngles[i] = std::move(qasm->angles);
  }
  return mlir::success();
}

static mlir::LogicalResult boundAngles(ProgramOp program, const Request &request, Compiled &held,
                                       const WrittenAngles &writtenAngles, Output &out) {
  compiler::Report &report = held.report();
  math::ExactExprs &x = MarbleDialect::of(program->getContext()).exact();
  for (std::size_t i = 0; i < report.circuits.size(); ++i) {
    compiler::CircuitReport &entry = report.circuits[i];
    if (entry.refusal) {
      continue;
    }
    compiler::CircuitErrorBounds &bounds = entry.errorBounds.emplace(
        compiler::CircuitErrorBounds{.normalized = {.printed = "unknown", .doubles = "unknown"},
                                     .scaled = {.printed = "unknown", .doubles = "unknown"}});
    const math::XId alpha = held.alphas()[i];
    math::BudgetStops::Causes errorStops;
    std::optional<math::Error> fault;
    const auto errorBounds = [&](bool inDoubles, std::string &normalized, std::string &scaled) {
      math::BudgetStops::Causes localStops;
      {
        const math::BudgetStops stops(x.context(), localStops);
        math::WorkSite site = held.circuitSite(i);
        site.stage = "bounding the written circuit angles";
        const math::MeterSite workSite(x.context(), site);
        math::MeterAllowance circuitWork(math::ScopeKind::circuit);
        const math::MeterScope scope(x.context(), circuitWork);
        const auto sum = sumAngleErrors(x, writtenAngles[i], inDoubles);
        if (sum && !scope.refusal()) {
          normalized = upperBoundText(x, *sum);
          if (!scope.refusal()) {
            scaled = upperBoundText(x, x.mul(alpha, *sum));
          }
        }
        if (const auto &error = scope.refusal(); error && math::implementation_fault(error->code)) {
          fault = *error;
        }
      }
      if (normalized == compiler::kUnknown || scaled == compiler::kUnknown) {
        errorStops.merge(localStops);
      }
    };
    errorBounds(false, bounds.normalized.printed, bounds.scaled.printed);
    errorBounds(true, bounds.normalized.doubles, bounds.scaled.doubles);
    if (fault || x.host_fault()) {
      return reportInternalError(program.getLoc(), "bounding the written circuit's angle errors",
                                 fault ? *fault : *x.host_fault());
    }
    for (const auto &[field, cause] : errorStops) {
      const std::string message = std::format(
          "Angle error bounds for the file at target {} ({}) were cut short. {}", entry.target, entry.headline,
          cause.remedy.kind == math::BudgetRemedy::Kind::none ? math::BudgetRemedy::fixed(field).advice()
                                                              : cause.advice());
      report.warnings.push_back({.code = "lowering", .message = message});
      (request.strict ? mlir::emitError(program.getLoc()) : mlir::emitWarning(program.getLoc())) << message;
      out.failed = out.failed || request.strict;
    }
  }
  return mlir::success();
}

mlir::FailureOr<Output> compile(ProgramOp program, const Request &request) {
  Output out;
  WrittenAngles writtenAngles;
  const auto finish = [&](Compiled &compiled) { return writeCircuits(program, request, compiled, out, writtenAngles); };
  const auto finishReport = [&](Compiled &compiled) {
    return boundAngles(program, request, compiled, writtenAngles, out);
  };
  MARBLE_CHECK(compiled, compileCircuits(program, request, finish, finishReport));
  out.failed = out.failed || (**compiled).failed();
  out.report = std::move((**compiled).report());
  return out;
}

} // namespace marble::compile
