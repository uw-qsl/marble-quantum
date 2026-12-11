#pragma once

// The certificate's fields of one result: lo and hi at each target, r's interval, and the verdicts,
// from its class's facts and its α.

#include <optional>
#include <set>
#include <string>
#include <vector>

#include "Certify/Facts.h"
#include "Certify/Failures.h"
#include "Certify/SharedAnswers.h"
#include "Certify/Tight.h"
#include "marble/compiler/Report.h"

namespace marble::certify {

// Completed fields for a frontier member and target. Publishing another proof can only strengthen the report.
class CertificatePublication {
public:
  void publish(compiler::CertificateReport next);
  // The strongest lower and upper bound of the results' class noted for `alpha` (BoundValues::noteBound), where it
  // is not the bound shown: one the certificate proved and a cut kept it from showing, or one the witness search
  // found before its own allowance ended. With `digits` (on the size's certificate's work, after its certified(),
  // where that work lasts) the bound's digits are made and it is published as any other (publish). Without them
  // (after a cut ended the certificate's part) no digit is made: the bound is shown with its rule, expression and
  // exact value, its decimal "unknown", and only where no bound is shown with a decimal, so that what a smaller
  // allowance shows every larger one shows.
  void publishNoted(const BoundValues &values, math::XId alpha, std::optional<int> digits);
  // The bounds certified() chose for the report it publishes, by their expressions: publishNoted tells the strongest
  // noted from them without writing either out.
  void chose(std::optional<math::XId> lo, math::XId hi) {
    chosenLo_ = lo;
    chosenHi_ = hi;
  }
  void markExactNormOnDomain() { exactNormOnDomain_ = true; }
  [[nodiscard]] bool hasExactNormOnDomain() const { return exactNormOnDomain_; }
  [[nodiscard]] compiler::CertificateReport finish() && { return std::move(report_); }

private:
  compiler::CertificateReport report_;
  bool exactNormOnDomain_ = false;
  std::optional<math::XId> chosenLo_;
  std::optional<math::XId> chosenHi_;
};

// The certificate at one size, as the report writes it, and whether a bound failed its invariant there.
struct Certified {
  // A lower bound above α, or above an upper bound, at a size, decided: a soundness bug in α or in the bounds (the
  // caller's internal error).
  struct Violation {
    std::string size;    // the size's parameters, "n = 3" ("its one size" for a program without any)
    std::string decimal; // the bound's value there
    std::string rule;
    std::string alpha; // α's value there
  };
  std::optional<Violation> violated;
};

// Proofs on the common family domain with the same consts and log parameters, shared across members and sizes.
struct VerdictMemos {
  explicit VerdictMemos(const math::Context &ctx) : tight(ctx), growth(ctx) {}

  SharedAnswers<std::pair<math::XId, math::XId>, std::optional<TightCertificate>> tight;
  SharedAnswers<math::XId, math::Growth> growth;
  FractionReader::Products products;
};

// The fields at the size (`past`: the result's values are past a budget there). lo is the strongest of the facts'
// bounds there (Facts.h), its expression, rule, thresholds and value one bound's, a value where it is positive; hi is
// the least there of the class's results' α and this one's. Every bound is checked against α. tight is yes where lo
// is α (C = 1) or α/lo reads no parameter (C its value, rounded up); bounded yes where hi is polylog, no where lo is
// superpolylog. Each threshold is at least the domain's minimum, which every fact was derived on (the cut to the least
// sizes). `digits`: the decimals' significant digits. The no verdicts (bounded, tight) claim a growth past every
// polylog, which the box of the minima witnesses only where it is the domain (`checkDomain`, Compile/Targets.h's):
// elsewhere they are not made. A value that reads no size (a tight constant, a growth) is read at the compile's consts
// (BoundValues::fixedNames).
Certified certified(BoundValues &values, Failures &failures, VerdictMemos &memos, const Facts &facts, math::XId alpha,
                    bool past, const std::set<std::string, std::less<>> &logParams, bool boxIsDomain, int digits,
                    CertificatePublication &publication);

// Earlier tight proofs that add a guarantee to this member on the family domain, across all its target rows.
void discardRedundantTightClaims(compiler::ResultReport &member, const std::map<std::string, std::string> &minima);

} // namespace marble::certify
