#pragma once

// The certificate's tests from facts given by hand (CertifyVerdictsTest.cpp, CertifyProvedSignTest.cpp,
// CertifyEnclosureTextTest.cpp): a domain N >= 1 at the sizes N = 2, 8 and 64, and the report certified() gives at the
// least of them.

#include <cstdint>
#include <optional>
#include <vector>

#include "Certify/Verdicts.h"

namespace marble::certify::testing {

struct TestCertificate {
  compiler::CertificateReport report;
  std::optional<Certified::Violation> violated;
};

struct Fixture {
  math::Context ctx{*math::Domain::parse("N >= 1")};
  math::Formulas formulas;
  math::ExactExprs x{ctx, formulas};
  std::vector<math::Names> targets;
  Failures failures;
  Fixture() {
    for (const std::int64_t n : {2, 8, 64}) {
      math::Names names;
      names.params["N"] = math::Integer(n);
      targets.push_back(names);
    }
  }
  math::XId number(std::int64_t v) { return x.number(math::Rational(v)); }
  math::XId n() { return x.size(ctx.symbol(*ctx.param("N"))); }
  // The certificate at the least of the sizes (N = 2).
  TestCertificate run(const Facts &facts, math::XId alpha) {
    const math::Names fixed;
    BoundValues values(x, failures, targets.front(), fixed);
    VerdictMemos memos(values.exact().context());
    CertificatePublication publication;
    auto checked = certified(values, failures, memos, facts, alpha, false, {}, true, 10, publication);
    return {.report = std::move(publication).finish(), .violated = std::move(checked.violated)};
  }
};

} // namespace marble::certify::testing
