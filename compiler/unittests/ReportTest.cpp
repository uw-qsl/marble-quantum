// toJson (compiler/Report.h): every field in the order of its declaration, maps in key order, strings escaped, the
// same report the same bytes. No JSON reader here: the text is held to goldens, and tests/test_compile_entry.py reads
// the reports of whole compilations with Python's.

#include <gtest/gtest.h>

#include "marble/compiler/Report.h"

namespace marble::compiler {
namespace {

TEST(ReportJson, AnEmptyReportHasEveryFieldInItsOrder) {
  EXPECT_EQ(toJson(Report{}), R"json({
  "targets": [],
  "leastRequestedSizes": {},
  "frontier": [],
  "circuits": [],
  "warnings": [],
  "refusals": [],
  "obligations": null,
  "selectionNotFinished": [],
  "work": {
    "classes": 0,
    "nodes": 0,
    "steps": 0,
    "held": 0,
    "expressions": 0,
    "matrixEntries": 0,
    "passes": 0,
    "bits": 0,
    "labels": 0,
    "joinPairs": 0,
    "formulaSize": 0,
    "questionsAskedOfMath": 0,
    "questionsAnsweredFromMemory": 0
  },
  "trace": {
    "rules": {},
    "explorationRules": {}
  }
}
)json");
}

Report sample() {
  Report report;
  report.targets = {{{"n", "5"}, {"m", "2"}}, {{"n", "6"}, {"m", "2"}}};
  report.leastRequestedSizes = {{"m", "2"}, {"n", "5"}};
  ResultReport r;
  r.realization = "diagonal(D)";
  r.parts = {"diagonal", "·"};
  r.headline = std::string(kBothHeadlines);
  r.alpha = {.expression = "n + 1", .at = {"6", "7"}, .decimal = {"6.000000000", "7.000000000"}};
  r.t = {.expression = "4 * n", .at = {"20", "24"}, .decimal = {}};
  r.r = {.expression = "0", .at = {"0", "0"}, .decimal = {}};
  r.qubits = {.expression = "2 * n", .at = {"10", "12"}, .decimal = {}};
  r.gates = {.expression = "6 * n + 1", .at = {"31", "37"}, .decimal = {}};
  r.alphaCost = {.expression = "4 * n * (n + 1)", .at = {"120", "168"}, .decimal = {"120.0000000", "168.0000000"}};
  r.efficient = true;
  r.countsAre = {std::string(kCountsExact), std::string(kCountsUpperBounds)};
  r.alphaPolylog = "no";
  r.alphaPolylogCause = "the realization";
  r.blockers = {
      {.piece = "[| 1 | i, j : Range n |]", .fallback = "entry loader", .tPlusRUpperBound = "n^2", .route = ""}};
  // each size's certificate its own: at n = 5 a bound with another below it and the verdicts' evidence; none at n = 6
  CertificateReport five;
  five.lo = {.expression = "n + 1",
             .rule = "its entry at the first row and the first column",
             .validFrom = {{"n", "3"}},
             .at = "6",
             .decimal = "6.000000000",
             .ball = "[6, 6]",
             .also = {{.rule = "the Rayleigh quotient of the uniform vector", .decimal = "5.500000000"}}};
  five.hi = {.expression = "n + 1", .rule = "a result's α", .at = "6", .decimal = "6.000000000", .ball = "[6, 6]"};
  five.ratioLow = "1.000000000";
  five.ratioHigh = "1.000000000";
  five.verdicts = {.tight = "yes",
                   .constant = "1",
                   .tightFrom = {{"n", "3"}},
                   .bounded = "no",
                   .witness = "its entry at the first row and the first column"};
  CertificateReport six;
  six.verdicts.tried = {"its entry", "Ritz"};
  r.certificates = {five, six};
  report.frontier = {r};
  report.circuits = {{.target = 0,
                      .headline = std::string(kBothHeadlines),
                      .file = "n=5,m=2.qasm",
                      .unitaryFile = "n=5,m=2.unitary.qasm",
                      .t = 20,
                      .r = 0,
                      .qubits = 10,
                      .gates = 31,
                      .depth = 24,
                      .afterPasses = {.t = 16, .r = 0, .qubits = 11, .gates = 29, .depth = 22},
                      .unitaryT = 20,
                      .refusal = std::nullopt,
                      .columns = {"data[0]", "data[1]"},
                      .rows = {"data[0]", "data[1]"},
                      .columnShape = {"3"},
                      .rowShape = {"3"},
                      .postselected = {"a0[0]"},
                      .angles = {{.line = 8, .gate = "ry", .exact = "2 * arccos(#1)", .written = "1.9106332362490186"}},
                      .expressions = {{"#1", "1/3 * sqrt(3)"}},
                      .errorBounds = CircuitErrorBounds{.normalized = {.printed = "2e-17", .doubles = "4.2e-17"},
                                                        .scaled = {.printed = "1.2e-16", .doubles = "2.5e-16"}}},
                     {.target = 1,
                      .headline = std::string(kBothHeadlines),
                      .file = "n=6,m=2.qasm",
                      .t = 0,
                      .r = 0,
                      .qubits = 0,
                      .gates = 0,
                      .refusal = "the lowering budget [out of a resource: gates: used 9, allowed 8]"}};
  report.warnings = {{.code = "fallback", .message = "a \"quoted\" piece\nand a second line\t\\"}};
  report.refusals = {"[out of a resource: value_size: used 9, allowed 8]"};
  report.obligations = R"({"guards": [], "obligations": []})";
  report.explorationStopped = ExplorationStop{.limit = "exploration_nodes"};
  report.explorationNotFinished = {
      {.attempt = "side cut", .reason = "attempt_steps", .advice = "Raise attempt_steps to at least 100."}};
  report.selectionNotFinished = {
      {.attempt = "dense", .reason = "compilation_steps", .advice = "Raise compilation_steps to at least 100."}};
  report.sizeHints = {"A construction applies at even n."};
  // the rules in key order, the exploration rules in the order they ran (merging after windows, not alphabetically)
  report.trace.rules = {{"entry sum", 2}, {"constant extraction", 1}};
  report.trace.explorationRules = {{"windows", 0}, {"merging", 3}};
  return report;
}

// Lowering refused the headline's own result at a size and wrote the next on its ladder: the circuit names each
// result refused with its reason, and the result written with its α, as a decimal and exactly.
TEST(ReportJson, ACircuitWrittenInsteadNamesTheRefusedResultsAndTheOneWritten) {
  Report report = sample();
  report.circuits[0].notWritten = {{.realization = "stars(2)", .reason = "more than 2^20 gates"}};
  report.circuits[0].writtenInstead =
      WrittenInstead{.realization = "diagonal(D)", .alpha = "1.414213562", .alphaExact = "sqrt(2)"};
  const std::string json = toJson(report);
  EXPECT_NE(json.find(R"json(      "refusal": null,
      "notWritten": [
        {
          "realization": "stars(2)",
          "reason": "more than 2^20 gates"
        }
      ],
      "writtenInstead": {
        "realization": "diagonal(D)",
        "alpha": "1.414213562",
        "alphaExact": "sqrt(2)"
      },
)json"),
            std::string::npos)
      << json;
}

TEST(ReportJson, AFullReportIsHeldToItsGolden) {
  EXPECT_EQ(toJson(sample()), R"json({
  "targets": [
    {
      "m": "2",
      "n": "5"
    },
    {
      "m": "2",
      "n": "6"
    }
  ],
  "leastRequestedSizes": {
    "m": "2",
    "n": "5"
  },
  "frontier": [
    {
      "realization": "diagonal(D)",
      "parts": [
        "diagonal",
        "·"
      ],
      "headline": "both",
      "alpha": {
        "expression": "n + 1",
        "at": [
          "6",
          "7"
        ],
        "decimal": [
          "6.000000000",
          "7.000000000"
        ]
      },
      "alphaFoundByLowering": false,
      "t": {
        "expression": "4 * n",
        "at": [
          "20",
          "24"
        ],
        "decimal": []
      },
      "r": {
        "expression": "0",
        "at": [
          "0",
          "0"
        ],
        "decimal": []
      },
      "qubits": {
        "expression": "2 * n",
        "at": [
          "10",
          "12"
        ],
        "decimal": []
      },
      "gates": {
        "expression": "6 * n + 1",
        "at": [
          "31",
          "37"
        ],
        "decimal": []
      },
      "alphaCost": {
        "expression": "4 * n * (n + 1)",
        "at": [
          "120",
          "168"
        ],
        "decimal": [
          "120.0000000",
          "168.0000000"
        ]
      },
      "efficient": true,
      "countsAre": [
        "exact",
        "upper bounds"
      ],
      "blockers": [
        {
          "piece": "[| 1 | i, j : Range n |]",
          "fallback": "entry loader",
          "tPlusRUpperBound": "n^2",
          "route": ""
        }
      ],
      "alphaPolylog": {
        "verdict": "no",
        "cause": "the realization"
      },
      "lo": {
        "expression": [
          "n + 1",
          "unknown"
        ],
        "rule": [
          "its entry at the first row and the first column",
          null
        ],
        "validFrom": [
          {
            "n": "3"
          },
          {}
        ],
        "at": [
          "6",
          "unknown"
        ],
        "decimal": [
          "6.000000000",
          "unknown"
        ],
        "ball": [
          "[6, 6]",
          "unknown"
        ],
        "also": [
          [
            {
              "rule": "the Rayleigh quotient of the uniform vector",
              "decimal": "5.500000000"
            }
          ],
          []
        ]
      },
      "hi": {
        "expression": [
          "n + 1",
          "unknown"
        ],
        "rule": [
          "a result's α",
          null
        ],
        "validFrom": [
          {},
          {}
        ],
        "at": [
          "6",
          "unknown"
        ],
        "decimal": [
          "6.000000000",
          "unknown"
        ],
        "ball": [
          "[6, 6]",
          "unknown"
        ],
        "also": [
          [],
          []
        ]
      },
      "ratio": {
        "low": [
          "1.000000000",
          "unknown"
        ],
        "high": [
          "1.000000000",
          "unknown"
        ]
      },
      "verdicts": {
        "tight": {
          "verdict": [
            "yes",
            "unknown"
          ],
          "constant": [
            "1",
            null
          ],
          "witness": [
            null,
            null
          ],
          "from": [
            {
              "n": "3"
            },
            {}
          ]
        },
        "bounded": {
          "verdict": [
            "no",
            "unknown"
          ],
          "witness": [
            "its entry at the first row and the first column",
            null
          ]
        },
        "tried": [
          [],
          [
            "its entry",
            "Ritz"
          ]
        ]
      }
    }
  ],
  "circuits": [
    {
      "target": 0,
      "headline": "both",
      "file": "n=5,m=2.qasm",
      "unitaryFile": "n=5,m=2.unitary.qasm",
      "t": 20,
      "r": 0,
      "qubits": 10,
      "gates": 31,
      "depth": 24,
      "afterPasses": {
        "t": 16,
        "r": 0,
        "qubits": 11,
        "gates": 29,
        "depth": 22
      },
      "unitaryT": 20,
      "refusal": null,
      "notWritten": [],
      "writtenInstead": null,
      "layout": {
        "columns": [
          "data[0]",
          "data[1]"
        ],
        "rows": [
          "data[0]",
          "data[1]"
        ],
        "columnShape": [
          "3"
        ],
        "rowShape": [
          "3"
        ],
        "postselectedColumns": [],
        "ancillas": {
          "start": "0",
          "postselectedOn": "0",
          "qubits": [
            "a0[0]"
          ]
        }
      },
      "angles": [
        {
          "line": 8,
          "gate": "ry",
          "exact": "2 * arccos(#1)",
          "written": "1.9106332362490186"
        }
      ],
      "expressions": [
        {
          "name": "#1",
          "exact": "1/3 * sqrt(3)"
        }
      ],
      "delta": {
        "printed": "1.2e-16",
        "doubles": "2.5e-16"
      },
      "normalizedError": {
        "printed": "2e-17",
        "doubles": "4.2e-17"
      }
    },
    {
      "target": 1,
      "headline": "both",
      "file": "n=6,m=2.qasm",
      "unitaryFile": null,
      "t": 0,
      "r": 0,
      "qubits": 0,
      "gates": 0,
      "depth": 0,
      "afterPasses": {
        "t": 0,
        "r": 0,
        "qubits": 0,
        "gates": 0,
        "depth": 0
      },
      "unitaryT": 0,
      "refusal": "the lowering budget [out of a resource: gates: used 9, allowed 8]",
      "notWritten": [],
      "writtenInstead": null,
      "layout": {
        "columns": [],
        "rows": [],
        "columnShape": [],
        "rowShape": [],
        "postselectedColumns": [],
        "ancillas": {
          "start": "0",
          "postselectedOn": "0",
          "qubits": []
        }
      },
      "angles": [],
      "expressions": [],
      "delta": null,
      "normalizedError": null
    }
  ],
  "warnings": [
    {
      "code": "fallback",
      "message": "a \"quoted\" piece\nand a second line\t\\"
    }
  ],
  "refusals": [
    "[out of a resource: value_size: used 9, allowed 8]"
  ],
  "obligations": {"guards": [], "obligations": []},
  "explorationStopped": {
    "limit": "exploration_nodes"
  },
  "sizeHints": [
    "A construction applies at even n."
  ],
  "explorationNotFinished": [
    {
      "attempt": "side cut",
      "reason": "attempt_steps",
      "advice": "Raise attempt_steps to at least 100."
    }
  ],
  "selectionNotFinished": [
    {
      "attempt": "dense",
      "reason": "compilation_steps",
      "advice": "Raise compilation_steps to at least 100."
    }
  ],
  "work": {
    "classes": 0,
    "nodes": 0,
    "steps": 0,
    "held": 0,
    "expressions": 0,
    "matrixEntries": 0,
    "passes": 0,
    "bits": 0,
    "labels": 0,
    "joinPairs": 0,
    "formulaSize": 0,
    "questionsAskedOfMath": 0,
    "questionsAnsweredFromMemory": 0
  },
  "trace": {
    "rules": {
      "constant extraction": 1,
      "entry sum": 2
    },
    "explorationRules": {
      "windows": 0,
      "merging": 3
    }
  }
}
)json");
}

TEST(ReportJson, ControlCharactersAreEscapedAndOtherTextPassesThrough) {
  Report report;
  const std::string text = std::string("a\x01") + "b\x1f" + "c \xce\xb1 \x7f"; // a NUL would end a literal early
  report.refusals = {text};
  EXPECT_NE(toJson(report).find("\"a\\u0001b\\u001fc \xce\xb1 \x7f\""), std::string::npos) << toJson(report);
}

TEST(ReportJson, TheSameReportGivesTheSameBytes) { EXPECT_EQ(toJson(sample()), toJson(sample())); }

// A cost model other than t+r: its block after the targets, each result's after alphaCost
// (a count it does not have null), each circuit's after afterPasses; the default's report has none of them.
TEST(ReportJson, ACostModelsEntriesAreHeldToTheirGoldens) {
  Report report = sample();
  report.costModel = CostModelReport{.name = "clifford+t@1/8",
                                     .epsilon = "1/8",
                                     .measure = "T + C + 19·R",
                                     .headline = "least α·(T + C + 19·R)",
                                     .rotationT = "9",
                                     .rotationCliffords = "10"};
  report.frontier[0].model =
      ModelCostReport{.cost = {.expression = "4 * n + 6", .at = {"26", "30"}, .decimal = {}},
                      .synthesisT = {.expression = "0", .at = {"0", "0"}, .decimal = {}},
                      .cliffords = CostReport{.expression = "6", .at = {"6", "6"}, .decimal = {}},
                      .synthesisCliffords = std::nullopt};
  report.circuits[0].model = CircuitModelReport{.built = {.cliffords = 6, .cost = "26"},
                                                .afterPasses = {.cliffords = std::nullopt, .cost = "16"}};
  const std::string json = toJson(report);
  EXPECT_NE(json.find(R"json(  },
  "costModel": {
    "name": "clifford+t@1/8",
    "epsilon": "1/8",
    "measure": "T + C + 19·R",
    "headline": "least α·(T + C + 19·R)",
    "rotationT": "9",
    "rotationCliffords": "10"
  },
  "frontier": [)json"),
            std::string::npos)
      << json;
  EXPECT_NE(json.find(R"json(      "model": {
        "cost": {
          "expression": "4 * n + 6",
          "at": [
            "26",
            "30"
          ],
          "decimal": []
        },
        "synthesisT": {
          "expression": "0",
          "at": [
            "0",
            "0"
          ],
          "decimal": []
        },
        "cliffords": {
          "expression": "6",
          "at": [
            "6",
            "6"
          ],
          "decimal": []
        },
        "synthesisCliffords": null
      },
      "efficient": true,)json"),
            std::string::npos)
      << json;
  EXPECT_NE(json.find(R"json(      "model": {
        "built": {
          "cliffords": 6,
          "cost": "26"
        },
        "afterPasses": {
          "cliffords": null,
          "cost": "16"
        }
      },
      "unitaryT": 20,)json"),
            std::string::npos)
      << json;
  EXPECT_EQ(toJson(sample()).find("model"), std::string::npos); // and "costModel"
}

TEST(ReportJson, AMapIsWrittenInKeyOrderWhateverTheInsertionOrder) {
  Report a;
  Report b;
  a.targets = {{{"b", "1"}, {"a", "2"}, {"c", "3"}}};
  b.targets = {{{"c", "3"}, {"a", "2"}, {"b", "1"}}};
  EXPECT_EQ(toJson(a), toJson(b));
  EXPECT_LT(toJson(a).find("\"a\""), toJson(a).find("\"b\""));
}

} // namespace
} // namespace marble::compiler
