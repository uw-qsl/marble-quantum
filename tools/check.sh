#!/usr/bin/env bash
# tools/check.sh: every check. The names and the format first, then every build tree, then
# the tests, clang-tidy, the leak checks, the fuzz smoke runs and the fault injection as one pool of parallel jobs
# (tools/jobs.py, the longest first, each job's output to its log under build/check). A failing job fails the check
# once every job has ended, with the end of each failing job's log. Then a summary: counts, and each step's and job's
# time. An interrupted pool reports an incomplete check. Setup first: tools/setup.sh. The long fuzz run is tools/fuzz.sh --long.
#
# tools/check.sh --quick: the edit loop's subset: the names, the rule declarations, the format, the dev build,
# its C++ unit tests and lit tests, and pytest. Not a gate: every commit passes the full check.
# tools/check.sh --no-tidy: the full check without clang-tidy, for the pushes between merge batches (each commit's
# touched files tidied before it); a merge batch's check and a release's are full.
# A job runs one process (lit with MARBLE_LIT_WORKERS, 2, the fuzz targets one after another), so that the pool's width
# (MARBLE_JOBS) is the machine's load.
# tools/check.sh --quick --shard=K/N: one of N machines' share of the quick check, as the pull-request workflow runs it
# (.github/workflows/pull-request.yml): every shard builds; the names, the rule declarations and the format are shard
# 0's; the pool's jobs are dealt out (shard_of_pool), so the N shards run each job once between them.
# MARBLE_LONG=1 tools/check.sh: the safety net's long mode, which the gate sets: every corpus program in
# tests/test_frontier_soundness.py, test_sizes_alone_and_together.py and test_growth_orders.py (their pytest jobs read
# it from the environment), and the hang probe of tools/int64_limits.py in the sanitizer's job.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"
source tools/lib.sh

quick=false
tidy=true
shard=""  # K/N: this run's share of the pool, or the whole pool
usage() { echo "usage: tools/check.sh [--quick] [--no-tidy] [--shard=K/N, 0 <= K < N]" >&2; exit 2; }
for arg in "$@"; do
  case "$arg" in
    --quick) quick=true ;;
    --no-tidy) tidy=false ;; # an intermediate check: the touched files tidied before the commit
    --shard=*) shard=${arg#--shard=} ;;
    *) usage ;;
  esac
done
if [[ -n "$shard" ]]; then
  [[ "$shard" =~ ^([0-9]+)/([1-9][0-9]*)$ ]] || usage
  shard_index=$((10#${BASH_REMATCH[1]}))
  shard_count=$((10#${BASH_REMATCH[2]}))
  ((shard_index < shard_count)) || usage
fi
full() { ! $quick; }
# first_shard: this run does the steps that run once (the whole check, or shard 0 of a sharded one)
first_shard() { [[ -z "$shard" ]] || ((shard_index == 0)); }
# shard_of_pool <jobs file> <k> <n>: the k-th shard's share of the pool, every n-th job from the k-th in the order the
# jobs were added; the cross-language pytest shards are added one after another, so each shard gets as many of them.
shard_of_pool() {
  awk -v k="$2" -v n="$3" '(NR - 1) % n == k' "$1" >"$1.shard"
  mv "$1.shard" "$1"
}

start=$SECONDS
logs="build/check"
mkdir -p "$logs"
rm -f "$logs"/*.log
summary=()
record() { summary+=("$1"); }
# Each step's time, for the summary: a step ends where the next begins.
timings=()
step_name=""
step_start=$SECONDS
step() {
  [[ -n "$step_name" ]] && timings+=("$step_name: $((SECONDS - step_start)) s")
  step_name="$*"
  step_start=$SECONDS
  echo "== $*"
}

# 0. The names check: no retired name in code, tests, messages or our documents.
if first_shard; then
  step "names"
  .venv/bin/python tools/check_names.py >"$logs/names.log" 2>&1 || fail "names" "$logs/names.log"
  record "names: no retired name"

  step "rule declarations"
  .venv/bin/python tools/check_rule_declarations.py proofs >"$logs/rule-declarations.log" 2>&1 ||
    fail "rule declarations" "$logs/rule-declarations.log"
  record "rule declarations: $(tail -n 1 "$logs/rule-declarations.log")"

  # 0b. The format: every C++ file of ours as .clang-format writes it (nine once were not).
  step "format"
  git ls-files -z -- 'math/*.cpp' 'math/*.h' 'compiler/*.cpp' 'compiler/*.h' 'bindings/*.cpp' 'bindings/*.h' |
    xargs -0 "$LLVM/bin/clang-format" --dry-run --Werror >"$logs/format.log" 2>&1 || fail "format" "$logs/format.log"
  record "format: $(git ls-files -- 'math/*.cpp' 'math/*.h' 'compiler/*.cpp' 'compiler/*.h' 'bindings/*.cpp' \
    'bindings/*.h' | wc -l | tr -d ' ') files as .clang-format writes them"
fi

# 1. Every check build, each with every core: dev, and in the full check asan, fuzz and faults (fault_check.sh
#    builds it and adds its runs to the pool). The editable install imports the release build from setup.sh.
jobs="$logs/jobs.tsv"
: >"$jobs"
# job <name> <log> <command>: a line of the pool's file.
job() { printf '%s\t%s\t%s\n' "$1" "$logs/$2" "$3" >>"$jobs"; }
tested=(dev)  # the trees whose C++ unit tests and lit tests run
full && tested+=(asan)
presets=(release "${tested[@]}")
full && presets+=(fuzz)
for preset in "${presets[@]}"; do
  step "build ($preset)"
  configure "$preset"
  cmake --build --preset "$preset" >"$logs/build-$preset.log" 2>&1 || fail "build ($preset)" "$logs/build-$preset.log"
done
if full; then
  job "fuzz smoke runs" fuzz.log "MARBLE_FUZZ_SERIAL=1 tools/fuzz.sh --smoke"
  step "build (faults)"
  tools/fault_check.sh --jobs "$jobs"
fi
record "build: ${presets[*]}$(full && echo ' faults'), warnings as errors"
step "pip install -e ."
.venv/bin/python -m pip install --quiet --no-build-isolation -e . >"$logs/pip.log" 2>&1 || fail "pip install -e ." "$logs/pip.log"
# The tests import this checkout's front end: a .venv shared with another checkout's editable install would test that
# one. Use the interpreter by its full path: reached through `..`, Ubuntu's Python 3.14.10 warns at start, and
# a line of this log that is not a path fails it.
(cd frontend && "$root/.venv/bin/python" -c 'import marble_quantum; print(marble_quantum.__file__)') \
  >"$logs/imports.log" 2>&1 || fail "import marble_quantum" "$logs/imports.log"
grep -qv "^$root/" "$logs/imports.log" && fail "the editable install is not this checkout's" "$logs/imports.log"

# 2. The pool. The C++ unit tests and the cross-language pytest tests in shards (GTEST_SHARD_INDEX, MARBLE_SHARD with
#    tools/pytest_shard.py), each shard its own process.
gtest_shards() { # <preset> <shards> <the compile tests' shards>
  local k
  for ((k = 0; k < $2; k++)); do
    job "C++ unit tests ($1) $k" "gtest-$1-$k.log" \
      "GTEST_TOTAL_SHARDS=$2 GTEST_SHARD_INDEX=$k build/$1/math/tests/marble_math_tests --gtest_brief=1"
  done
  job "C++ unit tests ($1) traversal allocation" "gtest-$1-traversal.log" \
    "build/$1/math/tests/marble_traversal_tests --gtest_brief=1"
  # the compiler's own C++ tests (the termination order's ordinals): a binary of their own, in the same sum
  job "C++ unit tests ($1) compiler" "gtest-$1-compiler.log" "build/$1/compiler/unittests/marble_compiler_tests --gtest_brief=1"
  # the circuits: written, counted and simulated
  job "C++ unit tests ($1) circuit" "gtest-$1-circuit.log" "build/$1/compiler/unittests/marble_circuit_tests --gtest_brief=1"
  # compiler::compile (the entry point): the target sizes, the names, the refusals
  job "C++ unit tests ($1) entry" "gtest-$1-entry.log" "build/$1/compiler/unittests/marble_entry_tests --gtest_brief=1"
  # the generated rule suite's context cost, the part of the tutorial binary the build's run leaves out
  # (compiler/unittests/CMakeLists.txt, MARBLE_CONTEXT_COST_TESTS: the same filter)
  job "C++ unit tests ($1) context cost" "gtest-$1-context-cost.log" \
    "build/$1/compiler/unittests/marble_tutorial_tests --gtest_brief=1 --gtest_filter='Registered/RuleProperties.ContextCost/*'"
  # the pipeline: programs compiled and their circuits simulated against their matrices; the policy. The
  # longest binary, in shards of its own to share work across pool workers. In an order shuffled by a seed of this
  # run, which each log's first line names (rerun with --gtest_random_seed=SEED): a test whose verdict depends on the
  # tests run before it (state shared between tests) fails here, not only in some filter's order.
  local seed=$((RANDOM % 99999 + 1))
  for ((k = 0; k < $3; k++)); do
    job "C++ unit tests ($1) compile $k" "gtest-$1-compile-$k.log" \
      "echo 'gtest seed $seed'; GTEST_TOTAL_SHARDS=$3 GTEST_SHARD_INDEX=$k build/$1/compiler/unittests/marble_compile_tests --gtest_brief=1 --gtest_shuffle --gtest_random_seed=$seed"
  done
}
# Each cross-language shard has its own Python process and test collection. Shards let the pool balance the work
# across its workers (MARBLE_JOBS).
cross_shards=8
# sharded: a multiple of the shards, so that each gets as many cross-language shards
[[ -n "$shard" ]] && cross_shards=$(((cross_shards + shard_count - 1) / shard_count * shard_count))
# leaks_of <command...>: the command under Apple's leaks on the dev build (no sanitizer: a check of LeakSanitizer's,
# independent of it), which must find none; a C++ unit test's run must pass too.
leaks_of() {
  local out
  out=$(leaks --atExit -- "$@" 2>&1) || true
  printf '%s\n' "$out"
  grep -q ' 0 leaks for 0 total leaked bytes' <<<"$out" && ! grep -q '\[  FAILED  \]' <<<"$out"
}
# leaks_lit: marble-opt on each lit input with its first RUN line's options, under leaks (lit checks the outputs).
leaks_lit() {
  local input options scratch=build/check/leaks-lit # lit's %t, so an option's output file lands there, not in the root
  mkdir -p "$scratch"
  for input in compiler/test/*.mlir; do
    options=$(sed -n 's/.*RUN: marble-opt %s\([^|]*\).*/\1/p' "$input" | head -1 | sed 's/2>&1//; s/ > .*//')
    options=${options//%t/$scratch/t}
    eval "leaks_of build/dev/compiler/marble-opt \"\$input\" $options" || return 1
  done
}
# asan_selftest: ASan must report the deliberate use after erase.
asan_selftest() {
  if echo 'marble.smoke 1' | build/asan/compiler/marble-opt --marble-test-asan-use-after-erase; then
    echo "marble-opt exited 0, so ASan did not fire"
    return 1
  fi
}
export -f leaks_of leaks_lit
if full; then
  gtest_shards asan 6 9
  if command -v leaks >/dev/null; then
    # Death tests run in dev and asan. Apple's leaks --atExit can wait on their forked children, so its runs
    # exclude both forms of Google's death-test suite name.
    for ((k = 0; k < 3; k++)); do
      job "leaks (C++ unit tests) $k" "leaks-gtest-$k.log" \
        "GTEST_TOTAL_SHARDS=3 GTEST_SHARD_INDEX=$k leaks_of build/dev/math/tests/marble_math_tests --gtest_brief=1 --gtest_filter=-*DeathTest.*:*DeathTest/*"
    done
    job "leaks (compiler unit tests)" leaks-compiler-gtest.log \
      "leaks_of build/dev/compiler/unittests/marble_compiler_tests --gtest_brief=1 --gtest_filter=-*DeathTest.*:*DeathTest/*"
    job "leaks (circuit unit tests)" leaks-circuit-gtest.log \
      "leaks_of build/dev/compiler/unittests/marble_circuit_tests --gtest_brief=1 --gtest_filter=-*DeathTest.*:*DeathTest/*"
    job "leaks (entry unit tests)" leaks-entry-gtest.log \
      "leaks_of build/dev/compiler/unittests/marble_entry_tests --gtest_brief=1 --gtest_filter=-*DeathTest.*:*DeathTest/*"
    for ((k = 0; k < 6; k++)); do
      job "leaks (compile unit tests) $k" "leaks-compile-gtest-$k.log" \
        "MARBLE_NO_RECOUNT=1 GTEST_TOTAL_SHARDS=6 GTEST_SHARD_INDEX=$k leaks_of build/dev/compiler/unittests/marble_compile_tests --gtest_brief=1 --gtest_filter=-*DeathTest.*:*DeathTest/*"
    done
    job "leaks (marble-opt)" leaks-lit.log leaks_lit
  fi
fi
# the shards balanced by the last check's times (tools/pytest_shard.py); the 2^100 sweep's programs (marker sweep, about
# 100 CPU-minutes) are tools/sweep_2e100.py's, run at the close
for ((k = 0; k < cross_shards; k++)); do
  job "pytest (cross-language) $k" "pytest-tests-$k.log" \
    "MARBLE_SHARD=$k/$cross_shards MARBLE_DURATIONS=$durations MARBLE_DURATIONS_OUT=$logs/durations-$k.json PYTHONPATH=tools .venv/bin/python -m pytest -q -p no:cacheprovider -p pytest_shard -m 'not sweep' tests"
done
# Each clang-tidy shard runs one process. A change to a shared header can re-check every unit, so divide the units
# across pool workers.
tidy_shards=16
if full && $tidy; then
  for ((k = 0; k < tidy_shards; k++)); do
    job "clang-tidy $k" "clang-tidy-$k.log" \
      ".venv/bin/python tools/tidy.py --jobs 1 --shard $k/$tidy_shards $LLVM/bin/clang-tidy build/dev"
  done
fi
gtest_shards dev 3 2
for preset in "${tested[@]}"; do
  job "lit ($preset)" "lit-$preset.log" \
    ".venv/bin/lit -sv --workers=${MARBLE_LIT_WORKERS:-2} build/$preset/compiler/test"
done
job "pytest (front end)" pytest-frontend.log "cd frontend && $root/.venv/bin/python -m pytest -q -p no:cacheprovider"
if full; then
  export -f asan_selftest
  job "ASan self-test" asan-selftest.log asan_selftest
  # the programs at and past the limits of a 64-bit integer (tests/int64_limits) by the asan tree's marblec: the
  # undefined operations tests/ledger/int64_limits.tsv expects, and no other report; its hang probe with MARBLE_LONG=1
  job "int64 limits (asan)" int64-limits.log \
    ".venv/bin/python tools/int64_limits.py build/asan --out build/check/int64-limits"
fi
# Keep the pytest shards' times for the next check's shard balance and fault test order. Save any usable fragments
# before reporting the pool's verdict. If no shard wrote a usable fragment, keep the last record.
keep_durations() {
  local shards=("$logs"/durations-*.json)
  [[ -e "${shards[0]}" ]] || return 0
  .venv/bin/python - "$durations" "${shards[@]}" <<'EOF'
import json
import sys

times = {}
for shard in sys.argv[2:]:
    try:
        with open(shard, encoding='utf-8') as f:
            times.update(json.load(f))
    except ValueError:
        pass  # cut off as it was written: its tests keep no time and count the median (tools/pytest_shard.py)
if times:
    with open(sys.argv[1], 'w', encoding='utf-8') as f:
        json.dump(times, f, indent=0, sort_keys=True)
EOF
}

[[ -n "$shard" ]] && shard_of_pool "$jobs" "$shard_index" "$shard_count"
step "the pool: $(wc -l <"$jobs" | tr -d ' ') jobs$([[ -n "$shard" ]] && echo ", shard $shard")"
pool_status=0
: >"$logs/pool.log"
run_pool --times build/job-times.json --log "$logs/pool.log" "$jobs" || pool_status=$?
keep_durations
[[ "$pool_status" -ne "$pool_incomplete" ]] || incomplete "check interrupted (see $logs/pool.log)"
if [[ "$pool_status" -ne 0 ]]; then
  while IFS= read -r log; do
    echo "---- last lines of $log" >&2
    tail -30 "$log" >&2
  done < <(sed -n 's/^FAILED .*: //p' "$logs/pool.log")
  fail "$(grep -c '^FAILED' "$logs/pool.log") jobs (above)"
fi

# 3. The summary, from the logs.
step "summary"
sum_of() { sed -n "s/$1/\\1/p" "${@:2}" | awk '{ s += $1 } END { print s + 0 }'; }
for log in "$logs"/pytest-*.log; do no_nanobind_leaks "$log"; done
if [[ -n "$shard" ]]; then
  # a shard has some of the logs the counts below sum: the jobs it ran
  record "shard $shard: $(wc -l <"$jobs" | tr -d ' ') jobs of the pool, all passed: $(cut -f1 "$jobs" | paste -sd, - | sed 's/,/, /g')"
else
  for preset in "${tested[@]}"; do
    record "C++ unit tests ($preset): $(sum_of '.*\[  PASSED  \] \([0-9]*\) test.*' "$logs"/gtest-"$preset"-*.log) passed"
    record "lit ($preset): $(sum_of '.*Passed *: *\([0-9]*\).*' "$logs/lit-$preset.log") passed"
  done
  record "pytest (front end): $(passed_count "$logs/pytest-frontend.log") passed"
  cross=0
  for log in "$logs"/pytest-tests-*.log; do cross=$((cross + $(passed_count "$log"))); done
  record "pytest (cross-language): $cross passed in $cross_shards shards, $(examples_line "$logs/pytest-tests-0.log")"
fi
if full; then
  if $tidy; then
    record "clang-tidy: $(sum_of 'clang-tidy: \([0-9]*\) files.*' "$logs"/clang-tidy-*.log) files in $tidy_shards shards, $(sum_of '.*, \([0-9]*\) checked.*' "$logs"/clang-tidy-*.log) checked, no finding"
  else
    record "clang-tidy: not run (--no-tidy)"
  fi
  [[ -f "$logs/leaks-lit.log" ]] &&
    record "leaks: none in the C++ tests and in marble-opt on the $(ls compiler/test/*.mlir | wc -l | tr -d ' ') lit inputs"
  while IFS= read -r line; do record "$line"; done < <(grep '^fuzz ' "$logs/fuzz.log")
  tools/fault_check.sh --report >"$logs/faults.log" 2>&1 || fail "fault injection" "$logs/faults.log"
  record "$(grep '^faults:' "$logs/faults.log")"
  grep -q 'ERROR: AddressSanitizer: heap-use-after-free' "$logs/asan-selftest.log" ||
    fail "ASan self-test: no heap-use-after-free report" "$logs/asan-selftest.log"
  record "ASan self-test: heap-use-after-free reported"
  record "$(grep '^int64 limits:' "$logs/int64-limits.log")"
fi

step "done"
echo
echo "check.sh$($quick && echo ' --quick')$([[ -n "$shard" ]] && echo " --shard=$shard"): all checks passed in $((SECONDS - start)) s$($quick &&
  echo ' (not a gate: commit after the full check)')"
printf '  %s\n' ${summary[@]+"${summary[@]}"} "${timings[@]}"
sed 's/^ok /  job /' "$logs/pool.log"
