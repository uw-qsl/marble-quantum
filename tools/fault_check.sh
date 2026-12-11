#!/usr/bin/env bash
# tools/fault_check.sh [--all]: builds the `faults` preset, runs the
# suite with no fault (it must pass) and once per fault with MARBLE_MATH_FAULT=<name> (some test must fail), all the runs
# in parallel (tools/jobs.py), and prints which tests caught each fault; the compiler's faults likewise, with
# MARBLE_COMPILER_FAULT=<name> (compiler/include/marble/Transforms/Faults.def). A fault's run stops at the first suite that
# catches it, the cheapest first (lit, the C++ unit tests, pytest), each stopping at its first failure; --all runs every
# suite to its end and names every test that fails, for a report's table. The faults are the X-macro list
# math/include/marble/math/Faults.def.
#
# The suite is every test that exercises the native code: the C++ unit tests, the lit tests, and the cross-language
# pytest tests against the faults tree's extension. The front end's own tests are left out: their faults are
# its own switches (frontend/tools/fault_check.py); its sizes call marble_math since the front end left sympy, so its
# tests could join this suite, which is the maintainers' choice.
#
# check.sh runs these in its own pool: `--jobs FILE` builds and appends the runs to FILE, and `--report` reads their
# logs afterwards. `--one FAULT` is one fault's run, a job of the pool.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"
source tools/lib.sh

logs="build/check/faults"
mode=run
all=false
fault=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --all) all=true ;;
    --jobs) mode=jobs; jobs="$2"; shift ;;
    --report) mode=report ;;
    --one) mode=one; fault="$2"; shift ;;
    *) echo "usage: tools/fault_check.sh [--all] [--jobs FILE | --report | --one FAULT]" >&2; exit 2 ;;
  esac
  shift
done

faults=()          # marble_math's, then the compiler's
compiler_faults=() # the compiler's, which MARBLE_COMPILER_FAULT turns on
names() { sed -n 's/^MARBLE_FAULT_POINT([a-z_]*, *"\([a-z-]*\)".*/\1/p' "$1"; }
while IFS= read -r name; do faults+=("$name"); done < <(names math/include/marble/math/Faults.def)
while IFS= read -r name; do faults+=("$name") compiler_faults+=("$name"); done \
  < <(names compiler/include/marble/Transforms/Faults.def)
# The variable that turns on `$1`: the compiler's own, or marble_math's.
switch() { [[ " ${compiler_faults[*]} " == *" $1 "* ]] && echo MARBLE_COMPILER_FAULT || echo MARBLE_MATH_FAULT; }
native() { ls build/faults/bindings/_native*.so; }
gtest=build/faults/math/tests/marble_math_tests
# The compiler's own C++ unit tests (the pipeline end to end: programs compiled and their circuits simulated, the work
# counts, the circuit library): whole, each a few seconds, run before marble_math's.
compiler_gtests=(build/faults/compiler/unittests/marble_{compiler,circuit,entry,compile}_tests)
# The pytest tests reach the faults tree both ways: its extension in process, and its marble-opt as a subprocess (they
# ran the dev tree's marble-opt, without fault points, until the compiler's faults showed it).
opt=build/faults/compiler/marble-opt
# Not the sweeps of normalization's rule orders (the `strategies` marker) nor the corpus compiled and simulated (`corpus`):
# they check the orders and the constructions, not the fault points, and take the most time (the corpus's simulations
# 200 s a program in this build); check.sh's pytest runs them.
pytest_tests() {
  MARBLE_NATIVE="$(native)" MARBLE_OPT="$root/$opt" .venv/bin/python -m pytest -q -rf -p no:cacheprovider \
    -m 'not strategies and not corpus' "$@" tests
}

# ran <log> <pattern> <suite>: a suite that did not run at all is a failure of the harness, not a caught fault.
ran() { grep -q "$2" "$1" || { echo "harness: $3 did not run (see $1)"; exit 2; }; }

# without_fault COMMAND...: the command with no fault on.
without_fault() { env MARBLE_MATH_FAULT= MARBLE_COMPILER_FAULT= "$@"; }
# confirmed CAUGHT ALSO: the lines of CAUGHT that are not lines of ALSO, the tests that fail with no fault too. A test
# that fails without the fault says nothing about it: only a test that passes without it and fails with it is a catch.
confirmed() {
  local line
  while IFS= read -r line; do
    [[ -z "$line" ]] && continue
    if grep -qxF -- "$line" <<<"$2"; then
      echo "fault $fault: \`$line\` fails with no fault too: not a catch" >&2
    else
      printf '%s\n' "$line"
    fi
  done <<<"$1"
}

# fires: whether the fault changes anything on its base programs (tools/fault_fires.py), asked once: 0 it does, 1 it
# changes nothing, 3 the ledger names no base program for it.
fires=""
ask_fires() {
  [[ -n "$fires" ]] && return 0
  fires=0
  without_fault env MARBLE_NATIVE="$root/$(native)" PYTHONPATH=tests:tools .venv/bin/python tools/fault_fires.py "$fault" \
    >"$logs/$fault-fires.log" 2>&1 || fires=$?
  case "$fires" in
    0 | 1 | 3) ;;
    *) echo "harness: tools/fault_fires.py failed (see $logs/$fault-fires.log)"; exit 2 ;;
  esac
}

# One fault's run: the suites, cheapest first, until one fails; its failing tests, each confirmed to pass with no
# fault, go to <fault>.caught. The suite that caught it last time runs first (from its .caught file), so a fault only
# pytest catches can go straight there. The whole Python suite takes hours where nothing in it fails, so before it
# runs the fault must change something on its base programs: a fault that neither lit nor the unit tests catch and
# that changes nothing there has a site the code no longer reaches, and is told so in seconds. (Lit and the unit
# tests reach faults the base programs do not, so they are not asked this.)
one() {
  local out="$logs/$fault" caught="" new also line stop_lit="--max-failures=1" stop_gtest="--gtest_fail_fast" stop_pytest="-x"
  $all && stop_lit="" stop_gtest="" stop_pytest=""
  local order=(lit gtest pytest)
  if ! $all && [[ -s "$out.caught" ]]; then
    case "$(head -1 "$out.caught")" in
      pytest*)
        ask_fires
        [[ "$fires" -eq 1 ]] || order=(pytest lit gtest) # a fault with no effect there has lit and the unit tests first
        ;;
      gtest*) order=(gtest lit pytest) ;;
    esac
  fi
  export MARBLE_MATH_FAULT= MARBLE_COMPILER_FAULT= MARBLE_LIT_EXEC_ROOT="$root/$out-lit"
  export "$(switch "$fault")=$fault"
  for suite in "${order[@]}"; do
    if ! $all && [[ -n "${caught//$'\n'/}" ]]; then
      break
    fi
    case "$suite" in
      lit)
        .venv/bin/lit -sv $stop_lit build/faults/compiler/test >"$out-lit.log" 2>&1 || true
        ran "$out-lit.log" 'Passed\|Failed' lit
        new=$(sed -En 's/^FAIL: MARBLE :: (.*) \(.*/lit \1/p' "$out-lit.log" | sort -u)
        if [[ -n "$new" ]]; then
          without_fault env MARBLE_LIT_EXEC_ROOT="$root/$out-lit-clean" .venv/bin/lit -sv \
            --filter "$(sed -e 's/^lit //' -e 's/[][\.*^$()+?{}|]/\\&/g' <<<"$new" | paste -sd '|' -)" \
            build/faults/compiler/test >"$out-lit-clean.log" 2>&1 || true
          ran "$out-lit-clean.log" 'Passed\|Failed' "lit with no fault"
          also=$(sed -En 's/^FAIL: MARBLE :: (.*) \(.*/lit \1/p' "$out-lit-clean.log" | sort -u)
          caught+=$(confirmed "$new" "$also")$'\n'
        fi
        ;;
      gtest)
        for g in "${compiler_gtests[@]}" "$gtest"; do
          if $all || [[ -z "${caught//$'\n'/}" ]]; then
            "$g" --gtest_brief=1 $stop_gtest >"$out-gtest.log" 2>&1 || true
            ran "$out-gtest.log" 'PASSED\|FAILED' gtest
            new=$(grep -v '^\[  FAILED  \] [0-9]* test' "$out-gtest.log" |
              sed -n 's/^\[  FAILED  \] \([A-Za-z0-9_./]*\).*/gtest \1/p' | sort -u)
            if [[ -n "$new" ]]; then
              without_fault "$g" --gtest_brief=1 "--gtest_filter=$(sed 's/^gtest //' <<<"$new" | paste -sd ':' -)" \
                >"$out-gtest-clean.log" 2>&1 || true
              ran "$out-gtest-clean.log" 'PASSED\|FAILED' "gtest with no fault"
              also=$(grep -v '^\[  FAILED  \] [0-9]* test' "$out-gtest-clean.log" |
                sed -n 's/^\[  FAILED  \] \([A-Za-z0-9_./]*\).*/gtest \1/p' | sort -u)
              caught+=$(confirmed "$new" "$also")$'\n'
            fi
          fi
        done
        ;;
      pytest)
        ask_fires
        if [[ "$fires" -eq 1 && -z "${caught//$'\n'/}" ]]; then
          rm -f "$out.caught"
          echo "fault $fault: NO EFFECT on its base programs ($out-fires.log), and neither lit nor the unit tests" \
            "catch it: the code no longer reaches its site"
          exit 1
        fi
        MARBLE_FAST_FIRST=1 MARBLE_DURATIONS="$durations" PYTHONPATH=tools pytest_tests -p pytest_shard $stop_pytest \
          >"$out-pytest.log" 2>&1 || true # the quickest first: the first failure stops it
        ran "$out-pytest.log" 'passed\|failed' pytest
        new=$(sed -n 's/^FAILED \([^ ]*\).*/pytest \1/p' "$out-pytest.log" | sort -u)
        if [[ -n "$new" ]]; then
          local ids=()
          while IFS= read -r line; do ids+=("${line#pytest }"); done <<<"$new"
          without_fault env MARBLE_NATIVE="$(native)" MARBLE_OPT="$root/$opt" PYTHONPATH=tools .venv/bin/python -m pytest \
            -q -rf -p no:cacheprovider "${ids[@]}" >"$out-pytest-clean.log" 2>&1 || true
          ran "$out-pytest-clean.log" 'passed\|failed' "pytest with no fault"
          also=$(sed -n 's/^FAILED \([^ ]*\).*/pytest \1/p' "$out-pytest-clean.log" | sort -u)
          caught+=$(confirmed "$new" "$also")$'\n'
        fi
        ;;
    esac
  done
  printf '%s\n' "$caught" | sed '/^$/d' >"$out.caught"
  [[ -s "$out.caught" ]] || { echo "fault $fault: NOT CAUGHT"; exit 1; }
}

# The runs, as jobs of tools/jobs.py appended to <file>: the clean run in shards (each must pass, and leaves an .ok
# marker), then one job per fault.
shards=4 # of the clean run's C++ unit tests
# The clean pytest suite is split among pool workers. Each shard collects the suite in its own Python process.
pytest_shards=12
add_jobs() {
  local file="$1" k flag=""
  $all && flag="--all"
  for ((k = 0; k < shards; k++)); do
    printf 'faults: clean gtest %d\t%s\t%s\n' "$k" "$logs/clean-gtest-$k.log" \
      "GTEST_TOTAL_SHARDS=$shards GTEST_SHARD_INDEX=$k MARBLE_MATH_FAULT= MARBLE_COMPILER_FAULT= $gtest --gtest_brief=1 && touch $logs/clean-gtest-$k.ok" >>"$file"
  done
  for ((k = 0; k < pytest_shards; k++)); do
    printf 'faults: clean pytest %d\t%s\t%s\n' "$k" "$logs/clean-pytest-$k.log" \
      "MARBLE_MATH_FAULT= MARBLE_COMPILER_FAULT= MARBLE_SHARD=$k/$pytest_shards MARBLE_DURATIONS=$durations PYTHONPATH=tools MARBLE_NATIVE=$(native) MARBLE_OPT=$root/$opt .venv/bin/python -m pytest -q -p no:cacheprovider -p pytest_shard -m 'not strategies and not corpus' tests && touch $logs/clean-pytest-$k.ok" >>"$file"
  done
  for g in "${compiler_gtests[@]}"; do
    printf 'faults: clean %s\t%s\t%s\n' "$(basename "$g")" "$logs/clean-$(basename "$g").log" \
      "MARBLE_MATH_FAULT= MARBLE_COMPILER_FAULT= $g --gtest_brief=1 && touch $logs/clean-$(basename "$g").ok" >>"$file"
  done
  printf 'faults: clean lit\t%s\t%s\n' "$logs/clean-lit.log" \
    "MARBLE_MATH_FAULT= MARBLE_COMPILER_FAULT= MARBLE_LIT_EXEC_ROOT=$root/$logs/clean-lit .venv/bin/lit -sv build/faults/compiler/test && touch $logs/clean-lit.ok" >>"$file"
  for name in ${faults[@]+"${faults[@]}"}; do
    printf 'fault %s\t%s\t%s\n' "$name" "$logs/$name.log" "tools/fault_check.sh $flag --one $name" >>"$file"
  done
}

report() {
  local missed=() clean=0 marker
  for marker in "$logs"/clean-*.ok; do [[ -e "$marker" ]] && clean=$((clean + 1)); done
  [[ $clean -eq $((shards + pytest_shards + 1 + ${#compiler_gtests[@]})) ]] || fail "the clean run (no fault) has failures: see $logs/clean-*.log"
  for name in ${faults[@]+"${faults[@]}"}; do
    if [[ -s "$logs/$name.caught" ]]; then
      echo "fault $name: caught by $(wc -l <"$logs/$name.caught" | tr -d ' ') tests:"
      sed 's/^/    /' "$logs/$name.caught"
    else
      missed+=("$name")
      echo "fault $name: NOT CAUGHT ($logs/$name.log)"
    fi
  done
  echo "faults: $((${#faults[@]} - ${#missed[@]})) of ${#faults[@]} caught, clean run passed"
  [[ ${#missed[@]} -eq 0 ]] || fail "faults not caught: ${missed[*]}"
}

build() {
  rm -rf "$logs"
  mkdir -p "$logs"
  configure faults
  cmake --build --preset faults >"$logs/build.log" 2>&1 || fail "build (faults)" "$logs/build.log"
}

case "$mode" in
  one) one ;;
  report) report ;;
  jobs) build; add_jobs "$jobs" ;;
  run)
    step "build (faults)"
    build
    add_jobs "$logs/jobs.tsv"
    step "the clean run and ${#faults[@]} faults, in parallel"
    pool_status=0
    run_pool "$logs/jobs.tsv" || pool_status=$?
    [[ "$pool_status" -ne "$pool_incomplete" ]] || incomplete "fault check interrupted (see $logs)"
    report
    exit "$pool_status"
    ;;
esac
