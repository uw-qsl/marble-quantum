# Helpers shared by check.sh, fault_check.sh and fuzz.sh. Sourced, never run.

LLVM="$(cmake -P cmake/print-llvm-prefix.cmake 2>&1)"
cores="$(getconf _NPROCESSORS_ONLN)"

# The sanitizers' options for every run: leaks reported, nothing recovered from. No manual poisoning
# (allow_user_poisoning=0): the toolchain's MLIR is not built with ASan, so a BumpPtrAllocator slab that our instrumented
# code starts, poisoned whole, is shared with MLIR's uninstrumented allocations, which never unpoison theirs; a read of
# a StringAttr MLIR made there is reported though no memory is misused (to1's export, its slab
# started by our ScalarAttr's storage). Heap, stack and global checks stay; an overflow past a bump allocation (the
# storages TableGen makes for our attributes, MLIR's own) is no longer seen.
export ASAN_OPTIONS="detect_leaks=1:halt_on_error=1:detect_stack_use_after_return=1:strict_string_checks=1:allow_user_poisoning=0"
export UBSAN_OPTIONS="print_stacktrace=1:halt_on_error=1"
# The toolchain's symbolizer, not the system's atos: a leak suppression matches function names, and under a loaded
# check atos can fail ("Can't read from symbolizer at fd 3"), and then libFuzzer's RSS thread, suppressed by name
# in fuzz/lsan.supp, is reported as a finding of fuzz_compile.
[[ -x "$LLVM/bin/llvm-symbolizer" ]] && export ASAN_SYMBOLIZER_PATH="$LLVM/bin/llvm-symbolizer"
# The time each test took in the last full check (tools/pytest_shard.py balances the shards by it); not in build/check,
# which each check empties.
durations=build/durations.json

step() { echo "== $*"; }

# fail <what> [log]: report the failure with the end of its log, and stop.
fail() {
  echo "FAILED: $1" >&2
  if [[ $# -ge 2 && -f "$2" ]]; then
    echo "---- last lines of $2" >&2
    tail -40 "$2" >&2
  fi
  exit 1
}

# tools/jobs.py's distinct exit status for interruption. Keep that verdict when reporting a check.
pool_incomplete=3
incomplete() {
  echo "INCOMPLETE: $1" >&2
  exit "$pool_incomplete"
}

# Wait in the shell so a signal sent to the check itself reaches the pool, which owns the job groups.
run_pool() {
  local pool_pid="" interrupted=false status=0
  trap 'interrupted=true; if [[ -n "$pool_pid" ]]; then kill -TERM "$pool_pid" 2>/dev/null || true; fi' INT TERM HUP
  .venv/bin/python tools/jobs.py "$@" &
  pool_pid=$!
  if $interrupted; then kill -TERM "$pool_pid" 2>/dev/null || true; fi
  wait "$pool_pid" || status=$?
  if $interrupted; then
    while kill -0 "$pool_pid" 2>/dev/null; do wait "$pool_pid" || true; done
    status=$pool_incomplete
  fi
  trap - INT TERM HUP
  return "$status"
}

# configure <preset>: configure a build tree; re-run every time (it is incremental), so a tree never goes stale.
configure() {
  mkdir -p build
  cmake --preset "$1" >"build/configure-$1.log" 2>&1 || fail "configure ($1)" "build/configure-$1.log"
}

passed_count() { grep -Eo '(^| )[0-9]+ passed' "$1" | tail -1 | tr -dc '0-9'; }
examples_line() { grep -o 'hypothesis: [0-9]* examples per property' "$1" | head -1 || true; }

# no_nanobind_leaks <log>: nanobind reports leaked instances, types or functions at interpreter exit.
no_nanobind_leaks() {
  if grep -q 'nanobind: leaked' "$1"; then fail "nanobind reported leaks at exit" "$1"; fi
}
