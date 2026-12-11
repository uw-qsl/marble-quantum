#!/usr/bin/env bash
# tools/fuzz.sh --smoke | --long: build the fuzz preset and run each libFuzzer target from its tracked seeds.
# The long run also uses its saved corpus. A crash, sanitizer report or out-of-memory fails the run. Reproducers
# stay in build/fuzz/findings. The certificate campaign checks generated programs in the dev extension and prints
# findings to build/fuzz/certificate.log.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"
source tools/lib.sh

usage() { echo "usage: tools/fuzz.sh --smoke | --long" >&2; exit 2; }
[[ $# -le 1 ]] || usage
# Give each target over a thousand executions to replay its tracked corpus and exercise mutations.
# Long mode gives ten times the mutation budget and ten rounds of generated certificate programs.
case "${1:---smoke}" in
  --smoke) runs=1024 rounds=1 mode=smoke ;;
  --long) runs=10240 rounds=10 mode=long ;;
  *) usage ;;
esac

targets=()
for source in fuzz/*.cpp; do
  [[ -e "$source" ]] && targets+=("$(basename "$source" .cpp)")
done
if [[ ${#targets[@]} -eq 0 ]]; then
  echo "fuzz: no targets"
  exit 0
fi

step "build (fuzz)"
configure fuzz
cmake --build --preset fuzz >build/fuzz/build.log 2>&1 || fail "build (fuzz)" build/fuzz/build.log
mkdir -p build/fuzz/findings
# The seeds, one corpus directory per target: the attribute parser reads the text as it is, the math reader after a
# first byte that picks its domain (an odd byte: n >= 1, N >= 2, M >= 1; an even one: none).
seeds=build/fuzz/seeds
rm -rf "$seeds"
mkdir -p "$seeds/fuzz_attr_parser" "$seeds/fuzz_math_reader"
count=0
while IFS= read -r line; do
  [[ -z "$line" || "$line" == "# "* ]] && continue
  count=$((count + 1))
  printf '%s' "$line" >"$seeds/fuzz_attr_parser/$count"
  { printf '\0'; printf '%s' "$line"; } >"$seeds/fuzz_math_reader/$count-0"
  { printf '\1'; printf '%s' "$line"; } >"$seeds/fuzz_math_reader/$count-1"
done <fuzz/seeds.txt
# the compiler's: the corpus's programs, each with its targets and consts (tools/compile_seeds.py)
mkdir -p "$seeds/fuzz_compile"
cp fuzz/compile-seeds/*.txt fuzz/compile-findings/*.txt "$seeds/fuzz_compile/" # and its findings, kept
export LSAN_OPTIONS="suppressions=$root/fuzz/lsan.supp"

# A target's corpus directory for this run, made if missing: where libFuzzer keeps the inputs it found interesting,
# all of which the target's next run executes first. The smoke run empties it, so that a check tests the same thing in
# every tree: kept, it grew with each check, executing it raised the compile target's resident memory toward
# -rss_limit_mb, and the third check of one tree failed by that limit ("out-of-memory") whatever the tree held. The
# long run keeps it: it explores, and a finding it makes is kept as a tracked seed (fuzz/compile-findings).
corpus_for() { # corpus_for <target>
  local corpus="build/fuzz/corpus/$1"
  if [[ "$mode" == smoke ]]; then
    rm -rf "$corpus"
  fi
  mkdir -p "$corpus"
  echo "$corpus"
}

step "fuzz ${targets[*]}, $runs executions per target"
# the targets at once, or one after another with MARBLE_FUZZ_SERIAL=1 (check.sh's smoke job: the pool shares the machine,
# and each target holds up to its -rss_limit_mb)
pids=()
statuses=()
# the certificate fuzzer beside the targets (one light process, also in the serial mode)
certificate_log=build/fuzz/certificate.log
MARBLE_NATIVE="$(ls build/dev/bindings/_native*.so 2>/dev/null | head -1)" \
  .venv/bin/python tools/fuzz_certificate.py --rounds "$rounds" --dump build/fuzz/findings/certificate.txt \
  >"$certificate_log" 2>&1 &
certificate_pid=$!
for target in "${targets[@]}"; do
  corpus="$(corpus_for "$target")"
  "build/fuzz/fuzz/$target" -runs="$runs" -seed=1 -timeout=0 -rss_limit_mb=2048 -print_final_stats=1 \
    -artifact_prefix="build/fuzz/findings/$target-" "$corpus" "$seeds/$target" >"build/fuzz/$target.log" 2>&1 &
  pids+=($!)
  if [[ "${MARBLE_FUZZ_SERIAL:-0}" == 1 ]]; then
    if wait "$!"; then statuses+=(0); else statuses+=(1); fi
  fi
done
trap 'kill "${pids[@]}" "$certificate_pid" 2>/dev/null || true' EXIT  # a finding stops the other targets too
for k in "${!targets[@]}"; do
  target="${targets[$k]}"
  log="build/fuzz/$target.log"
  if [[ ${#statuses[@]} -gt 0 ]]; then
    [[ "${statuses[$k]}" == 0 ]] || fail "fuzz $target: a finding (see build/fuzz/findings)" "$log"
  else
    wait "${pids[$k]}" || fail "fuzz $target: a finding (see build/fuzz/findings)" "$log"
  fi
  executed=$(sed -n 's/^stat::number_of_executed_units: *//p' "$log")
  echo "fuzz $target: $executed executions, no finding"
done
wait "$certificate_pid" || fail "fuzz certificate: a finding (see build/fuzz/findings/certificate.txt)" "$certificate_log"
echo "fuzz certificate: $(tail -1 "$certificate_log")"
trap - EXIT
