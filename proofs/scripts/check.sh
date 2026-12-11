#!/usr/bin/env bash
# Build the project and audit it for unfinished proofs and non-standard axioms.
#
# Usage (from anywhere; the script moves to the repository root):
#   scripts/check.sh           development mode: `sorry` is reported but does not fail the check
#   scripts/check.sh --final   acceptance mode: any `sorry` fails the check
#
# Steps
#   1. `lake build` must succeed.
#   2. Scan the project and tutorial proofs (comments and string literals ignored) for
#        sorry          reported; fails only with --final
#        admit          always fails
#        native_decide  always fails (also its spelling `decide +native`)
#   3. Run Marble/Axioms.lean and read the axiom results for the general theorems and every registered rule.
#      Also elaborate each tutorial and audit Marble.Rules.<file stem>.sound. A registered or tutorial theorem must
#      prove Rule.Sound for a rule of its own namespace that is not another registered rule under a new name
#      (Marble/Rewriting/RuleIdentity.lean); planted tutorials that break this must be refused, and
#      tests/RuleIdentity.lean must pass.
#      Allowed axioms:
#        propext, Classical.choice, Quot.sound
#      `sorryAx` is reported and fails only with --final. Any other axiom fails.
#      With --final, an audit file without any audited theorems also fails.
# Exit status: 0 if every required check passes, 1 otherwise, 2 on a usage error.

set -u

usage() { sed -n '2,23p' "$0" | sed 's/^# \{0,1\}//'; }

FINAL=0
for arg in "$@"; do
  case "$arg" in
    --final) FINAL=1 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "check.sh: unknown argument '$arg'" >&2; usage >&2; exit 2 ;;
  esac
done

cd "$(dirname "$0")/.." || exit 2

ALLOWED_AXIOMS="propext Classical.choice Quot.sound"
AXIOMS_FILE="Marble/Axioms.lean"
export LEAN_NUM_THREADS=${LEAN_NUM_THREADS:-2}
MODE=$([ "$FINAL" -eq 1 ] && echo "final" || echo "development")

TMPDIR_CHECK=$(mktemp -d 2>/dev/null || mktemp -d -t marblecheck)
trap 'rm -rf "$TMPDIR_CHECK"' EXIT

failures=()
fail() { failures+=("$1"); }

# Print a Lean file with comments and string literals blanked out, one output line per input
# line, so that line numbers are kept. Handles nested /- -/ comments, -- line comments, string
# literals spanning lines, and character literals. Output: "<file>\t<line>\t<code>".
strip_lean() {
  LC_ALL=C awk '
    FNR == 1 { depth = 0; instr = 0 }
    {
      line = $0; sub(/\r$/, "", line)
      out = ""; n = length(line); i = 1
      while (i <= n) {
        c = substr(line, i, 1); two = substr(line, i, 2)
        if (depth > 0) {
          if (two == "/-") { depth++; i += 2 }
          else if (two == "-/") { depth--; i += 2 }
          else i++
          out = out " "
        } else if (instr) {
          if (c == "\\") i += 2
          else { if (c == "\"") instr = 0; i++ }
          out = out " "
        } else if (two == "/-") { depth = 1; i += 2; out = out "  " }
        else if (two == "--") { break }
        else if (c == "\"") { instr = 1; i++; out = out " " }
        else if (c == "'"'"'" && (i == 1 || substr(line, i - 1, 1) !~ /[A-Za-z0-9_'"'"'!?.]/) \
                 && (substr(line, i + 2, 1) == "'"'"'" || substr(line, i + 1, 1) == "\\")) {
          # character literal such as x or a backslash escape between single quotes
          j = i + 2
          while (j <= n && substr(line, j, 1) != "'"'"'") j++
          i = j + 1; out = out " "
        } else { out = out c; i++ }
      }
      printf "%s\t%d\t%s\n", FILENAME, FNR, out
    }' "$@"
}

TUTORIAL_FILES=(../tutorials/new_rules/*/*.lean)
LEAN_FILES=()
[ -f Marble.lean ] && LEAN_FILES+=(Marble.lean)
while IFS= read -r f; do LEAN_FILES+=("$f"); done < <(find Marble -name '*.lean' -type f | LC_ALL=C sort)

# ---------------------------------------------------------------------------------------------
echo "== 1. lake build"
BUILD_LOG="$TMPDIR_CHECK/build.log"
if lake build > "$BUILD_LOG" 2>&1; then
  build_ok=1
  echo "   ok"
else
  build_ok=0
  cat "$BUILD_LOG"
  fail "lake build failed"
fi

# ---------------------------------------------------------------------------------------------
echo "== 2. scan for sorry / admit / native_decide in the project and tutorials"
if [ -f "${TUTORIAL_FILES[0]}" ]; then
  LEAN_FILES+=("${TUTORIAL_FILES[@]}")
else
  fail "no tutorial proof files found under tutorials/new_rules"
fi
strip_lean "${LEAN_FILES[@]}" > "$TMPDIR_CHECK/stripped.tsv"

# Report occurrences of a token (given as an ERE) outside comments and strings.
scan_token() {
  LC_ALL=C awk -F '\t' -v pat="$1" '
    {
      code = " " $3 " "
      if (code ~ ("[^A-Za-z0-9_'"'"'.!?]" pat "[^A-Za-z0-9_'"'"'!?]")) print $1 ":" $2
    }' "$TMPDIR_CHECK/stripped.tsv"
}

report_hits() { # label, list file
  local label="$1" file="$2" count
  count=$(grep -c . "$file" || true)
  echo "   $label: $count"
  if [ "$count" -gt 0 ]; then
    while IFS= read -r loc; do
      f=${loc%:*}; l=${loc##*:}
      printf '     %s: %s\n' "$loc" "$(sed -n "${l}p" "$f" | sed 's/^[[:space:]]*//' | cut -c1-100)"
    done < "$file"
  fi
}

scan_token 'sorry' > "$TMPDIR_CHECK/sorry.txt"
scan_token 'admit' > "$TMPDIR_CHECK/admit.txt"
{ scan_token 'native_decide'; scan_token 'decide[ ]+[+]native'; } | LC_ALL=C sort -u -t: -k1,1 -k2,2n > "$TMPDIR_CHECK/native.txt"

report_hits "sorry" "$TMPDIR_CHECK/sorry.txt"
report_hits "admit" "$TMPDIR_CHECK/admit.txt"
report_hits "native_decide" "$TMPDIR_CHECK/native.txt"

n_sorry=$(grep -c . "$TMPDIR_CHECK/sorry.txt" || true)
n_admit=$(grep -c . "$TMPDIR_CHECK/admit.txt" || true)
n_native=$(grep -c . "$TMPDIR_CHECK/native.txt" || true)
[ "$n_admit" -gt 0 ] && fail "$n_admit use(s) of admit"
[ "$n_native" -gt 0 ] && fail "$n_native use(s) of native_decide"
[ "$FINAL" -eq 1 ] && [ "$n_sorry" -gt 0 ] && fail "$n_sorry use(s) of sorry (--final)"

axiom_results() {
  # Extract the #print axioms results from Lean's output. Each result starts on its own line,
  # with no prefix (plain `lean`), or a "<file>:<l>:<c>: info: " or "info: <file>:<l>:<c>: "
  # prefix, in one of the forms
  #   'X' does not depend on any axioms
  #   'X' depends on axioms: [a, b, c]
  # where a long list continues over several lines until the closing "]". Output records:
  #   THM <tab> <name> <tab> <comma-separated axioms>     or     ERR <tab> <error line>
  LC_ALL=C awk '
    function emit(name, lst) { gsub(/[ \t]/, "", lst); print "THM\t" name "\t" lst }
    {
      line = $0; sub(/\r$/, "", line)
      if (collecting) {
        acc = acc " " line
        if (index(line, "]")) { sub(/\].*$/, "", acc); emit(cur, acc); collecting = 0 }
        next
      }
      if (line ~ /:[0-9]+:[0-9]+: error/ || line ~ /^error(\([^)]*\))?:/) { print "ERR\t" line; next }
      sub(/^info(\([^)]*\))?: /, "", line)
      sub(/^.*:[0-9]+:[0-9]+: (info(\([^)]*\))?: )?/, "", line)
      if (line ~ /^Registered rule proofs: [0-9]+$/) {
        sub(/^Registered rule proofs: /, "", line); print "COUNT\t" line
      } else if (line ~ /^'"'"'.*'"'"' does not depend on any axioms/) {
        name = line; sub(/'"'"' does not depend on any axioms.*$/, "", name); sub(/^'"'"'/, "", name)
        emit(name, "")
      } else if (line ~ /^'"'"'.*'"'"' depends on axioms: \[/) {
        cur = line; sub(/'"'"' depends on axioms: \[.*$/, "", cur); sub(/^'"'"'/, "", cur)
        acc = line; sub(/^.*'"'"' depends on axioms: \[/, "", acc)
        if (index(acc, "]")) { sub(/\].*$/, "", acc); emit(cur, acc) } else collecting = 1
      }
    }
    END { if (collecting) print "ERR\tunterminated axiom list for " cur }' "$1"
}

report_axioms() {
  local kind name lst bad axs has_sorry ax shown
  while IFS=$'\t' read -r kind name lst; do
    [ "$kind" = "THM" ] || continue
    n_thm=$((n_thm + 1))
    bad=(); has_sorry=0
    IFS=',' read -r -a axs <<< "$lst"
    for ax in "${axs[@]:-}"; do
      [ -z "$ax" ] && continue
      if [ "$ax" = "sorryAx" ]; then has_sorry=1
      elif ! [[ " $ALLOWED_AXIOMS " == *" $ax "* ]]; then bad+=("$ax"); fi
    done
    shown=${lst//,/, }
    if [ "${#bad[@]}" -gt 0 ]; then
      n_bad=$((n_bad + 1))
      echo "   FAIL  $name: [$shown]   (not allowed: ${bad[*]})"
    elif [ "$has_sorry" -eq 1 ]; then
      n_sorryax=$((n_sorryax + 1))
      echo "   SORRY $name: [$shown]"
    else
      echo "   ok    $name: [${shown:-no axioms}]"
    fi
  done < "$1"
}

# ---------------------------------------------------------------------------------------------
echo "== 3. axiom audit ($AXIOMS_FILE)"
n_print=0; n_thm=0; n_bad=0; n_sorryax=0
if [ ! -f "$AXIOMS_FILE" ]; then
  fail "$AXIOMS_FILE is missing"
elif [ "$build_ok" -ne 1 ]; then
  echo "   skipped (build failed)"
else
  n_print=$(strip_lean "$AXIOMS_FILE" | awk -F '\t' '$3 ~ /^[ \t]*#print[ \t]+axioms/' | wc -l | tr -d ' ')
  AX_LOG="$TMPDIR_CHECK/axioms.log"
  lake env lean --threads="$LEAN_NUM_THREADS" "$AXIOMS_FILE" > "$AX_LOG" 2>&1
  ax_rc=$?

  axiom_results "$AX_LOG" > "$TMPDIR_CHECK/axioms.tsv"

  if [ "$ax_rc" -ne 0 ] || grep -q '^ERR' "$TMPDIR_CHECK/axioms.tsv"; then
    cat "$AX_LOG"
    fail "running $AXIOMS_FILE reported errors"
  fi

  registered_proofs=$(awk -F '\t' '$1 == "COUNT" { print $2 }' "$TMPDIR_CHECK/axioms.tsv")
  if [[ ! "$registered_proofs" =~ ^[1-9][0-9]*$ ]]; then
    fail "expected one positive registered rule proof count"
    registered_proofs=0
  fi
  report_axioms "$TMPDIR_CHECK/axioms.tsv"

  expected=$((n_print + registered_proofs))
  echo "   general theorems: $n_print, registered rule proofs: $registered_proofs, results parsed: $n_thm"
  [ "$expected" -ne "$n_thm" ] && fail "parsed $n_thm axiom results for $expected theorems"
  if [ "$n_print" -eq 0 ]; then
    echo "   note: no '#print axioms' lines in $AXIOMS_FILE yet"
    [ "$FINAL" -eq 1 ] && fail "no '#print axioms' lines in $AXIOMS_FILE (--final)"
  fi
fi

# Elaborate the tutorial $1 into the log $2. Its theorem Marble.Rules.<file stem>.sound must prove a rule of its own
# (Marble.tutorialRuleProvedBy, against the registry Marble.provedRules; `import Marble` goes on the tutorial's first
# line, so that its line numbers stay), and its axioms are printed last.
check_tutorial() {
  local stem=${1##*/}
  local theorem="Marble.Rules.${stem%.lean}.sound"
  (set -o pipefail
   { printf 'import Marble '; cat "$1"
     printf '\nrun_meta discard <| Marble.tutorialRuleProvedBy ``%s ``Marble.provedRules\n#print axioms %s\n' \
       "$theorem" "$theorem"; } |
     lake env lean --threads="$LEAN_NUM_THREADS" --stdin) > "$2" 2>&1
}

# The planted tutorial $1 (Lean source $2) must be refused with the message $3.
refuse_planted() {
  local file="$TMPDIR_CHECK/planted/$1/Planted.lean" log="$TMPDIR_CHECK/planted/$1.log"
  mkdir -p "${file%/*}"
  printf '%s' "$2" > "$file"
  if check_tutorial "$file" "$log" || ! tr -s ' \n' '  ' < "$log" | grep -qF "$3"; then
    cat "$log"
    fail "the tutorial audit accepted the planted $1 tutorial"
  fi
}

if [ "$build_ok" -eq 1 ] && [ -f "${TUTORIAL_FILES[0]}" ]; then
  echo "== 4. tutorial axiom audit"
  refuse_planted "unrelated" 'import Marble.Rewriting.Rule
namespace Marble.Rules.Planted
theorem sound : True := trivial
end Marble.Rules.Planted
' 'Marble.Rules.Planted.sound must have type Rule.Sound'
  refuse_planted "alias" 'import Marble.Rewriting.Rule
namespace Marble.Rules.Planted
noncomputable def rule : Rule := Marble.Rules.ConstantExtraction.rule
theorem sound : rule.Sound := Marble.Rules.ConstantExtraction.sound
end Marble.Rules.Planted
' 'which is the registered rule Marble.Rules.ConstantExtraction.rule'
  before_tutorials=$n_thm
  for tutorial in "${TUTORIAL_FILES[@]}"; do
    echo "   $tutorial"
    stem=${tutorial##*/}
    theorem="Marble.Rules.${stem%.lean}.sound"
    tutorial_log="$TMPDIR_CHECK/tutorial.log"
    if ! check_tutorial "$tutorial" "$tutorial_log"; then
      cat "$tutorial_log"
      fail "$tutorial: Lean could not check $theorem"
      continue
    fi
    # The appended axiom command is last, even if the tutorial prints other examples.
    result="$TMPDIR_CHECK/tutorial.tsv"
    axiom_results "$tutorial_log" | awk -F '\t' '$1 == "THM" { last = $0 } END { if (last) print last }' > "$result"
    if [ "$(cut -f2 "$result")" != "$theorem" ]; then
      cat "$tutorial_log"
      fail "$tutorial: expected an axiom result for $theorem"
      continue
    fi
    report_axioms "$result"
  done
  echo "   tutorial proofs: $((n_thm - before_tutorials))"
fi

if [ "$build_ok" -eq 1 ]; then
  echo "== 5. rule identity tests (tests/RuleIdentity.lean)"
  IDENTITY_LOG="$TMPDIR_CHECK/identity.log"
  if lake env lean --threads="$LEAN_NUM_THREADS" tests/RuleIdentity.lean > "$IDENTITY_LOG" 2>&1; then
    echo "   ok"
  else
    cat "$IDENTITY_LOG"
    fail "tests/RuleIdentity.lean failed"
  fi
fi
[ "$n_bad" -gt 0 ] && fail "$n_bad theorem(s) depend on axioms outside {$ALLOWED_AXIOMS}"
[ "$FINAL" -eq 1 ] && [ "$n_sorryax" -gt 0 ] && fail "$n_sorryax theorem(s) depend on sorryAx (--final)"

# ---------------------------------------------------------------------------------------------
echo "== summary ($MODE mode)"
echo "   build: $([ "$build_ok" -eq 1 ] && echo ok || echo FAILED)"
echo "   sorry: $n_sorry   admit: $n_admit   native_decide: $n_native"
echo "   axiom audit: $n_thm theorem(s) checked, $n_bad with disallowed axioms, $n_sorryax depending on sorryAx"
if [ "${#failures[@]}" -eq 0 ]; then
  echo "   PASS"
  exit 0
else
  for m in "${failures[@]}"; do echo "   FAIL: $m"; done
  exit 1
fi
