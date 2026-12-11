#!/usr/bin/env bash
# tools/reduce_interesting.sh <message> <command> [<option>...] <input>: marble-reduce's interestingness test.
# It keeps a candidate interesting while <command> run on it fails (a non-zero exit) with <message> in
# its output, so that a reduction shrinks an input without changing the failure it was made for. marble-reduce appends
# the candidate's path to the test's arguments, and reads exit code 0 as "not interesting" and any other positive code
# as "interesting": so this ends 1 for a candidate that fails with the message, and 0 for one that fails another way or
# does not fail. For example:
#   marble-reduce bug.mlir --reduction-tree="test=$PWD/tools/reduce_interesting.sh \
#       test-arg='is not a normal form',marble-opt,--marble-unfold,--marble-verify-normal"
# (a pass option's comma-separated list takes a quoted element for a message with spaces.) A crash is a failure too, its
# message a sanitizer's report or "PLEASE submit a bug report".
set -u
if [[ $# -lt 3 ]]; then
  echo "usage: reduce_interesting.sh <message> <command> [<option>...] <input>" >&2
  exit 0 # not interesting, so that marble-reduce stops at its first candidate: any other code would read as interesting
fi
message="$1"
shift
output="$("$@" 2>&1 >/dev/null)"
status=$?
if [[ $status -ne 0 && "$output" == *"$message"* ]]; then
  exit 1
fi
exit 0
