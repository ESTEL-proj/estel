#!/usr/bin/env bash
# TEMPORARY, never merged (branch debug-jax-segv): run one attempt and say whether it crashed.
#
#   debug/try.sh NAME COMMAND...
#
# Runs COMMAND with core dumps on (the core pattern points to $RUNNER_TEMP/cores, set by the
# workflow). If a core appears, gdb's stacks go to $RUNNER_TEMP/stacks/NAME.*.txt, the frames of
# the crashing thread are printed, and the core is deleted. Appends one line to
# $RUNNER_TEMP/results.txt: NAME, ok / failed / CRASHED, and the top frame in libjax_common.
name=$1
shift
ulimit -c unlimited
"$@"
status=$?
shopt -s nullglob
cores=("$RUNNER_TEMP"/cores/core.*)
if [ "${#cores[@]}" -gt 0 ]; then
  top=""
  for core in "${cores[@]}"; do
    out="$RUNNER_TEMP/stacks/$name.$(basename "$core").txt"
    gdb -batch -nx -ex "bt" -ex "info threads" -ex "thread apply all bt" \
      "$(readlink -f .venv/bin/python)" "$core" > "$out" 2>&1
    echo "--- crashing thread of $name ($(basename "$core")):"
    grep -m 1 -A 24 "^#0 " "$out"
    top="$top $(grep -m 1 "libjax_common" "$out" | sed -E 's/^#[0-9]+ +0x[0-9a-f]+ in //; s/ \(.*//' | cut -c 1-90)"
    rm -f "$core"
  done
  line="$name: CRASHED (status $status, ${#cores[@]} core):$top"
elif [ "$status" -ne 0 ]; then
  line="$name: failed (status $status)"
else
  line="$name: ok"
fi
echo "RESULT $line"
echo "$line" >> "$RUNNER_TEMP/results.txt"
exit 0
