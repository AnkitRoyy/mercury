#!/usr/bin/env bash
# Runs the same plan as run_final.sh, with windows open. Results go to eval_out_watch/ (NOT paper data).
# Put this next to run_final.sh. Run again to resume.
cd "$(dirname "$0")" || exit 1

ros2() {
  if [[ "$1" == run && "$3" == eval_harness ]]; then
    local args=() x prev="" out=""
    for x in "$@"; do
      x="${x//eval_out/eval_out_watch}"
      [[ "$prev" == --out ]] && out="$x"
      args+=("$x"); prev="$x"
    done
    if [[ "$out" != *eval_out_watch* ]]; then
      echo "STOP: output is not in eval_out_watch: $out" >&2; return 1
    fi
    mkdir -p "$(dirname "$out")"
    command ros2 "${args[@]}" --watch
  else
    command ros2 "$@"
  fi
}
export -f ros2

exec bash ./run_final.sh "$@"
