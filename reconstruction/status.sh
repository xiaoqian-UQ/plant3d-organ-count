#!/bin/bash
# Progress of a batch:   PLANTS=plants.tsv OUT=outputs bash status.sh
OUT=${OUT:-$PWD/outputs}; : "${PLANTS:?set PLANTS to the plant list (tsv)}"
total=$(grep -vc '^#' "$PLANTS")
done_=$(ls "$OUT"/status/*.done 2>/dev/null | wc -l)
fail=$(ls "$OUT"/status/*.failed 2>/dev/null | wc -l)
echo "done $done_ / $total   failed $fail"
[ "$done_" -gt 0 ] && cat "$OUT"/status/*.done | awk '{s+=$1} END {printf "  mean %.0f min per plant (per worker)\n", s/NR/60}'
for f in "$OUT"/status/*.failed; do [ -e "$f" ] && echo "  FAILED $(basename "$f" .failed): $(cat "$f")"; done
exit 0
