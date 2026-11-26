#!/usr/bin/env bash
# Summary of a running or finished OpenFOAM case: errors, iteration, residuals, mass flow.
#   bash scripts/case_status.sh <case directory | name under $TURBOAI_RUNS> [every_n]
# With a second argument, also prints the inlet/outlet mass-flow history every n samples.
c=$1; [[ $c = /* ]] || c=${TURBOAI_RUNS:-$HOME/turboai-runs}/$c
f=$c/log.solver
[ -f "$f" ] || { echo "no log.solver in $c"; exit 1; }
grep -m1 -A10 "FATAL" "$f" < /dev/null
echo "last: $(grep -E '^Time = ' "$f" | tail -1)   $(grep ExecutionTime "$f" | tail -1)"
for v in Ux p e k omega; do
    grep "Solving for $v," "$f" | tail -1 | sed -E 's/.*Solving for ([a-zA-Z]+), Initial residual = ([^,]+),.*/  residual \1 = \2/'
done
fin=$(ls "$c"/postProcessing/flowRates/*/surfaceFieldValue.dat 2>/dev/null | tail -1)
fout=$(ls "$c"/postProcessing/flowRatesOut/*/surfaceFieldValue.dat 2>/dev/null | tail -1)
[ -n "$fin" ] && [ -n "$fout" ] || exit 0
echo "  inlet:  $(tail -1 "$fin")"; echo "  outlet: $(tail -1 "$fout")"
if [ -n "$2" ]; then
    paste <(grep -v '^#' "$fin") <(grep -v '^#' "$fout") |
        awk -v n="$2" 'NR%n==0{printf "%6d  in=%.5e  out=%.5e  imbalance=%.2e\n",$1,$2,$4,($2+$4)/$4}'
fi
