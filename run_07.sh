#!/usr/bin/env bash
# #07: seeds και λήθη στο RTX 3060. Χρήση: ./run_07.sh b0|b1|b2|b3|b4 [1|2]   (χωρίς φάση: 1 και μετά 2)
# Ουρά με όριο VRAM = κάρτα − 4. Ξανατρέχοντάς το συνεχίζει (τα τελειωμένα runs παραλείπονται).
# Στο τέλος: runs_07/report_07.txt (εκτός b0). Ξεκίνα το έξω από το Claude app:
#   Start-Process -FilePath "wsl.exe" -ArgumentList "-e /home/listone/Top.Ic/run_07.sh b1" -WindowStyle Minimized
set -e
cd "$(dirname "$0")"
PY=${PY:-.venv/bin/python}
ST=${1:?stage}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
"$PY" -c "import scipy" 2>/dev/null || "$PY" -m pip install -q scipy
PHASES=${2:-"1 2"}
{ [ "$ST" = b2 ] || [ "$ST" = m7 ] || [ "$ST" = m7igct ]; } && PHASES=2
for PH in $PHASES; do
    Q=runs_07/q_${ST}_p$PH; mkdir -p "$Q"
    "$PY" -m lightstorm.seeds07 jobs --stage "$ST" --phase "$PH" --root runs_07 > "$Q/jobs.json"
    "$PY" -m lightstorm.queue_runs --jobs "$Q/jobs.json" --state "$Q" --min-ram 4
done
if [ "$ST" = m7 ]; then "$PY" -m lightstorm.seeds07 report --set m7 --root runs_07 --out runs_07/report_m7.txt || true
elif [ "$ST" = m7igct ]; then "$PY" -m lightstorm.seeds07 report --set m7igct --root runs_07 --out runs_07/report_m7igct.txt || true
elif [ "$ST" = m7b3 ]; then "$PY" -m lightstorm.seeds07 report --set m7b3 --root runs_07 --out runs_07/report_m7b3.txt || true
elif [ "$ST" != b0 ]; then "$PY" -m lightstorm.seeds07 report --root runs_07 --out runs_07/report_07.txt || true; fi
echo "τέλος $ST $(date)" >> runs_07/done.txt
