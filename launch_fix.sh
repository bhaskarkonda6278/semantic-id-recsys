#!/bin/bash
# Run on the cluster. Submits the encoder-decoder rerun once; running it again only reports.
cd ~/semid-v2 || exit 1
mkdir -p logs results_encdec_lr
source .venv/bin/activate
if [ -z "$(squeue -h -u "$USER" -n semidfix)" ] && [ "$(ls results_encdec_lr/*.json 2>/dev/null | wc -l)" -lt 36 ]; then
    python -m pytest -q -p no:cacheprovider || { echo "TESTS FAILED: nothing submitted"; exit 1; }
    sbatch slurm/fix.sbatch
fi
echo "===== jobs now"
squeue -u "$USER" -o "%i | %j | %T | %M | %R"
echo "===== original runs finished: $(ls results/*.json 2>/dev/null | wc -l) of 252"
echo "===== reruns finished: $(ls results_encdec_lr/*.json 2>/dev/null | wc -l) of 36"
for f in logs/semidfix*.out; do [ -e "$f" ] && { echo "--- $f"; tail -n 4 "$f"; }; done
echo DONE
