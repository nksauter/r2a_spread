#!/bin/bash
#SBATCH --job-name=find_roi
#SBATCH --constraint=cpu
#SBATCH --qos=premium
#SBATCH --nodes=1
#SBATCH --time=04:00:00
#SBATCH --output=find_roi_%j.log
#
# Find slow-axis signal / baseline ROIs for both epix100 spectrometers,
# for every run of the experiment.
# Submit from the dccm-all directory; Slurm starts the job in the submit
# directory, and every path below is relative to it.  The cctbx/dials/psana
# environment must already be set up in the submitting shell (sbatch passes
# that environment on to the job):
#     sbatch dccm.sh                                  # all runs below
#     sbatch --export=ALL,RUNLIST="142 145" dccm.sh   # a subset
# Outputs per run R and detector D:
#     roi_D_runR.json, roi_D_runR.png   (results)
#     logs/find_roi_D_runR.out          (that task's own log)

EXPNAME=${EXPNAME:-mfx101404225}
RUNLIST=${RUNLIST:-"119 120 121 122 123 124 125 126 127 \
                    128 129 130 131 132 133 134 135 136 \
                    154 155 156 157 158 159 160 161 162 \
                    163 164 165 166 167 168 169 170 171 \
                    188 189 190 191 192 193 194 195 196 \
                    272 273 274 275 276 277 278 279 280 \
                    410 411 412 413 414 415 416 417 418 \
                    439 440 441 442 443 444 445 \
                    446 447 448 449 450 451 452
                    "}
DETLIST="epix100_0 epix100_1"

mkdir -p logs
echo "exp=$EXPNAME  runs: $RUNLIST"
echo "start $(date)"

# Every (run, detector) pair is independent.  36 runs x 2 detectors = 72 tasks,
# all launched at once on this node (256 logical CPUs, ~512 GB):
# 3 CPUs and 6 GB each.  An explicit --mem per step is needed, otherwise
# each step claims all of the node's memory and the steps run one at a time.
for runnum in $RUNLIST; do
    for detname in $DETLIST; do
        srun --ntasks=1 --cpus-per-task=3 --mem=6G --exact \
            libtbx.python ../three-spectrometer/find_roi.py --exp "$EXPNAME" --run "$runnum" --det "$detname" --outdir . \
            > "logs/find_roi_${detname}_run${runnum}.out" 2>&1 &
    done
done
wait
echo "done $(date)"

# Summary: which (run, detector) pairs produced results.
echo
printf '%-6s %-10s %s\n' run det result
for runnum in $RUNLIST; do
    for detname in $DETLIST; do
        if [ -s "roi_${detname}_run${runnum}.json" ]; then
            status=$(grep -m1 '^signal rows' "logs/find_roi_${detname}_run${runnum}.out")
            grep -q WARNING "logs/find_roi_${detname}_run${runnum}.out" && status="$status  [WARNING, see log]"
        else
            status="FAILED: $(tail -n 1 "logs/find_roi_${detname}_run${runnum}.out")"
        fi
        printf '%-6s %-10s %s\n' "$runnum" "$detname" "$status"
    done
done
