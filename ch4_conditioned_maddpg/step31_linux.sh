#!/usr/bin/env bash
# Activate the AUV conda environment first. With no action this only checks the pilot.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
seed=${SEED:-2729}
steps=${STEPS:-2048}
scenes=${SCENES:-12}
workers=${WORKERS:-3}
for number in "$seed" "$steps" "$scenes" "$workers"; do
    [[ $number =~ ^[1-9][0-9]*$ ]] || { echo "Use positive integers" >&2; exit 2; }
done
name="step31_s${seed}_t${steps}_n${scenes}"
out="work/ch4/$name"
log="$out.log"
cmd=(python -B -u -m ch4_conditioned_maddpg.ablation --seeds "$seed" --steps "$steps"
     --scenes "$scenes" --workers "$workers" --output "$out")
echo "RUN=$PWD/$out"
case "${1:-check}" in
    check|start|resume)
        sha256sum --quiet --check ch4_conditioned_maddpg/STEP31.sha256
        if [[ ${1:-check} == check ]]; then
            python -B -m unittest -q ch4_conditioned_maddpg.test_ablation ch4_conditioned_maddpg.test_conditioning
            if [[ -e "$out/study.json" ]]; then cmd+=(--resume); fi
            "${cmd[@]}"
            exit 0
        fi
        if [[ $1 == resume ]]; then
            if [[ -f "$out/REPORT.md" ]]; then
                python -B -m ch4_conditioned_maddpg.check_pilot "$out"
                exit 0
            fi
            cmd+=(--resume)
        fi
        "${cmd[@]}"
        mkdir -p work/ch4
        nohup "${cmd[@]}" --execute </dev/null >>"$log" 2>&1 &
        echo "PID=$!  LOG=$PWD/$log"
        ;;
    status)
        if [[ -f "$log" ]]; then tail -n 18 "$log"; fi
        if [[ -f "$out/REPORT.md" ]]; then cat "$out/REPORT.md"; fi
        ;;
    pack)
        python -B -m ch4_conditioned_maddpg.check_pilot "$out"
        package=$(mktemp --suffix=.tar.gz "$HOME/${name}_XXXXXX")
        tar -czf "$package" --exclude='*.pt' --exclude='study.lock' --exclude='.incomplete-*' -C work/ch4 "$name"
        tar -tzf "$package" >/dev/null
        echo "RESULTS=$package"
        ;;
    *)
        echo "Use check, start, status, resume or pack." >&2
        exit 2
        ;;
esac
