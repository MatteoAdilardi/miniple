#!/usr/bin/env bash
# Default 3B-token single-GPU recipe. Use STOP_AFTER_UPDATES to pause, --resume PATH to continue.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
python_bin="${PYTHON:-$PWD/.venv/bin/python}"
out_dir="${OUT_DIR:-runs/baseline_3b}"
data_dir="${DATA_DIR:-data/ultrafineweb_3b}"
gpu_id="${GPU_ID:-0}"
stage1_tokens="${STAGE1_TOKENS:-2100000000}"
decay_tokens="${DECAY_TOKENS:-900000000}"
mix_start_tokens="${MIX_START_TOKENS:-1500000000}"
warmup_tokens="${WARMUP_TOKENS:-10000000}"
stop_args=()
end_status=complete
if [[ -n "${STOP_AFTER_UPDATES:-}" ]]; then
  if [[ ! "$STOP_AFTER_UPDATES" =~ ^0*[1-9][0-9]*$ ]]; then
    echo "STOP_AFTER_UPDATES must be a positive integer" >&2
    exit 2
  fi
  stop_args=(--stop-after-updates "$STOP_AFTER_UPDATES")
  end_status=paused
fi
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export TORCHINDUCTOR_COMPILE_THREADS="${TORCHINDUCTOR_COMPILE_THREADS:-4}"
export PYTHONUNBUFFERED=1

mkdir -p "$out_dir"
exec 9>"$out_dir/job.lock"
flock -n 9 || { echo "A job already owns $out_dir" >&2; exit 1; }
resume=0
train_extra_args=()
while (( $# )); do
  case "$1" in
    --resume)
      (( $# >= 2 )) || { echo "--resume requires a checkpoint path" >&2; exit 2; }
      [[ -f "$2" ]] || { echo "Checkpoint not found: $2" >&2; exit 1; }
      resume=1; train_extra_args+=("$1" "$2"); shift 2 ;;
    --resume=*)
      [[ -f "${1#--resume=}" ]] || { echo "Checkpoint not found: ${1#--resume=}" >&2; exit 1; }
      resume=1; train_extra_args+=("$1"); shift ;;
    --profile|--profile-record-shapes|--profile-memory|--profile-stack)
      train_extra_args+=("$1"); shift ;;
    --profile-dir|--profile-wait|--profile-warmup|--profile-active|--profile-repeat|--ple-mode)
      (( $# >= 2 )) || { echo "$1 requires a value" >&2; exit 2; }
      train_extra_args+=("$1" "$2"); shift 2 ;;
    *)
      echo "Unsupported trainer option: $1" >&2
      echo "Usage: GPU_ID=0 OUT_DIR=runs/my_run bash scripts/train.sh [--resume CHECKPOINT] [--profile options] [--ple-mode packed|layerwise]" >&2
      exit 2 ;;
  esac
done
if (( ! resume )) && [[ -e "$out_dir/metrics.jsonl" || -e "$out_dir/latest.pt" ]]; then
  echo "Output directory already contains training. Use OUT_DIR for a fresh run or --resume PATH." >&2
  exit 1
fi
trap 'code=$?; if (( code != 0 )); then printf "failed (exit %s)\n" "$code" >"$out_dir/status"; fi' EXIT

for reference in baselines/validation/val_l2.bin baselines/validation/tokenizer.json; do
  [[ -f "$reference" ]] || { echo "Missing frozen course reference: $reference" >&2; exit 1; }
done
if [[ ! -f "$data_dir/metadata.json" ]]; then
  printf '%s\n' preparing_data >"$out_dir/status"
  prepare_args=(--out-dir "$data_dir"
    --stage1-tokens "$stage1_tokens" --decay-tokens "$decay_tokens"
    --mix-start-tokens "$mix_start_tokens" --val-tokens 5000000
    --validation-reference baselines/validation/val_l2.bin
    --tokenizer-json baselines/validation/tokenizer.json)
  "$python_bin" -u prepare_data.py "${prepare_args[@]}" \
    2>&1 | tee -a "$out_dir/prepare.log"
fi
printf '%s\n' validating_data >"$out_dir/status"
CUDA_VISIBLE_DEVICES="" "$python_bin" -u train.py --data-dir "$data_dir" --validate-data-only \
  2>&1 | tee -a "$out_dir/prepare.log"
export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i "$gpu_id" --query-gpu=uuid --format=csv,noheader)"
printf '%s\n' waiting_for_gpu >"$out_dir/status"
while [[ -n "$(nvidia-smi -i "$gpu_id" --query-compute-apps=pid --format=csv,noheader)" ]]; do
  echo "$(date -Is) Waiting for GPU $gpu_id" >>"$out_dir/job.log"
  sleep 60
done
printf '%s\n' training >"$out_dir/status"
process_started_monotonic="$("$python_bin" -c 'import time; print(time.monotonic())')"
export MINIPLE_PROCESS_STARTED_MONOTONIC="$process_started_monotonic"
"$python_bin" -u train.py --data-dir "$data_dir" --out-dir "$out_dir" \
  --stage1-tokens "$stage1_tokens" --decay-tokens "$decay_tokens" \
  --mix-start-tokens "$mix_start_tokens" \
  --micro-batch 20 --grad-accum 4 --seq-len 2048 \
  --lr 6e-4 --muon-lr 8e-4 --warmup-tokens "$warmup_tokens" \
  --attn flash --loss-backend liger --dtype bf16 \
  --sampled-softmax pr360 --full-softmax-at-decay \
  --compile --compile-mode max-autotune-no-cudagraphs \
  --log-interval 10 --eval-interval 250 --eval-sequences 128 --save-interval 1000 --seed 1337 \
  "${stop_args[@]}" "${train_extra_args[@]}" 2>&1 | tee -a "$out_dir/train.log"
printf '%s\n' "$end_status" >"$out_dir/status"
