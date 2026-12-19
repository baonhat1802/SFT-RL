#!/bin/bash
# Chạy TRÊN VM. Chấm baseline 3B đợt molab (curated, seed 1) theo Protocol A: eval_bridge, nhiệt độ 0,6, n = 4, @512 và @2048.
#   sftrl = SFT 3 epoch -> gộp -> GRPO 1 epoch (adapter r64 đặt trên merged_bf16 của SFT)
#   sft   = merged_bf16 của SFT, không adapter (đối chiếu với 12,7 của phase 1)
set -uo pipefail
PY=$HOME/miniconda3/envs/capstone/bin/python
export HF_HOME=$HOME/hf PYTHONPATH=$HOME/capstone/code TOKENIZERS_PARALLELISM=false
cd $HOME/capstone
OUT=runs/eval_molab; mkdir -p $OUT
echo "=== $(date -u +%T) download"
SFT=$($PY -c "from huggingface_hub import snapshot_download as s; print(s('PhuQuy23TNT1/capstone-curated-sft-seed1', allow_patterns=['merged_bf16/*']))")/merged_bf16
AD=$($PY -c "from huggingface_hub import snapshot_download as s; print(s('PhuQuy23TNT1/capstone-curated-sft_rl-seed1', allow_patterns=['final_adapter/*']))")/final_adapter
ls $SFT/config.json $AD/adapter_config.json || { echo "FAIL download"; exit 1; }
run() {  # tên, trần, đối số model
  local name=$1 T=$2; shift 2
  echo "=== $(date -u +%T) eval $name @$T"
  $PY -m beat.eval_bridge "$@" --max-tokens $T --n 4 --out $OUT/${name}_$T > $OUT/${name}_$T.log 2>&1 \
    || { echo "FAIL $name @$T"; tail -20 $OUT/${name}_$T.log; return 1; }
  grep RESULT $OUT/${name}_$T.log | tail -1
}
run sftrl 512  --model $SFT --adapter $AD --max-lora-rank 64
run sftrl 2048 --model $SFT --adapter $AD --max-lora-rank 64
run sft   512  --model $SFT
run sft   2048 --model $SFT
echo "EVAL_DONE $(date -u +%T)"
