#!/bin/bash
# usage: [PROMPT=NONE] [NAME=sft_v1_plain] LOCAL_HOST=<gpu node> bash part2/run_eval.sh base|sft [limit]
W=$1; LIM=${2:-0}; HOST=${LOCAL_HOST:-127.0.0.1}; PROMPT=${PROMPT:-ORIGINAL_LLAMA31_8B}; NAME=${NAME:-sft_v1}
OUT=results; [ "$LIM" != "0" ] && OUT=results_smoke
C=(--repo ./PAPILLON --data_file ./PAPILLON/pupa/PUPA_TNB.csv --openai_model openai/gpt-4o-mini --api_base https://aicredits.in/v1 --out_dir $OUT --local_host $HOST --prompt_file $PROMPT)
[ "$LIM" != "0" ] && C+=(--limit $LIM)
if [ "$W" = base ]; then
  python part2/eval_papillon_exact.py "${C[@]}" --system_name paper_opt --local_model_name llama31-8b-base --prompt_file ORIGINAL_LLAMA31_8B
else
  python part2/eval_papillon_exact.py "${C[@]}" --system_name $NAME --local_model_name papillon-sft-v1
fi
