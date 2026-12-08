# What is left to do (data creation is already DONE and cleaned)

Folder layout (this zip):
    papillon_project\
        part2\       scripts
        sft_dspy\    READY training data (train.jsonl 678 rows, val.jsonl 100 rows)
Do everything from inside `papillon_project\`. Replace YOUR_USER with your cluster username.

## 0. Two edits (1 min)
In `part2\train.sbatch` and `part2\serve_vllm.sbatch` replace `YOUR_ACCOUNT` with your Slurm account (or delete that line).

## 1. Laptop setup (once) - PowerShell
```powershell
cd papillon_project
git clone https://github.com/Columbia-NLP-Lab/PAPILLON.git
python -m venv .venv-eval
.\.venv-eval\Scripts\activate
pip install --no-deps dspy==2.5.35
pip install -r part2\requirements_eval.txt
pip install -U huggingface_hub
$env:PYTHONUTF8 = "1"
```
Use Python 3.10-3.12 (3.13 is untested for the eval part).

## 2. Model download + copy to cluster
```powershell
huggingface-cli login
huggingface-cli download meta-llama/Llama-3.1-8B-Instruct --local-dir .\Llama-3.1-8B-Instruct
ssh YOUR_USER@10.100.71.161 "mkdir -p ~/papillon/models ~/papillon/data"
scp -r .\Llama-3.1-8B-Instruct YOUR_USER@10.100.71.161:~/papillon/models/
scp -r .\sft_dspy YOUR_USER@10.100.71.161:~/papillon/data/
scp part2\train_lora.py part2\train.sbatch part2\serve_vllm.sbatch YOUR_USER@10.100.71.161:~/papillon/
```
(Llama-3.1 licence must be accepted on huggingface.co first.)

## 3. Check cluster packages (once)
```bash
ssh YOUR_USER@10.100.71.161
module load anaconda3-2025-12-2; source /apps/compilers/anaconda3-2025-12-2/etc/profile.d/conda.sh; conda activate pytorch
python -c "import torch, transformers, peft, accelerate, vllm; print('all ok', torch.version.cuda)"
```
Missing package -> `pip install peft accelerate`. Otherwise send me the error.

## 4. Train (cluster)
```bash
cd ~/papillon
sbatch --export=ALL,MODEL_PATH=$HOME/papillon/models/Llama-3.1-8B-Instruct,DATA_DIR=$HOME/papillon/data/sft_dspy,OUT_DIR=$HOME/papillon/runs/sft_v1 train.sbatch
squeue -u $USER
```
Wait until the job leaves `squeue`, then `tail train-<JOBID>.out` must end with `merged model saved`.

## 5. Evaluate base model
Cluster:
```bash
cd ~/papillon
sbatch --export=ALL,MODEL_PATH=$HOME/papillon/models/Llama-3.1-8B-Instruct,SERVED_NAME=llama31-8b-base serve_vllm.sbatch
squeue -u $USER        # note NODELIST
tail serve-<JOBID>.out # wait for "Application startup complete"
```
Laptop window 1 (leave open):
```powershell
ssh -N -L 8000:<NODE_NAME>:8000 YOUR_USER@10.100.71.161
```
Laptop window 2:
```powershell
cd papillon_project; .\.venv-eval\Scripts\activate; $env:PYTHONUTF8 = "1"
$env:OPENAI_API_KEY = "your_aicredits_key"
.\part2\run_eval.ps1 base -Limit 5     # smoke test
.\part2\run_eval.ps1 base              # full run (rerun same command if it stops)
```

## 6. Evaluate fine-tuned model
Cluster:
```bash
scancel <BASE_JOBID>
cd ~/papillon
sbatch --export=ALL,MODEL_PATH=$HOME/papillon/runs/sft_v1/merged,SERVED_NAME=papillon-sft-v1 serve_vllm.sbatch
tail serve-<NEW_JOBID>.out   # wait for "Application startup complete"
```
Laptop: Ctrl+C window 1, reopen the tunnel with the NEW node name, then in window 2:
```powershell
.\part2\run_eval.ps1 sft
```
Prints the comparison table. Finally `scancel` the server job.

## 7. Read results
`results\<system>\summary.json`: check `row_status_counts` (few `pipeline_failed`, similar across systems) and
`quality_x100_failures_count_as_0`. A difference counts only if compare_systems says "CI excludes 0".
Note: your teacher outputs average 1.8x longer than the original answers, and gpt-4o-mini as judge tends to favour longer
answers, so a quality gain for sft_v1 may partly be verbosity. `summary.json` has `mean_output_chars` to check this.

## Troubleshooting
- `PREFLIGHT FAILED`: tunnel closed / server not ready / wrong node / wrong API key.
- `unbound variable` in a Slurm log: old sbatch files.
