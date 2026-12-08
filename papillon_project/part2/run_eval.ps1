# Usage (PowerShell, venv active, tunnel open):  .\part2\run_eval.ps1 base   |   .\part2\run_eval.ps1 sft
# Set $env:OPENAI_API_KEY first. Add -Limit 5 for a smoke test.
param([Parameter(Mandatory=$true)][ValidateSet("base","sft")]$Which, [int]$Limit = 0)
$data = ".\PAPILLON\pupa\PUPA_TNB.csv"
$out  = if ($Limit -gt 0) { "results_smoke" } else { "results" }
$common = @("--repo",".\PAPILLON","--data_file",$data,"--openai_model","openai/gpt-4o-mini","--api_base","https://aicredits.in/v1","--out_dir",$out)
if ($Limit -gt 0) { $common += @("--limit",$Limit) }
if ($Which -eq "base") {
  python part2\eval_papillon_exact.py @common --system_name paper_opt --local_model_name llama31-8b-base --prompt_file ORIGINAL_LLAMA31_8B
  python part2\eval_papillon_exact.py @common --system_name zeroshot  --local_model_name llama31-8b-base --prompt_file NONE
} else {
  python part2\eval_papillon_exact.py @common --system_name sft_v1 --local_model_name papillon-sft-v1 --prompt_file NONE
  if ($Limit -eq 0) { python part2\compare_systems.py --results_dir results --baseline paper_opt --systems paper_opt zeroshot sft_v1 }
}
