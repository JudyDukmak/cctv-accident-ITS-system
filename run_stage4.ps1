# Stage 4 of the type experiment (results\type_vlm8b\STAGE4_PLAN.txt), 4a ONLY: run 4a, then its scoring, then write
# results\type_vlm8b\STAGE4_DONE.txt (end time, exit codes). 4b is POSTPONED: its smoke test ran out of GPU memory twice
# (attempt 1 and retry 1; see results\type_vlm8b\STAGE4_NOTE_oom.txt). Logs: results\type_vlm8b\run_log_stage4_*.txt.
# Synthetic only. The 4a run is resumable: rerunning skips clips already in stage4a_scores.jsonl. Launch detached with:
#   Start-Process powershell -ArgumentList '-NoExit','-ExecutionPolicy','Bypass','-File','<this file>' -WorkingDirectory '<repo>'
$ErrorActionPreference = 'Continue'
$repo = 'C:\Users\ASUS\Documents\Uni\Senior 2\cctv-accident-ITS-system'
Set-Location $repo
$outRel = 'results\type_vlm8b'
$done = Join-Path $repo "$outRel\STAGE4_DONE.txt"
$utf8 = New-Object System.Text.UTF8Encoding $false
function Get-UtcNow { (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ') }
function Add-LogLine($rel, $text) { [IO.File]::AppendAllText((Join-Path $repo $rel), $text + "`r`n", $utf8) }

if (Test-Path $done) { Write-Host "STAGE4_DONE.txt already exists; refusing to run"; exit 1 }

$env:HF_HUB_OFFLINE = '1'
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONUNBUFFERED = '1'
# As decided by the user (STAGE4_NOTE_oom.txt); not supported by this Windows PyTorch build, so it has no effect.
$env:PYTORCH_ALLOC_CONF = 'expandable_segments:True'
$script:codes = [ordered]@{}
$start = Get-UtcNow

function Invoke-Step($name, $venv, $pyArgs, $logRel) {
    & (Join-Path $repo "$venv\Scripts\Activate.ps1")
    $py = (Get-Command python).Source
    Add-LogLine $logRel "command: $py $pyArgs   (venv $venv; HF_HUB_OFFLINE=$env:HF_HUB_OFFLINE; PYTORCH_ALLOC_CONF=$env:PYTORCH_ALLOC_CONF)"
    Add-LogLine $logRel "start: $(Get-UtcNow)"
    Write-Host "$(Get-UtcNow) $name started; log $logRel"
    cmd /c "python $pyArgs >> $logRel 2>&1"
    $code = $LASTEXITCODE
    Add-LogLine $logRel "exit $code"
    Write-Host "$(Get-UtcNow) $name finished, exit $code"
    $script:codes[$name] = $code
    if (Get-Command deactivate -ErrorAction SilentlyContinue) { deactivate }
}

Invoke-Step '4a_run' '.venv-vlm' 'type_vlm8b_stage4a_run.py' "$outRel\run_log_stage4_a_run.txt"
Invoke-Step 'score_a' '.venv-ml' 'type_vlm8b_stage4_score.py --part a' "$outRel\run_log_stage4_score_a.txt"

$lines = @("STAGE 4 DONE (run_stage4.ps1, 4a only)", "start: $start", "end: $(Get-UtcNow)")
foreach ($k in $script:codes.Keys) { $lines += "exit code ${k}: $($script:codes[$k])" }
$lines += "4b NOT RUN (postponed): its smoke test ran out of GPU memory twice (attempt 1 and retry 1: 'Tried to allocate 1.16 GiB', 799 MiB free; see STAGE4_NOTE_oom.txt). No other fix was tried, as decided by the user."
[IO.File]::WriteAllText($done, ($lines -join "`r`n") + "`r`n", $utf8)
Write-Host ($lines -join "`n")
Write-Host "Stage 4 (4a only) finished. This window stays open."
