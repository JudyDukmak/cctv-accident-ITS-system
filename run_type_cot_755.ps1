# Stage 4b (chain of thought) extended to all 755 fold-1 clips, AMENDMENT_5 (results\type_vlm8b\AMENDMENT_5.txt).
# Synthetic only. Same model, loading (AMENDMENT_1-4), PROMPT_COT.txt, crop and greedy settings as the 150-clip run.
#  1. type_vlm8b_stage4b_amend5.py --full  (.venv-vlm, GPU; resumable) -> stage4b_answers_755.jsonl (starts with a byte
#     copy of the 150 answers; the other 605 appended), stage4b_sessions_755.jsonl
#     (seconds per clip and expected end logged after 20 clips and every 25; power checked every 50 clips)
#  2. type_vlm8b_stage4b_amend5.py --score (.venv-ml, CPU) -> stage4b_755_report.txt, stage4b_755_confusion.png, ...
#  3. results\type_vlm8b\STAGE4B_755_DONE.txt (or why it stopped), results\type_cot_755_status.txt,
#     then powercfg /change standby-timeout-ac 30.
# powercfg /change standby-timeout-ac 0 at the start. Each step waits while the laptop is on battery. Logs:
# results\run_log_type_cot_755_<step>.txt. Refuses to run if STAGE4B_755_DONE.txt or the status file exists. If the run
# stops part-way, the answers so far are kept; resume with the same python command (it skips the clips already done).
# Launch detached (path quoted, since Windows PowerShell 5.1 splits an unquoted path at the space in "Senior 2"):
#   Start-Process powershell -ArgumentList '-NoExit','-ExecutionPolicy','Bypass','-File','"<this file>"' -WorkingDirectory '<repo>'
$ErrorActionPreference = 'Continue'
$repo = 'C:\Users\ASUS\Documents\Uni\Senior 2\cctv-accident-ITS-system'
Set-Location $repo
$utf8 = New-Object System.Text.UTF8Encoding $false
$status = Join-Path $repo 'results\type_cot_755_status.txt'
$done = Join-Path $repo 'results\type_vlm8b\STAGE4B_755_DONE.txt'
function Get-UtcNow { (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ') }
function Add-LogLine($rel, $text) { [IO.File]::AppendAllText((Join-Path $repo $rel), $text + "`r`n", $utf8) }
function Write-Text($path, $lines) { [IO.File]::WriteAllText($path, ($lines -join "`r`n") + "`r`n", $utf8) }

foreach ($p in @($status, $done)) { if (Test-Path $p) { Write-Host "$p already exists; refusing to run"; exit 1 } }

powercfg /change standby-timeout-ac 0
$pc0 = $LASTEXITCODE
$env:HF_HUB_OFFLINE = '1'
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONUNBUFFERED = '1'
$script:codes = [ordered]@{}
$start = Get-UtcNow
Write-Host "$start run_type_cot_755.ps1 started (powercfg standby-timeout-ac 0: exit $pc0)"

function Wait-Mains($where) {
    while ($true) {
        $b = Get-CimInstance Win32_Battery | Select-Object -First 1
        if ($null -eq $b -or $b.BatteryStatus -eq 2) { return }
        Write-Host "$(Get-UtcNow) $where : ON BATTERY (BatteryStatus $($b.BatteryStatus), charge $($b.EstimatedChargeRemaining)%); next check in 60 s"
        Start-Sleep -Seconds 60
    }
}

function Invoke-Step($name, $venv, $pyArgs) {
    $logRel = "results\run_log_type_cot_755_$name.txt"
    Wait-Mains $name
    & (Join-Path $repo "$venv\Scripts\Activate.ps1")
    $py = (Get-Command python).Source
    Add-LogLine $logRel "command: $py $pyArgs   (venv $venv; cwd $repo; HF_HUB_OFFLINE=$env:HF_HUB_OFFLINE)"
    Add-LogLine $logRel "start: $(Get-UtcNow)"
    Write-Host "$(Get-UtcNow) $name started; log $logRel"
    cmd /c "python $pyArgs >> $logRel 2>&1"
    $code = $LASTEXITCODE
    Add-LogLine $logRel "exit $code"
    Add-LogLine $logRel "end: $(Get-UtcNow)"
    Write-Host "$(Get-UtcNow) $name finished, exit $code"
    $script:codes[$name] = $code
    if (Get-Command deactivate -ErrorAction SilentlyContinue) { deactivate }
}

$reason = ''
Invoke-Step 'full' '.venv-vlm' 'type_vlm8b_stage4b_amend5.py --full'
if ($script:codes['full'] -ne 0) {
    $reason = "STOPPED during the 755-clip run (exit $($script:codes['full'])); the answers so far are kept and the run is resumable (see results\run_log_type_cot_755_full.txt)"
    $script:codes['score'] = 'not run (run failed)'
} else {
    Invoke-Step 'score' '.venv-ml' 'type_vlm8b_stage4b_amend5.py --score'
    if ($script:codes['score'] -ne 0) { $reason = "scoring failed (exit $($script:codes['score'])); see results\run_log_type_cot_755_score.txt" }
}
$result = $(if ($reason -eq '') { 'exit 0' } else { $reason })
$ans = Join-Path $repo 'results\type_vlm8b\stage4b_answers_755.jsonl'
$nAns = $(if (Test-Path $ans) { (Get-Content $ans | Where-Object { $_.Trim() }).Count } else { 0 })
$l = @("STAGE 4b DONE ON ALL 755 FOLD-1 CLIPS (AMENDMENT_5; run_type_cot_755.ps1)", "start: $start", "end: $(Get-UtcNow)",
       "the 150 sample answers reused unchanged (stage4b_answers_150.jsonl); the other 605 clips run with the same settings",
       "exit code full: $($script:codes['full'])", "exit code score: $($script:codes['score'])",
       "answers in stage4b_answers_755.jsonl: $nAns / 755", "result: $result",
       "report: results\type_vlm8b\stage4b_755_report.txt (exists: $(Test-Path (Join-Path $repo 'results\type_vlm8b\stage4b_755_report.txt')))")
Write-Text $done $l
$ls = @("run_type_cot_755.ps1 STATUS", "start: $start", "end: $(Get-UtcNow)", "powercfg /change standby-timeout-ac 0 at start: exit $pc0")
foreach ($k in $script:codes.Keys) { $ls += "exit code ${k}: $($script:codes[$k])" }
$ls += "result: $result"
foreach ($r in @('results\type_vlm8b\stage4b_answers_755.jsonl', 'results\type_vlm8b\stage4b_755_report.txt',
                 'results\type_vlm8b\stage4b_755_confusion.png', 'results\type_vlm8b\stage4b_755_metrics.json',
                 'results\type_vlm8b\STAGE4B_755_DONE.txt')) {
    $ls += "  $r : $(if (Test-Path (Join-Path $repo $r)) { 'written' } else { 'missing' })"
}
powercfg /change standby-timeout-ac 30
$ls += "powercfg /change standby-timeout-ac 30: exit $LASTEXITCODE"
Write-Text $status $ls
Write-Host ($ls -join "`n")
Write-Host "Finished. This window stays open."
