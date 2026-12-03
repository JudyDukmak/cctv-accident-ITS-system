# Type option 4, Part B (results\type_motion\PLAN.txt): waits until results\type_vlm8b\STAGE4_DONE.txt exists
# (checks every 5 minutes), then with .venv-ml runs type_motion_track.py on the GPU for the 755 fold-1 window-A clips
# (resumable: rerunning skips clips already in tracks.jsonl), then type_motion_score.py --part b (track_report.txt),
# then writes results\type_motion\DONE.txt (start, end, exit codes). Logs: results\type_motion\run_log_track.txt and
# run_log_track_score.txt. Synthetic only. Refuses to run if DONE.txt exists. Launch detached with (path quoted, since
# Windows PowerShell 5.1 splits an unquoted path at the space in "Senior 2"):
#   Start-Process powershell -ArgumentList '-NoExit','-ExecutionPolicy','Bypass','-File','"<this file>"' -WorkingDirectory '<repo>'
$ErrorActionPreference = 'Continue'
$repo = 'C:\Users\ASUS\Documents\Uni\Senior 2\cctv-accident-ITS-system'
Set-Location $repo
$outRel = 'results\type_motion'
$done = Join-Path $repo "$outRel\DONE.txt"
$gate = Join-Path $repo 'results\type_vlm8b\STAGE4_DONE.txt'
$utf8 = New-Object System.Text.UTF8Encoding $false
function Get-UtcNow { (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ') }
function Add-LogLine($rel, $text) { [IO.File]::AppendAllText((Join-Path $repo $rel), $text + "`r`n", $utf8) }

if (Test-Path $done) { Write-Host "DONE.txt already exists; refusing to run"; exit 1 }

$env:HF_HUB_OFFLINE = '1'
$env:YOLO_OFFLINE = '1'
$env:YOLO_AUTOINSTALL = 'False'
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONUNBUFFERED = '1'
$script:codes = [ordered]@{}
$launched = Get-UtcNow

Write-Host "$launched waiting for $gate (checked every 5 minutes)"
while (-not (Test-Path $gate)) {
    Write-Host "$(Get-UtcNow) STAGE4_DONE.txt not there yet; next check in 5 minutes"
    Start-Sleep -Seconds 300
}
$start = Get-UtcNow
Write-Host "$start STAGE4_DONE.txt found; starting"

function Invoke-Step($name, $pyArgs, $logRel) {
    & (Join-Path $repo '.venv-ml\Scripts\Activate.ps1')
    $py = (Get-Command python).Source
    Add-LogLine $logRel "command: $py $pyArgs   (venv .venv-ml; cwd $repo; YOLO_OFFLINE=$env:YOLO_OFFLINE; YOLO_AUTOINSTALL=$env:YOLO_AUTOINSTALL)"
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

Invoke-Step 'track' 'type_motion_track.py' "$outRel\run_log_track.txt"
if ($script:codes['track'] -eq 0) {
    Invoke-Step 'score_b' 'type_motion_score.py --part b' "$outRel\run_log_track_score.txt"
} else {
    $script:codes['score_b'] = 'not run (track step failed)'
}

$lines = @("TYPE OPTION 4 PART B DONE (run_motion.ps1)", "launched: $launched", "start (STAGE4_DONE.txt found): $start", "end: $(Get-UtcNow)")
foreach ($k in $script:codes.Keys) { $lines += "exit code ${k}: $($script:codes[$k])" }
[IO.File]::WriteAllText($done, ($lines -join "`r`n") + "`r`n", $utf8)
Write-Host ($lines -join "`n")
Write-Host "Part B finished. This window stays open."
