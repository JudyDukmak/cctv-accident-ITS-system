# ONE-TIME REAL CASCADE RUN, as results\real_cascade\PLAN.txt (sha256 in PLAN_SHA256.txt; checked by run_cascade.py).
# Refuses to start unless results\real_cascade\APPROVED.txt exists (created by the user only; no script creates it),
# and refuses if results\real_cascade\run\DONE.txt exists (the run is made once).
#  1 place   .venv-vlm  run_cascade.py --run (QLoRA epoch 1 on window A around the Classifier seed-0 t-hat)
#  2 motion  .venv-ml   run_cascade.py --type --type-source motion_v1         (PRIMARY type row)
#  3 vlmcal  .venv-vlm  run_cascade.py --type --type-source vlm8b_calibrated  (secondary)
#  4 vlmcot  .venv-vlm  run_cascade.py --type --type-source vlm8b_cot         (secondary)
#  5 score   .venv-ml   run_cascade.py --score-rows (real labels read only here) -> run\score.json, run\report.txt
# A step starts only if the previous one exited 0. A python step stopped on battery (exit 4) is resumed (it skips the
# clips already written) once the laptop is on mains again, at most 20 times. powercfg standby 0 at the start, 30 at
# the end. Logs: results\real_cascade\run\run_log_<step>.txt; status: results\real_cascade\run\DONE.txt.
# Launch (path quoted, since Windows PowerShell 5.1 splits an unquoted path at the space in "Senior 2"):
#   Start-Process powershell -ArgumentList '-NoExit','-ExecutionPolicy','Bypass','-File','"<this file>"' -WorkingDirectory '<repo>'
$ErrorActionPreference = 'Continue'
$repo = 'C:\Users\ASUS\Documents\Uni\Senior 2\cctv-accident-ITS-system'
Set-Location $repo
$utf8 = New-Object System.Text.UTF8Encoding $false
$run = Join-Path $repo 'results\real_cascade\run'
$done = Join-Path $run 'DONE.txt'
$approved = Join-Path $repo 'results\real_cascade\APPROVED.txt'
function Get-UtcNow { (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ') }
if (-not (Test-Path $approved)) { Write-Host "$approved not found; real mode is locked. Nothing was run."; exit 1 }
if (Test-Path $done) { Write-Host "$done exists; the real run is made once. Refusing."; exit 1 }
New-Item -ItemType Directory -Force $run | Out-Null
function Add-LogLine($rel, $text) { [IO.File]::AppendAllText((Join-Path $repo $rel), $text + "`r`n", $utf8) }

powercfg /change standby-timeout-ac 0
$pc0 = $LASTEXITCODE
$env:HF_HUB_OFFLINE = '1'
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONUNBUFFERED = '1'
$start = Get-UtcNow
Write-Host "$start run_real_cascade.ps1 started (powercfg standby-timeout-ac 0: exit $pc0)"
$codes = [ordered]@{}

function Wait-Mains($where) {
    while ($true) {
        $b = Get-CimInstance Win32_Battery | Select-Object -First 1
        if ($null -eq $b -or $b.BatteryStatus -eq 2) { return }
        Write-Host "$(Get-UtcNow) $where : ON BATTERY (BatteryStatus $($b.BatteryStatus), charge $($b.EstimatedChargeRemaining)%); next check in 60 s"
        Start-Sleep -Seconds 60
    }
}

function Invoke-Step($name, $venv, $pyArgs) {
    $logRel = "results\real_cascade\run\run_log_$name.txt"
    $py = "$venv\Scripts\python.exe"  # relative to the repo (cwd): no space in the path given to cmd
    for ($try = 1; $try -le 20; $try++) {
        Wait-Mains $name
        Add-LogLine $logRel "command: $py $pyArgs   (cwd $repo; HF_HUB_OFFLINE=$env:HF_HUB_OFFLINE; attempt $try)"
        Add-LogLine $logRel "start: $(Get-UtcNow)"
        Write-Host "$(Get-UtcNow) $name started (attempt $try); log $logRel"
        cmd /c "$py -u $pyArgs >> $logRel 2>&1"
        $code = $LASTEXITCODE
        Add-LogLine $logRel "exit $code"
        Add-LogLine $logRel "end: $(Get-UtcNow)"
        Write-Host "$(Get-UtcNow) $name finished, exit $code"
        if ($code -ne 4) { break }
    }
    $script:codes[$name] = $code
    return $code
}

$steps = @(
    @('place', '.venv-vlm', 'run_cascade.py --run --data real --clips real_test_set.csv --pred 0=results\real_test\predictions\C_cctv_seed0\clip_predictions.csv --path-col rgb_path --t-col t_hat --type-source qlora --out results\real_cascade\run --frames-dir cache\real_cascade_v1'),
    @('motion', '.venv-ml', 'run_cascade.py --type --type-source motion_v1 --data real --out results\real_cascade\run'),
    @('vlmcal', '.venv-vlm', 'run_cascade.py --type --type-source vlm8b_calibrated --data real --out results\real_cascade\run'),
    @('vlmcot', '.venv-vlm', 'run_cascade.py --type --type-source vlm8b_cot --data real --out results\real_cascade\run'),
    @('score', '.venv-ml', 'run_cascade.py --score-rows --data real --out results\real_cascade\run'))
$result = 'exit 0'
foreach ($s in $steps) {
    $c = Invoke-Step $s[0] $s[1] $s[2]
    if ($c -ne 0) { $result = "STOPPED at step $($s[0]) (exit $c); outputs so far kept; every step is resumable (see results\real_cascade\run\run_log_$($s[0]).txt)"; break }
}
$l = @("REAL CASCADE RUN (run_real_cascade.ps1; results\real_cascade\PLAN.txt)", "start: $start", "end: $(Get-UtcNow)",
       "powercfg /change standby-timeout-ac 0 at start: exit $pc0")
foreach ($k in $codes.Keys) { $l += "exit code ${k}: $($codes[$k])" }
$l += "result: $result"
foreach ($f in @('predictions.csv', 'type_motion_v1.csv', 'type_vlm8b_calibrated.csv', 'type_vlm8b_cot.csv', 'score.json', 'report.txt')) {
    $l += "  results\real_cascade\run\$f : $(if (Test-Path (Join-Path $run $f)) { 'written' } else { 'missing' })"
}
powercfg /change standby-timeout-ac 30
$l += "powercfg /change standby-timeout-ac 30: exit $LASTEXITCODE"
if ($result -eq 'exit 0') { [IO.File]::WriteAllText($done, ($l -join "`r`n") + "`r`n", $utf8) }
else { [IO.File]::AppendAllText((Join-Path $run 'STOPPED.txt'), ($l -join "`r`n") + "`r`n`r`n", $utf8) }
Write-Host ($l -join "`n")
Write-Host "Finished. This window stays open."
