# Detached benchmark runner: kills llama-server, waits for GPU, runs benchmark.
# This script is launched detached so it survives the agent session ending.

$LogFile = "E:\models\benchmarks\pie_replogle\benchmark_run.log"

"=== Benchmark started at $(Get-Date) ===" | Out-File $LogFile

# Step 1: Kill all llama-server processes
"Step 1: Kill llama-server to free GPU" | Out-File $LogFile -Append
$procs = Get-Process -Name "llama-server" -ErrorAction SilentlyContinue
if ($procs) {
    foreach ($p in $procs) {
        "  Killing PID $($p.Id)" | Out-File $LogFile -Append
        Stop-Process -Id $p.Id -Force
    }
    Start-Sleep -Seconds 10
} else {
    "  No llama-server found" | Out-File $LogFile -Append
}

# Step 2: Verify GPU
"Step 2: Check GPU" | Out-File $LogFile -Append
$gpuCheck = python -c "import torch; print('CUDA:', torch.cuda.is_available()); print('Free:', torch.cuda.mem_get_info(0)[0]//1024**3, 'GB') if torch.cuda.is_available() else print('NO GPU')" 2>&1
$gpuCheck | Out-File $LogFile -Append

# Step 3: Run benchmark
"Step 3: Run benchmark" | Out-File $LogFile -Append
Set-Location -Path "E:\cellgemma-plus"
$env:UNIFIED_H2H_OUT = "E:\models\benchmarks\pie_replogle\unified_head_to_head_v2.json"
python scripts\unified_head_to_head.py --max-knockdowns 138 2>&1 | Out-File $LogFile -Append
$exitCode = $LASTEXITCODE

"=== Done at $(Get-Date) (exit code: $exitCode) ===" | Out-File $LogFile -Append
