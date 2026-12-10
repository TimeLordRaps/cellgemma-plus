# Full handoff: kill agent model -> run benchmark (CellGemma+ only) -> restart agent model
# Stock CellGemma and CellSim are loaded from cache; only CellGemma+ Pillar I runs on GPU.

$LogFile = "E:\models\benchmarks\pie_replogle\benchmark_handoff.log"

function Log($msg) {
    $ts = Get-Date -Format "HH:mm:ss"
    "[$ts] $msg" | Out-File $LogFile -Append -Encoding utf8
}

Log "=== Model handoff: CellGemma+ benchmark runner ==="

# Step 1: Kill llama-server to free GPU
Log "Step 1: Kill llama-server"
$procs = Get-Process -Name "llama-server" -ErrorAction SilentlyContinue
if ($procs) {
    foreach ($p in $procs) {
        Log "  Killing PID $($p.Id)"
        Stop-Process -Id $p.Id -Force
    }
    Start-Sleep -Seconds 10
    Log "  Killed all llama-server processes"
} else {
    Log "  No llama-server found (GPU may already be free)"
}

# Step 2: Verify GPU
Log "Step 2: Check GPU"
$gpuCheck = python -c "import torch; print('CUDA:', torch.cuda.is_available()); print('Free:', torch.cuda.mem_get_info(0)[0]//1024**3, 'GB') if torch.cuda.is_available() else print('NO GPU')" 2>&1
Log "  $gpuCheck"

# Step 3: Run benchmark (Stock and CellSim load from cache, only CellGemma+ needs GPU)
Log "Step 3: Run unified head-to-head benchmark"
Set-Location -Path "E:\cellgemma-plus"
$env:UNIFIED_H2H_OUT = "E:\models\benchmarks\pie_replogle\unified_head_to_head_v2.json"
$env:FAIR_HEAD_TO_HEAD_OUT = "E:\models\benchmarks\pie_replogle\fair_head_to_head.json"
python scripts\unified_head_to_head.py --max-knockdowns 138 2>&1 | ForEach-Object {
    Log $_
}
$benchExit = $LASTEXITCODE
Log "  Benchmark exit code: $benchExit"

# Step 4: Restart the agent model
Log "Step 4: Restart agent model (llama-server)"
$llamaPath = "C:\Users\tyler\Local-Model-Harness\runtime\qwen4-b12995\llama-server.exe"
$modelPath = "E:\models\Qwen4-GSQ-RCO-IQ3_XXS\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
$jinjaPath = "E:\models\qwen4-35b-a3b-official-compat.jinja"
$mmprojPath = "E:\models\Qwen4-GSQ-RCO-IQ3_XXS\mmproj-Qwen4-35B-A3B-BF16.gguf"
$slotCache = "C:\Users\tyler\Local-Model-Harness\studio-slot-cache"

if (Test-Path $llamaPath) {
    Log "  Starting llama-server..."
    Start-Process -FilePath $llamaPath -ArgumentList @(
        "-m", $modelPath,
        "--alias", "songwriter-qwen4-35b-a3b-gsq-rco",
        "--host", "127.0.0.1",
        "--port", "8077",
        "--jinja",
        "-c", "1048576",
        "--load-mode", "none",
        "--fit", "on",
        "--fit-target", "2048",
        "-np", "1",
        "--cache-type-k", "q4_0",
        "--cache-type-v", "q4_0",
        "-fa", "on",
        "--no-context-shift",
        "--webui",
        "--fit-ctx", "1048576",
        "--chat-template-file", $jinjaPath,
        "--mmproj", $mmprojPath,
        "--image-min-tokens", "1024",
        "--slot-save-path", $slotCache
    ) -WindowStyle Hidden
    Log "  llama-server restarted"
} else {
    Log "  WARNING: llama-server not found at $llamaPath"
}

Log "=== Handoff complete ==="
Log "Benchmark results: E:\models\benchmarks\pie_replogle\unified_head_to_head_v2.json"
