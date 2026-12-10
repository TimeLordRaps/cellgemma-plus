# LLM sign prior handoff: kill agent model -> run sign probes -> restart agent model
# The probe runs 138 short 30-token generations (~10 min total), then builds
# signed operators and scores on CPU.

$LogFile = "E:\models\benchmarks\pie_replogle\sign_prior_handoff.log"

function Log($msg) {
    $ts = Get-Date -Format "HH:mm:ss"
    "[$ts] $msg" | Out-File $LogFile -Append -Encoding utf8
}

Log "=== LLM sign prior handoff ==="

# Step 1: Kill llama-server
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
    Log "  No llama-server found"
}

# Step 2: Verify GPU
Log "Step 2: Check GPU"
$gpuCheck = python -c "import torch; print('CUDA:', torch.cuda.is_available()); print('Free:', torch.cuda.mem_get_info(0)[0]//1024**3, 'GB') if torch.cuda.is_available() else print('NO GPU')" 2>&1
Log "  $gpuCheck"

# Step 3: Run sign probes
Log "Step 3: Run LLM sign priors"
Set-Location -Path "E:\cellgemma-plus"
python scripts\cellsim_llm_sign_priors.py 2>&1 | ForEach-Object {
    Log $_
}
$benchExit = $LASTEXITCODE
Log "  Exit code: $benchExit"

# Step 4: Restart agent model
Log "Step 4: Restart agent model"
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
    Log "  WARNING: llama-server not found"
}

Log "=== Handoff complete ==="
Log "Results: E:\models\benchmarks\pie_replogle\cellsim_llm_sign_priors.json"
