@echo off
echo === Unified Head-to-Head Benchmark Runner ===
echo.

echo Step 1: Kill llama-server to free GPU
for /f "skip=1 tokens=1" %%p in ('wmic process where "name='llama-server.exe'" get processid /value 2^>nul') do (
    if not "%%p"=="" (
        for /f "tokens=*" %%q in ("%%p") do (
            echo   Killing PID %%q
            taskkill /PID %%q /F
        )
    )
)

REM Also try the simpler approach
for /f "tokens=2 delims=," %%p in ('tasklist /FI "IMAGENAME eq llama-server.exe" /FO CSV /NH 2^>nul ^| findstr "llama"') do (
    set CLEAN=%%p
    set CLEAN=!CLEAN:"=!
    echo   taskkill PID !CLEAN!
    taskkill /PID !CLEAN! /F 2>nul
)

echo Step 2: Wait for GPU memory release
timeout /t 8 /nobreak >nul

echo Step 3: Check GPU
python -c "import torch; print('CUDA:', torch.cuda.is_available()); print('Free:', torch.cuda.mem_get_info(0)[0]//1024**3, 'GB') if torch.cuda.is_available() else print('NO GPU')"

echo Step 4: Run benchmark
cd /d E:\cellgemma-plus
python scripts\unified_head_to_head.py --max-knockdowns 138

echo.
echo === Done ===
echo Results: E:\models\benchmarks\pie_replogle\unified_head_to_head.json
pause
