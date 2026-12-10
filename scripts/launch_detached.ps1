# Launch the benchmark handoff as a fully independent process.
# Uses Start-Process with -WindowStyle Hidden so it survives the agent session.
Start-Process powershell -ArgumentList "-ExecutionPolicy Bypass -File E:\cellgemma-plus\scripts\run_benchmark_and_restart.ps1" -WindowStyle Hidden
Write-Host "Benchmark launched as independent process. Check E:\models\benchmarks\pie_replogle\benchmark_handoff.log for progress."
