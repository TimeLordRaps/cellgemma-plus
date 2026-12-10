"""Kill the llama-server, run the unified benchmark on GPU, then report results.

This is the model residency handoff:
1. Kill the running llama-server (the agent model) to free GPU memory.
2. Run the unified head-to-head benchmark (loads cellgemma-e4b onto GPU).
3. Print results and save to JSON.

After this completes, the user needs to restart the agent (llama-server) manually
or via their usual workflow. The benchmark results are cached and resumable.
"""

import subprocess
import sys
import time
import os

def main():
    # Step 1: Find and kill llama-server
    print("=== Step 1: Unload agent model from GPU ===")
    result = subprocess.run(
        ["tasklist", "/FI", "IMAGENAME eq llama-server.exe", "/FO", "CSV", "/NH"],
        capture_output=True, text=True
    )
    lines = [l for l in result.stdout.strip().split("\n") if l]
    pids = []
    for line in lines:
        parts = line.split(",")
        if len(parts) >= 2:
            pid = parts[1].strip('"')
            if pid.isdigit():
                pids.append(int(pid))

    if pids:
        print(f"Found llama-server PIDs: {pids}")
        for pid in pids:
            print(f"  Killing PID {pid}...")
            subprocess.run(["taskkill", "/PID", str(pid), "/F"], capture_output=True)
        # Wait for GPU memory to be released
        print("  Waiting 5 seconds for GPU memory release...")
        time.sleep(5)
    else:
        print("  No llama-server process found (may already be unloaded)")

    # Verify GPU is available
    print("\n=== Step 2: Verify GPU ===")
    import torch
    print(f"  CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        free, total = torch.cuda.mem_get_info(0)
        print(f"  Free memory: {free / 1024**3:.1f} GB / {total / 1024**3:.1f} GB")
    else:
        print("  ERROR: CUDA not available after killing llama-server")
        print("  The benchmark cannot run without GPU")
        sys.exit(1)

    # Step 3: Run the benchmark
    print("\n=== Step 3: Run unified head-to-head benchmark ===")
    script = os.path.join(os.path.dirname(__file__), "unified_head_to_head.py")
    exit_code = subprocess.call(
        [sys.executable, script, "--max-knockdowns", "138"],
        cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    )

    if exit_code != 0:
        print(f"\nBenchmark exited with code {exit_code}")
        print("Results may be partially cached and resumable on next run.")
    else:
        print("\nBenchmark completed successfully.")

    print("\n=== Step 4: Done ===")
    print("The agent model (llama-server) has been killed.")
    print("Restart your agent workflow to resume.")
    print("Benchmark results are in: E:\\models\\benchmarks\\pie_replogle\\unified_head_to_head.json")


if __name__ == "__main__":
    main()
