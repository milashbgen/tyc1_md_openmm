import subprocess
import sys

VARIANT = "wt"       # Change to "mut_A33A" for the mutant
START_CHUNK = 0      # Change to next chunk index when starting a new batch
NUM_CHUNKS = 4       # 4 chunks x 5 ns = 20 ns per cloud run (safe per session)

for idx in range(START_CHUNK, START_CHUNK + NUM_CHUNKS):
    print(f"\n=== Starting {VARIANT} | chunk {idx} ===")
    env = dict(**__import__("os").environ)
    env["TYC1_VARIANT"] = VARIANT
    env["TYC1_CHUNK_INDEX"] = str(idx)
    res = subprocess.run([sys.executable, "run_md_chunk.py"], env=env)
    if res.returncode != 0:
        print(f"Stopped at chunk {idx} with exit code {res.returncode}")
        sys.exit(res.returncode)

print(f"\n=== Finished {NUM_CHUNKS} chunks ({START_CHUNK} to {START_CHUNK + NUM_CHUNKS - 1}) ===")
