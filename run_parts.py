"""Every part of the figure, three at a time, each on one thread: python run_parts.py"""
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SCRIPT = str(Path(__file__).with_name("chunk08_losses.py"))
TARGETS = ("lognormal-sky", "turbulence-0", "turbulence-1")
subprocess.run([sys.executable, SCRIPT, "sky"], check=True)
parts = [(m, t, b) for m in ("measure", "common") for b in ("torch", "jax") for t in TARGETS]


def run(part):
    done = subprocess.run([sys.executable, SCRIPT, *part], capture_output=True, text=True)
    print(*part, "exit", done.returncode, done.stdout.strip().splitlines()[-1:], done.stderr[-300:] if done.returncode else "", flush=True)
    return done.returncode


with ThreadPoolExecutor(3) as pool:
    sys.exit(max(pool.map(run, parts)))
