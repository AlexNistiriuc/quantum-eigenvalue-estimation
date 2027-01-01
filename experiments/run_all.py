"""Run every experiment of the thesis (sections 4.11 to 4.13). Results go to experiments/out/."""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
(HERE / "out").mkdir(exist_ok=True)
for name in ["e1_eigenstates", "e2_resolution", "e345", "e6_10", "e11", "e11b"]:
    print(f"=== {name} ===", flush=True)
    subprocess.run([sys.executable, "-W", "ignore", str(HERE / f"{name}.py")], cwd=HERE, check=True)
