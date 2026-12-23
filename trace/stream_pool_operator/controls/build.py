"""Compile the fixed-shape 910B2 controls in an isolated CANN 9.1.0 environment."""

import subprocess
import sys

if __name__ == "__main__":
    source, output, _ = sys.argv[1:]
    subprocess.run([
        "bisheng", "-x", "asc", "--npu-arch=dav-2201", "--cce-aicore-only",
        "-std=c++17", "-O2", "-c", source, "-o", output,
    ], check=True)
