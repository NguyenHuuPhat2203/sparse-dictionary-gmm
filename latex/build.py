"""Build Data-Mining-Report.pdf (xelatex, bibtex, xelatex x2).

MiKTeX aborts when a PATH entry is a file instead of a directory (e.g. `...\\bash.exe`), which some
shells add; such entries are dropped before calling xelatex.
"""
import os
import subprocess
import sys
from pathlib import Path

NAME = "Data-Mining-Report"
HERE = Path(__file__).resolve().parent
env = dict(os.environ, PATH=os.pathsep.join(p for p in os.environ["PATH"].split(os.pathsep) if not os.path.isfile(p)))
xelatex = ["xelatex", "-interaction=nonstopmode", "-halt-on-error", f"{NAME}.tex"]
for cmd in (xelatex, ["bibtex", NAME], xelatex, xelatex):
    out = subprocess.run(cmd, cwd=HERE, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if out.returncode != 0:
        sys.exit(f"{' '.join(cmd)} failed:\n{out.stdout[-3000:]}\n{out.stderr[-2000:]}")
log = (HERE / f"{NAME}.log").read_text(encoding="utf-8", errors="replace")
problems = [line for line in log.splitlines() if line.startswith(("Overfull", "LaTeX Warning", "Package natbib Warning"))]
print("\n".join(problems) or "no warnings")
print(HERE / f"{NAME}.pdf")
