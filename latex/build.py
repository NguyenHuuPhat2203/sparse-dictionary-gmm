"""Build the course reports (xelatex, bibtex, xelatex x2): Data-Mining-Report.pdf (Vietnamese) and
Data-Mining-Report-EN.pdf (English). Pass report names to build only those.

latex/ is self-contained so it can be uploaded to Overleaf as is (latexmkrc selects XeLaTeX). The figures in
latex/figures/ are copies of the experiment and demo outputs listed in FIGURES; they are refreshed from those
outputs before every build, so rerunning an experiment and then this script updates the report.

MiKTeX aborts when a PATH entry is a file instead of a directory (e.g. `...\\bash.exe`), which some
shells add; such entries are dropped before calling xelatex.
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

NAMES = sys.argv[1:] or ["Data-Mining-Report", "Data-Mining-Report-EN"]
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FIGURES = [
    "experiments/e1-preprocessing/results/kwh_vs_temperature.png",
    "experiments/e1-preprocessing/results/shape_by_season_daytype.png",
    "experiments/e1-preprocessing/results/shape_by_equipment.png",
    "experiments/e2-dictionary/results/atoms.png",
    "experiments/e2-dictionary/results/reconstruction_examples.png",
    "experiments/e3-clustering/results/retest_and_size.png",
    "experiments/e4-gmm-gridsearch/results/cv_bic.png",
    "experiments/e4-gmm-gridsearch/results/segments.png",
    "experiments/e6-equipment/results/e6_equipment.png",
    "app/screenshots/demo_segment.png",
]
(HERE / "figures").mkdir(exist_ok=True)
for f in FIGURES:
    shutil.copy2(ROOT / f, HERE / "figures")
env = dict(os.environ, PATH=os.pathsep.join(p for p in os.environ["PATH"].split(os.pathsep) if not os.path.isfile(p)))
for name in NAMES:
    xelatex = ["xelatex", "-interaction=nonstopmode", "-halt-on-error", f"{name}.tex"]
    for cmd in (xelatex, ["bibtex", name], xelatex, xelatex):
        out = subprocess.run(cmd, cwd=HERE, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if out.returncode != 0:
            sys.exit(f"{' '.join(cmd)} failed:\n{out.stdout[-3000:]}\n{out.stderr[-2000:]}")
    log = (HERE / f"{name}.log").read_text(encoding="utf-8", errors="replace")
    problems = [line for line in log.splitlines() if line.startswith(("Overfull", "LaTeX Warning", "Package natbib Warning"))]
    print("\n".join(problems) or "no warnings")
    print(HERE / f"{name}.pdf")
