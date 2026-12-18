"""Run everything in order:  python method_ac_eval/run_all.py   (about 1 minute on a laptop CPU)
Paths are set once in common.py (REPO, DATA, OUT)."""
import sys, subprocess, os
here = os.path.dirname(os.path.abspath(__file__))
for script in ["baseline_a.py", "ablation_a.py", "method_c_pca.py", "evaluate.py", "figures_eval.py"]:
    print(f"\n>>> {script}")
    subprocess.run([sys.executable, os.path.join(here, script)], check=True)
