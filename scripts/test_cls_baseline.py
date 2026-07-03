"""Run A1 classification baseline and print best score."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from afac2026.classification import run_classification
r=run_classification("data/cls/A1.npz","data/cls/sample_submission.csv","submission/A1_baseline.csv","logs/cls_traj.json")
print(f"BEST SCORE: {r['best_config']['score']}")
print(f"BEST CONFIG: {r['best_config']['kind']}")
