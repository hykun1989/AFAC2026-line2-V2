"""Run classification pipeline with GAT integration."""
import sys; from pathlib import Path; ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/"src"))
from afac2026.classification import run_classification
r=run_classification("data/cls/A1.npz","data/cls/sample_submission.csv","submission/A1_gat.csv","logs/cls_gat_traj.json")
print(f"SCORE:{r['best_config']['score']} KIND:{r['best_config']['kind']}")
