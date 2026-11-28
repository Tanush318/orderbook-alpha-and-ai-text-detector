import os, sys, shutil, numpy as np, pandas as pd
C = r"text_detection\classical"
sys.path.insert(0, os.path.join(C, "tests")); sys.path.insert(0, os.path.join(C, "src"))
import test_text as T
data = os.path.join(C, "..", "data")
out = os.path.join(data, "refit_out_tmp"); os.makedirs(out, exist_ok=True)
os.environ["TEXT_JOBS"] = "12"
T.run_notebook("final_refit_all_training.ipynb", data, out)
a = pd.read_csv(os.path.join(out, "submission.csv")); b = pd.read_csv(os.path.join(C, "models", "v11", "submission_R2_refit_all.csv"))
print("TRAIN vs Kaggle refit_all (0.96173): ids equal", (a.id.values == b.id.values).all(), "max diff", np.abs(a.score - b.score).max(), flush=True)
oi = os.path.join(C, "..", "refit_inf_tmp"); os.makedirs(oi, exist_ok=True)
T.run_notebook("final_refit_all_inference.ipynb", data, oi)
c = pd.read_csv(os.path.join(oi, "submission.csv"))
print("INFER vs TRAIN max diff", np.abs(c.score - a.score).max(), flush=True)
for f in ("refit_lgb.txt", "refit_text.pkl", "refit_train_log.txt"):
    shutil.copy(os.path.join(out, f), os.path.join(C, "..", "..", "..", "final_day_submission", "text_constrained", "kaggle_dataset_text-refit-models", f))
shutil.rmtree(out); shutil.rmtree(oi)
