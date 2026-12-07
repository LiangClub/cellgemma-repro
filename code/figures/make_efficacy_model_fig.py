
import json, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

d = json.load(open("/work/projects/zuominglei/reports/efficacy_model_v2.json"))
pred = d["final"]["pred"]; lab = d["final"]["labels"]
p = np.array([pred[k] for k in pred]); y = np.array([lab[k] for k in pred])
auc = d["final"]["auc"]

def roc(y, s):
    thr = np.unique(np.r_[0, s, 1])
    tpr, fpr = [], []
    for t in thr:
        yh = (s >= t).astype(int)
        tp = ((yh == 1) & (y == 1)).sum(); fn = ((yh == 0) & (y == 1)).sum()
        fp = ((yh == 1) & (y == 0)).sum(); tn = ((yh == 0) & (y == 0)).sum()
        tpr.append(tp / max(1, tp + fn)); fpr.append(fp / max(1, fp + tn))
    return np.array(fpr), np.array(tpr)

fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.2))
fpr, tpr = roc(y, p)
ax[0].plot(fpr, tpr, color="#1f4e79", lw=2, label=f"LOOCV AUC={auc:.3f}")
ax[0].plot([0, 1], [0, 1], ls="--", color="grey", lw=1)
ax[0].set_xlabel("FPR"); ax[0].set_ylabel("TPR"); ax[0].legend(loc="lower right"); ax[0].set_title("ROC (17 patients)")

ax[1].scatter(p[y == 0], np.full((y == 0).sum(), 0), color="#c00000", label="non-MPR", s=45)
ax[1].scatter(p[y == 1], np.full((y == 1).sum(), 1), color="#1f4e79", label="MPR", s=45)
ax[1].axvline(0.5, ls=":", color="grey")
ax[1].set_yticks([0, 1]); ax[1].set_yticklabels(["non-MPR", "MPR"])
ax[1].set_xlabel("predicted P(MPR)"); ax[1].set_title("Patient-level predictions"); ax[1].legend(loc="best")

bins = np.linspace(0, 1, 5); idx = np.digitize(p, bins) - 1
xs, ys = [], []
for b in range(4):
    m = idx == b
    if m.sum() >= 2:
        xs.append(p[m].mean()); ys.append(y[m].mean())
ax[2].plot([0, 1], [0, 1], ls="--", color="grey", lw=1)
ax[2].plot(xs, ys, "o-", color="#1f4e79")
ax[2].set_xlabel("predicted"); ax[2].set_ylabel("observed rate"); ax[2].set_title("Calibration (bins)")
for a in ax: a.set_box_aspect(0.85)
plt.tight_layout()
for ext in ("png", "pdf"):
    plt.savefig(f"/work/projects/zuominglei/figures/fig_efficacy_model_v2.{ext}", dpi=170)
print("fig ok", auc, len(y))
