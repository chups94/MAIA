"""TP7 : précision (k-NN et sonde) des checkpoints de l'enseignant en fonction des époques (échelle log)."""
import csv
import sys

import matplotlib.pyplot as plt

path = sys.argv[1] if len(sys.argv) > 1 else "results_eval.csv"
with open(path, newline="") as fh:
    rows = [r for r in csv.DictReader(fh) if r["space"] == "h" and float(r["label_frac"]) == 1.0]
teacher = sorted((int(r["ckpt_epoch"]), float(r["knn"]), float(r["probe"]))
                 for r in rows if r["tag"].startswith("teacher-"))
mine = [r for r in rows if r["tag"] == "e30"][0]

ep, knn, probe = zip(*teacher)
plt.figure(figsize=(6, 4))
plt.plot(ep, knn, "o-", label="enseignant : k-NN")
plt.plot(ep, probe, "s-", label="enseignant : sonde linéaire")
plt.plot(30, float(mine["knn"]), "o", color="C0", markersize=10, markeredgecolor="k", label="mon run 30 ép. : k-NN")
plt.plot(30, float(mine["probe"]), "s", color="C1", markersize=10, markeredgecolor="k", label="mon run 30 ép. : sonde")
plt.xscale("log")
plt.xticks(ep, [str(e) for e in ep])
plt.xlabel("époques (échelle log)")
plt.ylabel("précision sur le test CIFAR-10")
plt.grid(alpha=0.3)
plt.legend(fontsize=8)
plt.tight_layout()
plt.savefig("captures/ex2_courbe_epoques.png", dpi=150)
print("captures/ex2_courbe_epoques.png")
