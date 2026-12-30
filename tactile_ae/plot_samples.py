"""Plot compare.py samples. usage: plot_samples.py FILE_samples.npz"""
import sys, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
z = np.load(sys.argv[1]); X, Y = z["X"], (z["official"], z["finetuned"])
f, ax = plt.subplots(3, 8, figsize=(16, 6.3))
for c in range(8):
    for r, (I, n) in enumerate(((X[c], "input"), (Y[0][c], "official"), (Y[1][c], "fine-tuned"))): ax[r, c].imshow(I, vmin=0, vmax=max(20, X[c].max()), cmap="inferno"); ax[r, c].set_title(f"{n} (max {I.max():.0f})", fontsize=8); ax[r, c].axis("off")
f.tight_layout(); f.savefig(sys.argv[1].replace("_samples.npz", ".png"), dpi=90)
