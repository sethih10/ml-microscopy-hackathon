"""Scores on Nanosurf's own 40 images: over time (from the file timestamps) and against repeat scans of the same spot. No simulation."""
import json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
V = json.load(open("results/validation.json"))["real"]; d = np.load("data/silicon.npz"); M = json.loads(str(d["meta"])); S = V["scans"]
C = dict(Albert="#257de0", Bob="#f47230", Clara="#00b894", Diana="#f2a600"); MK = dict(Albert="o", Bob="s", Clara="^", Diana="D")
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial"], "savefig.dpi": 220, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
fig, ax = plt.subplots(1, 3, figsize=(13, 3.6)); fig.subplots_adjust(wspace=.32, left=.05, right=.99, top=.84, bottom=.15)
for p in C:
    I = sorted([i for i in range(40) if M[i]["name"].startswith(p)], key=lambda i: M[i]["created"]); x = np.arange(1, len(I) + 1)
    for a, k in ((ax[0], "Q"),): a.plot(x, [S[i][k] for i in I], "-", marker=MK[p], c=C[p], ms=5, lw=1.5, mec="white", label=f"{p} ({len(I)} scans)")
ax[0].set(ylim=(.5, 1), xlabel="Scan number, in the order measured", ylabel="Quality score Q", title="Q on every Nanosurf image")
ax[0].legend(frameon=False, fontsize=8.5, loc="lower right", ncol=2)
SN = json.load(open("results/surface_noise.json")); fr = np.array(SN[0]["f"]); w = 1 / fr[1:]
for p in C:
    c = np.median([o["coh"] for o in SN if o["probe"] == p], 0)[1:] * 100; ax[1].plot(w, c, c=C[p], lw=1.8)
ax[1].axhline(50, c="#aaa", ls="--", lw=1); ax[1].set_xscale("log"); ax[1].set(xlim=(500, 3.5), ylim=(0, 100), xlabel="Feature size (nm)", ylabel="Share that is real surface (%)", title="Where surface ends and noise begins")
ax[1].set_xticks([300, 100, 30, 10, 5]); ax[1].set_xticklabels(["300", "100", "30", "10", "5"])
ax[1].text(450, 53, "half surface, half noise", fontsize=8, color="#888")
ax[1].annotate("smaller than ~6 nm:\nmostly noise", xy=(5, 25), xytext=(30, 22), fontsize=8.5, color="#444", arrowprops=dict(arrowstyle="->", color="#888"))
for p in C:
    q = [(x["pred"], x["seen"]) for x in V["pairs"] if x["probe"] == p]
    if q: ax[2].scatter(*zip(*q), s=40, c=C[p], marker=MK[p], edgecolor="white", lw=.8, zorder=3)
ax[2].plot([.7, 1], [.7, 1], c="#aaa", lw=1, ls="--", zorder=1); ax[2].text(.765, .9, "dashed line:\nprediction = later scan", fontsize=8, color="#888")
P = V["pairs"]; ax[2].set(xlim=(.76, .92), ylim=(.76, .92), xlabel="Detail of one scan (its own two passes)", ylabel="Agreement with a later scan of the same spot", title=f"Detail is real surface ({len(P)} repeat pairs)"); ax[2].set_aspect("equal")
ax[0].set_xticks([1, 4, 8, 12, 16])
for a, t in zip(ax, "abc"): a.text(-.13, 1.13, t, transform=a.transAxes, fontsize=13, fontweight="bold")
fig.savefig("figures/1_nanosurf_scores.png", bbox_inches="tight", pad_inches=.03)
pr = np.array([x["pred"] for x in P]); se = np.array([x["seen"] for x in P]); print(len(P), pr.mean().round(3), se.mean().round(3), np.corrcoef(pr, se)[0, 1].round(2))
for p in C: I=[i for i in range(40) if M[i]["name"].startswith(p)]; print(p, round(min(S[i]['Q'] for i in I),2), round(max(S[i]['Q'] for i in I),2), round(min(S[i]['tip_y'] for i in I),1), round(max(S[i]['tip_y'] for i in I),1))
