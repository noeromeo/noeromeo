"""Figures and numbers for the report. Usage: py analyze.py results_d4.pkl results_d3.pkl"""
import pickle
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIG = "../overleaf/figures/"
COL = {"roundrobin": "#257de0", "random": "#f47230", "positive": "#00b894", "greedy": "#f2a600"}
STY = {"roundrobin": ("-", "o"), "random": ("--", "s"), "positive": (":", "^"), "greedy": ("-", "D")}
NAME = {"roundrobin": "round-robin", "random": "random", "positive": "positive testing", "greedy": "information-greedy"}
CLAIM_NAME = {"total": "total cause $X\\to\\cdots\\to Y$", "direct": "direct cause $X\\to Y$", "graph": "full graph"}
RCOL = ["#0e3d7e", "#1b64be", "#338ced", "#6aabf1", "#9dc8f7"]
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.5,
                     "lines.linewidth": 1.5, "legend.frameon": False, "pdf.fonttype": 42})


def load(path):
    """Load a results file and, if present, merge the matching low-R run along the R axis."""
    import os
    with open(path, "rb") as f:
        P = pickle.load(f)
    extra = path.replace(".pkl", "_lowR.pkl")
    if os.path.exists(extra):
        with open(extra, "rb") as f:
            Q = pickle.load(f)
        for r, q in zip(P["res"], Q["res"]):
            assert r["truth"]["g"] == q["truth"]["g"]
            for k in r:
                if k in ("truth", "dodo"):
                    continue
                for f_ in ("conf", "corr"):
                    r[k][f_] = np.concatenate([r[k][f_], q[k][f_]], axis=1)
                r[k]["beta"] = np.concatenate([r[k]["beta"], q[k]["beta"]], axis=1)
                if r[k]["acts"].ndim == 2:
                    r[k]["acts"] = np.concatenate([r[k]["acts"], q[k]["acts"]], axis=1)
        P["RS"] = list(P["RS"]) + list(Q["RS"])
    return P


def conf_array(P, strat, ci):
    """(seeds, T+1, nR) confidence on the true answer of claim ci."""
    key = f"greedy_{P['CLAIMS'][ci]}" if strat == "greedy" else strat
    return np.array([r[key]["conf"][:, :, ci] for r in P["res"]])


def corr_array(P, strat, ci):
    key = f"greedy_{P['CLAIMS'][ci]}" if strat == "greedy" else strat
    return np.array([r[key]["corr"][:, :, ci] for r in P["res"]])


def mse(x):
    return x.mean(0), x.std(0, ddof=1) / np.sqrt(len(x))


def fig_design(P, tag):
    """Ideal learner: confidence on the truth vs samples, by strategy, one panel per claim."""
    nb, T = P["N_BATCH"], P["T"]
    x = np.arange(T + 1) * nb
    fig, axs = plt.subplots(1, 3, figsize=(6.75, 2.1))
    for ci, c in enumerate(P["CLAIMS"]):
        ax = axs[ci]
        for s in COL:
            m, se = mse(conf_array(P, s, ci)[:, :, 0])
            ls, mk = STY[s]
            ax.fill_between(x, m - se, m + se, color=COL[s], alpha=0.15, lw=0)
            ax.plot(x, m, ls, color=COL[s], marker=mk, markevery=8, ms=3.5, label=NAME[s])
        ax.set_title(CLAIM_NAME[c])
        ax.set_xlabel("interventional samples")
        ax.set_ylim(0, 1)
    axs[0].set_ylabel("confidence in the true answer")
    axs[0].legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG + f"design_{tag}.pdf"); fig.savefig("png/" + f"design_{tag}.png", dpi=170)
    plt.close(fig)


def fig_rate(P, tag, budgets=(20, 80)):
    """Confidence at fixed budgets vs rate bound R, by strategy."""
    nb = P["N_BATCH"]
    keep = [i for i, r in enumerate(P["RS"]) if r in (np.inf, 1.0, 0.25, 0.1, 0.05, 0.02)]
    RS = [P["RS"][i] for i in keep]
    xl = ["$\\infty$" if not np.isfinite(r) else f"{r:g}" for r in RS]
    fig, axs = plt.subplots(1, 3, figsize=(6.75, 2.1))
    for ci, c in enumerate(P["CLAIMS"]):
        ax = axs[ci]
        for si, s in enumerate(COL):
            C = conf_array(P, s, ci)
            dx = (si - 1.5) * 0.13   # dodge: round-robin and random nearly coincide
            for bi, b in enumerate(budgets):
                m, se = mse(C[:, b // nb, keep])
                ls, mk = STY[s]
                ok = np.isfinite(m)   # greedy design may have been run for only some bounds
                ax.errorbar(np.arange(len(RS))[ok] + dx, m[ok], se[ok], color=COL[s], ls="-" if bi else ":",
                            marker=mk, ms=4, mec="white", mew=0.5, capsize=0, lw=1.5 if bi else 1,
                            label=f"{NAME[s]}" if bi else None, alpha=1 if bi else 0.6)
        ax.set_xticks(range(len(RS)), xl)
        ax.set_xlabel("rate bound $R$ (bits per round)")
        ax.set_title(CLAIM_NAME[c])
        ax.set_ylim(0, 1)
    axs[0].set_ylabel("confidence in the true answer")
    axs[2].legend(loc="upper right", fontsize=6.5)
    h = [axs[0].plot([], [], "-", color="#9c9c9c")[0], axs[0].plot([], [], ":", color="#9c9c9c")[0]]
    axs[0].legend(h, [f"{budgets[1]} samples", f"{budgets[0]} samples"], loc="lower left", fontsize=6.5)
    fig.tight_layout()
    fig.savefig(FIG + f"rate_{tag}.pdf"); fig.savefig("png/" + f"rate_{tag}.png", dpi=170)
    plt.close(fig)


def fig_dodo(P, tag):
    """Round-robin data: DODO accuracy vs the Bayesian learner's accuracy and confidence."""
    nb, T, d = P["N_BATCH"], P["T"], None
    res = P["res"]
    cycles = sorted({k[0] for k in res[0]["dodo"]})
    fig, axs = plt.subplots(1, 3, figsize=(6.75, 2.1))
    x = np.arange(T + 1) * nb
    for ci, c in enumerate(P["CLAIMS"]):
        ax = axs[ci]
        m, _ = mse(conf_array(P, "roundrobin", ci)[:, :, 0])
        a, _ = mse(corr_array(P, "roundrobin", ci)[:, :, 0].astype(float))
        ax.plot(x, m, "-", color=COL["roundrobin"], label="Bayes: confidence")
        ax.plot(x, a, "--", color=COL["roundrobin"], label="Bayes: MAP correct")
        for alpha, col, mk in [(0.001, "#f47230", "o"), (0.05, "#ee7fac", "s")]:
            acc = [np.mean([r["dodo"][(t, alpha)][ci] for r in res]) for t in cycles]
            ax.plot(np.array(cycles) * nb, acc, "-", color=col, marker=mk, ms=3.5,
                    label=f"DODO $\\alpha$={alpha:g}")
        ax.set_title(CLAIM_NAME[c])
        ax.set_xlabel("interventional samples")
        ax.set_ylim(0, 1)
    axs[0].set_ylabel("probability / fraction correct")
    axs[0].legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG + f"dodo_{tag}.pdf"); fig.savefig("png/" + f"dodo_{tag}.png", dpi=170)
    plt.close(fig)


def fig_calibration(P, tag):
    """Reliability of p(claim holds) for the binary claims, round-robin stream, all rounds."""
    fig, axs = plt.subplots(1, 2, figsize=(4.5, 2.1))
    bins = np.linspace(0, 1, 11)
    for ci, c in enumerate(P["CLAIMS"][:2]):
        ax = axs[ci]
        truth = np.array([r["truth"][c] for r in P["res"]])
        C = conf_array(P, "roundrobin", ci)[:, 1:, :]                 # (S, T, nR)
        RS = list(P["RS"])
        for ri, col in zip([RS.index(np.inf), RS.index(0.25), RS.index(min(RS))], ["#0e3d7e", "#338ced", "#9dc8f7"]):
            conf = C[:, :, ri]
            p1 = np.where(truth[:, None] == 1, conf, 1 - conf).ravel()
            y = np.repeat(truth, conf.shape[1])
            idx = np.clip(np.digitize(p1, bins) - 1, 0, 9)
            xs = [p1[idx == k].mean() for k in range(10) if (idx == k).sum() > 20]
            ys = [y[idx == k].mean() for k in range(10) if (idx == k).sum() > 20]
            lab = "$R=\\infty$" if ri == 0 else f"$R={P['RS'][ri]:g}$"
            ax.plot(xs, ys, "-o", color=col, ms=3, label=lab)
        ax.plot([0, 1], [0, 1], color="#9c9c9c", lw=0.8)
        ax.set_title(CLAIM_NAME[c])
        ax.set_xlabel("stated probability")
    axs[0].set_ylabel("observed frequency")
    axs[0].legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG + f"calib_{tag}.pdf"); fig.savefig("png/" + f"calib_{tag}.png", dpi=170)
    plt.close(fig)


def mediated(P):
    tot = np.array([r["truth"]["total"] for r in P["res"]])
    dr = np.array([r["truth"]["direct"] for r in P["res"]])
    return (tot == 1) & (dr == 0)


def fig_mediated(P, tag):
    """Environments where a causes b only through a mediator: total vs direct claim."""
    nb, T = P["N_BATCH"], P["T"]
    x = np.arange(T + 1) * nb
    med = mediated(P)
    fig, axs = plt.subplots(1, 2, figsize=(4.5, 2.1), sharey=True)
    for ci in (0, 1):
        ax = axs[ci]
        for s in COL:
            m, se = mse(conf_array(P, s, ci)[med][:, :, 0])
            ls, mk = STY[s]
            ax.fill_between(x, m - se, m + se, color=COL[s], alpha=0.15, lw=0)
            ax.plot(x, m, ls, color=COL[s], marker=mk, markevery=8, ms=3.5, label=NAME[s])
        ax.set_title(CLAIM_NAME[P["CLAIMS"][ci]])
        ax.set_xlabel("interventional samples")
        ax.set_ylim(0, 1)
    axs[0].set_ylabel("confidence in the true answer")
    axs[1].legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG + f"mediated_{tag}.pdf"); fig.savefig("png/" + f"mediated_{tag}.png", dpi=170)
    plt.close(fig)


def numbers(P, tag):
    nb, RS = P["N_BATCH"], P["RS"]
    print(f"===== {tag}: {len(P['res'])} environments")
    for ci, c in enumerate(P["CLAIMS"]):
        prior = conf_array(P, "roundrobin", ci)[:, 0, 0].mean()
        print(f"--- claim {c}  (prior conf on truth {prior:.3f})")
        for s in COL:
            C = conf_array(P, s, ci)
            row = []
            for ri, R in enumerate(RS):
                m = C[:, :, ri].mean(0)
                hit = np.flatnonzero(m >= 0.8)
                need = hit[0] * nb if len(hit) else None
                row.append(f"R={R:g}: @10 {m[10 // nb]:.3f} @20 {m[20 // nb]:.3f} @80 {m[-1]:.3f} n80%={need}")
            print(f"  {s:10s} " + " | ".join(row))
    med = mediated(P)
    print(f"mediated-only environments: {med.sum()} of {len(med)}")
    for s in COL:
        print(f"  mediated {s:10s} " + " | ".join(
            f"{P['CLAIMS'][ci]}: @10 {conf_array(P, s, ci)[med][:, 10 // nb, 0].mean():.2f} "
            f"@20 {conf_array(P, s, ci)[med][:, 20 // nb, 0].mean():.2f} @80 {conf_array(P, s, ci)[med][:, -1, 0].mean():.2f}"
            for ci in (0, 1)))
    # DODO
    cycles = sorted({k[0] for k in P["res"][0]["dodo"]})
    for alpha in (0.001, 0.05):
        print(f"DODO alpha={alpha}: " + "  ".join(
            f"n={t * nb}: " + "/".join(f"{np.mean([r['dodo'][(t, alpha)][ci] for r in P['res']]):.2f}" for ci in range(3))
            for t in cycles))
    for ci in range(3):
        a = corr_array(P, "roundrobin", ci)[:, :, 0].mean(0)
        print(f"Bayes MAP correct {P['CLAIMS'][ci]}: " + " ".join(f"{a[t]:.2f}" for t in cycles))
    # greedy action choice
    for ci, c in enumerate(P["CLAIMS"]):
        acts = np.array([r[f"greedy_{c}"]["acts"][:, 0] for r in P["res"]])
        frac = [(acts == a).mean() for a in range(acts.max() + 1)]
        print(f"greedy_{c} R=inf action shares (obs, do0, do1, ...): " + " ".join(f"{f:.2f}" for f in frac))
    for ri in range(len(RS)):
        b = np.array([r["roundrobin"]["beta"][:, ri] for r in P["res"]])
        print(f"mean beta R={RS[ri]:g}: first 5 rounds {b[:, :5].mean():.2f}, last 5 {b[:, -5:].mean():.2f}")


if __name__ == "__main__":
    for path in sys.argv[1:]:
        P = load(path)
        tag = path.split("_")[-1].split(".")[0]
        numbers(P, tag)
        fig_design(P, tag)
        fig_rate(P, tag)
        fig_dodo(P, tag)
        fig_calibration(P, tag)
        # fig_mediated(P, tag)  # subset too small; result not robust across d (see report)
