"""
experiment.py — main experiment for Project 09 (Quantum Boltzmann Machine)
===========================================================================

Fit classical and quantum Boltzmann machines to target distributions over 3
bits, and show (a) the energy -> probability mechanism, (b) that the transverse
field lets the quantum BM fit a frustrated distribution the classical BM cannot.

Figures:
  fig1_energy_to_prob.png  — Ising energies E(v) and the resulting Boltzmann p(v)
  fig2_training.png        — KL divergence vs iteration (classical vs quantum)
  fig3_learned_dist.png    — target vs classical vs quantum learned distributions
  fig4_kl_comparison.png   — final KL: classical vs quantum on two targets

Run:  python experiment.py
"""

import os
import numpy as np
import matplotlib.pyplot as plt

from qbm import build_hamiltonian, gibbs_probs, kl_divergence, fit, n_params

HERE = os.path.dirname(os.path.abspath(__file__))
plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white"})
N = 3
N_STATES = 2 ** N
LABELS = [format(i, f"0{N}b") for i in range(N_STATES)]


def targets():
    x = np.arange(N_STATES)
    # "ferro": aligned spins favored -> peaks at 000 and 111 (pairwise-expressible)
    ferro = np.zeros(N_STATES); ferro[0] = ferro[7] = 0.5
    ferro = 0.9 * ferro + 0.1 / N_STATES  # smooth a touch
    ferro /= ferro.sum()
    # "onehot": uniform over exactly-one-1 strings {001,010,100} -> frustrated
    onehot = np.zeros(N_STATES)
    for i in [1, 2, 4]:
        onehot[i] = 1 / 3
    onehot = 0.9 * onehot + 0.1 / N_STATES
    onehot /= onehot.sum()
    return {"ferromagnetic (000/111)": ferro, "one-hot (001/010/100)": onehot}


def main():
    T = targets()

    # -----------------------------------------------------------------------
    # Figure 1: energy -> probability for an example classical Ising model
    # -----------------------------------------------------------------------
    # ferromagnetic couplings (negative w favors aligned spins)
    demo = np.array([0.0, 0.0, 0.0, -1.0, -1.0, -1.0])  # b=0, w_ij=-1
    H = build_hamiltonian(demo, N, quantum=False)
    E = np.real(np.diag(H))
    p = gibbs_probs(demo, N, quantum=False)
    fig1, (axe, axp) = plt.subplots(1, 2, figsize=(13, 5))
    axe.bar(range(N_STATES), E, color="#8e44ad")
    axe.set_title("Ising energy E(v)"); axe.set_xticks(range(N_STATES))
    axe.set_xticklabels(LABELS, rotation=45); axe.set_ylabel("energy"); axe.grid(alpha=0.3, axis="y")
    axp.bar(range(N_STATES), p, color="#d62728")
    axp.set_title("Boltzmann probability  p(v) = e^{-E(v)}/Z"); axp.set_xticks(range(N_STATES))
    axp.set_xticklabels(LABELS, rotation=45); axp.set_ylabel("probability"); axp.grid(alpha=0.3, axis="y")
    fig1.suptitle("Figure 1 — Low energy = high probability (ferromagnetic couplings favor 000 & 111)")
    fig1.tight_layout()
    fig1.savefig(os.path.join(HERE, "fig1_energy_to_prob.png"), dpi=120)

    # -----------------------------------------------------------------------
    # Fit both models to both targets
    # -----------------------------------------------------------------------
    results = {}
    for tname, tgt in T.items():
        print(f"\nTarget: {tname}")
        _, p_c, hist_c, kl_c = fit(tgt, N, quantum=False, seed=1)
        _, p_q, hist_q, kl_q = fit(tgt, N, quantum=True, seed=1)
        results[tname] = dict(target=tgt, p_c=p_c, p_q=p_q,
                              hist_c=hist_c, hist_q=hist_q, kl_c=kl_c, kl_q=kl_q)
        print(f"  classical BM final KL: {kl_c:.4f}")
        print(f"  quantum   BM final KL: {kl_q:.4f}")

    # -----------------------------------------------------------------------
    # Figure 2: training curves on the frustrated (one-hot) target
    # -----------------------------------------------------------------------
    hard = "one-hot (001/010/100)"
    r = results[hard]
    fig2, ax = plt.subplots(figsize=(9, 6))
    ax.plot(r["hist_c"], color="#7f7f7f", lw=2, label=f"classical BM (KL {r['kl_c']:.3f})")
    ax.plot(r["hist_q"], color="#2ca02c", lw=2, label=f"quantum BM (KL {r['kl_q']:.3f})")
    ax.set_yscale("log")
    ax.set_xlabel("optimizer iteration"); ax.set_ylabel("KL divergence to target (log)")
    ax.set_title(f"Figure 2 — Training on the frustrated target: {hard}")
    ax.legend(); ax.grid(alpha=0.3, which="both")
    fig2.tight_layout()
    fig2.savefig(os.path.join(HERE, "fig2_training.png"), dpi=120)

    # -----------------------------------------------------------------------
    # Figure 3: learned distributions on both targets
    # -----------------------------------------------------------------------
    fig3, axes = plt.subplots(1, 2, figsize=(15, 5.5), sharey=True)
    x = np.arange(N_STATES); w = 0.27
    for ax, (tname, r) in zip(axes, results.items()):
        ax.bar(x - w, r["target"], w, label="target", color="#333333")
        ax.bar(x, r["p_c"], w, label=f"classical (KL {r['kl_c']:.2f})", color="#7f7f7f")
        ax.bar(x + w, r["p_q"], w, label=f"quantum (KL {r['kl_q']:.2f})", color="#2ca02c")
        ax.set_title(tname); ax.set_xticks(x); ax.set_xticklabels(LABELS, rotation=45)
        ax.set_xlabel("bitstring"); ax.legend(fontsize=8)
    axes[0].set_ylabel("probability")
    fig3.suptitle("Figure 3 — Learned Boltzmann distributions vs target")
    fig3.tight_layout()
    fig3.savefig(os.path.join(HERE, "fig3_learned_dist.png"), dpi=120)

    # -----------------------------------------------------------------------
    # Figure 4: final KL comparison
    # -----------------------------------------------------------------------
    names = list(results)
    kl_c = [results[n]["kl_c"] for n in names]
    kl_q = [results[n]["kl_q"] for n in names]
    fig4, ax = plt.subplots(figsize=(9, 6))
    xp = np.arange(len(names)); w = 0.35
    ax.bar(xp - w / 2, kl_c, w, label="classical BM", color="#7f7f7f")
    ax.bar(xp + w / 2, kl_q, w, label="quantum BM (transverse field)", color="#2ca02c")
    ax.set_xticks(xp); ax.set_xticklabels(names)
    ax.set_ylabel("final KL divergence (lower = better)")
    ax.set_title("Figure 4 — The transverse field helps most on the frustrated target")
    for i, (c, q) in enumerate(zip(kl_c, kl_q)):
        ax.text(i - w / 2, c + 0.002, f"{c:.3f}", ha="center", fontsize=9)
        ax.text(i + w / 2, q + 0.002, f"{q:.3f}", ha="center", fontsize=9)
    ax.legend(); ax.grid(alpha=0.3, axis="y")
    fig4.tight_layout()
    fig4.savefig(os.path.join(HERE, "fig4_kl_comparison.png"), dpi=120)

    with open(os.path.join(HERE, "results_summary.txt"), "w") as f:
        for tname, r in results.items():
            f.write(f"{tname}: classical_KL={r['kl_c']:.4f} quantum_KL={r['kl_q']:.4f}\n")
    print(f"\nSaved 4 figures + results_summary.txt to {HERE}")


if __name__ == "__main__":
    main()
