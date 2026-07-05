# Quantum Boltzmann Machine: Generative Modeling from a Trainable Hamiltonian

## Abstract
This project implements a **Boltzmann machine whose energy function is a quantum Hamiltonian**. The model distribution is the computational-basis measurement distribution of a Gibbs (thermal) state $\rho = e^{-H(\theta)}/Z$, and training minimizes the KL divergence from a target distribution by tuning the Hamiltonian's biases, couplings, and transverse field. I compare a **classical** Boltzmann machine (diagonal Ising Hamiltonian) with a **quantum** one (a transverse field added). On a pairwise-expressible target (spins aligned, peaks at 000/111) both reach KL $=0$; on a **frustrated** target (uniform over the one-hot strings 001/010/100) the quantum Boltzmann machine halves the KL divergence — $0.088 \to 0.045$ — because the transverse field's off-diagonal coherence reaches distributions a pairwise classical energy cannot.

---

## 1. Introduction
A classical Boltzmann machine assigns every configuration $v$ an energy $E(v)$ and a probability $p(v)\propto e^{-E(v)}$: low-energy states are likely, high-energy states are rare. Training shapes $E$ so the model's distribution matches data. A **quantum** Boltzmann machine (Amin et al., 2018) replaces the energy function with a Hamiltonian operator

$$H(\theta) = \sum_i b_i Z_i + \sum_{i<j} w_{ij} Z_i Z_j + \Gamma \sum_i X_i,$$

and the distribution with the diagonal of the thermal state $\rho = e^{-H}/Z$:

$$p_\theta(v) = \langle v | \rho | v \rangle.$$

When $\Gamma=0$, $H$ is diagonal and this is exactly a classical Ising Boltzmann machine. When $\Gamma\neq0$, the transverse-field terms $X_i$ are off-diagonal: the thermal state carries quantum coherence, and its diagonal can represent distributions that no pairwise *classical* energy can.

---

## 2. Methodology
- **System:** 3 qubits (8 configurations). $H$ is built as an explicit $8\times8$ matrix from Pauli operators.
- **Model distribution:** $p_\theta = \mathrm{diag}(e^{-H}/Z)$ via a matrix exponential.
- **Training:** minimize $\mathrm{KL}(\text{target}\,\|\,p_\theta)$ with L-BFGS over the Hamiltonian parameters (6 for classical, 7 for quantum).
- **Targets:** a *ferromagnetic* distribution (peaks at 000 and 111 — pairwise-expressible) and a *frustrated one-hot* distribution (equal mass on 001, 010, 100 — not pairwise-expressible).

---

## 3. Results

### 3.1 Energy Defines Probability
![Energy to probability](fig1_energy_to_prob.png)
*Figure 1: With ferromagnetic couplings ($w_{ij}<0$, favoring aligned spins), the aligned configurations 000 and 111 sit at lowest energy (left) and therefore carry the highest Boltzmann probability (right). This is the energy-based generative principle the machine learns to exploit.*

### 3.2 The Transverse Field Helps on Frustrated Data
*Table 1: Final KL divergence (lower is better).*
| Target | Classical BM | Quantum BM |
| :--- | :---: | :---: |
| Ferromagnetic (000/111) | 0.000 | 0.000 |
| One-hot (001/010/100) | 0.088 | **0.045** |

![Learned distributions](fig3_learned_dist.png)
*Figure 3: Both machines fit the ferromagnetic target exactly (left). On the frustrated one-hot target (right), the classical BM leaks probability into forbidden strings (000, 011, 110, …); the quantum BM keeps the three one-hot peaks cleaner.*

![Training](fig2_training.png)
*Figure 2: KL divergence during optimization on the frustrated target. The quantum BM converges to a lower KL floor — the transverse field opens directions the classical energy landscape cannot reach.*

![KL comparison](fig4_kl_comparison.png)
*Figure 4: The quantum advantage is target-dependent. It is zero when the data is already pairwise-expressible (ferromagnetic) and substantial (KL roughly halved) when the data is frustrated.*

---

## 4. Discussion
The frustrated one-hot distribution is the crux. A classical pairwise Boltzmann machine defines $\log p(v)$ as a sum of single-spin and two-spin terms, so its log-probabilities are a quadratic function of the bits. The one-hot constraint "exactly one spin up" is a *three-body* correlation — it cannot be written as a sum of pairwise terms — so the classical model is forced to compromise, spilling probability onto neighbours like 000 and 011. The quantum Boltzmann machine, whose thermal state mixes configurations through the off-diagonal $X_i$ terms, accesses effective higher-order structure and fits the constraint markedly better.

The equally important negative result is the ferromagnetic case: when the target *is* pairwise-expressible, the transverse field buys nothing (both reach KL $=0$). This is the honest shape of quantum advantage in generative modeling — it appears when the data's correlation structure exceeds what the classical energy function can express, and vanishes when it does not.

Methodologically this project also differs from the rest of the series: there is no variational *circuit* being sampled, but a Hamiltonian being shaped, with the distribution read from a thermal state. It is the most physics-first model here, and it foreshadows the Hamiltonian-simulation viewpoint of Project 15 (VQS) and the energy-landscape reasoning behind variational eigensolvers.

---

## 5. How to Run
```bash
pip install scipy matplotlib numpy
python experiment.py
```
Runs in ~10 seconds (exact matrix exponentials on 3 qubits) and writes all four figures + `results_summary.txt`.

### File layout
| File | Contents |
| :--- | :--- |
| `qbm.py` | Hamiltonian construction, Gibbs-state probabilities, KL fitting |
| `experiment.py` | Energy demo, classical-vs-quantum training and comparison, figures |

---

## References
* Amin, M. H., Andriyash, E., Rolfe, J., Kulchytskyy, B., & Melko, R. (2018). Quantum Boltzmann machine. *Physical Review X*, 8(2), 021050.
* Kappen, H. J. (2020). Learning quantum models from quantum or classical data. *Journal of Physics A*, 53(21), 214001.
* Ackley, D. H., Hinton, G. E., & Sejnowski, T. J. (1985). A learning algorithm for Boltzmann machines. *Cognitive Science*, 9(1), 147–169.
