# Ataraxos-UNO: Imperfect-Information Self-Play, Hard-Masked Autoregressive Belief Modeling, and Risk-Averse Portfolio Search for 1v1 UNO

**Technical Report** · Repository: [`uno-ataraxos`](https://github.com/TanishkBansode/uno-ataraxos)

---

## Abstract

We present **Ataraxos-UNO**, an end-to-end reinforcement learning and test-time search system for two-player competitive UNO with same-type draw stacking. Adapting the design pattern of Ataraxos (Sokota et al., 2026) to a finite-deck shedding game with non-alternating turn dynamics, we combine: (i) a multi-threaded C++17 vectorized simulator reaching $7.80 \times 10^6$ steps/s; (ii) a 100M-step self-play blueprint trained via Variance-Reduced Policy Optimization (VRPO; Fan & Farina, 2026) with non-alternating Expected SARSA($\lambda$), two-stage Dual-Anchor EMAgnet regularization (Maidment et al., 2026), and exact on-policy $S_4$ color-permutation augmentation; (iii) a hard-masked autoregressive belief network over canonical descending hand multisets that guarantees zero dead-end samples and enforces exact post-reshuffle card provenance, improving opponent-hand log-likelihood by $+1.19$ nats/hand over an exact multivariate hypergeometric prior; and (iv) a three-style portfolio extension of Magnetic Mirror Descent (MMD) search with entropic soft-minimax value aggregation and Empirical-Bayes paired shrinkage to mitigate rollout overfitting against out-of-distribution (OOD) opponents. In mirrored duplicate-deck evaluations, the 100M-step blueprint achieves a $64.5\%$ win rate (500 games) against a tournament-oriented heuristic baseline and independently discovers strategic voluntary drawing ($12.45\%$ of turns, $93.9\%$ of which preserve Wild or stack-counter cards). Across a controlled 2,400-game duplicate ablation spanning three opponent classes (Blueprint, Expert Heuristic, and a 15M-step Neural Exploiter), static risk-averse portfolio search improves the three-axis average win rate from $55.3\%$ to $58.3\%$ ($+3.0$ percentage points; $66.0\%$ vs. Expert). Finally, we compile the actor and belief models to WebGPU/WASM ONNX ($\approx 17.8\text{ MB}$ total) with exact feature and rollout parity against the C++ engine, executing the full test-time search loop client-side inside a browser Web Worker.

---

## 1. Introduction

Imperfect-information games (IIGs) require agents to reason simultaneously over private state inference, strategic deception, and opponent modeling. While counterfactual regret minimization (CFR; Zinkevich et al., 2007) and subgame solving have driven breakthroughs in poker (Brown & Sandholm, 2019), scaling equilibrium self-play and decision-time planning to games with large private-state spaces and long horizons remains computationally demanding. Recently, Ataraxos (Sokota et al., 2026) demonstrated that regularized policy-gradient self-play paired with generative belief modeling and lightweight update-equivalence search achieves superhuman performance in Stratego and strong results in Hanabi and Dou Dizhu at modest compute budgets.

Two-player (1v1) tournament UNO with same-type draw stacking provides a compact yet structurally rich testbed for studying these methods under three game-theoretic properties that break standard alternating-turn assumptions:

1. **Non-Alternating Action Chains.** Under official two-player UNO rules, both `Skip` and `Reverse` skip the opponent's turn (16 extra-turn cards in a 108-card deck), enabling multi-card shedding chains by the same player without interleaving opponent decisions.
2. **Finite-Deck Reshuffle Provenance.** Unlike infinite-deck abstractions, recycling the discard pile upon deck exhaustion partitions unseen cards into pre-reshuffle and post-reshuffle pools. Tracking public draws since the last reshuffle yields exact deterministic upper bounds on the opponent's hand multiset.
3. **Voluntary Draw Hoarding and Stack Escalation.** Players may legally draw a card even when holding playable cards—creating a non-trivial trade-off between tempo and retaining Wild or draw-stack counters (`+2` on `+2`, `+4` on `+4`)—while same-type stacking creates high-leverage terminal swings.

### Contributions

This work documents the design, mathematical formulation, and empirical evaluation of Ataraxos-UNO:

- **Non-Alternating VRPO + Dual-Anchor EMAgnet Blueprint.** We extend VRPO Expected SARSA($\lambda$) with a turn-continuity sign factor $\sigma_t \in \{+1, -1\}$ for extra-turn combos, pair it with a two-stage uniform-to-EMAgnet schedule with a persistent uniform entropy floor, and prove exact on-policy importance alignment ($r_t = 1$) under per-step $S_4$ color-permutation augmentation.
- **Provenance-Exact, Zero-Dead-End Autoregressive Belief Modeling.** We factorize $p(\mathcal{H}_{-i} \mid I_i)$ over canonical descending card multisets and prove that a cumulative-mass lower bound guarantees zero sampling dead ends while respecting exact 108-card and post-reshuffle provenance constraints.
- **OOD-Robust Portfolio MMD Search and Online Style Tracking.** We diagnose rollout overfitting in single-policy update-equivalence search and introduce a three-style opponent rollout portfolio combined with entropic soft-minimax aggregation, Empirical-Bayes paired shrinkage, and a tournament-fair Bayesian opponent tracker that updates strictly from public action history.
- **End-to-End Parity and Client-Side WebGPU Deployment.** We verify trajectory parity across C++, PyTorch, ONNX Runtime, and JavaScript, enabling full belief-sampled portfolio search to execute client-side in a non-blocking Web Worker.

---

## 2. Preliminaries and Game Formalization

### 2.1 Game Model

We model 1v1 UNO as a finite-horizon, two-player, zero-sum imperfect-information extensive-form game with chance events (initial deal and discard reshuffles):

$$\Gamma = \langle \mathcal{N}, \mathcal{S}, (\mathcal{A}(s))_{s \in \mathcal{S}}, (\mathcal{I}_i)_{i \in \mathcal{N}}, \mathcal{P}, \mathcal{R} \rangle$$

where $\mathcal{N} = \{0, 1\}$. Full rule details are specified in [`RULES.md`](RULES.md); key structural constants are:

- **Deck and Card Space:** Exactly $108$ physical cards across $|\mathcal{C}| = 54$ distinct card types: for each color $c \in \{\text{r}, \text{g}, \text{b}, \text{y}\}$, one `0`, two each of `1`–`9`, and two each of `skip`, `reverse`, `draw_2` (100 colored cards), plus four neutral `wild` ($c = 52$) and four `wild_draw_4` ($c = 53$).
- **Action Space:** $|\mathcal{A}| = 61$ canonical actions: $0\text{--}39$ (colored numbers), $40\text{--}51$ (colored `skip`/`reverse`/`draw_2`), $52\text{--}55$ (`wild` with declared color), $56\text{--}59$ (`wild_draw_4` with declared color), and $60$ (`draw`).
- **Turn Dynamics and Terminal Payoffs:** Players begin with 7 cards and a number card (`0`–`9`) on the discard pile. Playing `skip` or `reverse` keeps the turn with the acting player; playing `draw_2` or `wild_draw_4` increments the active penalty stack $k_{\text{stk}}$ by $+2$ or $+4$ and passes the turn. Under an active stack ($k_{\text{stk}} > 0$), only same-type draw counters or `draw` (absorbing all $k_{\text{stk}}$ cards) are legal. A player reaching $0$ cards wins immediately ($R_i = +1$, $R_{-i} = -1$). To guarantee finite termination, games hitting $H_{\max} = 200$ plies or two consecutive empty-deck passes resolve by lower hand size (equal card counts yield a draw, $R_0 = R_1 = 0$).

### 2.2 Exact $S_4$ Color-Permutation Equivariance

Let $S_4$ denote the symmetric group on the four colors $\{0, 1, 2, 3\}$ ($|S_4| = 24$). Because UNO rules, deck multiplicities, and payoffs are invariant to relabeling colors, every $\sigma \in S_4$ induces bijections $\sigma_{\mathcal{C}}: \mathcal{C} \to \mathcal{C}$ (fixing neutral wilds $52, 53$) and $\sigma_{\mathcal{A}}: \mathcal{A} \to \mathcal{A}$ (fixing `draw` $= 60$) such that for any information state $I$, legal action mask $M(I)$, and Nash equilibrium $\pi^*$:

$$M(\sigma \cdot I)_{\sigma_{\mathcal{A}}(a)} = M(I)_a, \qquad \pi^*(\sigma_{\mathcal{A}}(a) \mid \sigma \cdot I) = \pi^*(a \mid I).$$

### 2.3 Finite-Deck Reshuffle Provenance

Let $N^{\text{deck}} \in \mathbb{Z}_{\ge 0}^{54}$ be the 108-card deck multiplicity vector, $h^{(i)} \in \mathbb{Z}_{\ge 0}^{54}$ player $i$'s private hand counts, and $d^{\text{pub}} \in \mathbb{Z}_{\ge 0}^{54}$ the counts currently visible in the discard pile. The exact unseen card multiset shared between the opponent's hand and the draw pile is:

$$U^{(i)}_c = N^{\text{deck}}_c - h^{(i)}_c - d^{\text{pub}}_c \qquad \forall c \in \{0,\dots,53\}.$$

Whenever the draw pile empties and discards (excluding the top card) are shuffled back into the deck, the recycled multiset $P^{\text{rec}} \in \mathbb{Z}_{\ge 0}^{54}$ is public knowledge. Let $K^{(i)} \in \mathbb{Z}_{\ge 0}^{54}$ track the cards player $i$ has subsequently drawn from this recycled pool, and let $D^{(-i)}_{\text{rec}} \in \mathbb{Z}_{\ge 0}$ count the opponent's total draws since the reshuffle. Defining $R^{(i)}_c = \max(0, P^{\text{rec}}_c - K^{(i)}_c)$, the exact component-wise upper bound $E^{(i)} \in \mathbb{Z}_{\ge 0}^{54}$ on the opponent's hand $h^{(-i)}$ is:

$$E^{(i)}_c = \begin{cases} \max\!\big(0,\, U^{(i)}_c - R^{(i)}_c\big), & \text{if } D^{(-i)}_{\text{rec}} = 0, \\ U^{(i)}_c, & \text{if } D^{(-i)}_{\text{rec}} > 0. \end{cases}$$

When $D^{(-i)}_{\text{rec}} = 0$, the opponent has drawn zero cards from the recycled deck, so no card remaining in $R^{(i)}$ can reside in $h^{(-i)}$. This invariant ($0 \le h^{(-i)}_c \le E^{(i)}_c$) holds deterministically at every game state.

---

## 3. Neural Representations and Architectures

### 3.1 Observation and Privileged State Tensors

Each decision state from the acting player $i$'s perspective is represented by three imperfect-information tensors (plus one privileged tensor accessible only to the centralized training critic):

| Tensor | Shape & Dtype | Description |
| :--- | :--- | :--- |
| `card_features_actor` | $[54, 7]$ `float32` | Per card type $c$: $h^{(i)}_c$, $d^{\text{pub}}_c$, $U^{(i)}_c$, $R^{(i)}_c$ (all scaled by $/4$ in-network), $\mathbb{I}(\text{col}(c)=c_{\text{act}})$, $\mathbb{I}(c=c_{\text{top}})$, $\mathbb{I}(\text{trait}(c)=\text{trait}(c_{\text{top}}))$. |
| `global_features` | $[10]$ `float32` | $\|h^{(i)}\|/20$, $\|h^{(-i)}\|/20$, $\|\mathcal{D}\|/108$, $k_{\text{stk}}/16$, $\mathbb{I}(\text{stk}=+2)$, $\mathbb{I}(\text{stk}=+4)$, $t/200$, $n_{\text{pass}}/2$, $D^{(-i)}_{\text{rec}}/20$, $\mathbb{I}(\text{avail\_draw}>0)$. |
| `history_tokens` | $[48, 5]$ `int32` | Chronological ring buffer of the last 48 events, left-padded with `[2, 61, 4, 0, 0]`: `[actor_rel, action_id, color_before, stack_before, cards_drawn]`. |
| `opp_hand_counts` *(critic only)* | $[54]$ `float32` | Ground-truth opponent hand counts $h^{(-i)}$ (appended as an 8th card channel scaled by $/4$). |

### 3.2 Hybrid Actor (`UnoActorNet`) and Centralized Critic (`UnoQCriticNet`)

Because UNO card slots have fixed semantic identities ($54$ canonical types), full self-attention over card tokens incurs unnecessary quadratic cost relative to dense table projections. Both `UnoActorNet` ($2.24\text{M}$ parameters) and `UnoQCriticNet` ($2.19\text{M}$ parameters) share a hybrid backbone (`UnoHybridBackbone`):

1. **Dense Card-Table Encoder:** Flattens the normalized card table and concatenates `global_features` ($388$ dims for the actor; $442$ for the critic), projecting via $\text{Linear} \to \text{RMSNorm} \to \text{SiLU}$ into $s_{\text{emb}} \in \mathbb{R}^{256}$.
2. **Masked Dilated-Conv History Encoder:** Embeds each history event field into $100$ dimensions (`actor_rel`: 16, `action_id`: 48, `color_before`: 12, `stack_before`: 12, `cards_drawn`: 12), projects to $d_{\text{hist}} = 128$, adds learned positional embeddings, and applies three residual 1D convolutions (`kernel_size=3`, dilations $d \in \{1, 2, 4\}$) with `GroupNorm(1, 128)` and `SiLU`. Valid-token masks are re-applied after every residual addition to prevent padding leakage.
3. **State-Conditioned 4-Query Cross-Attention with Null KV Token:** Projects $s_{\text{emb}}$ into 4 queries ($4$ heads, $d_k = 32$) attending over $49$ key-value tokens: $48$ history states prepended by a single learned null token $z_{\text{null}} \in \mathbb{R}^{128}$ that is always unmasked. The null token guarantees a well-defined softmax denominator on Turn 0 when all 48 history slots are padded, eliminating NaN gradients under `bfloat16` mixed precision. The flattened attention output ($\mathbb{R}^{512}$) is concatenated with $s_{\text{emb}}$ ($\mathbb{R}^{256}$) and masked mean-pooled history ($\mathbb{R}^{128}$).
4. **Pre-Norm SwiGLU ResMLP Trunk and Output Heads:** Fuses the $896$-dim representation to $d_{\text{trunk}} = 512$, followed by 4 pre-RMSNorm SwiGLU residual blocks ($d_{\text{ff}} = 200$) and final RMSNorm.
   - `UnoActorNet` emits policy logits $z_\theta(o) \in \mathbb{R}^{61}$ and auxiliary Win/Draw/Loss (WDL) logits $w_\theta(o) \in \mathbb{R}^3$ (via a $512 \to 128 \to 3$ MLP).
   - `UnoQCriticNet` emits bounded action values $Q_\phi(s, \cdot) = \tanh(W_q h) \in [-1, 1]^{61}$.

### 3.3 Hard-Masked Autoregressive Belief Network (`UnoBeliefNet`)

We factorize the posterior over opponent hands $h^{(-i)}$ of known public size $k = \sum_{c=0}^{53} h^{(-i)}_c$ by mapping each multiset to its unique non-increasing sequence $c_0 \ge c_1 \ge \dots \ge c_{k-1}$:

$$p_\psi(h^{(-i)} \mid I_i) = \prod_{j=0}^{k-1} p_\psi\!\big(c_j \mid I_i,\, h_{<j},\, e^{(j)},\, c_{j-1},\, k - j\big)$$

where $h_{<j} \in \mathbb{Z}_{\ge 0}^{54}$ is the multiset picked so far, $e^{(j)} = E^{(i)} - h_{<j}$ is the remaining eligible pool, and $c_{-1} = 53$ (with a dedicated BOS embedding token $54$).

**Architecture ($2.42\text{M}$ parameters).** The encoder matches the actor's Board-GEMM + Dilated-Conv + 4-Query Cross-Attention pipeline (fused to $z_{\text{enc}} \in \mathbb{R}^{256}$), with $15\%$ stochastic dropout over valid history tokens during training to prevent over-reliance on self-play-specific action patterns. The decoder conditions on the sufficient-statistic vector $[z_{\text{enc}},\, h_{<j}/4,\, e^{(j)}/4,\, \text{Emb}(c_{j-1}),\, (k-j)/20] \in \mathbb{R}^{429}$, passing through 3 pre-RMSNorm SwiGLU residual blocks ($d_{\text{dec}} = 384$, $d_{\text{ff}} = 448$) to emit 54 card logits. At test time, $z_{\text{enc}}$ is computed once per root state and expanded across $K$ parallel world samples.

**Zero-Dead-End Canonical Descending Mask.** At autoregressive step $j \in \{0, \dots, k-1\}$, let $m_j = k - j$ be the remaining cards needed. We restrict support to the legal set:

$$\mathcal{L}(e^{(j)}, c_{j-1}, m_j) = \left\{ c \in \{0, \dots, 53\} \;\middle|\; (c \le c_{j-1}) \;\wedge\; (e^{(j)}_c > 0) \;\wedge\; \left(\sum_{u=0}^{c} e^{(j)}_u \ge m_j\right) \right\}.$$

**Proposition 1 (Bijectivity and Zero-Dead-End Guarantee).** *Suppose $E^{(i)} \in \mathbb{Z}_{\ge 0}^{54}$ satisfies $\sum_{u=0}^{53} E^{(i)}_u \ge k$. Then every sequence $(c_0, \dots, c_{k-1})$ sampled sequentially from $\mathcal{L}(e^{(j)}, c_{j-1}, k - j)$ terminates with a valid multiset $h \le E^{(i)}$ of exact size $k$ (zero dead ends), and every valid multiset $h \le E^{(i)}$ of size $k$ corresponds to exactly one legal sequence.*

*Proof.* Uniqueness follows directly from enforcing $c_0 \ge c_1 \ge \dots \ge c_{k-1}$. For non-emptiness, we proceed by induction on $j$. At $j = 0$, $e^{(0)} = E^{(i)}$, $c_{-1} = 53$, and $\sum_{u=0}^{53} e^{(0)}_u \ge k = m_0$. Suppose at step $j$ we hold $\sum_{u=0}^{c_{j-1}} e^{(j)}_u \ge m_j \ge 1$. Let $c^* = \max \{u \le c_{j-1} : e^{(j)}_u > 0\}$; this maximum exists because the cumulative sum is at least $1$, and $\sum_{u=0}^{c^*} e^{(j)}_u = \sum_{u=0}^{c_{j-1}} e^{(j)}_u \ge m_j$, so $c^* \in \mathcal{L}(e^{(j)}, c_{j-1}, m_j) \neq \emptyset$. For any chosen $c_j \in \mathcal{L}$, decrementing $e^{(j+1)} = e^{(j)} - \mathbf{1}_{c_j}$ preserves $e^{(j+1)} \ge 0$ (since $e^{(j)}_{c_j} \ge 1$) and yields:

$$\sum_{u=0}^{c_j} e^{(j+1)}_u = \left(\sum_{u=0}^{c_j} e^{(j)}_u\right) - 1 \ge m_j - 1 = m_{j+1}.$$

Thus the invariant holds for step $j+1$, completing the induction. $\square$

**Analytical Calibration Baseline.** We benchmark belief quality against the exact multivariate hypergeometric prior over $E^{(i)}$:

$$\text{NLL}_{\text{HG}}(h \mid E) = \log \binom{\sum_c E_c}{\sum_c h_c} - \sum_{c=0}^{53} \log \binom{E_c}{h_c},$$

which assigns exact probability under uninformative sampling without replacement given all public card counts and reshuffle provenance.

---

## 4. Self-Play Blueprint and Belief Training

### 4.1 Non-Alternating VRPO Expected SARSA($\lambda$)

Standard Generalized Advantage Estimation (GAE) suffers from irreducible action-sampling variance in stochastic self-play equilibria even when the value critic is exact (Fan & Farina, 2026). Following Variance-Reduced Policy Optimization (VRPO), we train a centralized action-value critic $Q_\phi(s_t, a_t)$ with privileged opponent hand observations and compute expected state values $V_{\text{exp}}(s_t) = \sum_{a} \pi_\theta(a \mid o_t)\, Q_\phi(s_t, a)$ to average out action-sampling noise.

Because UNO allows consecutive moves by the same player (`Skip`/`Reverse`), we generalize the two-player zero-sum backward trace using the turn-continuity sign $\sigma_t = 2 \cdot \mathbb{I}(p_{t+1} = p_t) - 1 \in \{+1, -1\}$:

$$\delta_t = r_t + (1 - d_t)\,\sigma_t\, V_{\text{exp}}(s_{t+1}) - Q_\phi(s_t, a_t),$$

$$e_t = \delta_t + (1 - d_t)\,\lambda\,\sigma_t\, e_{t+1}, \qquad Q^{\text{target}}(s_t, a_t) = \operatorname{clip}\!\big(Q_\phi(s_t, a_t) + e_t,\,-1,\,1\big),$$

$$\hat{A}_t = Q^{\text{target}}(s_t, a_t) - V_{\text{exp}}(s_t),$$

with $\lambda = 0.95$, zero discounting ($\gamma_{\text{RL}} = 1$ over finite horizon $H_{\max} = 200$), and terminal flag $d_t \in \{0, 1\}$. Advantages are standardized strictly across choice states ($|\mathcal{A}_{\text{legal}}(s_t)| > 1$). The critic is updated via Smooth L1 loss against $Q^{\text{target}}(s_t, a_t)$.

### 4.2 Two-Stage Magnet Regularization (Dual-Anchor EMAgnet)

Unregularized self-play PPO can cycle or collapse onto exploitable deterministic policies. To stabilize convergence toward an approximate equilibrium while allowing dominated actions (e.g., gratuitous voluntary draws) to decay, we employ a two-stage reverse-KL regularization objective over choice states:

$$\mathcal{L}_{\text{actor}}(\theta) = \mathcal{L}_{\text{PPO}}(\theta) + \alpha_{\text{mag}}\, D_{\text{KL}}\!\big(\pi_\theta \,\|\, \pi_{\text{mag}}\big) + \alpha_{\text{floor}}\, D_{\text{KL}}\!\big(\pi_\theta \,\|\, U\big) + \beta_{\text{step}}\, D_{\text{KL}}\!\big(\pi_\theta \,\|\, \pi_{\text{old}}\big) + 0.25\, \mathcal{L}_{\text{WDL}}(\theta),$$

where $\mathcal{L}_{\text{PPO}}$ uses clipping $\epsilon = 0.2$, $\beta_{\text{step}} = 0.02$ provides trust-region damping across PPO epochs, $U$ is the uniform distribution over legal actions, and $\mathcal{L}_{\text{WDL}}$ is cross-entropy against backward-propagated terminal/bootstrapped Win-Draw-Loss targets (reversing Win/Loss channels whenever $\sigma_t = -1$).

- **Stage 1 ($0\text{M} \to 30\text{M}$ steps):** Uniform legal magnet ($\pi_{\text{mag}} = U$), annealing $\alpha_{\text{mag}}: 0.10 \to 0.015$ linearly with $\alpha_{\text{floor}} = 0$.
- **Stage 2 ($30\text{M} \to 100\text{M}$ steps):** Parameter-space EMAgnet (Maidment et al., 2026). At $30\text{M}$ steps, $\theta_{\text{ema}}$ is initialized from $\theta$ and updated after each rollout iteration via $\theta_{\text{ema}} \leftarrow \rho \theta_{\text{ema}} + (1 - \rho)\theta$ ($\rho = 0.985$). We set $\pi_{\text{mag}} = \pi_{\theta_{\text{ema}}}$ with $\alpha_{\text{mag}}: 0.04 \to 0.01$, paired with a small uniform dual-anchor floor $\alpha_{\text{floor}}: 0.006 \to 0.002$ to prevent late-stage entropy collapse.

### 4.3 Exact On-Policy $S_4$ Symmetry Augmentation

Applying random $S_4$ permutations post-hoc inside PPO minibatches breaks on-policy importance ratios unless the rollout policy itself is equivariant. Instead, at every rollout step $t$ and environment $b$, we sample $\sigma_{t,b} \sim \operatorname{Unif}(S_4)$, transform the observation to $\tilde{o}_{t,b} = \sigma_{t,b} \cdot o_{t,b}$, sample $\tilde{a}_{t,b} \sim \pi_{\theta_{\text{old}}}(\cdot \mid \tilde{o}_{t,b})$, store $(\tilde{o}_{t,b}, \tilde{a}_{t,b}, \log \pi_{\theta_{\text{old}}}(\cdot \mid \tilde{o}_{t,b}))$ directly in the on-policy buffer, and execute the inverse-mapped action $\sigma_{t,b}^{-1}(\tilde{a}_{t,b})$ in the environment. This preserves exact initial importance ratio $r_t = 1$ and $D_{\text{KL}}(\pi_\theta \,\|\, \pi_{\text{old}}) = 0$ at the start of each PPO update while exposing all networks to all $24$ color permutations.

### 4.4 Streaming Diverse-Mixture Belief Training

Training a belief model purely on self-play trajectories causes severe miscalibration when facing heuristic or human opponents (who rarely draw voluntarily). We train `UnoBeliefNet` over $20\text{M}$ positions from a streaming circular buffer (capacity $32{,}768$) populated by $256$ parallel environments running a fixed opponent mixture: $50\%$ Blueprint vs. Blueprint, $20\%$ Blueprint vs. high-temperature ($T = 1.5$) or historical-snapshot Blueprint, $20\%$ Blueprint vs. `ExpertHeuristicBot`, and $10\%$ Blueprint vs. `GreedyBot` / `RandomBot`. Crucially, $S_4$ color permutations are applied *before* unpacking ground-truth opponent hands into canonical descending order so that target sequences always satisfy the descending mask constraint.

---

## 5. Test-Time Search Under Opponent-Model Mismatch

### 5.1 Rollout Overfitting in Single-Policy Update-Equivalence Search

Update-equivalence search in Ataraxos (Sokota et al., 2026) samples $K$ hidden worlds from the belief model, evaluates each candidate root action via blueprint rollouts, and computes a local policy improvement via Magnetic Mirror Descent (MMD; Sokota et al., 2023). In preliminary experiments, pure blueprint rollouts improved head-to-head play against the Blueprint itself ($52.0\%$), but degraded performance against `ExpertHeuristicBot` and adversarial exploiters. Because the 100M-step Blueprint voluntarily draws $12.45\%$ of the time to hoard Wilds and stack counters, single-policy rollouts systematically assumed opponents would behave similarly—overvaluing passive lines that fail against aggressive card-shedding opponents.

### 5.2 Three-Style Portfolio Rollouts and Entropic Soft-Minimax MMD

To hedge against opponent-model mismatch without training separate opponent policies, we partition the $K_{\text{eff}} = \min\!\big(K,\, 256,\, \max(32, \lfloor W_{\max}/|\mathcal{A}_{\text{legal}}|\rfloor)\big)$ belief-sampled worlds across three opponent rollout styles $m \in \{0, 1, 2\}$ with style weights $w = (w_0, w_1, w_2)$:

- **Style 0 (Blueprint Equilibrium):** Greedy argmax of $\pi_{\text{bp}}$ (preserves voluntary Wild/stack hoarding).
- **Style 1 (Aggressive No-Voluntary-Draw):** Masks `draw` ($a = 60$) whenever any card ($0\text{--}59$) is legal, taking the argmax of $\pi_{\text{bp}}$ over playable cards.
- **Style 2 (Unpredictable Stochastic):** Samples from $\operatorname{softmax}(z_{\text{bp}} / 2.0)$ over legal actions.

All candidate root actions $a \in \mathcal{A}_{\text{legal}}$ are evaluated on the *same* $K_{\text{eff}}$ opponent hands, draw-pile shuffles, and per-world RNG streams (Common Random Numbers; CRN) via batched C++ rollouts up to depth $D$, with non-terminal leaves evaluated by the actor's WDL head $V(s) = P(\text{Win}) - P(\text{Loss})$ (or centralized critic expectation when available).

Let $R_{a,k} \in [-1, 1]$ denote the root-player return for action $a$ in world $k$, and let $\bar{Q}(a, m) = \frac{1}{|W_m|}\sum_{k \in W_m} R_{a,k}$ be the empirical mean under style $m$. We aggregate across styles via the entropic risk measure (soft-minimax) with risk aversion $\gamma \ge 0$:

$$Q_{\text{rob}}(a) = \begin{cases} -\dfrac{1}{\gamma} \log \displaystyle\sum_{m=0}^{2} w_m \exp\!\big(-\gamma\, \bar{Q}(a, m)\big), & \gamma > 0, \\[10pt] \displaystyle\sum_{m=0}^{2} w_m \bar{Q}(a, m), & \gamma = 0. \end{cases}$$

For $\gamma > 0$, $Q_{\text{rob}}(a)$ smoothly interpolates between expected value ($\gamma \to 0$) and worst-case minimax ($\gamma \to \infty$), penalizing brittle moves that score high against Style 0 but collapse against Style 1 or 2.

**Floored Blueprint Prior and Empirical-Bayes Shrinkage.** Because mature blueprints frequently place $> 99\%$ probability mass on a single move, a pure multiplicative prior can suppress genuine tactical refutations; conversely, small Monte Carlo estimation noise should not flip confident blueprint decisions. We address both effects jointly:

1. **Prior Floor:** Mix the blueprint with uniform legal probability, $\tilde{\pi}_{\text{bp}}(a) = (1 - \epsilon_{\text{floor}})\pi_{\text{bp}}(a) + \epsilon_{\text{floor}} U(a)$ ($\epsilon_{\text{floor}} = 0.03$), preventing lockout without distorting mixed turns.
2. **Paired Empirical-Bayes Shrinkage:** Define the robust advantage $\hat{A}(a) = Q_{\text{rob}}(a) - \sum_{a'} \tilde{\pi}_{\text{bp}}(a') Q_{\text{rob}}(a')$ and paired world advantages $A_{a,k} = R_{a,k} - \sum_{a'} \tilde{\pi}_{\text{bp}}(a') R_{a',k}$. Using the stratified variance proxy $\widehat{\text{SE}}^2(a) = \sum_{m=0}^2 w_m^2 \frac{\operatorname{Var}_{k \in W_m}(A_{a,k})}{|W_m|}$, we apply James-Stein-style shrinkage:
$$\tilde{A}(a) = \frac{\hat{A}(a)^2}{\hat{A}(a)^2 + c_{\text{eb}}\, \widehat{\text{SE}}^2(a) + 10^{-8}}\, \hat{A}(a), \qquad c_{\text{eb}} = 1.0.$$
3. **Closed-Form MMD Update:** Finally, we execute one negative-entropy Magnetic Mirror Descent step with step size $\eta$ and uniform magnet weight $\tau$:
$$\pi_{\text{search}}(a) \propto \left[\tilde{\pi}_{\text{bp}}(a) \cdot U(a)^{\eta \tau} \cdot \exp\!\big(\eta \tilde{A}(a)\big)\right]^{\frac{1}{1 + \eta \tau}}.$$

### 5.3 Tournament-Fair Online Bayesian Opponent Tracking

When adaptive tracking is enabled, an `OnlineOpponentTracker` updates the style posterior $w^{(t)}$ strictly from public action history without peeking at hidden cards. During ply-1 rollouts of the agent's previous turn, we cache the marginalized opponent action distribution $\bar{P}^{(m)}(a_{\text{opp}})$ under each style $m \in \{0, 1, 2\}$ for the chosen root action (at zero extra neural forward passes). Upon observing the opponent's actual public action $a^*_{\text{opp}}$, we verify that the opponent acted exactly once (skipping updates on self extra-turns and flushing stale caches if the opponent chained `Skip`/`Reverse`), compute clipped likelihoods $L_m = \max(\bar{P}^{(m)}(a^*_{\text{opp}}), 0.01)$, and apply a prior-regularized Bayes update:

$$w^{(t)}_m \propto \big(0.85\, w^{(t-1)}_m + 0.15\, w^{\text{prior}}_m\big)\, L_m,$$

followed by a $0.12$ minimum floor per style and renormalization to guard against adversarial baiting. Simultaneously, an exponential moving average of Blueprint surprisal, $S_t = 0.65\, S_{t-1} + 0.35\,(-\log L_0)$, dynamically tempers the belief sampler ($T_b \in [1.0, 1.6]$, $u_{\text{mix}} \in [0.03, 0.25]$) when opponent behavior diverges from the blueprint distribution. Across consecutive rounds in interactive play, the tracker optionally retains a decayed posterior ($0.65\, w + 0.35\, w^{\text{prior}}$).

### 5.4 Tier-2 Low-Card Endgame Subgame Solving (Tabular PDCFR+)

In low-card endgames ($\|h^{(i)}\| \le 3$ and $\|h^{(-i)}\| \le 3$, $|\mathcal{A}_{\text{legal}}| \ge 2$), exact tactical sequencing dominates. Our optional Hybrid mode invokes a depth-limited 3-ply tabular subgame solver using **Predictive Discounted CFR+** (PDCFR+; Xu et al., 2024):

1. Sample $K$ belief hands and deduplicate to the top $M \le 16$ highest-posterior opponent hands with normalized weights $\{w_m\}_{m=1}^M$.
2. Expand a 3-ply extensive-form subgame resolving extra turns and draw stacks; evaluate all non-terminal depth-3 leaves in a single batched neural forward pass.
3. Run $T = 150$ iterations of tabular PDCFR+ ($\alpha = 2.0$, $\beta = 0.5$, $\gamma = 2.0$):
   $$\sigma^t(I, a) \propto \big[R^{t-1}(I, a) + r^{t-1}(I, a)\big]_+, \qquad R^t(I, a) = \big[d_t(R^{t-1}) R^{t-1}(I, a) + r^t(I, a)\big]_+,$$
   with $d_t(R) = \frac{t^\alpha}{t^\alpha + 1}$ for $R > 0$ (and $\beta$ otherwise), and quadratic strategy averaging $\bar{\sigma}^t = \left(\frac{t}{t+1}\right)^\gamma \bar{\sigma}^{t-1} + \sigma^t$.
4. Anchor the resulting root average strategy to the blueprint: $\pi_{\text{hybrid}} = 0.90\, \bar{\sigma}_{\text{root}} + 0.10\, \pi_{\text{bp}}$.

---

## 6. Experimental Evaluation

### 6.1 Evaluation Protocol and Baselines

Card deals introduce high variance in single UNO games. All strength evaluations therefore use **mirrored duplicate decks**: each shuffled 108-card deck seed is played twice with seats swapped, canceling first-order deal asymmetry. Draws count as $0.5$ wins. We report approximate two-sided $95\%$ confidence intervals via the conservative unpaired binomial bound $\pm 1.96\sqrt{\hat{p}(1-\hat{p})/N}$ (note that paired duplicate deals generally tighten true variance relative to this upper bound).

We evaluate against four opponents:
- **`RandomBot`:** Uniformly random legal action.
- **`GreedyBot`:** Never voluntarily draws; prioritizes non-wild cards over wilds.
- **`ExpertHeuristicBot`:** Hand-crafted 1v1 baseline implementing same-type stack countering into its most abundant color, `Skip`/`Reverse` tempo chaining, urgent `+4` punishment when the opponent holds $\le 2$ cards, and abundant-color card shedding with zero voluntary draws.
- **15M-Step Neural Exploiter (`runs/exploiter_20m/best.pt`):** Dedicated best-response agent warm-started from the frozen 100M Blueprint and trained via VRPO-PPO strictly on exploiter turns for $15\text{M}$ steps against the frozen Blueprint.

### 6.2 Blueprint Playing Strength and Emergent Strategy

Table 1 reports zero-search performance of the 100M-step Blueprint ($\approx 2.45\text{M}$ self-play games, $\approx 1.8\text{ ms/move}$).

| Opponent | Duplicate Decks (Games) | Blueprint Win Rate | Unpaired 95% CI Bound |
| :--- | :---: | :---: | :---: |
| `RandomBot` | 500 (1,000) | **98.6%** | $\pm 0.7\%$ |
| `10M-Step Self Snapshot` | 250 (500) | **77.3%** | $\pm 3.7\%$ |
| `GreedyBot` | 250 (500) | **72.3%** | $\pm 3.9\%$ |
| `ExpertHeuristicBot` | 250 (500) | **64.5%** | $\pm 4.2\%$ |

**Emergent Wild-Hoarding Diagnostic.** Running `scripts/diagnose_policy.py` across 500 games ($15{,}850$ Blueprint decision turns; 250 self-play + 250 vs. `ExpertHeuristicBot`) reveals structured, unshaped strategic behavior:
- The Blueprint executes a voluntary draw (choosing `draw` while holding $\ge 1$ playable card at `stack == 0`) on **$12.45\%$** of turns.
- Conditioned on voluntary draws, **$89.5\%$** occur when *only* `Wild` or `Wild +4` is playable, **$4.4\%$** occur when *only* `+2` (or `+2`/Wild) is playable, and only **$6.1\%$** occur when standard colored cards (`0`–`9`, `Skip`, `Reverse`) are playable. Thus **$93.9\%$** of voluntary draws function as deliberate endgame resource preservation.

### 6.3 Belief Calibration and Provenance Verification

Evaluated across $50{,}048$ game positions (spanning hundreds of discard reshuffles), `compute_eligible` exhibited **$0$ provenance violations** ($100\%$ satisfaction of $0 \le h^{(-i)} \le E^{(i)}$). After 20M training positions, `UnoBeliefNet` achieves a log-likelihood improvement of **$+1.47$ nats/hand** (train) and **$+1.19$ nats/hand** (validation) over the exact analytical multivariate hypergeometric prior ($\exp(1.19) \approx 3.29\times$ higher geometric mean likelihood assigned to the true hidden hand).

### 6.4 Controlled 2,400-Game Search Ablation

We conducted a 4-way controlled ablation (`scripts/eval_tournament.py`) across **100 common random duplicate decks** ($200$ mirrored games per opponent cell; $600$ games per configuration; $2{,}400$ total games) using identical deck seeds across all contenders. Search configurations used $W_{\max} = 512$, $D = 14$, $\eta = 8.0$, $\tau = 0.002$, $\epsilon_{\text{floor}} = 0.03$, $c_{\text{eb}} = 1.0$, $\gamma = 4.0$, and deterministic argmax action selection.

| Agent Configuration | vs. 100M Blueprint (200g) | vs. ExpertBot (200g) | vs. 15M Exploiter (200g) | 3-Axis Avg (600g) | $\Delta$ vs. BP |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **A.** Pure 100M Blueprint | 50.0% *(100–100)* | 61.0% *(122–78)* | 55.0% *(110–90)* | 55.3% *(332–268)* | — |
| **B.** Static Risk-Averse Portfolio *(Tier-1)* | **53.0%** *(106–94)* | **66.0%** *(132–68)* | 56.0% *(112–88)* | **58.3%** *(350–250)* | **+3.0 pp** |
| **C.** Adaptive Bayesian Portfolio *(Tier-1)* | **53.0%** *(106–94)* | 65.5% *(131–69)* | 55.0% *(110–90)* | 57.8% *(347–253)* | +2.5 pp |
| **D.** Adaptive Bayesian Hybrid *(+ PDCFR+)* | 50.0% *(100–100)* | 64.5% *(129–71)* | **57.0%** *(114–86)* | 57.2% *(343–257)* | +1.9 pp |

*Ablation B uses static weights $w = (0.45, 0.35, 0.20)$, $u_{\text{mix}} = 0.12$, and $T_b = 1.15$. Ablations C and D dynamically adapt $w$, $u_{\text{mix}} \in [0.03, 0.25]$, and $T_b \in [1.0, 1.6]$ via `OnlineOpponentTracker`.*

**Statistical and Methodological Analysis:**
1. **Consistent Lift Over Blueprint, Modest Separation Among Portfolio Variants:** All three portfolio search configurations outperform the pure Blueprint on the 3-axis average ($+1.9$ to $+3.0\text{ pp}$), with the largest gains against the OOD `ExpertHeuristicBot` ($+3.5$ to $+5.0\text{ pp}$). However, given $N = 200$ games per cell (unpaired $\text{SE} \approx 3.4\%$ per cell; $\approx 2.0\%$ over 600 games), the $0.5\text{--}1.1\text{ pp}$ differences *among* Ablations B, C, and D fall within finite-sample noise and should not be over-interpreted as a strict ordering.
2. **Exploiter Evaluation Nuance:** Against the 15M-step Exploiter, even the frozen Blueprint scored $55.0\%$ ($110\text{–}90$). Two factors account for this: (i) the 100M Blueprint exhibits low empirical exploitability under a 15M-step PPO best-response budget, and (ii) `eval_tournament.py` evaluates agents with deterministic argmax (`deterministic=True`), whereas the exploiter was trained under stochastic sampling (`temperature=1.0`), which can degrade mixed-strategy responses. Notably, Hybrid PDCFR+ achieved the highest point estimate against the Exploiter ($57.0\%$), consistent with tighter endgame equilibrium defense.
3. **Production Deployment Parameterization:** While Ablation B ($\gamma = 4.0, \eta = 8.0$) achieved the highest 600-game point estimate in the static ablation matrix, subsequent interactive deployment (`web/js/risk-averse-search.js` and `scripts/serve.py`'s `auto` profile) pairs cross-round persistent Bayesian style tracking (`carryover = 0.65`) with expected-value aggregation ($\gamma = 0.0$, $\eta = 24.0$, adaptive $u_{\text{mix}} \in [0.03, 0.25]$), while retaining Ablation B as an explicit server mode (`risk_averse` / `static`).

### 6.5 Systems Throughput and Cross-Runtime Parity

| Verification Target | Benchmark Scope | Measured Result |
| :--- | :--- | :--- |
| C++ `VecUnoEnv` Throughput | 512 parallel envs, 10 threads, Apple Silicon (`-O3`) | **$7.80 \times 10^6$ steps/s** ($40{,}408$ games/s; $37.3\text{ MB}$ RAM; $\approx 1{,}850\times$ faster than Python `uno-gym` at $\approx 4.2\text{k}$ steps/s) |
| C++ vs. Reference `uno-gym` | 10,000 full games ($1.90\text{M}$ steps, 9,127 reshuffles) | **0 mismatches** across all 61 legal action mask bits and transitions |
| PyTorch FP32 vs. ONNX Export | 100 sampled game states (`opset 17`, explicit attention) | **100/100 argmax match**; max abs. diff $1.97 \times 10^{-6}$ (Actor), $1.04 \times 10^{-6}$ (Critic) |
| Browser JS vs. C++ Parity | 20 full games ($4{,}000$ decision steps) | **4,000/4,000 exact match** ($0.0000$ max feature diff; exact mask and rollout parity) |
| Client-Side WebGPU / WASM | `ataraxos_actor.onnx` (8.58 MB) + `belief_enc/dec` (9.27 MB) | Single forward pass $< 1\text{ ms}$ (WebGPU) / $\sim 8\text{ ms}$ (WASM); search $\sim 40\text{--}120\text{ ms}$ (192 worlds WebGPU) or up to 512 worlds ($D=14$) in non-blocking Web Worker |

To guarantee 100% native WebGPU execution without CPU fallbacks, `scripts/export_onnx.py` replaces fused `scaled_dot_product_attention` with explicit `MatMul -> Scale -> Add(mask) -> Softmax -> MatMul` primitives and embeds legal-action masking directly inside the ONNX graph.

---

## 7. Limitations and Future Work

1. **Finite-Sample Evaluation Variance and Human Play:** At 200 duplicate games per ablation cell, subtle differences between static risk-averse ($\gamma = 4.0$) and online Bayesian ($\gamma = 0.0$ vs. $\gamma = 4.0$) aggregation remain statistically overlapping. Scaling evaluations to $\ge 1{,}000$ duplicate decks per cell, reporting paired deck-level bootstrap CIs, and evaluating against skilled human players remain important next steps.
2. **Exploitability Measurement:** Exact best-response exploitability is intractable for full 108-card 1v1 UNO. While our 15M-step neural exploiter provides an empirical lower bound, evaluating stochastic best responses (matching training temperature) and training larger-budget exploiters from scratch would provide a stricter Nash-approximation diagnostic.
3. **Variance Proxy Under Nonlinear Risk Aggregation:** Under $\gamma > 0$, our Empirical-Bayes shrinkage uses the stratified linear variance of paired world advantages $A_{a,k}$ rather than the delta-method standard error of the nonlinear entropic risk functional $Q_{\text{rob}}(a)$. Deriving an exact bootstrap or influence-function variance estimator for $Q_{\text{rob}}$ is a clean theoretical refinement.
4. **Fixed Opponent Portfolio and Browser Scope:** The three-style portfolio covers blueprint, aggressive, and noisy play via zero-cost policy transformations, but cannot represent qualitatively distinct human strategies (e.g., deliberate color-trapping). Furthermore, the engine is restricted to 1v1 play; extending to 3–4 player UNO introduces coalition/kingmaking equilibria and non-zero-sum dynamics. Finally, Tier-2 endgame PDCFR+ currently runs only on the Python backend and is not yet ported to the browser Web Worker.

---

## 8. Conclusion

Ataraxos-UNO demonstrates that modern imperfect-information RL techniques—non-alternating VRPO Expected SARSA($\lambda$), Dual-Anchor EMAgnet regularization, provenance-exact autoregressive belief modeling, and risk-averse portfolio MMD search—can be trained on a single GPU in a few hours and deployed with exact numerical parity inside a web browser. Our ablations highlight both the effectiveness of portfolio rollouts in countering rollout overfitting against OOD opponents and the importance of exact card-counting provenance and statistical rigor when evaluating high-variance card games.

---

## References

- **Brown, N., & Sandholm, T. (2019).** Solving imperfect-information games via discounted regret. *Proceedings of the AAAI Conference on Artificial Intelligence (AAAI-19)*, 33(01), 1829–1836.
- **Fan, Z., & Farina, G. (2026).** GAE falls short in imperfect-information self-play reinforcement learning. *arXiv preprint arXiv:2605.19235*.
- **Farina, G., Kroer, C., & Sandholm, T. (2021).** Faster game solving via predictive Blackwell approachability: Connecting regret matching and mirror descent. *Proceedings of the AAAI Conference on Artificial Intelligence (AAAI-21)*, 35(6), 5363–5371.
- **Maidment, T., Lanier, J. B., McDonald, C., Tsang, N., Vinitsky, E., Fox, R., Wang, A., & Kerr, W. N. (2026).** EMAgnet: Parameter-space EMA regularization for policy gradient self-play in large games. *NExT-Game 2026 (ICML 2026 Workshop)*. *arXiv preprint arXiv:2606.23995*.
- **Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017).** Proximal policy optimization algorithms. *arXiv preprint arXiv:1707.06347*.
- **Sokota, S., D'Orazio, R., Kolter, J. Z., Loizou, N., Lanctot, M., Mitliagkas, I., Brown, N., & Kroer, C. (2023).** A unified approach to reinforcement learning, quantal response equilibria, and two-player zero-sum games. *International Conference on Learning Representations (ICLR 2023)*. *arXiv preprint arXiv:2206.05825*.
- **Sokota, S., Vinitsky, E., Hu, H., Fan, Z., Kolter, J. Z., & Farina, G. (2026).** Scalable decision-making for games of imperfect information. *Nature*, 658(8134), 55–59. https://doi.org/10.1038/s41586-026-11036-y (*arXiv:2511.07312*).
- **Xu, H., Li, K., Liu, B., Fu, H., Fu, Q., Xing, J., & Cheng, J. (2024).** Minimizing weighted counterfactual regret with optimistic online mirror descent. *Proceedings of the 33rd International Joint Conference on Artificial Intelligence (IJCAI 2024)*. *arXiv preprint arXiv:2404.13891*.
- **Zinkevich, M., Johanson, M., Bowling, M., & Piccione, C. (2007).** Regret minimization in games with incomplete information. *Advances in Neural Information Processing Systems (NeurIPS 2007)*, 20.

---

## Appendix A: Hyperparameter Summary

### A.1 Blueprint Self-Play Training (`uno_ataraxos/train_blueprint.py`)

| Parameter | Value |
| :--- | :--- |
| Total environment steps | $100{,}000{,}000$ ($\approx 2.45\text{M}$ games) |
| Parallel environments ($B$) / Rollout length ($T$) | $512$ / $64$ ($32{,}768$ transitions/iter) |
| PPO epochs / Minibatch size / Clip $\epsilon$ | $2$ / $1{,}024$ / $0.2$ |
| VRPO $\lambda$ / Discount $\gamma_{\text{RL}}$ | $0.95$ / $1.0$ |
| Optimizer / Weight decay / Grad clip | AdamW / $10^{-4}$ / $0.5$ |
| Actor LR / Critic LR (cosine schedule) | $3\times 10^{-4} \to 5\times 10^{-5}$ / $5\times 10^{-4} \to 10^{-4}$ |
| Step KL weight $\beta_{\text{step}}$ / WDL loss weight | $0.02$ / $0.25$ |
| Stage 1 ($0\text{--}30\text{M}$ steps) | Uniform magnet, $\alpha_{\text{mag}}: 0.10 \to 0.015$, $\alpha_{\text{floor}} = 0$ |
| Stage 2 ($30\text{--}100\text{M}$ steps) | EMAgnet ($\rho = 0.985$), $\alpha_{\text{mag}}: 0.04 \to 0.01$, $\alpha_{\text{floor}}: 0.006 \to 0.002$ |
| Symmetry augmentation | Per-step on-policy $S_4$ ($24\times$) |

### A.2 Belief Network Training (`uno_ataraxos/train_belief.py`)

| Parameter | Value |
| :--- | :--- |
| Total positions / Replay buffer capacity | $20{,}000{,}000$ / $32{,}768$ |
| Parallel environments / Batch size | $256$ / $256$ |
| History token dropout / $S_4$ augmentation | $0.15$ / Pre-unpacking per-sample $S_4$ |
| Learning rate / Schedule / Grad clip | $3\times 10^{-4}$ (default script $4\times 10^{-4}$) / Cosine to $0.1\times$ / $1.0$ |
| Opponent mixture (256 envs) | 50% BP–BP, 20% BP–HighTemp/Snap, 20% BP–Expert, 10% BP–Greedy/Random |

### A.3 Test-Time Search Configurations

| Parameter | Ablation B (Static Risk-Averse) | Browser / Server `auto` (Adaptive EV) | Tier-2 Endgame PDCFR+ |
| :--- | :---: | :---: | :---: |
| Portfolio weights $(w_0, w_1, w_2)$ | $(0.45, 0.35, 0.20)$ (fixed) | Prior $(0.45, 0.35, 0.20)$, online Bayes | — |
| Entropic risk aversion $\gamma$ | $4.0$ | $0.0$ (expected value) | — |
| MMD $\eta$ / magnet $\tau$ | $8.0$ / $0.002$ | $24.0$ / $0.002$ | — |
| Prior floor $\epsilon_{\text{floor}}$ / EB shrink $c_{\text{eb}}$ | $0.03$ / $1.0$ | $0.03$ / $1.0$ | — |
| Belief temp $T_b$ / uniform mix $u_{\text{mix}}$ | $1.15$ / $0.12$ | Adaptive $[1.0, 1.6]$ / $[0.03, 0.25]$ | Inherited from tracker |
| World budget $W_{\max}$ / depth $D$ | $512$ / $14$ | Worker: $512/14$ (WebGPU), $96/8$ (WASM) | $M \le 16$, $3$-ply, $150$ iters |
| PDCFR+ $(\alpha, \beta, \gamma_{\text{strat}})$ / BP anchor | — | — | $(2.0, 0.5, 2.0)$ / $0.10$ |
