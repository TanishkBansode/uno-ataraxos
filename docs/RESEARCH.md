# Ataraxos-UNO: Imperfect-Information Self-Play, Hard-Masked Autoregressive Belief Modeling, and Portfolio Search for 1v1 UNO

**Technical Report** · Repository: [`uno-ataraxos`](https://github.com/TanishkBansode/uno-ataraxos)

---

## Abstract

We present **Ataraxos-UNO**, a reinforcement learning and test-time search agent for two-player competitive UNO with same-type draw stacking, designed to run client-side in a web browser. Adapting the Ataraxos paradigm (Sokota et al., 2026) to a finite-deck shedding game with non-alternating turn dynamics, the system combines three components: (i) a 100M-step self-play blueprint trained via Variance-Reduced Policy Optimization (VRPO; Fan & Farina, 2026) with non-alternating Expected SARSA($\lambda$), two-stage EMAgnet regularization (Maidment et al., 2026), and exact on-policy $S_4$ color-permutation augmentation; (ii) a hard-masked autoregressive belief network over canonical descending hand multisets that guarantees zero dead-end samples and enforces exact post-reshuffle card provenance, improving opponent-hand log-likelihood by $+1.19$ nats/hand over an exact multivariate hypergeometric prior; and (iii) configurable test-time Magnetic Mirror Descent (MMD) search over belief-sampled worlds, including a three-style opponent rollout portfolio, online Bayesian opponent tracking, and entropic risk-averse aggregation to mitigate rollout overfitting against out-of-distribution (OOD) opponents. In mirrored duplicate-deck evaluations over 12{,}000 games per opponent, the 100M-step blueprint achieves a zero-search $61.24\%$ win rate ($\pm 0.79\%$, 95\% CI) against a tournament-oriented heuristic baseline and independently discovers strategic voluntary drawing ($12.45\%$ of turns, $93.9\%$ of which preserve Wild or stack-counter cards). A dedicated adversarial exploiter trained against the frozen blueprint for 40M steps converges to parity from the exploiter's side ($49.75\% \pm 0.75\%$) rather than finding an exploit, so empirical exploitability remains unmeasured. The earlier 1{,}800-game search comparison is underpowered (200 games per cell) and is not reported as a result. The trained actor and belief models ($\approx 17.8\text{ MB}$ ONNX) execute 100% client-side in a browser Web Worker via WebGPU/WASM with verified feature and rollout parity.

---

## 1. Introduction

Imperfect-information games (IIGs) require agents to reason jointly over hidden-state inference, strategic deception, and opponent modeling. Recently, Ataraxos (Sokota et al., 2026) demonstrated that regularized policy-gradient self-play paired with generative belief modeling and lightweight update-equivalence search achieves strong play across large hidden-information games at practical compute budgets.

Two-player (1v1) tournament UNO with same-type draw stacking provides a compact testbed with three structural properties that depart from standard alternating-turn games:

1. **Non-Alternating Action Chains.** Under official two-player UNO rules, both `Skip` and `Reverse` skip the opponent's turn (16 extra-turn cards in a 108-card deck), allowing consecutive multi-card sequences by the same player without interleaving opponent decisions.
2. **Finite-Deck Reshuffle Provenance.** Recycling the discard pile upon deck exhaustion partitions unseen cards into pre-reshuffle and post-reshuffle pools. Tracking public draws since the last reshuffle yields exact deterministic upper bounds on the opponent's hand multiset.
3. **Voluntary Draw Hoarding and Stack Escalation.** Players may legally draw a card even when holding playable cards—creating a trade-off between tempo and retaining Wild or draw-stack counters (`+2` on `+2`, `+4` on `+4`)—while same-type stacking induces sharp terminal swings.

### Contributions

- **Non-Alternating VRPO + EMAgnet Self-Play Blueprint.** We generalize VRPO Expected SARSA($\lambda$) with a turn-continuity sign factor $\sigma_t \in \{+1, -1\}$ for extra-turn chains, pair it with a two-stage uniform-to-EMAgnet schedule plus a small uniform KL floor, and maintain exact on-policy importance alignment ($r_t = 1$) under per-step $S_4$ color-permutation augmentation.
- **Provenance-Exact, Zero-Dead-End Autoregressive Belief Network.** We factorize $p(\mathcal{H}_{-i} \mid I_i)$ over canonical descending card multisets and prove that a cumulative-mass lower bound guarantees zero sampling dead ends while respecting exact 108-card and post-reshuffle provenance constraints.
- **Configurable Portfolio MMD Search & Online Style Tracking.** We examine rollout overfitting in single-policy update-equivalence search and formulate a parameterized family of MMD search variants—spanning single-policy, static risk-averse portfolio, and online Bayesian portfolio aggregation—supported by a dedicated neural exploiter for adversarial testing.
- **Parity-Verified Client-Side Web Deployment.** We export the actor and belief models to WebGPU-native ONNX and run the full belief-sampled search loop inside a non-blocking browser Web Worker with verified numerical and transition parity.

---

## 2. Preliminaries and Game Formalization

### 2.1 Game Model

We model 1v1 UNO as a finite-horizon, two-player, zero-sum imperfect-information extensive-form game with chance events (initial deal and discard reshuffles):

$$\Gamma = \langle \mathcal{N}, \mathcal{S}, (\mathcal{A}(s))_{s \in \mathcal{S}}, (\mathcal{I}_i)_{i \in \mathcal{N}}, \mathcal{P}, \mathcal{R} \rangle$$

where $\mathcal{N} = \{0, 1\}$. Full rule details are specified in [`RULES.md`](RULES.md); key structural constants are:

- **Deck and Card Space:** Exactly $108$ physical cards across $|\mathcal{C}| = 54$ canonical card types: for each color $c \in \{\text{r}, \text{g}, \text{b}, \text{y}\}$, one `0`, two each of `1`–`9`, and two each of `skip`, `reverse`, `draw_2` (100 colored cards), plus four neutral `wild` ($c = 52$) and four `wild_draw_4` ($c = 53$).
- **Action Space:** $|\mathcal{A}| = 61$ actions: $0\text{--}39$ (colored numbers), $40\text{--}51$ (colored `skip`/`reverse`/`draw_2`), $52\text{--}55$ (`wild` with declared color), $56\text{--}59$ (`wild_draw_4` with declared color), and $60$ (`draw`).
- **Turn Dynamics and Terminal Payoffs:** Players begin with 7 cards and a number card (`0`–`9`) on the discard pile. Playing `skip` or `reverse` keeps the turn with the acting player; playing `draw_2` or `wild_draw_4` increments the active penalty stack $k_{\text{stk}}$ by $+2$ or $+4$ and passes the turn. Under an active stack ($k_{\text{stk}} > 0$), only same-type draw counters or `draw` (absorbing all $k_{\text{stk}}$ cards) are legal. A player reaching $0$ cards wins immediately ($R_i = +1$, $R_{-i} = -1$). Games reaching $H_{\max} = 200$ plies or two consecutive empty-deck passes terminate and resolve by lower hand size (equal card counts yield a draw, $R_0 = R_1 = 0$).

### 2.2 Exact $S_4$ Color-Permutation Equivariance

Let $S_4$ denote the symmetric group on the four colors $\{0, 1, 2, 3\}$ ($|S_4| = 24$). Because UNO rules, deck multiplicities, and payoffs are invariant to relabeling colors, every $\sigma \in S_4$ induces bijections $\sigma_{\mathcal{C}}: \mathcal{C} \to \mathcal{C}$ (fixing neutral wilds $52, 53$) and $\sigma_{\mathcal{A}}: \mathcal{A} \to \mathcal{A}$ (fixing `draw` $= 60$) such that for any information state $I$, legal action mask $M(I)$, and Nash equilibrium $\pi^*$:

$$M(\sigma \cdot I)_{\sigma_{\mathcal{A}}(a)} = M(I)_a, \qquad \pi^*(\sigma_{\mathcal{A}}(a) \mid \sigma \cdot I) = \pi^*(a \mid I).$$

### 2.3 Finite-Deck Reshuffle Provenance

Let $N^{\text{deck}} \in \mathbb{Z}_{\ge 0}^{54}$ be the 108-card deck multiplicity vector, $h^{(i)} \in \mathbb{Z}_{\ge 0}^{54}$ player $i$'s private hand counts, and $d^{\text{pub}} \in \mathbb{Z}_{\ge 0}^{54}$ the counts currently visible in the discard pile. The unseen card multiset shared between the opponent's hand and the draw pile is:

$$U^{(i)}_c = N^{\text{deck}}_c - h^{(i)}_c - d^{\text{pub}}_c \qquad \forall c \in \{0,\dots,53\}.$$

Whenever the draw pile empties and discards (excluding the top card) are shuffled back into the deck, the recycled multiset $P^{\text{rec}} \in \mathbb{Z}_{\ge 0}^{54}$ is public knowledge. Let $K^{(i)} \in \mathbb{Z}_{\ge 0}^{54}$ track the cards player $i$ has subsequently drawn from this recycled pool, and let $D^{(-i)}_{\text{rec}} \in \mathbb{Z}_{\ge 0}$ count the opponent's total draws since the reshuffle. Defining $R^{(i)}_c = \max(0, P^{\text{rec}}_c - K^{(i)}_c)$, the exact component-wise upper bound $E^{(i)} \in \mathbb{Z}_{\ge 0}^{54}$ on the opponent's hand $h^{(-i)}$ is:

$$E^{(i)}_c = \begin{cases} \max\!\big(0,\, U^{(i)}_c - R^{(i)}_c\big), & \text{if } D^{(-i)}_{\text{rec}} = 0, \\ U^{(i)}_c, & \text{if } D^{(-i)}_{\text{rec}} > 0. \end{cases}$$

When $D^{(-i)}_{\text{rec}} = 0$, the opponent has drawn zero cards from the recycled deck, so no card remaining in $R^{(i)}$ can reside in $h^{(-i)}$. This invariant ($0 \le h^{(-i)}_c \le E^{(i)}_c$) holds deterministically at every game state.

---

## 3. Neural Representations and Architectures

### 3.1 Observation and Privileged State Tensors

Each decision state from the acting player $i$'s perspective is encoded into three imperfect-information tensors (plus one privileged tensor used solely by the centralized training critic):

| Tensor | Shape & Dtype | Description |
| :--- | :--- | :--- |
| `card_features_actor` | $[54, 7]$ `float32` | Per card type $c$: $h^{(i)}_c$, $d^{\text{pub}}_c$, $U^{(i)}_c$, $R^{(i)}_c$ (all scaled by $/4$ in-network), $\mathbb{I}(\text{col}(c)=c_{\text{act}})$, $\mathbb{I}(c=c_{\text{top}})$, $\mathbb{I}(\text{trait}(c)=\text{trait}(c_{\text{top}}))$. |
| `global_features` | $[10]$ `float32` | $\|h^{(i)}\|/20$, $\|h^{(-i)}\|/20$, $\|\mathcal{D}\|/108$, $k_{\text{stk}}/16$, $\mathbb{I}(\text{stk}=+2)$, $\mathbb{I}(\text{stk}=+4)$, $t/200$, $n_{\text{pass}}/2$, $D^{(-i)}_{\text{rec}}/20$, $\mathbb{I}(\text{avail\_draw}>0)$. |
| `history_tokens` | $[48, 5]$ `int32` | Chronological ring buffer of the last 48 events, left-padded with `[2, 61, 4, 0, 0]`: `[actor_rel, action_id, color_before, stack_before, cards_drawn]`. |
| `opp_hand_counts` *(critic only)* | $[54]$ `float32` | Ground-truth opponent hand counts $h^{(-i)}$ (appended as an 8th card channel scaled by $/4$). |

### 3.2 Hybrid Actor (`UnoActorNet`) and Centralized Critic (`UnoQCriticNet`)

Because UNO card slots have fixed semantic identities ($54$ canonical types), dense table projections avoid the quadratic overhead of full self-attention over card tokens while preserving fast single-batch browser inference. Both `UnoActorNet` ($2.24\text{M}$ parameters) and `UnoQCriticNet` ($2.19\text{M}$ parameters) share `UnoHybridBackbone`:

1. **Dense Card-Table Encoder:** Flattens the normalized card table and concatenates `global_features` ($388$ dims for the actor; $442$ for the critic), projecting via $\text{Linear} \to \text{RMSNorm} \to \text{SiLU}$ into $s_{\text{emb}} \in \mathbb{R}^{256}$.
2. **Masked Dilated-Conv History Encoder:** Embeds each history event field into $100$ dimensions (`actor_rel`: 16, `action_id`: 48, `color_before`: 12, `stack_before`: 12, `cards_drawn`: 12), projects to $d_{\text{hist}} = 128$, adds learned positional embeddings, and applies three residual 1D convolutions (`kernel_size=3`, dilations $d \in \{1, 2, 4\}$) with `GroupNorm(1, 128)` and `SiLU`. Valid-token masks are re-applied after each residual addition to prevent padding leakage.
3. **State-Conditioned 4-Query Cross-Attention with Null KV Token:** Projects $s_{\text{emb}}$ into 4 queries ($4$ heads, $d_k = 32$) attending over $49$ key-value tokens: $48$ history states prepended by one learned null token $z_{\text{null}} \in \mathbb{R}^{128}$ that is always unmasked. The null token guarantees a well-defined softmax denominator on Turn 0 when all 48 history slots are padded, preventing NaN gradients under `bfloat16` mixed precision. The flattened attention output ($\mathbb{R}^{512}$) is concatenated with $s_{\text{emb}}$ ($\mathbb{R}^{256}$) and masked mean-pooled history ($\mathbb{R}^{128}$).
4. **Pre-Norm SwiGLU ResMLP Trunk and Output Heads:** Fuses the $896$-dim representation to $d_{\text{trunk}} = 512$, followed by 4 pre-RMSNorm SwiGLU residual blocks ($d_{\text{ff}} = 200$) and final RMSNorm.
   - `UnoActorNet` emits policy logits $z_\theta(o) \in \mathbb{R}^{61}$ and auxiliary Win/Draw/Loss (WDL) logits $w_\theta(o) \in \mathbb{R}^3$ (via a $512 \to 128 \to 3$ MLP).
   - `UnoQCriticNet` emits bounded action values $Q_\phi(s, \cdot) = \tanh(W_q h) \in [-1, 1]^{61}$.

### 3.3 Hard-Masked Autoregressive Belief Network (`UnoBeliefNet`)

We factorize the posterior over opponent hands $h^{(-i)}$ of known public size $k = \sum_{c=0}^{53} h^{(-i)}_c$ by mapping each multiset to its unique non-increasing sequence $c_0 \ge c_1 \ge \dots \ge c_{k-1}$:

$$p_\psi(h^{(-i)} \mid I_i) = \prod_{j=0}^{k-1} p_\psi\!\big(c_j \mid I_i,\, h_{<j},\, e^{(j)},\, c_{j-1},\, k - j\big)$$

where $h_{<j} \in \mathbb{Z}_{\ge 0}^{54}$ is the multiset picked so far, $e^{(j)} = E^{(i)} - h_{<j}$ is the remaining eligible pool, and $c_{-1} = 53$ (with a dedicated BOS embedding token $54$).

**Architecture ($2.42\text{M}$ parameters).** The encoder mirrors the actor's Board-GEMM + Dilated-Conv + 4-Query Cross-Attention pipeline (fused to $z_{\text{enc}} \in \mathbb{R}^{256}$), with $15\%$ stochastic dropout over valid history tokens during training to improve robustness against non-blueprint play. The decoder conditions on the sufficient-statistic vector $[z_{\text{enc}},\, h_{<j}/4,\, e^{(j)}/4,\, \text{Emb}(c_{j-1}),\, (k-j)/20] \in \mathbb{R}^{429}$, passing through 3 pre-RMSNorm SwiGLU residual blocks ($d_{\text{dec}} = 384$, $d_{\text{ff}} = 448$) to emit 54 card logits. At inference time, $z_{\text{enc}}$ is computed once per root state and broadcast across $K$ parallel world samples.

**Zero-Dead-End Canonical Descending Mask.** At autoregressive step $j \in \{0, \dots, k-1\}$, let $m_j = k - j$ be the remaining cards needed. We restrict support to:

$$\mathcal{L}(e^{(j)}, c_{j-1}, m_j) = \left\{ c \in \{0, \dots, 53\} \;\middle|\; (c \le c_{j-1}) \;\wedge\; (e^{(j)}_c > 0) \;\wedge\; \left(\sum_{u=0}^{c} e^{(j)}_u \ge m_j\right) \right\}.$$

**Proposition 1 (Bijectivity and Zero-Dead-End Guarantee).** *Suppose $E^{(i)} \in \mathbb{Z}_{\ge 0}^{54}$ satisfies $\sum_{u=0}^{53} E^{(i)}_u \ge k$. Then every sequence $(c_0, \dots, c_{k-1})$ sampled sequentially from $\mathcal{L}(e^{(j)}, c_{j-1}, k - j)$ terminates with a valid multiset $h \le E^{(i)}$ of exact size $k$ (zero dead ends), and every valid multiset $h \le E^{(i)}$ of size $k$ corresponds to exactly one legal sequence.*

*Proof.* Uniqueness follows immediately from enforcing $c_0 \ge c_1 \ge \dots \ge c_{k-1}$. For non-emptiness, we proceed by induction on $j$. At $j = 0$, $e^{(0)} = E^{(i)}$, $c_{-1} = 53$, and $\sum_{u=0}^{53} e^{(0)}_u \ge k = m_0$. Suppose at step $j$ we hold $\sum_{u=0}^{c_{j-1}} e^{(j)}_u \ge m_j \ge 1$. Let $c^* = \max \{u \le c_{j-1} : e^{(j)}_u > 0\}$; this maximum exists because the cumulative sum is at least $1$, and $\sum_{u=0}^{c^*} e^{(j)}_u = \sum_{u=0}^{c_{j-1}} e^{(j)}_u \ge m_j$, so $c^* \in \mathcal{L}(e^{(j)}, c_{j-1}, m_j) \neq \emptyset$. For any chosen $c_j \in \mathcal{L}$, updating $e^{(j+1)} = e^{(j)} - \mathbf{1}_{c_j}$ preserves $e^{(j+1)} \ge 0$ (since $e^{(j)}_{c_j} \ge 1$) and gives:

$$\sum_{u=0}^{c_j} e^{(j+1)}_u = \left(\sum_{u=0}^{c_j} e^{(j)}_u\right) - 1 \ge m_j - 1 = m_{j+1}.$$

Thus the invariant holds at step $j + 1$, completing the induction. $\square$

**Analytical Calibration Baseline.** We measure belief accuracy against the exact multivariate hypergeometric prior over $E^{(i)}$:

$$\text{NLL}_{\text{HG}}(h \mid E) = \log \binom{\sum_c E_c}{\sum_c h_c} - \sum_{c=0}^{53} \log \binom{E_c}{h_c},$$

which assigns exact probability under uniform sampling without replacement conditioned on all public card counts and reshuffle provenance.

---

## 4. Training: Blueprint, Belief Network, and Neural Exploiter

### 4.1 Non-Alternating VRPO Expected SARSA($\lambda$)

Standard Generalized Advantage Estimation (GAE) suffers from action-sampling variance in stochastic self-play equilibria even under an exact critic (Fan & Farina, 2026). Following Variance-Reduced Policy Optimization (VRPO), we train a centralized action-value critic $Q_\phi(s_t, a_t)$ with privileged opponent hand observations and compute expected values $V_{\text{exp}}(s_t) = \sum_{a} \pi_\theta(a \mid o_t)\, Q_\phi(s_t, a)$ to average out action-sampling noise.

To handle consecutive turns (`Skip`/`Reverse`), we generalize the two-player zero-sum backward trace via the turn-continuity sign $\sigma_t = 2 \cdot \mathbb{I}(p_{t+1} = p_t) - 1 \in \{+1, -1\}$:

$$\delta_t = r_t + (1 - d_t)\,\sigma_t\, V_{\text{exp}}(s_{t+1}) - Q_\phi(s_t, a_t),$$

$$e_t = \delta_t + (1 - d_t)\,\lambda\,\sigma_t\, e_{t+1}, \qquad Q^{\text{target}}(s_t, a_t) = \operatorname{clip}\!\big(Q_\phi(s_t, a_t) + e_t,\,-1,\,1\big),$$

$$\hat{A}_t = Q^{\text{target}}(s_t, a_t) - V_{\text{exp}}(s_t),$$

with $\lambda = 0.95$, zero discounting ($\gamma_{\text{RL}} = 1$ over finite horizon $H_{\max} = 200$), and terminal flag $d_t \in \{0, 1\}$. Advantages are standardized strictly over choice states ($|\mathcal{A}_{\text{legal}}(s_t)| > 1$). The critic is trained with Smooth L1 loss against $Q^{\text{target}}(s_t, a_t)$.

### 4.2 Two-Stage EMAgnet Regularization

To stabilize self-play convergence while allowing dominated actions to decay, we optimize a composite actor objective over choice states:

$$\mathcal{L}_{\text{actor}}(\theta) = \mathcal{L}_{\text{PPO}}(\theta) + \alpha_{\text{mag}}\, D_{\text{KL}}\!\big(\pi_\theta \,\|\, \pi_{\text{mag}}\big) + \alpha_{\text{floor}}\, D_{\text{KL}}\!\big(\pi_\theta \,\|\, U\big) + \beta_{\text{step}}\, D_{\text{KL}}\!\big(\pi_\theta \,\|\, \pi_{\text{old}}\big) + 0.25\, \mathcal{L}_{\text{WDL}}(\theta),$$

with PPO clip $\epsilon = 0.2$, step-KL damping $\beta_{\text{step}} = 0.02$, uniform legal distribution $U$, and auxiliary WDL cross-entropy $\mathcal{L}_{\text{WDL}}$ (propagating terminal/bootstrapped WDL targets backward and swapping Win/Loss channels whenever $\sigma_t = -1$).

- **Stage 1 ($0\text{M} \to 30\text{M}$ steps):** Uniform legal magnet ($\pi_{\text{mag}} = U$), linearly annealing $\alpha_{\text{mag}}: 0.10 \to 0.015$ with $\alpha_{\text{floor}} = 0$.
- **Stage 2 ($30\text{M} \to 100\text{M}$ steps):** Parameter-space EMAgnet (Maidment et al., 2026). At $30\text{M}$ steps, $\theta_{\text{ema}}$ is initialized from $\theta$ and updated each rollout iteration via $\theta_{\text{ema}} \leftarrow \rho \theta_{\text{ema}} + (1 - \rho)\theta$ ($\rho = 0.985$). We set $\pi_{\text{mag}} = \pi_{\theta_{\text{ema}}}$ with $\alpha_{\text{mag}}: 0.04 \to 0.01$ and a small uniform KL floor $\alpha_{\text{floor}}: 0.006 \to 0.002$ to prevent late-stage entropy collapse.

### 4.3 Exact On-Policy $S_4$ Symmetry Augmentation

At every rollout step $t$ and environment $b$, we sample $\sigma_{t,b} \sim \operatorname{Unif}(S_4)$, transform the state to $\tilde{o}_{t,b} = \sigma_{t,b} \cdot o_{t,b}$, sample $\tilde{a}_{t,b} \sim \pi_{\theta_{\text{old}}}(\cdot \mid \tilde{o}_{t,b})$, store $(\tilde{o}_{t,b}, \tilde{a}_{t,b}, \log \pi_{\theta_{\text{old}}}(\cdot \mid \tilde{o}_{t,b}))$ directly in the on-policy buffer, and execute the inverse-mapped action $\sigma_{t,b}^{-1}(\tilde{a}_{t,b})$ in the environment. This guarantees exact initial importance ratio $r_t = 1$ and $D_{\text{KL}}(\pi_\theta \,\|\, \pi_{\text{old}}) = 0$ before each PPO update while exposing both networks to all $24$ color permutations.

### 4.4 Streaming Belief Training and Neural Exploiter

- **Diverse-Mixture Belief Training (`train_belief.py`):** To avoid overfitting to pure self-play habits, `UnoBeliefNet` trains over $20\text{M}$ positions from a streaming circular buffer (capacity $32{,}768$) generated across $256$ parallel environments: $50\%$ Blueprint vs. Blueprint, $20\%$ Blueprint vs. high-temperature ($T = 1.5$) or snapshot Blueprint, $20\%$ Blueprint vs. `ExpertHeuristicBot`, and $10\%$ Blueprint vs. `GreedyBot`/`RandomBot`. $S_4$ color permutations are applied *prior* to descending multiset unpacking so ground-truth targets always satisfy the canonical mask.
- **VRPO Neural Exploiter (`train_exploiter.py`):** To probe empirical exploitability and create an adversarial benchmark opponent, we train a dedicated exploiter against the frozen 100M Blueprint with balanced 50/50 seating (256 envs Seat 0, 256 envs Seat 1), warm-started from the target checkpoint (`--init-from-target`). The centralized critic computes VRPO Expected SARSA($\lambda$) targets by routing exploiter turns to $\pi_{\text{exp}}$ and target turns to the frozen $\pi_{\text{bp}}$, while PPO policy updates apply strictly to exploiter choice states with step-KL damping ($\beta_{\text{step}} = 0.02$) and a small entropy floor ($\alpha_{\text{unif}} = 0.001$).

---

## 5. Test-Time Search Framework

### 5.1 Magnetic Mirror Descent (MMD) Search Over Paired Worlds

At test time, update-equivalence search (Sokota et al., 2026) refines the blueprint policy $\pi_{\text{bp}}$ locally at the root using simulated rollouts over belief-sampled hidden states. At a decision state with $|\mathcal{A}_{\text{legal}}| \ge 2$ legal actions:

1. **Belief Sampling & CRN Pairing:** Sample $K_{\text{eff}} = \min\!\big(K,\, 256,\, \max(32, \lfloor W_{\max}/|\mathcal{A}_{\text{legal}}|\rfloor)\big)$ opponent hands from `UnoBeliefNet` (with temperature $T_b$ and uniform hypergeometric mixture floor $u_{\text{mix}}$). Construct $K_{\text{eff}}$ complete worlds (opponent hand + shuffled draw pile + per-world RNG stream) and pair them identically across all candidate root actions (Common Random Numbers; CRN) to reduce comparative variance.
2. **Depth-Limited Rollouts:** Step each candidate root action and roll out up to depth $D$, evaluating non-terminal depth-$D$ leaves via the actor's WDL head $V(s) = P(\text{Win}) - P(\text{Loss})$ (or centralized critic expectation when available).
3. **Floored Prior & Variance-Weighted Shrinkage:** Mix the blueprint with uniform legal probability, $\tilde{\pi}_{\text{bp}}(a) = (1 - \epsilon_{\text{floor}})\pi_{\text{bp}}(a) + \epsilon_{\text{floor}} U(a)$ ($\epsilon_{\text{floor}} = 0.03$), so near-deterministic priors cannot permanently suppress genuine tactical refutations. Given aggregated action returns $Q_{\text{agg}}(a)$, define root advantages $\hat{A}(a) = Q_{\text{agg}}(a) - \sum_{a'} \tilde{\pi}_{\text{bp}}(a') Q_{\text{agg}}(a')$ and paired world standard error $\widehat{\text{SE}}(a)$, and shrink noisy estimates via:
$$\tilde{A}(a) = \frac{\hat{A}(a)^2}{\hat{A}(a)^2 + c_{\text{eb}}\, \widehat{\text{SE}}^2(a) + 10^{-8}}\, \hat{A}(a), \qquad c_{\text{eb}} = 1.0.$$
4. **Closed-Form MMD Update:** Execute one negative-entropy Magnetic Mirror Descent step (Sokota et al., 2023) with step size $\eta$ and uniform magnet weight $\tau$:
$$\pi_{\text{search}}(a) \propto \left[\tilde{\pi}_{\text{bp}}(a) \cdot U(a)^{\eta \tau} \cdot \exp\!\big(\eta \tilde{A}(a)\big)\right]^{\frac{1}{1 + \eta \tau}}.$$

### 5.2 Three-Style Portfolio Rollouts and Aggregation Modes

Single-policy rollouts assume the opponent plays like the Blueprint (including voluntary Wild/stack hoarding on $12.45\%$ of turns). Against non-equilibrium opponents who dump cards aggressively, this creates rollout overfitting. To allow systematic comparison across opponent-modeling assumptions, our search engine parameterizes rollouts over a **three-style opponent portfolio** $m \in \{0, 1, 2\}$ (derived at zero extra model cost from `UnoActorNet`):

- **Style 0 (Blueprint):** Greedy argmax of $\pi_{\text{bp}}$.
- **Style 1 (Aggressive No-Voluntary-Draw):** Masks `draw` ($a = 60$) whenever any card ($0\text{--}59$) is legal, taking the argmax of $\pi_{\text{bp}}$ over playable cards.
- **Style 2 (Unpredictable Stochastic):** Samples from $\operatorname{softmax}(z_{\text{bp}} / 2.0)$ over legal actions.

Let $\bar{Q}(a, m) = \frac{1}{|W_m|}\sum_{k \in W_m} R_{a,k}$ denote the mean return of action $a$ under style $m$. Given style weights $w = (w_0, w_1, w_2)$ and risk-aversion parameter $\gamma \ge 0$, we aggregate across styles via the entropic risk measure:

$$Q_{\text{agg}}(a) = \begin{cases} -\dfrac{1}{\gamma} \log \displaystyle\sum_{m=0}^{2} w_m \exp\!\big(-\gamma\, \bar{Q}(a, m)\big), & \gamma > 0 \quad (\text{soft-minimax}), \\[10pt] \displaystyle\sum_{m=0}^{2} w_m \bar{Q}(a, m), & \gamma = 0 \quad (\text{expected value}). \end{cases}$$

### 5.3 Tournament-Fair Online Bayesian Opponent Tracking

When adaptive tracking is enabled (`use_adaptive_bayes=True`), `OnlineOpponentTracker` updates style weights $w^{(t)}$ strictly from public action history. During ply-1 rollouts of the agent's previous turn, the search caches the marginalized opponent action distribution $\bar{P}^{(m)}(a_{\text{opp}})$ under each style for the chosen action (zero extra neural forward passes). After observing the opponent's single public move $a^*_{\text{opp}}$ (skipping updates on self extra-turns and flushing caches if the opponent chained `Skip`/`Reverse`), it computes clipped likelihoods $L_m = \max(\bar{P}^{(m)}(a^*_{\text{opp}}), 0.01)$ and applies a prior-regularized Bayes update:

$$w^{(t)}_m \propto \big(0.85\, w^{(t-1)}_m + 0.15\, w^{\text{prior}}_m\big)\, L_m,$$

with a $0.12$ floor per style to prevent adversarial baiting. An EMA of Blueprint surprisal, $S_t = 0.65\, S_{t-1} + 0.35\,(-\log L_0)$, dynamically tempers belief sampling ($T_b \in [1.0, 1.6]$, $u_{\text{mix}} \in [0.03, 0.25]$) when opponent play diverges from the Blueprint. Across multi-round interactive sessions, a soft posterior carryover ($0.65\, w + 0.35\, w^{\text{prior}}$) is optionally preserved between hands.

---

## 6. Experimental Evaluation

### 6.1 Evaluation Protocol and Baselines

Because deal variance is large in individual UNO games, all strength evaluations use **mirrored duplicate decks**: each shuffled 108-card deal is played twice with swapped seats, canceling first-order deal luck. Draws count as $0.5$ wins. We report conservative two-sided $95\%$ confidence intervals via the unpaired binomial bound $\pm 1.96\sqrt{\hat{p}(1-\hat{p})/N}$ (paired duplicate deals typically have tighter true standard error, which we log directly via deck-pair variance in `scripts/eval_tournament.py`).

Baselines:
- **`RandomBot`:** Uniform random legal action.
- **`GreedyBot`:** Never draws voluntarily; prefers non-wilds over wilds.
- **`ExpertHeuristicBot`:** Hand-crafted 1v1 heuristic with same-type stack countering into its most abundant color, `Skip`/`Reverse` chaining, urgent `+4` punishment at $\le 2$ opponent cards, and zero voluntary draws.
- **15M-Step Neural Exploiter (`runs/exploiter_20m/best.pt`):** VRPO-PPO adversary warm-started from and trained against the frozen 100M Blueprint.

### 6.2 Blueprint Playing Strength and Emergent Strategy

Table 1 reports **zero-search** performance of the 100M-step Blueprint ($\approx 2.45\text{M}$ self-play games, $\approx 1.8\text{ ms/move}$): the raw actor with no test-time search, over 6{,}000 mirrored duplicate decks per opponent (12{,}000 games per cell), on the exported `latest.pt` checkpoint with intervals paired at the deck level. The deployed browser agent wraps this actor in MMD search on every move (§6.4), so these cells characterise the policy, not the shipped agent. The Blueprint scores $50.16\% \pm 1.19\%$ against itself, which is the harness control.

| Opponent | Duplicate Decks (Games) | Blueprint Win Rate | Paired 95% CI |
| :--- | :---: | :---: | :---: |
| `RandomBot` | 6,000 (12,000) | **98.84%** | $\pm 0.19\%$ |
| `10M-Step Self Snapshot` | 6,000 (12,000) | **73.95%** | $\pm 0.76\%$ |
| `GreedyBot` | 6,000 (12,000) | **70.17%** | $\pm 0.77\%$ |
| `ExpertHeuristicBot` | 6,000 (12,000) | **61.24%** | $\pm 0.79\%$ |
| Rebuilt 40M-Step Exploiter | 6,000 (12,000) | **50.25%** | $\pm 0.75\%$ |

*Earlier versions of this table reported 98.6\%, 77.3\%, 72.3\% and 64.5\% from 250–500 deck evaluations. Those cells sit 2.1–3.4 points above the values above, and the `RandomBot` cell, whose interval is a fifth of a point wide, reproduces almost exactly, which locates the discrepancy in single-draw selection rather than in the harness.*

**Emergent Voluntary Drawing.** Across 500 diagnostic games ($15{,}850$ Blueprint turns; 250 self-play + 250 vs. `ExpertHeuristicBot`), the Blueprint voluntarily draws at `stack == 0` while holding playable cards on **$12.45\%$** of turns:
- **$89.5\%$** occur when *only* `Wild` or `Wild +4` is playable;
- **$4.4\%$** occur when *only* `+2` (or `+2`/Wild) is playable;
- **$6.1\%$** occur when standard colored cards (`0`–`9`, `Skip`, `Reverse`) are playable.

Thus **$93.9\%$** of voluntary draws emerge purely as endgame Wild/counter hoarding without reward shaping.

### 6.3 Belief Calibration and Provenance Verification

Across $50{,}048$ game positions (including hundreds of discard reshuffles), `compute_eligible` had **$0$ provenance violations** ($100\%$ satisfaction of $0 \le h^{(-i)} \le E^{(i)}$). After 20M training positions, `UnoBeliefNet` achieves **$+1.47$ nats/hand** (train) and **$+1.19$ nats/hand** (validation) log-likelihood gain over the exact multivariate hypergeometric prior ($\exp(1.19) \approx 3.29\times$ higher geometric mean likelihood on the true hidden hand).

### 6.4 Preliminary Search Comparison (1,800 Mirrored Games)

Table 2 is **retained for provenance only and is not a result**: each cell is 100 duplicate decks ($200$ games, $\pm 6.9$ points) and the differences between configurations are 1–3 points, so no ranking follows from it. It compares pure Blueprint against two portfolio MMD search settings on **100 common random duplicate decks** ($200$ mirrored games per opponent cell; $600$ games per configuration) using $W_{\max} = 512$, $D = 14$, $\eta = 8.0$, $\tau = 0.002$, $\epsilon_{\text{floor}} = 0.03$, $c_{\text{eb}} = 1.0$, $\gamma = 4.0$, and deterministic argmax action selection.

| Agent Configuration | vs. 100M Blueprint (200g) | vs. ExpertBot (200g) | vs. 15M Exploiter (200g) | 3-Axis Avg (600g) | $\Delta$ vs. BP |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Pure 100M Blueprint | 50.0% *(100–100)* | 61.0% *(122–78)* | 55.0% *(110–90)* | 55.3% *(332–268)* | — |
| Static Risk-Averse Portfolio ($\gamma=4, \eta=8$) | **53.0%** *(106–94)* | **66.0%** *(132–68)* | **56.0%** *(112–88)* | **58.3%** *(350–250)* | **+3.0 pp** |
| Adaptive Bayesian Portfolio ($\gamma=4, \eta=8$) | **53.0%** *(106–94)* | 65.5% *(131–69)* | 55.0% *(110–90)* | 57.8% *(347–253)* | +2.5 pp |

*Static uses fixed $w = (0.45, 0.35, 0.20)$, $u_{\text{mix}} = 0.12$, $T_b = 1.15$. Adaptive updates $w$, $u_{\text{mix}} \in [0.03, 0.25]$, and $T_b \in [1.0, 1.6]$ online.*

**Analysis & Ongoing Benchmarking Priorities:**
1. **Statistical Uncertainty:** At $N = 200$ games per cell the unpaired standard error is $\approx 3.4\%$ per cell, so the observed differences between configurations (0.5 to 5 points) sit inside the interval and establish no ranking. The table is kept only as a record of an exploratory sweep; the shipped configuration itself is now measured against search-off in the README's *Search Strength* section, and ranking these variants against each other still needs a larger paired sweep.
2. **Exploiter Status: Parity, Not Exploitability.** The released 15M exploiter checkpoints were trained on a broken $S_4$ augmentation, in which the permutation was applied a second time inside every critic and actor minibatch, and their own stored metadata records the result: `best.pt` at $41\%$ (step 6.0M) and `latest.pt` at $23\%$ (step 15.0M) against the frozen target. That bug is fixed in commit `3a1b9c8`; the blueprint's own training path never carried it. Rebuilt on the fixed code for 40M steps, the exploiter's curve is flat at $48$–$49\%$ and its held-out result over 6{,}000 decks is $49.75\% \pm 0.75\%$ (argmax $49.55\% \pm 0.74\%$), while it still beats `GreedyBot` at $66\%$ and `ExpertHeuristicBot` at $58\%$. A best response that ties its target has found nothing, so these numbers are a non-result on exploitability rather than evidence of low exploitability.
3. **Browser vs. Benchmark Default:** The live browser deployment (`web/js/risk-averse-search.js`) and server `auto` profile currently run Adaptive Bayesian EV ($\gamma = 0.0, \eta = 24.0$, cross-round carryover $0.65$). Larger duplicate sweeps ($\ge 250$ decks/cell with paired deck-level CIs via `scripts/eval_tournament.py`) directly comparing Single-Policy MMD, Static Risk-Averse ($\gamma = 4.0, \eta = 8.0$), Adaptive Risk-Averse ($\gamma = 4.0, \eta = 8.0$), and Adaptive Bayesian EV ($\gamma = 0.0, \eta = 24.0$) are planned to finalize the unified production search configuration.

### 6.5 Implementation and Client-Side Web Deployment

Training runs with a vectorized C++17 environment (512 parallel instances) using `bfloat16` mixed precision for forward passes and `float32` for all RL target and KL calculations, completing 100M self-play steps in $\approx 3.5\text{ hours}$ on a single CUDA GPU ($\approx 5\text{ hours}$ on Apple Silicon MPS). Rule execution was verified with zero mismatches across 10,000 games ($1.90\text{M}$ steps) against a reference Python implementation.

For web deployment, `scripts/export_onnx.py` exports `UnoActorNet` ($8.58\text{ MB}$) and `UnoBeliefNet` (`belief_enc.onnx` $2.62\text{ MB}$ + `belief_dec.onnx` $6.65\text{ MB}$) to ONNX (`opset 17`), replacing fused scaled dot-product attention with explicit `MatMul -> Scale -> Add -> Softmax -> MatMul` operations for native WebGPU execution. Numerical parity was verified at **100/100 argmax match** between PyTorch FP32 and ONNX (`max abs. diff` $1.97 \times 10^{-6}$ on actor probabilities) and **4,000/4,000 exact step parity** between the browser JS feature/rollout code and C++ traces. Inside a non-blocking Web Worker, the browser runs search up to 512 worlds ($D = 14$) on WebGPU or 96 worlds ($D = 8$) on WASM.

---

## 7. Limitations and Future Work

1. **Statistical Power & Unified Search Selection:** Definitive selection among single-policy MMD, static risk-averse portfolio ($\gamma > 0$), and adaptive Bayesian EV ($\gamma = 0$) requires larger duplicate matches ($\ge 250\text{--}1{,}000$ decks/cell), paired deck-level confidence intervals, and evaluation against human players.
2. **Exploitability Diagnostics:** Exact Nash exploitability is intractable for 108-card 1v1 UNO. A 40M-step VRPO exploiter converges to parity with its target rather than gaining an edge, so the empirical lower bound on exploitability remains open; the adversarial loop itself needs to be strengthened before any exploitability claim can be made.
3. **Variance Proxy Under Nonlinear Aggregation:** When $\gamma > 0$, advantage shrinkage currently uses the linear stratified variance of paired world advantages $A_{a,k}$ rather than the delta-method SE of the nonlinear entropic risk functional $Q_{\text{agg}}(a)$.
4. **Opponent Diversity & Multi-Player Scope:** The three-style portfolio is zero-cost but fixed, and the ruleset is restricted to 1v1 play (3–4 player UNO introduces non-zero-sum kingmaking and turn-reversal rings).

---

## 8. Conclusion

Ataraxos-UNO demonstrates that regularized imperfect-information self-play (VRPO + EMAgnet + $S_4$ symmetry), provenance-exact autoregressive belief modeling, and lightweight MMD rollout search can produce a competitive 1v1 UNO agent on a single GPU and ship with exact parity in a browser. Current work centers on higher-powered paired benchmarking across search modes and exploiters to finalize the optimal test-time search policy.

---

## References

- **Fan, Z., & Farina, G. (2026).** GAE falls short in imperfect-information self-play reinforcement learning. *arXiv preprint arXiv:2605.19235*.
- **Maidment, T., Lanier, J. B., McDonald, C., Tsang, N., Vinitsky, E., Fox, R., Wang, A., & Kerr, W. N. (2026).** EMAgnet: Parameter-space EMA regularization for policy gradient self-play in large games. *NExT-Game 2026 (ICML 2026 Workshop)*. *arXiv preprint arXiv:2606.23995*.
- **Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017).** Proximal policy optimization algorithms. *arXiv preprint arXiv:1707.06347*.
- **Sokota, S., D'Orazio, R., Kolter, J. Z., Loizou, N., Lanctot, M., Mitliagkas, I., Brown, N., & Kroer, C. (2023).** A unified approach to reinforcement learning, quantal response equilibria, and two-player zero-sum games. *International Conference on Learning Representations (ICLR 2023)*. *arXiv preprint arXiv:2206.05825*.
- **Sokota, S., Vinitsky, E., Hu, H., Fan, Z., Kolter, J. Z., & Farina, G. (2026).** Scalable decision-making for games of imperfect information. *Nature*, 658(8134), 55–59. https://doi.org/10.1038/s41586-026-11036-y (*arXiv:2511.07312*).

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

### A.2 Belief Network (`uno_ataraxos/train_belief.py`) & Exploiter (`uno_ataraxos/train_exploiter.py`)

| Parameter | Belief Network | Neural Exploiter |
| :--- | :--- | :--- |
| Budget | $20{,}000{,}000$ positions | $15{,}000{,}000$ steps (`--init-from-target`) |
| Parallel envs / Batch size | $256$ / $256$ (buffer $32{,}768$) | $512$ ($T=64$) / $2{,}048$ (4 PPO epochs) |
| Learning rate (cosine) | $3\times 10^{-4}$ to $0.1\times$ | Actor $10^{-4} \to 2\times 10^{-5}$, Critic $2\times 10^{-4} \to 5\times 10^{-5}$ |
| Regularization | History dropout $0.15$, pre-unpack $S_4$ | $\beta_{\text{step}} = 0.02$, $\alpha_{\text{unif}} = 0.001$, on-policy $S_4$ |
| Training opponents | 50% BP, 20% HighTemp/Snap, 20% Expert, 10% Greedy/Rand | Frozen 100M Blueprint (50/50 seat split) |

### A.3 Test-Time Search Settings Compared

| Parameter | Static Risk-Averse Portfolio | Browser / Server `auto` (Adaptive EV) |
| :--- | :---: | :---: |
| Portfolio weights $(w_0, w_1, w_2)$ | $(0.45, 0.35, 0.20)$ (fixed) | Prior $(0.45, 0.35, 0.20)$, online Bayes |
| Entropic risk aversion $\gamma$ | $4.0$ | $0.0$ (expected value) |
| MMD $\eta$ / magnet $\tau$ | $8.0$ / $0.002$ | $24.0$ / $0.002$ |
| Prior floor $\epsilon_{\text{floor}}$ / shrinkage $c_{\text{eb}}$ | $0.03$ / $1.0$ | $0.03$ / $1.0$ |
| Belief temp $T_b$ / uniform mix $u_{\text{mix}}$ | $1.15$ / $0.12$ | Adaptive $[1.0, 1.6]$ / $[0.03, 0.25]$ |
| World budget $W_{\max}$ / depth $D$ | $512$ / $14$ | Worker: $512/14$ (WebGPU), $96/8$ (WASM) |
