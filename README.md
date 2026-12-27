# Ataraxos-UNO

**An imperfect-information reinforcement learning agent and test-time search engine for 1v1 UNO — running 100% client-side via ONNX Runtime Web (WebGPU/WASM).**

<p align="center">
  <a href="https://tanishkbansode.github.io/uno-ataraxos/">
    <img src="https://img.shields.io/badge/▶_Play_Live_in_Browser-GitHub_Pages-00C853?style=for-the-badge" alt="Play Live"/>
  </a>
  <img src="https://img.shields.io/badge/Tests-Pytest_%2B_JS_Parity-blue?style=for-the-badge" alt="Tests"/>
  <img src="https://img.shields.io/badge/Browser_Models-17.8_MB_Total-purple?style=for-the-badge" alt="Model Size"/>
</p>

<p align="center">
  <img src="docs/demo_gameplay.png" alt="Ataraxos-UNO Live Gameplay with Belief X-Ray" width="880"/>
</p>

> **[Play 1v1 against Ataraxos-UNO in your browser →](https://tanishkbansode.github.io/uno-ataraxos/)**  
> Toggle **X-Ray** during a match to inspect the probability distribution the belief model infers over your hidden hand.

---

## Overview

Ataraxos-UNO adapts the Ataraxos imperfect-information RL and test-time search framework ([Sokota et al., *Nature* 2026](https://www.nature.com/articles/s41586-026-11036-y)) to **two-player competitive UNO with same-type draw stacking** ([`docs/RULES.md`](docs/RULES.md)).

The agent is built around three core components:

1. **100M-Step Self-Play Blueprint (`UnoActorNet`, 2.24M params):** Trained in ~3.5 hours on a single CUDA GPU (~5 hours on Apple Silicon MPS) via Variance-Reduced Policy Optimization (VRPO Expected SARSA($\lambda$)) extended for non-alternating `Skip`/`Reverse` turns, two-stage EMAgnet regularization, and exact on-policy $S_4$ color-permutation augmentation.
2. **Provenance-Exact Autoregressive Belief Network (`UnoBeliefNet`, 2.42M params):** Models $p(\mathcal{H}_{\text{opp}} \mid I)$ over canonical descending hand multisets with a zero-dead-end legal mask and exact post-reshuffle card bounds, improving validation log-likelihood by **+1.19 nats/hand** over an analytical multivariate hypergeometric prior.
3. **Configurable Test-Time MMD Search:** Refines blueprint action probabilities via batched rollouts over paired belief worlds, supporting single-policy and 3-style opponent portfolio rollouts `(Blueprint, Aggressive, Unpredictable)`, entropic risk aversion, variance-weighted shrinkage, and online Bayesian opponent style tracking.

The full inference and test-time search loop runs **100% client-side in a non-blocking Web Worker** via WebGPU (up to 512 worlds, depth 14) or WASM fallback (96 worlds, depth 8), requiring no backend server.

---

## Benchmarks

All playing-strength evaluations use **mirrored duplicate decks** (each shuffled 108-card deal is played twice with swapped seats) to cancel first-order deal variance. Full methodology, confidence intervals, and caveats are documented in [`docs/RESEARCH.md`](docs/RESEARCH.md).

### Blueprint Strength (100M Steps, Zero Search, ~1.8 ms/move)

**Zero search.** These cells measure the raw actor alone. It is the policy the browser ships inside a search loop, not the agent that plays: the deployed agent wraps this same actor in MMD search on every move (see below). 6,000 mirrored duplicate decks per opponent (12,000 games per cell), paired deck-level 95% intervals, on `runs/blueprint_100m/latest.pt`.

| Opponent | Duplicate Decks (Games) | Win Rate | 95% CI |
| :--- | :---: | :---: | :---: |
| `RandomBot` | 6,000 (12,000) | **98.84%** | ±0.19 |
| `10M-Step Self Snapshot` | 6,000 (12,000) | **73.95%** | ±0.76 |
| `GreedyBot` | 6,000 (12,000) | **70.17%** | ±0.77 |
| `ExpertHeuristicBot` | 6,000 (12,000) | **61.24%** | ±0.79 |
| Rebuilt 40M-Step Exploiter *(Blueprint's win rate)* | 6,000 (12,000) | **50.25%** | ±0.75 |

Control: the Blueprint scores **50.16% ±1.19** against itself. Earlier published cells here were 250–500 decks each and read 2.1–3.4 points higher than these values; that difference is single-draw selection on 500-game samples, worked through in [`docs/RESEARCH.md` §6](docs/RESEARCH.md).

- **Emergent Resource Hoarding:** Across 15,850 diagnostic turns without reward shaping, the Blueprint voluntarily draws while holding playable cards on **12.45%** of turns—**93.9%** of which occur when only `Wild`, `Wild +4`, or `+2` cards are playable.

### Search Strength (The Mixture That Ships)

**The table above is the actor with search switched off. The browser does not play that agent.** `web/js/game.js` only ever sets mode `auto`, and with mode `auto` `web/js/model-client.js` routes any move that carries a search snapshot to `search({ deterministic: true })` in the Web Worker, so every AI move in the deployed UI goes through the search loop. Per move it (1) encodes the public state with `belief_enc.onnx`, (2) samples opponent hands with `belief_dec.onnx`, (3) rolls each legal action out over those worlds with the actor for up to 14 plies, (4) folds the resulting advantages back into the blueprint probabilities through the MMD update, and plays the argmax of that distribution. Shipped settings (`web/js/config.js`): portfolio weights $0.45/0.35/0.20$, $\eta = 24$, $\tau = 0.002$, $\gamma = 0$ (risk-neutral EV), adaptive Bayesian opponent tracking, a 512-world budget at depth 14 in the WebGPU worker and 96 worlds at depth 8 in the WASM worker.

The world budget is a ceiling, not a count: `K_eff = min(maxK, max(minK, floor(maxTotalWorlds / numA)))`, so a typical 2–4-action turn samples 128–192 worlds rather than 512.

These cells measure that whole loop at the same standard as the table above: mirrored duplicate decks, deterministic argmax play on both sides, 95% intervals paired at the deck level. The opponent is the same actor with search off, on the identical deal and seat, so each cell isolates what the search itself is worth.

| Arm (what runs on every move) | Games (decks) | Win Rate vs Zero-Search Blueprint | 95% CI | Measured search cost |
| :--- | :---: | :---: | :---: | :---: |
| Blueprint + MMD search, 96 worlds / depth 8 (WASM worker) | 2,000 (1,000) | **53.30%** | ±2.19 | 127 ms/move (1 CPU core), 2.1 s/game |
| Blueprint + MMD search, 512 worlds / depth 14 (WebGPU worker) | 1,600 (800) | **56.50%** | ±2.32 | 125 ms/move (T4, fp32), 1.8 s/game |

Controls: on the same deals the zero-search actor against itself read **50.00% ±3.10** (WASM deals) and **50.00% ±3.47** (WebGPU deals), so the harness carries no seat or deal bias.

On the identical deal and seat, replacing the actor's move with the search's move is worth **+3.30 points** at 96/8 (95% CI ±2.50 over 1,000 paired deck-seat cells) and **+6.50 points** at 512/14 (±2.78 over 800 cells); paired at the deck level the intervals are ±2.19 and ±2.32. 98 cells improved and 65 worsened in the WASM arm, 92 and 40 in the WebGPU arm; 84% of cells in both arms were the identical game.

- **How often the search changes the move:** 4.43% of decisions at 96/8 and 3.95% at 512/14 depart from the actor's argmax (887/20,022 and 591/14,964), which is 0.89 and 0.74 departures per game. The points come from that minority; the rest of the games are unchanged by construction.
- **What it costs:** a blueprint-only move is ~1.8 ms. At 96/8 a search move costs 127 ms on one CPU core; at 512/14 it costs 125 ms on a Tesla T4 in fp32 (p50 138 ms, p95 173 ms), 1.8 s of search per game. The T4 runs fp32 because bf16 autocast needs Ampere or newer, which also matches the browser's fp32 ONNX path.

**What is still not measured.**

- **Not the 12,000-game cells of the table above.** A 512/14 cell at that size is tens of hours of GPU time, so the arms here are 800 and 1,000 paired deck-seat cells, and the intervals above are what that buys.
- **Not a ranking of the search variants.** Static versus adaptive risk aversion, and the $\gamma$ and $\eta$ sweeps, remain unranked; the 200-game sweep below is too small to rank them.
- **Not the JavaScript engine itself.** These cells run the Python search implementation with the shipped parameters, not the code in `web/js/`. The two compute the same world budget at every action count these runs produced (up to 16 legal actions), and the released PyTorch checkpoints reproduce the ONNX files the page loads (actor action probabilities agree to $8.9\times10^{-6}$ with 100% argmax agreement over 1,200 states, belief encoder to $2.9\times10^{-6}$), but the browser's WebGPU kernels are not what produced these numbers.
- **Not portable cell for cell.** Determinism here is per configuration: the CPU and GPU arms used different matmul paths and do not reproduce each other's games.

Per-cell data and the exact settings are in [`docs/results/search_vs_actor_2026-12-27.json`](docs/results/search_vs_actor_2026-12-27.json).

<details>
<summary>Superseded 200-game numbers, kept for provenance</summary>

| Configuration | vs. Blueprint (200g) | vs. ExpertBot (200g) | vs. 15M Exploiter (200g) | 3-Axis Avg (600g) |
| :--- | :---: | :---: | :---: | :---: |
| Pure 100M Blueprint | 50.0% *(100–100)* | 61.0% *(122–78)* | 55.0% *(110–90)* | 55.3% |
| Static Risk-Averse Portfolio ($\gamma=4.0, \eta=8.0$) | 53.0% *(106–94)* | 66.0% *(132–68)* | 56.0% *(112–88)* | 58.3% |
| Adaptive Bayesian Portfolio ($\gamma=4.0, \eta=8.0$) | 53.0% *(106–94)* | 65.5% *(131–69)* | 55.0% *(110–90)* | 57.8% |

</details>

*(The repo also includes `scripts/eval_tournament.py` and `uno_ataraxos/train_exploiter.py` for running larger-scale paired duplicate sweeps across search modes and adversarial exploiters before locking in final browser hyperparameters.)*

### Verification & Browser Runtime

- **Export & Feature Parity:** **100/100** argmax match between PyTorch FP32 and ONNX (`max diff < 2e-6`); **4,000/4,000** exact step match between browser JS features/rollouts and the C++ training engine.
- **In-Browser Latency:** **< 1 ms** single Actor forward pass on WebGPU (~8 ms WASM); **~40–120 ms/move** for main-thread search (192 worlds WebGPU) and non-blocking Web Worker search up to 512 worlds ($D = 14$).

---

## Scope & Limitations

- **Deal Variance:** UNO's opening-deal stochasticity bounds single-game win rates well below 100%; playing strength shows up consistently over multi-game duplicate matches rather than individual hands.
- **1v1 Only:** Models heads-up 108-card UNO with same-type stacking (`Reverse = Skip`); does not support 3–4 player dynamics or multi-agent kingmaking.
- **Ongoing Search Tuning:** Differences among portfolio search variants at 200 games/cell are within finite-sample noise; larger paired duplicate benchmarks are supported via `scripts/eval_tournament.py`.

---

## Quickstart

### 1. Play in Browser (Zero Setup)
Open **[https://tanishkbansode.github.io/uno-ataraxos/](https://tanishkbansode.github.io/uno-ataraxos/)**. The ~17.8 MB ONNX weights (`ataraxos_actor.onnx` + `belief_enc/dec.onnx`) are cached by the browser and run locally on WebGPU or WASM.

### 2. Serve Locally Without Python / PyTorch
```bash
git clone https://github.com/TanishkBansode/uno-ataraxos.git
cd uno-ataraxos

python3 -m http.server 8000 --directory web
# or: npx serve web
```
Open <http://localhost:8000>.

### 3. Training, Python Daemon & Terminal CLI
Requires Python 3.9+ and a C++17 compiler (GCC ≥ 9, Clang ≥ 11, or Apple Clang) to build the vectorized training extension:

```bash
pip install -e .

# Optional: download pre-trained PyTorch checkpoints (v1.0.0 release)
python scripts/download_checkpoints.py

# Launch local server (uses PyTorch daemon if checkpoints are present, else static ONNX UI)
python scripts/serve.py

# Play in terminal with live Belief X-Ray
python scripts/play.py --blueprint runs/blueprint_100m/latest.pt --belief runs/belief_20m/best.pt --xray
```

To train models from scratch, see [`docs/TRAINING.md`](docs/TRAINING.md).

### 4. Test Suite
```bash
pytest tests/ -q                           # Python + C++ unit, RL, search & API tests
node tests/test_js_features_parity.mjs     # 4,000-step JS vs C++ feature parity
node tests/test_fast_rollout_parity.mjs    # 4,000-step JS vs C++ rollout parity
node tests/test_game_engine_simulation.mjs # 50 full games in UnoGameEngine
node tests/test_bugfixes_js.mjs            # Browser JS regression suite
```

---

## Documentation

- **[`docs/RESEARCH.md`](docs/RESEARCH.md)** — Technical paper: formal game model, hybrid architectures, proof of zero-dead-end belief masking, VRPO + EMAgnet derivations, configurable MMD search, 1,800-game preliminary comparison, and full hyperparameter tables.
- **[`docs/TRAINING.md`](docs/TRAINING.md)** — End-to-end training instructions (Blueprint, Belief Net, Neural Exploiter, Search Tuning) and hardware precision matrix.
- **[`docs/RULES.md`](docs/RULES.md)** — 108-card 1v1 competitive UNO rules specification.
- **[`web/README.md`](web/README.md)** — Browser WebGPU/WASM architecture, ONNX export, and daemon mode guide.

---

## License

MIT License — see [`LICENSE`](LICENSE).
