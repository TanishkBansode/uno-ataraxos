# Ataraxos-UNO

**An imperfect-information reinforcement learning agent and portfolio test-time search engine for 1v1 UNO — running 100% client-side via ONNX Runtime Web (WebGPU/WASM).**

<p align="center">
  <a href="https://tanishkbansode.github.io/uno-ataraxos/">
    <img src="https://img.shields.io/badge/▶_Play_Live_in_Browser-GitHub_Pages-00C853?style=for-the-badge" alt="Play Live"/>
  </a>
  <img src="https://img.shields.io/badge/Pytest_Suite-81%2F81_Passing-blue?style=for-the-badge" alt="Tests"/>
  <img src="https://img.shields.io/badge/C%2B%2B17_Engine-7.8M_Steps%2Fsec-orange?style=for-the-badge" alt="Simulator Speed"/>
  <img src="https://img.shields.io/badge/Browser_Models-17.8_MB_Total-purple?style=for-the-badge" alt="Model Size"/>
</p>

<p align="center">
  <img src="docs/demo_gameplay.png" alt="Ataraxos-UNO Live Gameplay with Belief X-Ray" width="880"/>
</p>

> **[Play 1v1 against Ataraxos-UNO in your browser →](https://tanishkbansode.github.io/uno-ataraxos/)**  
> Toggle **X-Ray** during a match to inspect the probability distribution the belief model infers over your hidden hand.

---

## Overview

Ataraxos-UNO adapts the Ataraxos imperfect-information RL and test-time search paradigm ([Sokota et al., *Nature* 2026](https://www.nature.com/articles/s41586-026-11036-y)) to **two-player competitive UNO with same-type draw stacking** ([`docs/RULES.md`](docs/RULES.md)).

The system combines four core components:

1. **C++17 Vectorized Engine (`VecUnoEnv`):** Runs at **7.8M steps/sec** across 512 parallel environments (Apple Silicon, `-O3`) with exact reshuffle provenance tracking and verified trajectory parity against both a Python reference engine and the browser JS rollout simulator.
2. **100M-Step Self-Play Blueprint (`UnoActorNet`, 2.24M params):** Trained in **~3.5 hours on a single CUDA GPU** (~5 hours on Apple Silicon MPS) via Variance-Reduced Policy Optimization (VRPO Expected SARSA($\lambda$)) generalized for non-alternating `Skip`/`Reverse` turns, Dual-Anchor EMAgnet regularization, and on-policy 24-fold $S_4$ color-permutation augmentation.
3. **Provenance-Exact Autoregressive Belief Network (`UnoBeliefNet`, 2.42M params):** Models $p(\mathcal{H}_{\text{opp}} \mid I)$ over canonical descending hand multisets with a zero-dead-end legal mask and exact post-reshuffle card bounds, improving validation log-likelihood by **+1.19 nats/hand** over an analytical multivariate hypergeometric prior.
4. **Portfolio Magnetic Mirror Descent (MMD) Search:** Evaluates candidate actions across paired belief worlds against a **3-style opponent rollout portfolio** `(Blueprint, Aggressive, Unpredictable)` to mitigate rollout overfitting against non-equilibrium opponents.

The entire test-time search loop—exact provenance tracking, neural belief sampling, cross-round Bayesian opponent style tracking, and batched parallel rollouts—runs **100% client-side in a non-blocking Web Worker** via WebGPU (up to 512 worlds, depth 14) or WASM fallback (96 worlds, depth 8), with zero backend requirements.

---

## Key Results

All playing-strength evaluations use **mirrored duplicate decks** (each shuffled 108-card deal is played twice with swapped seats) to cancel first-order deal luck. Full experimental methodology, confidence intervals, and ablations are detailed in [`docs/RESEARCH.md`](docs/RESEARCH.md).

### Blueprint Strength (100M Steps, Zero Search, ~1.8 ms/move)

| Opponent | Duplicate Decks (Games) | Win Rate |
| :--- | :---: | :---: |
| `RandomBot` | 500 (1,000) | **98.6%** |
| `10M-Step Self Snapshot` | 250 (500) | **77.3%** |
| `GreedyBot` | 250 (500) | **72.3%** |
| `ExpertHeuristicBot` | 250 (500) | **64.5%** |

- **Emergent Resource Hoarding:** Without reward shaping, a 15,850-turn diagnostic shows the Blueprint voluntarily draws while holding playable cards on **12.45%** of turns—**93.9%** of which occur when only `Wild`, `Wild +4`, or `+2` cards are playable.

### Controlled 2,400-Game Search Ablation (100 Duplicate Decks / 200 Games per Cell)

| Configuration | vs. Blueprint (200g) | vs. ExpertBot (200g) | vs. 15M Exploiter (200g) | 3-Axis Avg (600g) |
| :--- | :---: | :---: | :---: | :---: |
| Pure 100M Blueprint | 50.0% *(100–100)* | 61.0% *(122–78)* | 55.0% *(110–90)* | 55.3% |
| Static Risk-Averse Portfolio ($\gamma=4.0, \eta=8.0$) | **53.0%** *(106–94)* | **66.0%** *(132–68)* | 56.0% *(112–88)* | **58.3% (+3.0 pp)** |
| Adaptive Bayesian Portfolio (Tier-1) | **53.0%** *(106–94)* | 65.5% *(131–69)* | 55.0% *(110–90)* | 57.8% (+2.5 pp) |
| Adaptive Bayesian Hybrid (+ 3-Ply PDCFR+) | 50.0% *(100–100)* | 64.5% *(129–71)* | **57.0%** *(114–86)* | 57.2% (+1.9 pp) |

*(Note: With 200 games per cell, differences among the three portfolio variants lie within finite-sample noise while all three improve over the pure blueprint, especially against the OOD `ExpertHeuristicBot`. The interactive browser client and server `auto` profile run Adaptive Bayesian EV portfolio search with cross-round style persistence; static risk-averse and hybrid PDCFR+ modes are selectable via `scripts/serve.py`.)*

### Systems & Verification Metrics

- **C++ Simulator:** **7.80M steps/sec** (40,408 games/sec, 37.3 MB RAM) — ~1,850× faster than our Python reference environment (`~4.2k steps/sec`).
- **Rule & Feature Parity:** **0 mismatches** over 10,000 games (1.90M steps) vs. Python reference; **4,000/4,000 exact match** between browser JS features/rollouts and C++.
- **ONNX Export Parity:** **100/100** argmax match between PyTorch FP32 and ONNX (`max diff < 2e-6`).
- **In-Browser Latency:** **< 1 ms** single Actor pass on WebGPU (~8 ms WASM); **~40–120 ms/move** for main-thread search (192 worlds WebGPU) and non-blocking Web Worker search up to 512 worlds ($D = 14$).

---

## Scope & Limitations

- **Stochasticity of UNO:** Card deal variance bounds the maximum achievable single-game win rate well below 100%; edge emerges reliably over multi-game duplicate matches rather than individual hands.
- **1v1 Only:** Models heads-up 108-card UNO with same-type stacking (`Reverse = Skip`); does not support 3–4 player dynamics or multi-agent kingmaking.
- **Browser vs. Python Backend:** Tier-2 endgame 3-ply PDCFR+ currently executes only on the Python daemon (`scripts/serve.py` / `scripts/play.py`), while the browser Web Worker runs Tier-1 portfolio MMD search.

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

### 3. Native C++ Engine, Python Daemon & Terminal CLI
Requires Python 3.9+ and a C++17 compiler (GCC ≥ 9, Clang ≥ 11, or Apple Clang):

```bash
pip install -e .

# Optional: download pre-trained PyTorch checkpoints (~v1.0.0 release)
python scripts/download_checkpoints.py

# Launch local server (uses PyTorch daemon if checkpoints are present, else static ONNX UI)
python scripts/serve.py

# Play in terminal with live Belief X-Ray
python scripts/play.py --blueprint runs/blueprint_100m/latest.pt --belief runs/belief_20m/best.pt --xray
```

To train models from scratch, see [`docs/TRAINING.md`](docs/TRAINING.md).

### 4. Test Suite
```bash
pytest tests/ -q                           # 81 Python + C++ unit, RL, search & API tests
node tests/test_js_features_parity.mjs     # 4,000-step JS vs C++ feature parity
node tests/test_fast_rollout_parity.mjs    # 4,000-step JS vs C++ rollout parity
node tests/test_game_engine_simulation.mjs # 50 full games in UnoGameEngine
node tests/test_bugfixes_js.mjs            # Browser JS regression suite
```

---

## Documentation

- **[`docs/RESEARCH.md`](docs/RESEARCH.md)** — Technical paper: formal game model, hybrid architectures, proof of zero-dead-end belief masking, VRPO + Dual-Anchor EMAgnet derivations, portfolio MMD search, 2,400-game ablation analysis, and full hyperparameter tables.
- **[`docs/TRAINING.md`](docs/TRAINING.md)** — End-to-end training instructions (Blueprint, Belief Net, Neural Exploiter, Search Tuning) and hardware precision matrix.
- **[`docs/RULES.md`](docs/RULES.md)** — 108-card 1v1 competitive UNO rules specification.
- **[`web/README.md`](web/README.md)** — Browser WebGPU/WASM architecture, ONNX export, and daemon mode guide.

---

## License

MIT License — see [`LICENSE`](LICENSE).
