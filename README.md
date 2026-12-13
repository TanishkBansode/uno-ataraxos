# Ataraxos-UNO Web Interface

The `web/` directory contains the browser frontend and client-side inference engine for [**Ataraxos-UNO**](../README.md), a neural decision and search agent for competitive 1v1 UNO.

[**▶ Play Live on GitHub Pages**](https://tanishkbansode.github.io/uno-ataraxos/)

---

## 1. Inference Backends: Browser vs. Python Daemon

The interface supports two execution architectures depending on your setup:

| Feature | Client-Side In-Browser (Default) | Python Daemon Path |
| :--- | :--- | :--- |
| **Python / C++ Required** | **No** (Zero backend) | **Yes** (Python 3.9+, PyTorch, C++17 extension) |
| **Inference Engine** | ONNX Runtime Web (WebGPU / WASM) | Native PyTorch + C++ `VecUnoEnv` |
| **Model Execution** | **Client-side** (User's GPU via WebGPU, or WASM CPU fallback) | **Server-side** (Host CUDA, Apple Silicon MPS, or CPU) |
| **Search Capabilities** | In-browser Web Worker 3-style Portfolio Search `(Blueprint, Aggressive, Unpredictable)` with adaptive Bayesian EV (`riskGamma = 0.0`, `eta = 24.0`, adaptive `uniformMix = 0.03–0.25`) and cross-round style tracking (WebGPU: 512 worlds / 14 plies, WASM: 96 worlds / 8 plies) | Full `AtaraxosUnoAgent` (`auto`, `blueprint`, `mmd_single`, `portfolio_risk_averse`, `portfolio_adaptive` modes with online Bayesian style tracker and optional centralized Q-critic leaf evaluation) |
| **Static Hosting** | **Supported** (GitHub Pages, Cloudflare Pages, `npx serve`) | Requires a running Python host process |
| **Network Requests** | **None during gameplay** (Models download once and use the browser HTTP cache) | HTTP `POST /api/predict_choice` per bot turn |

---

## 2. Running the Web Interface

### Path A: Browser-Only Local Server (Zero Setup)
No PyTorch checkpoints or C++ compilers needed. Any static HTTP server will serve the client-side ONNX app:

```bash
# Using Node.js
npx serve web

# Or using Python's built-in static server
python3 -m http.server 8000 --directory web
```
Open <http://localhost:8000>. The bundled ONNX models (`web/model/*.onnx`) load directly into your browser's WebGPU/WASM engine.

---

### Path B: Local Python Daemon (Full PyTorch Agent)
If you want to run the full server-side PyTorch agent with deep search and custom checkpoint paths:

```bash
# 1. Build C++17 extension and install package
pip install -e .

# 2. Launch server (serves web/ and provides /api/predict_choice)
python scripts/serve.py \
  --port 8000 \
  --blueprint runs/blueprint_100m/latest.pt \
  --belief runs/belief_20m/best.pt
```

Open <http://localhost:8000>. The web interface automatically detects the local `/api/health` endpoint and routes bot decisions to the Python daemon.

---

## 3. Bundled Model Assets

All web models are stored in `web/model/` and tracked in the repository:

| Model Asset | File Size | Architecture & Role |
| :--- | :--- | :--- |
| `ataraxos_actor.onnx` | 8.58 MB | FP32 `UnoActorNet` policy (61 actions) & WDL value head (leaf evaluator) |
| `belief_enc.onnx` | 2.62 MB | Board & history context encoder for belief world sampling & X-Ray |
| `belief_dec.onnx` | 6.65 MB | Autoregressive descending multiset decoder for belief world sampling & X-Ray |

### Re-Exporting Models & Parity Verification
To re-export ONNX assets from PyTorch checkpoints and run numerical parity tests:

```bash
python scripts/export_onnx.py \
  --blueprint runs/blueprint_100m/latest.pt \
  --belief runs/belief_20m/best.pt \
  --output-dir web/model
```
This script validates:
- 100/100 argmax action parity between PyTorch and ONNX Runtime.
- Max absolute difference $< 10^{-4}$ on output probability and WDL tensors.

---

## 4. Analytics & Stats Tracking

- **In-Game Match & AI Stats (`📊 Stats`):** Tracks games played, wins/losses, win rate, win streaks, average turns, fastest win, recent matches, active inference backend (`WebGPU` / `WASM` / `Python Daemon`), and AI move latency in `localStorage`.
- **Site Visitor & Click Analytics (GoatCounter):** Cookie-free visitor and event tracking (`play-clicked`, `game-started`, `game-over-*`, `github-click`, `xray-open`, `stats-open`). To activate your dashboard:
  1. Sign up for a free site at <https://www.goatcounter.com> (e.g. `ataraxos-uno.goatcounter.com`).
  2. Set `<meta name="goatcounter-code" content="ataraxos-uno" />` in `web/index.html`.
  3. Localhost visits are automatically ignored so local testing never pollutes production stats.

---

## 5. Browser Compatibility & Performance

- **WebGPU (Preferred):** Provides sub-millisecond tensor operations on Chrome, Edge, and Safari (macOS 14+ / iOS 17+). Runs on Metal, DirectX 12, or Vulkan.
- **WebAssembly (WASM Fallback):** Automatically activates if WebGPU is unavailable or disabled. Multi-threaded WASM utilizes SIMD instructions for CPU evaluation.
- **Cross-Origin Isolation:** The web server sends `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp` headers to enable high-precision timers and `SharedArrayBuffer` threading.
