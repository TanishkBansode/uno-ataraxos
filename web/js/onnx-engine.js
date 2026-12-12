// In-Browser ONNX Neural Inference Engine for Ataraxos-UNO
// Runs 2.24M-param UnoActorNet (~8.9 MB FP32) + optional UnoBeliefNet completely inside the browser.
// Supports native WebGPU acceleration (Metal on macOS, DirectX on Windows, Vulkan on Linux)
// with clean multithreaded SIMD WASM fallback. Zero tokenizer, zero external HF weights download!

import {
  ACTION_NAMES,
  CARD_NAMES,
  TRAIT,
  cardTrait,
  cardColor,
  computeEligible,
} from "./ataraxos-features.js";

const DEFAULT_ACTOR_URL = new URL("../model/ataraxos_actor.onnx", import.meta.url).href;
const DEFAULT_BELIEF_ENC_URL = new URL("../model/belief_enc.onnx", import.meta.url).href;
const DEFAULT_BELIEF_DEC_URL = new URL("../model/belief_dec.onnx", import.meta.url).href;

const ORT_ESM_CANDIDATES = [
  "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/ort.webgpu.min.mjs",
  "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/ort.min.mjs",
];

function disposeTensorMap(map) {
  if (!map) return;
  for (const val of Object.values(map)) {
    if (val && typeof val.dispose === "function") {
      val.dispose();
    }
  }
}

export async function ensureOrt() {
  if (typeof globalThis !== "undefined" && globalThis.ort) {
    return globalThis.ort;
  }
  let lastErr = null;
  for (const url of ORT_ESM_CANDIDATES) {
    try {
      const mod = await import(url);
      const ortObj = mod?.default || mod;
      if (ortObj && ortObj.InferenceSession) {
        if (typeof globalThis !== "undefined") {
          globalThis.ort = ortObj;
        }
        return ortObj;
      }
    } catch (err) {
      lastErr = err;
    }
  }
  throw new Error(
    `onnxruntime-web not available in current context${lastErr ? `: ${lastErr.message}` : "."}`,
  );
}

/** ?model=<url> or <meta name="uno-model"> override the weights location. */
export function resolveActorModelPath() {
  if (typeof window !== "undefined" && window.location) {
    try {
      const override = new URLSearchParams(window.location.search).get("model");
      if (override && override.trim()) return override.trim();
    } catch (_) {}
  }
  if (typeof document !== "undefined") {
    const meta = document.querySelector('meta[name="uno-model"]');
    const value = meta && (meta.getAttribute("content") || "").trim();
    if (value) return value;
  }
  return DEFAULT_ACTOR_URL;
}

export class InBrowserAtaraxosEngine {
  constructor() {
    this._ort = null;
    this.session = null;
    this.beliefEncSession = null;
    this.beliefDecSession = null;
    this.isLoaded = false;
    this.isLoading = false;
    this.loadProgress = 0;
    this.device = "wasm";
    this.threads = 1;
    this.crossOriginIsolated = false;
    this.beliefLoaded = false;
  }

  static async _webgpuAvailable() {
    if (typeof navigator === "undefined" || !navigator.gpu) return false;
    try {
      const adapter = await navigator.gpu.requestAdapter({
        powerPreference: "high-performance",
      });
      return Boolean(adapter);
    } catch (_) {
      return false;
    }
  }

  _configureOrtEnv(ort) {
    const isolated =
      typeof crossOriginIsolated !== "undefined" && crossOriginIsolated === true;
    this.crossOriginIsolated = isolated;
    const hardwareThreads =
      typeof navigator !== "undefined" && navigator.hardwareConcurrency
        ? navigator.hardwareConcurrency
        : 4;
    this.threads = isolated ? Math.min(4, Math.max(1, hardwareThreads)) : 1;

    if (ort.env && ort.env.wasm) {
      ort.env.wasm.numThreads = this.threads;
      ort.env.wasm.simd = true;
      ort.env.wasm.proxy = false;
      ort.env.wasm.wasmPaths =
        "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
    }
    if (ort.env) {
      ort.env.logLevel = "error";
    }
  }

  async _fetchBuffer(url, progressCb, startPct = 10, endPct = 80, label = "Model") {
    const resp = await fetch(url);
    if (!resp.ok) {
      throw new Error(`Failed to load ${label} from ${url}: HTTP ${resp.status}`);
    }
    const contentLength = Number(resp.headers.get("Content-Length") || 0);

    if (!contentLength || !resp.body) {
      const buf = await resp.arrayBuffer();
      if (progressCb) progressCb(endPct, `Loaded ${label}`);
      return buf;
    }

    const reader = resp.body.getReader();
    const chunks = [];
    let received = 0;

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      received += value.length;
      if (progressCb) {
        const pct = startPct + (received / contentLength) * (endPct - startPct);
        const mb = (received / (1024 * 1024)).toFixed(1);
        const totalMb = (contentLength / (1024 * 1024)).toFixed(1);
        progressCb(Math.min(endPct, Math.round(pct)), `Loading ${label} (${mb} / ${totalMb} MB)...`);
      }
    }

    const all = new Uint8Array(received);
    let offset = 0;
    for (const chunk of chunks) {
      all.set(chunk, offset);
      offset += chunk.length;
    }
    return all.buffer;
  }

  async init(progressCallback = null, actorUrlOverride = null) {
    if (this.isLoaded) return;
    if (this.isLoading) {
      while (this.isLoading) {
        await new Promise((r) => setTimeout(r, 80));
      }
      return;
    }
    this.isLoading = true;

    try {
      const ort = await ensureOrt();
      this._ort = ort;
      this._configureOrtEnv(ort);

      const hasWebGpu = await InBrowserAtaraxosEngine._webgpuAvailable();
      const modelPath = actorUrlOverride || resolveActorModelPath();

      if (progressCallback) {
        progressCallback(10, `Loading AI model (${hasWebGpu ? "WebGPU" : "WASM"})...`);
      }

      const modelBuffer = await this._fetchBuffer(
        modelPath,
        progressCallback,
        15,
        70,
        "Ataraxos-UNO Actor",
      );

      if (progressCallback) {
        progressCallback(75, "Initializing engine...");
      }

      const executionProviders = hasWebGpu
        ? [
            {
              name: "webgpu",
              deviceType: "default",
              powerPreference: "high-performance",
            },
            "wasm",
          ]
        : ["wasm"];

      const sessionOptions = {
        executionProviders,
        graphOptimizationLevel: "all",
        logSeverityLevel: 3,
      };

      if (hasWebGpu) {
        try {
          this.session = await ort.InferenceSession.create(modelBuffer, sessionOptions);
          if (progressCallback) progressCallback(85, "Preparing model...");
          await this._prewarmActor();
          this.device = "webgpu";
        } catch (gpuErr) {
          console.warn("[Ataraxos] WebGPU failed, falling back to multi-threaded WASM:", gpuErr);
          this.session = await ort.InferenceSession.create(modelBuffer, {
            executionProviders: ["wasm"],
            graphOptimizationLevel: "all",
            logSeverityLevel: 3,
          });
          if (progressCallback) progressCallback(85, "Preparing model...");
          await this._prewarmActor();
          this.device = "wasm";
        }
      } else {
        this.session = await ort.InferenceSession.create(modelBuffer, {
          executionProviders: ["wasm"],
          graphOptimizationLevel: "all",
          logSeverityLevel: 3,
        });
        if (progressCallback) progressCallback(85, "Preparing model...");
        await this._prewarmActor();
        this.device = "wasm";
      }

      this.isLoaded = true;
      this.isLoading = false;
      if (progressCallback) {
        progressCallback(100, `Ready (${this.device.toUpperCase()})`);
      }
    } catch (err) {
      this.isLoading = false;
      this.isLoaded = false;
      console.error("[Ataraxos] In-Browser Neural Engine init failed:", err);
      throw err;
    }
  }

  async _prewarmActor() {
    if (!this.session) return;
    const ort = this._ort || (await ensureOrt());
    const dummyCf = new Float32Array(54 * 7);
    const dummyGf = new Float32Array(10);
    const dummyHt = new BigInt64Array(48 * 5);
    // Fill padding tokens: [2, 61, 4, 0, 0]
    for (let i = 0; i < 48; i++) {
      dummyHt[i * 5 + 0] = 2n;
      dummyHt[i * 5 + 1] = 61n;
      dummyHt[i * 5 + 2] = 4n;
      dummyHt[i * 5 + 3] = 0n;
      dummyHt[i * 5 + 4] = 0n;
    }
    const dummyMask = new Float32Array(61);
    dummyMask[60] = 1.0;

    const feeds = {
      card_features: new ort.Tensor("float32", dummyCf, [1, 54, 7]),
      global_features: new ort.Tensor("float32", dummyGf, [1, 10]),
      history_tokens: new ort.Tensor("int64", dummyHt, [1, 48, 5]),
      legal_mask: new ort.Tensor("float32", dummyMask, [1, 61]),
    };
    let results = null;
    try {
      results = await this.session.run(feeds);
    } finally {
      disposeTensorMap(feeds);
      disposeTensorMap(results);
    }
  }

  async initBeliefModels(progressCallback = null) {
    if (this.beliefLoaded) return;
    try {
      const ort = this._ort || (await ensureOrt());
      this._ort = ort;
      const hasWebGpu = this.device === "webgpu";
      const ep = hasWebGpu
        ? [
            {
              name: "webgpu",
              deviceType: "default",
              powerPreference: "high-performance",
            },
            "wasm",
          ]
        : ["wasm"];

      const encBuf = await this._fetchBuffer(DEFAULT_BELIEF_ENC_URL, progressCallback, 0, 50, "Belief Encoder");
      const decBuf = await this._fetchBuffer(DEFAULT_BELIEF_DEC_URL, progressCallback, 50, 95, "Belief Decoder");

      try {
        this.beliefEncSession = await ort.InferenceSession.create(encBuf, { executionProviders: ep, logSeverityLevel: 3 });
        this.beliefDecSession = await ort.InferenceSession.create(decBuf, { executionProviders: ep, logSeverityLevel: 3 });
      } catch (epErr) {
        if (hasWebGpu) {
          console.warn("[Ataraxos] Belief WebGPU failed, falling back to WASM:", epErr);
          this.beliefEncSession = await ort.InferenceSession.create(encBuf, { executionProviders: ["wasm"], logSeverityLevel: 3 });
          this.beliefDecSession = await ort.InferenceSession.create(decBuf, { executionProviders: ["wasm"], logSeverityLevel: 3 });
        } else {
          throw epErr;
        }
      }
      this.beliefLoaded = true;
      if (progressCallback) progressCallback(100, "Card tracker ready");
    } catch (e) {
      console.warn("[Ataraxos] Could not load optional in-browser belief models:", e);
    }
  }

  /**
   * Run Blueprint inference on provided Ataraxos features.
   */
  async predict({ cardFeatures, globalFeatures, historyTokens, legalMask }) {
    if (!this.isLoaded || !this.session) {
      throw new Error("Ataraxos In-Browser Neural Engine is not initialized.");
    }
    const ort = this._ort || (await ensureOrt());
    const t0 = performance.now();

    // Ensure BigInt64Array for history_tokens
    let htTensorData = historyTokens;
    if (!(historyTokens instanceof BigInt64Array)) {
      const bi = new BigInt64Array(historyTokens.length);
      for (let i = 0; i < historyTokens.length; i++) {
        bi[i] = BigInt(historyTokens[i]);
      }
      htTensorData = bi;
    }

    const feeds = {
      card_features: new ort.Tensor("float32", cardFeatures, [1, 54, 7]),
      global_features: new ort.Tensor("float32", globalFeatures, [1, 10]),
      history_tokens: new ort.Tensor("int64", htTensorData, [1, 48, 5]),
      legal_mask: new ort.Tensor("float32", legalMask, [1, 61]),
    };

    let results = null;
    let actionProbs;
    let wdlProbs;
    try {
      results = await this.session.run(feeds);
      actionProbs = Array.from(results.action_probs.data);
      wdlProbs = Array.from(results.wdl_probs.data); // [P(Loss), P(Draw), P(Win)]
    } finally {
      disposeTensorMap(feeds);
      disposeTensorMap(results);
    }
    const latencyMs = performance.now() - t0;

    // Argmax over legal actions
    let bestAction = 60;
    let maxP = -1.0;
    for (let i = 0; i < 61; i++) {
      if (legalMask[i] > 0.5 && actionProbs[i] > maxP) {
        maxP = actionProbs[i];
        bestAction = i;
      }
    }

    const winProb = (wdlProbs[2] || 0) + 0.5 * (wdlProbs[1] || 0);
    const actionKey = ACTION_NAMES[bestAction] || "draw";

    // Optional fast belief X-Ray if belief models are loaded
    let beliefXray = null;
    if (this.beliefLoaded && this.beliefEncSession && this.beliefDecSession) {
      try {
        beliefXray = await this.sampleBeliefXray({
          cardFeatures,
          globalFeatures,
          historyTokens: htTensorData,
          oppHandSize: Math.round(globalFeatures[1] * 20.0),
        });
      } catch (bErr) {
        console.warn("[Ataraxos] In-browser belief sampling error:", bErr);
      }
    }

    return {
      action_id: bestAction,
      action: actionKey,
      action_key: actionKey,
      action_probs: actionProbs,
      win_prob: winProb,
      latency_ms: latencyMs,
      device: this.device,
      mode_used: `in-browser (${this.device.toUpperCase()})`,
      belief_xray: beliefXray,
    };
  }

  async sampleBeliefHands({
    cardFeatures,
    globalFeatures,
    historyTokens,
    oppHandSize = 7,
    K = 16,
    temp = 1.0,
    uniformMix = 0.03,
  }) {
    if (!this.beliefEncSession || !this.beliefDecSession || oppHandSize <= 0 || K <= 0) {
      return null;
    }
    const ort = this._ort || (await ensureOrt());

    // Ensure BigInt64Array for history_tokens
    let htTensorData = historyTokens;
    if (!(historyTokens instanceof BigInt64Array)) {
      const bi = new BigInt64Array(historyTokens.length);
      for (let i = 0; i < historyTokens.length; i++) {
        bi[i] = BigInt(historyTokens[i]);
      }
      htTensorData = bi;
    }

    // Run Encoder ONCE
    const encFeeds = {
      card_features: new ort.Tensor("float32", cardFeatures, [1, 54, 7]),
      global_features: new ort.Tensor("float32", globalFeatures, [1, 10]),
      history_tokens: new ort.Tensor("int64", htTensorData, [1, 48, 5]),
    };
    let encOut = null;
    let encContext;
    try {
      encOut = await this.beliefEncSession.run(encFeeds);
      encContext = new Float32Array(encOut.enc_context.data); // Float32Array [256]
    } finally {
      disposeTensorMap(encFeeds);
      disposeTensorMap(encOut);
    }

    // Batched autoregressive sampling of K belief hands
    const encContextBatch = new Float32Array(K * 256);
    for (let k = 0; k < K; k++) {
      encContextBatch.set(encContext, k * 256);
    }

    // Exact eligible limits with reshuffle provenance matching compute_eligible()
    const eligibleBase = computeEligible(cardFeatures, globalFeatures);

    const picked = new Float32Array(K * 54);
    const remElig = new Float32Array(K * 54);
    for (let k = 0; k < K; k++) {
      const base = k * 54;
      for (let c = 0; c < 54; c++) {
        remElig[base + c] = eligibleBase[c];
      }
    }
    const prevTokens = new BigInt64Array(K).fill(54n); // BOS
    const hasP2 = new Uint8Array(K);
    const hasP4 = new Uint8Array(K);
    const hasRed = new Uint8Array(K);
    const hasGreen = new Uint8Array(K);
    const hasBlue = new Uint8Array(K);
    const hasYellow = new Uint8Array(K);

    const invTemp = 1.0 / Math.max(temp, 1e-4);
    const uMix = Math.max(0.0, Math.min(1.0, uniformMix));

    for (let j = 0; j < oppHandSize; j++) {
      const needed = oppHandSize - j;
      const stepMask = new Float32Array(K * 54);
      const neededArr = new Float32Array(K).fill(needed);

      for (let k = 0; k < K; k++) {
        const base = k * 54;
        const prev = Number(prevTokens[k]);
        let availSum = 0;
        for (let c = 0; c < 54; c++) {
          availSum += remElig[base + c];
          if (c <= prev && remElig[base + c] > 0 && availSum >= needed) {
            stepMask[base + c] = 1.0;
          }
        }
      }

      const decFeeds = {
        enc_context: new ort.Tensor("float32", encContextBatch, [K, 256]),
        picked_so_far: new ort.Tensor("float32", picked, [K, 54]),
        remaining_eligible: new ort.Tensor("float32", remElig, [K, 54]),
        prev_card_token: new ort.Tensor("int64", prevTokens, [K]),
        cards_still_needed: new ort.Tensor("float32", neededArr, [K]),
        step_legal_mask: new ort.Tensor("float32", stepMask, [K, 54]),
      };

      let decOut = null;
      let probs;
      try {
        decOut = await this.beliefDecSession.run(decFeeds);
        probs = new Float32Array(decOut.step_probs.data);
      } finally {
        disposeTensorMap(decFeeds);
        disposeTensorMap(decOut);
      }

      for (let k = 0; k < K; k++) {
        const base = k * 54;
        let lastLegalCard = -1;
        let modelSum = 0.0;
        let unifSum = 0.0;

        const legalProbs = new Float32Array(54);
        for (let c = 0; c < 54; c++) {
          if (stepMask[base + c] > 0.5) {
            lastLegalCard = c;
            const pTempered = invTemp === 1.0
              ? probs[base + c]
              : Math.pow(Math.max(1e-12, probs[base + c]), invTemp);
            legalProbs[c] = pTempered;
            modelSum += pTempered;
            unifSum += Math.max(0.0, remElig[base + c]);
          }
        }

        const r = Math.random();
        let chosenCard = lastLegalCard >= 0 ? lastLegalCard : 0;
        let cum = 0.0;
        const normModel = Math.max(1e-9, modelSum);
        const normUnif = Math.max(1e-9, unifSum);

        for (let c = 0; c < 54; c++) {
          if (stepMask[base + c] > 0.5) {
            const pM = legalProbs[c] / normModel;
            const pU = Math.max(0.0, remElig[base + c]) / normUnif;
            const pFinal = uMix > 0.0 ? (1.0 - uMix) * pM + uMix * pU : pM;
            cum += pFinal;
            if (r <= cum) {
              chosenCard = c;
              break;
            }
          }
        }

        picked[base + chosenCard]++;
        remElig[base + chosenCard] = Math.max(0, remElig[base + chosenCard] - 1);
        prevTokens[k] = BigInt(chosenCard);

        const tr = cardTrait(chosenCard);
        const col = cardColor(chosenCard);
        if (tr === TRAIT.DRAW_2) hasP2[k] = 1;
        if (tr === TRAIT.WILD_DRAW_4) hasP4[k] = 1;
        if (col === 0) hasRed[k] = 1;
        if (col === 1) hasGreen[k] = 1;
        if (col === 2) hasBlue[k] = 1;
        if (col === 3) hasYellow[k] = 1;
      }
    }

    const hands = new Array(K);
    let hasP2Count = 0;
    let hasP4Count = 0;
    let redCount = 0;
    let greenCount = 0;
    let blueCount = 0;
    let yellowCount = 0;
    for (let k = 0; k < K; k++) {
      const base = k * 54;
      const h = new Uint8Array(54);
      for (let c = 0; c < 54; c++) {
        h[c] = Math.round(picked[base + c]);
      }
      hands[k] = h;
      hasP2Count += hasP2[k];
      hasP4Count += hasP4[k];
      redCount += hasRed[k];
      greenCount += hasGreen[k];
      blueCount += hasBlue[k];
      yellowCount += hasYellow[k];
    }

    return {
      hands,
      xray: {
        p_plus_2: hasP2Count / K,
        p_plus_4: hasP4Count / K,
        p_red: redCount / K,
        p_green: greenCount / K,
        p_blue: blueCount / K,
        p_yellow: yellowCount / K,
        opp_hand_size: oppHandSize,
      },
    };
  }

  async sampleBeliefXray({ cardFeatures, globalFeatures, historyTokens, oppHandSize = 7 }) {
    const res = await this.sampleBeliefHands({
      cardFeatures,
      globalFeatures,
      historyTokens,
      oppHandSize,
      K: 16,
      temp: 1.0,
      uniformMix: 0.03,
    });
    return res ? res.xray : null;
  }
}
