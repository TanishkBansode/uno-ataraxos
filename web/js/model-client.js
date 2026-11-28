// Strict Model Client for Ataraxos-UNO supporting both In-Browser WebGPU/WASM and Remote Daemon
import { CONFIG } from "./config.js";

export class FatalNeuralModelException extends Error {
  constructor(message, details = null) {
    super(message);
    this.name = "FatalNeuralModelException";
    this.details = details;
  }
}

export class AtaraxosModelClient {
  constructor(endpointUrl = CONFIG.DEFAULT_API_URL) {
    this.endpointUrl = endpointUrl;
    this.remoteUnavailable = false;
    this.isServerAvailable = false;
    this.serverHealthData = null;
    this.inBrowserEngine = null;
    this.searchEngine = null;
    this.worker = null;
    this.workerBroken = false;
    this._workerReqId = 0;
    this._workerPending = new Map();
    this._workerLoaded = false;
    this._workerBeliefLoaded = false;
    this._workerDevice = null;
    this._workerLoadingPromise = null;
    this.preferInBrowser = false;
    this.timeoutMs = CONFIG.INFERENCE_TIMEOUT_MS;
    this.currentMode = "auto"; // "auto" | "blueprint" | "online_bayesian" | "hybrid" | "risk_averse" | "static" | "tier1"
    this.oppPosterior = null; // Stateless opponent tracking JSON pass-through

    this.telemetry = {
      totalCalls: 0,
      lastLatencyMs: 0,
      fallbackCount: 0,
    };
  }

  setEndpointUrl(url) {
    this.endpointUrl = url;
    this.remoteUnavailable = false;
  }

  setMode(mode) {
    this.currentMode = mode || "auto";
  }

  get mode() {
    return this.currentMode;
  }

  resetGame(preserveSession = true) {
    if (preserveSession && this.oppPosterior && typeof this.oppPosterior === "object") {
      const carryover = 0.65;
      const prior = [0.50, 0.30, 0.20];
      const prevW = Array.isArray(this.oppPosterior.weights)
        ? this.oppPosterior.weights
        : prior;
      const blended = prevW.map((w, i) => carryover * Number(w || 0) + (1 - carryover) * prior[i]);
      const sum = blended.reduce((a, b) => a + b, 0) || 1.0;
      const norm = blended.map((v) => v / sum);
      const emaSurp =
        carryover * Number(this.oppPosterior.ema_surprisal ?? 0.5) + (1 - carryover) * 0.5;
      this.oppPosterior = {
        weights: norm,
        posterior: {
          blueprint: norm[0],
          aggressive: norm[1],
          unpredictable: norm[2],
        },
        blueprint: norm[0],
        aggressive: norm[1],
        unpredictable: norm[2],
        ema_surprisal: emaSurp,
        cached_turn: null,
        cached_action_probs: null,
        last_observed_turn: -1,
      };
    } else {
      this.oppPosterior = null;
    }

    if (this.searchEngine && typeof this.searchEngine.resetRound === "function") {
      this.searchEngine.resetRound(preserveSession);
    }
    if (this.worker && !this.workerBroken) {
      this._callWorker("resetGame", { preserveSession }).catch(() => {});
    }
  }

  setPreferInBrowser(prefer) {
    this.preferInBrowser = Boolean(prefer);
  }

  get isInBrowserLoaded() {
    return Boolean(
      this._workerLoaded || (this.inBrowserEngine && this.inBrowserEngine.isLoaded),
    );
  }

  get isInBrowserBeliefLoaded() {
    return Boolean(
      this._workerBeliefLoaded || (this.inBrowserEngine && this.inBrowserEngine.beliefLoaded),
    );
  }

  get inBrowserDevice() {
    if (this._workerLoaded && this._workerDevice) return this._workerDevice;
    return this.inBrowserEngine ? this.inBrowserEngine.device : null;
  }

  _ensureWorker() {
    if (this.workerBroken || typeof Worker === "undefined") return null;
    if (this.worker) return this.worker;
    try {
      const worker = new Worker(new URL("./search-worker.js", import.meta.url), {
        type: "module",
      });
      worker.onmessage = (event) => {
        const msg = event.data || {};
        const entry = this._workerPending.get(msg.id);
        if (!entry) return;
        if (msg.type === "progress") {
          if (entry.onProgress) entry.onProgress(msg.pct, msg.text);
          return;
        }
        this._workerPending.delete(msg.id);
        if (msg.type === "error") {
          entry.reject(new Error(msg.error || "Search worker error"));
        } else {
          entry.resolve(msg.result);
        }
      };
      worker.onerror = (err) => {
        this.workerBroken = true;
        this._workerLoaded = false;
        const rejectErr = new Error(
          err && err.message ? err.message : "Search worker failed",
        );
        for (const [, entry] of this._workerPending) {
          entry.reject(rejectErr);
        }
        this._workerPending.clear();
        this.worker = null;
      };
      this.worker = worker;
      return worker;
    } catch (_) {
      this.workerBroken = true;
      return null;
    }
  }

  _callWorker(type, payload = {}, onProgress = null) {
    const worker = this._ensureWorker();
    if (!worker) {
      return Promise.reject(new Error("Web Worker unavailable"));
    }
    const id = ++this._workerReqId;
    return new Promise((resolve, reject) => {
      this._workerPending.set(id, { resolve, reject, onProgress });
      worker.postMessage({ id, type, ...payload });
    });
  }

  async _ensureInBrowserEngine() {
    if (!this.inBrowserEngine) {
      const { InBrowserAtaraxosEngine } = await import("./onnx-engine.js");
      this.inBrowserEngine = new InBrowserAtaraxosEngine();
    }
    return this.inBrowserEngine;
  }

  async initInBrowser(progressCallback) {
    if (this._workerLoaded) return;
    if (this._workerLoadingPromise) return this._workerLoadingPromise;

    const worker = this._ensureWorker();
    if (worker) {
      this._workerLoadingPromise = (async () => {
        try {
          const { resolveActorModelPath } = await import("./onnx-engine.js");
          const actorUrl = resolveActorModelPath();
          const res = await this._callWorker("init", { actorUrl }, progressCallback);
          this._workerLoaded = Boolean(res && res.isLoaded);
          this._workerDevice = res ? res.device : "wasm";
          this._workerLoadingPromise = null;
          return;
        } catch (workerErr) {
          console.warn(
            "[Ataraxos] Search Worker init failed, falling back to main thread:",
            workerErr,
          );
          this.workerBroken = true;
          this.worker = null;
          this._workerLoaded = false;
          this._workerLoadingPromise = null;
        }
        const engine = await this._ensureInBrowserEngine();
        return engine.init(progressCallback);
      })();
      return this._workerLoadingPromise;
    }

    const engine = await this._ensureInBrowserEngine();
    return engine.init(progressCallback);
  }

  async initInBrowserBelief(progressCallback) {
    if (this.worker && !this.workerBroken && this._workerLoaded) {
      try {
        const res = await this._callWorker("initBelief", {}, progressCallback);
        this._workerBeliefLoaded = Boolean(res && res.beliefLoaded);
        return;
      } catch (_) {}
    }
    const engine = await this._ensureInBrowserEngine();
    return engine.initBeliefModels(progressCallback);
  }

  async checkHealth(probeUrl = this.endpointUrl) {
    let targetUrl = probeUrl || this.endpointUrl;
    if (typeof window !== "undefined" && window.location) {
      const isLocal =
        window.location.hostname === "localhost" ||
        window.location.hostname === "127.0.0.1";
      const hasExplicitApi = Boolean(
        new URLSearchParams(window.location.search).get("api"),
      );
      if (!isLocal && !hasExplicitApi && !targetUrl) {
        this.isServerAvailable = false;
        return false;
      }
    }
    if (!targetUrl || this.remoteUnavailable) {
      this.isServerAvailable = false;
      return false;
    }

    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 600); // 600ms fast probe
    try {
      const response = await fetch(`${targetUrl}/api/health`, {
        signal: controller.signal,
        headers: { Accept: "application/json" },
      });
      if (response.ok) {
        this.serverHealthData = await response.json();
        const agentLoaded =
          this.serverHealthData &&
          this.serverHealthData.status === "ok" &&
          this.serverHealthData.agent_loaded !== false;
        this.isServerAvailable = Boolean(agentLoaded);
        this.remoteUnavailable = false;
        return this.isServerAvailable;
      } else {
        this.isServerAvailable = false;
        return false;
      }
    } catch (_) {
      this.isServerAvailable = false;
      return false;
    } finally {
      clearTimeout(timer);
    }
  }

  async predictAction(featureBundle) {
    this.telemetry.totalCalls++;
    const startTime = performance.now();

    let choice = null;
    let probs = {};
    let winProb = 0.5;
    let modeUsed = this.currentMode;
    let techniqueLabel = "Ataraxos AI";
    let engineBackend = "server";
    let beliefXray = null;

    // 1. Try Remote Daemon if active and reachable
    if (this.isServerAvailable && this.endpointUrl && !this.remoteUnavailable && !this.preferInBrowser) {
      const controller = new AbortController();
      const timeoutTimer = setTimeout(() => controller.abort(), this.timeoutMs);
      try {
        const payload = {
          state: featureBundle.state || featureBundle,
          mode: this.currentMode || "auto",
          opp_posterior: this.oppPosterior,
        };

        const response = await fetch(`${this.endpointUrl}/api/predict_choice`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          signal: controller.signal,
          body: JSON.stringify(payload),
        });

        if (response.ok) {
          const data = await response.json();
          if (data && !data.__error__ && !data.error) {
            choice = data.action_key || data.action || data.choice;
            probs = data.action_probs || data.probabilities || {};
            winProb = Number(data.win_prob ?? 0.5);
            modeUsed = data.mode_used || this.currentMode;
            techniqueLabel = data.technique_label || "Ataraxos AI";
            engineBackend = "server";
            beliefXray = data.belief_xray || null;
            if (data.opp_posterior) {
              this.oppPosterior = data.opp_posterior;
            }
          }
        } else {
          this.isServerAvailable = false;
        }
      } catch (daemonErr) {
        this.isServerAvailable = false;
      } finally {
        clearTimeout(timeoutTimer);
      }
    }

    // 2. Client-Side In-Browser Inference (Web Worker preferred, main-thread fallback)
    if (!choice) {
      try {
        if (!this.isInBrowserLoaded) {
          await this.initInBrowser();
        }

        if (this._workerLoaded && this.worker && !this.workerBroken) {
          const workerBackend = this._workerDevice === "webgpu" ? "browser_webgpu" : "browser_wasm";
          if (this.currentMode !== "blueprint" && featureBundle.searchSnapshot) {
            const pred = await this._callWorker("search", {
              envSnapshot: featureBundle.searchSnapshot,
              deterministic: true,
            });
            choice = pred.action_key || pred.action;
            probs = pred.action_probs;
            winProb = pred.win_prob;
            modeUsed = "risk_averse_search";
            techniqueLabel = "Ataraxos AI (Web Worker)";
            engineBackend = workerBackend;
            beliefXray = pred.belief_xray;
          } else {
            const pred = await this._callWorker("predict", {
              cardFeatures: featureBundle.cardFeatures,
              globalFeatures: featureBundle.globalFeatures,
              historyTokens: featureBundle.historyTokens,
              legalMask: featureBundle.legalMask,
            });
            choice = pred.action_key || pred.action;
            probs = pred.action_probs;
            winProb = pred.win_prob;
            modeUsed = "blueprint";
            techniqueLabel = "Ataraxos AI";
            engineBackend = workerBackend;
            beliefXray = pred.belief_xray;
          }
        } else {
          const browserEngine = await this._ensureInBrowserEngine();
          if (!browserEngine.isLoaded) {
            await browserEngine.init();
          }

          if (this.currentMode === "blueprint") {
            const pred = await browserEngine.predict(featureBundle);
            choice = pred.action_key || pred.action;
            probs = pred.action_probs;
            winProb = pred.win_prob;
            modeUsed = "blueprint";
            techniqueLabel = "Ataraxos AI";
            engineBackend = browserEngine.device === "webgpu" ? "browser_webgpu" : "browser_wasm";
            beliefXray = pred.belief_xray;
          } else {
            if (!this.searchEngine) {
              const { RiskAverseSearchEngine } = await import("./risk-averse-search.js");
              this.searchEngine = new RiskAverseSearchEngine(browserEngine);
            }

            if (featureBundle.fastEnv) {
              const pred = await this.searchEngine.search({
                rootEnv: featureBundle.fastEnv,
                deterministic: true,
              });
              choice = pred.action_key || pred.action;
              probs = pred.action_probs;
              winProb = pred.win_prob;
              modeUsed = "risk_averse_search";
              techniqueLabel = "Ataraxos AI";
              engineBackend = browserEngine.device === "webgpu" ? "browser_webgpu" : "browser_wasm";
              beliefXray = pred.belief_xray;
            } else {
              const pred = await browserEngine.predict(featureBundle);
              choice = pred.action_key || pred.action;
              probs = pred.action_probs;
              winProb = pred.win_prob;
              modeUsed = "blueprint";
              techniqueLabel = "Ataraxos AI";
              engineBackend = browserEngine.device === "webgpu" ? "browser_webgpu" : "browser_wasm";
              beliefXray = pred.belief_xray;
            }
          }
        }
      } catch (browserErr) {
        throw new FatalNeuralModelException(
          `In-browser neural inference failed: ${browserErr.message}`,
          browserErr,
        );
      }
    }

    const elapsedMs = performance.now() - startTime;
    this.telemetry.lastLatencyMs = elapsedMs;

    return {
      action: choice,
      action_key: choice,
      probabilities: probs,
      win_prob: winProb,
      mode_used: modeUsed,
      technique_label: techniqueLabel,
      engine_backend: engineBackend,
      belief_xray: beliefXray,
      latencyMs: elapsedMs,
    };
  }
}

// Backward-compatible alias
export { AtaraxosModelClient as LayaModelClient };
