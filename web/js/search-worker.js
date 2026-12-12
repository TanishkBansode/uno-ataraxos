// Client-Side Web Worker for Non-Blocking Ataraxos Risk-Averse Search & ONNX Inference
import { AtaraxosFeatureTracker } from "./ataraxos-features.js";
import { FastUnoEnv } from "./fast-rollout.js";
import { InBrowserAtaraxosEngine } from "./onnx-engine.js";
import { RiskAverseSearchEngine } from "./risk-averse-search.js";

const engine = new InBrowserAtaraxosEngine();
const searchEngine = new RiskAverseSearchEngine(engine);

function reconstructFastEnv(snap) {
  const env = new FastUnoEnv(42);
  const rootP = snap.currentPlayer;
  const oppP = 1 - rootP;
  env.hands[rootP] = Array.from(snap.myHandIds || []);
  // Placeholder array of length oppHandSize; overwritten by sampled belief hands in search
  env.hands[oppP] = new Array(snap.oppHandSize || 0).fill(0);
  env.deck = new Array(snap.deckCount || 0).fill(0);
  env.discardPile = Array.from(snap.discardPile || []);
  env.target = snap.target;
  env.activeColor = snap.activeColor;
  env.stack = snap.stack;
  env.currentPlayer = rootP;
  env.isOver = Boolean(snap.isOver);
  env.winner = snap.winner ?? -1;
  env.consecutivePasses = snap.consecutivePasses || 0;
  env.turnCount = snap.turnCount || 0;

  const tr = new AtaraxosFeatureTracker();
  tr.publicDiscard.set(snap.tracker.publicDiscard);
  tr.lastReshufflePool.set(snap.tracker.lastReshufflePool);
  tr.drawsSinceReshuffle = [
    snap.tracker.drawsSinceReshuffle[0] || 0,
    snap.tracker.drawsSinceReshuffle[1] || 0,
  ];
  tr.knownDrawnFromRecycled[0].set(snap.tracker.knownDrawnFromRecycled[0]);
  tr.knownDrawnFromRecycled[1].set(snap.tracker.knownDrawnFromRecycled[1]);
  tr.historyEvents = (snap.tracker.historyEvents || []).map((ev) => ({ ...ev }));
  env.tracker = tr;
  return env;
}

self.onmessage = async (event) => {
  const msg = event.data || {};
  const { id, type } = msg;

  try {
    if (type === "init") {
      await engine.init((pct, text) => {
        self.postMessage({ type: "progress", id, pct, text });
      }, msg.actorUrl || null);
      self.postMessage({
        type: "result",
        id,
        result: { device: engine.device, isLoaded: engine.isLoaded },
      });
      return;
    }

    if (type === "initBelief") {
      await engine.initBeliefModels((pct, text) => {
        self.postMessage({ type: "progress", id, pct, text });
      });
      self.postMessage({
        type: "result",
        id,
        result: { beliefLoaded: engine.beliefLoaded },
      });
      return;
    }

    if (type === "predict") {
      const result = await engine.predict({
        cardFeatures: msg.cardFeatures,
        globalFeatures: msg.globalFeatures,
        historyTokens: msg.historyTokens,
        legalMask: msg.legalMask,
      });
      self.postMessage({ type: "result", id, result });
      return;
    }

    if (type === "search") {
      const rootEnv = reconstructFastEnv(msg.envSnapshot);
      const result = await searchEngine.search({
        rootEnv,
        deterministic: msg.deterministic !== false,
      });
      self.postMessage({ type: "result", id, result });
      return;
    }

    if (type === "resetGame") {
      searchEngine.resetRound(msg.preserveSession !== false);
      self.postMessage({ type: "result", id, result: { ok: true } });
      return;
    }

    throw new Error(`Unknown worker message type: ${type}`);
  } catch (err) {
    self.postMessage({
      type: "error",
      id,
      error: err && err.message ? err.message : String(err),
    });
  }
};
