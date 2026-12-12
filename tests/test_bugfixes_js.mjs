// Regression tests for Phase 1 browser JS bugfixes
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { AtaraxosFeatureTracker } from "../web/js/ataraxos-features.js";
import { FastUnoEnv, FastVecUnoEnv } from "../web/js/fast-rollout.js";
import { UnoGameEngine } from "../web/js/game-engine.js";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const repoRoot = path.resolve(__dirname, "..");

console.log("\n=== [JS BUGFIX REGRESSION SUITE] Running Phase 1 checks ===");

// 1. Worker deckCount regression
{
  const engine = new UnoGameEngine();
  engine.startNewGame();
  const snap = engine.toSearchSnapshot("bot");

  assert.equal(snap.deckCount, engine.deck.length, "snap.deckCount must equal engine.deck.length");
  assert.ok(snap.deckCount > 0, `Expected snap.deckCount > 0, got ${snap.deckCount}`);

  // Reconstruct FastUnoEnv identically to web/js/search-worker.js
  const env = new FastUnoEnv(42);
  const rootP = snap.currentPlayer;
  const oppP = 1 - rootP;
  env.hands[rootP] = Array.from(snap.myHandIds || []);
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

  const gf = env.getGlobalFeatures(1);
  const mask = env.getLegalMask(1);
  assert.ok(gf[2] > 0.5, `Expected deck ratio global feature > 0.5, got ${gf[2]}`);
  assert.equal(mask[60], 1.0, "Expected draw action (60) to be legal");
  console.log("✓ 1. Worker deckCount & reconstruction regression passed");
}

// 2. Mid-draw reshuffle provenance regression (FastUnoEnv & UnoGameEngine)
{
  // 2a. FastUnoEnv
  const env = new FastUnoEnv(7);
  env.hands = [[10, 11], [12, 13]];
  env.deck = [1, 2];
  env.discardPile = [3, 4, 5, 6, 7, 0];
  env.target = 0;
  env.activeColor = 0;
  env.stack = 4;
  env.currentPlayer = 1;
  env.tracker.reset(0);

  env.step(60); // Draws 2 pre-reshuffle cards, triggers reshuffle, draws 2 post-reshuffle cards

  assert.equal(env.tracker.drawsSinceReshuffle[1], 2, "FastUnoEnv drawsSinceReshuffle must be 2 after mid-+4 reshuffle");
  const fastRecycledSum = env.tracker.knownDrawnFromRecycled[1].reduce((a, b) => a + b, 0);
  assert.equal(fastRecycledSum, 2, "FastUnoEnv knownDrawnFromRecycled sum must be 2");

  // 2b. UnoGameEngine
  const engine = new UnoGameEngine();
  engine.startNewGame();
  const topCard = { color: "RED", type: "ZERO" };
  engine.hands = {
    human: { h0: { color: "GREEN", type: "ZERO" }, h1: { color: "GREEN", type: "ONE" } },
    bot: { b0: { color: "BLUE", type: "ZERO" }, b1: { color: "BLUE", type: "ONE" } },
  };
  engine.deck = [
    { color: "RED", type: "ONE" },
    { color: "RED", type: "TWO" },
  ];
  engine.discardPile = [
    { color: "RED", type: "THREE" },
    { color: "RED", type: "FOUR" },
    { color: "RED", type: "FIVE" },
    { color: "RED", type: "SIX" },
    { color: "RED", type: "SEVEN" },
    topCard,
  ];
  engine.currentCard = topCard;
  engine.stack = 4;
  engine.currentMove = "bot";
  engine.tracker.reset(engine.cardToId(topCard));

  engine.drawCard("bot");

  assert.equal(engine.tracker.drawsSinceReshuffle[1], 2, "UnoGameEngine drawsSinceReshuffle must be 2 after mid-+4 reshuffle");
  const engineRecycledSum = engine.tracker.knownDrawnFromRecycled[1].reduce((a, b) => a + b, 0);
  assert.equal(engineRecycledSum, 2, "UnoGameEngine knownDrawnFromRecycled sum must be 2");
  console.log("✓ 2. Mid-draw reshuffle provenance regression passed (FastUnoEnv + UnoGameEngine)");
}

// 3. 54-card reshuffle regression
{
  const tracker = new AtaraxosFeatureTracker();
  tracker.reset(0);
  const arrayOf54CardIds = Array.from({ length: 54 }, (_, i) => i);
  tracker.recordReshuffleFromCards(0, arrayOf54CardIds);

  const poolSum = tracker.lastReshufflePool.reduce((a, b) => a + b, 0);
  assert.equal(poolSum, 54, `Expected sum of lastReshufflePool === 54, got ${poolSum}`);
  for (let c = 0; c < 54; c++) {
    assert.ok(tracker.lastReshufflePool[c] <= 1, `Expected count <= 1 at card ${c}, got ${tracker.lastReshufflePool[c]}`);
  }
  console.log("✓ 3. 54-card reshuffle regression passed");
}

// 4. CRN RNG regression (FastVecUnoEnv.loadWorldsAndStepRoot)
{
  const pool = new FastVecUnoEnv(12);
  const rootEnv = new FastUnoEnv(42);
  rootEnv.hands = [[10, 11, 12, 13, 14, 15, 16], [0, 1, 2]];
  rootEnv.discardPile = [0];
  rootEnv.target = 0;
  rootEnv.activeColor = 0;
  rootEnv.stack = 0;
  rootEnv.currentPlayer = 1;
  rootEnv.tracker.reset(0);

  const legalActions = [0, 1, 60];
  const sampledOppHands = Array.from({ length: 4 }, () => {
    const h = new Uint8Array(54);
    for (let c = 10; c < 17; c++) h[c] = 1;
    return h;
  });

  pool.loadWorldsAndStepRoot(rootEnv, sampledOppHands, legalActions, 777);

  // Same world k=0 across actions aIdx=0 (slot 0) and aIdx=1 (slot 4)
  const rngSlot0 = pool.envs[0].rng();
  const rngSlot4 = pool.envs[4].rng();
  assert.equal(rngSlot0, rngSlot4, "Expected identical CRN RNG across actions for world k=0");

  // Different worlds k=0 (slot 0) vs k=1 (slot 1)
  const rngSlot1 = pool.envs[1].rng();
  assert.notEqual(rngSlot0, rngSlot1, "Expected distinct RNG across different worlds k=0 and k=1");
  console.log("✓ 4. CRN RNG regression passed");
}

// 5. Static hygiene & .dispose() audit
{
  const statePath = path.join(repoRoot, "web", "js", "state.js");
  assert.equal(fs.existsSync(statePath), false, "Dead legacy file web/js/state.js must not exist");

  const webJsDir = path.join(repoRoot, "web", "js");
  for (const fname of fs.readdirSync(webJsDir)) {
    if (fname.endsWith(".js") || fname.endsWith(".mjs")) {
      const content = fs.readFileSync(path.join(webJsDir, fname), "utf-8");
      assert.equal(content.includes("LayaModelClient"), false, `Legacy alias LayaModelClient found in ${fname}`);
      assert.equal(content.includes("InBrowserLayaEngine"), false, `Legacy alias InBrowserLayaEngine found in ${fname}`);
    }
  }

  const onnxEngineContent = fs.readFileSync(path.join(webJsDir, "onnx-engine.js"), "utf-8");
  const riskSearchContent = fs.readFileSync(path.join(webJsDir, "risk-averse-search.js"), "utf-8");
  assert.ok(onnxEngineContent.includes(".dispose("), "web/js/onnx-engine.js must call .dispose()");
  assert.ok(riskSearchContent.includes(".dispose("), "web/js/risk-averse-search.js must call .dispose()");
  console.log("✓ 5. Static hygiene & .dispose() audit passed");
}

console.log(">>> ALL JS BUGFIX REGRESSION TESTS PASSED! <<<\n");
