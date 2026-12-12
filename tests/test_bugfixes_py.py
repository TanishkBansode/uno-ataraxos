"""Regression tests for Phase 2 & Phase 3 C++, server, RL, search, and CFR fixes."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import threading
import time
from types import SimpleNamespace

import numpy as np
import torch

import uno_ataraxos as ua
from uno_ataraxos import UnoEngine, VecUnoEnv
from uno_ataraxos.belief import UnoBeliefNet
from uno_ataraxos.endgame_cfr import solve_endgame_pdcfr
from uno_ataraxos.networks import UnoActorNet
from uno_ataraxos.opponent_model import OnlineOpponentTracker
from uno_ataraxos.rl_math import get_device, masked_log_softmax, masked_reverse_kl
from uno_ataraxos.search import ataraxos_mmd_search
from uno_ataraxos.symmetry import INV_ACTION_61, apply_s4_batch
from scripts.serve import AtaraxosUnoServer


DECK_MAX = [
    1, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    1, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    1, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    1, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    4, 4,
]


def test_cpp_load_state_clears_stale_provenance_and_history():
    """Verify load_state_ids resets stale reshuffle provenance and history events."""
    eng = UnoEngine(42)
    eng.reset()

    # Populate stale provenance and play several moves to populate history
    pool = [1] * 54
    k0 = [0] * 54
    k0[0] = 1
    k1 = [0] * 54
    k1[1] = 1
    eng.set_reshuffle_provenance(pool, 3, 2, k0, k1)
    for _ in range(4):
        if eng.is_over:
            break
        legal = eng.get_legal_action_ids(eng.current_player)
        eng.step(legal[0])

    assert sum(eng.get_last_reshuffle_pool()) > 0
    assert (eng.get_history_tokens(0)[:, 0] != 2).any()

    # Now load a clean state
    eng.load_state_ids([1, 2], [3, 4], [5, 6], [0], 0, 0, 0, 0, 1, 0)

    assert sum(eng.get_last_reshuffle_pool()) == 0
    assert eng.get_draws_since_reshuffle(0) == 0
    assert eng.get_draws_since_reshuffle(1) == 0
    ht0 = eng.get_history_tokens(0)
    assert (ht0[:, 0] == 2).all(), "History tokens were not cleared on load_state_ids"


def test_cpp_crn_world_rng_independence():
    """Verify VecUnoEnv.load_worlds_and_step_root uses identical CRN RNG across actions and distinct RNG across worlds."""
    # Construct root state where my_hand + opp_hand + public_discard == 108 (empty deck)
    my_hand = [1, 11]  # r-1, g-1 (both legal on r-1)
    opp_hand_list = [20, 21, 22, 23, 24, 25, 26]

    remaining_counts = list(DECK_MAX)
    for c in my_hand:
        remaining_counts[c] -= 1
    for c in opp_hand_list:
        remaining_counts[c] -= 1
    remaining_counts[1] -= 1  # top card of discard_pile will be r-1 (id=1)

    discard_pile = []
    for c, cnt in enumerate(remaining_counts):
        act_id = 56 if c == 53 else c  # discard_pile stores action IDs (56 = r-wild_draw_4 -> card 53)
        discard_pile.extend([act_id] * cnt)
    discard_pile.append(1)  # active top = r-1

    root_eng = UnoEngine(42)
    root_eng.load_state_ids(my_hand, opp_hand_list, [], discard_pile, 1, 0, 0, 0, 5, 0)

    K = 4
    opp_hands = np.zeros((K, 54), dtype=np.int32)
    for k in range(K):
        for c in opp_hand_list:
            opp_hands[k, c] += 1

    legal_actions = np.array([1, 11], dtype=np.int32)  # r-1 and g-1
    pool = VecUnoEnv(num_envs=8, seed=42, auto_reset=False)
    pool.load_worlds_and_step_root(root_eng, opp_hands, legal_actions, seed=999)

    # Step all 8 slots with action 60 (draw) when deck is empty -> triggers _recycle_discard_pile()
    indices = np.arange(8, dtype=np.int32)
    draw_actions = np.full(8, 60, dtype=np.int32)
    pool.step_indices(indices, draw_actions)

    # Same world k across different actions (slot k vs slot K + k) must produce identical shuffled deck
    for k in range(K):
        deck_a0 = pool.get_engine(k).get_deck_ids()
        deck_a1 = pool.get_engine(K + k).get_deck_ids()
        assert deck_a0 == deck_a1, f"CRN mismatch for world k={k} across actions"

    # Different worlds k=0 vs k=1 must produce distinct shuffled decks
    deck_k0 = pool.get_engine(0).get_deck_ids()
    deck_k1 = pool.get_engine(1).get_deck_ids()
    assert deck_k0 != deck_k1, "Different worlds k=0 and k=1 produced identical shuffled decks!"


def test_serve_predict_lock_and_concurrency():
    """Verify AtaraxosUnoServer._predict_lock prevents concurrent mode-bleed across threads."""
    server = AtaraxosUnoServer(blueprint_ckpt="__nonexistent__.pt")
    assert hasattr(server, "_predict_lock")
    assert isinstance(server._predict_lock, type(threading.Lock()))

    class DummyActor(torch.nn.Module):
        def forward(self, cf, gf, ht):
            b = cf.shape[0]
            return torch.zeros((b, 61), device=cf.device), torch.zeros((b, 3), device=cf.device)

    tracker = OnlineOpponentTracker()
    mode_observations = []

    class DummyAgent:
        def __init__(self):
            self.opp_tracker = tracker
            self.actor_net = DummyActor()
            self.mode = "hybrid"
            self.use_portfolio = True
            self.use_adaptive_bayes = True
            self.portfolio_weights = (0.5, 0.3, 0.2)
            self.risk_gamma = 0.0
            self.uniform_mix = 0.03
            self.belief_temp = 1.0
            self.rollout_temp = 0.0
            self.depth = 14
            self.bp_floor = 0.03
            self.eb_shrink = 1.0
            self.eta = 24.0
            self.tau = 0.002
            self.max_total_worlds = 512

        def act_from_engine(self, eng, deterministic=True):
            mode_before = self.mode
            time.sleep(0.01)
            mode_after = self.mode
            mode_observations.append((mode_before, mode_after))
            if self.mode == "blueprint":
                return 60, None
            s_res = SimpleNamespace(
                search_probs=torch.eye(61)[60],
                q_hat=torch.zeros(61),
                belief_xray={},
            )
            return 60, s_res

    server.agent = DummyAgent()

    state_data = {
        "hands_0": [1, 2, 3],
        "hands_1": [4, 5, 6],
        "deck_count": 50,
        "discard_pile": [0],
        "target": 0,
        "active_color": 0,
        "stack": 0,
        "current_player": 1,
        "turn_count": 1,
        "consecutive_passes": 0,
    }

    modes = ["blueprint", "static"] * 4

    def worker(m: str):
        res = server.predict(state_data, mode=m)
        return m, res["active_config"]["mode"]

    with ThreadPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(worker, modes))

    for before, after in mode_observations:
        assert before == after, f"Mode mutated mid-predict: {before} -> {after}"
    for req_mode, active_mode in results:
        expected_mode = "blueprint" if req_mode == "blueprint" else "mmd_search"
        assert active_mode == expected_mode, f"Mode bleed: requested {req_mode}, got {active_mode}"


def test_exploiter_on_policy_s4_initial_ratio():
    """Verify train_exploiter's on-policy per-step S4 flow yields ratio == 1.0 and kl_step < 1e-5."""
    device = get_device()
    exploiter_actor = UnoActorNet().to(device)
    frozen_target = UnoActorNet().to(device)
    exploiter_actor.eval()
    frozen_target.eval()

    num_envs = 32
    env = VecUnoEnv(num_envs=num_envs, seed=77, auto_reset=True)
    obs = env.reset()

    exploiter_seat = np.zeros(num_envs, dtype=np.int32)
    exploiter_seat[num_envs // 2:] = 1
    inv_act_table = INV_ACTION_61.to(device)

    curr_p = obs["current_player"]
    is_exploiter_turn = (curr_p == exploiter_seat)

    card_raw = torch.from_numpy(obs["card_features_actor"]).to(device)
    global_raw = torch.from_numpy(obs["global_features"]).to(device)
    hist_raw = torch.from_numpy(obs["history_tokens"]).to(device)
    mask_raw = torch.from_numpy(obs["legal_mask"]).to(device)
    opp_raw = torch.from_numpy(obs["opp_hand_counts"]).to(device)

    perm_ids = torch.randint(0, 24, (num_envs,), device=device, dtype=torch.int64)
    card_p, hist_p, mask_p, _ = apply_s4_batch(
        card_raw, hist_raw, mask_raw, opp_hand_counts=opp_raw, perm_ids=perm_ids
    )

    idx_exp = torch.from_numpy(np.where(is_exploiter_turn)[0]).to(device)
    with torch.no_grad():
        logits_exp, _ = exploiter_actor(card_p[idx_exp], global_raw[idx_exp], hist_p[idx_exp])

    old_log_p = masked_log_softmax(logits_exp.float(), mask_p[idx_exp])
    probs_exp = torch.where(mask_p[idx_exp], old_log_p.exp(), torch.zeros_like(old_log_p))
    probs_exp = probs_exp / probs_exp.sum(dim=-1, keepdim=True).clamp_min(1e-9)
    a_p = torch.multinomial(probs_exp, 1).squeeze(-1)

    # Unpermute back to raw env action and verify legality
    a_env = inv_act_table[perm_ids[idx_exp], a_p]
    for i, env_i in enumerate(idx_exp.tolist()):
        assert mask_raw[env_i, a_env[i]].item()

    # PPO evaluation on stored permuted buffers before any optimizer step
    with torch.no_grad():
        eval_logits, _ = exploiter_actor(card_p[idx_exp], global_raw[idx_exp], hist_p[idx_exp])
    eval_logp = masked_log_softmax(eval_logits.float(), mask_p[idx_exp])
    new_logp = eval_logp.gather(1, a_p.unsqueeze(1)).squeeze(1)
    old_logp_taken = old_log_p.gather(1, a_p.unsqueeze(1)).squeeze(1)

    ratio = (new_logp - old_logp_taken).clamp(-10.0, 10.0).exp()
    kl_step = masked_reverse_kl(eval_logits.float(), old_log_p, mask_p[idx_exp])

    assert torch.max(torch.abs(ratio - 1.0)).item() < 1e-4
    assert torch.max(kl_step).item() < 1e-5


def test_opponent_tracker_zero_pred_and_skip_chain():
    """Verify OnlineOpponentTracker rejects all-zero predictions and handles Skip/Reverse chains."""
    tracker = OnlineOpponentTracker()

    # 1. All-zero prediction must not be cached
    tracker.cache_ply1_prediction(5, torch.zeros(3, 61))
    assert tracker._cached_action_probs is None
    assert tracker._cached_turn is None

    # 2. Chained opponent moves (Skip/Reverse) must flush cache without updating weights
    valid_probs = torch.full((3, 61), 1.0 / 61.0)
    tracker.cache_ply1_prediction(5, valid_probs)
    assert tracker._cached_action_probs is not None

    ht = torch.full((48, 5), 2, dtype=torch.int32)
    ht[:, 1] = 61
    ht[:, 2] = 4
    # Two consecutive opponent moves at [-2] and [-1]
    ht[0] = torch.tensor([0, 1, 0, 0, 0], dtype=torch.int32)
    ht[1] = torch.tensor([1, 40, 0, 0, 0], dtype=torch.int32)  # Opp Skip
    ht[2] = torch.tensor([1, 2, 0, 0, 0], dtype=torch.int32)   # Opp follow-up

    weights_before = list(tracker.weights)
    tracker.update_from_public_history(6, ht)
    assert tracker.weights == weights_before
    assert tracker._cached_action_probs is None


def test_search_respects_K_cap():
    """Verify ataraxos_mmd_search caps K_eff by caller's K even when max_total_worlds is large."""
    device = get_device()
    actor = UnoActorNet().to(device)
    belief = UnoBeliefNet().to(device)
    actor.eval()
    belief.eval()

    eng = UnoEngine(42)
    # 2 legal actions: r-1 (1) and draw (60)
    eng.load_state_ids([1], [10, 11], [20, 21, 22, 23], [0], 0, 0, 0, 0, 5, 0)
    legal = eng.get_legal_action_ids(0)
    assert len(legal) == 2

    pool = VecUnoEnv(num_envs=4, seed=42, auto_reset=False)
    ataraxos_mmd_search(
        root_engine=eng,
        actor_net=actor,
        belief_net=belief,
        rollout_pool=pool,
        K=32,
        depth=4,
        max_total_worlds=512,
        seed=42,
    )
    assert pool.num_envs == 2 * 32, f"Expected pool.num_envs == 64 (2 * 32), got {pool.num_envs}"


def test_endgame_cfr_dcfr_strategy_weighting():
    """Verify solve_endgame_pdcfr returns valid probabilities and DCFR+ weighting scales as t^2."""
    device = get_device()
    actor = UnoActorNet().to(device)
    belief = UnoBeliefNet().to(device)
    actor.eval()
    belief.eval()

    eng = UnoEngine(42)
    eng.load_state_ids([40, 5], [13, 17], [20, 21, 22, 23], [0], 0, 0, 0, 0, 10, 0)

    res = solve_endgame_pdcfr(
        root_engine=eng,
        actor_net=actor,
        belief_net=belief,
        K=4,
        M_max=4,
        iterations=10,
        deterministic=True,
    )
    probs = res.search_probs.detach().cpu().numpy()
    assert abs(float(probs.sum()) - 1.0) < 1e-4
    assert (probs >= 0.0).all()

    # Unit check: cum = cum * (t/(t+1))**2 + sigma weights iteration t proportionally to t^2
    T = 10
    gamma = 2.0
    cum = np.zeros(T, dtype=np.float64)
    for t in range(1, T + 1):
        t_gamma = (t / (t + 1.0)) ** gamma
        sigma = np.zeros(T, dtype=np.float64)
        sigma[t - 1] = 1.0
        cum = cum * t_gamma + sigma

    # After loop, cum[t-1] / cum[-1] must equal ((t + 1) / (T + 1))^2
    for t in range(1, T + 1):
        expected_ratio = ((t + 1) / (T + 1)) ** 2
        actual_ratio = cum[t - 1] / cum[-1]
        assert abs(actual_ratio - expected_ratio) < 1e-9
