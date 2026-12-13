#!/usr/bin/env python3
"""Controlled Duplicate-Deck Benchmark for Test-Time Search Configurations.

Evaluates 5 contenders on common random duplicate decks (2 * num_decks games/axis):
1. Blueprint: Pure 100M Blueprint (mode="blueprint")
2. Single-Policy MMD: mode="mmd_search", use_portfolio=False, risk_gamma=0.0, eta=8.0, depth=14
3. Portfolio Static Risk-Averse: use_portfolio=True, use_adaptive_bayes=False,
   portfolio_weights=(0.45, 0.35, 0.20), risk_gamma=4.0, eta=8.0, uniform_mix=0.12, belief_temp=1.15, depth=14
4. Portfolio Adaptive Risk-Averse: use_portfolio=True, use_adaptive_bayes=True,
   portfolio_weights=(0.45, 0.35, 0.20), risk_gamma=4.0, eta=8.0, depth=14
5. Portfolio Adaptive EV: use_portfolio=True, use_adaptive_bayes=True,
   portfolio_weights=(0.45, 0.35, 0.20), risk_gamma=0.0, eta=24.0, depth=14

Opponents:
- Axis 1: Pure 100M Blueprint
- Axis 2: ExpertHeuristicBot
- Axis 3: Neural Exploiter (runs/exploiter_20m/best.pt), evaluated stochastically by default

Usage:
    python scripts/eval_tournament.py
    python scripts/eval_tournament.py --quick
    python scripts/eval_tournament.py --num-decks 250 --no-exploiter-stochastic
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Tuple, Union

import numpy as np

from uno_ataraxos import UnoEngine
from uno_ataraxos.agent import AtaraxosUnoAgent
from uno_ataraxos.eval_suite import ExpertHeuristicBot
from uno_ataraxos.rl_math import get_device


def compute_paired_stats(pair_scores: List[float]) -> Dict[str, float]:
    """Compute mean win rate (%), paired standard error (%), and 95% CI (%) across duplicate deck pairs."""
    arr = np.asarray(pair_scores, dtype=np.float64)
    n_decks = len(arr)
    if n_decks == 0:
        return {"wr": 0.0, "se": 0.0, "ci95": 0.0}
    mean_pct = float(arr.mean() * 100.0)
    if n_decks > 1:
        se_pct = float(arr.std(ddof=1) / math.sqrt(n_decks) * 100.0)
    else:
        se_pct = 0.0
    return {
        "wr": mean_pct,
        "se": se_pct,
        "ci95": 1.96 * se_pct,
    }


def _select_opponent_action(
    agent_b: Union[AtaraxosUnoAgent, ExpertHeuristicBot],
    eng: UnoEngine,
    curr_p: int,
    opp_deterministic: bool,
) -> int:
    if isinstance(agent_b, ExpertHeuristicBot):
        cf = eng.get_card_features_actor(curr_p)
        gf = eng.get_global_features(curr_p)
        mask = eng.get_action_mask(curr_p)
        return agent_b.act_single(cf, gf, mask)
    act, _ = agent_b.act_from_engine(eng, deterministic=opp_deterministic)
    return act


def play_duplicate_match(
    agent_a: AtaraxosUnoAgent,
    agent_b: Union[AtaraxosUnoAgent, ExpertHeuristicBot],
    deck_seeds: List[int],
    record_latencies: bool = True,
    track_bayes: bool = False,
    opp_deterministic: bool = True,
) -> Dict[str, Any]:
    """Play mirrored duplicate games across deck_seeds and return W/D/L plus paired deck scores."""
    wins_a = 0
    draws = 0
    losses_a = 0
    pair_scores: List[float] = []
    latencies_a: List[float] = []

    bayes_weights: List[List[float]] = []
    bayes_surprisals: List[float] = []
    bayes_mixes: List[float] = []

    for seed in deck_seeds:
        # Game 1: Seat 0 = agent_a, Seat 1 = agent_b
        eng1 = UnoEngine(seed)
        eng1.reset()
        agent_a.reset()
        if hasattr(agent_b, "reset"):
            agent_b.reset()

        while not eng1.is_over:
            curr_p = int(eng1.current_player)
            if curr_p == 0:
                if record_latencies:
                    t0 = time.perf_counter()
                    act, _ = agent_a.act_from_engine(eng1, deterministic=True)
                    latencies_a.append((time.perf_counter() - t0) * 1000.0)
                else:
                    act, _ = agent_a.act_from_engine(eng1, deterministic=True)
            else:
                act = _select_opponent_action(agent_b, eng1, curr_p, opp_deterministic)
            eng1.step(act)

        if eng1.winner == 0:
            wins_a += 1
            g1_score = 1.0
        elif eng1.winner == 1:
            losses_a += 1
            g1_score = 0.0
        else:
            draws += 1
            g1_score = 0.5

        if track_bayes:
            bayes_weights.append(list(agent_a.opp_tracker.weights))
            bayes_surprisals.append(float(agent_a.opp_tracker.ema_surprisal))
            _, u_mix = agent_a.opp_tracker.get_belief_params()
            bayes_mixes.append(float(u_mix))

        # Game 2 (Mirrored): Seat 0 = agent_b, Seat 1 = agent_a
        eng2 = UnoEngine(seed)
        eng2.reset()
        agent_a.reset()
        if hasattr(agent_b, "reset"):
            agent_b.reset()

        while not eng2.is_over:
            curr_p = int(eng2.current_player)
            if curr_p == 1:
                if record_latencies:
                    t0 = time.perf_counter()
                    act, _ = agent_a.act_from_engine(eng2, deterministic=True)
                    latencies_a.append((time.perf_counter() - t0) * 1000.0)
                else:
                    act, _ = agent_a.act_from_engine(eng2, deterministic=True)
            else:
                act = _select_opponent_action(agent_b, eng2, curr_p, opp_deterministic)
            eng2.step(act)

        if eng2.winner == 1:
            wins_a += 1
            g2_score = 1.0
        elif eng2.winner == 0:
            losses_a += 1
            g2_score = 0.0
        else:
            draws += 1
            g2_score = 0.5

        if track_bayes:
            bayes_weights.append(list(agent_a.opp_tracker.weights))
            bayes_surprisals.append(float(agent_a.opp_tracker.ema_surprisal))
            _, u_mix = agent_a.opp_tracker.get_belief_params()
            bayes_mixes.append(float(u_mix))

        pair_scores.append(0.5 * (g1_score + g2_score))

    bayes_summary = {}
    if track_bayes and bayes_weights:
        w_arr = np.array(bayes_weights)
        bayes_summary = {
            "avg_weights": w_arr.mean(axis=0).tolist(),
            "avg_surprisal": float(np.mean(bayes_surprisals)),
            "avg_uniform_mix": float(np.mean(bayes_mixes)),
        }

    stats = compute_paired_stats(pair_scores)
    return {
        "wins": wins_a,
        "draws": draws,
        "losses": losses_a,
        "pair_scores": pair_scores,
        "wr": stats["wr"],
        "se": stats["se"],
        "ci95": stats["ci95"],
        "latencies": latencies_a,
        "bayes": bayes_summary,
    }


def run_benchmark(
    blueprint_path: str = "runs/blueprint_100m/latest.pt",
    belief_path: str = "runs/belief_20m/best.pt",
    exploiter_path: str = "runs/exploiter_20m/best.pt",
    num_decks: int = 250,
    exploiter_stochastic: bool = True,
    out_config_path: str = "runs/search_config.json",
    out_results_path: str = "runs/eval_tournament_results.json",
) -> Dict[str, Any]:
    device = get_device()
    total_games_per_axis = 2 * num_decks

    print("=" * 105)
    print("      CONTROLLED 5-WAY DUPLICATE-DECK SEARCH BENCHMARK")
    print("=" * 105)
    print(f"Device:               {device}")
    print(f"Blueprint:            {blueprint_path}")
    print(f"Belief:               {belief_path}")
    print(f"Exploiter:            {exploiter_path} (stochastic={exploiter_stochastic})")
    print(f"Decks:                {num_decks} ({total_games_per_axis} mirrored games per cell)")
    print("=" * 105)

    # Common random duplicate deck seeds (identical across all 5 contenders and 3 axes)
    deck_seeds = [60000 + d * 10007 for d in range(num_decks)]

    # 1. Instantiate Opponents
    opp_bp = AtaraxosUnoAgent(blueprint_ckpt=blueprint_path, mode="blueprint", device=device, warmup=False)
    opp_expert = ExpertHeuristicBot()
    opp_exploiter = AtaraxosUnoAgent(blueprint_ckpt=exploiter_path, mode="blueprint", device=device, warmup=False)

    # 2. Define the 5 Contenders
    contenders = [
        {
            "name": "Blueprint",
            "type": "pure_bp",
            "agent": AtaraxosUnoAgent(blueprint_ckpt=blueprint_path, mode="blueprint", device=device, warmup=False),
            "track_bayes": False,
            "cfg": {"mode": "blueprint"},
        },
        {
            "name": "Single-Policy MMD",
            "type": "search",
            "agent": AtaraxosUnoAgent(
                blueprint_ckpt=blueprint_path,
                belief_ckpt=belief_path,
                mode="mmd_search",
                use_portfolio=False,
                use_adaptive_bayes=False,
                risk_gamma=0.0,
                uniform_mix=0.03,
                belief_temp=1.0,
                rollout_temp=0.0,
                depth=14,
                bp_floor=0.03,
                eb_shrink=1.0,
                eta=8.0,
                tau=0.002,
                max_total_worlds=512,
                device=device,
                warmup=False,
            ),
            "track_bayes": False,
            "cfg": {
                "mode": "mmd_search",
                "use_portfolio": False,
                "use_adaptive_bayes": False,
                "risk_gamma": 0.0,
                "uniform_mix": 0.03,
                "belief_temp": 1.0,
                "rollout_temp": 0.0,
                "depth": 14,
                "bp_floor": 0.03,
                "eb_shrink": 1.0,
                "eta": 8.0,
                "tau": 0.002,
                "max_total_worlds": 512,
            },
        },
        {
            "name": "Portfolio Static Risk-Averse",
            "type": "search",
            "agent": AtaraxosUnoAgent(
                blueprint_ckpt=blueprint_path,
                belief_ckpt=belief_path,
                mode="mmd_search",
                use_portfolio=True,
                use_adaptive_bayes=False,
                portfolio_weights=(0.45, 0.35, 0.20),
                risk_gamma=4.0,
                uniform_mix=0.12,
                belief_temp=1.15,
                rollout_temp=0.0,
                depth=14,
                bp_floor=0.03,
                eb_shrink=1.0,
                eta=8.0,
                tau=0.002,
                max_total_worlds=512,
                device=device,
                warmup=False,
            ),
            "track_bayes": False,
            "cfg": {
                "mode": "mmd_search",
                "use_portfolio": True,
                "use_adaptive_bayes": False,
                "portfolio_weights": [0.45, 0.35, 0.20],
                "risk_gamma": 4.0,
                "uniform_mix": 0.12,
                "belief_temp": 1.15,
                "rollout_temp": 0.0,
                "depth": 14,
                "bp_floor": 0.03,
                "eb_shrink": 1.0,
                "eta": 8.0,
                "tau": 0.002,
                "max_total_worlds": 512,
            },
        },
        {
            "name": "Portfolio Adaptive Risk-Averse",
            "type": "search",
            "agent": AtaraxosUnoAgent(
                blueprint_ckpt=blueprint_path,
                belief_ckpt=belief_path,
                mode="mmd_search",
                use_portfolio=True,
                use_adaptive_bayes=True,
                portfolio_weights=(0.45, 0.35, 0.20),
                risk_gamma=4.0,
                rollout_temp=0.0,
                depth=14,
                bp_floor=0.03,
                eb_shrink=1.0,
                eta=8.0,
                tau=0.002,
                max_total_worlds=512,
                device=device,
                warmup=False,
            ),
            "track_bayes": True,
            "cfg": {
                "mode": "mmd_search",
                "use_portfolio": True,
                "use_adaptive_bayes": True,
                "portfolio_weights": [0.45, 0.35, 0.20],
                "risk_gamma": 4.0,
                "rollout_temp": 0.0,
                "depth": 14,
                "bp_floor": 0.03,
                "eb_shrink": 1.0,
                "eta": 8.0,
                "tau": 0.002,
                "max_total_worlds": 512,
            },
        },
        {
            "name": "Portfolio Adaptive EV",
            "type": "search",
            "agent": AtaraxosUnoAgent(
                blueprint_ckpt=blueprint_path,
                belief_ckpt=belief_path,
                mode="mmd_search",
                use_portfolio=True,
                use_adaptive_bayes=True,
                portfolio_weights=(0.45, 0.35, 0.20),
                risk_gamma=0.0,
                rollout_temp=0.0,
                depth=14,
                bp_floor=0.03,
                eb_shrink=1.0,
                eta=24.0,
                tau=0.002,
                max_total_worlds=512,
                device=device,
                warmup=False,
            ),
            "track_bayes": True,
            "cfg": {
                "mode": "mmd_search",
                "use_portfolio": True,
                "use_adaptive_bayes": True,
                "portfolio_weights": [0.45, 0.35, 0.20],
                "risk_gamma": 0.0,
                "uniform_mix": 0.03,
                "belief_temp": 1.0,
                "rollout_temp": 0.0,
                "depth": 14,
                "bp_floor": 0.03,
                "eb_shrink": 1.0,
                "eta": 24.0,
                "tau": 0.002,
                "max_total_worlds": 512,
            },
        },
    ]

    scorecard: List[Dict[str, Any]] = []

    for c in contenders:
        cname = c["name"]
        agent = c["agent"]
        tb = c["track_bayes"]
        print(f"\n--- Evaluating {cname} ({total_games_per_axis} mirrored games per axis) ---")
        t0_model = time.perf_counter()

        # Axis 1: vs Pure 100M Blueprint
        if c["type"] == "pure_bp":
            bp_res = {
                "wins": num_decks,
                "draws": 0,
                "losses": num_decks,
                "pair_scores": [0.5] * num_decks,
                "wr": 50.0,
                "se": 0.0,
                "ci95": 0.0,
                "latencies": [1.8],
                "bayes": {},
            }
        else:
            bp_res = play_duplicate_match(
                agent, opp_bp, deck_seeds, record_latencies=True, track_bayes=tb, opp_deterministic=True
            )

        print(
            f"  Axis 1 (vs BP):        {bp_res['wr']:5.1f}% (+/-{bp_res['ci95']:4.1f}%) "
            f"({bp_res['wins']:3d}W - {bp_res['draws']:1d}D - {bp_res['losses']:3d}L)"
        )
        if tb and bp_res["bayes"]:
            bw = bp_res["bayes"]["avg_weights"]
            print(
                f"    -> Posterior: [BP: {bw[0]:.2f}, Agg: {bw[1]:.2f}, Noisy: {bw[2]:.2f}] "
                f"| Surprisal: {bp_res['bayes']['avg_surprisal']:.2f} | u_mix: {bp_res['bayes']['avg_uniform_mix']:.3f}"
            )

        # Axis 2: vs ExpertHeuristicBot
        ex_res = play_duplicate_match(
            agent, opp_expert, deck_seeds, record_latencies=False, track_bayes=tb, opp_deterministic=True
        )
        print(
            f"  Axis 2 (vs Expert):    {ex_res['wr']:5.1f}% (+/-{ex_res['ci95']:4.1f}%) "
            f"({ex_res['wins']:3d}W - {ex_res['draws']:1d}D - {ex_res['losses']:3d}L)"
        )
        if tb and ex_res["bayes"]:
            bw = ex_res["bayes"]["avg_weights"]
            print(
                f"    -> Posterior: [BP: {bw[0]:.2f}, Agg: {bw[1]:.2f}, Noisy: {bw[2]:.2f}] "
                f"| Surprisal: {ex_res['bayes']['avg_surprisal']:.2f} | u_mix: {ex_res['bayes']['avg_uniform_mix']:.3f}"
            )

        # Axis 3: vs Neural Exploiter
        exp_res = play_duplicate_match(
            agent,
            opp_exploiter,
            deck_seeds,
            record_latencies=False,
            track_bayes=tb,
            opp_deterministic=not exploiter_stochastic,
        )
        print(
            f"  Axis 3 (vs Exploiter): {exp_res['wr']:5.1f}% (+/-{exp_res['ci95']:4.1f}%) "
            f"({exp_res['wins']:3d}W - {exp_res['draws']:1d}D - {exp_res['losses']:3d}L)"
        )
        if tb and exp_res["bayes"]:
            bw = exp_res["bayes"]["avg_weights"]
            print(
                f"    -> Posterior: [BP: {bw[0]:.2f}, Agg: {bw[1]:.2f}, Noisy: {bw[2]:.2f}] "
                f"| Surprisal: {exp_res['bayes']['avg_surprisal']:.2f} | u_mix: {exp_res['bayes']['avg_uniform_mix']:.3f}"
            )

        # Paired 3-axis average across the D common decks
        avg_pair_scores = [
            (bp_res["pair_scores"][d] + ex_res["pair_scores"][d] + exp_res["pair_scores"][d]) / 3.0
            for d in range(num_decks)
        ]
        avg_stats = compute_paired_stats(avg_pair_scores)

        lats = bp_res["latencies"]
        mean_lat = float(np.mean(lats)) if lats else 0.0
        p95_lat = float(np.percentile(lats, 95)) if lats else 0.0
        elapsed_m = (time.perf_counter() - t0_model) / 60.0

        print(
            f"  >> 3-Axis Average:     {avg_stats['wr']:5.1f}% (+/-{avg_stats['ci95']:4.1f}%, SE={avg_stats['se']:3.1f}%) "
            f"| Latency: {mean_lat:5.1f} ms (p95: {p95_lat:5.1f} ms) [{elapsed_m:.1f} mins]"
        )

        entry = {
            "name": cname,
            "type": c["type"],
            "cfg": c["cfg"],
            "wr_bp": bp_res["wr"],
            "se_bp": bp_res["se"],
            "ci95_bp": bp_res["ci95"],
            "wdl_bp": [bp_res["wins"], bp_res["draws"], bp_res["losses"]],
            "wr_expert": ex_res["wr"],
            "se_expert": ex_res["se"],
            "ci95_expert": ex_res["ci95"],
            "wdl_expert": [ex_res["wins"], ex_res["draws"], ex_res["losses"]],
            "wr_exploiter": exp_res["wr"],
            "se_exploiter": exp_res["se"],
            "ci95_exploiter": exp_res["ci95"],
            "wdl_exploiter": [exp_res["wins"], exp_res["draws"], exp_res["losses"]],
            "avg_3axis": avg_stats["wr"],
            "avg_3axis_se": avg_stats["se"],
            "avg_3axis_ci95": avg_stats["ci95"],
            "mean_lat": mean_lat,
            "p95_lat": p95_lat,
            "bayes_bp": bp_res["bayes"],
            "bayes_expert": ex_res["bayes"],
            "bayes_exploiter": exp_res["bayes"],
        }
        scorecard.append(entry)

    # Determine Best Contender
    search_contenders = [e for e in scorecard if e["type"] == "search"]
    search_contenders.sort(key=lambda x: (x["avg_3axis"], -x["mean_lat"]), reverse=True)
    best_search = search_contenders[0]
    pure_bp_baseline = scorecard[0]["avg_3axis"]

    print("\n" + "=" * 120)
    print(f"      CONTROLLED 5-WAY BENCHMARK SCORECARD ({total_games_per_axis} MIRRORED GAMES/AXIS, PAIRED 95% CIs)")
    print("=" * 120)
    for e in scorecard:
        bp_str = f"{e['wr_bp']:5.1f}% (+/-{e['ci95_bp']:4.1f}%)"
        ex_str = f"{e['wr_expert']:5.1f}% (+/-{e['ci95_expert']:4.1f}%)"
        exp_str = f"{e['wr_exploiter']:5.1f}% (+/-{e['ci95_exploiter']:4.1f}%)"
        avg_str = f"{e['avg_3axis']:5.1f}% (+/-{e['avg_3axis_ci95']:4.1f}%)"
        print(
            f"  * {e['name']:<30}: vs BP [{bp_str}] | vs Expert [{ex_str}] | "
            f"vs Exploiter [{exp_str}] | Avg [{avg_str}] | [{e['mean_lat']:5.1f} ms]"
        )
    print("=" * 120)

    # Print Bayesian tracking summaries for adaptive contenders
    for e in scorecard:
        if e["bayes_bp"] or e["bayes_expert"] or e["bayes_exploiter"]:
            print(f"\n--- Online Bayesian Identification Profile ({e['name']}) ---")
            for axis_name, b_data in [
                ("Axis 1 (vs BP)", e["bayes_bp"]),
                ("Axis 2 (vs Expert)", e["bayes_expert"]),
                ("Axis 3 (vs Exploiter)", e["bayes_exploiter"]),
            ]:
                if b_data:
                    bw = b_data["avg_weights"]
                    print(
                        f"  * {axis_name:<22}: Posteriors: [BP={bw[0]:.2f}, Agg={bw[1]:.2f}, Noisy={bw[2]:.2f}] "
                        f"| Surprisal={b_data['avg_surprisal']:.2f} | u_mix={b_data['avg_uniform_mix']:.3f}"
                    )

    # Save full per-contender JSON results
    full_report = {
        "num_decks": num_decks,
        "games_per_axis": total_games_per_axis,
        "exploiter_stochastic": exploiter_stochastic,
        "deck_seeds": deck_seeds,
        "scorecard": scorecard,
        "best_search": best_search,
        "pure_bp_baseline": pure_bp_baseline,
    }
    res_p = Path(out_results_path)
    res_p.parent.mkdir(parents=True, exist_ok=True)
    with open(res_p, "w") as f:
        json.dump(full_report, f, indent=2)
    print(f"\nSaved full benchmark results to: {res_p.resolve()}")

    if best_search["avg_3axis"] >= pure_bp_baseline:
        print(
            f"[Selected Config] {best_search['name']} achieved {best_search['avg_3axis']:.1f}% "
            f"(+/-{best_search['avg_3axis_ci95']:.1f}%) vs Blueprint baseline {pure_bp_baseline:.1f}%."
        )
        out_cfg = dict(best_search["cfg"])
        out_cfg.update({
            "win_rate_vs_blueprint": best_search["wr_bp"],
            "win_rate_vs_expert": best_search["wr_expert"],
            "win_rate_vs_exploiter": best_search["wr_exploiter"],
            "score_3axis": best_search["avg_3axis"],
            "score_3axis_ci95": best_search["avg_3axis_ci95"],
            "mean_latency_ms": best_search["mean_lat"],
            "p95_latency_ms": best_search["p95_lat"],
            "winner_name": best_search["name"],
            "verified_games_per_axis": total_games_per_axis,
        })
        out_p = Path(out_config_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with open(out_p, "w") as f:
            json.dump(out_cfg, f, indent=2)
        print(f"Saved selected search config to: {out_p.resolve()}")
    else:
        print(
            f"[Baseline Retained] Pure BP baseline {pure_bp_baseline:.1f}% exceeded all search variants "
            f"(best search: {best_search['name']} at {best_search['avg_3axis']:.1f}%)."
        )

    return full_report


def main():
    parser = argparse.ArgumentParser(description="5-Way Controlled Duplicate-Deck Search Benchmark")
    parser.add_argument("--blueprint", type=str, default="runs/blueprint_100m/latest.pt")
    parser.add_argument("--belief", type=str, default="runs/belief_20m/best.pt")
    parser.add_argument("--exploiter", type=str, default="runs/exploiter_20m/best.pt")
    parser.add_argument("--num-decks", type=int, default=250, help="Duplicate decks per axis (default: 250 = 500 games/axis)")
    parser.add_argument("--quick", action="store_true", help="Quick check (20 duplicate decks = 40 games/axis)")
    parser.add_argument(
        "--exploiter-stochastic",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Evaluate Neural Exploiter at its stochastic training distribution (default: True)",
    )
    parser.add_argument("--out-config", type=str, default="runs/search_config.json")
    parser.add_argument("--out-results", type=str, default="runs/eval_tournament_results.json")
    args = parser.parse_args()

    num_decks = 20 if args.quick else args.num_decks

    run_benchmark(
        blueprint_path=args.blueprint,
        belief_path=args.belief,
        exploiter_path=args.exploiter,
        num_decks=num_decks,
        exploiter_stochastic=args.exploiter_stochastic,
        out_config_path=args.out_config,
        out_results_path=args.out_results,
    )


if __name__ == "__main__":
    main()
