#!/usr/bin/env python3
"""Benchmark NeuralCommander vs RL-Only, TacticalBrain, and/or live Ollama gemma4:31b."""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import os
import random
import sys
from typing import Any, Dict, List

import numpy as np
import torch

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)

from backend.config import load_arena_config, load_timer_config  # noqa: E402
from backend.env import CTFArenaEnv, OBS_DIM  # noqa: E402
from backend.llm_commander import StrategicCommander  # noqa: E402
from backend.rl_agent import MultiHeadActorCritic  # noqa: E402


async def run_series(
    name: str,
    opp_provider: str,
    opp_model: str,
    n_rounds: int,
    seed_base: int,
    ckpt_path: str,
    pol: MultiHeadActorCritic,
    arena_cfg: Any,
    timer_cfg: Any,
) -> None:
    wins = losses = draws = caps_us = caps_opp = kills_us = kills_opp = alive_us = alive_opp = 0
    lat_us: List[int] = []
    lat_opp: List[int] = []

    print(f"\n=== {name} ({n_rounds} rounds, respawn={timer_cfg.bot_respawn_sec:g}s) ===", flush=True)
    for r in range(n_rounds):
        seed = seed_base + r
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        env = CTFArenaEnv(seed=seed, timers=timer_cfg, arena=arena_cfg)
        obs = env.reset_round(reset_match=True)
        us_side = "blue" if r % 2 == 0 else "amber"
        opp_side = "amber" if us_side == "blue" else "blue"

        cmd = StrategicCommander()
        cmd.configure_team(us_side, provider="neural", base_url=ckpt_path)
        if opp_provider == "ollama":
            cmd.configure_team(opp_side, provider="ollama", model=opp_model, base_url="https://ollama.com", timeout_sec=15.0)
        elif opp_provider == "tactical":
            cmd.configure_team(opp_side, provider="tactical")

        active = [us_side] if opp_provider == "none" else ["blue", "amber"]
        last_cmd_tick = {"blue": -100, "amber": -100}
        tick = 0

        async def fire_cmds(teams: List[str]) -> None:
            plans = await asyncio.gather(*(cmd.decide(env.build_tactical_snapshot(t)) for t in teams))
            for t, plan in zip(teams, plans):
                env.apply_directives(t, plan.get("directives", {}))
                last_cmd_tick[t] = tick
                (lat_us if t == us_side else lat_opp).append(int(plan.get("latency_ms", 0)))

        await fire_cmds(active)
        all_ids = env.agent_order
        us_ids = [i for i in all_ids if i.startswith("B" if us_side == "blue" else "A")]
        opp_ids = [i for i in all_ids if i.startswith("B" if opp_side == "blue" else "A")]

        while True:
            obs_t = torch.from_numpy(np.stack([obs[i] for i in all_ids]))
            with torch.no_grad():
                act_t, _, _, _, _ = pol.get_action_and_value(obs_t, deterministic=False)
            actions = {aid: tuple(int(x) for x in act_t[idx].tolist()) for idx, aid in enumerate(all_ids)}
            obs, _, done, info = env.step(actions)
            tick += 1
            if done:
                break
            evs = info.get("events", ())
            urgent = any(
                ev["type"] in ("flag_taken", "flag_dropped", "flag_returned", "flag_captured", "elimination")
                for ev in evs
            )
            due = [
                t
                for t in active
                if (urgent and (tick - last_cmd_tick[t]) >= 28) or (tick - last_cmd_tick[t]) >= 95
            ]
            if due:
                await fire_cmds(due)

        w = info.get("winner", "draw")
        if w == us_side:
            wins += 1
            w_lbl = "neural"
        elif w == opp_side:
            losses += 1
            w_lbl = "opp"
        else:
            draws += 1
            w_lbl = "draw"

        cu, co = int(env.scores[us_side]), int(env.scores[opp_side])
        ku = int(sum(env.agents[i].kills for i in us_ids))
        ko = int(sum(env.agents[i].kills for i in opp_ids))
        au = int(sum(1 for i in us_ids if env.agents[i].alive))
        ao = int(sum(1 for i in opp_ids if env.agents[i].alive))
        caps_us += cu
        caps_opp += co
        kills_us += ku
        kills_opp += ko
        alive_us += au
        alive_opp += ao
        print(
            f"  R{r + 1}: winner={w_lbl:6s} ({tick * env.DT:5.1f}s) | "
            f"Neural({us_side[0].upper()}): {cu} cap, {ku:2d}K, {au}/7 alive | "
            f"Opp({opp_side[0].upper()}): {co} cap, {ko:2d}K, {ao}/7 alive",
            flush=True,
        )

    lu = round(float(np.mean(lat_us)), 1) if lat_us else 0.0
    lo = round(float(np.mean(lat_opp)), 1) if lat_opp else 0.0
    print(
        f"  => Neural {wins}-{losses}-{draws} | caps {caps_us}-{caps_opp} | "
        f"kills {kills_us}-{kills_opp} | alive {alive_us}-{alive_opp} | lat {lu}ms vs {lo}ms",
        flush=True,
    )


async def main_async() -> None:
    ap = argparse.ArgumentParser(description="Evaluate NeuralCommander in 7v7 CTF")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--no-respawn", action="store_true", default=True)
    ap.add_argument("--respawn-sec", type=float, default=None)
    ap.add_argument("--opponents", type=str, default="rl,tactical", help="Comma-separated: rl,tactical,gemma4")
    ap.add_argument("--checkpoint", type=str, default=os.path.join(REPO_DIR, "checkpoints", "neural_commander.pt"))
    ap.add_argument("--bot-checkpoint", type=str, default=os.path.join(REPO_DIR, "checkpoints", "ppo_ctf.pt"))
    args = ap.parse_args()

    arena_cfg = load_arena_config()
    timer_cfg = load_timer_config()
    if args.respawn_sec is not None:
        timer_cfg = dataclasses.replace(timer_cfg, bot_respawn_sec=float(args.respawn_sec))
    elif args.no_respawn:
        timer_cfg = dataclasses.replace(timer_cfg, bot_respawn_sec=9999.0)

    pol = MultiHeadActorCritic(obs_dim=OBS_DIM, hidden=512)
    ckpt = torch.load(args.bot_checkpoint, map_location="cpu", weights_only=False)
    pol.load_state_dict(ckpt["policy"] if isinstance(ckpt, dict) and "policy" in ckpt else ckpt)
    pol.eval()

    opps = [o.strip().lower() for o in args.opponents.split(",") if o.strip()]
    if "rl" in opps:
        await run_series("NeuralCommander vs RL-Only", "none", "", args.rounds, 9400, args.checkpoint, pol, arena_cfg, timer_cfg)
    if "tactical" in opps:
        await run_series("NeuralCommander vs TacticalBrain", "tactical", "", args.rounds, 9500, args.checkpoint, pol, arena_cfg, timer_cfg)
    if "gemma4" in opps:
        await run_series("NeuralCommander vs gemma4:31b", "ollama", "gemma4:31b", args.rounds, 9600, args.checkpoint, pol, arena_cfg, timer_cfg)


if __name__ == "__main__":
    asyncio.run(main_async())
