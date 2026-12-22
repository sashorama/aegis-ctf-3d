#!/usr/bin/env python3
"""
Stage-2 Self-Play RL Fine-Tuning for the 5.5M AegisCommanderNet.

Starts from the gemma4:31b-distilled checkpoint (checkpoints/neural_commander.pt)
and runs clipped PPO + KL-anchor to the distilled prior directly on the System-2
Commander's macro decisions (~every 1-3.8s), using our trained 2x512 System-1 bots.

Designed to run fast on a local laptop (auto-uses CUDA / Apple MPS / multi-core CPU).

Example:
    python scripts/train_commander_rl.py --iters 20 --rounds-per-iter 12 --no-respawn
"""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import dataclasses
import math
import multiprocessing as mp
import os
import random
import shutil
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)

from backend.config import load_arena_config, load_timer_config  # noqa: E402
from backend.env import CTFArenaEnv, OBS_DIM  # noqa: E402
from backend.llm_commander import StrategicCommander  # noqa: E402
from backend.neural_commander import (  # noqa: E402
    AegisCommanderNet,
    ROLES,
    encode_snapshot,
    zone_residual_to_waypoint,
)
from backend.rl_agent import MultiHeadActorCritic  # noqa: E402


def pick_device(requested: str) -> torch.device:
    req = requested.lower().strip()
    if req == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(req)


class MacroCritic(nn.Module):
    """Lightweight value head on the Commander's global encoded token (not saved into policy ckpt)."""

    def __init__(self, d_model: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )

    def forward(self, global_feat: torch.Tensor) -> torch.Tensor:
        return self.net(global_feat).squeeze(-1)


def load_bot_policy(path: str) -> MultiHeadActorCritic:
    pol = MultiHeadActorCritic(obs_dim=OBS_DIM, hidden=512)
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    state = ckpt["policy"] if isinstance(ckpt, dict) and "policy" in ckpt else ckpt
    pol.load_state_dict(state)
    pol.eval()
    return pol


def load_commander_net(path: str) -> AegisCommanderNet:
    net = AegisCommanderNet()
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    net.load_state_dict(state)
    return net


@torch.no_grad()
def sample_commander_action(
    model: AegisCommanderNet,
    critic: MacroCritic,
    snapshot: Dict[str, Any],
    temperature: float = 0.85,
    deterministic: bool = False,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Any]]:
    """Run one autoregressive Commander decision on CPU and record transition tensors."""
    toks_np, ally_ids, meta = encode_snapshot(snapshot, z_flip=False)
    toks_t = torch.from_numpy(toks_np).unsqueeze(0)  # (1, T, 24)
    k = len(ally_ids)

    out = model.decode_autoregressive(
        toks_t, n_allies=k, deterministic=deterministic, temperature=temperature
    )
    roles_t = torch.tensor([out["roles"]], dtype=torch.long)
    zones_t = torch.tensor([out["zones"]], dtype=torch.long)
    res_t = torch.tensor([out["residuals"]], dtype=torch.float32)
    aggr_t = torch.tensor([out["aggrs"]], dtype=torch.float32)
    order_t = torch.arange(k, dtype=torch.long).unsqueeze(0)

    tf = model.forward_teacher_forced(toks_t, order_t, roles_t, zones_t, res_t, aggr_t)
    alive_mask = (toks_t[:, 1 : 1 + k, 7] > 0.5).float()  # (1, K)
    r_dist = Categorical(logits=tf["role_logits"])
    z_dist = Categorical(logits=tf["zone_logits"])
    lp = ((r_dist.log_prob(roles_t) + z_dist.log_prob(zones_t)) * alive_mask).sum().item()
    val = float(critic(tf["global_feat"]).item())

    half_w, half_d, sign = meta["half_w"], meta["half_d"], meta["sign"]
    directives: Dict[str, Dict[str, Any]] = {}
    for idx, aid in enumerate(ally_ids):
        role = ROLES[out["roles"][idx]]
        rx, rz = out["residuals"][idx]
        wp = zone_residual_to_waypoint(out["zones"][idx], rx, rz, half_w, half_d, sign)
        directives[aid] = {
            "role": role,
            "waypoint": wp,
            "aggression": round(float(out["aggrs"][idx]), 2),
            "thought": f"RL {role.title()}",
        }

    transition = {
        "tokens": toks_np,
        "roles": np.array(out["roles"], dtype=np.int64),
        "zones": np.array(out["zones"], dtype=np.int64),
        "res": np.array(out["residuals"], dtype=np.float32),
        "aggrs": np.array(out["aggrs"], dtype=np.float32),
        "logp": float(lp),
        "value": val,
        "reward": 0.0,
        "done": 0.0,
    }
    return directives, transition


def rollout_round(
    seed: int,
    opp_kind: str,
    model_cpu: AegisCommanderNet,
    ref_cpu: AegisCommanderNet,
    critic_cpu: MacroCritic,
    bot_pol: MultiHeadActorCritic,
    arena_cfg: Any,
    timer_cfg: Any,
    temperature: float,
    early_stop_wipeout: bool = True,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Play one 7v7 round and return macro-step transitions for the learning team(s)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    env = CTFArenaEnv(seed=seed, timers=timer_cfg, arena=arena_cfg)
    obs = env.reset_round(reset_match=True)
    tactical = StrategicCommander()

    learn_side = "blue" if seed % 2 == 0 else "amber"
    opp_side = "amber" if learn_side == "blue" else "blue"
    learn_teams = ["blue", "amber"] if opp_kind == "self" else [learn_side]

    trajs: Dict[str, List[Dict[str, Any]]] = {t: [] for t in learn_teams}
    all_ids = env.agent_order
    team_ids = {
        "blue": [i for i in all_ids if i.startswith("B")],
        "amber": [i for i in all_ids if i.startswith("A")],
    }
    last_cmd_tick = {"blue": -100, "amber": -100}

    def issue_orders(teams: List[str]) -> None:
        for team in teams:
            snap = env.build_tactical_snapshot(team)
            if team in learn_teams:
                dirs, tr = sample_commander_action(
                    model_cpu, critic_cpu, snap, temperature=temperature, deterministic=False
                )
                trajs[team].append(tr)
            elif opp_kind == "tactical":
                plan = tactical._tactical_utility_brain(snap)
                dirs = plan["directives"]
            else:  # frozen gemma4-distilled prior
                dirs, _ = sample_commander_action(
                    ref_cpu, critic_cpu, snap, temperature=0.7, deterministic=True
                )
            env.apply_directives(team, dirs)
            last_cmd_tick[team] = tick

    tick = 0
    issue_orders(["blue", "amber"])
    prev_carrier_dist: Dict[str, float] = {}

    while True:
        obs_t = torch.from_numpy(np.stack([obs[i] for i in all_ids]))
        with torch.no_grad():
            act_t, _, _, _, _ = bot_pol.get_action_and_value(obs_t, deterministic=False)
        actions = {aid: tuple(int(x) for x in act_t[idx].tolist()) for idx, aid in enumerate(all_ids)}
        obs, _, done, info = env.step(actions)
        tick += 1

        # Accumulate macro rewards onto each learning team's latest transition
        evs = info.get("events", ())
        for team in learn_teams:
            if not trajs[team]:
                continue
            tr = trajs[team][-1]
            enemy = "amber" if team == "blue" else "blue"
            for ev in evs:
                et = ev["type"]
                if et == "flag_captured":
                    tr["reward"] += 12.0 if ev["by_team"] == team else -12.0
                elif et == "flag_taken":
                    tr["reward"] += 3.0 if ev["by_team"] == team else -2.5
                elif et == "flag_returned":
                    tr["reward"] += 2.0 if ev["team"] == team else -1.5
                elif et == "elimination":
                    tr["reward"] += 1.5 if ev["team"] == enemy else -1.5

            # Small dense progress shaping when our carrier moves closer to home base
            ef = env.flags[enemy]
            if ef.carrier_id is not None:
                bx, bz = env.base_positions[team]
                d = math.hypot(ef.x - bx, ef.z - bz)
                if team in prev_carrier_dist:
                    tr["reward"] += (prev_carrier_dist[team] - d) * 0.08
                prev_carrier_dist[team] = d
            else:
                prev_carrier_dist.pop(team, None)

        b_alive = sum(1 for i in team_ids["blue"] if env.agents[i].alive)
        a_alive = sum(1 for i in team_ids["amber"] if env.agents[i].alive)
        wipeout_winner = None
        if early_stop_wipeout and timer_cfg.bot_respawn_sec > env.round_duration:
            if b_alive == 0 and a_alive > 0:
                wipeout_winner = "amber"
                done = True
            elif a_alive == 0 and b_alive > 0:
                wipeout_winner = "blue"
                done = True

        if done:
            winner = wipeout_winner or info.get("winner", "draw")
            for team in learn_teams:
                if trajs[team]:
                    if wipeout_winner is not None:
                        trajs[team][-1]["reward"] += 8.0 if wipeout_winner == team else -8.0
                    elif winner == team:
                        trajs[team][-1]["reward"] += 5.0
                    elif winner != "draw":
                        trajs[team][-1]["reward"] -= 5.0
                    trajs[team][-1]["done"] = 1.0
            break

        urgent = any(
            ev["type"] in ("flag_taken", "flag_dropped", "flag_returned", "flag_captured", "elimination")
            for ev in evs
        )
        due = [
            t
            for t in ("blue", "amber")
            if (urgent and (tick - last_cmd_tick[t]) >= 28) or (tick - last_cmd_tick[t]) >= 95
        ]
        if due:
            issue_orders(due)

    # Compute GAE returns per trajectory
    gamma, lam = 0.95, 0.92
    flat_transitions: List[Dict[str, Any]] = []
    for team, traj in trajs.items():
        if not traj:
            continue
        gae = 0.0
        for idx in reversed(range(len(traj))):
            non_term = 1.0 - traj[idx]["done"]
            next_v = 0.0 if idx == len(traj) - 1 else traj[idx + 1]["value"]
            delta = traj[idx]["reward"] + gamma * next_v * non_term - traj[idx]["value"]
            gae = delta + gamma * lam * non_term * gae
            traj[idx]["adv"] = float(gae)
            traj[idx]["ret"] = float(gae + traj[idx]["value"])
        flat_transitions.extend(traj)

    ls_ids = team_ids[learn_side]
    os_ids = team_ids[opp_side]
    summary = {
        "opp": opp_kind,
        "learn_caps": int(env.scores[learn_side]),
        "opp_caps": int(env.scores[opp_side]),
        "learn_kills": int(sum(env.agents[i].kills for i in ls_ids)),
        "opp_kills": int(sum(env.agents[i].kills for i in os_ids)),
        "learn_alive": int(sum(1 for i in ls_ids if env.agents[i].alive)),
        "opp_alive": int(sum(1 for i in os_ids if env.agents[i].alive)),
    }
    return flat_transitions, summary


@torch.no_grad()
def eval_vs_tactical(
    model_cpu: AegisCommanderNet,
    critic_cpu: MacroCritic,
    bot_pol: MultiHeadActorCritic,
    arena_cfg: Any,
    timer_cfg: Any,
    n_rounds: int,
    seed_base: int = 12000,
) -> Dict[str, Any]:
    wins = losses = draws = caps_us = caps_opp = kills_us = kills_opp = 0
    tactical = StrategicCommander()

    for r in range(n_rounds):
        seed = seed_base + r
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        env = CTFArenaEnv(seed=seed, timers=timer_cfg, arena=arena_cfg)
        obs = env.reset_round(reset_match=True)
        us_side = "blue" if r % 2 == 0 else "amber"
        opp_side = "amber" if us_side == "blue" else "blue"
        all_ids = env.agent_order
        us_ids = [i for i in all_ids if i.startswith("B" if us_side == "blue" else "A")]
        opp_ids = [i for i in all_ids if i.startswith("B" if opp_side == "blue" else "A")]
        last_cmd_tick = {"blue": -100, "amber": -100}
        tick = 0

        def step_cmd(teams: List[str]) -> None:
            for t in teams:
                snap = env.build_tactical_snapshot(t)
                if t == us_side:
                    dirs, _ = sample_commander_action(model_cpu, critic_cpu, snap, deterministic=True)
                else:
                    dirs = tactical._tactical_utility_brain(snap)["directives"]
                env.apply_directives(t, dirs)
                last_cmd_tick[t] = tick

        step_cmd(["blue", "amber"])
        while True:
            obs_t = torch.from_numpy(np.stack([obs[i] for i in all_ids]))
            act_t, _, _, _, _ = bot_pol.get_action_and_value(obs_t, deterministic=False)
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
                for t in ("blue", "amber")
                if (urgent and (tick - last_cmd_tick[t]) >= 28) or (tick - last_cmd_tick[t]) >= 95
            ]
            if due:
                step_cmd(due)

        w = info.get("winner", "draw")
        if w == us_side:
            wins += 1
        elif w == opp_side:
            losses += 1
        else:
            draws += 1
        caps_us += int(env.scores[us_side])
        caps_opp += int(env.scores[opp_side])
        kills_us += int(sum(env.agents[i].kills for i in us_ids))
        kills_opp += int(sum(env.agents[i].kills for i in opp_ids))

    score = (wins - losses) * 10.0 + (caps_us - caps_opp) * 2.0 + (kills_us - kills_opp) * 0.25
    return {
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "caps_us": caps_us,
        "caps_opp": caps_opp,
        "kills_us": kills_us,
        "kills_opp": kills_opp,
        "score": round(score, 2),
    }


def ppo_update(
    model: AegisCommanderNet,
    ref_model: AegisCommanderNet,
    critic: MacroCritic,
    opt: torch.optim.Optimizer,
    transitions: List[Dict[str, Any]],
    device: torch.device,
    epochs: int,
    minibatch_size: int,
    clip_coef: float,
    kl_coef: float,
    ent_coef: float,
    vf_coef: float,
) -> Dict[str, float]:
    n = len(transitions)
    k = len(transitions[0]["roles"])

    b_toks = torch.from_numpy(np.stack([t["tokens"] for t in transitions])).to(device)
    b_roles = torch.from_numpy(np.stack([t["roles"] for t in transitions])).to(device)
    b_zones = torch.from_numpy(np.stack([t["zones"] for t in transitions])).to(device)
    b_res = torch.from_numpy(np.stack([t["res"] for t in transitions])).to(device)
    b_aggrs = torch.from_numpy(np.stack([t["aggrs"] for t in transitions])).to(device)
    b_logp = torch.tensor([t["logp"] for t in transitions], dtype=torch.float32, device=device)
    b_adv = torch.tensor([t["adv"] for t in transitions], dtype=torch.float32, device=device)
    b_ret = torch.tensor([t["ret"] for t in transitions], dtype=torch.float32, device=device)
    b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)

    order_base = torch.arange(k, dtype=torch.long, device=device)
    model.train()
    critic.train()
    ref_model.eval()

    pg_vals, kl_vals, vf_vals, ent_vals = [], [], [], []
    indices = np.arange(n)

    for _ in range(epochs):
        np.random.shuffle(indices)
        for start in range(0, n, minibatch_size):
            idx = indices[start : start + minibatch_size]
            if len(idx) < 4:
                continue
            mb = torch.as_tensor(idx, dtype=torch.long, device=device)
            toks = b_toks[mb]
            roles = b_roles[mb]
            zones = b_zones[mb]
            res = b_res[mb]
            aggrs = b_aggrs[mb]
            order = order_base.unsqueeze(0).expand(len(idx), -1)

            alive_mask = (toks[:, 1 : 1 + k, 7] > 0.5).float()  # (B, K)
            alive_per_row = alive_mask.sum(dim=-1).clamp(min=1.0)

            out = model.forward_teacher_forced(toks, order, roles, zones, res, aggrs)
            with torch.no_grad():
                ref_out = ref_model.forward_teacher_forced(toks, order, roles, zones, res, aggrs)

            r_dist = Categorical(logits=out["role_logits"])
            z_dist = Categorical(logits=out["zone_logits"])
            new_lp = ((r_dist.log_prob(roles) + z_dist.log_prob(zones)) * alive_mask).sum(dim=-1)

            ratio = (new_lp - b_logp[mb]).clamp(-5.0, 5.0).exp()
            adv = b_adv[mb]
            pg1 = -adv * ratio
            pg2 = -adv * torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef)
            pg_loss = torch.max(pg1, pg2).mean()

            # KL anchor to gemma4-distilled prior on alive allies
            kl_r = F.kl_div(
                F.log_softmax(out["role_logits"], dim=-1),
                F.softmax(ref_out["role_logits"], dim=-1),
                reduction="none",
            ).sum(dim=-1)
            kl_z = F.kl_div(
                F.log_softmax(out["zone_logits"], dim=-1),
                F.softmax(ref_out["zone_logits"], dim=-1),
                reduction="none",
            ).sum(dim=-1)
            kl_loss = (((kl_r + kl_z) * alive_mask).sum(dim=-1) / alive_per_row).mean()

            ent_loss = (((r_dist.entropy() + z_dist.entropy()) * alive_mask).sum(dim=-1) / alive_per_row).mean()
            v_pred = critic(out["global_feat"])
            vf_loss = 0.5 * F.mse_loss(v_pred, b_ret[mb])

            loss = pg_loss + kl_coef * kl_loss - ent_coef * ent_loss + vf_coef * vf_loss
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(list(model.parameters()) + list(critic.parameters()), 0.5)
            opt.step()

            pg_vals.append(float(pg_loss.item()))
            kl_vals.append(float(kl_loss.item()))
            vf_vals.append(float(vf_loss.item()))
            ent_vals.append(float(ent_loss.item()))

    return {
        "pg": round(float(np.mean(pg_vals)), 4) if pg_vals else 0.0,
        "kl": round(float(np.mean(kl_vals)), 4) if kl_vals else 0.0,
        "vf": round(float(np.mean(vf_vals)), 4) if vf_vals else 0.0,
        "ent": round(float(np.mean(ent_vals)), 4) if ent_vals else 0.0,
    }


_WORKER_STATE: Dict[str, Any] = {}


def _init_rollout_worker(
    bot_ckpt: str, ref_ckpt: str, arena_cfg: Any, timer_cfg: Any
) -> None:
    torch.set_num_threads(1)
    bot_pol = load_bot_policy(bot_ckpt)
    ref_cpu = load_commander_net(ref_ckpt).eval()
    model_cpu = copy.deepcopy(ref_cpu).eval()
    critic_cpu = MacroCritic(d_model=model_cpu.d_model).eval()
    _WORKER_STATE.update(
        {
            "bot_pol": bot_pol,
            "ref_cpu": ref_cpu,
            "model_cpu": model_cpu,
            "critic_cpu": critic_cpu,
            "arena_cfg": arena_cfg,
            "timer_cfg": timer_cfg,
        }
    )


def _run_rollout_chunk(
    payload: Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor], List[Tuple[int, str]], float]
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    model_sd, critic_sd, jobs, temperature = payload
    st = _WORKER_STATE
    st["model_cpu"].load_state_dict(model_sd)
    st["critic_cpu"].load_state_dict(critic_sd)
    st["model_cpu"].eval()
    st["critic_cpu"].eval()

    chunk_trans: List[Dict[str, Any]] = []
    chunk_summs: List[Dict[str, Any]] = []
    for seed, opp_kind in jobs:
        trans, summ = rollout_round(
            seed,
            opp_kind,
            st["model_cpu"],
            st["ref_cpu"],
            st["critic_cpu"],
            st["bot_pol"],
            st["arena_cfg"],
            st["timer_cfg"],
            temperature,
        )
        chunk_trans.extend(trans)
        chunk_summs.append(summ)
    return chunk_trans, chunk_summs


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage-2 PPO + KL-anchored RL for AegisCommanderNet")
    ap.add_argument("--iters", type=int, default=20, help="Number of RL iterations")
    ap.add_argument("--rounds-per-iter", type=int, default=12, help="7v7 rounds collected per iteration")
    ap.add_argument("--workers", type=int, default=0, help="Parallel rollout workers (0 = auto)")
    ap.add_argument("--epochs", type=int, default=3, help="PPO epochs per iteration")
    ap.add_argument("--minibatch", type=int, default=64, help="PPO minibatch size")
    ap.add_argument("--lr", type=float, default=6e-5, help="Learning rate")
    ap.add_argument("--kl-coef", type=float, default=0.04, help="KL anchor weight toward gemma4 prior")
    ap.add_argument("--ent-coef", type=float, default=0.005, help="Entropy bonus weight")
    ap.add_argument("--clip-coef", type=float, default=0.2, help="PPO clip epsilon")
    ap.add_argument("--temp", type=float, default=0.85, help="Sampling temperature during rollouts")
    ap.add_argument("--no-respawn", action="store_true", default=True, help="Elimination CTF (no respawn)")
    ap.add_argument("--respawn-sec", type=float, default=None, help="Override respawn timer (disables no-respawn)")
    ap.add_argument("--device", type=str, default="auto", help="auto | cpu | cuda | mps")
    ap.add_argument("--checkpoint", type=str, default=os.path.join(REPO_DIR, "checkpoints", "neural_commander.pt"))
    ap.add_argument("--out", type=str, default=os.path.join(REPO_DIR, "checkpoints", "neural_commander.pt"))
    ap.add_argument("--bot-checkpoint", type=str, default=os.path.join(REPO_DIR, "checkpoints", "ppo_ctf.pt"))
    ap.add_argument("--eval-every", type=int, default=2, help="Evaluate vs TacticalBrain every N iters")
    ap.add_argument("--eval-rounds", type=int, default=6, help="Evaluation rounds vs TacticalBrain")
    args = ap.parse_args()

    device = pick_device(args.device)
    cpu_cnt = os.cpu_count() or 2
    num_workers = args.workers if args.workers > 0 else max(1, min(cpu_cnt, 8))
    num_workers = min(num_workers, max(1, args.rounds_per_iter))
    torch.set_num_threads(1 if num_workers > 1 else max(1, min(8, cpu_cnt)))
    arena_cfg = load_arena_config()
    timer_cfg = load_timer_config()
    if args.respawn_sec is not None:
        timer_cfg = dataclasses.replace(timer_cfg, bot_respawn_sec=float(args.respawn_sec))
    elif args.no_respawn:
        timer_cfg = dataclasses.replace(timer_cfg, bot_respawn_sec=9999.0)

    # Preserve a backup of the gemma4-distilled checkpoint before overwriting
    backup_path = os.path.join(REPO_DIR, "checkpoints", "neural_commander_gemma4_distilled.pt")
    if os.path.exists(args.checkpoint) and not os.path.exists(backup_path):
        shutil.copy2(args.checkpoint, backup_path)
        print(f"Backed up distilled prior -> {backup_path}", flush=True)

    bot_pol = load_bot_policy(args.bot_checkpoint)
    model_cpu = load_commander_net(args.checkpoint)
    ref_cpu = copy.deepcopy(model_cpu).eval()
    critic_cpu = MacroCritic(d_model=model_cpu.d_model)

    model_train = copy.deepcopy(model_cpu).to(device)
    ref_train = copy.deepcopy(ref_cpu).to(device).eval()
    critic_train = copy.deepcopy(critic_cpu).to(device)

    opt = torch.optim.AdamW(
        list(model_train.parameters()) + list(critic_train.parameters()),
        lr=args.lr,
        weight_decay=1e-3,
    )

    print(
        f"Stage-2 Commander RL | train_device={device} | workers={num_workers} | "
        f"iters={args.iters} x {args.rounds_per_iter} rounds | "
        f"respawn={timer_cfg.bot_respawn_sec:g}s | kl_coef={args.kl_coef} | lr={args.lr}",
        flush=True,
    )

    best_score = -1e9
    t_all = time.perf_counter()
    pool: Optional[concurrent.futures.ProcessPoolExecutor] = None
    if num_workers > 1:
        pool = concurrent.futures.ProcessPoolExecutor(
            max_workers=num_workers,
            mp_context=mp.get_context("spawn"),
            initializer=_init_rollout_worker,
            initargs=(args.bot_checkpoint, args.checkpoint, arena_cfg, timer_cfg),
        )

    try:
        for it in range(1, args.iters + 1):
            t_it = time.perf_counter()
            model_sd_cpu = {k: v.detach().cpu() for k, v in model_train.state_dict().items()}
            critic_sd_cpu = {k: v.detach().cpu() for k, v in critic_train.state_dict().items()}
            model_cpu.load_state_dict(model_sd_cpu)
            critic_cpu.load_state_dict(critic_sd_cpu)
            model_cpu.eval()
            critic_cpu.eval()

            # Opponent mix: 50% TacticalBrain, 25% frozen gemma4-distilled prior, 25% self-play
            opp_schedule = (["tactical", "tactical", "prior", "self"] * ((args.rounds_per_iter + 3) // 4))[
                : args.rounds_per_iter
            ]
            jobs = [(20000 + it * 100 + r_i, opp_kind) for r_i, opp_kind in enumerate(opp_schedule)]
            all_trans: List[Dict[str, Any]] = []
            summs: List[Dict[str, Any]] = []

            if pool is not None:
                chunks: List[List[Tuple[int, str]]] = [jobs[i::num_workers] for i in range(num_workers)]
                chunks = [c for c in chunks if c]
                payloads = [(model_sd_cpu, critic_sd_cpu, c, args.temp) for c in chunks]
                for c_trans, c_summs in pool.map(_run_rollout_chunk, payloads):
                    all_trans.extend(c_trans)
                    summs.extend(c_summs)
            else:
                for seed, opp_kind in jobs:
                    trans, summ = rollout_round(
                        seed, opp_kind, model_cpu, ref_cpu, critic_cpu, bot_pol, arena_cfg, timer_cfg, args.temp
                    )
                    all_trans.extend(trans)
                    summs.append(summ)

            r_caps = sum(s["learn_caps"] for s in summs)
            r_opp_caps = sum(s["opp_caps"] for s in summs)
            r_kills = sum(s["learn_kills"] for s in summs)
            r_opp_kills = sum(s["opp_kills"] for s in summs)

            losses = ppo_update(
                model_train,
                ref_train,
                critic_train,
                opt,
                all_trans,
                device=device,
                epochs=args.epochs,
                minibatch_size=args.minibatch,
                clip_coef=args.clip_coef,
                kl_coef=args.kl_coef,
                ent_coef=args.ent_coef,
                vf_coef=0.5,
            )
            mean_ret = round(float(np.mean([t["ret"] for t in all_trans])), 2) if all_trans else 0.0
            dt_it = round(time.perf_counter() - t_it, 1)

            msg = (
                f"Iter {it:2d}/{args.iters} ({dt_it:5.1f}s) | trans={len(all_trans):4d} | "
                f"ret={mean_ret:+6.2f} | rollout caps={r_caps}-{r_opp_caps} kills={r_kills}-{r_opp_kills} | "
                f"pg={losses['pg']:+.3f} kl={losses['kl']:.3f} vf={losses['vf']:.2f} ent={losses['ent']:.2f}"
            )

            if it % args.eval_every == 0 or it == args.iters:
                model_cpu.load_state_dict({k: v.detach().cpu() for k, v in model_train.state_dict().items()})
                critic_cpu.load_state_dict({k: v.detach().cpu() for k, v in critic_train.state_dict().items()})
                model_cpu.eval()
                ev = eval_vs_tactical(model_cpu, critic_cpu, bot_pol, arena_cfg, timer_cfg, n_rounds=args.eval_rounds)
                msg += (
                    f" || EVAL vs Tactical: {ev['wins']}-{ev['losses']}-{ev['draws']} "
                    f"(caps {ev['caps_us']}-{ev['caps_opp']}, K {ev['kills_us']}-{ev['kills_opp']})"
                )
                if ev["score"] >= best_score:
                    best_score = ev["score"]
                    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
                    torch.save(
                        {"model": model_cpu.state_dict(), "meta": {"stage": "rl_v2", "iter": it, "eval": ev}},
                        args.out,
                    )
                    msg += " *saved*"

            print(msg, flush=True)
    finally:
        if pool is not None:
            pool.shutdown(wait=True)

    print(f"Done in {time.perf_counter() - t_all:.1f}s | best_eval_score={best_score} -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
