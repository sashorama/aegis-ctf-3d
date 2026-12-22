"""
System-1 Fast Reflexes: CPU-friendly PyTorch PPO Multi-Head Actor-Critic.

Trains a compact role- and waypoint-conditioned policy via self-play on CPU
in seconds, handling 25 Hz movement, wall avoidance, bolt dodging, and aiming.
"""

from __future__ import annotations

import copy
import math
import os
import random
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from .config import ArenaConfig, TimerConfig
from .env import CTFArenaEnv, Directive, OBS_DIM, ROLES

# Keep CPU threading nimble so live WebSocket ticks stay rock-solid
torch.set_num_threads(max(1, min(4, (os.cpu_count() or 2))))


def _ortho_layer(layer: nn.Linear, std: float = math.sqrt(2.0), bias_const: float = 0.0) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


class MultiHeadActorCritic(nn.Module):
    """Compact MLP Actor-Critic for MultiDiscrete([9, 5, 2, 2]) tactical actions."""

    ACTION_DIMS = (9, 5, 2, 2)
    # Small entropy bonus on the trigger so exploration noise does not keep blind-fire alive
    FIRE_ENTROPY_WEIGHT = 0.05

    def __init__(self, obs_dim: int = OBS_DIM, hidden: int = 512) -> None:
        super().__init__()
        self.critic = nn.Sequential(
            _ortho_layer(nn.Linear(obs_dim, hidden)),
            nn.Tanh(),
            _ortho_layer(nn.Linear(hidden, hidden)),
            nn.Tanh(),
            _ortho_layer(nn.Linear(hidden, 1), std=1.0),
        )
        self.actor_backbone = nn.Sequential(
            _ortho_layer(nn.Linear(obs_dim, hidden)),
            nn.Tanh(),
            _ortho_layer(nn.Linear(hidden, hidden)),
            nn.Tanh(),
        )
        self.move_head = _ortho_layer(nn.Linear(hidden, 9), std=0.01)
        self.aim_head = _ortho_layer(nn.Linear(hidden, 5), std=0.01)
        self.fire_head = _ortho_layer(nn.Linear(hidden, 2), std=0.01)
        self.dash_head = _ortho_layer(nn.Linear(hidden, 2), std=0.01)

    def forward_heads(self, obs: torch.Tensor) -> Tuple[List[torch.Tensor], torch.Tensor]:
        feat = self.actor_backbone(obs)
        logits = [
            self.move_head(feat),
            self.aim_head(feat),
            self.fire_head(feat),
            self.dash_head(feat),
        ]
        value = self.critic(obs).squeeze(-1)
        return logits, value

    def get_action_and_value(
        self,
        obs: torch.Tensor,
        actions: Optional[torch.Tensor] = None,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, List[torch.Tensor]]:
        logits_list, value = self.forward_heads(obs)
        dists = [Categorical(logits=l) for l in logits_list]

        if actions is None:
            if deterministic:
                sampled = [torch.argmax(l, dim=-1) for l in logits_list]
            else:
                sampled = [d.sample() for d in dists]
            actions = torch.stack(sampled, dim=-1)

        alive_mask = (obs[:, 4] > 0.0).float()
        fire_ready_mask = (obs[:, 6] > 0.5).float()
        dash_ready_mask = (obs[:, 7] > 0.5).float()

        log_prob = (
            alive_mask * (dists[0].log_prob(actions[:, 0]) + dists[1].log_prob(actions[:, 1]))
            + fire_ready_mask * dists[2].log_prob(actions[:, 2])
            + dash_ready_mask * dists[3].log_prob(actions[:, 3])
        )
        entropy = (
            alive_mask * (dists[0].entropy() + dists[1].entropy())
            + fire_ready_mask * (self.FIRE_ENTROPY_WEIGHT * dists[2].entropy())
            + dash_ready_mask * (0.5 * dists[3].entropy())
        )
        probs_list = [d.probs for d in dists]
        return actions, log_prob, entropy, value, probs_list

    def evaluate_heads(
        self, obs: torch.Tensor, actions: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (move+aim+dash log-prob, fire log-prob, entropy, value) for decoupled credit assignment."""
        logits_list, value = self.forward_heads(obs)
        dists = [Categorical(logits=l) for l in logits_list]
        alive_mask = (obs[:, 4] > 0.0).float()
        fire_ready_mask = (obs[:, 6] > 0.5).float()
        dash_ready_mask = (obs[:, 7] > 0.5).float()
        body_logp = (
            alive_mask * (dists[0].log_prob(actions[:, 0]) + dists[1].log_prob(actions[:, 1]))
            + dash_ready_mask * dists[3].log_prob(actions[:, 3])
        )
        fire_logp = fire_ready_mask * dists[2].log_prob(actions[:, 2])
        entropy = (
            alive_mask * (dists[0].entropy() + dists[1].entropy())
            + fire_ready_mask * (self.FIRE_ENTROPY_WEIGHT * dists[2].entropy())
            + dash_ready_mask * (0.5 * dists[3].entropy())
        )
        return body_logp, fire_logp, entropy, value


class PPOEngine:
    """Manages trained & rookie policies plus fast CPU self-play PPO training bursts."""

    def __init__(
        self,
        checkpoint_path: Optional[str] = None,
        timers: Optional[TimerConfig] = None,
        arena: Optional[ArenaConfig] = None,
        hidden: int = 512,
    ) -> None:
        self.device = torch.device("cpu")
        self.policy = MultiHeadActorCritic(obs_dim=OBS_DIM, hidden=hidden).to(self.device)
        # Keep an untrained rookie snapshot for side-by-side comparison in 3D
        self.rookie_policy = copy.deepcopy(self.policy).to(self.device)
        self.rookie_policy.eval()

        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=9e-4, eps=1e-5)
        self.checkpoint_path = checkpoint_path

        self.total_agent_steps: int = 0
        self.updates_count: int = 0
        self.training_history: List[Dict] = []

        self._train_env = CTFArenaEnv(seed=42, timers=timers, arena=arena)
        self._rng = random.Random(42)

        if checkpoint_path and os.path.exists(checkpoint_path):
            self.load(checkpoint_path)

    def reset_to_rookie(self) -> None:
        self.policy = copy.deepcopy(self.rookie_policy).to(self.device)
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=9e-4, eps=1e-5)
        self.total_agent_steps = 0
        self.updates_count = 0
        self.training_history = []

    @torch.no_grad()
    def act_batch(
        self,
        obs_dict: Dict[str, np.ndarray],
        agent_modes: Dict[str, str],
        deterministic: bool = False,
    ) -> Tuple[Dict[str, Tuple[int, int, int, int]], Dict[str, Dict[str, float]]]:
        """Compute System-1 actions and telemetry probabilities for all agents."""
        aids = list(obs_dict.keys())
        obs_arr = np.stack([obs_dict[aid] for aid in aids], axis=0)
        obs_t = torch.from_numpy(obs_arr).to(self.device)

        self.policy.eval()
        trained_act, _, _, values_t, probs_t = self.policy.get_action_and_value(
            obs_t, deterministic=deterministic
        )
        rookie_act, _, _, rookie_val, rookie_probs = self.rookie_policy.get_action_and_value(
            obs_t, deterministic=False
        )

        actions_out: Dict[str, Tuple[int, int, int, int]] = {}
        telemetry_out: Dict[str, Dict[str, float]] = {}

        for idx, aid in enumerate(aids):
            mode = agent_modes.get(aid, "hybrid")
            if mode == "rookie":
                a = rookie_act[idx].tolist()
                p_list = rookie_probs
                v = float(rookie_val[idx].item())
            else:
                a = trained_act[idx].tolist()
                p_list = probs_t
                v = float(values_t[idx].item())

            actions_out[aid] = (int(a[0]), int(a[1]), int(a[2]), int(a[3]))
            telemetry_out[aid] = {
                "move_conf": round(float(p_list[0][idx, a[0]].item()), 2),
                "aim_mode": int(a[1]),
                "fire_prob": round(float(p_list[2][idx, 1].item()), 2),
                "dash_prob": round(float(p_list[3][idx, 1].item()), 2),
                "value": round(v, 2),
            }

        return actions_out, telemetry_out

    def _assign_diverse_training_directives(self, env: CTFArenaEnv, skirmish_prob: float = 0.0) -> None:
        """Sample realistic Commander directives during self-play so RL learns obedience.

        With probability ``skirmish_prob`` both teams are drilled into the central
        contact zone instead, which multiplies the number of line-of-sight
        engagements the trigger (fire head) can learn from.
        """
        flank_z = env.half_d * 0.88
        mid_z = env.half_d * 0.5
        repair_x = env.half_w * 0.3
        if skirmish_prob > 0.0 and self._rng.random() < skirmish_prob:
            for team, prefix in (("blue", "B"), ("amber", "A")):
                directives = {}
                for slot in range(env.team_size):
                    aid = f"{prefix}{slot + 1}"
                    wp = (
                        self._rng.uniform(-env.half_w * 0.3, env.half_w * 0.3),
                        self._rng.uniform(-env.half_d * 0.75, env.half_d * 0.75),
                    )
                    directives[aid] = {
                        "role": self._rng.choice(["STRIKER", "INTERCEPTOR", "SCAVENGER"]),
                        "waypoint": wp,
                        "aggression": self._rng.uniform(0.6, 1.0),
                        "thought": "Skirmish drill",
                    }
                env.apply_directives(team, directives)
            return
        for team, prefix in (("blue", "B"), ("amber", "A")):
            enemy_team = "amber" if team == "blue" else "blue"
            ef = env.flags[enemy_team]
            of = env.flags[team]
            own_bx, own_bz = env.base_positions[team]

            # Build rich tactical waypoints mimicking LLM Commander strategies
            candidates = [
                ("STRIKER", (ef.x, ef.z), 0.85),
                ("STRIKER", (0.0, -flank_z if self._rng.random() < 0.5 else flank_z), 0.8),
                ("INTERCEPTOR", (of.x if not of.at_base else 0.0, of.z if not of.at_base else self._rng.uniform(-mid_z, mid_z)), 0.9),
                ("GUARDIAN", (own_bx * 0.82, self._rng.uniform(-env.half_d * 0.28, env.half_d * 0.28)), 0.45),
                ("SCAVENGER", (-repair_x if team == "blue" else repair_x, 0.0), 0.65),
            ]
            directives = {}
            for slot in range(env.team_size):
                aid = f"{prefix}{slot + 1}"
                role, wp, aggr = self._rng.choice(candidates)
                directives[aid] = {
                    "role": role,
                    "waypoint": wp,
                    "aggression": aggr,
                    "thought": "Self-play drill",
                }
            env.apply_directives(team, directives)

    def train_burst(
        self,
        num_updates: int = 8,
        horizon: int = 384,
        gamma: float = 0.985,
        gae_lambda: float = 0.95,
        clip_coef: float = 0.2,
        ent_coef: float = 0.015,
        vf_coef: float = 0.5,
        epochs: int = 4,
        minibatch_size: int = 384,
        trigger_coef: float = 4.0,
        fire_gae_weight: float = 0.5,
        skirmish_prob: float = 0.35,
    ) -> Dict:
        """Run a high-speed CPU PPO self-play training burst and return metrics.

        Trigger discipline is learned, not hard-coded. The fire head gets its own
        PPO objective whose advantage is the (down-weighted) GAE advantage plus
        ``trigger_coef`` times the immediate shot-outcome reward from the env
        (valid shot at a visible enemy = positive; blind / wall-bound / empty-click
        shot = negative; no trigger pull = 0). This removes the 60-tick GAE noise
        from the 1-tick trigger decision so the network can learn
        "fire only when an enemy is in sight" from very few examples.
        """
        t_start = time.perf_counter()
        env = self._train_env
        aids = env.agent_order
        n_agents = len(aids)

        obs_dict = env.get_observations()
        recent_rewards: List[float] = []
        captures_in_burst = 0
        eliminations_in_burst = 0
        shots_in_burst = 0
        wall_sparks_in_burst = 0
        hits_in_burst = 0
        trig_los_p: List[float] = []
        trig_nolos_p: List[float] = []

        for _ in range(num_updates):
            buf_obs = np.zeros((horizon, n_agents, OBS_DIM), dtype=np.float32)
            buf_act = np.zeros((horizon, n_agents, 4), dtype=np.int64)
            buf_logp_body = np.zeros((horizon, n_agents), dtype=np.float32)
            buf_logp_fire = np.zeros((horizon, n_agents), dtype=np.float32)
            buf_rew = np.zeros((horizon, n_agents), dtype=np.float32)
            buf_trig = np.zeros((horizon, n_agents), dtype=np.float32)
            buf_pfire = np.zeros((horizon, n_agents), dtype=np.float32)
            buf_done = np.zeros((horizon, n_agents), dtype=np.float32)
            buf_val = np.zeros((horizon, n_agents), dtype=np.float32)

            self.policy.eval()
            for step_i in range(horizon):
                if step_i % 192 == 0:
                    self._assign_diverse_training_directives(env, skirmish_prob)

                obs_arr = np.stack([obs_dict[a] for a in aids], axis=0)
                buf_obs[step_i] = obs_arr

                with torch.no_grad():
                    obs_t = torch.from_numpy(obs_arr)
                    act_t, _, _, val_t, probs_t = self.policy.get_action_and_value(obs_t)
                    body_lp, fire_lp, _, _ = self.policy.evaluate_heads(obs_t, act_t)

                act_np = act_t.numpy()
                buf_act[step_i] = act_np
                buf_logp_body[step_i] = body_lp.numpy()
                buf_logp_fire[step_i] = fire_lp.numpy()
                buf_val[step_i] = val_t.numpy()
                buf_pfire[step_i] = probs_t[2][:, 1].numpy()

                action_map = {
                    aids[i]: (
                        int(act_np[i, 0]),
                        int(act_np[i, 1]),
                        int(act_np[i, 2]),
                        int(act_np[i, 3]),
                    )
                    for i in range(n_agents)
                }

                shots_before = sum(a.shots_fired for a in env.agents.values())
                obs_dict, rew_dict, round_done, info = env.step(action_map)
                shots_in_burst += max(0, sum(a.shots_fired for a in env.agents.values()) - shots_before)
                trig = info.get("trigger_rewards", {})
                for ev in info.get("events", ()):
                    et = ev["type"]
                    if et == "flag_captured":
                        captures_in_burst += 1
                    elif et == "elimination":
                        eliminations_in_burst += 1
                    elif et == "wall_spark":
                        wall_sparks_in_burst += 1
                    elif et == "hit":
                        hits_in_burst += 1

                for i, aid in enumerate(aids):
                    buf_rew[step_i, i] = rew_dict[aid]
                    buf_trig[step_i, i] = trig.get(aid, 0.0)
                    buf_done[step_i, i] = 1.0 if round_done else 0.0

                if round_done:
                    obs_dict = env.reset_round()
                    self._assign_diverse_training_directives(env, skirmish_prob)

            # Trigger-discipline telemetry: P(fire) when it could fire (ready + ammo + alive)
            o = buf_obs.reshape(-1, OBS_DIM)
            pf = buf_pfire.reshape(-1)
            can_fire = (o[:, 4] > 0.0) & (o[:, 6] > 0.5) & (o[:, 48] > 0.5)
            los = (o[:, 29] > 0.5) | (o[:, 34] > 0.5)
            trig_los_p.extend(pf[can_fire & los].tolist())
            trig_nolos_p.extend(pf[can_fire & ~los].tolist())

            # Bootstrap GAE advantages across all self-play agents
            with torch.no_grad():
                next_obs_arr = np.stack([obs_dict[a] for a in aids], axis=0)
                _, next_val_t = self.policy.forward_heads(torch.from_numpy(next_obs_arr))
                next_val = next_val_t.numpy()

            buf_adv = np.zeros_like(buf_rew)
            last_gae = np.zeros(n_agents, dtype=np.float32)
            for t in reversed(range(horizon)):
                non_terminal = 1.0 - buf_done[t]
                next_values = next_val if t == horizon - 1 else buf_val[t + 1]
                delta = buf_rew[t] + gamma * next_values * non_terminal - buf_val[t]
                last_gae = delta + gamma * gae_lambda * non_terminal * last_gae
                buf_adv[t] = last_gae
            buf_ret = buf_adv + buf_val

            # Flatten (horizon * n_agents)
            b_obs = torch.from_numpy(buf_obs.reshape(-1, OBS_DIM))
            b_act = torch.from_numpy(buf_act.reshape(-1, 4))
            b_logp_body = torch.from_numpy(buf_logp_body.reshape(-1))
            b_logp_fire = torch.from_numpy(buf_logp_fire.reshape(-1))
            b_adv = torch.from_numpy(buf_adv.reshape(-1))
            b_ret = torch.from_numpy(buf_ret.reshape(-1))
            b_trig = torch.from_numpy(buf_trig.reshape(-1))

            batch_size = b_obs.shape[0]
            self.policy.train()
            indices = np.arange(batch_size)

            for _ in range(epochs):
                np.random.shuffle(indices)
                for start in range(0, batch_size, minibatch_size):
                    mb_idx = indices[start : start + minibatch_size]
                    mb_obs = b_obs[mb_idx]
                    mb_alive = (mb_obs[:, 4] > 0.0).float()
                    mb_fire_ok = mb_alive * (mb_obs[:, 6] > 0.5).float()
                    alive_count = mb_alive.sum()
                    alive_denom = alive_count.clamp(min=1.0)
                    fire_denom = mb_fire_ok.sum().clamp(min=1.0)

                    body_lp, fire_lp, entropy, new_val = self.policy.evaluate_heads(mb_obs, b_act[mb_idx])

                    mb_adv = b_adv[mb_idx]
                    if alive_count > 1:
                        adv_mean = (mb_adv * mb_alive).sum() / alive_denom
                        adv_var = (((mb_adv - adv_mean) ** 2) * mb_alive).sum() / alive_denom
                        mb_adv = (mb_adv - adv_mean) / (adv_var.sqrt() + 1e-8)
                    else:
                        mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                    # Body (move + aim + dash): standard clipped PPO on GAE advantage
                    ratio_b = (body_lp - b_logp_body[mb_idx]).exp()
                    pg_b = torch.max(
                        -mb_adv * ratio_b,
                        -mb_adv * torch.clamp(ratio_b, 1.0 - clip_coef, 1.0 + clip_coef),
                    )
                    pg_body = (pg_b * mb_alive).sum() / alive_denom

                    # Trigger: clipped PPO on decoupled advantage (GAE + immediate shot outcome)
                    fire_adv = fire_gae_weight * mb_adv + trigger_coef * b_trig[mb_idx]
                    ratio_f = (fire_lp - b_logp_fire[mb_idx]).exp()
                    pg_f = torch.max(
                        -fire_adv * ratio_f,
                        -fire_adv * torch.clamp(ratio_f, 1.0 - clip_coef, 1.0 + clip_coef),
                    )
                    pg_fire = (pg_f * mb_fire_ok).sum() / fire_denom

                    v_loss = 0.5 * ((new_val - b_ret[mb_idx]) ** 2).mean()
                    ent_loss = (entropy * mb_alive).sum() / alive_denom
                    loss = pg_body + pg_fire - ent_coef * ent_loss + vf_coef * v_loss

                    self.optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.policy.parameters(), 0.5)
                    self.optimizer.step()

            self.total_agent_steps += batch_size
            self.updates_count += 1
            mean_step_rew = float(buf_rew.mean() * 100.0)  # Per-100-ticks normalized score
            recent_rewards.append(mean_step_rew)

            self.training_history.append(
                {
                    "update": self.updates_count,
                    "steps": self.total_agent_steps,
                    "reward_per_100t": round(mean_step_rew, 2),
                }
            )
            if len(self.training_history) > 80:
                self.training_history = self.training_history[-80:]

        elapsed = max(1e-4, time.perf_counter() - t_start)
        if self.checkpoint_path:
            self.save(self.checkpoint_path)

        return {
            "updates_added": num_updates,
            "total_updates": self.updates_count,
            "total_agent_steps": self.total_agent_steps,
            "mean_reward_100t": round(float(np.mean(recent_rewards)), 2) if recent_rewards else 0.0,
            "captures_in_burst": captures_in_burst,
            "eliminations_in_burst": eliminations_in_burst,
            "shots_in_burst": shots_in_burst,
            "wall_sparks_in_burst": wall_sparks_in_burst,
            "hits_in_burst": hits_in_burst,
            "p_fire_los": round(float(np.mean(trig_los_p)), 4) if trig_los_p else None,
            "p_fire_nolos": round(float(np.mean(trig_nolos_p)), 4) if trig_nolos_p else None,
            "n_los_samples": len(trig_los_p),
            "n_nolos_samples": len(trig_nolos_p),
            "steps_per_sec": round((num_updates * horizon * n_agents) / elapsed),
            "elapsed_sec": round(elapsed, 2),
            "history": self.training_history[-40:],
        }

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(
            {
                "policy": self.policy.state_dict(),
                "rookie": self.rookie_policy.state_dict(),
                "steps": self.total_agent_steps,
                "updates": self.updates_count,
                "history": self.training_history,
            },
            path,
        )

    def load(self, path: str) -> None:
        try:
            ckpt = torch.load(path, map_location=self.device, weights_only=False)
            self.policy.load_state_dict(ckpt["policy"])
            if "rookie" in ckpt:
                self.rookie_policy.load_state_dict(ckpt["rookie"])
            self.total_agent_steps = int(ckpt.get("steps", 0))
            self.updates_count = int(ckpt.get("updates", 0))
            self.training_history = list(ckpt.get("history", []))
        except RuntimeError:
            # Observation vector or hidden width changed — start fresh weights
            self.reset_to_rookie()
