"""
FastAPI + WebSocket real-time match coordinator for 3D Hybrid LLM + RL Capture-the-Flag.

Serves the Three.js frontend, runs the 25 Hz System-1 RL physics arena,
schedules non-blocking System-2 LLM Commander updates, and exposes CPU PPO training bursts.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .config import load_arena_config, load_timer_config
from .env import CTFArenaEnv, Directive
from .llm_commander import StrategicCommander
from .rl_agent import PPOEngine

ROOT_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = ROOT_DIR / "frontend"
CHECKPOINT_PATH = str(ROOT_DIR / "checkpoints" / "ppo_ctf.pt")


class TeamConfigUpdate(BaseModel):
    team: str
    mode: Optional[str] = None  # "hybrid" | "rl_only" | "rookie"
    provider: Optional[str] = None  # "tactical" | "gemini" | "openai" | "ollama"
    model: Optional[str] = None
    api_key: Optional[str] = None
    base_url: Optional[str] = None


class TrainRequest(BaseModel):
    updates: int = 10


class MatchCoordinator:
    def __init__(self) -> None:
        self.timers = load_timer_config()
        self.arena = load_arena_config()
        self.env = CTFArenaEnv(seed=7, timers=self.timers, arena=self.arena)
        self.ppo = PPOEngine(checkpoint_path=CHECKPOINT_PATH, timers=self.timers, arena=self.arena)
        self.commander = StrategicCommander()

        # Team architectures: "hybrid" (LLM+RL), "rl_only" (Trained RL only), "rookie" (Untrained RL)
        self.team_modes: Dict[str, str] = {"blue": "hybrid", "amber": "hybrid"}

        self.speed_multiplier: float = 1.0  # 0.0 (paused), 1.0, 2.0, 4.0
        self.is_training: bool = False
        self.clients: Set[WebSocket] = set()

        self.commander_logs: List[Dict[str, Any]] = []
        self._commander_inflight: Dict[str, bool] = {"blue": False, "amber": False}
        self._last_cmd_time: Dict[str, float] = {"blue": 0.0, "amber": 0.0}
        self._sim_elapsed: float = 0.0

        # Optional human pilot control on B1
        self.human_pilot_id: Optional[str] = None
        self.human_action: Optional[Tuple[int, int, int, int]] = None
        self.human_aim_override: Optional[float] = None
        self._human_last_ts: float = 0.0

        self._loop_task: Optional[asyncio.Task] = None

    async def initialize(self) -> None:
        horizon = 256 if self.env.team_size >= 5 else 384
        if self.ppo.total_agent_steps == 0:
            # Bootstrap initial CPU PPO reflexes
            await asyncio.to_thread(self.ppo.train_burst, 12, horizon)
        # Issue initial strategic plans
        for team in ("blue", "amber"):
            if self.team_modes[team] == "hybrid":
                await self._run_commander_for_team(team, reason="round_start")

    def _apply_static_rl_only_directives(self, team: str) -> None:
        """Static baseline roles when System-2 Strategic Commander is disabled."""
        prefix = "B" if team == "blue" else "A"
        enemy_team = "amber" if team == "blue" else "blue"
        enemy_bx = self.env.base_positions[enemy_team][0]
        own_bx = self.env.base_positions[team][0]
        mode_label = self.team_modes[team]
        tag = "No commander (RL only)" if mode_label == "rl_only" else "Untrained rookie net"
        dirs = {}
        role_cycle = ("STRIKER", "INTERCEPTOR", "GUARDIAN")
        for slot in range(self.env.team_size):
            role = role_cycle[slot % 3]
            spread = 0.0
            if self.env.team_size > 3:
                spread = ((slot % 3) - 1) * (self.env.half_d * 0.35)
            if role == "STRIKER":
                wp = [round(enemy_bx * 0.85, 1), round(spread, 1)]
                aggr = 0.75
            elif role == "INTERCEPTOR":
                wp = [0.0, round(spread, 1)]
                aggr = 0.75
            else:
                wp = [round(own_bx * 0.8, 1), round(spread * 0.6, 1)]
                aggr = 0.5
            dirs[f"{prefix}{slot + 1}"] = {
                "role": role,
                "waypoint": wp,
                "aggression": aggr,
                "thought": tag,
            }
        self.env.apply_directives(team, dirs)

    async def _run_commander_for_team(self, team: str, reason: str = "periodic") -> None:
        if self._commander_inflight[team] or self.team_modes[team] != "hybrid":
            return
        self._commander_inflight[team] = True
        self._last_cmd_time[team] = time.monotonic()
        try:
            snapshot = self.env.build_tactical_snapshot(team)
            plan = await self.commander.decide(snapshot)
            if self.team_modes[team] == "hybrid":
                self.env.apply_directives(team, plan.get("directives", {}))
                entry = {
                    "ts": round(self._sim_elapsed, 1),
                    "round": self.env.round_number,
                    "team": team,
                    "reason": reason,
                    "team_plan": plan.get("team_plan", "Tactical update"),
                    "comms": plan.get("comms", ""),
                    "source": plan.get("source", "tactical"),
                    "latency_ms": plan.get("latency_ms", 1),
                }
                self.commander_logs.append(entry)
                if len(self.commander_logs) > 40:
                    self.commander_logs = self.commander_logs[-40:]
                await self.broadcast({"type": "commander_update", "entry": entry})
        finally:
            self._commander_inflight[team] = False

    def get_status_payload(self) -> Dict[str, Any]:
        return {
            "team_modes": self.team_modes,
            "speed": self.speed_multiplier,
            "is_training": self.is_training,
            "human_pilot_id": self.human_pilot_id,
            "rl_stats": {
                "total_steps": self.ppo.total_agent_steps,
                "updates": self.ppo.updates_count,
                "history": self.ppo.training_history[-40:],
            },
            "reward_focus": self.env.reward_focus,
            "commanders": {
                "blue": self.commander.get_public_config("blue"),
                "amber": self.commander.get_public_config("amber"),
            },
            "commander_logs": self.commander_logs[-18:],
        }

    async def broadcast(self, message: Dict[str, Any]) -> None:
        if not self.clients:
            return
        raw = json.dumps(message, separators=(",", ":"))
        stale: List[WebSocket] = []
        for ws in list(self.clients):
            try:
                await ws.send_text(raw)
            except Exception:
                stale.append(ws)
        for ws in stale:
            self.clients.discard(ws)

    async def trigger_training_burst(self, updates: int = 10) -> Dict[str, Any]:
        if self.is_training:
            return {"status": "busy"}
        self.is_training = True
        await self.broadcast({"type": "training_state", "is_training": True, "updates": updates})
        try:
            # Transfer current LLM Coach reward_focus weights into training env
            self.ppo._train_env.reward_focus = {
                "blue": dict(self.env.reward_focus["blue"]),
                "amber": dict(self.env.reward_focus["amber"]),
            }
            horizon = 256 if self.env.team_size >= 5 else 384
            metrics = await asyncio.to_thread(self.ppo.train_burst, updates, horizon)
        finally:
            self.is_training = False

        await self.broadcast(
            {
                "type": "training_complete",
                "is_training": False,
                "metrics": metrics,
                "status": self.get_status_payload(),
            }
        )
        return metrics

    async def run_forever(self) -> None:
        base_dt = self.env.DT  # 0.04s (25 Hz)
        while True:
            loop_t0 = time.perf_counter()

            if self.speed_multiplier <= 0.0 or self.is_training:
                await asyncio.sleep(0.06)
                continue

            substeps = 1
            if self.speed_multiplier >= 3.5:
                substeps = 4
            elif self.speed_multiplier >= 1.8:
                substeps = 2

            urgent_flag_event = False
            urgent_pick_event = False
            round_finished_info: Optional[Dict[str, Any]] = None

            for _ in range(substeps):
                self._sim_elapsed += base_dt
                obs = self.env.get_observations()
                agent_modes = {
                    aid: self.team_modes[self.env.agents[aid].team]
                    for aid in self.env.agent_order
                }
                actions, probs = self.ppo.act_batch(obs, agent_modes=agent_modes)
                for aid, p in probs.items():
                    self.env.agents[aid].last_action_probs = p

                # Apply optional human pilot input if fresh (< 0.6s)
                if (
                    self.human_pilot_id
                    and self.human_action is not None
                    and (time.monotonic() - self._human_last_ts) < 0.65
                ):
                    actions[self.human_pilot_id] = self.human_action

                _, _, round_done, info = self.env.step(actions)

                if (
                    self.human_pilot_id
                    and self.human_aim_override is not None
                    and (time.monotonic() - self._human_last_ts) < 0.65
                ):
                    pilot = self.env.agents.get(self.human_pilot_id)
                    if pilot and pilot.alive:
                        pilot.aim_angle = self.human_aim_override

                for ev in info.get("events", ()):
                    if ev["type"] in ("flag_taken", "flag_dropped", "flag_returned", "flag_captured"):
                        urgent_flag_event = True
                    elif ev["type"] == "elimination":
                        urgent_pick_event = True

                if round_done:
                    round_finished_info = info
                    break

            # Broadcast latest 3D arena frame
            await self.broadcast({"type": "frame", "data": self.env.serialize_frame()})

            # Handle end-of-round coaching & next round reset
            if round_finished_info is not None:
                summary = round_finished_info["round_summary"]
                for team in ("blue", "amber"):
                    if self.team_modes[team] == "hybrid":
                        new_focus, coach_note = self.commander.coach_between_rounds(
                            team, summary, self.env.reward_focus[team]
                        )
                        self.env.reward_focus[team] = new_focus
                        coach_entry = {
                            "ts": round(self._sim_elapsed, 1),
                            "round": self.env.round_number,
                            "team": team,
                            "reason": "coach",
                            "team_plan": f"Round {self.env.round_number} Coach Review",
                            "comms": coach_note,
                            "source": "meta-coach",
                            "latency_ms": 1,
                        }
                        self.commander_logs.append(coach_entry)

                await self.broadcast(
                    {
                        "type": "round_end",
                        "summary": summary,
                        "status": self.get_status_payload(),
                    }
                )
                await asyncio.sleep(self.timers.commander.round_end_pause_sec)
                self.env.round_number += 1
                self.env.reset_round(reset_match=False)
                for team in ("blue", "amber"):
                    if self.team_modes[team] == "hybrid":
                        asyncio.create_task(self._run_commander_for_team(team, reason="round_start"))
                    else:
                        self._apply_static_rl_only_directives(team)
                continue

            # Schedule non-blocking System-2 LLM Commander updates
            now_m = time.monotonic()
            urgent_tactical_event = urgent_flag_event or urgent_pick_event
            for team in ("blue", "amber"):
                if self.team_modes[team] != "hybrid":
                    continue
                since_last = now_m - self._last_cmd_time[team]
                if (
                    urgent_tactical_event
                    and since_last >= self.timers.commander.urgent_flag_interval_sec
                ) or since_last >= self.timers.commander.periodic_interval_sec:
                    reason = (
                        "flag_alert"
                        if urgent_flag_event
                        else ("pick_alert" if urgent_pick_event else "tactical_cycle")
                    )
                    asyncio.create_task(self._run_commander_for_team(team, reason=reason))

            elapsed = time.perf_counter() - loop_t0
            await asyncio.sleep(max(0.005, base_dt - elapsed))


coordinator = MatchCoordinator()


@asynccontextmanager
async def lifespan(app: FastAPI):
    await coordinator.initialize()
    coordinator._loop_task = asyncio.create_task(coordinator.run_forever())
    try:
        yield
    finally:
        if coordinator._loop_task:
            coordinator._loop_task.cancel()


app = FastAPI(title="3D Hybrid LLM + RL Capture-the-Flag Arena", lifespan=lifespan)


@app.get("/api/init")
async def api_init():
    return {
        "map": coordinator.env.serialize_map_layout(),
        "frame": coordinator.env.serialize_frame(),
        "status": coordinator.get_status_payload(),
    }


@app.post("/api/config")
async def api_update_config(req: TeamConfigUpdate):
    team = req.team.lower()
    if team not in ("blue", "amber"):
        return JSONResponse({"error": "Invalid team"}, status_code=400)

    if req.mode in ("hybrid", "rl_only", "rookie"):
        coordinator.team_modes[team] = req.mode
        if req.mode == "hybrid":
            asyncio.create_task(coordinator._run_commander_for_team(team, reason="mode_switch"))
        else:
            coordinator._apply_static_rl_only_directives(team)

    if req.provider is not None:
        coordinator.commander.configure_team(
            team=team,
            provider=req.provider,
            model=req.model or "",
            api_key=req.api_key or "",
            base_url=req.base_url or "",
        )
        if coordinator.team_modes[team] == "hybrid":
            asyncio.create_task(coordinator._run_commander_for_team(team, reason="provider_switch"))

    status = coordinator.get_status_payload()
    await coordinator.broadcast({"type": "status", "status": status})
    return status


@app.post("/api/speed")
async def api_set_speed(payload: Dict[str, Any]):
    spd = float(payload.get("speed", 1.0))
    coordinator.speed_multiplier = max(0.0, min(4.0, spd))
    status = coordinator.get_status_payload()
    await coordinator.broadcast({"type": "status", "status": status})
    return status


@app.post("/api/train")
async def api_train(req: TrainRequest):
    updates = max(2, min(40, req.updates))
    metrics = await coordinator.trigger_training_burst(updates=updates)
    return {"metrics": metrics, "status": coordinator.get_status_payload()}


@app.post("/api/reset_rl")
async def api_reset_rl():
    coordinator.ppo.reset_to_rookie()
    status = coordinator.get_status_payload()
    await coordinator.broadcast({"type": "status", "status": status})
    return status


@app.post("/api/reset_match")
async def api_reset_match():
    coordinator.env.reset_round(reset_match=True)
    for team in ("blue", "amber"):
        if coordinator.team_modes[team] == "hybrid":
            asyncio.create_task(coordinator._run_commander_for_team(team, reason="match_reset"))
        else:
            coordinator._apply_static_rl_only_directives(team)
    status = coordinator.get_status_payload()
    await coordinator.broadcast({"type": "status", "status": status})
    return {"status": status, "frame": coordinator.env.serialize_frame()}


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    coordinator.clients.add(ws)
    try:
        await ws.send_text(
            json.dumps(
                {
                    "type": "welcome",
                    "map": coordinator.env.serialize_map_layout(),
                    "frame": coordinator.env.serialize_frame(),
                    "status": coordinator.get_status_payload(),
                },
                separators=(",", ":"),
            )
        )
        while True:
            raw = await ws.receive_text()
            msg = json.loads(raw)
            mtype = msg.get("type")
            if mtype == "human_pilot":
                enabled = bool(msg.get("enabled", False))
                coordinator.human_pilot_id = str(msg.get("agent_id", "B1")) if enabled else None
                if not enabled:
                    coordinator.human_action = None
                    coordinator.human_aim_override = None
                await coordinator.broadcast({"type": "status", "status": coordinator.get_status_payload()})
            elif mtype == "human_input" and coordinator.human_pilot_id:
                move_idx = int(msg.get("move_idx", 0)) % 9
                fire_btn = 1 if msg.get("fire") else 0
                dash_btn = 1 if msg.get("dash") else 0
                coordinator.human_action = (move_idx, 1, fire_btn, dash_btn)
                aim = msg.get("aim_angle")
                coordinator.human_aim_override = float(aim) if aim is not None else None
                coordinator._human_last_ts = time.monotonic()
    except WebSocketDisconnect:
        coordinator.clients.discard(ws)
    except Exception:
        coordinator.clients.discard(ws)


if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/")
async def serve_index():
    return FileResponse(str(FRONTEND_DIR / "index.html"))
