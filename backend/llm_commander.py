"""
System-2 Strategic Brain: Pluggable LLM Commander + Instant Tactical Utility Brain.

Operates asynchronously every ~4 seconds (or on major flag events) to issue
team-wide tactical plans, role assignments, 3D waypoints,comms, and between-round
reward coaching without ever blocking the 25 Hz RL physics loop.
"""

from __future__ import annotations

import json
import math
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import httpx


SYSTEM_PROMPT = """You are the System-2 Strategic Commander for a 3-agent 3D Capture-the-Flag team.
Your fast System-1 RL controllers handle 25Hz dodging, aiming, and wall avoidance around your waypoints.
Arena bounds: X in [-24, 24], Z in [-16, 16]. Blue base=[-20,0], Amber base=[20,0].
Boost pads at [0,-14.2] and [0,14.2]. Repair pads at [-7.2,0] and [7.2,0]. Ammo Depots (+4 cells) at [0,-6.4] and [0,6.4].
Capture rule: Bring enemy_flag to your home base WHILE our_flag is at_base. Touching our dropped flag returns it instantly.
Manage finite ammo: rotate low/dry bots (<=1 ammo) to Ammo Depots or base reload, and blitz when enemies run dry.

Respond ONLY with valid JSON matching this schema:
{
  "team_plan": "Short 6-12 word tactical callout",
  "comms": "Punchy in-character squad radio order (max 90 chars)",
  "directives": {
    "<AGENT_ID>": {
      "role": "STRIKER|INTERCEPTOR|GUARDIAN|SCAVENGER",
      "waypoint": [x, z],
      "aggression": 0.1 to 1.0,
      "thought": "Short 3-6 word bubble text"
    }
  }
}"""


@dataclass
class CommanderConfig:
    provider: str = "tactical"  # "tactical" | "gemini" | "openai" | "ollama"
    model: str = ""
    api_key: str = ""
    base_url: str = ""


class StrategicCommander:
    """Async pluggable LLM Commander with rock-solid Tactical Utility fallback."""

    def __init__(self) -> None:
        default_provider = os.environ.get("LLM_PROVIDER", "").strip().lower()
        if not default_provider:
            if os.environ.get("OLLAMA_API_KEY"):
                default_provider = "ollama"
            elif os.environ.get("GEMINI_API_KEY"):
                default_provider = "gemini"
            elif os.environ.get("OPENAI_API_KEY"):
                default_provider = "openai"
            else:
                default_provider = "tactical"

        self.configs: Dict[str, CommanderConfig] = {
            "blue": CommanderConfig(
                provider=default_provider,
                model=os.environ.get("OLLAMA_MODEL", ""),
                base_url=os.environ.get("OLLAMA_BASE_URL", ""),
            ),
            "amber": CommanderConfig(
                provider=default_provider,
                model=os.environ.get("OLLAMA_MODEL", ""),
                base_url=os.environ.get("OLLAMA_BASE_URL", ""),
            ),
        }
        self._phase_counter: Dict[str, int] = {"blue": 0, "amber": 1}

    def configure_team(
        self,
        team: str,
        provider: str,
        model: str = "",
        api_key: str = "",
        base_url: str = "",
    ) -> CommanderConfig:
        cfg = self.configs[team]
        cfg.provider = provider.lower().strip()
        if model is not None:
            cfg.model = model.strip()
        if api_key:
            cfg.api_key = api_key.strip()
        if base_url is not None:
            cfg.base_url = base_url.strip()
        return cfg

    def get_public_config(self, team: str) -> Dict[str, Any]:
        cfg = self.configs[team]
        env_has_key = bool(
            (cfg.provider == "gemini" and os.environ.get("GEMINI_API_KEY"))
            or (cfg.provider == "openai" and os.environ.get("OPENAI_API_KEY"))
            or (cfg.provider == "ollama" and os.environ.get("OLLAMA_API_KEY"))
        )
        return {
            "provider": cfg.provider,
            "model": cfg.model or self._default_model(cfg.provider, has_key=bool(cfg.api_key) or env_has_key),
            "has_api_key": bool(cfg.api_key) or env_has_key,
            "base_url": cfg.base_url,
        }

    @staticmethod
    def _default_model(provider: str, has_key: bool = False) -> str:
        if provider == "gemini":
            return "gemini-2.5-flash"
        if provider == "openai":
            return "gpt-4o-mini"
        if provider == "ollama":
            return "gemma4:31b" if has_key else "llama3.2"
        return "tactical-utility-v2"

    async def decide(self, snapshot: Dict[str, Any]) -> Dict[str, Any]:
        team = snapshot["team"]
        cfg = self.configs[team]
        t0 = time.perf_counter()

        if cfg.provider != "tactical":
            try:
                llm_plan = await self._call_external_llm(cfg, snapshot)
                if llm_plan and "directives" in llm_plan:
                    has_key = bool(cfg.api_key or os.environ.get("OLLAMA_API_KEY"))
                    used_model = cfg.model or self._default_model(cfg.provider, has_key=has_key)
                    llm_plan["source"] = f"{cfg.provider}:{used_model}"
                    llm_plan["latency_ms"] = round((time.perf_counter() - t0) * 1000)
                    return llm_plan
            except Exception as exc:
                fallback = self._tactical_utility_brain(snapshot)
                fallback["source"] = f"tactical (fallback: {type(exc).__name__})"
                fallback["latency_ms"] = round((time.perf_counter() - t0) * 1000)
                return fallback

        plan = self._tactical_utility_brain(snapshot)
        plan["source"] = "tactical-brain"
        plan["latency_ms"] = max(1, round((time.perf_counter() - t0) * 1000))
        return plan

    async def _call_external_llm(self, cfg: CommanderConfig, snapshot: Dict[str, Any]) -> Dict[str, Any]:
        user_msg = "Current CTF tactical snapshot:\n" + json.dumps(snapshot, separators=(",", ":"))

        async with httpx.AsyncClient(timeout=6.0) as client:
            if cfg.provider == "gemini":
                model = cfg.model or self._default_model("gemini")
                key = cfg.api_key or os.environ.get("GEMINI_API_KEY", "")
                if not key:
                    raise ValueError("Missing Gemini API key")
                url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
                resp = await client.post(
                    url,
                    params={"key": key},
                    json={
                        "system_instruction": {"parts": [{"text": SYSTEM_PROMPT}]},
                        "contents": [{"parts": [{"text": user_msg}]}],
                        "generationConfig": {
                            "temperature": 0.35,
                            "responseMimeType": "application/json",
                        },
                    },
                )
                resp.raise_for_status()
                data = resp.json()
                raw_text = data["candidates"][0]["content"]["parts"][0]["text"]
                return self._extract_json(raw_text)

            if cfg.provider == "openai":
                model = cfg.model or self._default_model("openai")
                key = cfg.api_key or os.environ.get("OPENAI_API_KEY", "")
                base = (cfg.base_url or "https://api.openai.com/v1").rstrip("/")
                headers = {"Content-Type": "application/json"}
                if key:
                    headers["Authorization"] = f"Bearer {key}"
                resp = await client.post(
                    f"{base}/chat/completions",
                    headers=headers,
                    json={
                        "model": model,
                        "temperature": 0.35,
                        "response_format": {"type": "json_object"},
                        "messages": [
                            {"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": user_msg},
                        ],
                    },
                )
                resp.raise_for_status()
                raw_text = resp.json()["choices"][0]["message"]["content"]
                return self._extract_json(raw_text)

            if cfg.provider == "ollama":
                key = cfg.api_key or os.environ.get("OLLAMA_API_KEY", "")
                raw_base = (cfg.base_url or os.environ.get("OLLAMA_BASE_URL", "")).strip().rstrip("/")
                if not raw_base:
                    raw_base = "https://ollama.com" if key else "http://localhost:11434"
                if raw_base.endswith("/api"):
                    raw_base = raw_base[:-4]
                is_cloud = "ollama.com" in raw_base
                model = cfg.model or os.environ.get("OLLAMA_MODEL", "") or self._default_model("ollama", has_key=bool(key) or is_cloud)

                headers = {"Content-Type": "application/json"}
                if key:
                    headers["Authorization"] = f"Bearer {key}"

                payload: Dict[str, Any] = {
                    "model": model,
                    "stream": False,
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_msg},
                    ],
                }
                if not is_cloud:
                    payload["format"] = "json"

                resp = await client.post(
                    f"{raw_base}/api/chat",
                    headers=headers,
                    json=payload,
                )
                resp.raise_for_status()
                raw_text = resp.json()["message"]["content"]
                return self._extract_json(raw_text)

        raise ValueError(f"Unknown provider: {cfg.provider}")

    @staticmethod
    def _extract_json(text: str) -> Dict[str, Any]:
        cleaned = text.strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
            cleaned = re.sub(r"\s*```$", "", cleaned)
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            match = re.search(r"\{[\s\S]*\}", cleaned)
            if match:
                return json.loads(match.group(0))
            raise

    def _tactical_utility_brain(self, snapshot: Dict[str, Any]) -> Dict[str, Any]:
        """Fast competitive utility strategist covering standoffs, escorts, pincers, and sustain."""
        team = snapshot["team"]
        own_bx = -20.0 if team == "blue" else 20.0
        enemy_bx = 20.0 if team == "blue" else -20.0
        sign = 1.0 if team == "blue" else -1.0

        allies = snapshot["allies"]
        enemies = snapshot["enemies"]
        our_flag = snapshot["our_flag"]
        enemy_flag = snapshot["enemy_flag"]
        pads = snapshot["pads"]
        time_left = snapshot["time_left_sec"]
        score_diff = snapshot["score"]["us"] - snapshot["score"]["enemy"]

        self._phase_counter[team] = (self._phase_counter[team] + 1) % 6
        flank_z = -13.8 if (self._phase_counter[team] % 2 == 0) else 13.8

        our_carrier = next((a for a in allies if a["carrying_flag"] and a["alive"]), None)
        enemy_carrier = next((e for e in enemies if e["carrying_flag"] and e["alive"]), None)

        ready_repairs = [p for p in pads if p["kind"] == "repair" and p["ready"]]
        ready_boosts = [p for p in pads if p["kind"] == "boost" and p["ready"]]

        directives: Dict[str, Dict[str, Any]] = {}

        def dist(p1: List[float], p2: Tuple[float, float]) -> float:
            return math.hypot(p1[0] - p2[0], p1[1] - p2[1])

        # CASE 1: STANDOFF — Both teams hold each other's flags!
        if our_carrier and not (our_flag["status"] == "at_base"):
            team_plan = "Standoff Protocol: Shelter carrier & hunt our stolen flag"
            target_pt = tuple(our_flag["pos"])
            if enemy_carrier:
                # Cut off enemy carrier slightly toward their base
                target_pt = (
                    enemy_carrier["pos"][0] * 0.75 + enemy_bx * 0.25,
                    enemy_carrier["pos"][1],
                )

            shelter_z = -4.2 if our_carrier["pos"][1] < 0 else 4.2
            directives[our_carrier["id"]] = {
                "role": "GUARDIAN",
                "waypoint": [round(own_bx * 0.84, 1), shelter_z],
                "aggression": 0.35,
                "thought": "Sheltering enemy flag behind base cover",
            }
            others = [a for a in allies if a["id"] != our_carrier["id"]]
            for idx, ally in enumerate(others):
                if idx == 0:
                    directives[ally["id"]] = {
                        "role": "INTERCEPTOR",
                        "waypoint": [round(target_pt[0], 1), round(target_pt[1], 1)],
                        "aggression": 0.96,
                        "thought": "Hunting stolen flag to unlock capture!",
                    }
                else:
                    directives[ally["id"]] = {
                        "role": "INTERCEPTOR",
                        "waypoint": [round(target_pt[0] * 0.5 + enemy_bx * 0.35, 1), 0.0],
                        "aggression": 0.88,
                        "thought": "Cutting off enemy carrier lane",
                    }
            comms = f"{our_carrier['id']} hold cover at base! Squad hunt our flag now!"
            return {"team_plan": team_plan, "comms": comms, "directives": directives}

        # CASE 2: ESCORT RUN — We carry enemy flag and our flag is safe at home!
        if our_carrier and our_flag["status"] == "at_base":
            team_plan = "Escort Sprint: Clear home pedestal for immediate score"
            directives[our_carrier["id"]] = {
                "role": "STRIKER",
                "waypoint": [own_bx, 0.0],
                "aggression": 0.55,
                "thought": "Sprinting flag home to score!",
            }
            others = [a for a in allies if a["id"] != our_carrier["id"]]
            for idx, ally in enumerate(others):
                if idx == 0:
                    escort_x = max(-22.0, min(22.0, our_carrier["pos"][0] + sign * 3.5))
                    directives[ally["id"]] = {
                        "role": "GUARDIAN",
                        "waypoint": [round(escort_x, 1), round(our_carrier["pos"][1], 1)],
                        "aggression": 0.85,
                        "thought": f"Screening pursuers off {our_carrier['id']}",
                    }
                else:
                    directives[ally["id"]] = {
                        "role": "INTERCEPTOR",
                        "waypoint": [round(own_bx * 0.65, 1), 0.0],
                        "aggression": 0.8,
                        "thought": "Securing capture zone approach",
                    }
            comms = f"Escort {our_carrier['id']} straight to pedestal — flag is home!"
            return {"team_plan": team_plan, "comms": comms, "directives": directives}

        # CASE 3: EMERGENCY RECOVERY — Our flag is dropped or carried by enemy!
        if our_flag["status"] != "at_base":
            flag_pt = (our_flag["pos"][0], our_flag["pos"][1])
            sorted_allies = sorted(allies, key=lambda a: dist(a["pos"], flag_pt) if a["alive"] else 999.0)
            team_plan = "Emergency Recovery: Pincer enemy carrier & counter-steal"
            for idx, ally in enumerate(sorted_allies):
                if idx == 0:
                    directives[ally["id"]] = {
                        "role": "INTERCEPTOR",
                        "waypoint": [round(flag_pt[0], 1), round(flag_pt[1], 1)],
                        "aggression": 0.95,
                        "thought": "Recovering our flag!",
                    }
                elif idx == 1:
                    cutoff_x = (flag_pt[0] + enemy_bx) * 0.5
                    directives[ally["id"]] = {
                        "role": "INTERCEPTOR",
                        "waypoint": [round(cutoff_x, 1), round(flag_pt[1] * 0.5, 1)],
                        "aggression": 0.92,
                        "thought": "Blocking enemy base entry",
                    }
                else:
                    # Counter-steal enemy flag to force standoff so enemy cannot score!
                    directives[ally["id"]] = {
                        "role": "STRIKER",
                        "waypoint": [round(enemy_flag["pos"][0], 1), round(enemy_flag["pos"][1], 1)],
                        "aggression": 0.88,
                        "thought": "Counter-pulling enemy flag to deny capture",
                    }
            comms = f"{sorted_allies[0]['id']} & {sorted_allies[1]['id']} collapse on our flag! {sorted_allies[2]['id']} counter-pull!"
            return {"team_plan": team_plan, "comms": comms, "directives": directives}

        # CASE 4: NEUTRAL / OFFENSIVE PUSH (with finite ammo depot control & boost routing)
        all_out = (time_left < 28.0 and score_diff <= 0) or score_diff <= -2
        lane_name = "North" if flank_z < 0 else "South"
        ready_depots = [p for p in pads if p["kind"] == "ammo" and p["ready"]]
        us_ammo = sum(a.get("ammo", 6) for a in allies)
        enemy_ammo = sum(e.get("ammo", 6) for e in enemies)
        alive_en = [e for e in enemies if e["alive"]]
        enemy_avg_ammo = (sum(e.get("ammo", 6) for e in alive_en) / len(alive_en)) if alive_en else 6.0
        ammo_advantage = enemy_avg_ammo <= 1.8 and us_ammo >= enemy_ammo + 3

        # Pick striker closest to enemy side
        alive_sorted = sorted(
            allies,
            key=lambda a: dist(a["pos"], (enemy_flag["pos"][0], enemy_flag["pos"][1])) if a["alive"] else 999.0,
        )

        resupplied_ids: List[str] = []
        for idx, ally in enumerate(alive_sorted):
            # Low ammo resupply rotation
            if ally["alive"] and ally.get("ammo", 6) <= 1 and not all_out:
                if ready_depots:
                    dep = min(ready_depots, key=lambda p: dist(ally["pos"], (p["pos"][0], p["pos"][1])))
                    wp = [dep["pos"][0], dep["pos"][1]]
                    thought = f"Low ammo ({ally.get('ammo', 0)}/{ally.get('max_ammo', 6)}) -> Mid Depot"
                else:
                    wp = [round(own_bx * 0.92, 1), 0.0]
                    thought = f"Dry ({ally.get('ammo', 0)}/{ally.get('max_ammo', 6)}) -> Base Reload"
                directives[ally["id"]] = {
                    "role": "SCAVENGER",
                    "waypoint": wp,
                    "aggression": 0.35,
                    "thought": thought,
                }
                resupplied_ids.append(ally["id"])
                continue

            # Low HP sustain detour if repair pad is nearby and ready
            if ally["alive"] and ally["hp"] < 48 and ready_repairs and idx != 0:
                nearest_rep = min(ready_repairs, key=lambda p: dist(ally["pos"], (p["pos"][0], p["pos"][1])))
                directives[ally["id"]] = {
                    "role": "SCAVENGER",
                    "waypoint": [nearest_rep["pos"][0], nearest_rep["pos"][1]],
                    "aggression": 0.4,
                    "thought": "Grabbing repair node to restore hull",
                }
                continue

            if idx == 0:
                use_boost = None
                if not ally["boosted"] and (ally["pos"][0] * sign) < 3.5 and ready_boosts:
                    use_boost = min(ready_boosts, key=lambda p: abs(p["pos"][1] - flank_z))
                if use_boost:
                    wp = [use_boost["pos"][0], use_boost["pos"][1]]
                    thought = f"Hitting {lane_name.lower()} boost pad -> flag dive"
                else:
                    wp = [round(enemy_flag["pos"][0], 1), round(enemy_flag["pos"][1], 1)]
                    thought = "Enemies low ammo — blitzing flag!" if ammo_advantage else "Diving enemy flag pedestal!"
                directives[ally["id"]] = {
                    "role": "STRIKER",
                    "waypoint": wp,
                    "aggression": 0.88,
                    "thought": thought,
                }
            elif idx == 1:
                if ally.get("ammo", 6) <= 3 and ready_depots and not ammo_advantage:
                    dep = min(ready_depots, key=lambda p: dist(ally["pos"], (p["pos"][0], p["pos"][1])))
                    directives[ally["id"]] = {
                        "role": "SCAVENGER",
                        "waypoint": [dep["pos"][0], dep["pos"][1]],
                        "aggression": 0.72,
                        "thought": "Securing Mid Ammo Depot & denying enemy",
                    }
                else:
                    mid_wp = [round(sign * 8.5, 1), round(-flank_z * 0.45, 1)]
                    if all_out or ammo_advantage:
                        mid_wp = [round(enemy_flag["pos"][0], 1), round(-flank_z * 0.3, 1)]
                    directives[ally["id"]] = {
                        "role": "STRIKER" if (all_out or ammo_advantage) else "INTERCEPTOR",
                        "waypoint": mid_wp,
                        "aggression": 0.9,
                        "thought": "Pushing dry defenders!" if ammo_advantage else "Contesting mid choke & ammo crates",
                    }
            else:
                if all_out:
                    directives[ally["id"]] = {
                        "role": "INTERCEPTOR",
                        "waypoint": [round(sign * 4.0, 1), 0.0],
                        "aggression": 0.85,
                        "thought": "Pushing mid choke for overtime blitz",
                    }
                else:
                    guard_z = 2.6 if flank_z < 0 else -2.6
                    directives[ally["id"]] = {
                        "role": "GUARDIAN",
                        "waypoint": [round(own_bx * 0.74, 1), guard_z],
                        "aggression": 0.5,
                        "thought": "Anchoring base & conserving ammo",
                    }

        if ammo_advantage:
            team_plan = f"Ammo Advantage Blitz ({us_ammo} vs {enemy_ammo} cells)"
            comms = f"Enemies running dry ({enemy_ammo} left)! {alive_sorted[0]['id']} & {alive_sorted[1]['id']} rush pedestal!"
        elif resupplied_ids:
            team_plan = f"Ammo Rotation + {lane_name} Pressure"
            comms = f"{' & '.join(resupplied_ids)} rotating to resupply while squad holds {lane_name.lower()} lane."
        else:
            team_plan = f"All-Out Blitz via {lane_name} Flank" if all_out else f"{lane_name} Pincer + Depot Control"
            comms = (
                f"Final push! Double-flank {lane_name.lower()} & overwhelm pedestal!"
                if all_out
                else f"{alive_sorted[0]['id']} flank {lane_name.lower()}, {alive_sorted[1]['id']} contest mid depots, {alive_sorted[2]['id']} anchor base."
            )
        return {"team_plan": team_plan, "comms": comms, "directives": directives}

    def coach_between_rounds(
        self, team: str, round_summary: Dict[str, Any], current_focus: Dict[str, float]
    ) -> Tuple[Dict[str, float], str]:
        """Between-round System-2 meta-coach adjusting RL reward weights."""
        enemy = "amber" if team == "blue" else "blue"
        us_stats = round_summary["teams"][team]
        en_stats = round_summary["teams"][enemy]
        new_focus = dict(current_focus)

        if us_stats["captures"] < en_stats["captures"]:
            if us_stats["deaths"] > us_stats["kills"] + 2:
                new_focus["survival"] = min(1.45, round(new_focus["survival"] + 0.15, 2))
                note = "Too many casualties last round — boosting RL cover/dodge survival weight."
            else:
                new_focus["flag_progress"] = min(1.5, round(new_focus["flag_progress"] + 0.18, 2))
                note = "Outscored on objectives — increasing RL flag-sprint priority."
        elif us_stats["captures"] == 0 and en_stats["captures"] == 0:
            new_focus["combat"] = min(1.4, round(new_focus["combat"] + 0.12, 2))
            new_focus["flag_progress"] = min(1.45, round(new_focus["flag_progress"] + 0.12, 2))
            note = "Stalemate round — raising aggression & flag capture reward shaping."
        else:
            # Winning: slightly rebalance toward 1.1 baseline
            for k in new_focus:
                new_focus[k] = round(0.85 * new_focus[k] + 0.15 * 1.1, 2)
            note = "Strong round victory — maintaining balanced RL tactical policy weights."

        return new_focus, note
