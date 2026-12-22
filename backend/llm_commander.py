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
Exploit manpower & respawn_in timers: launch a Power-Play flag blitz whenever enemies are respawning for >=3.5s (3v2/3v1); anchor base defense when shorthanded (1v3/2v3) until allies respawn.
Manage finite ammo: stagger rotations (max 2 resupplying, split depots) so offense/defense never stalls empty, and blitz when enemies run dry.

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


def build_system_prompt(snapshot: Dict[str, Any]) -> str:
    """Build a system prompt parameterized by the snapshot's arena layout and team size."""
    arena = snapshot.get("arena") or {}
    half_w = float(arena.get("half_w", 24.0))
    half_d = float(arena.get("half_d", 16.0))
    team_size = int(arena.get("team_size", max(1, len(snapshot.get("allies", [])) or 3)))
    own_base = arena.get("own_base")
    enemy_base = arena.get("enemy_base")
    if own_base and enemy_base:
        team = snapshot.get("team", "blue")
        blue_base = own_base if team == "blue" else enemy_base
        amber_base = enemy_base if team == "blue" else own_base
    else:
        blue_base = [-round(half_w * (20.0 / 24.0), 1), 0.0]
        amber_base = [round(half_w * (20.0 / 24.0), 1), 0.0]

    pads = snapshot.get("pads", [])
    boosts = [p["pos"] for p in pads if p.get("kind") == "boost"]
    repairs = [p["pos"] for p in pads if p.get("kind") == "repair"]
    depots = [p["pos"] for p in pads if p.get("kind") == "ammo"]
    max_resupply = 2 if team_size <= 3 else max(2, team_size // 2)

    return f"""You are the System-2 Strategic Commander for a {team_size}-agent 3D Capture-the-Flag team.
Your fast System-1 RL controllers handle 25Hz dodging, aiming, and wall avoidance around your waypoints.
Arena bounds: X in [{-half_w:g}, {half_w:g}], Z in [{-half_d:g}, {half_d:g}]. Blue base={blue_base}, Amber base={amber_base}.
Boost pads at {boosts}. Repair pads at {repairs}. Ammo Depots (+4 cells) at {depots}.
Capture rule: Bring enemy_flag to your home base WHILE our_flag is at_base. Touching our dropped flag returns it instantly.
Exploit manpower & respawn_in timers: launch a Power-Play flag blitz whenever enemies are respawning for >=3.5s; anchor base defense when shorthanded until allies respawn.
Manage finite ammo: stagger rotations (max {max_resupply} resupplying, split depots) so offense/defense never stalls empty, and blitz when enemies run dry.

Respond ONLY with valid JSON matching this schema:
{{
  "team_plan": "Short 6-12 word tactical callout",
  "comms": "Punchy in-character squad radio order (max 90 chars)",
  "directives": {{
    "<AGENT_ID>": {{
      "role": "STRIKER|INTERCEPTOR|GUARDIAN|SCAVENGER",
      "waypoint": [x, z],
      "aggression": 0.1 to 1.0,
      "thought": "Short 3-6 word bubble text"
    }}
  }}
}}"""


@dataclass
class CommanderConfig:
    provider: str = "tactical"  # "tactical" | "gemini" | "openai" | "ollama"
    model: str = ""
    api_key: str = ""
    base_url: str = ""
    timeout_sec: float = 12.0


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
        self._neural_cmd: Any = None

    def _get_neural_commander(self, ckpt_path: str = "") -> Any:
        from .neural_commander import NeuralCommander

        path = ckpt_path.strip() or os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "checkpoints",
            "neural_commander.pt",
        )
        if self._neural_cmd is None or getattr(self._neural_cmd, "checkpoint_path", None) != path:
            self._neural_cmd = NeuralCommander(checkpoint_path=path)
        return self._neural_cmd

    def configure_team(
        self,
        team: str,
        provider: str,
        model: str = "",
        api_key: str = "",
        base_url: str = "",
        timeout_sec: Optional[float] = None,
    ) -> CommanderConfig:
        cfg = self.configs[team]
        cfg.provider = provider.lower().strip()
        if model is not None:
            cfg.model = model.strip()
        if api_key:
            cfg.api_key = api_key.strip()
        if base_url is not None:
            cfg.base_url = base_url.strip()
        if timeout_sec is not None:
            cfg.timeout_sec = float(timeout_sec)
        return cfg

    def get_public_config(self, team: str) -> Dict[str, Any]:
        cfg = self.configs[team]
        env_has_key = bool(
            (cfg.provider == "gemini" and os.environ.get("GEMINI_API_KEY"))
            or (cfg.provider == "openai" and os.environ.get("OPENAI_API_KEY"))
            or (cfg.provider in ("ollama", "ollama_decision") and os.environ.get("OLLAMA_API_KEY"))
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
        if provider == "ollama_decision":
            return "clef-2"
        if provider == "ollama":
            return "gemma4:31b" if has_key else "llama3.2"
        if provider == "neural":
            return "aegis-cmd-5.5m"
        return "tactical-utility-v2"

    @staticmethod
    def _is_decision_model(model: str) -> bool:
        m = model.strip().lower()
        return m.startswith(("clef", "nimble", "tev1", "d1"))

    @staticmethod
    def _normalize_ollama_model(model: str, is_cloud: bool) -> str:
        m = model.strip()
        if is_cloud:
            if m.lower() in ("gemma4", "gemma4:cloud", "gemma4:latest"):
                return "gemma4:31b"
            if m.endswith(":cloud"):
                m = m[:-6]
            elif m.endswith("-cloud"):
                m = m[:-6]
            if m.lower() == "gemma4":
                return "gemma4:31b"
        return m

    def _build_systemone_request(self, model: str, snapshot: Dict[str, Any]) -> Dict[str, Any]:
        team = snapshot["team"]
        arena = snapshot.get("arena") or {}
        half_w = float(arena.get("half_w", 24.0))
        half_d = float(arena.get("half_d", 16.0))
        base_x_default = round(half_w * (20.0 / 24.0), 1)
        own_base = list(arena.get("own_base") or ([-base_x_default, 0.0] if team == "blue" else [base_x_default, 0.0]))
        enemy_base = list(arena.get("enemy_base") or ([base_x_default, 0.0] if team == "blue" else [-base_x_default, 0.0]))

        allies = snapshot.get("allies", [])
        enemies = snapshot.get("enemies", [])
        alive_allies = [a for a in allies if a.get("alive")]
        alive_enemies = [e for e in enemies if e.get("alive")]
        long_down_enemies = [e["id"] for e in enemies if not e.get("alive") and e.get("respawn_in", 0.0) >= 3.5]
        long_down_allies = [a["id"] for a in allies if not a.get("alive") and a.get("respawn_in", 0.0) >= 3.0]

        pads = snapshot.get("pads", [])
        ready_pads = {
            kind: [{"id": p["id"], "pos": p["pos"]} for p in pads if p.get("kind") == kind and p.get("ready")]
            for kind in ("boost", "repair", "ammo")
        }

        state: Dict[str, Any] = {
            "team": team,
            "time_left_sec": snapshot.get("time_left_sec", 0.0),
            "score": snapshot.get("score", {}),
            "arena": {
                "half_w": half_w,
                "half_d": half_d,
                "own_base": own_base,
                "enemy_base": enemy_base,
            },
            "manpower": {
                "us_alive": len(alive_allies),
                "enemy_alive": len(alive_enemies),
                "long_down_enemies": long_down_enemies,
                "long_down_allies": long_down_allies,
            },
            "our_flag": snapshot.get("our_flag", {}),
            "enemy_flag": snapshot.get("enemy_flag", {}),
            "allies": allies,
            "enemies": enemies,
            "ready_pads": ready_pads,
        }

        order_criteria = {
            "dive_enemy_flag": "STRIKER: Attack enemy flag pedestal directly (or sprint home if carrying)",
            "flank_north": "STRIKER: Flank via North lane / north boost pad toward enemy base",
            "flank_south": "STRIKER: Flank via South lane / south boost pad toward enemy base",
            "hunt_our_flag": "INTERCEPTOR: Hunt our stolen/dropped flag and eliminate enemy carrier",
            "cutoff_enemy_base": "INTERCEPTOR: Cut off escape lane between mid and enemy base",
            "contest_mid_north": "INTERCEPTOR: Screen North-mid lane and contest mid/wing depots",
            "contest_mid_south": "INTERCEPTOR: Screen South-mid lane and contest mid/wing depots",
            "escort_carrier": "GUARDIAN: Screen pursuers off our flag carrier or guard sheltered carrier",
            "anchor_base": "GUARDIAN: Defend home base pedestal and watch our flag",
            "resupply_ammo": "SCAVENGER: Reload at an ammo depot or home base (ammo <= 1)",
            "grab_repair": "SCAVENGER: Grab a ready repair pad (hp < 50)",
        }

        questions: Dict[str, Any] = {
            "team_play": {
                "type": "choice",
                "instructions": (
                    "Pick the single best macro Capture-the-Flag play for our team right now. "
                    "Remember: scoring requires our_flag at_base while bringing enemy_flag to own_base."
                ),
                "criteria": {
                    "power_play_blitz": "We have a manpower advantage (enemies respawning) — blitz enemy flag",
                    "shorthanded_hold": "We are outnumbered while allies respawn — defend home base",
                    "escort_sprint": "Ally carries enemy flag and our flag is at base — escort home to score",
                    "standoff_hunt": "Both flags are taken — shelter our carrier and hunt enemy carrier",
                    "emergency_recovery": "Our flag is stolen or dropped — collapse to recover it",
                    "north_pincer": "Even strength — push enemy flag via North flank and contest mid",
                    "south_pincer": "Even strength — push enemy flag via South flank and contest mid",
                },
            },
            "tempo": {
                "type": "score",
                "instructions": "Rate the optimal aggression tempo for our squad given manpower, ammo, score, and clock.",
                "criteria": [
                    "Cautious base hold conserving ammo",
                    "Balanced lane control",
                    "Assertive flank push",
                    "All-out maximum aggression blitz",
                ],
            },
        }

        for a in allies:
            aid = a["id"]
            questions[f"order_{aid}"] = {
                "type": "choice",
                "instructions": (
                    f"Best order for {aid} (alive={a.get('alive')}, hp={a.get('hp')}, "
                    f"ammo={a.get('ammo')}/{a.get('max_ammo', 6)}, carrying_flag={a.get('carrying_flag')}, "
                    f"pos={a.get('pos')})?"
                ),
                "criteria": order_criteria,
            }

        return {"model": model, "state": state, "questions": questions}

    def _decode_systemone_response(self, data: Dict[str, Any], snapshot: Dict[str, Any]) -> Dict[str, Any]:
        answers = data.get("answers")
        if not isinstance(answers, dict) or not answers:
            raise ValueError("System One response missing answers dict")

        team = snapshot["team"]
        arena = snapshot.get("arena") or {}
        half_w = float(arena.get("half_w", 24.0))
        half_d = float(arena.get("half_d", 16.0))
        base_x_default = round(half_w * (20.0 / 24.0), 1)
        own_base = arena.get("own_base")
        enemy_base = arena.get("enemy_base")
        own_bx = float(own_base[0]) if own_base else (-base_x_default if team == "blue" else base_x_default)
        enemy_bx = float(enemy_base[0]) if enemy_base else (base_x_default if team == "blue" else -base_x_default)
        sign = 1.0 if team == "blue" else -1.0

        allies = snapshot.get("allies", [])
        our_flag = snapshot.get("our_flag", {"status": "at_base", "pos": [own_bx, 0.0]})
        enemy_flag = snapshot.get("enemy_flag", {"status": "at_base", "pos": [enemy_bx, 0.0]})
        pads = snapshot.get("pads", [])
        ready_boosts = [p for p in pads if p.get("kind") == "boost" and p.get("ready")]
        ready_repairs = [p for p in pads if p.get("kind") == "repair" and p.get("ready")]
        ready_depots = [p for p in pads if p.get("kind") == "ammo" and p.get("ready")]
        our_carrier = next((a for a in allies if a.get("carrying_flag") and a.get("alive")), None)

        play_ans = answers.get("team_play") or {}
        team_play = str(play_ans.get("choice", "north_pincer"))
        play_conf = float(play_ans.get("confidence", 0.0) or 0.0)

        tempo_ans = answers.get("tempo") or {}
        try:
            tempo_score = float(tempo_ans.get("score", 1.5))
        except (TypeError, ValueError):
            tempo_score = 1.5
        tempo_score = max(0.0, min(3.0, tempo_score))
        base_aggr = max(0.35, min(0.96, 0.45 + 0.16 * tempo_score))

        def clamp_wp(wx: float, wz: float) -> List[float]:
            return [
                round(max(-half_w + 1.5, min(half_w - 1.5, wx)), 1),
                round(max(-half_d + 1.5, min(half_d - 1.5, wz)), 1),
            ]

        def dist(p1: List[float], p2: Tuple[float, float]) -> float:
            return math.hypot(p1[0] - p2[0], p1[1] - p2[1])

        def stagger_z(count: int, base_z: float, step: float = 2.8) -> float:
            if count == 0:
                return base_z
            ring = (count + 1) // 2
            offset = ring * step * (1.0 if count % 2 == 1 else -1.0)
            return max(-half_d + 2.2, min(half_d - 2.2, base_z + offset))

        play_titles = {
            "power_play_blitz": "Power Play Blitz",
            "shorthanded_hold": "Shorthanded Hold",
            "escort_sprint": "Escort Sprint",
            "standoff_hunt": "Standoff Hunt",
            "emergency_recovery": "Emergency Recovery",
            "north_pincer": "North Pincer",
            "south_pincer": "South Pincer",
        }
        play_title = play_titles.get(team_play, team_play.replace("_", " ").title())

        claimed_depots: set[str] = set()
        choice_counts: Dict[str, int] = {}
        role_counts: Dict[str, int] = {"STRIKER": 0, "INTERCEPTOR": 0, "GUARDIAN": 0, "SCAVENGER": 0}
        order_confs: List[float] = []
        directives: Dict[str, Dict[str, Any]] = {}

        for a in allies:
            aid = a["id"]
            ans = answers.get(f"order_{aid}") or {}
            choice = str(ans.get("choice", "anchor_base"))
            conf = float(ans.get("confidence", 0.0) or 0.0)
            order_confs.append(conf)
            idx_for_choice = choice_counts.get(choice, 0)
            choice_counts[choice] = idx_for_choice + 1

            pos = a.get("pos", [own_bx, 0.0])
            role = "GUARDIAN"
            wp = [own_bx * 0.75, 0.0]
            aggr = base_aggr
            thought = f"{choice.replace('_', ' ')} ({conf:.0%})"

            # Protect objective carrier rules regardless of individual order noise
            if a.get("carrying_flag") and a.get("alive"):
                if our_flag.get("status") == "at_base":
                    role = "STRIKER"
                    wp = [own_bx, 0.0]
                    aggr = max(0.55, base_aggr)
                    thought = "Clef-2: Sprint flag home!"
                elif team_play == "standoff_hunt":
                    shelter_z = -(half_d * 0.2625) if pos[1] < 0 else (half_d * 0.2625)
                    role = "GUARDIAN"
                    wp = [own_bx * 0.84, shelter_z]
                    aggr = 0.35
                    thought = "Clef-2: Shelter carrier at base"
                else:
                    role = "STRIKER"
                    wp = [own_bx, 0.0]
                    aggr = max(0.5, base_aggr)
                    thought = "Clef-2: Carry flag home"
            elif choice == "resupply_ammo":
                role = "SCAVENGER"
                unclaimed = [p for p in ready_depots if p["id"] not in claimed_depots]
                if unclaimed:
                    dep = min(unclaimed, key=lambda p: dist(pos, (p["pos"][0], p["pos"][1])))
                    claimed_depots.add(dep["id"])
                    wp = [dep["pos"][0], dep["pos"][1]]
                    thought = f"Ammo -> {dep['id']} ({conf:.0%})"
                else:
                    wp = [own_bx * 0.92, stagger_z(idx_for_choice, 0.0, 1.8)]
                    thought = f"Ammo -> Base reload ({conf:.0%})"
                aggr = min(aggr, 0.45)
            elif choice == "grab_repair":
                role = "SCAVENGER"
                if ready_repairs:
                    rep = min(ready_repairs, key=lambda p: dist(pos, (p["pos"][0], p["pos"][1])))
                    wp = [rep["pos"][0], rep["pos"][1]]
                    thought = f"Repair -> {rep['id']} ({conf:.0%})"
                else:
                    wp = [own_bx * 0.80, 0.0]
                    thought = f"Low HP -> base cover ({conf:.0%})"
                aggr = min(aggr, 0.45)
            elif choice == "dive_enemy_flag":
                role = "STRIKER"
                efp = enemy_flag.get("pos", [enemy_bx, 0.0])
                wp = [efp[0], stagger_z(idx_for_choice, efp[1], 2.2)]
                aggr = max(base_aggr, 0.82)
                thought = f"Dive enemy flag ({conf:.0%})"
            elif choice in ("flank_north", "flank_south"):
                role = "STRIKER"
                z_sign = -1.0 if choice == "flank_north" else 1.0
                side_boosts = [p for p in ready_boosts if (p["pos"][1] < 0) == (z_sign < 0)]
                if (
                    idx_for_choice == 0
                    and a.get("alive")
                    and not a.get("boosted")
                    and (pos[0] * sign) < 2.0
                    and side_boosts
                ):
                    bp = side_boosts[0]
                    wp = [bp["pos"][0], bp["pos"][1]]
                    thought = f"{'North' if z_sign < 0 else 'South'} boost flank ({conf:.0%})"
                else:
                    wp = [enemy_bx * 0.82, stagger_z(idx_for_choice, z_sign * half_d * 0.72, 2.8)]
                    thought = f"Flank {'north' if z_sign < 0 else 'south'} ({conf:.0%})"
                aggr = max(base_aggr, 0.80)
            elif choice == "hunt_our_flag":
                role = "INTERCEPTOR"
                ofp = our_flag.get("pos", [own_bx, 0.0])
                lead_x = ofp[0] * 0.8 + enemy_bx * 0.2 if "carried" in str(our_flag.get("status", "")) else ofp[0]
                wp = [lead_x, stagger_z(idx_for_choice, ofp[1], 2.2)]
                aggr = max(base_aggr, 0.88)
                thought = f"Hunt our flag ({conf:.0%})"
            elif choice == "cutoff_enemy_base":
                role = "INTERCEPTOR"
                ofp = our_flag.get("pos", [own_bx, 0.0])
                wp = [(ofp[0] + enemy_bx) * 0.5, stagger_z(idx_for_choice, ofp[1] * 0.45, 3.2)]
                aggr = max(base_aggr, 0.84)
                thought = f"Cutoff enemy base ({conf:.0%})"
            elif choice in ("contest_mid_north", "contest_mid_south"):
                role = "INTERCEPTOR"
                z_sign = -1.0 if choice == "contest_mid_north" else 1.0
                wp = [sign * half_w * 0.28, stagger_z(idx_for_choice, z_sign * half_d * 0.42, 3.4)]
                aggr = max(base_aggr, 0.72)
                thought = f"Mid {'N' if z_sign < 0 else 'S'} screen ({conf:.0%})"
            elif choice == "escort_carrier":
                role = "GUARDIAN"
                if our_carrier:
                    cp = our_carrier.get("pos", [own_bx, 0.0])
                    wp = [cp[0] + sign * 3.5, stagger_z(idx_for_choice, cp[1], 2.4)]
                    thought = f"Escort {our_carrier['id']} ({conf:.0%})"
                else:
                    wp = [own_bx * 0.65, stagger_z(idx_for_choice, 0.0, 2.8)]
                    thought = f"Screen carrier lane ({conf:.0%})"
                aggr = max(0.65, base_aggr)
            else:  # anchor_base
                role = "GUARDIAN"
                base_gz = half_d * 0.18 * (1.0 if idx_for_choice % 2 == 0 else -1.0)
                wp = [own_bx * 0.75, stagger_z(idx_for_choice // 2, base_gz, 3.2)]
                aggr = min(base_aggr, 0.62)
                thought = f"Anchor home base ({conf:.0%})"

            role_counts[role] += 1
            directives[aid] = {
                "role": role,
                "waypoint": clamp_wp(wp[0], wp[1]),
                "aggression": round(aggr, 2),
                "thought": thought[:72],
            }

        avg_ord_conf = (sum(order_confs) / len(order_confs)) if order_confs else 0.0
        team_plan = f"Clef-2 {play_title} ({play_conf:.0%})"
        comms = (
            f"{play_title}: {role_counts['STRIKER']}S {role_counts['INTERCEPTOR']}I "
            f"{role_counts['GUARDIAN']}G {role_counts['SCAVENGER']}R | tempo {tempo_score:.1f}/3"
        )[:90]

        return {
            "team_plan": team_plan,
            "comms": comms,
            "directives": directives,
            "decision_meta": {
                "team_play": team_play,
                "play_confidence": round(play_conf, 4),
                "tempo": round(tempo_score, 3),
                "avg_order_confidence": round(avg_ord_conf, 4),
                "role_counts": role_counts,
                "usage": data.get("usage", {}),
            },
        }

    async def decide(self, snapshot: Dict[str, Any]) -> Dict[str, Any]:
        team = snapshot["team"]
        cfg = self.configs[team]
        t0 = time.perf_counter()

        if cfg.provider == "neural":
            try:
                nc = self._get_neural_commander(cfg.base_url)
                if not nc.loaded:
                    raise FileNotFoundError(f"Missing neural commander checkpoint: {nc.checkpoint_path}")
                return nc.decide_sync(snapshot)
            except Exception as exc:
                fallback = self._tactical_utility_brain(snapshot)
                fallback["source"] = f"tactical (fallback: {type(exc).__name__})"
                fallback["latency_ms"] = round((time.perf_counter() - t0) * 1000)
                return fallback

        if cfg.provider != "tactical":
            try:
                llm_plan = await self._call_external_llm(cfg, snapshot)
                if isinstance(llm_plan, dict) and isinstance(llm_plan.get("directives"), dict):
                    has_key = bool(cfg.api_key or os.environ.get("OLLAMA_API_KEY"))
                    used_model = cfg.model or self._default_model(cfg.provider, has_key=has_key)
                    source_prefix = cfg.provider
                    if cfg.provider in ("ollama", "ollama_decision"):
                        raw_base = (cfg.base_url or os.environ.get("OLLAMA_BASE_URL", "")).strip().rstrip("/")
                        if not raw_base:
                            raw_base = "https://ollama.com" if has_key else "http://localhost:11434"
                        used_model = self._normalize_ollama_model(used_model, is_cloud="ollama.com" in raw_base)
                        if cfg.provider == "ollama_decision" or self._is_decision_model(used_model):
                            source_prefix = "ollama-decision"
                    llm_plan["source"] = f"{source_prefix}:{used_model}"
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
        system_prompt = build_system_prompt(snapshot)
        user_msg = "Current CTF tactical snapshot:\n" + json.dumps(snapshot, separators=(",", ":"))

        async with httpx.AsyncClient(timeout=cfg.timeout_sec) as client:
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
                        "system_instruction": {"parts": [{"text": system_prompt}]},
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
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_msg},
                        ],
                    },
                )
                resp.raise_for_status()
                raw_text = resp.json()["choices"][0]["message"]["content"]
                return self._extract_json(raw_text)

            if cfg.provider in ("ollama", "ollama_decision"):
                key = cfg.api_key or os.environ.get("OLLAMA_API_KEY", "")
                raw_base = (cfg.base_url or os.environ.get("OLLAMA_BASE_URL", "")).strip().rstrip("/")
                if not raw_base:
                    raw_base = "https://ollama.com" if key else "http://localhost:11434"
                if raw_base.endswith("/api"):
                    raw_base = raw_base[:-4]
                is_cloud = "ollama.com" in raw_base
                raw_model = (
                    cfg.model
                    or os.environ.get("OLLAMA_MODEL", "")
                    or self._default_model(cfg.provider, has_key=bool(key) or is_cloud)
                )
                model = self._normalize_ollama_model(raw_model, is_cloud=is_cloud)

                headers = {"Content-Type": "application/json"}
                if key:
                    headers["Authorization"] = f"Bearer {key}"

                if cfg.provider == "ollama_decision" or self._is_decision_model(model):
                    payload = self._build_systemone_request(model, snapshot)
                    resp = await client.post(
                        f"{raw_base}/v1/systemone",
                        headers=headers,
                        json=payload,
                    )
                    resp.raise_for_status()
                    return self._decode_systemone_response(resp.json(), snapshot)

                payload = {
                    "model": model,
                    "stream": False,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_msg},
                    ],
                }
                if is_cloud:
                    payload["think"] = False
                else:
                    payload["format"] = "json"

                resp = await client.post(
                    f"{raw_base}/api/chat",
                    headers=headers,
                    json=payload,
                )
                resp.raise_for_status()
                msg = resp.json().get("message") or {}
                raw_text = msg.get("content") or msg.get("thinking") or ""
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
        """Fast competitive utility strategist covering standoffs, escorts, power plays, and sustain."""
        team = snapshot["team"]
        arena = snapshot.get("arena") or {}
        half_w = float(arena.get("half_w", 24.0))
        half_d = float(arena.get("half_d", 16.0))
        own_base = arena.get("own_base")
        enemy_base = arena.get("enemy_base")
        base_x_default = round(half_w * (20.0 / 24.0), 1)
        own_bx = float(own_base[0]) if own_base else (-base_x_default if team == "blue" else base_x_default)
        enemy_bx = float(enemy_base[0]) if enemy_base else (base_x_default if team == "blue" else -base_x_default)
        sign = 1.0 if team == "blue" else -1.0

        allies = snapshot["allies"]
        enemies = snapshot["enemies"]
        our_flag = snapshot["our_flag"]
        enemy_flag = snapshot["enemy_flag"]
        pads = snapshot["pads"]
        time_left = snapshot["time_left_sec"]
        score_diff = snapshot["score"]["us"] - snapshot["score"]["enemy"]
        is_large = len(allies) >= 4

        self._phase_counter[team] = (self._phase_counter[team] + 1) % 6
        flank_mag = round(half_d * 0.8625, 1)  # 13.8 at half_d=16, 20.7 at half_d=24
        flank_z = -flank_mag if (self._phase_counter[team] % 2 == 0) else flank_mag
        guard_mag = round(half_d * 0.1625, 1)  # 2.6 at half_d=16, 3.9 at half_d=24
        guard_z = guard_mag if flank_z < 0 else -guard_mag

        alive_allies = [a for a in allies if a["alive"]]
        alive_enemies = [e for e in enemies if e["alive"]]
        man_diff = len(alive_allies) - len(alive_enemies)
        long_down_enemies = [
            e for e in enemies if not e["alive"] and e.get("respawn_in", 0.0) >= 3.5
        ]
        long_down_allies = [
            a for a in allies if not a["alive"] and a.get("respawn_in", 0.0) >= 3.0
        ]

        our_carrier = next((a for a in allies if a["carrying_flag"] and a["alive"]), None)
        enemy_carrier = next((e for e in enemies if e["carrying_flag"] and e["alive"]), None)

        ready_repairs = [p for p in pads if p["kind"] == "repair" and p["ready"]]
        ready_boosts = [p for p in pads if p["kind"] == "boost" and p["ready"]]
        ready_depots = [p for p in pads if p["kind"] == "ammo" and p["ready"]]

        directives: Dict[str, Dict[str, Any]] = {}

        def clamp_wp(wx: float, wz: float) -> List[float]:
            return [
                round(max(-half_w + 1.5, min(half_w - 1.5, wx)), 1),
                round(max(-half_d + 1.5, min(half_d - 1.5, wz)), 1),
            ]

        def stagger_z(idx: int, base_z: float, step: float = 2.8) -> float:
            if idx == 0:
                return base_z
            ring = (idx + 1) // 2
            offset = ring * step * (1.0 if idx % 2 == 1 else -1.0)
            return max(-half_d + 2.2, min(half_d - 2.2, base_z + offset))

        def finalize(team_plan: str, comms: str) -> Dict[str, Any]:
            for ally in allies:
                if ally["id"] not in directives:
                    directives[ally["id"]] = {
                        "role": "GUARDIAN",
                        "waypoint": clamp_wp(own_bx * 0.78, 0.0),
                        "aggression": 0.55,
                        "thought": "Holding formation",
                    }
                else:
                    wp = directives[ally["id"]]["waypoint"]
                    directives[ally["id"]]["waypoint"] = clamp_wp(wp[0], wp[1])
            return {"team_plan": team_plan, "comms": comms[:90], "directives": directives}

        def dist(p1: List[float], p2: Tuple[float, float]) -> float:
            return math.hypot(p1[0] - p2[0], p1[1] - p2[1])

        def claim_ammo_target(ally: Dict[str, Any], claimed: set[str]) -> Tuple[List[float], str]:
            unclaimed = [p for p in ready_depots if p["id"] not in claimed]
            if unclaimed:
                dep = min(unclaimed, key=lambda p: dist(ally["pos"], (p["pos"][0], p["pos"][1])))
                claimed.add(dep["id"])
                return [dep["pos"][0], dep["pos"][1]], f"Low ammo ({ally.get('ammo', 0)}/{ally.get('max_ammo', 6)}) -> Mid Depot"
            return [round(own_bx * 0.92, 1), 0.0], f"Dry ({ally.get('ammo', 0)}/{ally.get('max_ammo', 6)}) -> Base Reload"

        # CASE 1: STANDOFF — Both teams hold each other's flags!
        if our_carrier and not (our_flag["status"] == "at_base"):
            team_plan = "Standoff Protocol: Shelter carrier & hunt our stolen flag"
            target_pt = tuple(our_flag["pos"])
            if enemy_carrier:
                target_pt = (
                    enemy_carrier["pos"][0] * 0.75 + enemy_bx * 0.25,
                    enemy_carrier["pos"][1],
                )

            shelter_z = -(half_d * 0.2625) if our_carrier["pos"][1] < 0 else (half_d * 0.2625)
            directives[our_carrier["id"]] = {
                "role": "GUARDIAN",
                "waypoint": [round(own_bx * 0.84, 1), round(shelter_z, 1)],
                "aggression": 0.35,
                "thought": "Sheltering enemy flag behind base cover",
            }
            others = sorted(
                (a for a in allies if a["id"] != our_carrier["id"]),
                key=lambda a: (not a["alive"], dist(a["pos"], target_pt)),
            )
            hunter_count = 1 if len(others) <= 2 else 2
            cutoff_count = len(others) - hunter_count if len(others) <= 2 else min(2, max(1, len(others) - hunter_count))
            for idx, ally in enumerate(others):
                if idx < hunter_count:
                    directives[ally["id"]] = {
                        "role": "INTERCEPTOR",
                        "waypoint": [target_pt[0], stagger_z(idx, target_pt[1], 2.2)],
                        "aggression": 0.96,
                        "thought": "Hunting stolen flag to unlock capture!",
                    }
                elif idx < hunter_count + cutoff_count:
                    c_idx = idx - hunter_count
                    lane_z = 0.0 if cutoff_count == 1 else stagger_z(c_idx, guard_z if c_idx == 0 else -guard_z, 2.5)
                    directives[ally["id"]] = {
                        "role": "INTERCEPTOR",
                        "waypoint": [target_pt[0] * 0.5 + enemy_bx * 0.35, lane_z],
                        "aggression": 0.88,
                        "thought": "Cutting off enemy carrier lane",
                    }
                else:
                    g_idx = idx - hunter_count - cutoff_count
                    directives[ally["id"]] = {
                        "role": "GUARDIAN",
                        "waypoint": [own_bx * 0.82, stagger_z(g_idx, -shelter_z * 0.7, 3.0)],
                        "aggression": 0.45,
                        "thought": f"Guarding sheltered carrier {our_carrier['id']}",
                    }
            comms = f"{our_carrier['id']} hold cover at base! Squad hunt our flag now!"
            return finalize(team_plan, comms)

        # CASE 2: ESCORT RUN — We carry enemy flag and our flag is safe at home!
        if our_carrier and our_flag["status"] == "at_base":
            team_plan = "Escort Sprint: Clear home pedestal for immediate score"
            directives[our_carrier["id"]] = {
                "role": "STRIKER",
                "waypoint": [own_bx, 0.0],
                "aggression": 0.55,
                "thought": "Sprinting flag home to score!",
            }
            carrier_pt = (our_carrier["pos"][0], our_carrier["pos"][1])
            others = sorted(
                (a for a in allies if a["id"] != our_carrier["id"]),
                key=lambda a: (not a["alive"], dist(a["pos"], carrier_pt)),
            )
            screen_count = 1 if len(others) <= 2 else 2
            home_guard_count = len(others) - screen_count if len(others) <= 2 else min(2, max(1, len(others) - screen_count))
            for idx, ally in enumerate(others):
                if idx < screen_count:
                    escort_x = max(-half_w + 2.0, min(half_w - 2.0, our_carrier["pos"][0] + sign * 3.5))
                    escort_z = our_carrier["pos"][1] if screen_count == 1 else stagger_z(idx, our_carrier["pos"][1], 2.4)
                    directives[ally["id"]] = {
                        "role": "GUARDIAN",
                        "waypoint": [escort_x, escort_z],
                        "aggression": 0.85,
                        "thought": f"Screening pursuers off {our_carrier['id']}",
                    }
                elif idx < screen_count + home_guard_count:
                    h_idx = idx - screen_count
                    directives[ally["id"]] = {
                        "role": "INTERCEPTOR",
                        "waypoint": [own_bx * 0.65, 0.0 if home_guard_count == 1 else (guard_z if h_idx == 0 else -guard_z)],
                        "aggression": 0.8,
                        "thought": "Securing capture zone approach",
                    }
                else:
                    r_idx = idx - screen_count - home_guard_count
                    directives[ally["id"]] = {
                        "role": "INTERCEPTOR",
                        "waypoint": [sign * (half_w * 0.28), stagger_z(r_idx, -flank_z * 0.4, 4.2)],
                        "aggression": 0.88,
                        "thought": "Harassing mid lane during escort",
                    }
            comms = f"Escort {our_carrier['id']} straight to pedestal — flag is home!"
            return finalize(team_plan, comms)

        # CASE 3: EMERGENCY RECOVERY — Our flag is dropped or carried by enemy!
        if our_flag["status"] != "at_base":
            flag_pt = (our_flag["pos"][0], our_flag["pos"][1])
            sorted_allies = sorted(
                allies, key=lambda a: (not a["alive"], dist(a["pos"], flag_pt))
            )
            team_plan = "Emergency Recovery: Pincer enemy carrier & counter-steal"
            shorthanded_recovery = len(alive_allies) <= 2
            collapse_count = 1 if not is_large else 2
            block_count = 1 if not is_large else 2
            for idx, ally in enumerate(sorted_allies):
                if idx < collapse_count:
                    directives[ally["id"]] = {
                        "role": "INTERCEPTOR",
                        "waypoint": [flag_pt[0], stagger_z(idx, flag_pt[1], 2.0)],
                        "aggression": 0.95,
                        "thought": "Recovering our flag!",
                    }
                elif idx < collapse_count + block_count:
                    b_idx = idx - collapse_count
                    cutoff_x = (flag_pt[0] + enemy_bx) * 0.5
                    cutoff_z = flag_pt[1] * 0.5 if block_count == 1 else stagger_z(b_idx, flag_pt[1] * 0.45, 3.6)
                    directives[ally["id"]] = {
                        "role": "INTERCEPTOR",
                        "waypoint": [cutoff_x, cutoff_z],
                        "aggression": 0.92,
                        "thought": "Blocking enemy base entry",
                    }
                elif shorthanded_recovery:
                    directives[ally["id"]] = {
                        "role": "INTERCEPTOR",
                        "waypoint": [flag_pt[0], flag_pt[1]],
                        "aggression": 0.85,
                        "thought": "Respawning to reinforce flag recovery",
                    }
                else:
                    c_idx = idx - collapse_count - block_count
                    stagger_flank = 0.0 if c_idx == 0 else ((-1.0 if c_idx % 2 == 1 else 1.0) * half_d * 0.42)
                    directives[ally["id"]] = {
                        "role": "STRIKER",
                        "waypoint": [enemy_flag["pos"][0], enemy_flag["pos"][1] + stagger_flank],
                        "aggression": 0.88,
                        "thought": "Counter-pulling enemy flag to deny capture",
                    }
            lead_ids = f"{sorted_allies[0]['id']} & {sorted_allies[1]['id']}" if len(sorted_allies) >= 2 else sorted_allies[0]["id"]
            if shorthanded_recovery or len(sorted_allies) < 3:
                comms = f"Shorthanded! {lead_ids} collapse on our flag!"
            else:
                comms = f"{lead_ids} collapse on our flag! {sorted_allies[2]['id']} counter-pull!"
            return finalize(team_plan, comms)

        # CASE 4: NEUTRAL / OFFENSIVE STATE (power plays, shorthanded defense, staggered ammo)
        all_out = (time_left < 28.0 and score_diff <= 0) or score_diff <= -2
        lane_name = "North" if flank_z < 0 else "South"
        us_ammo = sum(a.get("ammo", 6) for a in alive_allies)
        enemy_ammo = sum(e.get("ammo", 6) for e in alive_enemies)
        enemy_avg_ammo = (enemy_ammo / len(alive_enemies)) if alive_enemies else 0.0
        ammo_advantage = bool(alive_enemies) and enemy_avg_ammo <= 1.8 and us_ammo >= enemy_ammo + 3

        # 4A: POWER-PLAY BLITZ — Exploit man advantage during enemy respawn windows
        if man_diff >= 1 and len(alive_allies) >= 2 and (len(long_down_enemies) >= 1 or man_diff >= 2):
            sorted_allies = sorted(
                allies,
                key=lambda a: (not a["alive"], dist(a["pos"], (enemy_flag["pos"][0], enemy_flag["pos"][1]))),
            )
            max_down_t = max((e.get("respawn_in", 0.0) for e in long_down_enemies), default=0.0)
            down_ids = [e["id"] for e in (long_down_enemies or [e for e in enemies if not e["alive"]])]
            claimed_depots: set[str] = set()

            if is_large:
                num_strikers = min(3, max(1, 1 + man_diff))
                num_screeners = min(2, max(1, len(sorted_allies) - num_strikers - 1))
                for idx, ally in enumerate(sorted_allies):
                    if idx == 0:
                        use_boost = None
                        if (
                            ally["alive"]
                            and not ally["boosted"]
                            and (ally["pos"][0] * sign) < 2.0
                            and ready_boosts
                            and max_down_t >= 6.0
                        ):
                            use_boost = min(ready_boosts, key=lambda p: abs(p["pos"][1] - flank_z))
                        if use_boost:
                            wp = [use_boost["pos"][0], use_boost["pos"][1]]
                            thought = f"Power play boost -> {lane_name.lower()} flag dive!"
                        else:
                            wp = [enemy_flag["pos"][0], enemy_flag["pos"][1]]
                            thought = f"Power play {len(alive_allies)}v{len(alive_enemies)} — diving flag!"
                        directives[ally["id"]] = {
                            "role": "STRIKER",
                            "waypoint": wp,
                            "aggression": 0.94,
                            "thought": thought,
                        }
                    elif idx < num_strikers:
                        s_dir = -1.0 if idx % 2 == 1 else 1.0
                        directives[ally["id"]] = {
                            "role": "STRIKER",
                            "waypoint": [enemy_flag["pos"][0] * 0.72, s_dir * abs(flank_z) * 0.45],
                            "aggression": 0.92,
                            "thought": "Multi-lane power-play press!",
                        }
                    elif idx < num_strikers + num_screeners:
                        sc_idx = idx - num_strikers
                        if ally["alive"] and ally["hp"] < 42 and ready_repairs:
                            nearest_rep = min(ready_repairs, key=lambda p: dist(ally["pos"], (p["pos"][0], p["pos"][1])))
                            directives[ally["id"]] = {
                                "role": "SCAVENGER",
                                "waypoint": [nearest_rep["pos"][0], nearest_rep["pos"][1]],
                                "aggression": 0.45,
                                "thought": "Quick repair during power play",
                            }
                        else:
                            directives[ally["id"]] = {
                                "role": "INTERCEPTOR",
                                "waypoint": [sign * (half_w * 0.4), stagger_z(sc_idx, -flank_z * 0.42, 6.2)],
                                "aggression": 0.90,
                                "thought": "Screening enemy half for carrier",
                            }
                    else:
                        g_idx = idx - num_strikers - num_screeners
                        if ally["alive"] and ally.get("ammo", 6) <= 1 and ready_depots:
                            wp, _ = claim_ammo_target(ally, claimed_depots)
                            directives[ally["id"]] = {
                                "role": "SCAVENGER",
                                "waypoint": wp,
                                "aggression": 0.45,
                                "thought": f"Reloading for escort ({ally.get('ammo', 0)}/{ally.get('max_ammo', 6)})",
                            }
                        else:
                            directives[ally["id"]] = {
                                "role": "GUARDIAN",
                                "waypoint": [own_bx * 0.72, stagger_z(g_idx, guard_z if g_idx % 2 == 0 else -guard_z, 3.4)],
                                "aggression": 0.55,
                                "thought": "Anchoring base against counter-steal",
                            }
            else:
                for idx, ally in enumerate(sorted_allies):
                    if idx == 0:
                        use_boost = None
                        if (
                            ally["alive"]
                            and not ally["boosted"]
                            and (ally["pos"][0] * sign) < 2.0
                            and ready_boosts
                            and max_down_t >= 6.0
                        ):
                            use_boost = min(ready_boosts, key=lambda p: abs(p["pos"][1] - flank_z))
                        if use_boost:
                            wp = [use_boost["pos"][0], use_boost["pos"][1]]
                            thought = f"Power play boost -> {lane_name.lower()} flag dive!"
                        else:
                            wp = [enemy_flag["pos"][0], enemy_flag["pos"][1]]
                            thought = f"Power play {len(alive_allies)}v{len(alive_enemies)} — diving flag!"
                        directives[ally["id"]] = {
                            "role": "STRIKER",
                            "waypoint": wp,
                            "aggression": 0.94,
                            "thought": thought,
                        }
                    elif idx == 1:
                        if man_diff >= 2:
                            directives[ally["id"]] = {
                                "role": "STRIKER",
                                "waypoint": [enemy_flag["pos"][0] * 0.72, -flank_z * 0.42],
                                "aggression": 0.92,
                                "thought": "Double-press power play!",
                            }
                        elif ally["alive"] and ally["hp"] < 42 and ready_repairs:
                            nearest_rep = min(ready_repairs, key=lambda p: dist(ally["pos"], (p["pos"][0], p["pos"][1])))
                            directives[ally["id"]] = {
                                "role": "SCAVENGER",
                                "waypoint": [nearest_rep["pos"][0], nearest_rep["pos"][1]],
                                "aggression": 0.45,
                                "thought": "Quick repair during power play",
                            }
                        else:
                            directives[ally["id"]] = {
                                "role": "INTERCEPTOR",
                                "waypoint": [sign * (half_w * 0.396), -flank_z * 0.4],
                                "aggression": 0.90,
                                "thought": "Screening enemy half for carrier",
                            }
                    else:
                        if ally["alive"] and ally.get("ammo", 6) <= 1 and ready_depots:
                            wp, _ = claim_ammo_target(ally, claimed_depots)
                            directives[ally["id"]] = {
                                "role": "SCAVENGER",
                                "waypoint": wp,
                                "aggression": 0.45,
                                "thought": f"Reloading for escort ({ally.get('ammo', 0)}/{ally.get('max_ammo', 6)})",
                            }
                        elif man_diff >= 2:
                            directives[ally["id"]] = {
                                "role": "INTERCEPTOR",
                                "waypoint": [sign * (half_w * 0.1875), 0.0],
                                "aggression": 0.85,
                                "thought": "Midfield cutoff during power play",
                            }
                        else:
                            directives[ally["id"]] = {
                                "role": "GUARDIAN",
                                "waypoint": [own_bx * 0.72, guard_z],
                                "aggression": 0.55,
                                "thought": "Anchoring base against counter-steal",
                            }

            team_plan = f"Power Play ({len(alive_allies)}v{len(alive_enemies)}): Press Flag Blitz"
            down_label = "/".join(down_ids[:2]) if down_ids else "enemy"
            comms = f"{down_label} down ({max_down_t:.1f}s)! {sorted_allies[0]['id']} blitz flag!"
            return finalize(team_plan, comms)

        # 4B: SHORTHANDED DEFENSE — Hold base until downed teammates respawn
        if man_diff <= -1 and len(long_down_allies) >= 1 and not all_out:
            sorted_allies = sorted(
                allies, key=lambda a: (not a["alive"], dist(a["pos"], (own_bx, 0.0)))
            )
            down_t = max((a.get("respawn_in", 0.0) for a in long_down_allies), default=0.0)
            claimed_depots = set()

            if len(alive_allies) == 1:
                for idx, ally in enumerate(sorted_allies):
                    if idx == 0:
                        directives[ally["id"]] = {
                            "role": "GUARDIAN",
                            "waypoint": [own_bx * 0.78, 0.0],
                            "aggression": 0.55,
                            "thought": "Shorthanded — anchoring base for respawn",
                        }
                    else:
                        directives[ally["id"]] = {
                            "role": "GUARDIAN",
                            "waypoint": [own_bx * 0.78, stagger_z(idx - 1, guard_z if idx % 2 == 1 else -guard_z, 2.8)],
                            "aggression": 0.5,
                            "thought": "Respawning to reinforce base",
                        }
            elif is_large:
                anchor_count = max(1, len(alive_allies) // 2)
                for idx, ally in enumerate(sorted_allies):
                    if idx < anchor_count:
                        directives[ally["id"]] = {
                            "role": "GUARDIAN",
                            "waypoint": [own_bx * 0.76, stagger_z(idx, guard_z if idx % 2 == 0 else -guard_z, 3.6)],
                            "aggression": 0.55,
                            "thought": "Holding base during shorthanded window",
                        }
                    elif ally["alive"] and ally.get("ammo", 6) <= 1 and len(claimed_depots) < max(1, len(alive_allies) // 3):
                        wp, thought = claim_ammo_target(ally, claimed_depots)
                        directives[ally["id"]] = {
                            "role": "SCAVENGER",
                            "waypoint": wp,
                            "aggression": 0.35,
                            "thought": thought,
                        }
                    elif ally["alive"] and ally["hp"] < 48 and ready_repairs:
                        nearest_rep = min(ready_repairs, key=lambda p: dist(ally["pos"], (p["pos"][0], p["pos"][1])))
                        directives[ally["id"]] = {
                            "role": "SCAVENGER",
                            "waypoint": [nearest_rep["pos"][0], nearest_rep["pos"][1]],
                            "aggression": 0.4,
                            "thought": "Repairing while shorthanded",
                        }
                    else:
                        m_idx = idx - anchor_count
                        directives[ally["id"]] = {
                            "role": "INTERCEPTOR",
                            "waypoint": [own_bx * 0.35, stagger_z(m_idx, -guard_z if m_idx % 2 == 0 else guard_z, 4.4)],
                            "aggression": 0.70 if ally["alive"] else 0.65,
                            "thought": "Defensive screen until squad respawns" if ally["alive"] else "Respawning to reinforce mid",
                        }
            else:
                for idx, ally in enumerate(sorted_allies):
                    if idx == 0:
                        directives[ally["id"]] = {
                            "role": "GUARDIAN",
                            "waypoint": [own_bx * 0.76, guard_z],
                            "aggression": 0.55,
                            "thought": "Holding base during shorthanded window",
                        }
                    elif idx == 1:
                        if ally["alive"] and ally.get("ammo", 6) <= 1:
                            wp, thought = claim_ammo_target(ally, claimed_depots)
                            directives[ally["id"]] = {
                                "role": "SCAVENGER",
                                "waypoint": wp,
                                "aggression": 0.35,
                                "thought": thought,
                            }
                        elif ally["alive"] and ally["hp"] < 48 and ready_repairs:
                            nearest_rep = min(ready_repairs, key=lambda p: dist(ally["pos"], (p["pos"][0], p["pos"][1])))
                            directives[ally["id"]] = {
                                "role": "SCAVENGER",
                                "waypoint": [nearest_rep["pos"][0], nearest_rep["pos"][1]],
                                "aggression": 0.4,
                                "thought": "Repairing while shorthanded",
                            }
                        else:
                            directives[ally["id"]] = {
                                "role": "INTERCEPTOR",
                                "waypoint": [own_bx * 0.35, -guard_z],
                                "aggression": 0.72,
                                "thought": "Defensive screen until squad respawns",
                            }
                    else:
                        directives[ally["id"]] = {
                            "role": "INTERCEPTOR",
                            "waypoint": [own_bx * 0.35, 0.0],
                            "aggression": 0.65,
                            "thought": "Respawning to reinforce mid",
                        }

            team_plan = f"Shorthanded Defense ({len(alive_allies)}v{len(alive_enemies)}): Hold Base for Respawn"
            comms = f"Down {len(alive_allies)}v{len(alive_enemies)} ({down_t:.1f}s) — anchor home & wait!"
            return finalize(team_plan, comms)

        # 4C: EVEN-STRENGTH OFFENSIVE PUSH & STAGGERED AMMO ROTATION
        alive_sorted = sorted(
            allies,
            key=lambda a: (not a["alive"], dist(a["pos"], (enemy_flag["pos"][0], enemy_flag["pos"][1]))),
        )
        max_resupply = 2 if not is_large else max(2, len(alive_allies) // 2)
        resupplied_ids: List[str] = []
        claimed_depots = set()

        if is_large:
            num_strikers = max(1, len(allies) // 3)
            num_guardians = 0 if all_out else max(1, len(allies) // 3)
            remaining_allies: List[Dict[str, Any]] = []
            for idx, ally in enumerate(alive_sorted):
                ammo_val = ally.get("ammo", 6)
                needs_reload = (ammo_val == 0) if idx == 0 else (ammo_val <= 1)
                if ally["alive"] and needs_reload and not all_out and len(resupplied_ids) < max_resupply:
                    wp, thought = claim_ammo_target(ally, claimed_depots)
                    directives[ally["id"]] = {
                        "role": "SCAVENGER",
                        "waypoint": wp,
                        "aggression": 0.35,
                        "thought": thought,
                    }
                    resupplied_ids.append(ally["id"])
                    continue
                if ally["alive"] and ally["hp"] < 48 and ready_repairs and idx != 0:
                    nearest_rep = min(ready_repairs, key=lambda p: dist(ally["pos"], (p["pos"][0], p["pos"][1])))
                    directives[ally["id"]] = {
                        "role": "SCAVENGER",
                        "waypoint": [nearest_rep["pos"][0], nearest_rep["pos"][1]],
                        "aggression": 0.4,
                        "thought": "Grabbing repair node to restore hull",
                    }
                    continue
                remaining_allies.append(ally)

            n_rem = len(remaining_allies)
            actual_strikers = min(num_strikers, n_rem)
            actual_guardians = min(num_guardians, max(0, n_rem - actual_strikers))
            guardian_start = n_rem - actual_guardians

            for r_idx, ally in enumerate(remaining_allies):
                if r_idx < actual_strikers:
                    if r_idx == 0:
                        use_boost = None
                        if not ally["boosted"] and (ally["pos"][0] * sign) < 3.5 and ready_boosts:
                            use_boost = min(ready_boosts, key=lambda p: abs(p["pos"][1] - flank_z))
                        if use_boost:
                            wp = [use_boost["pos"][0], use_boost["pos"][1]]
                            thought = f"Hitting {lane_name.lower()} boost pad -> flag dive"
                        else:
                            wp = [enemy_flag["pos"][0], enemy_flag["pos"][1]]
                            thought = "Enemies low ammo — blitzing flag!" if ammo_advantage else "Diving enemy flag pedestal!"
                        directives[ally["id"]] = {
                            "role": "STRIKER",
                            "waypoint": wp,
                            "aggression": 0.88,
                            "thought": thought,
                        }
                    else:
                        f_sign = -1.0 if (r_idx % 2 == 1) else 1.0
                        directives[ally["id"]] = {
                            "role": "STRIKER",
                            "waypoint": [enemy_flag["pos"][0] * 0.86, f_sign * abs(flank_z) * 0.62],
                            "aggression": 0.89,
                            "thought": f"Flanking {'north' if f_sign < 0 else 'south'} lane to pinch base",
                        }
                elif r_idx >= guardian_start:
                    g_idx = r_idx - guardian_start
                    directives[ally["id"]] = {
                        "role": "GUARDIAN",
                        "waypoint": [own_bx * 0.74, stagger_z(g_idx, guard_z if g_idx % 2 == 0 else -guard_z, 3.8)],
                        "aggression": 0.5,
                        "thought": "Anchoring base & conserving ammo",
                    }
                else:
                    m_idx = r_idx - actual_strikers
                    mid_z = stagger_z(m_idx, -flank_z * 0.35 if m_idx % 2 == 0 else flank_z * 0.35, 5.2)
                    directives[ally["id"]] = {
                        "role": "STRIKER" if (all_out or ammo_advantage) else "INTERCEPTOR",
                        "waypoint": [enemy_flag["pos"][0] * 0.65 if (all_out or ammo_advantage) else sign * (half_w * 0.34), mid_z],
                        "aggression": 0.88,
                        "thought": "Pushing dry defenders!" if ammo_advantage else "Contesting mid lanes & wing depots",
                    }
        else:
            for idx, ally in enumerate(alive_sorted):
                ammo_val = ally.get("ammo", 6)
                needs_reload = (ammo_val == 0) if idx == 0 else (ammo_val <= 1)
                if ally["alive"] and needs_reload and not all_out and len(resupplied_ids) < 2:
                    wp, thought = claim_ammo_target(ally, claimed_depots)
                    directives[ally["id"]] = {
                        "role": "SCAVENGER",
                        "waypoint": wp,
                        "aggression": 0.35,
                        "thought": thought,
                    }
                    resupplied_ids.append(ally["id"])
                    continue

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
                        wp = [enemy_flag["pos"][0], enemy_flag["pos"][1]]
                        thought = "Enemies low ammo — blitzing flag!" if ammo_advantage else "Diving enemy flag pedestal!"
                    directives[ally["id"]] = {
                        "role": "STRIKER",
                        "waypoint": wp,
                        "aggression": 0.88,
                        "thought": thought,
                    }
                elif idx == 1:
                    unclaimed_depots = [p for p in ready_depots if p["id"] not in claimed_depots]
                    if ammo_val <= 3 and unclaimed_depots and not ammo_advantage and len(resupplied_ids) < 2:
                        dep = min(unclaimed_depots, key=lambda p: dist(ally["pos"], (p["pos"][0], p["pos"][1])))
                        claimed_depots.add(dep["id"])
                        resupplied_ids.append(ally["id"])
                        directives[ally["id"]] = {
                            "role": "SCAVENGER",
                            "waypoint": [dep["pos"][0], dep["pos"][1]],
                            "aggression": 0.72,
                            "thought": "Securing Mid Ammo Depot & denying enemy",
                        }
                    else:
                        mid_wp = [sign * (half_w * 0.354), -flank_z * 0.45]
                        if all_out or ammo_advantage:
                            mid_wp = [enemy_flag["pos"][0], -flank_z * 0.3]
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
                            "waypoint": [sign * (half_w * 0.167), 0.0],
                            "aggression": 0.85,
                            "thought": "Pushing mid choke for overtime blitz",
                        }
                    else:
                        directives[ally["id"]] = {
                            "role": "GUARDIAN",
                            "waypoint": [own_bx * 0.74, guard_z],
                            "aggression": 0.5,
                            "thought": "Anchoring base & conserving ammo",
                        }

        if ammo_advantage:
            team_plan = f"Ammo Advantage Blitz ({us_ammo} vs {enemy_ammo} cells)"
            comms = f"Enemies running dry ({enemy_ammo} left)! {alive_sorted[0]['id']} & {alive_sorted[1]['id']} rush pedestal!"
        elif resupplied_ids:
            team_plan = f"Ammo Rotation + {lane_name} Pressure"
            comms = f"{', '.join(resupplied_ids)} rotating to resupply while squad holds {lane_name.lower()} lane."
        else:
            team_plan = f"All-Out Blitz via {lane_name} Flank" if all_out else f"{lane_name} Pincer + Depot Control"
            comms = (
                f"Final push! Double-flank {lane_name.lower()} & overwhelm pedestal!"
                if all_out
                else f"{alive_sorted[0]['id']} flank {lane_name.lower()}, {alive_sorted[1]['id']} contest mid depots, {alive_sorted[-1]['id']} anchor base."
            )
        return finalize(team_plan, comms)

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
