"""
3D Team Capture-the-Flag Arena simulation environment.

Designed for Hybrid System-2 (LLM Strategic Commander) + System-1 (CPU PyTorch RL)
multi-agent competition at 30 FPS live playback and 2,000+ ticks/sec headless training.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from .config import ArenaConfig, TimerConfig, load_arena_config, load_timer_config

OBS_DIM = 50
ROLES = ("STRIKER", "INTERCEPTOR", "GUARDIAN", "SCAVENGER")
ROLE_TO_IDX = {r: i for i, r in enumerate(ROLES)}

# 9 discrete movement directions: idle + 8 compass directions
MOVE_DIRS: List[Tuple[float, float]] = [
    (0.0, 0.0),
    (1.0, 0.0),
    (0.70710678, -0.70710678),
    (0.0, -1.0),
    (-0.70710678, -0.70710678),
    (-1.0, 0.0),
    (-0.70710678, 0.70710678),
    (0.0, 1.0),
    (0.70710678, 0.70710678),
]

RAY_DIRS: List[Tuple[float, float]] = MOVE_DIRS[1:]


@dataclass
class Obstacle:
    id: str
    x: float
    z: float
    w: float
    d: float
    h: float
    kind: str = "cover"

    @property
    def min_x(self) -> float:
        return self.x - self.w * 0.5

    @property
    def max_x(self) -> float:
        return self.x + self.w * 0.5

    @property
    def min_z(self) -> float:
        return self.z - self.d * 0.5

    @property
    def max_z(self) -> float:
        return self.z + self.d * 0.5


@dataclass
class ArenaPad:
    id: str
    x: float
    z: float
    radius: float
    kind: str  # "boost" | "repair" | "ammo"
    cooldown: float = 0.0
    respawn_time: float = 8.0

    @property
    def active(self) -> bool:
        return self.cooldown <= 0.0


@dataclass
class Directive:
    role: str = "STRIKER"
    waypoint: Tuple[float, float] = (0.0, 0.0)
    aggression: float = 0.7
    thought: str = "Advancing to contested zone"


@dataclass
class AgentState:
    id: str
    team: str  # "blue" | "amber"
    slot: int
    x: float
    z: float
    y: float = 0.0
    vx: float = 0.0
    vz: float = 0.0
    vy: float = 0.0
    aim_angle: float = 0.0
    hp: float = 100.0
    max_hp: float = 100.0
    alive: bool = True
    respawn_timer: float = 0.0
    carrying_flag: bool = False
    ammo: int = 6
    max_ammo: int = 6
    reload_acc: float = 0.0
    shots_fired: int = 0
    shots_hit: int = 0
    fire_cd: float = 0.0
    dash_cd: float = 0.0
    boost_timer: float = 0.0
    dash_active_timer: float = 0.0
    kills: int = 0
    deaths: int = 0
    captures: int = 0
    returns: int = 0
    damage_dealt: float = 0.0
    directive: Directive = field(default_factory=Directive)
    last_action: Tuple[int, int, int, int] = (0, 1, 0, 0)
    last_action_probs: Dict[str, float] = field(default_factory=dict)


@dataclass
class FlagState:
    team: str  # Owner team ("blue" flag belongs to blue base)
    base_x: float
    base_z: float
    x: float
    z: float
    carrier_id: Optional[str] = None
    at_base: bool = True
    dropped_timer: float = 0.0


@dataclass
class Projectile:
    id: int
    owner_id: str
    team: str
    x: float
    y: float
    z: float
    vx: float
    vz: float
    ttl: float = 0.78
    damage: float = 34.0


class CTFArenaEnv:
    """3v3 3D Capture-the-Flag Arena with role/goal-conditioned RL interface."""

    HALF_W = 24.0
    HALF_D = 16.0
    DT = 1.0 / 25.0  # 25 Hz physics tick (smooth & fast)
    ROUND_DURATION = 110.0
    SCORE_TO_WIN = 3
    AGENT_RADIUS = 0.75
    BLASTER_RANGE = 18.0

    def __init__(
        self,
        seed: Optional[int] = None,
        ammo_mode: str = "depots",
        timers: Optional[TimerConfig] = None,
        arena: Optional[ArenaConfig] = None,
    ) -> None:
        self.rng = random.Random(seed)
        self.ammo_mode = ammo_mode  # "depots" | "strict" | "unlimited"
        self.timers: TimerConfig = timers if timers is not None else load_timer_config()
        self.arena: ArenaConfig = arena if arena is not None else load_arena_config()
        self.team_size: int = self.arena.team_size
        self.half_w: float = self.arena.half_w
        self.half_d: float = self.arena.half_d
        self.score_to_win: int = self.arena.score_to_win
        self.round_duration: float = self.timers.round_duration_sec

        self.obstacles: List[Obstacle] = self._build_obstacles()
        self.pads: List[ArenaPad] = self._build_pads()
        base_x = round(self.half_w * (20.0 / 24.0), 1)
        self.base_positions: Dict[str, Tuple[float, float]] = {
            "blue": (-base_x, 0.0),
            "amber": (base_x, 0.0),
        }
        self.agents: Dict[str, AgentState] = {}
        self.agent_order: List[str] = (
            [f"B{i + 1}" for i in range(self.team_size)]
            + [f"A{i + 1}" for i in range(self.team_size)]
        )
        self.flags: Dict[str, FlagState] = {}
        self.projectiles: List[Projectile] = []
        self.events: List[Dict] = []
        self._proj_seq = 1

        self.round_number = 1
        self.time_left = self.round_duration
        self.scores: Dict[str, int] = {"blue": 0, "amber": 0}
        self.total_wins: Dict[str, int] = {"blue": 0, "amber": 0}
        self.tick_count = 0

        # Reward weights dynamically tunable by the LLM Coach between rounds
        self.reward_focus: Dict[str, Dict[str, float]] = {
            "blue": {"flag_progress": 1.0, "combat": 1.0, "survival": 1.0},
            "amber": {"flag_progress": 1.0, "combat": 1.0, "survival": 1.0},
        }

        self.reset_round(reset_match=True)

    def _build_obstacles(self) -> List[Obstacle]:
        sx = self.half_w / 24.0
        sz = self.half_d / 16.0
        sw = 1.0 + 0.5 * (sx - 1.0)
        sd = 1.0 + 0.5 * (sz - 1.0)
        obs = [
            Obstacle("center_monolith", 0.0, 0.0, round(3.0 * sw, 2), round(5.4 * sd, 2), 3.4, "monolith"),
            Obstacle("blue_shield", round(-13.5 * sx, 2), 0.0, round(1.8 * sw, 2), round(5.2 * sd, 2), 2.5, "shield_wall"),
            Obstacle("amber_shield", round(13.5 * sx, 2), 0.0, round(1.8 * sw, 2), round(5.2 * sd, 2), 2.5, "shield_wall"),
            Obstacle("nw_pillar", round(-6.8 * sx, 2), round(-7.0 * sz, 2), round(3.2 * sw, 2), round(2.2 * sd, 2), 2.4, "pillar"),
            Obstacle("ne_pillar", round(6.8 * sx, 2), round(-7.0 * sz, 2), round(3.2 * sw, 2), round(2.2 * sd, 2), 2.4, "pillar"),
            Obstacle("sw_pillar", round(-6.8 * sx, 2), round(7.0 * sz, 2), round(3.2 * sw, 2), round(2.2 * sd, 2), 2.4, "pillar"),
            Obstacle("se_pillar", round(6.8 * sx, 2), round(7.0 * sz, 2), round(3.2 * sw, 2), round(2.2 * sd, 2), 2.4, "pillar"),
            Obstacle("north_ridge", 0.0, round(-11.8 * sz, 2), round(5.6 * sw, 2), round(1.5 * sd, 2), 2.0, "ridge"),
            Obstacle("south_ridge", 0.0, round(11.8 * sz, 2), round(5.6 * sw, 2), round(1.5 * sd, 2), 2.0, "ridge"),
        ]
        if self.half_w >= 32.0:
            bx = round(21.0 * (self.half_w / 36.0), 1)
            bz = round(13.5 * (self.half_d / 24.0), 1)
            obs.extend(
                [
                    Obstacle("far_nw_bunker", -bx, -bz, 3.4, 2.4, 2.3, "bunker"),
                    Obstacle("far_ne_bunker", bx, -bz, 3.4, 2.4, 2.3, "bunker"),
                    Obstacle("far_sw_bunker", -bx, bz, 3.4, 2.4, 2.3, "bunker"),
                    Obstacle("far_se_bunker", bx, bz, 3.4, 2.4, 2.3, "bunker"),
                ]
            )
        return obs

    def _build_pads(self) -> List[ArenaPad]:
        pt = self.timers.pads
        sx = self.half_w / 24.0
        sz = self.half_d / 16.0
        pads = [
            ArenaPad("boost_north", 0.0, round(-14.2 * sz, 1), 1.55, "boost", respawn_time=pt.boost_respawn_sec),
            ArenaPad("boost_south", 0.0, round(14.2 * sz, 1), 1.55, "boost", respawn_time=pt.boost_respawn_sec),
            ArenaPad("repair_west", round(-7.2 * sx, 1), 0.0, 1.45, "repair", respawn_time=pt.repair_respawn_sec),
            ArenaPad("repair_east", round(7.2 * sx, 1), 0.0, 1.45, "repair", respawn_time=pt.repair_respawn_sec),
            ArenaPad("ammo_north", 0.0, round(-6.4 * sz, 1), 1.45, "ammo", respawn_time=pt.ammo_respawn_sec),
            ArenaPad("ammo_south", 0.0, round(6.4 * sz, 1), 1.45, "ammo", respawn_time=pt.ammo_respawn_sec),
        ]
        if self.team_size >= 5 or self.half_w >= 32.0:
            ax = round(15.5 * (self.half_w / 36.0), 1)
            az = round(16.0 * (self.half_d / 24.0), 1)
            pads.extend(
                [
                    ArenaPad("ammo_nw", -ax, -az, 1.55, "ammo", respawn_time=pt.ammo_respawn_sec),
                    ArenaPad("ammo_ne", ax, -az, 1.55, "ammo", respawn_time=pt.ammo_respawn_sec),
                    ArenaPad("ammo_sw", -ax, az, 1.55, "ammo", respawn_time=pt.ammo_respawn_sec),
                    ArenaPad("ammo_se", ax, az, 1.55, "ammo", respawn_time=pt.ammo_respawn_sec),
                ]
            )
        return pads

    def _spawn_coords(self, team: str, slot: int) -> Tuple[float, float, float]:
        bx, bz = self.base_positions[team]
        if self.team_size <= 3:
            offsets = [(-1.8, -3.2), (-2.4, 0.0), (-1.8, 3.2)]
            ox, oz = offsets[slot % 3]
        else:
            front_count = math.ceil(self.team_size / 2)
            if slot < front_count:
                row_count = front_count
                row_idx = slot
                ox = -1.6
            else:
                row_count = self.team_size - front_count
                row_idx = slot - front_count
                ox = -3.6
            span = min(self.half_d - 3.5, row_count * 2.1)
            if row_count == 1:
                oz = 0.0
            else:
                oz = -span + (2.0 * span) * (row_idx / (row_count - 1))
        if team == "blue":
            return bx - ox, bz + oz, 0.0
        return bx + ox, bz + oz, math.pi

    def reset_round(self, reset_match: bool = False) -> Dict[str, np.ndarray]:
        if reset_match:
            self.round_number = 1
            self.total_wins = {"blue": 0, "amber": 0}
        self.scores = {"blue": 0, "amber": 0}
        self.time_left = self.round_duration
        self.projectiles.clear()
        self.events.clear()
        self.tick_count = 0

        for pad in self.pads:
            pad.cooldown = 0.0

        bbx, bbz = self.base_positions["blue"]
        abx, abz = self.base_positions["amber"]
        self.flags = {
            "blue": FlagState("blue", bbx, bbz, bbx, bbz, None, True, 0.0),
            "amber": FlagState("amber", abx, abz, abx, abz, None, True, 0.0),
        }

        default_roles = [
            "STRIKER",
            "INTERCEPTOR",
            "GUARDIAN",
            "STRIKER",
            "INTERCEPTOR",
            "SCAVENGER",
            "GUARDIAN",
        ]
        self.agents = {}
        for team, prefix in (("blue", "B"), ("amber", "A")):
            enemy_base = self.base_positions["amber" if team == "blue" else "blue"]
            own_base = self.base_positions[team]
            for slot in range(self.team_size):
                aid = f"{prefix}{slot + 1}"
                sx, sz, aim = self._spawn_coords(team, slot)
                role = default_roles[slot % len(default_roles)]
                flank_sign = -1.0 if slot % 2 == 0 else 1.0
                if role == "STRIKER":
                    wp = (enemy_base[0] * 0.7, flank_sign * self.half_d * 0.53)
                elif role == "INTERCEPTOR":
                    wp = (0.0, flank_sign * self.half_d * 0.22 * (1.0 if team == "blue" else -1.0))
                elif role == "SCAVENGER":
                    wp = (own_base[0] * 0.36, 0.0)
                else:
                    wp = (own_base[0] * 0.82, 0.0 if slot == 2 else flank_sign * 3.0)
                self.agents[aid] = AgentState(
                    id=aid,
                    team=team,
                    slot=slot,
                    x=sx,
                    z=sz,
                    aim_angle=aim,
                    directive=Directive(
                        role=role,
                        waypoint=wp,
                        aggression=0.8 if role != "GUARDIAN" else 0.45,
                        thought=f"Initial {role.lower()} deployment",
                    ),
                )

        return self.get_observations()

    def apply_directives(self, team: str, directives: Dict[str, Dict]) -> None:
        if not isinstance(directives, dict):
            return
        for aid, spec in directives.items():
            if not isinstance(spec, dict):
                continue
            agent = self.agents.get(aid)
            if not agent or agent.team != team:
                continue
            role = str(spec.get("role", agent.directive.role)).upper()
            if role not in ROLE_TO_IDX:
                role = "INTERCEPTOR"
            wp = spec.get("waypoint", agent.directive.waypoint)
            wx, wz = agent.directive.waypoint
            if isinstance(wp, (list, tuple)) and len(wp) >= 2:
                try:
                    cand_x = float(wp[0])
                    cand_z = float(wp[1])
                    if math.isfinite(cand_x) and math.isfinite(cand_z):
                        wx = max(-self.half_w + 1.5, min(self.half_w - 1.5, cand_x))
                        wz = max(-self.half_d + 1.5, min(self.half_d - 1.5, cand_z))
                except (TypeError, ValueError):
                    pass
            try:
                raw_aggr = float(spec.get("aggression", 0.7))
                if not math.isfinite(raw_aggr):
                    raw_aggr = 0.7
            except (TypeError, ValueError):
                raw_aggr = 0.7
            aggr = max(0.1, min(1.0, raw_aggr))
            thought = str(spec.get("thought", f"{role.title()} order"))[:72]
            agent.directive = Directive(role=role, waypoint=(wx, wz), aggression=aggr, thought=thought)

    def has_line_of_sight(self, x1: float, z1: float, x2: float, z2: float) -> bool:
        dx = x2 - x1
        dz = z2 - z1
        for obs in self.obstacles:
            if self._segment_intersects_aabb(
                x1, z1, dx, dz, obs.min_x, obs.max_x, obs.min_z, obs.max_z
            ):
                return False
        return True

    @staticmethod
    def _segment_intersects_aabb(
        x1: float,
        z1: float,
        dx: float,
        dz: float,
        min_x: float,
        max_x: float,
        min_z: float,
        max_z: float,
    ) -> bool:
        t0, t1 = 0.0, 1.0
        for p, d, mn, mx in ((x1, dx, min_x, max_x), (z1, dz, min_z, max_z)):
            if abs(d) < 1e-8:
                if p < mn or p > mx:
                    return False
            else:
                inv = 1.0 / d
                t_near = (mn - p) * inv
                t_far = (mx - p) * inv
                if t_near > t_far:
                    t_near, t_far = t_far, t_near
                if t_near > t0:
                    t0 = t_near
                if t_far < t1:
                    t1 = t_far
                if t0 > t1:
                    return False
        return True

    def _ray_clearance(self, x: float, z: float, rdx: float, rdz: float, max_dist: float = 3.6) -> float:
        best = max_dist
        # Arena outer walls
        if rdx > 1e-6:
            best = min(best, (self.half_w - x) / rdx)
        elif rdx < -1e-6:
            best = min(best, (-self.half_w - x) / rdx)
        if rdz > 1e-6:
            best = min(best, (self.half_d - z) / rdz)
        elif rdz < -1e-6:
            best = min(best, (-self.half_d - z) / rdz)

        # Obstacles slab intersection
        for obs in self.obstacles:
            t0, t1 = 0.0, best
            hit = True
            for p, d, mn, mx in (
                (x, rdx, obs.min_x, obs.max_x),
                (z, rdz, obs.min_z, obs.max_z),
            ):
                if abs(d) < 1e-8:
                    if p < mn or p > mx:
                        hit = False
                        break
                else:
                    t_near = (mn - p) / d
                    t_far = (mx - p) / d
                    if t_near > t_far:
                        t_near, t_far = t_far, t_near
                    t0 = max(t0, t_near)
                    t1 = min(t1, t_far)
                    if t0 > t1:
                        hit = False
                        break
            if hit and 0.0 <= t0 < best:
                best = t0

        return max(0.0, min(1.0, best / max_dist))

    def _resolve_agent_collisions(self, agent: AgentState) -> bool:
        bumped = False
        r = self.AGENT_RADIUS
        if agent.x < -self.half_w + r:
            agent.x = -self.half_w + r
            agent.vx = 0.0
            bumped = True
        elif agent.x > self.half_w - r:
            agent.x = self.half_w - r
            agent.vx = 0.0
            bumped = True

        if agent.z < -self.half_d + r:
            agent.z = -self.half_d + r
            agent.vz = 0.0
            bumped = True
        elif agent.z > self.half_d - r:
            agent.z = self.half_d - r
            agent.vz = 0.0
            bumped = True

        for obs in self.obstacles:
            cx = max(obs.min_x, min(agent.x, obs.max_x))
            cz = max(obs.min_z, min(agent.z, obs.max_z))
            dx = agent.x - cx
            dz = agent.z - cz
            dist_sq = dx * dx + dz * dz
            if dist_sq < r * r:
                bumped = True
                dist = math.sqrt(dist_sq)
                if dist > 1e-6:
                    nx, nz = dx / dist, dz / dist
                    push = r - dist
                    agent.x += nx * push
                    agent.z += nz * push
                else:
                    # Inside AABB center fallback: push along shallowest axis
                    px_left = abs(agent.x - obs.min_x)
                    px_right = abs(obs.max_x - agent.x)
                    pz_top = abs(agent.z - obs.min_z)
                    pz_bot = abs(obs.max_z - agent.z)
                    m = min(px_left, px_right, pz_top, pz_bot)
                    if m == px_left:
                        agent.x = obs.min_x - r
                    elif m == px_right:
                        agent.x = obs.max_x + r
                    elif m == pz_top:
                        agent.z = obs.min_z - r
                    else:
                        agent.z = obs.max_z + r
        return bumped

    def _effective_waypoint(self, agent: AgentState) -> Tuple[float, float]:
        if agent.carrying_flag:
            return self.base_positions[agent.team]
        return agent.directive.waypoint

    def _steer_target(self, x: float, z: float, tx: float, tz: float) -> Tuple[float, float, float]:
        """Return immediate obstacle-free subtarget (sx, sz) and approximate path length."""
        dx = tx - x
        dz = tz - z
        direct_dist = math.hypot(dx, dz)
        if direct_dist < 0.05:
            return tx, tz, 0.0

        pad_hit = 0.82
        blocking_obs: Optional[Obstacle] = None
        best_obs_d2 = 1e9
        for obs in self.obstacles:
            mnx, mxx = obs.min_x - pad_hit, obs.max_x + pad_hit
            mnz, mxz = obs.min_z - pad_hit, obs.max_z + pad_hit
            # Skip if target itself is inside padded box and we're already very close
            if self._segment_intersects_aabb(x, z, dx, dz, mnx, mxx, mnz, mxz):
                d2 = (obs.x - x) ** 2 + (obs.z - z) ** 2
                if d2 < best_obs_d2:
                    best_obs_d2 = d2
                    blocking_obs = obs

        if blocking_obs is None:
            return tx, tz, direct_dist

        pad_c = 1.38
        corners = [
            (blocking_obs.min_x - pad_c, blocking_obs.min_z - pad_c),
            (blocking_obs.max_x + pad_c, blocking_obs.min_z - pad_c),
            (blocking_obs.min_x - pad_c, blocking_obs.max_z + pad_c),
            (blocking_obs.max_x + pad_c, blocking_obs.max_z + pad_c),
        ]
        inner_mnx = blocking_obs.min_x - 0.45
        inner_mxx = blocking_obs.max_x + 0.45
        inner_mnz = blocking_obs.min_z - 0.45
        inner_mxz = blocking_obs.max_z + 0.45

        best_corner = (tx, tz)
        best_cost = 1e9
        for cx, cz in corners:
            cx = max(-self.half_w + 1.1, min(self.half_w - 1.1, cx))
            cz = max(-self.half_d + 1.1, min(self.half_d - 1.1, cz))
            d1 = math.hypot(cx - x, cz - z)
            if d1 < 0.35:
                continue
            vis = not self._segment_intersects_aabb(
                x, z, cx - x, cz - z, inner_mnx, inner_mxx, inner_mnz, inner_mxz
            )
            penalty = 0.0 if vis else 18.0
            cost = d1 + math.hypot(tx - cx, tz - cz) + penalty
            if cost < best_cost:
                best_cost = cost
                best_corner = (cx, cz)

        path_len = math.hypot(best_corner[0] - x, best_corner[1] - z) + math.hypot(
            tx - best_corner[0], tz - best_corner[1]
        )
        return best_corner[0], best_corner[1], path_len

    def get_observations(self) -> Dict[str, np.ndarray]:
        return {aid: self._build_obs(self.agents[aid]) for aid in self.agent_order}

    def _build_obs(self, agent: AgentState) -> np.ndarray:
        sign = 1.0 if agent.team == "blue" else -1.0
        enemy_team = "amber" if agent.team == "blue" else "blue"
        obs = np.zeros(OBS_DIM, dtype=np.float32)

        # 1. Self state (10)
        obs[0] = (agent.x / self.half_w) * sign
        obs[1] = (agent.z / self.half_d) * sign
        obs[2] = (agent.vx / 15.0) * sign
        obs[3] = (agent.vz / 15.0) * sign
        obs[4] = (agent.hp / 100.0) if agent.alive else 0.0
        obs[5] = 1.0 if agent.carrying_flag else 0.0
        # Readiness = "can act on the next tick" (cooldowns tick down by DT before actions apply)
        obs[6] = 1.0 if (agent.alive and agent.fire_cd <= self.DT + 1e-6) else 0.0
        obs[7] = 1.0 if (agent.alive and agent.dash_cd <= self.DT + 1e-6) else 0.0
        obs[8] = 1.0 if agent.boost_timer > 0.0 else 0.0
        obs[9] = self.time_left / self.round_duration

        # 2. LLM Commander directive with obstacle-aware unit steering vector (8)
        r_idx = ROLE_TO_IDX.get(agent.directive.role, 0)
        obs[10 + r_idx] = 1.0
        wpx, wpz = self._effective_waypoint(agent)
        sx, sz, path_dist = self._steer_target(agent.x, agent.z, wpx, wpz)
        sdx = sx - agent.x
        sdz = sz - agent.z
        sdist = math.hypot(sdx, sdz)
        if sdist > 1e-4:
            obs[14] = (sdx / sdist) * sign
            obs[15] = (sdz / sdist) * sign
        obs[16] = min(1.5, path_dist / (self.half_w * 1.25))
        obs[17] = agent.directive.aggression

        # 3. Flags (8)
        ef = self.flags[enemy_team]
        ef_dx = ef.x - agent.x
        ef_dz = ef.z - agent.z
        obs[18] = (ef_dx / (self.half_w * 2.0)) * sign
        obs[19] = (ef_dz / (self.half_d * 2.0)) * sign
        obs[20] = min(1.5, math.hypot(ef_dx, ef_dz) / (self.half_w * 2.0))
        obs[21] = 1.0 if ef.at_base else (0.5 if ef.carrier_id is None else 0.0)

        of = self.flags[agent.team]
        of_dx = of.x - agent.x
        of_dz = of.z - agent.z
        obs[22] = (of_dx / (self.half_w * 2.0)) * sign
        obs[23] = (of_dz / (self.half_d * 2.0)) * sign
        obs[24] = min(1.5, math.hypot(of_dx, of_dz) / (self.half_w * 2.0))
        obs[25] = 1.0 if of.at_base else 0.0

        # 4. Nearest 2 alive enemies (10)
        enemies = [
            other
            for other in self.agents.values()
            if other.team == enemy_team and other.alive
        ]
        # Visible-first ordering: an in-range enemy with clear line of sight is always
        # surfaced in the 2 enemy slots, even if closer enemies are hidden behind cover.
        enemy_info = []
        for en in enemies:
            en_dist = math.hypot(en.x - agent.x, en.z - agent.z)
            visible = en_dist <= self.BLASTER_RANGE and self.has_line_of_sight(agent.x, agent.z, en.x, en.z)
            enemy_info.append((0 if visible else 1, en_dist, en, visible))
        enemy_info.sort(key=lambda t: (t[0], t[1]))
        enemies = [t[2] for t in enemy_info]
        for idx in range(min(2, len(enemy_info))):
            _, en_dist, en, visible = enemy_info[idx]
            base_i = 26 + idx * 5
            obs[base_i] = ((en.x - agent.x) / self.half_w) * sign
            obs[base_i + 1] = ((en.z - agent.z) / self.half_d) * sign
            obs[base_i + 2] = en.hp / 100.0
            obs[base_i + 3] = 1.0 if visible else 0.0
            obs[base_i + 4] = 1.0 if en.carrying_flag else 0.0

        # 5. Incoming enemy projectile danger sensor (3)
        best_p_dist = 9.0
        nearest_p: Optional[Projectile] = None
        for p in self.projectiles:
            if p.team == agent.team:
                continue
            d = math.hypot(p.x - agent.x, p.z - agent.z)
            if d < best_p_dist:
                # Check if bolt is heading roughly toward agent
                to_ax = agent.x - p.x
                to_az = agent.z - p.z
                if to_ax * p.vx + to_az * p.vz > 0.0:
                    best_p_dist = d
                    nearest_p = p
        if nearest_p is not None:
            obs[36] = ((nearest_p.x - agent.x) / 9.0) * sign
            obs[37] = ((nearest_p.z - agent.z) / 9.0) * sign
            obs[38] = 1.0

        # 6. 8-way wall clearance rays in ego-mirrored frame (8)
        for r_i, (rdx, rdz) in enumerate(RAY_DIRS):
            obs[39 + r_i] = self._ray_clearance(agent.x, agent.z, rdx * sign, rdz * sign)

        # 7. Finite-ammo tactical sensors (3)
        has_ammo = self.ammo_mode == "unlimited" or agent.ammo > 0
        obs[47] = 1.0 if self.ammo_mode == "unlimited" else (agent.ammo / max(1, agent.max_ammo))
        obs[48] = 1.0 if has_ammo else 0.0
        obs[49] = (
            1.0
            if (enemies and self.ammo_mode != "unlimited" and enemies[0].ammo <= 1)
            else 0.0
        )

        return obs

    def _compute_aim_angle(self, agent: AgentState, aim_mode: int, world_mdx: float, world_mdz: float) -> float:
        enemy_team = "amber" if agent.team == "blue" else "blue"
        enemies = [
            e for e in self.agents.values() if e.team == enemy_team and e.alive
        ]
        if aim_mode == 0 or not enemies:
            if abs(world_mdx) > 1e-4 or abs(world_mdz) > 1e-4:
                return math.atan2(world_mdz, world_mdx)
            return 0.0 if agent.team == "blue" else math.pi

        # Only lock onto enemies with clear LOS within blaster range
        visible = [
            e
            for e in enemies
            if math.hypot(e.x - agent.x, e.z - agent.z) <= self.BLASTER_RANGE
            and self.has_line_of_sight(agent.x, agent.z, e.x, e.z)
        ]
        if not visible:
            if abs(world_mdx) > 1e-4 or abs(world_mdz) > 1e-4:
                return math.atan2(world_mdz, world_mdx)
            return 0.0 if agent.team == "blue" else math.pi

        if aim_mode == 2:
            # Priority target: flag carrier first, else lowest HP
            carriers = [e for e in visible if e.carrying_flag]
            target = (
                carriers[0]
                if carriers
                else min(visible, key=lambda e: e.hp + 0.04 * math.hypot(e.x - agent.x, e.z - agent.z))
            )
        else:
            target = min(visible, key=lambda e: (e.x - agent.x) ** 2 + (e.z - agent.z) ** 2)

        dist = math.hypot(target.x - agent.x, target.z - agent.z)
        lead_t = min(0.45, dist / 23.0)
        tx = target.x + target.vx * lead_t
        tz = target.z + target.vz * lead_t
        if not self.has_line_of_sight(agent.x, agent.z, tx, tz):
            tx, tz = target.x, target.z
        angle = math.atan2(tz - agent.z, tx - agent.x)

        if aim_mode in (3, 4):
            cand = angle + (0.36 if aim_mode == 3 else -0.36)
            if self._ray_clearance(agent.x, agent.z, math.cos(cand), math.sin(cand), max_dist=3.6) > 0.45:
                angle = cand
        return angle

    def step(
        self, actions: Dict[str, Tuple[int, int, int, int]]
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, float], bool, Dict]:
        """Advance simulation by one tick (DT = 40ms)."""
        self.tick_count += 1
        dt = self.DT
        self.events = []
        rewards: Dict[str, float] = {aid: 0.0 for aid in self.agent_order}
        # Immediate shot-outcome reward per agent (0.0 when the trigger was not pulled)
        self.trigger_rewards: Dict[str, float] = {aid: 0.0 for aid in self.agent_order}

        prev_subtarget: Dict[str, Tuple[float, float, float]] = {}
        for aid, agent in self.agents.items():
            if agent.alive:
                wpx, wpz = self._effective_waypoint(agent)
                sx, sz, _ = self._steer_target(agent.x, agent.z, wpx, wpz)
                prev_subtarget[aid] = (sx, sz, math.hypot(sx - agent.x, sz - agent.z))

        # 1. Update pad cooldowns
        for pad in self.pads:
            if pad.cooldown > 0.0:
                pad.cooldown = max(0.0, pad.cooldown - dt)

        # 2. Agent movement, dashes, and firing
        for aid in self.agent_order:
            agent = self.agents[aid]
            focus = self.reward_focus[agent.team]

            if not agent.alive:
                agent.respawn_timer -= dt
                if agent.respawn_timer <= 0.0:
                    sx, sz, aim = self._spawn_coords(agent.team, agent.slot)
                    agent.x, agent.z, agent.y = sx, sz, 0.0
                    agent.vx = agent.vz = agent.vy = 0.0
                    agent.aim_angle = aim
                    agent.hp = agent.max_hp
                    agent.alive = True
                    agent.fire_cd = 0.0
                    agent.dash_cd = 0.0
                    agent.reload_acc = 0.0
                    if self.ammo_mode != "strict":
                        agent.ammo = agent.max_ammo
                continue

            agent.fire_cd = max(0.0, agent.fire_cd - dt)
            agent.dash_cd = max(0.0, agent.dash_cd - dt)
            agent.boost_timer = max(0.0, agent.boost_timer - dt)
            agent.dash_active_timer = max(0.0, agent.dash_active_timer - dt)

            move_idx, aim_mode, fire_btn, dash_btn = actions.get(aid, (0, 1, 0, 0))
            agent.last_action = (move_idx, aim_mode, fire_btn, dash_btn)

            sign = 1.0 if agent.team == "blue" else -1.0
            ego_dx, ego_dz = MOVE_DIRS[move_idx % 9]
            world_mdx = ego_dx * sign
            world_mdz = ego_dz * sign

            speed = 7.3
            if agent.carrying_flag:
                speed *= 0.88
            if agent.boost_timer > 0.0:
                speed *= 1.38

            # Dash trigger
            if dash_btn == 1 and agent.dash_cd <= 0.0 and (abs(world_mdx) > 0.01 or abs(world_mdz) > 0.01):
                agent.dash_cd = self.timers.abilities.dash_cooldown_sec
                agent.dash_active_timer = self.timers.abilities.dash_duration_sec
                agent.vx = world_mdx * 16.5
                agent.vz = world_mdz * 16.5
                agent.vy = 2.8
                # Reward reactive dodge when an enemy bolt is nearby
                for p in self.projectiles:
                    if p.team != agent.team and math.hypot(p.x - agent.x, p.z - agent.z) < 5.2:
                        rewards[aid] += 0.22 * focus["survival"]
                        break

            if agent.dash_active_timer > 0.0:
                # Maintain dash burst velocity with light damping
                agent.vx *= 0.92
                agent.vz *= 0.92
            else:
                target_vx = world_mdx * speed
                target_vz = world_mdz * speed
                blend = 0.38
                agent.vx += (target_vx - agent.vx) * blend
                agent.vz += (target_vz - agent.vz) * blend

            agent.x += agent.vx * dt
            agent.z += agent.vz * dt

            # Vertical hop physics for 3D visual flair
            if agent.y > 0.0 or agent.vy > 0.0:
                agent.y += agent.vy * dt
                agent.vy -= 14.0 * dt
                if agent.y <= 0.0:
                    agent.y = 0.0
                    agent.vy = 0.0

            bumped = self._resolve_agent_collisions(agent)
            if bumped:
                rewards[aid] -= 0.025

            agent.aim_angle = self._compute_aim_angle(agent, aim_mode % 5, world_mdx, world_mdz)

            # Passive home base resupply in depots mode
            if self.ammo_mode == "depots" and agent.ammo < agent.max_ammo:
                bx, bz = self.base_positions[agent.team]
                if math.hypot(agent.x - bx, agent.z - bz) <= 3.3:
                    agent.reload_acc += dt
                    if agent.reload_acc >= self.timers.abilities.base_ammo_reload_sec:
                        agent.reload_acc = 0.0
                        was_low = agent.ammo <= 2
                        agent.ammo = min(agent.max_ammo, agent.ammo + 1)
                        if was_low:
                            rewards[aid] += 0.35
                else:
                    agent.reload_acc = 0.0

            # Finite-ammo pulse blaster (no firing rules: every trigger pull with ammo fires;
            # trigger discipline is learned purely from the reward signal during training)
            if fire_btn == 1 and agent.fire_cd <= 0.0:
                if self.ammo_mode != "unlimited" and agent.ammo <= 0:
                    agent.fire_cd = self.timers.abilities.empty_fire_cooldown_sec
                    rewards[aid] -= 0.20
                    self.trigger_rewards[aid] = -0.20
                else:
                    ca = math.cos(agent.aim_angle)
                    sa = math.sin(agent.aim_angle)
                    enemy_team = "amber" if agent.team == "blue" else "blue"
                    has_target = any(
                        e.alive
                        and math.hypot(e.x - agent.x, e.z - agent.z) <= self.BLASTER_RANGE
                        and self.has_line_of_sight(agent.x, agent.z, e.x, e.z)
                        for e in self.agents.values()
                        if e.team == enemy_team
                    )
                    aim_clear = (
                        self._ray_clearance(agent.x, agent.z, ca, sa, max_dist=self.BLASTER_RANGE)
                        * self.BLASTER_RANGE
                    )
                    agent.fire_cd = self.timers.abilities.fire_cooldown_sec
                    if self.ammo_mode != "unlimited":
                        agent.ammo = max(0, agent.ammo - 1)
                    agent.shots_fired += 1
                    bolt_speed = 23.0
                    self.projectiles.append(
                        Projectile(
                            id=self._proj_seq,
                            owner_id=agent.id,
                            team=agent.team,
                            x=agent.x + ca * 0.85,
                            y=0.95 + agent.y,
                            z=agent.z + sa * 0.85,
                            vx=ca * bolt_speed,
                            vz=sa * bolt_speed,
                            ttl=self.timers.abilities.projectile_ttl_sec,
                        )
                    )
                    self._proj_seq += 1
                    if has_target and aim_clear >= 1.5:
                        shot_r = 0.35 * focus["combat"]
                    else:
                        shot_r = (
                            -0.05
                            if self.ammo_mode == "unlimited"
                            else (-0.75 if agent.ammo <= 2 else -0.55)
                        )
                    rewards[aid] += shot_r
                    # Trigger-credit channel: immediate shot outcome plus the wall-spark
                    # penalty this bolt will incur later (aim ray blocked by cover, no target).
                    wall_bound = (not has_target) and aim_clear < self.BLASTER_RANGE * 0.97
                    self.trigger_rewards[aid] = shot_r + (
                        (-0.05 if self.ammo_mode == "unlimited" else -0.25) if wall_bound else 0.0
                    )

            # Dense potential shaping toward obstacle-free steering subtarget
            if aid in prev_subtarget:
                sx, sz, prev_d = prev_subtarget[aid]
                curr_d = math.hypot(sx - agent.x, sz - agent.z)
                delta = prev_d - curr_d
                weight = 0.62 * focus["flag_progress"] if agent.carrying_flag else 0.24
                rewards[aid] += delta * weight

        # 3. Agent-agent soft separation
        alive_agents = [a for a in self.agents.values() if a.alive]
        for i in range(len(alive_agents)):
            for j in range(i + 1, len(alive_agents)):
                a1, a2 = alive_agents[i], alive_agents[j]
                dx = a2.x - a1.x
                dz = a2.z - a1.z
                dist = math.hypot(dx, dz)
                min_d = self.AGENT_RADIUS * 1.95
                if 1e-6 < dist < min_d:
                    overlap = (min_d - dist) * 0.5
                    nx, nz = dx / dist, dz / dist
                    a1.x -= nx * overlap
                    a1.z -= nz * overlap
                    a2.x += nx * overlap
                    a2.z += nz * overlap
                    self._resolve_agent_collisions(a1)
                    self._resolve_agent_collisions(a2)

        # 4. Update projectiles & combat hits
        surviving_proj: List[Projectile] = []
        for p in self.projectiles:
            p.ttl -= dt
            if p.ttl <= 0.0:
                continue
            p.x += p.vx * dt
            p.z += p.vz * dt

            if abs(p.x) > self.half_w or abs(p.z) > self.half_d:
                continue

            hit_wall = False
            for obs in self.obstacles:
                if obs.min_x <= p.x <= obs.max_x and obs.min_z <= p.z <= obs.max_z and p.y <= obs.h:
                    hit_wall = True
                    break
            if hit_wall:
                if p.owner_id in rewards:
                    rewards[p.owner_id] -= 0.05 if self.ammo_mode == "unlimited" else 0.25
                self.events.append({"type": "wall_spark", "x": round(p.x, 2), "z": round(p.z, 2), "team": p.team})
                continue

            hit_agent: Optional[AgentState] = None
            for target in alive_agents:
                if target.team == p.team or not target.alive:
                    continue
                if math.hypot(target.x - p.x, target.z - p.z) <= self.AGENT_RADIUS + 0.22:
                    hit_agent = target
                    break

            if hit_agent is not None:
                shooter = self.agents.get(p.owner_id)
                s_focus = self.reward_focus[p.team]
                t_focus = self.reward_focus[hit_agent.team]

                was_carrier = hit_agent.carrying_flag
                hit_agent.hp -= p.damage
                # Slight knockback
                kb = 0.08
                hit_agent.vx += p.vx * kb
                hit_agent.vz += p.vz * kb

                rewards[hit_agent.id] -= 0.55 * t_focus["survival"]
                if shooter is not None:
                    shooter.damage_dealt += p.damage
                    shooter.shots_hit += 1
                    hit_rew = 1.25 * s_focus["combat"]
                    if was_carrier:
                        hit_rew += 1.0
                    rewards[shooter.id] += hit_rew

                self.events.append(
                    {
                        "type": "hit",
                        "x": round(hit_agent.x, 2),
                        "z": round(hit_agent.z, 2),
                        "shooter": p.owner_id,
                        "target": hit_agent.id,
                        "team": p.team,
                    }
                )

                if hit_agent.hp <= 0.0:
                    self._eliminate_agent(hit_agent, shooter, rewards)
                continue

            surviving_proj.append(p)
        self.projectiles = surviving_proj

        # 5. Arena pads interaction
        for pad in self.pads:
            if not pad.active:
                continue
            if pad.kind == "ammo" and self.ammo_mode != "depots":
                continue
            for agent in alive_agents:
                if not agent.alive:
                    continue
                if math.hypot(agent.x - pad.x, agent.z - pad.z) <= pad.radius + self.AGENT_RADIUS * 0.6:
                    if pad.kind == "boost":
                        agent.boost_timer = self.timers.abilities.boost_duration_sec
                        pad.cooldown = pad.respawn_time
                        rewards[agent.id] += 0.65
                        self.events.append({"type": "pad", "kind": "boost", "agent": agent.id, "x": pad.x, "z": pad.z})
                        break
                    elif pad.kind == "repair" and agent.hp < 95.0:
                        agent.hp = min(115.0, agent.hp + 48.0)
                        pad.cooldown = pad.respawn_time
                        rewards[agent.id] += 0.85
                        self.events.append({"type": "pad", "kind": "repair", "agent": agent.id, "x": pad.x, "z": pad.z})
                        break
                    elif pad.kind == "ammo" and agent.ammo < agent.max_ammo:
                        was_low = agent.ammo <= 3
                        agent.ammo = min(agent.max_ammo, agent.ammo + 4)
                        pad.cooldown = pad.respawn_time
                        rewards[agent.id] += 1.5 if was_low else 0.45
                        self.events.append({"type": "pad", "kind": "ammo", "agent": agent.id, "x": pad.x, "z": pad.z})
                        break

        # 6. Flag mechanics (pickup, drop auto-return, touch return, capture)
        for team, flag in self.flags.items():
            if flag.carrier_id is not None:
                carrier = self.agents[flag.carrier_id]
                if carrier.alive:
                    flag.x = carrier.x
                    flag.z = carrier.z
                else:
                    flag.carrier_id = None
                    carrier.carrying_flag = False
                    flag.dropped_timer = self.timers.flag_auto_return_sec
            elif not flag.at_base:
                flag.dropped_timer -= dt
                if flag.dropped_timer <= 0.0:
                    flag.x, flag.z = flag.base_x, flag.base_z
                    flag.at_base = True
                    self.events.append({"type": "flag_auto_return", "team": team})

        for agent in self.agents.values():
            if not agent.alive:
                continue
            enemy_team = "amber" if agent.team == "blue" else "blue"
            enemy_flag = self.flags[enemy_team]
            own_flag = self.flags[agent.team]
            focus = self.reward_focus[agent.team]

            # Touch own dropped flag -> instant return!
            if not own_flag.at_base and own_flag.carrier_id is None:
                if math.hypot(agent.x - own_flag.x, agent.z - own_flag.z) <= 1.7:
                    own_flag.x, own_flag.z = own_flag.base_x, own_flag.base_z
                    own_flag.at_base = True
                    own_flag.dropped_timer = 0.0
                    agent.returns += 1
                    rewards[agent.id] += 2.6 * focus["flag_progress"]
                    self.events.append({"type": "flag_returned", "team": agent.team, "agent": agent.id})

            # Touch enemy available flag -> steal/pickup!
            if enemy_flag.carrier_id is None:
                if math.hypot(agent.x - enemy_flag.x, agent.z - enemy_flag.z) <= 1.75:
                    enemy_flag.carrier_id = agent.id
                    enemy_flag.at_base = False
                    agent.carrying_flag = True
                    rewards[agent.id] += 3.6 * focus["flag_progress"]
                    self.events.append({"type": "flag_taken", "team": enemy_team, "by_agent": agent.id, "by_team": agent.team})

            # Carry enemy flag home while own flag is at base -> CAPTURE!
            if agent.carrying_flag and own_flag.at_base:
                bx, bz = self.base_positions[agent.team]
                if math.hypot(agent.x - bx, agent.z - bz) <= 2.35:
                    agent.carrying_flag = False
                    agent.captures += 1
                    enemy_flag.carrier_id = None
                    enemy_flag.x, enemy_flag.z = enemy_flag.base_x, enemy_flag.base_z
                    enemy_flag.at_base = True
                    self.scores[agent.team] += 1

                    rewards[agent.id] += 10.0 * focus["flag_progress"]
                    for mate in self.agents.values():
                        if mate.team == agent.team and mate.id != agent.id:
                            rewards[mate.id] += 3.5 * focus["flag_progress"]
                        elif mate.team == enemy_team:
                            rewards[mate.id] -= 4.0

                    self.events.append({"type": "flag_captured", "by_team": agent.team, "by_agent": agent.id, "scores": dict(self.scores)})

        # 7. Round clock & victory check
        self.time_left = max(0.0, self.time_left - dt)
        round_done = (
            self.scores["blue"] >= self.score_to_win
            or self.scores["amber"] >= self.score_to_win
            or self.time_left <= 0.0
        )

        info: Dict = {"events": self.events, "round_done": round_done, "trigger_rewards": self.trigger_rewards}
        if round_done:
            winner = "draw"
            if self.scores["blue"] > self.scores["amber"]:
                winner = "blue"
                self.total_wins["blue"] += 1
            elif self.scores["amber"] > self.scores["blue"]:
                winner = "amber"
                self.total_wins["amber"] += 1
            info["winner"] = winner
            info["round_summary"] = self.build_round_summary(winner)

        return self.get_observations(), rewards, round_done, info

    def _eliminate_agent(
        self,
        victim: AgentState,
        shooter: Optional[AgentState],
        rewards: Dict[str, float],
    ) -> None:
        victim.hp = 0.0
        victim.alive = False
        victim.respawn_timer = self.timers.bot_respawn_sec
        victim.deaths += 1
        victim.vx = victim.vz = 0.0
        rewards[victim.id] -= 2.2 * self.reward_focus[victim.team]["survival"]

        if shooter is not None:
            shooter.kills += 1
            rewards[shooter.id] += 2.2 * self.reward_focus[shooter.team]["combat"]

        if victim.carrying_flag:
            enemy_team = "amber" if victim.team == "blue" else "blue"
            ef = self.flags[enemy_team]
            ef.carrier_id = None
            ef.at_base = False
            ef.x, ef.z = victim.x, victim.z
            ef.dropped_timer = self.timers.flag_auto_return_sec
            victim.carrying_flag = False
            self.events.append({"type": "flag_dropped", "team": enemy_team, "x": round(victim.x, 2), "z": round(victim.z, 2)})

        self.events.append(
            {
                "type": "elimination",
                "victim": victim.id,
                "killer": shooter.id if shooter else None,
                "team": victim.team,
                "x": round(victim.x, 2),
                "z": round(victim.z, 2),
            }
        )

    def build_tactical_snapshot(self, team: str) -> Dict:
        """Compact state summary sent to the System-2 LLM Strategic Commander."""
        enemy_team = "amber" if team == "blue" else "blue"
        allies = [a for a in self.agents.values() if a.team == team]
        enemies = [a for a in self.agents.values() if a.team == enemy_team]

        def flag_desc(f: FlagState) -> Dict:
            status = "at_base" if f.at_base else (f"carried_by_{f.carrier_id}" if f.carrier_id else "dropped_on_field")
            return {"status": status, "pos": [round(f.x, 1), round(f.z, 1)], "carrier": f.carrier_id}

        return {
            "team": team,
            "arena": {
                "half_w": self.half_w,
                "half_d": self.half_d,
                "team_size": self.team_size,
                "own_base": list(self.base_positions[team]),
                "enemy_base": list(self.base_positions[enemy_team]),
            },
            "round": self.round_number,
            "time_left_sec": round(self.time_left, 1),
            "score": {"us": self.scores[team], "enemy": self.scores[enemy_team]},
            "our_flag": flag_desc(self.flags[team]),
            "enemy_flag": flag_desc(self.flags[enemy_team]),
            "allies": [
                {
                    "id": a.id,
                    "alive": a.alive,
                    "respawn_in": round(a.respawn_timer, 1) if not a.alive else 0.0,
                    "hp": round(a.hp),
                    "ammo": a.ammo,
                    "max_ammo": a.max_ammo,
                    "pos": [round(a.x, 1), round(a.z, 1)],
                    "carrying_flag": a.carrying_flag,
                    "role": a.directive.role,
                    "boosted": a.boost_timer > 0.0,
                }
                for a in allies
            ],
            "enemies": [
                {
                    "id": e.id,
                    "alive": e.alive,
                    "respawn_in": round(e.respawn_timer, 1) if not e.alive else 0.0,
                    "hp": round(e.hp),
                    "ammo": e.ammo,
                    "pos": [round(e.x, 1), round(e.z, 1)],
                    "carrying_flag": e.carrying_flag,
                }
                for e in enemies
            ],
            "pads": [
                {"id": p.id, "kind": p.kind, "pos": [p.x, p.z], "ready": p.active}
                for p in self.pads
            ],
        }

    def build_round_summary(self, winner: str) -> Dict:
        summary: Dict = {
            "round": self.round_number,
            "winner": winner,
            "scores": dict(self.scores),
            "teams": {},
        }
        for team in ("blue", "amber"):
            mates = [a for a in self.agents.values() if a.team == team]
            summary["teams"][team] = {
                "captures": self.scores[team],
                "kills": sum(a.kills for a in mates),
                "deaths": sum(a.deaths for a in mates),
                "returns": sum(a.returns for a in mates),
                "damage_dealt": round(sum(a.damage_dealt for a in mates)),
            }
        return summary

    def serialize_frame(self) -> Dict:
        """Compact JSON frame streamed over WebSockets to the Three.js 3D viewer."""
        return {
            "round": self.round_number,
            "time_left": round(self.time_left, 1),
            "ammo_mode": self.ammo_mode,
            "scores": self.scores,
            "total_wins": self.total_wins,
            "flags": {
                t: {
                    "x": round(f.x, 2),
                    "z": round(f.z, 2),
                    "base_x": f.base_x,
                    "base_z": f.base_z,
                    "at_base": f.at_base,
                    "carrier_id": f.carrier_id,
                }
                for t, f in self.flags.items()
            },
            "pads": [
                {
                    "id": p.id,
                    "kind": p.kind,
                    "x": p.x,
                    "z": p.z,
                    "active": p.active,
                    "cooldown": round(p.cooldown, 1),
                }
                for p in self.pads
            ],
            "agents": [
                {
                    "id": a.id,
                    "team": a.team,
                    "x": round(a.x, 2),
                    "y": round(a.y, 2),
                    "z": round(a.z, 2),
                    "vx": round(a.vx, 2),
                    "vz": round(a.vz, 2),
                    "aim": round(a.aim_angle, 3),
                    "hp": round(a.hp, 1),
                    "ammo": a.ammo,
                    "max_ammo": a.max_ammo,
                    "shots_fired": a.shots_fired,
                    "shots_hit": a.shots_hit,
                    "alive": a.alive,
                    "respawn": round(a.respawn_timer, 1),
                    "carrying_flag": a.carrying_flag,
                    "boosted": a.boost_timer > 0.0,
                    "dashing": a.dash_active_timer > 0.0,
                    "role": a.directive.role,
                    "waypoint": [round(a.directive.waypoint[0], 1), round(a.directive.waypoint[1], 1)],
                    "aggression": round(a.directive.aggression, 2),
                    "thought": a.directive.thought,
                    "kills": a.kills,
                    "deaths": a.deaths,
                    "captures": a.captures,
                    "probs": a.last_action_probs,
                }
                for a in (self.agents[aid] for aid in self.agent_order)
            ],
            "projectiles": [
                {
                    "id": p.id,
                    "team": p.team,
                    "x": round(p.x, 2),
                    "y": round(p.y, 2),
                    "z": round(p.z, 2),
                    "vx": round(p.vx, 1),
                    "vz": round(p.vz, 1),
                }
                for p in self.projectiles
            ],
            "events": self.events,
        }

    def serialize_map_layout(self) -> Dict:
        return {
            "half_w": self.half_w,
            "half_d": self.half_d,
            "team_size": self.team_size,
            "bases": self.base_positions,
            "obstacles": [
                {
                    "id": o.id,
                    "x": o.x,
                    "z": o.z,
                    "w": o.w,
                    "d": o.d,
                    "h": o.h,
                    "kind": o.kind,
                }
                for o in self.obstacles
            ],
            "pads": [
                {"id": p.id, "kind": p.kind, "x": p.x, "z": p.z, "radius": p.radius}
                for p in self.pads
            ],
        }
