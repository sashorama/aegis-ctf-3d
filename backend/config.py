"""Typed configuration loader for arena, pad, ability, flag, and commander timers."""

from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional, Union

DEFAULT_TIMERS_PATH = Path(__file__).resolve().parent.parent / "config" / "timers.json"


def _validate_positive_float(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Timer '{field_name}' must be a finite positive number, got {value!r}")
    fval = float(value)
    if not math.isfinite(fval) or fval <= 0.0:
        raise ValueError(f"Timer '{field_name}' must be a finite positive number, got {value!r}")
    return fval


def _validate_mapping(value: Any, section_name: str) -> Dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"Config section '{section_name}' must be a JSON object, got {type(value).__name__}")
    return value


@dataclass(frozen=True)
class PadTimers:
    boost_respawn_sec: float = 7.0
    repair_respawn_sec: float = 9.0
    ammo_respawn_sec: float = 10.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "boost_respawn_sec", _validate_positive_float(self.boost_respawn_sec, "pads.boost_respawn_sec"))
        object.__setattr__(self, "repair_respawn_sec", _validate_positive_float(self.repair_respawn_sec, "pads.repair_respawn_sec"))
        object.__setattr__(self, "ammo_respawn_sec", _validate_positive_float(self.ammo_respawn_sec, "pads.ammo_respawn_sec"))


@dataclass(frozen=True)
class AbilityTimers:
    fire_cooldown_sec: float = 0.5
    empty_fire_cooldown_sec: float = 0.25
    dash_cooldown_sec: float = 3.0
    dash_duration_sec: float = 0.22
    boost_duration_sec: float = 3.2
    base_ammo_reload_sec: float = 0.95
    projectile_ttl_sec: float = 0.78

    def __post_init__(self) -> None:
        object.__setattr__(self, "fire_cooldown_sec", _validate_positive_float(self.fire_cooldown_sec, "abilities.fire_cooldown_sec"))
        object.__setattr__(self, "empty_fire_cooldown_sec", _validate_positive_float(self.empty_fire_cooldown_sec, "abilities.empty_fire_cooldown_sec"))
        object.__setattr__(self, "dash_cooldown_sec", _validate_positive_float(self.dash_cooldown_sec, "abilities.dash_cooldown_sec"))
        object.__setattr__(self, "dash_duration_sec", _validate_positive_float(self.dash_duration_sec, "abilities.dash_duration_sec"))
        object.__setattr__(self, "boost_duration_sec", _validate_positive_float(self.boost_duration_sec, "abilities.boost_duration_sec"))
        object.__setattr__(self, "base_ammo_reload_sec", _validate_positive_float(self.base_ammo_reload_sec, "abilities.base_ammo_reload_sec"))
        object.__setattr__(self, "projectile_ttl_sec", _validate_positive_float(self.projectile_ttl_sec, "abilities.projectile_ttl_sec"))


@dataclass(frozen=True)
class CommanderTimers:
    periodic_interval_sec: float = 3.8
    urgent_flag_interval_sec: float = 1.1
    round_end_pause_sec: float = 1.8

    def __post_init__(self) -> None:
        object.__setattr__(self, "periodic_interval_sec", _validate_positive_float(self.periodic_interval_sec, "commander.periodic_interval_sec"))
        object.__setattr__(self, "urgent_flag_interval_sec", _validate_positive_float(self.urgent_flag_interval_sec, "commander.urgent_flag_interval_sec"))
        object.__setattr__(self, "round_end_pause_sec", _validate_positive_float(self.round_end_pause_sec, "commander.round_end_pause_sec"))


@dataclass(frozen=True)
class TimerConfig:
    round_duration_sec: float = 110.0
    bot_respawn_sec: float = 10.0
    flag_auto_return_sec: float = 14.0
    pads: PadTimers = field(default_factory=PadTimers)
    abilities: AbilityTimers = field(default_factory=AbilityTimers)
    commander: CommanderTimers = field(default_factory=CommanderTimers)

    def __post_init__(self) -> None:
        object.__setattr__(self, "round_duration_sec", _validate_positive_float(self.round_duration_sec, "round_duration_sec"))
        object.__setattr__(self, "bot_respawn_sec", _validate_positive_float(self.bot_respawn_sec, "bot_respawn_sec"))
        object.__setattr__(self, "flag_auto_return_sec", _validate_positive_float(self.flag_auto_return_sec, "flag_auto_return_sec"))

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def load_timer_config(path: Optional[Union[str, Path]] = None) -> TimerConfig:
    """Load timer configuration from JSON, merging partial overrides onto defaults."""
    env_path = os.environ.get("AEGIS_TIMERS_CONFIG")
    cfg_path = Path(path) if path is not None else (Path(env_path) if env_path else DEFAULT_TIMERS_PATH)

    if not cfg_path.exists():
        return TimerConfig()

    with cfg_path.open("r", encoding="utf-8") as f:
        raw = _validate_mapping(json.load(f), str(cfg_path))

    defaults = TimerConfig()

    pads_raw = _validate_mapping(raw.get("pads", {}), "pads")
    pads = PadTimers(
        boost_respawn_sec=pads_raw.get("boost_respawn_sec", defaults.pads.boost_respawn_sec),
        repair_respawn_sec=pads_raw.get("repair_respawn_sec", defaults.pads.repair_respawn_sec),
        ammo_respawn_sec=pads_raw.get("ammo_respawn_sec", defaults.pads.ammo_respawn_sec),
    )

    abilities_raw = _validate_mapping(raw.get("abilities", {}), "abilities")
    abilities = AbilityTimers(
        fire_cooldown_sec=abilities_raw.get("fire_cooldown_sec", defaults.abilities.fire_cooldown_sec),
        empty_fire_cooldown_sec=abilities_raw.get("empty_fire_cooldown_sec", defaults.abilities.empty_fire_cooldown_sec),
        dash_cooldown_sec=abilities_raw.get("dash_cooldown_sec", defaults.abilities.dash_cooldown_sec),
        dash_duration_sec=abilities_raw.get("dash_duration_sec", defaults.abilities.dash_duration_sec),
        boost_duration_sec=abilities_raw.get("boost_duration_sec", defaults.abilities.boost_duration_sec),
        base_ammo_reload_sec=abilities_raw.get("base_ammo_reload_sec", defaults.abilities.base_ammo_reload_sec),
        projectile_ttl_sec=abilities_raw.get("projectile_ttl_sec", defaults.abilities.projectile_ttl_sec),
    )

    commander_raw = _validate_mapping(raw.get("commander", {}), "commander")
    commander = CommanderTimers(
        periodic_interval_sec=commander_raw.get("periodic_interval_sec", defaults.commander.periodic_interval_sec),
        urgent_flag_interval_sec=commander_raw.get("urgent_flag_interval_sec", defaults.commander.urgent_flag_interval_sec),
        round_end_pause_sec=commander_raw.get("round_end_pause_sec", defaults.commander.round_end_pause_sec),
    )

    return TimerConfig(
        round_duration_sec=raw.get("round_duration_sec", defaults.round_duration_sec),
        bot_respawn_sec=raw.get("bot_respawn_sec", defaults.bot_respawn_sec),
        flag_auto_return_sec=raw.get("flag_auto_return_sec", defaults.flag_auto_return_sec),
        pads=pads,
        abilities=abilities,
        commander=commander,
    )


DEFAULT_ARENA_PATH = Path(__file__).resolve().parent.parent / "config" / "arena.json"


def _validate_int_range(value: Any, field_name: str, min_val: int, max_val: Optional[int] = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"Arena config '{field_name}' must be an integer, got {value!r}")
    if value < min_val or (max_val is not None and value > max_val):
        bound = f"[{min_val}, {max_val}]" if max_val is not None else f">= {min_val}"
        raise ValueError(f"Arena config '{field_name}' must be in {bound}, got {value!r}")
    return value


def _validate_min_float(value: Any, field_name: str, min_val: float) -> float:
    fval = _validate_positive_float(value, field_name)
    if fval < min_val:
        raise ValueError(f"Arena config '{field_name}' must be >= {min_val}, got {value!r}")
    return fval


@dataclass(frozen=True)
class ArenaConfig:
    team_size: int = 7
    half_w: float = 36.0
    half_d: float = 24.0
    score_to_win: int = 3

    def __post_init__(self) -> None:
        object.__setattr__(self, "team_size", _validate_int_range(self.team_size, "team_size", 1, 12))
        object.__setattr__(self, "half_w", _validate_min_float(self.half_w, "half_w", 16.0))
        object.__setattr__(self, "half_d", _validate_min_float(self.half_d, "half_d", 12.0))
        object.__setattr__(self, "score_to_win", _validate_int_range(self.score_to_win, "score_to_win", 1))

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def load_arena_config(path: Optional[Union[str, Path]] = None) -> ArenaConfig:
    """Load arena configuration from JSON, merging partial overrides onto defaults."""
    env_path = os.environ.get("AEGIS_ARENA_CONFIG")
    cfg_path = Path(path) if path is not None else (Path(env_path) if env_path else DEFAULT_ARENA_PATH)

    if not cfg_path.exists():
        return ArenaConfig()

    with cfg_path.open("r", encoding="utf-8") as f:
        raw = _validate_mapping(json.load(f), str(cfg_path))

    defaults = ArenaConfig()
    return ArenaConfig(
        team_size=raw.get("team_size", defaults.team_size),
        half_w=raw.get("half_w", defaults.half_w),
        half_d=raw.get("half_d", defaults.half_d),
        score_to_win=raw.get("score_to_win", defaults.score_to_win),
    )

