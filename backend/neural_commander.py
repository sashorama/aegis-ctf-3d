"""
System-2 Neural Strategic Commander: Entity-Transformer + Causal Squad Decoder.

Distilled from Ollama Cloud gemma4:31b into a ~5.5M-parameter PyTorch model
that runs in ~5-10 ms on CPU with zero API cost, zero JSON parsing failures,
and joint 7-bot squad coordination (avoiding independent-decision herd bugs).
"""

from __future__ import annotations

import math
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROLES = ("STRIKER", "INTERCEPTOR", "GUARDIAN", "SCAVENGER")
ROLE_TO_IDX = {r: i for i, r in enumerate(ROLES)}

MACRO_PLAYS = (
    "BLITZ_FLAG",
    "ESCORT_CARRIER",
    "RECOVER_FLAG",
    "POWER_PLAY",
    "DEFEND_SHORTHANDED",
    "AMMO_ROTATION",
    "BALANCED_CONTROL",
)
PLAY_TO_IDX = {p: i for i, p in enumerate(MACRO_PLAYS)}

GRID_X = 9
GRID_Z = 6
NUM_ZONES = GRID_X * GRID_Z  # 54 tactical arena zones
ENTITY_FEAT_DIM = 24
MAX_ALLIES = 12


def waypoint_to_zone_residual(
    x: float, z: float, half_w: float, half_d: float, sign: float, z_sign: float = 1.0
) -> Tuple[int, float, float]:
    """Convert world (x, z) to canonical ego-mirrored zone index (0..53) + cell residual [-0.5, 0.5]."""
    nx = max(-0.999, min(0.999, (x / max(1.0, half_w)) * sign))
    nz = max(-0.999, min(0.999, (z / max(1.0, half_d)) * z_sign))
    gx_f = (nx + 1.0) * 0.5 * GRID_X
    gz_f = (nz + 1.0) * 0.5 * GRID_Z
    ix = min(GRID_X - 1, max(0, int(gx_f)))
    iz = min(GRID_Z - 1, max(0, int(gz_f)))
    rx = max(-0.5, min(0.5, gx_f - (ix + 0.5)))
    rz = max(-0.5, min(0.5, gz_f - (iz + 0.5)))
    return iz * GRID_X + ix, rx, rz


def zone_residual_to_waypoint(
    zone_idx: int, rx: float, rz: float, half_w: float, half_d: float, sign: float
) -> List[float]:
    """Invert canonical zone + residual back into world (x, z) coordinates."""
    iz = zone_idx // GRID_X
    ix = zone_idx % GRID_X
    gx_f = ix + 0.5 + max(-0.5, min(0.5, rx))
    gz_f = iz + 0.5 + max(-0.5, min(0.5, rz))
    nx = (gx_f / GRID_X) * 2.0 - 1.0
    nz = (gz_f / GRID_Z) * 2.0 - 1.0
    wx = max(-half_w + 1.5, min(half_w - 1.5, nx * half_w * sign))
    wz = max(-half_d + 1.5, min(half_d - 1.5, nz * half_d))
    return [round(float(wx), 1), round(float(wz), 1)]


def infer_macro_play_label(snapshot: Dict[str, Any], directives: Dict[str, Dict[str, Any]]) -> int:
    """Derive a clean auxiliary macro-play supervision label from state + teacher roles."""
    of = snapshot.get("our_flag") or {}
    ef = snapshot.get("enemy_flag") or {}
    allies = snapshot.get("allies") or []
    enemies = snapshot.get("enemies") or []
    us_alive = sum(1 for a in allies if a.get("alive"))
    en_alive = sum(1 for e in enemies if e.get("alive"))
    long_down_en = sum(1 for e in enemies if not e.get("alive") and float(e.get("respawn_in", 0.0)) >= 3.5)

    role_counts = {r: 0 for r in ROLES}
    for d in directives.values():
        r = str(d.get("role", "")).upper()
        if r in role_counts:
            role_counts[r] += 1

    ef_status = str(ef.get("status", "at_base"))
    of_status = str(of.get("status", "at_base"))

    if "carried" in ef_status and of_status == "at_base":
        return PLAY_TO_IDX["ESCORT_CARRIER"]
    if of_status != "at_base":
        return PLAY_TO_IDX["RECOVER_FLAG"]
    if us_alive <= en_alive - 2:
        return PLAY_TO_IDX["DEFEND_SHORTHANDED"]
    if long_down_en >= 2 or us_alive >= en_alive + 2:
        return PLAY_TO_IDX["POWER_PLAY"]
    if role_counts["SCAVENGER"] >= max(2, len(allies) // 3):
        return PLAY_TO_IDX["AMMO_ROTATION"]
    if role_counts["STRIKER"] >= max(3, len(allies) // 2):
        return PLAY_TO_IDX["BLITZ_FLAG"]
    return PLAY_TO_IDX["BALANCED_CONTROL"]


def encode_snapshot(
    snapshot: Dict[str, Any], z_flip: bool = False
) -> Tuple[np.ndarray, List[str], Dict[str, float]]:
    """
    Encode a tactical snapshot dict into a canonical ego-mirrored token matrix (N_tokens, 24).
    Token layout: [Global(1), Allies(N_a), Enemies(N_e), Flags(2), Pads(N_p)].
    """
    team = snapshot.get("team", "blue")
    sign = 1.0 if team == "blue" else -1.0
    z_sign = -1.0 if z_flip else 1.0

    arena = snapshot.get("arena") or {}
    half_w = float(arena.get("half_w", 36.0))
    half_d = float(arena.get("half_d", 24.0))
    span = max(1.0, half_w * 2.0)

    own_base = arena.get("own_base") or ([-half_w * (20.0 / 24.0), 0.0] if team == "blue" else [half_w * (20.0 / 24.0), 0.0])
    enemy_base = arena.get("enemy_base") or ([half_w * (20.0 / 24.0), 0.0] if team == "blue" else [-half_w * (20.0 / 24.0), 0.0])
    obx, obz = float(own_base[0]), float(own_base[1])
    ebx, ebz = float(enemy_base[0]), float(enemy_base[1])

    allies = snapshot.get("allies") or []
    enemies = snapshot.get("enemies") or []
    pads = snapshot.get("pads") or []
    of = snapshot.get("our_flag") or {"status": "at_base", "pos": [obx, obz]}
    ef = snapshot.get("enemy_flag") or {"status": "at_base", "pos": [ebx, ebz]}
    ofp = of.get("pos", [obx, obz])
    efp = ef.get("pos", [ebx, ebz])

    score = snapshot.get("score") or {"us": 0, "enemy": 0}
    n_allies = max(1, len(allies))
    n_enemies = max(1, len(enemies))

    us_alive = sum(1 for a in allies if a.get("alive"))
    en_alive = sum(1 for e in enemies if e.get("alive"))
    long_down_en = sum(1 for e in enemies if not e.get("alive") and float(e.get("respawn_in", 0.0)) >= 3.5)
    long_down_us = sum(1 for a in allies if not a.get("alive") and float(a.get("respawn_in", 0.0)) >= 3.0)
    us_avg_ammo = float(np.mean([float(a.get("ammo", 6)) / max(1.0, float(a.get("max_ammo", 6))) for a in allies])) if allies else 1.0
    en_avg_ammo = float(np.mean([float(e.get("ammo", 6)) / 6.0 for e in enemies])) if enemies else 1.0

    def flag_flags(f_dict: Dict[str, Any]) -> Tuple[float, float, float]:
        st = str(f_dict.get("status", "at_base"))
        at_b = 1.0 if st == "at_base" else 0.0
        drop = 1.0 if "dropped" in st else 0.0
        carr = 1.0 if "carried" in st else 0.0
        return at_b, drop, carr

    of_at, of_drop, of_car = flag_flags(of)
    ef_at, ef_drop, ef_car = flag_flags(ef)

    tokens: List[np.ndarray] = []

    # 0. Global token (type 0)
    g = np.zeros(ENTITY_FEAT_DIM, dtype=np.float32)
    g[0] = 1.0
    g[5] = float(snapshot.get("time_left_sec", 60.0)) / 110.0
    g[6] = float(score.get("us", 0)) / 3.0
    g[7] = float(score.get("enemy", 0)) / 3.0
    g[8] = (float(score.get("us", 0)) - float(score.get("enemy", 0))) / 3.0
    g[9] = us_alive / float(n_allies)
    g[10] = en_alive / float(n_enemies)
    g[11] = (us_alive - en_alive) / float(max(n_allies, n_enemies))
    g[12] = us_avg_ammo
    g[13] = en_avg_ammo
    g[14] = of_at
    g[15] = of_drop
    g[16] = of_car
    g[17] = ef_at
    g[18] = ef_drop
    g[19] = ef_car
    g[20] = long_down_en / float(n_enemies)
    g[21] = long_down_us / float(n_allies)
    g[22] = half_w / 36.0
    g[23] = half_d / 24.0
    tokens.append(g)

    # 1. Ally tokens (type 1)
    ally_ids: List[str] = []
    for idx, a in enumerate(allies):
        ally_ids.append(str(a["id"]))
        ax, az = float(a["pos"][0]), float(a["pos"][1])
        max_am = max(1.0, float(a.get("max_ammo", 6)))
        am = float(a.get("ammo", 6))
        t = np.zeros(ENTITY_FEAT_DIM, dtype=np.float32)
        t[1] = 1.0
        t[5] = (ax / half_w) * sign
        t[6] = (az / half_d) * z_sign
        t[7] = 1.0 if a.get("alive") else 0.0
        t[8] = min(1.5, float(a.get("respawn_in", 0.0)) / 10.0)
        t[9] = float(a.get("hp", 100.0)) / 100.0
        t[10] = am / max_am
        t[11] = 1.0 if am > 0 else 0.0
        t[12] = 1.0 if am <= 1 else 0.0
        t[13] = 1.0 if a.get("carrying_flag") else 0.0
        t[14] = 1.0 if a.get("boosted") else 0.0
        r_idx = ROLE_TO_IDX.get(str(a.get("role", "STRIKER")).upper(), 0)
        t[15 + r_idx] = 1.0
        t[19] = math.hypot(ax - obx, az - obz) / span
        t[20] = math.hypot(ax - ebx, az - ebz) / span
        t[21] = math.hypot(ax - float(ofp[0]), az - float(ofp[1])) / span
        t[22] = math.hypot(ax - float(efp[0]), az - float(efp[1])) / span
        t[23] = idx / max(1.0, float(n_allies - 1))
        tokens.append(t)

    # 2. Enemy tokens (type 2)
    for e in enemies:
        ex, ez = float(e["pos"][0]), float(e["pos"][1])
        am = float(e.get("ammo", 6))
        t = np.zeros(ENTITY_FEAT_DIM, dtype=np.float32)
        t[2] = 1.0
        t[5] = (ex / half_w) * sign
        t[6] = (ez / half_d) * z_sign
        t[7] = 1.0 if e.get("alive") else 0.0
        t[8] = min(1.5, float(e.get("respawn_in", 0.0)) / 10.0)
        t[9] = float(e.get("hp", 100.0)) / 100.0
        t[10] = am / 6.0
        t[11] = 1.0 if am <= 1 else 0.0
        t[12] = 1.0 if e.get("carrying_flag") else 0.0
        t[13] = math.hypot(ex - obx, ez - obz) / span
        t[14] = math.hypot(ex - ebx, ez - ebz) / span
        t[15] = math.hypot(ex - float(ofp[0]), ez - float(ofp[1])) / span
        t[16] = math.hypot(ex - float(efp[0]), ez - float(efp[1])) / span
        tokens.append(t)

    # 3. Flag tokens (type 3: our_flag, enemy_flag)
    for is_en, f_dict, fp in ((0.0, of, ofp), (1.0, ef, efp)):
        fx, fz = float(fp[0]), float(fp[1])
        at_b, drop, carr = flag_flags(f_dict)
        t = np.zeros(ENTITY_FEAT_DIM, dtype=np.float32)
        t[3] = 1.0
        t[5] = (fx / half_w) * sign
        t[6] = (fz / half_d) * z_sign
        t[7] = is_en
        t[8] = at_b
        t[9] = drop
        t[10] = carr
        t[11] = math.hypot(fx - obx, fz - obz) / span
        t[12] = math.hypot(fx - ebx, fz - ebz) / span
        tokens.append(t)

    # 4. Pad tokens (type 4)
    for p in pads:
        px, pz = float(p["pos"][0]), float(p["pos"][1])
        kind = str(p.get("kind", ""))
        t = np.zeros(ENTITY_FEAT_DIM, dtype=np.float32)
        t[4] = 1.0
        t[5] = (px / half_w) * sign
        t[6] = (pz / half_d) * z_sign
        t[7] = 1.0 if p.get("ready") else 0.0
        t[8] = 1.0 if kind == "boost" else 0.0
        t[9] = 1.0 if kind == "repair" else 0.0
        t[10] = 1.0 if kind == "ammo" else 0.0
        tokens.append(t)

    meta = {"half_w": half_w, "half_d": half_d, "sign": sign, "n_allies": float(len(ally_ids))}
    return np.stack(tokens, axis=0), ally_ids, meta


class AegisCommanderNet(nn.Module):
    """
    ~5.5M-parameter Entity-Transformer + Causal Squad Decoder for 7v7 CTF Command.

    - Arena Encoder (4 layers, d_model=256, 8 heads, d_ff=1024): joint attention
      over Global + 7 Allies + 7 Enemies + 2 Flags + 10 Pads.
    - Causal Squad Decoder (2 layers, d_model=256, 8 heads, d_ff=1024): assigns
      allies sequentially so ally k sees roles & zones already claimed by 0..k-1.
    """

    def __init__(
        self,
        feat_dim: int = ENTITY_FEAT_DIM,
        d_model: int = 256,
        nhead: int = 8,
        num_enc_layers: int = 4,
        num_dec_layers: int = 2,
        dim_feedforward: int = 1024,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.input_proj = nn.Sequential(
            nn.Linear(feat_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_enc_layers, enable_nested_tensor=False)

        dec_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=num_dec_layers)

        # Previous-step action embeddings for autoregressive squad coordination
        self.bos_action_emb = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.bos_action_emb, std=0.02)
        self.role_emb = nn.Embedding(len(ROLES), d_model)
        self.zone_emb = nn.Embedding(NUM_ZONES, d_model)
        self.cont_action_proj = nn.Linear(3, d_model)  # (rx, rz, aggr)
        self.step_emb = nn.Embedding(MAX_ALLIES, d_model)
        self.dec_in_norm = nn.LayerNorm(d_model)

        # Output heads
        self.play_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, len(MACRO_PLAYS)),
        )
        self.role_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, len(ROLES)),
        )
        self.zone_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, NUM_ZONES),
        )
        self.res_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 2),
        )
        self.aggr_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model // 4),
            nn.GELU(),
            nn.Linear(d_model // 4, 1),
        )

    def encode(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.encoder(self.input_proj(tokens))

    def forward_teacher_forced(
        self,
        tokens: torch.Tensor,
        ally_order: torch.Tensor,
        tgt_roles: torch.Tensor,
        tgt_zones: torch.Tensor,
        tgt_res: torch.Tensor,
        tgt_aggr: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Parallel teacher-forced forward pass for supervised distillation.
        tokens: (B, T, 24)
        ally_order: (B, K) indices into tokens[:, 1:1+K] (0-based ally slot index)
        tgt_roles, tgt_zones: (B, K) aligned with ally_order
        tgt_res: (B, K, 2), tgt_aggr: (B, K) aligned with ally_order
        """
        bsz, k_len = ally_order.shape
        mem = self.encode(tokens)  # (B, T, D)
        play_logits = self.play_head(mem[:, 0])

        # Gather ally encodings in the requested decode order
        gather_idx = (ally_order + 1).unsqueeze(-1).expand(-1, -1, self.d_model)
        ally_enc = torch.gather(mem, 1, gather_idx)  # (B, K, D)

        # Build shifted-right previous action embeddings
        cont_in = torch.cat([tgt_res, tgt_aggr.unsqueeze(-1)], dim=-1)  # (B, K, 3)
        act_emb = self.role_emb(tgt_roles) + self.zone_emb(tgt_zones) + self.cont_action_proj(cont_in)
        bos = self.bos_action_emb.expand(bsz, 1, self.d_model)
        prev_act = torch.cat([bos, act_emb[:, :-1, :]], dim=1)  # (B, K, D)

        steps = torch.arange(k_len, device=tokens.device).unsqueeze(0)
        dec_in = self.dec_in_norm(ally_enc + prev_act + self.step_emb(steps))

        causal_mask = torch.triu(
            torch.full((k_len, k_len), float("-inf"), device=tokens.device), diagonal=1
        )
        dec_out = self.decoder(dec_in, mem, tgt_mask=causal_mask)  # (B, K, D)

        role_logits = self.role_head(dec_out)
        zone_logits = self.zone_head(dec_out)
        res_pred = 0.5 * torch.tanh(self.res_head(dec_out))
        aggr_pred = 0.1 + 0.9 * torch.sigmoid(self.aggr_head(dec_out).squeeze(-1))

        return {
            "global_feat": mem[:, 0],
            "play_logits": play_logits,
            "role_logits": role_logits,
            "zone_logits": zone_logits,
            "res_pred": res_pred,
            "aggr_pred": aggr_pred,
        }

    @torch.no_grad()
    def decode_autoregressive(
        self,
        tokens: torch.Tensor,
        n_allies: int,
        deterministic: bool = True,
        temperature: float = 0.7,
    ) -> Dict[str, Any]:
        """Autoregressively assign all N allies in ~5-8 ms on CPU."""
        mem = self.encode(tokens)  # (1, T, D)
        play_logits = self.play_head(mem[:, 0])
        play_probs = F.softmax(play_logits, dim=-1)[0]
        play_idx = int(torch.argmax(play_probs).item())
        play_conf = float(play_probs[play_idx].item())

        ally_enc = mem[:, 1 : 1 + n_allies, :]  # (1, K, D)
        prev_embs: List[torch.Tensor] = [self.bos_action_emb]  # each (1, 1, D)

        roles_out: List[int] = []
        zones_out: List[int] = []
        res_out: List[Tuple[float, float]] = []
        aggr_out: List[float] = []
        role_confs: List[float] = []

        for k in range(n_allies):
            prev_seq = torch.cat(prev_embs, dim=1)  # (1, k+1, D)
            steps = torch.arange(k + 1, device=tokens.device).unsqueeze(0)
            dec_in = self.dec_in_norm(ally_enc[:, : k + 1, :] + prev_seq + self.step_emb(steps))
            causal_mask = torch.triu(
                torch.full((k + 1, k + 1), float("-inf"), device=tokens.device), diagonal=1
            )
            dec_out = self.decoder(dec_in, mem, tgt_mask=causal_mask)
            hk = dec_out[:, -1, :]  # (1, D)

            r_logits = self.role_head(hk)
            z_logits = self.zone_head(hk)
            r_probs = F.softmax(r_logits / max(0.1, temperature), dim=-1)[0]
            z_probs = F.softmax(z_logits / max(0.1, temperature), dim=-1)[0]

            if deterministic:
                r_idx = int(torch.argmax(r_logits, dim=-1).item())
                z_idx = int(torch.argmax(z_logits, dim=-1).item())
            else:
                r_idx = int(torch.multinomial(r_probs, 1).item())
                z_idx = int(torch.multinomial(z_probs, 1).item())

            res_v = 0.5 * torch.tanh(self.res_head(hk))[0]
            aggr_v = float((0.1 + 0.9 * torch.sigmoid(self.aggr_head(hk))).item())
            rx, rz = float(res_v[0].item()), float(res_v[1].item())

            roles_out.append(r_idx)
            zones_out.append(z_idx)
            res_out.append((rx, rz))
            aggr_out.append(aggr_v)
            role_confs.append(float(F.softmax(r_logits, dim=-1)[0, r_idx].item()))

            if k + 1 < n_allies:
                r_t = torch.tensor([[r_idx]], device=tokens.device)
                z_t = torch.tensor([[z_idx]], device=tokens.device)
                c_t = torch.tensor([[[rx, rz, aggr_v]]], dtype=torch.float32, device=tokens.device)
                next_emb = self.role_emb(r_t) + self.zone_emb(z_t) + self.cont_action_proj(c_t)
                prev_embs.append(next_emb)

        return {
            "play_idx": play_idx,
            "play_conf": play_conf,
            "roles": roles_out,
            "zones": zones_out,
            "residuals": res_out,
            "aggrs": aggr_out,
            "role_confs": role_confs,
        }


class NeuralCommander:
    """CPU-fast System-2 Commander wrapping AegisCommanderNet."""

    def __init__(self, checkpoint_path: Optional[str] = None, deterministic: bool = True) -> None:
        self.device = torch.device("cpu")
        self.deterministic = deterministic
        self.checkpoint_path = checkpoint_path
        self.model = AegisCommanderNet().to(self.device)
        self.loaded = False
        if checkpoint_path and os.path.exists(checkpoint_path):
            self.load(checkpoint_path)
        self.model.eval()

    def load(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        self.model.load_state_dict(state)
        self.model.eval()
        self.loaded = True

    def save(self, path: str, metadata: Optional[Dict[str, Any]] = None) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({"model": self.model.state_dict(), "meta": metadata or {}}, path)

    def decide_sync(self, snapshot: Dict[str, Any]) -> Dict[str, Any]:
        t0 = time.perf_counter()
        toks_np, ally_ids, meta = encode_snapshot(snapshot, z_flip=False)
        toks_t = torch.from_numpy(toks_np).unsqueeze(0).to(self.device)

        out = self.model.decode_autoregressive(
            toks_t, n_allies=len(ally_ids), deterministic=self.deterministic
        )

        half_w = meta["half_w"]
        half_d = meta["half_d"]
        sign = meta["sign"]

        play_name = MACRO_PLAYS[out["play_idx"]].replace("_", " ").title()
        role_counts = {r: 0 for r in ROLES}
        directives: Dict[str, Dict[str, Any]] = {}

        for idx, aid in enumerate(ally_ids):
            role = ROLES[out["roles"][idx]]
            role_counts[role] += 1
            rx, rz = out["residuals"][idx]
            wp = zone_residual_to_waypoint(out["zones"][idx], rx, rz, half_w, half_d, sign)
            aggr = round(float(out["aggrs"][idx]), 2)
            conf = out["role_confs"][idx]
            directives[aid] = {
                "role": role,
                "waypoint": wp,
                "aggression": aggr,
                "thought": f"{role.title()} -> [{wp[0]:.0f},{wp[1]:.0f}] ({conf:.0%})",
            }

        comms = (
            f"{play_name}: {role_counts['STRIKER']}S {role_counts['INTERCEPTOR']}I "
            f"{role_counts['GUARDIAN']}G {role_counts['SCAVENGER']}R"
        )[:90]
        latency_ms = max(1, round((time.perf_counter() - t0) * 1000))
        return {
            "team_plan": f"Neural {play_name} ({out['play_conf']:.0%})",
            "comms": comms,
            "directives": directives,
            "source": "neural:aegis-cmd-5.5m",
            "latency_ms": latency_ms,
        }
