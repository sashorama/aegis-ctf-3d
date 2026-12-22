# Aegis CTF 3D — Neural Network Geometry, Training & Current Project State

> **Audience:** Developers and researchers reading this repository who want a complete, self-contained technical reference for the **System-1 neural network architecture**, **50-dimensional observation space**, **PPO self-play training loop**, **System-2 Strategic Commander integration**, **current implementation status**, and **empirical benchmark results**.

---

## 1. Current Project State & Architecture Overview

**Aegis CTF 3D** is a real-time **Capture-the-Flag** competitive simulation running on standard CPUs (configurable via `config/arena.json`, currently defaulting to **7v7** on a **`72 × 48`** stadium; supports `3v3` `48 × 32` through `12v12`). It pairs two distinct decision-making layers in a dual-system architecture:

1. **System 1 — Fast Motor Reflexes ([`backend/rl_agent.py`](../backend/rl_agent.py)):** A **`2×512`** (`587,283`-parameter / `2.24 MB` float32) PyTorch Actor-Critic MLP running at **25 Hz** (`40 ms` ticks). It handles micro-navigation, obstacle avoidance, reactive dash-dodging, target leading, and blaster firing. *(Compact `2×128` baseline = `48,531` params.)*
2. **System 2 — Strategic Commander & Meta-Coach ([`backend/llm_commander.py`](../backend/llm_commander.py)):** An asynchronous macro-strategist operating at ~**0.25 Hz** (every `3.8 s` or `1.1 s` after major flag/elimination events). It reads a compact JSON tactical snapshot, assigns roles (`STRIKER`, `INTERCEPTOR`, `GUARDIAN`, `SCAVENGER`), sets 2D arena waypoints, and adjusts reward shaping weights between rounds.

```mermaid
flowchart LR
    Env["CTFArenaEnv (25 Hz Physics, 7v7 / NvN)"] -->|"obs (2N x 50 float32)"| Sys1["System 1: MultiHeadActorCritic (PPO)"]
    Sys1 -->|"actions MultiDiscrete(9,5,2,2)"| Env
    Env -->|"tactical snapshot (~0.25 Hz)"| Sys2["System 2: StrategicCommander (Utility or LLM)"]
    Sys2 -->|"roles, waypoints, aggression"| Env
    Env -->|"WebSocket frame (JSON)"| UI["Three.js 3D Arena + HUD"]
    Env -->|"round summary"| Coach["Meta-Coach (reward_focus)"]
    Coach -->|"copied on Train RL burst"| TrainEnv["Headless Self-Play Env (PPOEngine)"]
```

### Repository File Map

| File | Purpose |
| --- | --- |
| [`config/arena.json`](../config/arena.json) | Centralized JSON config for arena dimensions (`half_w`, `half_d`), `team_size` (default `7` for 7v7), and `score_to_win` (override via `AEGIS_ARENA_CONFIG`). |
| [`config/timers.json`](../config/timers.json) | Centralized JSON config for round duration, bot respawn, flag auto-return, pad respawns, ability cooldowns/durations, and commander intervals (override via `AEGIS_TIMERS_CONFIG`). |
| [`backend/config.py`](../backend/config.py) | Stdlib-only typed `ArenaConfig` and `TimerConfig` loaders with partial-override merging and bounds validation. |
| [`backend/env.py`](../backend/env.py) | 25 Hz configurable NvN physics arena (`CTFArenaEnv`, `72 × 48` 7v7 default with `13` obstacles & `10` pads; `48 × 32` 3v3 compatible), 50-dim normalized ego-mirrored observations, AABB obstacle steering, projectile & flag rules, and dense/sparse reward shaping. |
| [`backend/rl_agent.py`](../backend/rl_agent.py) | `MultiHeadActorCritic` neural network (default **`2×512`**, `587,283` params), `PPOEngine` CPU self-play trainer, GAE advantage calculation, clipped PPO updates, and `rookie_policy` snapshot. |
| [`backend/llm_commander.py`](../backend/llm_commander.py) | `StrategicCommander`: instant built-in heuristic playbook (`_tactical_utility_brain`), pluggable Gemini / OpenAI / Ollama async clients, and `coach_between_rounds`. |
| [`backend/server.py`](../backend/server.py) | FastAPI + WebSocket `MatchCoordinator` driving the live 25 Hz loop, non-blocking System-2 scheduling, `POST /api/train` CPU bursts, and human `Pilot B1` overrides. |
| [`frontend/index.html`](../frontend/index.html) | HUD layout: scoreboard, speed/camera/training controls, squadron architecture selectors, comms feed, and bot telemetry inspector. |
| [`frontend/app.js`](../frontend/app.js) | Three.js 3D WebGL stadium renderer, projected thought bubbles, waypoint lines, RL sparkline chart, and WebSocket / keyboard+mouse pilot input. |
| [`frontend/styles.css`](../frontend/styles.css) | Dark-mode tactical HUD styling. |
| [`run.sh`](../run.sh) | Bootstraps `.venv` with CPU PyTorch + requirements, loads `.env`, and starts `uvicorn backend.server:app`. |
| [`README.md`](../README.md) | Quickstart setup and external LLM API instructions. |

> [!NOTE]
> **Current State Notes & Known Gaps**
> - **Doc/Code Observation Drift:** [`README.md`](../README.md) currently still mentions `OBS_DIM=47`, whereas [`backend/env.py`](../backend/env.py) implements **`OBS_DIM = 50`** (indices `47–49` were added in commit `f82bc89` for finite-ammo sensors). [`PPOEngine.load`](../backend/rl_agent.py) catches shape-mismatch `RuntimeError`s and resets stale checkpoints cleanly.
> - **Runtime Checkpoint Generation:** No pretrained checkpoint is committed to git (`checkpoints/` is gitignored). On first server start (`MatchCoordinator.initialize`), if `checkpoints/ppo_ctf.pt` is absent, the backend runs an automatic **12-update bootstrap burst** (`27,648` agent steps) on CPU before serving live matches.
> - **Single Shared Trained Policy:** Live matches share one `self.policy` across both teams (unless a team is set to `"rookie"`, which runs the frozen initial weights `self.rookie_policy`). Comparing different checkpoint generations or larger network widths in the 3D UI is not wired into `server.py` yet.
> - **Meta-Coach Coupling:** `coach_between_rounds` updates `self.env.reward_focus` at the end of every live round, but those weights only modify neural weights when a training burst is triggered (`POST /api/train`), at which point `trigger_training_burst` copies `reward_focus` into `_train_env`.

---

## 2. Arena Geometry & Ego-Mirrored Coordinate Frame

### Physical Constants & Arena Layout

Defined in [`CTFArenaEnv`](../backend/env.py) (with default dimensions loaded from [`config/arena.json`](../config/arena.json) and timers from [`config/timers.json`](../config/timers.json)):

- **Default `7v7` Stadium (`config/arena.json`):** `72 × 48` world units (`X ∈ [-36.0, +36.0]`, `Z ∈ [-24.0, +24.0]`), `team_size = 7` (`14` bots: `B1–B7` vs `A1–A7`), bases at `(±30.0, 0.0)`, **`13` obstacles** (9 scaled core + 4 outer flank bunkers), and **`10` pads** (6 scaled core + 4 wing ammo depots).
- **Baseline `3v3` Layout (`ArenaConfig(team_size=3, half_w=24.0, half_d=16.0)`):** `48 × 32` world units (`X ∈ [-24.0, +24.0]`, `Z ∈ [-16.0, +16.0]`, `Y` is vertical hop height).
- **Tick Rate:** `DT = 1/25 s = 0.04 s` (**25 Hz** physics simulation; frontend interpolates/renders up to 60 FPS).
- **Match Rules:** `round_duration_sec = 110.0 s`, `score_to_win = 3` captures, `AGENT_RADIUS = 0.75` units, `bot_respawn_sec = 10.0 s`.
- **Bases (3v3 baseline):** Cobalt (`blue`) at `(-20.0, 0.0)`, Amber (`amber`) at `(+20.0, 0.0)` (scales as `±round(half_w * 20/24, 1)`).
- **Roster (`agent_order`):** `["B1".."Bn", "A1".."An"]`.

#### Static Obstacles (9 Baseline 3v3 AABBs; +4 Flank Bunkers when `half_w >= 32.0`)

| ID | Center `(x, z)` | Size `(w × d × h)` | Role |
| --- | --- | --- | --- |
| `center_monolith` | `(0.0, 0.0)` | `3.0 × 5.4 × 3.4` | Blocks direct mid-lane LOS & bolts |
| `blue_shield` | `(-13.5, 0.0)` | `1.8 × 5.2 × 2.5` | Cobalt base cover wall |
| `amber_shield` | `(+13.5, 0.0)` | `1.8 × 5.2 × 2.5` | Amber base cover wall |
| `nw_pillar` / `ne_pillar` | `(±6.8, -7.0)` | `3.2 × 2.2 × 2.4` | North lane cover |
| `sw_pillar` / `se_pillar` | `(±6.8, +7.0)` | `3.2 × 2.2 × 2.4` | South lane cover |
| `north_ridge` | `(0.0, -11.8)` | `5.6 × 1.5 × 2.0` | North flank ridge |
| `south_ridge` | `(0.0, +11.8)` | `5.6 × 1.5 × 2.0` | South flank ridge |

#### Arena Pickup Pads (6 Baseline 3v3 Nodes; +4 Wing Ammo Depots on `team_size >= 5` or `half_w >= 32.0`)

| Pad IDs | Position `(x, z)` | Radius | Respawn | Effect |
| --- | --- | --- | --- | --- |
| `boost_north`, `boost_south` | `(0.0, ∓14.2)` | `1.55` | `7.0 s` | Sets `boost_timer = 3.2 s` (`1.38×` speed) |
| `repair_west`, `repair_east` | `(∓7.2, 0.0)` | `1.45` | `9.0 s` | Restores `+48 HP` (up to `115.0`) when `hp < 95` |
| `ammo_north`, `ammo_south` | `(0.0, ∓6.4)` | `1.45` | `10.0 s` | Grants `+4` ammo cells (up to `max_ammo = 6`) |

*Finite-Ammo Modes:* `ammo_mode` defaults to `"depots"` (`6` max cells, passive home-base reload of `+1` cell every `0.95 s` within `3.3` units of home base, plus mid Ammo Depots). `"strict"` disables base/depot resupply; `"unlimited"` disables ammo limits.

### Ego-Mirrored Symmetry (`sign`)

Because Blue spawns at `x = -20` facing `+X` and Amber spawns at `x = +20` facing `-X`, a naive network fed raw world coordinates would have to learn every skill twice (once going right, once going left).

Instead, [`CTFArenaEnv._build_obs`](../backend/env.py) and [`CTFArenaEnv.step`](../backend/env.py) multiply all directional X/Z components by:

$$\text{sign} = \begin{cases} +1.0 & \text{if team = blue} \\ -1.0 & \text{if team = amber} \end{cases}$$

From every bot's perspective inside the neural network:
- **Home base** is always in the negative mirrored X direction (`-20/24 = -0.833`).
- **Enemy base** is always in the positive mirrored X direction (`+0.833`).
- **Move index `1`** (`ego_dx = +1, ego_dz = 0`) always means *"advance toward the enemy side"*, regardless of which team the bot belongs to.

This guarantees **exact 180° rotational symmetry**, cutting sample complexity in half and allowing pure symmetric self-play where all 6 agents share one policy.

### Obstacle-Aware Subtarget Steering (`_steer_target`)

To prevent bots from getting stuck pushing straight into a wall toward a distant Commander waypoint:
1. `_effective_waypoint` returns the **home base coordinates** automatically if `agent.carrying_flag` is true (overriding any stale offensive waypoint), or `agent.directive.waypoint` otherwise.
2. `_steer_target` casts a line segment from `(agent.x, agent.z)` to `(tx, tz)` against all obstacles padded by `0.82` units. If clear, it feeds the direct unit vector into `obs[14:16]`. If blocked by an obstacle, it evaluates the 4 padded corners (`pad = 1.38`) of the nearest blocking AABB and returns the unit vector toward the shortest unobstructed corner path.

---

## 3. Input Space: 50-Dimensional Observation Vector (`OBS_DIM = 50`)

Every tick, [`_build_obs`](../backend/env.py) constructs a normalized `float32` vector of shape `(50,)` per agent (batched to `(2N, 50)` for inference; coordinates and distances divide by `half_w`, `half_d`, `half_w * 1.25`, and `half_w * 2.0`, shown below for the `48 × 32` 3v3 baseline):

| Indices | Group | Dim | Exact Features & Normalization |
| --- | --- | --- | --- |
| `0–3` | Self kinematics | 4 | `(x / 24)·sign`, `(z / 16)·sign`, `(vx / 15)·sign`, `(vz / 15)·sign` |
| `4–9` | Self vitals & timers | 6 | `hp / 100` (`0` if dead), `carrying_flag`, `fire_ready` (can fire on the **next** tick, `fire_cd <= DT`), `dash_ready` (same convention), `boost_active`, `time_left / 110` |
| `10–13` | Assigned Role | 4 | One-hot `[STRIKER, INTERCEPTOR, GUARDIAN, SCAVENGER]` |
| `14–17` | Steered Waypoint | 4 | `(sdx / sdist)·sign`, `(sdz / sdist)·sign`, `min(1.5, path_dist / 30)`, `aggression` |
| `18–21` | Enemy Flag | 4 | `(ef_dx / 48)·sign`, `(ef_dz / 32)·sign`, `min(1.5, dist / 48)`, status (`1.0` at base, `0.5` dropped, `0.0` carried) |
| `22–25` | Own Flag | 4 | `(of_dx / 48)·sign`, `(of_dz / 32)·sign`, `min(1.5, dist / 48)`, `1.0` if at base else `0.0` |
| `26–30` | Enemy slot #1 (**visible-first**: in-range LOS enemies sorted before hidden ones, then by distance) | 5 | `((en.x - x)/24)·sign`, `((en.z - z)/16)·sign`, `en.hp / 100`, `has_los` (`dist <= 18 u` & clear LOS), `en.carrying_flag` |
| `31–35` | Enemy slot #2 | 5 | Same 5 features for the 2nd enemy in visible-first order (`0` padded if fewer alive). In 7v7 this prevents two hidden close enemies from masking a third enemy that is actually in the line of fire. |
| `36–38` | Projectile Danger Sensor | 3 | Nearest approaching enemy bolt within `9.0 u` (`(p - a)·v_p > 0`): `((p.x-x)/9)·sign`, `((p.z-z)/9)·sign`, `1.0` |
| `39–46` | 8-Way Clearance Rays | 8 | Raycasts along 8 ego-mirrored compass angles up to `3.6 u`, normalized to `[0.0, 1.0]` |
| `47–49` | Finite-Ammo Sensors | 3 | `ammo / 6` (`1.0` if unlimited), `has_ammo` (`0/1`), `nearest_enemy_low_ammo` (`1.0` if `ammo <= 1`) |

---

## 4. Neural Network Geometry (`MultiHeadActorCritic`)

Defined in [`MultiHeadActorCritic`](../backend/rl_agent.py), the policy uses a **dual-tower (unshared trunk) MLP** with `Tanh` activations and orthogonal weight initialization. The default hidden width is now **`hidden = 512`** (`2×512`, **`587,283` parameters / `2.24 MB`** float32); the diagram and layer-breakdown table below document the compact `2×128` (`48,531` params) baseline reference:

```mermaid
flowchart TD
    Obs["Observation Tensor (B, 50)"] --> ActorL1["Actor Linear 50 → 128 + Tanh"]
    Obs --> CriticL1["Critic Linear 50 → 128 + Tanh"]

    ActorL1 --> ActorL2["Actor Linear 128 → 128 + Tanh"]
    ActorL2 --> MoveHead["move_head: 128 → 9"]
    ActorL2 --> AimHead["aim_head: 128 → 5"]
    ActorL2 --> FireHead["fire_head: 128 → 2"]
    ActorL2 --> DashHead["dash_head: 128 → 2"]

    CriticL1 --> CriticL2["Critic Linear 128 → 128 + Tanh"]
    CriticL2 --> ValueOut["Critic Value Head: 128 → 1"]
```

### Design Choices & Initialization
- **Separate Actor & Critic Backbones:** Unlike shared-backbone PPO networks, the Actor and Critic do not share weights. This avoids destructive interference between policy gradients and value-function regression scale changes, removing the need to carefully tune critic-loss gradients relative to actor-backbone features.
- **`Tanh` Activations:** Classic clean-RL PPO choice for bounded continuous/normalized observations (`[-1.5, +1.5]`), preventing dead-ReLU collapse in `128`- to `512`-wide MLPs.
- **Orthogonal Initialization (`_ortho_layer`):**
  - Hidden layers: `std = sqrt(2) ≈ 1.4142`, `bias = 0.0` (maintains activation variance across layers).
  - Critic output: `std = 1.0`, `bias = 0.0`.
  - All 4 Actor output heads: **`std = 0.01`**, `bias = 0.0`. Because initial logits stay near `0.0`, initial `Categorical` probabilities start nearly uniform (`~1/9`, `~1/5`, `~1/2`, `~1/2`), guaranteeing clean, unbiased early exploration.

### Exact Layer Shapes, Parameter Counts & Memory Footprint (`2×128` Baseline Reference)

In standard `torch.float32` (`4 bytes` = `32 bits` per weight/bias):

| Component | Layer | Shape (`in → out`) | Weights + Biases | Parameters | Memory (`float32`) |
| --- | --- | --- | --- | --- | --- |
| **Actor Backbone** | `actor_backbone.0` | `50 → 128` | `6,400 + 128` | `6,528` | `25.50 KB` |
| **Actor Backbone** | `actor_backbone.2` | `128 → 128` | `16,384 + 128` | `16,512` | `64.50 KB` |
| **Actor Head 0** | `move_head` | `128 → 9` | `1,152 + 9` | `1,161` | `4.54 KB` |
| **Actor Head 1** | `aim_head` | `128 → 5` | `640 + 5` | `645` | `2.52 KB` |
| **Actor Head 2** | `fire_head` | `128 → 2` | `256 + 2` | `258` | `1.01 KB` |
| **Actor Head 3** | `dash_head` | `128 → 2` | `256 + 2` | `258` | `1.01 KB` |
| *Actor Subtotal* | | | | **`25,362`** | **`99.07 KB`** |
| **Critic** | `critic.0` | `50 → 128` | `6,400 + 128` | `6,528` | `25.50 KB` |
| **Critic** | `critic.2` | `128 → 128` | `16,384 + 128` | `16,512` | `64.50 KB` |
| **Critic** | `critic.4` | `128 → 1` | `128 + 1` | `129` | `0.50 KB` |
| *Critic Subtotal* | | | | **`23,169`** | **`90.50 KB`** |
| **Total Network** | | | | **`48,531`** | **`194,124 B` (`189.57 KB` / `1,552,992 bits`)** |

Because the entire model fits in **~190 KB** (well inside L2 CPU cache), a 6-agent batched forward pass takes only **~1.59 ms** on a 2-core Xeon CPU (`< 4%` of the `40 ms` tick budget).

### Action Space: `MultiDiscrete([9, 5, 2, 2])`

Rather than enumerating a flat `9 × 5 × 2 × 2 = 180`-way softmax, the Actor outputs four conditionally independent `Categorical` distributions sharing `actor_backbone(obs)`. Joint log-probability and entropy are **masked by active state** (`alive` for move/aim, `fire_ready` for fire with `0.05×` entropy weight, `dash_ready` for dash with `0.5×` entropy weight) so cooldown and dead ticks cannot dilute trigger gradients:

$$\log \pi_\theta(a \mid s) = \sum_{i=0}^{3} m_i(s)\,\log \pi_{\theta,i}(a_i \mid s), \qquad H(\pi_\theta(\cdot \mid s)) = \sum_{i=0}^{3} w_i m_i(s)\,H\big(\pi_{\theta,i}(\cdot \mid s)\big)$$

| Head | Choices | Mechanics in [`CTFArenaEnv.step`](../backend/env.py) |
| --- | --- | --- |
| **`move_head`** | `9` | `0` = idle; `1–8` = 8 ego-mirrored compass directions (`speed = 7.3 u/s`, `×0.88` carrying flag, `×1.38` boosted, exponential velocity blend `0.38`). |
| **`aim_head`** | `5` | `0` = movement direction; `1` = lead nearest **visible in-range (`<= 18 u`)** enemy (else movement dir); `2` = lead priority visible target (flag carrier first, else lowest `hp + 0.04·dist`); `3`/`4` = lead `± 0.36 rad` peek offset (only if peek ray is clear). Lead falls back to direct pos if blocked by cover. |
| **`fire_head`** | `2` | `0` = hold; `1` = fire pulse bolt (`23.0 u/s`, `34.0` dmg, `0.78 s` TTL, `0.50 s` cooldown; `0.25 s` dry-click penalty if `ammo == 0`). **No firing rules:** every trigger pull with ammo physically fires; whether to shoot is learned entirely from reward (see *Trigger credit assignment* below). |
| **`dash_head`** | `2` | `0` = normal; `1` = burst dash along movement direction (`16.5 u/s` for `0.22 s` with `0.92` damping, `vy = 2.8` hop, `3.0 s` cooldown). |

---

## 5. Reinforcement Learning Training Pipeline (`PPOEngine`)

Training runs entirely in CPU self-play inside [`PPOEngine.train_burst`](../backend/rl_agent.py) on a dedicated headless `CTFArenaEnv(seed=42)`.

### When Training Runs
1. **Startup Bootstrap:** `MatchCoordinator.initialize` runs `12` PPO updates (`12 × 384 × 6 = 27,648` agent steps) if `checkpoints/ppo_ctf.pt` does not exist.
2. **On-Demand UI Bursts:** Clicking **Train RL (+18k)** calls `POST /api/train` with `updates = 8` (`18,432` agent steps; the API clamps `updates` to `[2, 40]`). Live match simulation pauses during the burst (running in `asyncio.to_thread`), copies `reward_focus` from the live arena into `_train_env`, trains, saves `checkpoints/ppo_ctf.pt`, and resumes.
3. **Reset to Rookie:** Clicking **Wipe RL** (`POST /api/reset_rl`) restores `self.policy` from the frozen initial `self.rookie_policy` snapshot and clears step/update counters.

### Self-Play Rollout & Directive Conditioning
Each update executes **`horizon = 384` simulation ticks** (`15.36 s` of arena time) across all **`6` agents** (`2,304` transitions per update):
- **Shared Symmetric Policy:** All 6 agents (`B1–B3` vs. `A1–A3`) act stochastically (`deterministic=False`) from `self.policy`.
- **Randomized Tactical Drills (`_assign_diverse_training_directives`):** Every `192` ticks (`7.68 s`) and on every round reset, both teams receive freshly sampled `(role, waypoint, aggression)` orders mimicking real System-2 plays (enemy flag dives, north/south flanks, intercept points, guardian anchors, and repair/depot stops). This prevents the network from memorizing a single static path and teaches **general waypoint obedience**.

### Complete Reward Shaping Table

Rewards are computed per agent per tick in [`CTFArenaEnv.step`](../backend/env.py) and `_eliminate_agent`. Weights marked `(focus)` are multiplied by the team's `reward_focus` (`flag_progress`, `combat`, or `survival`, defaulting to `1.0`):

| Category | Event / Signal | Reward / Penalty | Focus Multiplier |
| --- | --- | --- | --- |
| **Navigation** | Distance gained toward `_steer_target` subtarget (normal) | `+0.24 × Δd` | — |
| **Navigation** | Distance gained toward home base while carrying flag | `+0.62 × Δd` | `flag_progress` |
| **Navigation** | Wall or obstacle collision | `-0.025` | — |
| **Flag Objectives** | Pick up enemy flag | `+3.6` | `flag_progress` |
| **Flag Objectives** | Return own dropped flag | `+2.6` | `flag_progress` |
| **Flag Objectives** | Capture enemy flag (carrier / teammates / enemies) | `+10.0` / `+3.5` / `-4.0` | `flag_progress` (scorer/mates) |
| **Combat** | Land bolt hit on enemy (`+1.0` bonus if target carries flag) | `+1.25` (+`1.0`) | `combat` (base hit) |
| **Combat** | Eliminate enemy | `+2.2` | `combat` |
| **Combat** | Fire shot with an enemy within `18 u`, clear LOS & muzzle clearance `>= 1.5 u` | `+0.35` | `combat` |
| **Combat** | Waste shot (no LOS/range target): unlimited / `ammo>2` / `ammo<=2` | `-0.05` / `-0.55` / `-0.75` | — |
| **Combat** | Bolt hits obstacle (`wall_spark` shooter penalty) | `-0.25` (`-0.05` unlimited) | — |
| **Combat** | Attempt to fire with empty magazine (`ammo == 0`) | `-0.20` | — |
| **Survival** | Reactive dash while enemy bolt is within `5.2 u` | `+0.22` | `survival` |
| **Survival** | Take damage from enemy bolt | `-0.55` | `survival` |
| **Survival** | Eliminated (`hp <= 0`) | `-2.2` | `survival` |
| **Sustain & Pads** | Collect Boost / Repair (`hp<95`) / Ammo (`ammo<=3` vs `>3`) | `+0.65` / `+0.85` / `+1.5` or `+0.45` | — |
| **Sustain & Pads** | Passive home-base ammo tick (`ammo <= 2` before tick) | `+0.35` | — |

### GAE Advantage Estimation & PPO Objective

At the end of each `384`-tick rollout, [`PPOEngine.train_burst`](../backend/rl_agent.py) bootstraps `next_val` from the Critic and computes **Generalized Advantage Estimation (GAE)** backward through time:

$$\delta_t = r_t + \gamma V(s_{t+1})(1 - d_t) - V(s_t), \qquad \hat{A}_t = \delta_t + \gamma \lambda (1 - d_t) \hat{A}_{t+1}$$

Returns are $\hat{R}_t = \hat{A}_t + V(s_t)$. The `(384, 6)` buffer is flattened to `2,304` samples and optimized for **`4` epochs** of **`6` shuffled minibatches** (`minibatch_size = 384`, i.e., **24 gradient steps per PPO update**):

$$\mathcal{L}_{\text{total}}(\theta) = \mathcal{L}_{\text{CLIP}}(\theta) - c_{\text{ent}} H(\pi_\theta) + c_{\text{vf}} \mathcal{L}_{\text{VF}}(\theta)$$

with minibatch-normalized advantages $\tilde{A} = \frac{\hat{A} - \mu}{\sigma + 10^{-8}}$, policy probability ratio $r_t(\theta) = \exp(\log \pi_\theta(a_t \mid s_t) - \log \pi_{\theta_{\text{old}}}(a_t \mid s_t))$, and:

$$\mathcal{L}_{\text{CLIP}} = \mathbb{E}\Big[\max\big(-\tilde{A}_t r_t(\theta),\; -\tilde{A}_t \operatorname{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon)\big)\Big], \qquad \mathcal{L}_{\text{VF}} = \frac{1}{2}\mathbb{E}\big[(V_\theta(s_t) - \hat{R}_t)^2\big]$$

| Hyperparameter | Value | Purpose |
| --- | --- | --- |
| `horizon` | `384` ticks (`15.36 s`) | Rollout length per update (`2,304` agent transitions) |
| `gamma` ($\gamma$) | `0.985` | Discount factor (`~66`-tick effective horizon) |
| `gae_lambda` ($\lambda$) | `0.95` | GAE bias-variance tradeoff |
| `clip_coef` ($\epsilon$) | `0.2` | PPO trust-region ratio clip `[0.8, 1.2]` |
| `ent_coef` ($c_{\text{ent}}$) | `0.015` | Entropy bonus preserving action exploration |
| `vf_coef` ($c_{\text{vf}}$) | `0.5` | Critic MSE loss weight |
| `epochs` / `minibatch_size` | `4` / `384` | Optimization passes per rollout (`24` Adam steps/update) |
| Optimizer | `Adam(lr=9e-4, eps=1e-5)` | Adaptive step size with `eps=1e-5` (PPO standard) |
| Gradient Clipping | `max_norm = 0.5` | Global L2 norm clip across all parameters |
| CPU Threading | `min(4, cpu_count)` | Prevents PyTorch thread contention during live ticks |

### Trigger Credit Assignment (learned trigger discipline, no firing rules)

Earlier versions used a hard-coded "muzzle safety" rule that blocked shots into nearby cover. That rule is **gone**: the environment never overrides the network's fire decision. Instead, trigger discipline is trained:

1. **Decoupled fire-head objective.** [`MultiHeadActorCritic.evaluate_heads`](../backend/rl_agent.py) returns separate log-probs for the body (move + aim + dash) and the trigger (fire). The body is trained with standard clipped PPO on the GAE advantage. The fire head gets its **own** clipped PPO term with advantage
   $$A^{\text{fire}}_t = w_{\text{gae}}\,\tilde{A}_t + c_{\text{trig}}\, r^{\text{trig}}_t, \qquad w_{\text{gae}} = 0.5,\; c_{\text{trig}} = 4.0$$
   where $r^{\text{trig}}_t$ is the immediate shot outcome emitted by the env in `info["trigger_rewards"]`: `+0.35` for a shot at a visible in-range enemy, `-0.55`/`-0.75` for a blind shot, an extra `-0.25` if the aim ray is blocked by cover (the bolt will spark on a wall), `-0.20` for a dry click, and `0` when the trigger is not pulled. This removes ~60 ticks of movement/death noise from a decision whose consequence is known instantly. The total env reward is unchanged; this is only a credit-assignment channel.
2. **Readiness masks fixed.** `fire_ready`/`dash_ready` mean "can act on the next tick". Before, the shot fired on the tick the cooldown expired was masked out of the loss, so the shots that actually happened often got no learning signal.
3. **Skirmish drills.** `_assign_diverse_training_directives(env, skirmish_prob)` sends both teams into the central contact zone with probability `0.30–0.45` per directive refresh, multiplying the "have ammo + enemy in sight" examples (in normal self-play only ~0.1% of ticks had this).
4. **Low trigger entropy** (`FIRE_ENTROPY_WEIGHT = 0.05`) so the exploration bonus does not hold blind-fire probability at a few percent. At 25 Hz even `P(fire | no target) = 0.05` means a blind shot almost every second.
5. **Extended schedule** (`train_pure_rl.py`, a scratch training script): 16 bursts × 8 updates × 256 ticks × 14 agents, cosine LR `6e-4 → 1.5e-4`, entropy coefficient `0.012 → 0.004`.

---

## 6. Live Serving & System-2 Strategic Integration

### Live Arena Loop (`MatchCoordinator.run_forever`)
In [`backend/server.py`](../backend/server.py), the server runs a `25 Hz` asyncio loop (scaling to `2` or `4` substeps/frame at `2×` and `4×` speed):
1. Calls `PPOEngine.act_batch(..., deterministic=False)` for all 6 agents (`rookie` mode uses `rookie_policy`, `hybrid` and `rl_only` use `policy`).
2. Applies optional human keyboard/mouse overrides if `Pilot B1` is active (`< 0.65 s` input freshness).
3. Steps `CTFArenaEnv` and broadcasts the serialized frame + action telemetry (`move_conf`, `aim_mode`, `fire_prob`, `dash_prob`, `value`) over WebSockets.

### System-2 Strategic Commander & Meta-Coach
In `"hybrid"` mode, [`StrategicCommander`](../backend/llm_commander.py) runs asynchronously without blocking the `25 Hz` physics tick:
- **Update Cadence:** Every **`>= 3.8 s`** normally (`periodic_interval_sec`), or **`>= 1.1 s`** (`urgent_flag_interval_sec`) after a flag event (`flag_alert`: `flag_taken`, `flag_dropped`, `flag_returned`, `flag_captured`) or elimination (`pick_alert`).
- **Tactical Snapshot:** [`build_tactical_snapshot`](../backend/env.py) reports live `hp`, `ammo`, `pos`, `carrying_flag`, and **`respawn_in`** for both allies and enemies so commanders can time plays around respawn lockouts.
- **Pluggable Brains:** Uses an external LLM (**Google Gemini**, **OpenAI / compatible**, or **Ollama Cloud/Local**) if configured, automatically falling back to the built-in deterministic **`_tactical_utility_brain`** on errors or when no key is set.
- **Tactical Playbooks (`_tactical_utility_brain`):**
  1. *Standoff Protocol:* If both flags are out, shelters our carrier near base cover (`GUARDIAN`) and assigns the closest **live** teammates (`INTERCEPTOR`) to hunt the enemy carrier.
  2. *Escort Sprint:* If we hold the enemy flag and ours is safe at base, sprints carrier home while the closest **live** teammates screen pursuers and hold the capture approach.
  3. *Emergency Recovery:* If our flag is stolen/dropped while we hold nothing, two live bots collapse/cut off the enemy carrier; a third counter-pulls the enemy flag only when at full strength (`3` alive).
  4. *Power-Play Blitz (`4A`):* When holding a man advantage (`3v2`, `3v1`, `2v1`) with an enemy out `>= 3.5 s` (or `man_diff >= 2`), dives the enemy flag immediately without stalling into a whole-squad ammo reload.
  5. *Shorthanded Defense (`4B`):* When outmanned (`1v3`, `2v3`) with an ally down `>= 3.0 s`, anchors home base (`GUARDIAN`) and avoids solo dives until teammates respawn.
  6. *Even-Strength Push & Staggered Ammo (`4C`):* Alternates North/South flanks, computes ammo advantage over live bots only, caps resupply at `2` `SCAVENGER`s while splitting ready depots (never double-claiming one depot), and keeps the lead striker pushing if it still has `>= 1` cell.
- **Between-Round Meta-Coach (`coach_between_rounds`):** After each live round ends, inspects captures, kills, and deaths to adjust `reward_focus` (`survival` up to `1.45`, `flag_progress` up to `1.5`, `combat` up to `1.4`) for subsequent rounds and training bursts.

---

## 7. Empirical Benchmarks & Scaling Insights

All benchmarks below were executed directly on this machine (`2`-core Intel Xeon @ `2.30 GHz`, CPU-only PyTorch) in headless [`CTFArenaEnv`](../backend/env.py) evaluations using the exact server rules (`ammo_mode="depots"`, `deterministic=False`, side-swapped across rounds).

### A. Does Training Achieve Flag Captures?
In symmetric self-play (`8`-update bursts of `18,432` steps from rookie initialization), agents progress from wandering (`0` captures) to consistent objective runs once waypoint-following dominates random exploration:

| Training Stage | Cumulative Steps | Mean Reward / 100t | Flag Pickups | Flag Drops | Flag Captures |
| --- | --- | --- | --- | --- | --- |
| Burst 1 | `18,432` | `-0.08` | `1` | `1` | `0` |
| Burst 2 | `36,864` | `+1.54` | `4` | `1` | `1` |
| Burst 3 | `55,296` | `+2.52` | `6` | `0` | `4` |
| Burst 4 | `73,728` | `+2.34` | `4` | `0` | `2` |

*(Capture counts per burst fluctuate between `0–4` because symmetric self-play upgrades defenders alongside attackers and simultaneous flag carries create standoffs.)*

### B. Training Depth & System-2 Strategy Impact (10-Round Matches)

1. **Training Depth (`1-burst 18k` vs. `4-burst 74k` steps):**
   - **Hybrid Mode (both with Commander):** 4-burst swept **`9–0–1`** (`9–0` captures, **`45–9` K/D**).
   - **RL-Only Mode (static waypoints):** 4-burst won **`2–0–8`** (`6–4` captures, `54–62` K/D).
2. **System-2 Value (Identical 4-burst `2×128` weights, Hybrid vs. RL-Only):**
   - **Hybrid (`2×128` + Commander) vs. RL-Only (`2×128` static):** Hybrid went unbeaten **`5–0–5`**, winning captures **`9–4`**, flag returns **`4–0`**, and kills **`60–28`**.

### C. Small (`2×128`) vs. Larger Neural Networks (`2×512` & `3×384`)

All three architectures were trained from identical seeds for **4 bursts (`32` updates / `73,728` steps)** and evaluated across **6 side-swapped rounds** per pairing:

| Architecture | Params (`float32` Size) | 6-Bot Inf. | Train Speed (4 Bursts) | Train Captures | Final Burst Reward |
| --- | --- | --- | --- | --- | --- |
| **Small `2×128`** (`lr=9e-4`) | `48,531` (`189.6 KB`) | `1.59 ms` | `1,610 steps/s` (`45.8 s`) | `1` | `2.04` |
| **Wide `2×512`** (`lr=9e-4`) | `587,283` (`2.29 MB`) | `1.92 ms` | `1,246 steps/s` (`59.2 s`) | **`8`** | **`2.29`** |
| **Deep `3×384`** (`lr=4e-4`) | `637,843` (`2.49 MB`) | `1.95 ms` | `1,209 steps/s` (`61.0 s`) | `1` | `1.23` |

| Head-to-Head Matchup (6 Rounds) | Mode | Record (`Small–Big–Draw`) | Captures (`Small–Big`) | Kills (`Small–Big`) |
| --- | --- | --- | --- | --- |
| `2×128` vs. `2×512` | **RL-Only** | **`0–6–0`** | **`1–10`** | `35–40` |
| `2×128` vs. `2×512` | **Hybrid** | `2–1–3` | `2–1` | `34–32` |
| `2×128` vs. `3×384` | **RL-Only** | `1–2–3` | `2–4` | `46–50` |
| `2×128` vs. `3×384` | **Hybrid** | `1–1–4` | `1–1` | `31–34` |

### D. Asymmetric Showdown: Small + Commander vs. Big RL-Only (10 Rounds)

Testing whether **System-2 coordination** on the tiny `48.5k` network beats **`12×` raw System-1 capacity** without a Commander (`2×512` static RL-Only):

| Metric (10 Rounds) | `2×128` **With Commander** | `2×512` **RL-Only** |
| --- | --- | --- |
| **Record (W–L–D)** | **`3–2–5`** | `2–3–5` |
| **Flag Captures** | **`5`** | `4` |
| **Flag Returns** | **`8`** | `1` |
| **Kills / Deaths** | **`71`** / `56` | `56` / `71` |
| **Damage Dealt** | `7,888` | **`7,990`** |

### Key Architectural Takeaways & Suggested Next Steps

1. **Wide (`2×512`) > Deep (`3×384`) at short CPU budgets:** On a 50-dim state vector with 74k steps, widening hidden layers accelerates early learning without slowing gradient propagation, while adding only `+0.33 ms/tick` latency and `~29%` extra training time (because Python arena physics dominates CPU cost).
2. **System-2 macro-strategy outweighs raw System-1 size:** `2×512` crushed `2×128` `6–0` in `RL-Only`, yet `2×128 + Commander` beat `2×512 RL-Only` `3–2–5` (`8–1` returns, `71–56` K/D) because dynamic standoff/recovery/flank routing solves coordination tasks that a per-agent 50-dim reflex policy cannot infer from static waypoints.
3. **Practical Next Improvements:**
   - Update [`README.md`](../README.md) from `OBS_DIM=47` to `OBS_DIM=50`.
   - Expose configurable hidden width (e.g., `128` vs. `512`) and per-team checkpoint loading in [`PPOEngine`](../backend/rl_agent.py) and [`server.py`](../backend/server.py) for live side-by-side 3D evaluation.
   - Add an opponent-pool / historical snapshot sampler during `train_burst` so training avoids late-stage symmetric stalemates.
