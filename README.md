# Aegis CTF 3D — Hybrid LLM + RL Competitive Arena

A 3D competitive **3v3 Capture-the-Flag** simulation designed to run smoothly on standard laptop CPUs and integrated graphics by combining:

- **System 2 (Strategic Brain — LLM / Utility Commander, ~0.25 Hz):** Reads compact tactical snapshots, calls team plays (pincer flanks, boost-pad routing, standoff carrier shelter + hunter splits, emergency cutoff), assigns 3D waypoints/roles to each teammate, and tunes RL reward weights between rounds.
- **System 1 (Fast Motor Reflexes — CPU PyTorch PPO, 25 Hz):** A compact 2-layer Multi-Head Actor-Critic (`OBS_DIM=47` -> `MultiDiscrete([9, 5, 2, 2])`) trained via self-play on CPU at ~1,500+ agent steps/sec. Handles obstacle avoidance, reactive dash-dodging against incoming bolts, predictive leading shots, and flag sprinting.
- **Three.js 3D Browser Arena (60 FPS):** Real-time WebGL stadium with free orbit/overhead/chase cameras, projected thought bubbles, 3D tactical waypoint lines, live neural policy probability bars, and an optional **Pilot B1** mode (WASD + Mouse) to jump in and play alongside your AI teammates.

## Run Locally

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

uvicorn backend.server:app --host 0.0.0.0 --port 8000
```

Then open `http://localhost:8000` in your browser.

## Connecting an External LLM Commander (Ollama Cloud, Gemini, OpenAI)

Out of the box, both teams use the instant **Built-in Tactical Utility Brain** (no API key needed). To connect a live LLM:

### Option A: Ollama Cloud (via `.env` or environment variable)
Create a `.env` file (already gitignored) in the project root:
```env
OLLAMA_API_KEY=your_ollama_cloud_api_key
OLLAMA_MODEL=gemma4:31b
```
Then start `./run.sh` — both squadrons will automatically use Ollama Cloud (`https://ollama.com/api/chat`).

### Option B: Switch Live in the Browser UI
1. Click **LLM API** in the left **Squadron Architectures** panel.
2. Choose **Ollama (Cloud or Local)**, **Google Gemini**, or **OpenAI / Compatible API**.
3. Paste your API key (stored in server memory only) and click **Apply Commander**.
4. Try pitting **Cobalt: `Hybrid (LLM + RL)`** against **Amber: `RL Reflexes Only`** or **`Untrained Rookie`** to see how macro strategy + micro reflexes outperform either layer alone.
