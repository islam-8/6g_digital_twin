"""
=============================================================================
 6G Digital Twin — Live Streamlit Dashboard
 Run with: streamlit run dashboard.py
=============================================================================
"""
import json
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import evaluate
from agents.baselines import get_all_baselines
from config import (
    AREA_SIZE_M,
    NUM_GNB,
    NUM_PRB,
    NUM_UE,
    RESULTS_PATH,
    SIM_STEPS,
    SLICE_NAMES,
    UE_SLICE_IDS,
)
from env import SixGNetworkEnv

# ──────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ──────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title  = "6G Digital Twin Dashboard",
    page_icon   = "📡",
    layout      = "wide",
    initial_sidebar_state = "expanded",
)

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  .metric-card {
      background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
      border: 1px solid #0f3460;
      border-radius: 12px;
      padding: 16px;
      text-align: center;
  }
  .metric-value { font-size: 2rem; font-weight: 700; color: #e94560; }
  .metric-label { font-size: 0.85rem; color: #a0aec0; margin-top: 4px; }
  .stApp { background-color: #0d1117; }
</style>
""", unsafe_allow_html=True)

# ── Color palette ─────────────────────────────────────────────────────────────
SLICE_COLORS = {"eMBB": "#00d4ff", "URLLC": "#ff6b35", "mMTC": "#7cfc00"}
ALGO_COLORS  = {
    "Static Equal Split":     "#9aa4b2",
    "Proportional Fair":      "#6b8ab8",
    "Max-SINR Greedy":        "#c58a5a",
    "Demand-Aware Heuristic": "#4f9d83",
    "PPO agent":              "#d1495b",
}


def hex_to_rgba(color: str, alpha: float) -> str:
    color = color.lstrip("#")
    r, g, b = (int(color[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


# ──────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ──────────────────────────────────────────────────────────────────────────────
st.sidebar.title("📡 Digital Twin")

mode = st.sidebar.radio(
    "Dashboard Mode",
    ["🔴 Live Simulation", "📊 Benchmark Results"],
    index=0,
)

sim_speed  = st.sidebar.slider("Simulation Speed", 1, 20, 5, 1,
                                help="Steps rendered per second")
CONTROLLERS = {c.name: c for c in get_all_baselines()}
_ppo = evaluate.load_ppo()
if _ppo is not None:
    CONTROLLERS[_ppo.name] = _ppo
algo_choice = st.sidebar.selectbox("Controller", [*CONTROLLERS, "Random action"])
n_ue_show = st.sidebar.slider("UEs to show", 5, NUM_UE, 20)

st.sidebar.markdown("---")
st.sidebar.markdown("### 📡 Network Config")
st.sidebar.markdown(f"- **gNodeBs**: {NUM_GNB}")
st.sidebar.markdown(f"- **Total UEs**: {NUM_UE}")
st.sidebar.markdown(f"- **PRBs per gNB**: {NUM_PRB} x 720 kHz")
st.sidebar.markdown("- **Carrier**: 3.5 GHz, 3GPP UMa channel")


# ──────────────────────────────────────────────────────────────────────────────
# HELPER: Build topology figure
# ──────────────────────────────────────────────────────────────────────────────
def make_topology_fig(ue_pos, ue_slices, sinr_db, gnb_pos, serving_gnb):
    fig = go.Figure()

    # Voronoi-ish: draw lines from UEs to serving gNB
    for u in range(min(n_ue_show, len(ue_pos))):
        g = serving_gnb[u]
        sinr_alpha = max(0.1, min(1.0, (sinr_db[u] + 10) / 40))
        fig.add_trace(go.Scatter(
            x=[ue_pos[u, 0], gnb_pos[g, 0]],
            y=[ue_pos[u, 1], gnb_pos[g, 1]],
            mode="lines",
            line=dict(color=f"rgba(100,150,255,{sinr_alpha*0.3})", width=1),
            showlegend=False, hoverinfo="skip",
        ))

    # UEs — colored by slice
    for s_id, s_name in enumerate(SLICE_NAMES):
        mask = ue_slices == s_id
        if not mask.any():
            continue
        u_pos  = ue_pos[mask][:n_ue_show]
        u_sinr = sinr_db[mask][:n_ue_show]
        fig.add_trace(go.Scatter(
            x=u_pos[:, 0], y=u_pos[:, 1],
            mode="markers",
            name=s_name,
            marker=dict(
                color     = SLICE_COLORS[s_name],
                size      = 8,
                symbol    = "circle",
                opacity   = 0.85,
                line      = dict(color="white", width=0.5),
            ),
            text=[f"{s_name} UE<br>SINR: {v:.1f} dB" for v in u_sinr],
            hovertemplate="%{text}<extra></extra>",
        ))

    # gNodeBs
    fig.add_trace(go.Scatter(
        x=gnb_pos[:, 0], y=gnb_pos[:, 1],
        mode="markers+text",
        name="gNodeB",
        marker=dict(color="#ffffff", size=22, symbol="triangle-up",
                    line=dict(color="#00d4ff", width=2)),
        text=[f"gNB {i+1}" for i in range(NUM_GNB)],
        textposition="top center",
        textfont=dict(color="white", size=11),
    ))

    # Coverage circles
    for i, pos in enumerate(gnb_pos):
        theta   = np.linspace(0, 2*np.pi, 60)
        radius  = 400
        fig.add_trace(go.Scatter(
            x=pos[0] + radius * np.cos(theta),
            y=pos[1] + radius * np.sin(theta),
            mode="lines",
            line=dict(color="rgba(0,212,255,0.12)", width=1, dash="dot"),
            showlegend=False, hoverinfo="skip",
        ))

    fig.update_layout(
        template    = "plotly_dark",
        paper_bgcolor = "rgba(13,17,23,1)",
        plot_bgcolor  = "rgba(13,17,23,1)",
        height      = 420,
        margin      = dict(l=10, r=10, t=10, b=10),
        legend      = dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        xaxis       = dict(range=[0, AREA_SIZE_M], showgrid=False, title="X (m)"),
        yaxis       = dict(range=[0, AREA_SIZE_M], showgrid=False, title="Y (m)",
                           scaleanchor="x"),
    )
    return fig


# ──────────────────────────────────────────────────────────────────────────────
# MODE 1: LIVE SIMULATION
# ──────────────────────────────────────────────────────────────────────────────
if mode == "🔴 Live Simulation":
    st.title("📡 6G O-RAN Digital Twin — Live Simulation")

    col1, col2 = st.columns([3, 2])

    topo_placeholder   = col1.empty()
    sinr_placeholder   = col2.empty()
    kpi_placeholder    = st.empty()
    metric_placeholder = st.empty()

    # ── Session state ─────────────────────────────────────────────────────
    if "sim_running" not in st.session_state:
        st.session_state.sim_running = False
    if "sim_data"    not in st.session_state:
        st.session_state.sim_data    = None

    btn_col1, btn_col2, btn_col3 = st.columns(3)
    start_btn = btn_col1.button("▶ Start Simulation", type="primary",
                                width="stretch")
    stop_btn  = btn_col2.button("⏹ Stop",
                                width="stretch")
    reset_btn = btn_col3.button("🔄 Reset",
                                width="stretch")

    if reset_btn:
        st.session_state.sim_running = False
        st.session_state.sim_data    = None
        st.rerun()

    if start_btn:
        st.session_state.sim_running = True

    if stop_btn:
        st.session_state.sim_running = False

    # ── Run simulation ────────────────────────────────────────────────────
    if st.session_state.sim_running:
        env   = SixGNetworkEnv(seed=42)
        agent = CONTROLLERS.get(algo_choice)

        obs, _ = env.reset()
        if agent is not None:
            agent.reset()

        tput_hist   = {s: [] for s in SLICE_NAMES}
        lat_hist    = {s: [] for s in SLICE_NAMES}
        reward_hist = []
        steps_done  = 0

        for step_i in range(SIM_STEPS):
            if not st.session_state.sim_running:
                break

            action = agent.get_action(obs) if agent is not None else env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            for s in SLICE_NAMES:
                tput_hist[s].append(info["tput_mbps"][s])
                lat_hist[s].append(info["latency_ms"][s])
            reward_hist.append(reward)
            steps_done += 1

            # Render every N steps
            if step_i % max(1, 20 // sim_speed) == 0 or done:
                # ── Topology ──────────────────────────────────────────────
                fig_topo = make_topology_fig(
                    env.ue_positions, UE_SLICE_IDS,
                    env.sinr_db, env.gnb_positions, env.serving_gnb
                )
                topo_placeholder.plotly_chart(fig_topo, width="stretch",
                                              key=f"topo_{step_i}")

                # ── SINR histogram ────────────────────────────────────────
                fig_sinr = go.Figure()
                for s_id, s_name in enumerate(SLICE_NAMES):
                    mask = UE_SLICE_IDS == s_id
                    fig_sinr.add_trace(go.Histogram(
                        x=env.sinr_db[mask], name=s_name,
                        marker_color=SLICE_COLORS[s_name],
                        opacity=0.7, nbinsx=15,
                    ))
                fig_sinr.update_layout(
                    template="plotly_dark",
                    paper_bgcolor="rgba(13,17,23,1)",
                    plot_bgcolor ="rgba(13,17,23,1)",
                    title=dict(text="SINR Distribution (dB)", font_size=13),
                    height=200, margin=dict(l=5,r=5,t=30,b=5),
                    barmode="overlay", showlegend=True,
                    legend=dict(orientation="h", y=1.15),
                )
                sinr_placeholder.plotly_chart(fig_sinr, width="stretch",
                                              key=f"sinr_{step_i}")

                # ── KPI time series ───────────────────────────────────────
                x_axis = list(range(len(reward_hist)))
                fig_kpi = make_subplots(rows=1, cols=3,
                    subplot_titles=("Throughput (Mbps)", "Latency (ms)", "Reward"))

                for s in SLICE_NAMES:
                    fig_kpi.add_trace(go.Scatter(
                        x=x_axis, y=tput_hist[s], name=s,
                        line=dict(color=SLICE_COLORS[s], width=1.5)), row=1, col=1)
                    fig_kpi.add_trace(go.Scatter(
                        x=x_axis, y=lat_hist[s], name=s,
                        line=dict(color=SLICE_COLORS[s], width=1.5),
                        showlegend=False), row=1, col=2)

                fig_kpi.add_trace(go.Scatter(
                    x=x_axis, y=reward_hist,
                    line=dict(color="#00ff88", width=1.5),
                    name="Reward", showlegend=False), row=1, col=3)

                fig_kpi.update_layout(
                    template="plotly_dark",
                    paper_bgcolor="rgba(13,17,23,1)",
                    plot_bgcolor ="rgba(13,17,23,1)",
                    height=220, margin=dict(l=5,r=5,t=30,b=5),
                    legend=dict(orientation="h", y=-0.2),
                )
                kpi_placeholder.plotly_chart(fig_kpi, width="stretch",
                                             key=f"kpi_{step_i}")

                # ── Live metrics ──────────────────────────────────────────
                m1, m2, m3, m4 = metric_placeholder.columns(4)
                m1.metric("Step",    f"{steps_done}/{SIM_STEPS}")
                m2.metric("Avg SINR", f"{env.sinr_db.mean():.1f} dB")
                m3.metric("URLLC delay",
                          f"{np.mean(lat_hist['URLLC'][-20:]):.2f} ms")
                m4.metric("Reward",   f"{np.mean(reward_hist[-20:]):.3f}")

            if done:
                st.success(f"✅ Episode complete! Mean reward: {np.mean(reward_hist):.3f}")
                break

            time.sleep(1.0 / max(sim_speed, 1))


# ──────────────────────────────────────────────────────────────────────────────
# MODE 2: BENCHMARK COMPARISON
# ──────────────────────────────────────────────────────────────────────────────
else:
    st.title("📊 Algorithm Benchmark — PPO vs Traditional Schedulers")

    if not os.path.exists(RESULTS_PATH):
        st.warning("No benchmark results found. Run `python evaluate.py` first.")
        if st.button("▶ Run benchmark now"):
            with st.spinner("Running 20 episodes per controller (about a minute)..."):
                subprocess.run([sys.executable, "evaluate.py", "--no-plot"], cwd=os.getcwd(), check=False)
                st.rerun()
    else:
        with open(RESULTS_PATH) as f:
            payload = json.load(f)
        results = payload["results"]
        meta = payload["meta"]
        algos = list(results)
        colors = [ALGO_COLORS.get(a, "#888888") for a in algos]
        st.caption(
            f"{meta['episodes']} held-out episodes of {meta['steps_per_episode']} steps per controller "
            "(same seeds for all). Bars show the mean, whiskers one standard deviation."
        )

        def mean(a, key):
            return results[a][key]["mean"]

        def std(a, key):
            return results[a][key]["std"]

        panels = [
            ("Mean reward per step", "reward", 1.0),
            ("eMBB throughput per UE (Mbit/s)", "tput_eMBB", 1.0),
            ("URLLC delay within 1 ms (%)", "sla_URLLC", 100.0),
            ("eMBB latency (ms)", "lat_eMBB", 1.0),
            ("Energy (% of full-power input)", "energy", 100.0),
            ("Dropped traffic (%)", "drop_ratio", 100.0),
        ]
        fig_bars = make_subplots(rows=2, cols=3, subplot_titles=[p[0] for p in panels])
        for i, (_, key, scale) in enumerate(panels):
            fig_bars.add_trace(go.Bar(
                x=algos, y=[mean(a, key) * scale for a in algos],
                error_y=dict(type="data", array=[std(a, key) * scale for a in algos], thickness=1),
                marker_color=colors, showlegend=False,
            ), row=i // 3 + 1, col=i % 3 + 1)
        fig_bars.update_layout(
            template="plotly_dark", paper_bgcolor="rgba(13,17,23,1)",
            plot_bgcolor="rgba(13,17,23,1)", height=560, margin=dict(l=10, r=10, t=50, b=10),
        )
        st.plotly_chart(fig_bars, width="stretch")

        col1, col2 = st.columns([2, 1])

        # radar: every axis is scaled so that 1 is the best controller and bigger is better
        st.subheader("Radar (each axis relative to the best controller)")
        axes = [
            ("Reward", "reward", True), ("eMBB tput", "tput_eMBB", True),
            ("URLLC SLA", "sla_URLLC", True), ("eMBB latency", "lat_eMBB", False),
            ("Energy", "energy", False),
        ]
        fig_radar = go.Figure()
        for algo, color in zip(algos, colors, strict=True):
            values = []
            for _, key, higher_is_better in axes:
                column = [mean(a, key) for a in algos]
                best = max(column) if higher_is_better else min(column)
                value = mean(algo, key)
                values.append(max(value, 1e-9) / max(best, 1e-9) if higher_is_better
                              else max(best, 1e-9) / max(value, 1e-9))
            labels = [a[0] for a in axes]
            fig_radar.add_trace(go.Scatterpolar(
                r=[*values, values[0]], theta=[*labels, labels[0]], fill="toself", name=algo,
                line=dict(color=color, width=2), fillcolor=hex_to_rgba(color, 0.12),
            ))
        fig_radar.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 1.05])),
            template="plotly_dark", paper_bgcolor="rgba(13,17,23,1)", height=420,
        )
        col1.plotly_chart(fig_radar, width="stretch")

        col2.subheader("Summary")
        rows = [{
            "Controller": a,
            "Reward": f"{mean(a, 'reward'):.3f}",
            "eMBB Mbit/s": f"{mean(a, 'tput_eMBB'):.1f}",
            "URLLC ok": f"{100 * mean(a, 'sla_URLLC'):.0f}%",
            "Energy": f"{100 * mean(a, 'energy'):.0f}%",
        } for a in algos]
        col2.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

        reference = "Proportional Fair"
        if evaluate.PPO_NAME in results and reference in results:
            st.markdown("---")
            st.subheader(f"{evaluate.PPO_NAME} versus {reference}")
            c1, c2, c3, c4 = st.columns(4)
            ppo = evaluate.PPO_NAME
            c1.metric("Mean reward", f"{mean(ppo, 'reward'):.3f}",
                      f"{mean(ppo, 'reward') - mean(reference, 'reward'):+.3f}")
            c2.metric("eMBB throughput", f"{mean(ppo, 'tput_eMBB'):.1f} Mbit/s",
                      f"{mean(ppo, 'tput_eMBB') - mean(reference, 'tput_eMBB'):+.1f}")
            c3.metric("URLLC within budget", f"{100 * mean(ppo, 'sla_URLLC'):.1f}%",
                      f"{100 * (mean(ppo, 'sla_URLLC') - mean(reference, 'sla_URLLC')):+.1f} pt")
            c4.metric("Energy", f"{100 * mean(ppo, 'energy'):.1f}%",
                      f"{100 * (mean(ppo, 'energy') - mean(reference, 'energy')):+.1f} pt",
                      delta_color="inverse")
