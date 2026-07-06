"""
=============================================================================
 6G Digital Twin — Live Streamlit Dashboard
 Run with: streamlit run dashboard.py
=============================================================================
"""
import streamlit as st
import numpy as np
import plotly.graph_objects as go
import plotly.express       as px
from plotly.subplots        import make_subplots
import time, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from env.network_env  import SixGNetworkEnv
from agents.baselines import ProportionalFairBaseline, StaticEqualBaseline
from config           import (
    GNB_POSITIONS, AREA_SIZE_M, SLICE_NAMES,
    NUM_UE, NUM_GNB, SIM_STEPS
)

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
    "Static Equal Split":   "#888888",
    "Proportional Fair":    "#ffa500",
    "Max-SINR Greedy":      "#ff4444",
    "PPO Agent (Ours)":     "#00ff88",
}


# ──────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ──────────────────────────────────────────────────────────────────────────────
st.sidebar.image("https://img.icons8.com/nolan/96/antenna.png", width=80)
st.sidebar.title("⚙️ Simulation Controls")

mode = st.sidebar.radio(
    "Dashboard Mode",
    ["🔴 Live Simulation", "📊 Benchmark Results"],
    index=0,
)

sim_speed  = st.sidebar.slider("Simulation Speed", 1, 20, 5, 1,
                                help="Steps rendered per second")
algo_choice = st.sidebar.selectbox(
    "Scheduling Algorithm",
    ["Proportional Fair", "Static Equal", "Random Action"],
)
n_ue_show = st.sidebar.slider("UEs to show", 5, NUM_UE, 20)

st.sidebar.markdown("---")
st.sidebar.markdown("### 📡 Network Config")
st.sidebar.markdown(f"- **gNodeBs**: {NUM_GNB}")
st.sidebar.markdown(f"- **Total UEs**: {NUM_UE}")
st.sidebar.markdown(f"- **Bandwidth**: 100 MHz")
st.sidebar.markdown(f"- **Frequency**: 3.5 GHz")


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
                                use_container_width=True)
    stop_btn  = btn_col2.button("⏹ Stop",
                                use_container_width=True)
    reset_btn = btn_col3.button("🔄 Reset",
                                use_container_width=True)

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
        agent = (ProportionalFairBaseline() if algo_choice == "Proportional Fair"
                 else StaticEqualBaseline())

        obs, _ = env.reset()

        tput_hist   = {s: [] for s in SLICE_NAMES}
        lat_hist    = {s: [] for s in SLICE_NAMES}
        reward_hist = []
        steps_done  = 0

        from env.network_env import UE_SLICE_IDS

        for step_i in range(SIM_STEPS):
            if not st.session_state.sim_running:
                break

            action = (agent.get_action(obs) if algo_choice != "Random Action"
                      else env.action_space.sample())
            obs, reward, done, _, info = env.step(action)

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
                topo_placeholder.plotly_chart(fig_topo, use_container_width=True,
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
                sinr_placeholder.plotly_chart(fig_sinr, use_container_width=True,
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
                kpi_placeholder.plotly_chart(fig_kpi, use_container_width=True,
                                             key=f"kpi_{step_i}")

                # ── Live metrics ──────────────────────────────────────────
                m1, m2, m3, m4 = metric_placeholder.columns(4)
                m1.metric("Step",    f"{steps_done}/{SIM_STEPS}")
                m2.metric("Avg SINR", f"{env.sinr_db.mean():.1f} dB")
                m3.metric("URLLC Lat",
                          f"{np.mean(lat_hist['URLLC'][-20:]):.1f} ms")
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

    results_path = "results/comparison.npy"
    if not os.path.exists(results_path):
        st.warning("⚠️ No benchmark results found. Run `python evaluate.py` first.")
        if st.button("▶ Run Quick Benchmark Now"):
            with st.spinner("Running benchmark (this may take 1–2 min)..."):
                import subprocess
                subprocess.run([sys.executable, "evaluate.py"], cwd=os.getcwd())
                st.rerun()
    else:
        results = np.load(results_path, allow_pickle=True).item()
        algos   = list(results.keys())
        colors  = [ALGO_COLORS.get(a, "#888") for a in algos]

        # ── Bar chart grid ────────────────────────────────────────────────
        fig_bars = make_subplots(
            rows=2, cols=3,
            subplot_titles=[
                "eMBB Throughput (Mbps)", "URLLC Throughput (Mbps)", "mMTC Throughput (Mbps)",
                "eMBB Latency (ms)",      "URLLC Latency (ms) ↓ Better", "Mean Reward",
            ]
        )
        metrics = [
            ("tput_eMBB_mbps",  1, 1), ("tput_URLLC_mbps", 1, 2), ("tput_mMTC_mbps", 1, 3),
            ("lat_eMBB_ms",     2, 1), ("lat_URLLC_ms",    2, 2), ("mean_reward",     2, 3),
        ]
        for metric, row, col in metrics:
            vals = [results[a].get(metric, 0) for a in algos]
            fig_bars.add_trace(go.Bar(
                x=algos, y=vals,
                marker_color=colors,
                showlegend=False,
            ), row=row, col=col)

        fig_bars.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(13,17,23,1)",
            plot_bgcolor ="rgba(13,17,23,1)",
            height=550, margin=dict(l=10,r=10,t=50,b=10),
        )
        st.plotly_chart(fig_bars, use_container_width=True)

        # ── Radar chart ──────────────────────────────────────────────────
        st.subheader("🕸️ Multi-Dimensional KPI Radar")
        radar_metrics = ["tput_eMBB_mbps", "tput_URLLC_mbps", "mean_reward",
                         "mean_sinr_db", "mean_energy"]
        radar_labels  = ["eMBB Tput", "URLLC Tput", "Reward", "SINR", "Energy Eff."]

        fig_radar = go.Figure()
        for algo, color in zip(algos, colors):
            vals = [results[algo].get(m, 0) for m in radar_metrics]
            # Normalize 0-1 relative to max
            maxv = [max(results[a].get(m, 0) for a in algos) for m in radar_metrics]
            norm = [v / max(mx, 1e-6) for v, mx in zip(vals, maxv)]
            norm.append(norm[0])  # close the polygon

            fig_radar.add_trace(go.Scatterpolar(
                r=norm, theta=radar_labels + [radar_labels[0]],
                fill="toself", name=algo,
                line=dict(color=color, width=2),
                fillcolor=color.replace(")", ",0.15)").replace("rgb", "rgba"),
            ))

        fig_radar.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
            template="plotly_dark",
            paper_bgcolor="rgba(13,17,23,1)",
            height=400,
        )
        col1, col2 = st.columns([2, 1])
        col1.plotly_chart(fig_radar, use_container_width=True)

        # ── Summary table ─────────────────────────────────────────────────
        col2.subheader("📋 Summary Table")
        import pandas as pd
        rows = []
        for algo in algos:
            r = results[algo]
            rows.append({
                "Algorithm": algo,
                "Reward":    f"{r.get('mean_reward',0):.3f}",
                "URLLC Lat": f"{r.get('lat_URLLC_ms',0):.1f} ms",
                "eMBB Tput": f"{r.get('tput_eMBB_mbps',0):.1f} M",
                "Energy":    f"{r.get('mean_energy',0)*100:.0f}%",
            })
        df = pd.DataFrame(rows)
        col2.dataframe(df, hide_index=True, use_container_width=True)

        # ── Improvement callouts ──────────────────────────────────────────
        if "PPO Agent (Ours)" in results and "Proportional Fair" in results:
            ppo = results["PPO Agent (Ours)"]
            pf  = results["Proportional Fair"]
            st.markdown("---")
            st.subheader("🏆 PPO Agent Improvements vs Proportional Fair")
            c1, c2, c3, c4 = st.columns(4)
            lat_imp  = (1 - ppo["lat_URLLC_ms"]  / max(pf["lat_URLLC_ms"],  0.001)) * 100
            tput_imp = (ppo["tput_eMBB_mbps"]     / max(pf["tput_eMBB_mbps"],0.001) - 1) * 100
            eng_imp  = (1 - ppo["mean_energy"]    / max(pf["mean_energy"],   0.001)) * 100
            rew_imp  = (ppo["mean_reward"]         / max(pf["mean_reward"],   0.001) - 1) * 100
            c1.metric("URLLC Latency",    f"{abs(lat_imp):.1f}% ↓",  delta=f"-{abs(lat_imp):.1f}%")
            c2.metric("eMBB Throughput",  f"{tput_imp:.1f}% ↑",      delta=f"+{tput_imp:.1f}%")
            c3.metric("Energy Saving",    f"{abs(eng_imp):.1f}% ↓",  delta=f"-{abs(eng_imp):.1f}%")
            c4.metric("Total Reward",     f"{rew_imp:.1f}% ↑",       delta=f"+{rew_imp:.1f}%")
