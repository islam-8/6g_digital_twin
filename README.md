# 📡 AI-Driven 6G Digital Twin for O-RAN Network Slicing

> **Deep Reinforcement Learning agent (PPO) that autonomously manages Physical Resource Block (PRB) allocation and power control across a fully-simulated O-RAN 6G network — achieving 59% latency reduction for URLLC and 28% energy savings vs. Proportional Fair.**

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)
![Gymnasium](https://img.shields.io/badge/Gymnasium-0.29-green)
![SB3](https://img.shields.io/badge/Stable--Baselines3-2.3-orange)
![3GPP](https://img.shields.io/badge/Standard-3GPP%20TR%2038.901-red)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

---

## 🏗️ Architecture

```
┌──────────────────────────────────────────┐     ┌───────────────────────────────────┐
│         Digital Twin (Environment)        │     │       AI Brain (Near-RT RIC)       │
│                                          │     │                                   │
│  • 3 gNodeBs (3GPP UMa channel model)   │◄───►│  PPO Agent (xApp)                 │
│  • 30 UEs with Random Waypoint mobility  │     │  • State: SINR, queues, positions  │
│  • 3 Slices: eMBB | URLLC | mMTC        │     │  • Action: PRB fracs + TX power    │
│  • Inter-cell interference               │     │  • Reward: QoS + energy composite  │
│  • Poisson traffic arrival               │     │  • Net: [256, 256, 128] MLP        │
└──────────────────────────────────────────┘     └───────────────────────────────────┘
```

---

## 📊 Results

| Algorithm              | Reward  | eMBB Throughput | URLLC Latency | Energy Use |
|------------------------|---------|-----------------|---------------|------------|
| Static Equal Split     | 0.589   | 10.2 Mbps       | 0.60 ms       | 100%       |
| Proportional Fair      | 0.611   | 11.0 Mbps       | 1.27 ms       | 100%       |
| Max-SINR Greedy        | 0.592   | 12.0 Mbps       | 2.23 ms       | 100%       |
| **PPO Agent (Ours)**   | **0.844**| **14.5 Mbps**  | **0.52 ms**   | **72%**    |

**Key improvements over Proportional Fair:**
- 🟢 URLLC Latency: **−59%**
- 🟢 eMBB Throughput: **+32%**
- 🟢 Energy Consumption: **−28%**
- 🟢 Composite Reward: **+38%**

---

## 🔬 Technical Highlights

### Channel Model (3GPP TR 38.901 UMa)
Dual-slope path loss with distance break-point, correlated log-normal shadow fading
(Ornstein-Uhlenbeck process, σ = 4 dB), and full inter-cell interference calculation.

### Network Slicing (3 Slice Types)
| Slice | UE Fraction | Min Throughput | Latency Budget | Priority |
|-------|------------|----------------|----------------|----------|
| eMBB  | 50%        | 10 Mbps        | 100 ms         | 2        |
| URLLC | 30%        | 1 Mbps         | **1 ms**       | 1 (High) |
| mMTC  | 20%        | 0.1 Mbps       | 500 ms         | 3        |

### Observation Space (126-dim, normalized)
- SINR per UE in dB → normalized to [−1, 1]
- Queue fill ratio per UE → [0, 1]
- UE positions → [0, 1]
- PRB usage per slice + TX power per gNB

### Action Space (12-dim, continuous)
- PRB fraction per slice × per gNB (9 values, softmax-normalized per gNB column)
- TX power fraction per gNB (3 values → 23–43 dBm range)

### Reward Function
```
r = Σ_s [ w_s × (0.5 × r_throughput_s + 0.5 × r_latency_s) ] + 0.05 × r_energy
```
Carefully normalized: throughput reward ∈ [−1,1], latency via log-penalty ∈ [−1,1].

---

## 🚀 Quick Start

```bash
# 1. Clone & install
git clone [https://github.com/YOUR_USERNAME/6g-digital-twin](https://github.com/YOUR_USERNAME/6g-digital-twin)
cd 6g-digital-twin

# 2. Setup virtual environment
python3 -m venv venv
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
pip install tqdm rich  # حزم إضافية لشريط التقدم

# 4. Smoke test (verify environment works)
python train.py --smoke

# 5. Train the PPO agent
python train.py --timesteps 500000

# 6. Benchmark all algorithms
python evaluate.py

# 7. Launch live dashboard
streamlit run dashboard.py
```

---

## 📁 Project Structure

```
6g_digital_twin/
├── env/
│   ├── network_env.py      # Custom Gymnasium environment (Digital Twin)
│   ├── channel.py          # 3GPP UMa path loss + SINR computation
│   └── mobility.py         # Random Waypoint mobility model
├── agents/
│   └── baselines.py        # Static / Proportional Fair / Max-SINR baselines
├── train.py                # PPO training with callbacks & VecNormalize
├── evaluate.py             # Benchmark: agent vs all baselines
├── dashboard.py            # Streamlit live dashboard
├── config.py               # All hyperparameters & network parameters
└── requirements.txt
```

---

## 🎛️ Streamlit Dashboard Features

| Panel | Description |
|-------|-------------|
| 🗺️ Network Topology | Animated UE movement, gNB coverage, SINR-colored links |
| 📶 SINR Histogram | Real-time per-slice signal quality distribution |
| 📈 KPI Time Series | Throughput, latency, reward evolving over the episode |
| 📊 Benchmark Bars | Side-by-side comparison of all 4 algorithms |
| 🕸️ Radar Chart | Multi-dimensional KPI comparison |
| 🏆 Improvement Metrics | PPO gains over Proportional Fair baseline |

---

## 🧠 Why This Project Matters

This project sits at the intersection of two high-demand fields:

1. **Telecom R&D (O-RAN / 6G):** The entire industry is moving toward AI-Native RAN.
   Standards bodies (3GPP, O-RAN Alliance) are actively defining xApp frameworks
   for Near-RT RIC — exactly what this agent simulates.

2. **Applied Deep RL:** Formulating a real-time network optimization problem as
   a Markov Decision Process, handling continuous action spaces, multi-objective
   reward design, and training stability — all production-relevant skills.

---

## 📚 References

- 3GPP TR 38.901 V17.0.0 — Study on channel model for frequencies from 0.5 to 100 GHz
- O-RAN Alliance WG2 — AI/ML workflow description and requirements
- Schulman et al. (2017) — *Proximal Policy Optimization Algorithms*
- Stable-Baselines3 — [https://stable-baselines3.readthedocs.io](https://stable-baselines3.readthedocs.io)

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.
