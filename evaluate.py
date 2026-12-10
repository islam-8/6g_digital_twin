"""Compare the PPO agent with the baseline controllers on held-out episodes.

    python evaluate.py                    # 20 episodes per controller, seeds 10000..10019
    python evaluate.py --episodes 5       # quicker

Every controller sees the same 20 seeds (same UE placements, mobility, channel and traffic
draws), so the comparison is paired. Results are written to results/comparison.json (read by
the dashboard) and results/comparison.png. If no trained PPO model is found, the table simply
has no PPO row: nothing is estimated or filled in.
"""

import argparse
import json
import os

import numpy as np

from agents.baselines import get_all_baselines
from config import MODEL_SAVE_PATH, RESULTS_DIR, RESULTS_PATH, SLICE_NAMES
from env import SixGNetworkEnv

TEST_SEED_START = 10_000
PPO_NAME = "PPO agent"
MODEL_CANDIDATES = [
    "models/best/best_model.zip",  # best checkpoint on the validation seed (written by train.py)
    MODEL_SAVE_PATH + ".zip",
    "pretrained/ppo_6g_agent.zip",  # small model shipped with the repository
]


class PPOController:
    """Adapter: PPO acts in [-1, 1], the raw environment in [0, 1]."""

    name = PPO_NAME

    def __init__(self, path: str) -> None:
        from stable_baselines3 import PPO

        self.model = PPO.load(path, device="cpu")

    def reset(self) -> None:
        pass

    def get_action(self, obs: np.ndarray) -> np.ndarray:
        action, _ = self.model.predict(obs, deterministic=True)
        return (np.asarray(action, dtype=np.float64) + 1.0) / 2.0


def load_ppo(model_path: str | None = None) -> PPOController | None:
    for path in [model_path] if model_path else MODEL_CANDIDATES:
        if os.path.exists(path):
            print(f"PPO model: {path}")
            return PPOController(path)
    print("No trained PPO model found (run train.py): the table has baselines only.")
    return None


def run_episode(controller, seed: int) -> dict:
    """One full episode on the raw [0, 1] environment; returns the episode KPIs."""
    env = SixGNetworkEnv(seed=seed)
    obs, _ = env.reset()
    controller.reset()
    keys = ["reward", "sinr_db", "energy", "outage", "arrived", "dropped"]
    log = {k: [] for k in keys}
    for name in SLICE_NAMES:
        log[f"tput_{name}"], log[f"lat_{name}"], log[f"sla_{name}"] = [], [], []
    done = False
    while not done:
        obs, reward, terminated, truncated, info = env.step(controller.get_action(obs))
        done = terminated or truncated
        log["reward"].append(reward)
        log["sinr_db"].append(info["sinr_db"])
        log["energy"].append(info["energy"])
        log["outage"].append(info["outage"])
        log["arrived"].append(info["arrived_bits"])
        log["dropped"].append(info["dropped_bits"])
        for name in SLICE_NAMES:
            log[f"tput_{name}"].append(info["tput_mbps"][name])
            log[f"lat_{name}"].append(info["latency_ms"][name])
            log[f"sla_{name}"].append(info["sla_ok"][name])

    summary = {k: float(np.mean(v)) for k, v in log.items() if k not in ("arrived", "dropped")}
    summary["drop_ratio"] = float(np.sum(log["dropped"]) / max(np.sum(log["arrived"]), 1.0))
    return summary


def evaluate(
    n_episodes: int = 20,
    seed_start: int = TEST_SEED_START,
    save: bool = True,
    model_path: str | None = None,
) -> dict:
    controllers = list(get_all_baselines())
    ppo = load_ppo(model_path)
    if ppo is not None:
        controllers.append(ppo)

    seeds = list(range(seed_start, seed_start + n_episodes))
    results: dict[str, dict] = {}
    for controller in controllers:
        episodes = [run_episode(controller, seed) for seed in seeds]
        results[controller.name] = {
            key: {
                "mean": float(np.mean([e[key] for e in episodes])),
                "std": float(np.std([e[key] for e in episodes], ddof=1)) if n_episodes > 1 else 0.0,
            }
            for key in episodes[0]
        }
        r = results[controller.name]
        print(
            f"{controller.name:<24} reward {r['reward']['mean']:.3f} +/- {r['reward']['std']:.3f}"
            f"  eMBB {r['tput_eMBB']['mean']:.1f} Mbit/s  URLLC SLA {100 * r['sla_URLLC']['mean']:.1f} %"
            f"  energy {100 * r['energy']['mean']:.0f} %"
        )

    payload = {
        "meta": {"episodes": n_episodes, "seeds": [seeds[0], seeds[-1]], "steps_per_episode": 500},
        "results": results,
    }
    if save:
        os.makedirs(RESULTS_DIR, exist_ok=True)
        with open(RESULTS_PATH, "w") as f:
            json.dump(payload, f, indent=2)
        print(f"saved {RESULTS_PATH}")
    return payload


def plot(payload: dict, path: str = os.path.join(RESULTS_DIR, "comparison.png")) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    results = payload["results"]
    names = list(results)
    colors = ["#9aa4b2", "#6b8ab8", "#c58a5a", "#4f9d83", "#d1495b"][: len(names)]
    panels = [
        ("Mean reward per step", "reward", 1.0, ""),
        ("eMBB throughput per UE (Mbit/s)", "tput_eMBB", 1.0, ""),
        ("URLLC delay within 1 ms budget (%)", "sla_URLLC", 100.0, ""),
        ("eMBB latency (ms, lower is better)", "lat_eMBB", 1.0, ""),
        ("Energy, share of full-power input (%)", "energy", 100.0, ""),
        ("Dropped traffic (%)", "drop_ratio", 100.0, ""),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.6), constrained_layout=True)
    for ax, (title, key, scale, _) in zip(axes.flat, panels, strict=False):
        mean = [results[n][key]["mean"] * scale for n in names]
        std = [results[n][key]["std"] * scale for n in names]
        ax.bar(
            range(len(names)),
            mean,
            yerr=std,
            color=colors,
            width=0.7,
            capsize=3,
            error_kw={"elinewidth": 1, "ecolor": "#444"},
        )
        ax.set_title(title, fontsize=10.5, loc="left", fontweight="bold")
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels([n.replace(" ", "\n", 1) for n in names], fontsize=8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.grid(axis="y", alpha=0.25)
    meta = payload["meta"]
    fig.suptitle(
        f"Controllers on {meta['episodes']} held-out episodes of {meta['steps_per_episode']} steps "
        "(mean, error bar = one standard deviation across episodes)",
        fontsize=11,
    )
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=150)
    print(f"saved {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--no-plot", action="store_true")
    parser.add_argument("--model", default=None, help="path of a PPO .zip (default: best available)")
    args = parser.parse_args()
    out = evaluate(args.episodes, model_path=args.model)
    if not args.no_plot:
        plot(out)
