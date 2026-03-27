import numpy as np
import pandas as pd
from stable_baselines3 import DQN

from data_loader import load_returns
from risk_env_phase2 import RiskAwareRetirementEnvPhase2


def create_env(drawdown_lambda, downside_alpha=0.5):
    stock_returns, bond_returns = load_returns("market_data.csv")

    return RiskAwareRetirementEnvPhase2(
        stock_returns=stock_returns,
        bond_returns=bond_returns,
        gamma=3.0,
        initial_wealth=100000.0,
        target_wealth=500000.0,
        horizon_months=180,
        drawdown_lambda=drawdown_lambda,
        downside_alpha=downside_alpha,
    )


def run_rl_episode(model, env):
    obs, _ = env.reset()

    wealth_path = [env.wealth]
    action_path = []
    drawdown_path = [env.current_drawdown]

    terminated = False
    truncated = False

    while not (terminated or truncated):
        action, _ = model.predict(obs, deterministic=True)
        action = int(action)

        obs, _, terminated, truncated, info = env.step(action)

        wealth_path.append(info["wealth"])
        action_path.append(action)
        drawdown_path.append(info["drawdown"])

    return wealth_path, action_path, drawdown_path


def run_fixed_weight_episode(env, stock_weight=0.6):
    obs, _ = env.reset()

    wealth = env.wealth
    peak_wealth = wealth
    wealth_path = [wealth]
    drawdown_path = [0.0]

    start_idx = env.start_idx
    horizon = env.horizon_months

    for t in range(horizon):
        idx = start_idx + t

        stock_return = float(env.stock_returns[idx])
        bond_return = float(env.bond_returns[idx])

        bond_weight = 1.0 - stock_weight
        portfolio_return = stock_weight * stock_return + bond_weight * bond_return

        wealth *= 1.0 + portfolio_return
        peak_wealth = max(peak_wealth, wealth)
        drawdown = (peak_wealth - wealth) / peak_wealth

        wealth_path.append(wealth)
        drawdown_path.append(drawdown)

    return wealth_path, drawdown_path


def compute_max_drawdown(wealth_path):
    wealth_array = np.asarray(wealth_path, dtype=np.float64)
    running_max = np.maximum.accumulate(wealth_array)
    drawdown = (running_max - wealth_array) / running_max
    return float(np.max(drawdown))


def summarize_performance(terminal_wealths, wealth_paths, target_wealth):
    terminal_wealths = np.asarray(terminal_wealths, dtype=np.float64)
    max_drawdowns = [compute_max_drawdown(path) for path in wealth_paths]

    return {
        "Mean Terminal Wealth": float(np.mean(terminal_wealths)),
        "Median Terminal Wealth": float(np.median(terminal_wealths)),
        "Std Terminal Wealth": float(np.std(terminal_wealths)),
        "Goal Hit Rate": float(np.mean(terminal_wealths >= target_wealth)),
        "Mean Max Drawdown": float(np.mean(max_drawdowns)),
    }


def evaluate_rl_strategy(model_path, drawdown_lambda, downside_alpha=0.5, n_episodes=100):
    env = create_env(drawdown_lambda=drawdown_lambda, downside_alpha=downside_alpha)
    model = DQN.load(model_path)

    terminal_wealths = []
    wealth_paths = []
    action_paths = []
    drawdown_paths = []

    for _ in range(n_episodes):
        wealth_path, action_path, drawdown_path = run_rl_episode(model, env)

        terminal_wealths.append(wealth_path[-1])
        wealth_paths.append(wealth_path)
        action_paths.append(action_path)
        drawdown_paths.append(drawdown_path)

    summary = summarize_performance(
        terminal_wealths=terminal_wealths,
        wealth_paths=wealth_paths,
        target_wealth=env.target_wealth,
    )

    return summary, terminal_wealths, wealth_paths, action_paths, drawdown_paths


def evaluate_baseline(stock_weight=0.6, n_episodes=100):
    env = create_env(drawdown_lambda=0.0, downside_alpha=0.5)

    terminal_wealths = []
    wealth_paths = []
    drawdown_paths = []

    for _ in range(n_episodes):
        wealth_path, drawdown_path = run_fixed_weight_episode(env, stock_weight=stock_weight)

        terminal_wealths.append(wealth_path[-1])
        wealth_paths.append(wealth_path)
        drawdown_paths.append(drawdown_path)

    summary = summarize_performance(
        terminal_wealths=terminal_wealths,
        wealth_paths=wealth_paths,
        target_wealth=env.target_wealth,
    )

    return summary, terminal_wealths, wealth_paths, drawdown_paths


if __name__ == "__main__":
    n_episodes = 100
    downside_alpha = 0.5

    summary_table = {}
    terminal_wealths_dict = {}
    wealth_paths_dict = {}
    action_paths_dict = {}
    drawdown_paths_dict = {}

    rl_configs = [
        ("RL_lambda_0.0", "models/dqn_lambda_0.0.zip", 0.0),
        ("RL_lambda_0.2", "models/dqn_lambda_0.2.zip", 0.2),
        ("RL_lambda_0.5", "models/dqn_lambda_0.5.zip", 0.5),
    ]

    for strategy_name, model_path, lam in rl_configs:
        summary, terminal_wealths, wealth_paths, action_paths, drawdown_paths = evaluate_rl_strategy(
            model_path=model_path,
            drawdown_lambda=lam,
            downside_alpha=downside_alpha,
            n_episodes=n_episodes,
        )

        summary_table[strategy_name] = summary
        terminal_wealths_dict[strategy_name] = np.asarray(terminal_wealths, dtype=np.float64)
        wealth_paths_dict[strategy_name] = np.asarray(wealth_paths, dtype=np.float64)
        action_paths_dict[strategy_name] = np.asarray(action_paths, dtype=np.int32)
        drawdown_paths_dict[strategy_name] = np.asarray(drawdown_paths, dtype=np.float64)

    summary, terminal_wealths, wealth_paths, drawdown_paths = evaluate_baseline(
        stock_weight=0.6,
        n_episodes=n_episodes,
    )

    summary_table["Baseline_60_40"] = summary
    terminal_wealths_dict["Baseline_60_40"] = np.asarray(terminal_wealths, dtype=np.float64)
    wealth_paths_dict["Baseline_60_40"] = np.asarray(wealth_paths, dtype=np.float64)
    drawdown_paths_dict["Baseline_60_40"] = np.asarray(drawdown_paths, dtype=np.float64)

    results_df = pd.DataFrame(summary_table).T
    print(results_df.round(4))

    results_df.to_csv("risk_evaluation_results.csv")
    np.savez("risk_terminal_wealths.npz", **terminal_wealths_dict)
    np.savez("risk_wealth_paths.npz", **wealth_paths_dict)
    np.savez("risk_drawdown_paths.npz", **drawdown_paths_dict)
    np.savez("risk_action_paths.npz", **action_paths_dict)