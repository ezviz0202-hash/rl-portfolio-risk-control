import os
from collections import Counter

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


def train_model(drawdown_lambda, downside_alpha=0.5, total_timesteps=10000):
    env = create_env(drawdown_lambda=drawdown_lambda, downside_alpha=downside_alpha)

    model = DQN(
        policy="MlpPolicy",
        env=env,
        verbose=0,
        learning_rate=1e-3,
        buffer_size=10000,
        learning_starts=1000,
        batch_size=32,
        gamma=0.99,
        train_freq=4,
        target_update_interval=500,
    )

    model.learn(total_timesteps=total_timesteps)

    os.makedirs("models", exist_ok=True)
    model_path = f"models/dqn_lambda_{drawdown_lambda}.zip"
    model.save(model_path)

    return model, env, model_path


def run_episode(model, env):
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


def summarize_actions(action_path):
    counts = Counter(action_path)
    total = len(action_path)

    summary = {}
    for action in [0, 1, 2]:
        summary[action] = {
            "count": counts.get(action, 0),
            "ratio": counts.get(action, 0) / total if total > 0 else 0.0,
        }
    return summary


if __name__ == "__main__":
    drawdown_lambdas = [0.0, 0.2, 0.5]
    results = {}

    for lam in drawdown_lambdas:
        model, env, model_path = train_model(
            drawdown_lambda=lam,
            downside_alpha=0.5,
            total_timesteps=10000,
        )

        wealth_path, action_path, drawdown_path = run_episode(model, env)
        action_summary = summarize_actions(action_path)

        results[lam] = {
            "model_path": model_path,
            "final_wealth": wealth_path[-1],
            "max_drawdown": max(drawdown_path),
            "action_summary": action_summary,
        }

        print(f"\nlambda = {lam}")
        print(f"model_path = {model_path}")
        print(f"final_wealth = {wealth_path[-1]:.2f}")
        print(f"max_drawdown = {max(drawdown_path):.4f}")

        print("action_distribution = {")
        for action in [0, 1, 2]:
            count = action_summary[action]["count"]
            ratio = action_summary[action]["ratio"]
            print(f"  {action}: count={count}, ratio={ratio:.2%}")
        print("}")

    print("\nsummary")
    for lam in drawdown_lambdas:
        print(f"lambda = {lam}")
        print(f"  final_wealth: {results[lam]['final_wealth']:.2f}")
        print(f"  max_drawdown: {results[lam]['max_drawdown']:.4f}")
        print("-" * 30)