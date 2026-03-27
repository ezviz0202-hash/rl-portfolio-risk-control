import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


DISPLAY_NAMES = {
    "RL_lambda_0.0": "RL (λ=0.0)",
    "RL_lambda_0.2": "RL (λ=0.2)",
    "RL_lambda_0.5": "RL (λ=0.5)",
    "Baseline_60_40": "Baseline 60/40",
}


def ensure_output_dir(output_dir="results"):
    os.makedirs(output_dir, exist_ok=True)


def plot_wealth_paths(output_dir="results"):
    data = np.load("risk_wealth_paths.npz")

    strategy_order = [
        "RL_lambda_0.0",
        "RL_lambda_0.2",
        "RL_lambda_0.5",
        "Baseline_60_40",
    ]

    plt.figure(figsize=(10, 6))

    for strategy in strategy_order:
        paths = data[strategy]
        mean_path = paths.mean(axis=0)
        std_path = paths.std(axis=0)

        x = np.arange(len(mean_path))
        plt.plot(x, mean_path, label=DISPLAY_NAMES[strategy], linewidth=2)
        plt.fill_between(x, mean_path - std_path, mean_path + std_path, alpha=0.2)

    plt.title("Mean Wealth Paths under Different Risk Penalties")
    plt.xlabel("Months")
    plt.ylabel("Wealth")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.ticklabel_format(style="plain", axis="y")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "risk_wealth_paths.png"), dpi=300)
    plt.close()


def plot_terminal_distribution(output_dir="results"):
    data = np.load("risk_terminal_wealths.npz")

    strategy_order = [
        "RL_lambda_0.0",
        "RL_lambda_0.2",
        "RL_lambda_0.5",
        "Baseline_60_40",
    ]

    terminal_values = [data[strategy] for strategy in strategy_order]
    tick_names = [DISPLAY_NAMES[strategy] for strategy in strategy_order]

    plt.figure(figsize=(10, 6))

    try:
        plt.boxplot(terminal_values, tick_labels=tick_names, showfliers=False)
    except TypeError:
        plt.boxplot(terminal_values, labels=tick_names, showfliers=False)

    plt.title("Terminal Wealth Distribution")
    plt.xlabel("Strategy")
    plt.ylabel("Terminal Wealth")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.ticklabel_format(style="plain", axis="y")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "risk_terminal_distribution.png"), dpi=300)
    plt.close()


def plot_drawdown_comparison(output_dir="results"):
    results_df = pd.read_csv("risk_evaluation_results.csv", index_col=0)

    strategy_order = [
        "RL_lambda_0.0",
        "RL_lambda_0.2",
        "RL_lambda_0.5",
        "Baseline_60_40",
    ]

    drawdowns = [results_df.loc[strategy, "Mean Max Drawdown"] for strategy in strategy_order]
    tick_names = [DISPLAY_NAMES[strategy] for strategy in strategy_order]

    plt.figure(figsize=(10, 6))
    plt.bar(tick_names, drawdowns)

    plt.title("Mean Maximum Drawdown Comparison")
    plt.xlabel("Strategy")
    plt.ylabel("Mean Max Drawdown")
    plt.grid(True, linestyle="--", alpha=0.6, axis="y")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "risk_drawdown_comparison.png"), dpi=300)
    plt.close()


def print_summary():
    results_df = pd.read_csv("risk_evaluation_results.csv", index_col=0)
    print(results_df.round(4))


if __name__ == "__main__":
    ensure_output_dir()
    print_summary()
    plot_wealth_paths()
    plot_terminal_distribution()
    plot_drawdown_comparison()