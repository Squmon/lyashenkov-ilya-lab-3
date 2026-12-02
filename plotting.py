from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_history(history, output_path: str | Path) -> None:
    temperatures = history["temperature"]
    current_lengths = history["current_length"]
    best_lengths = history["best_length"]

    fig, axis = plt.subplots()
    axis.plot(temperatures, current_lengths, label="Mean current length")
    axis.plot(temperatures, best_lengths, label="Best length")
    axis.set_xlabel("Temperature")
    axis.set_ylabel("Tour length")
    axis.set_title("Tour length against temperature")
    axis.legend()
    axis.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_tour(coords_flat, tour, output_path: str | Path) -> None:
    coords = coords_flat.reshape(-1, 2)
    ordered = coords[tour]
    ordered = ordered[list(range(len(ordered))) + [0]]

    fig, axis = plt.subplots()
    axis.plot(ordered[:, 0], ordered[:, 1], "-o", markersize=3)
    axis.set_xlabel("x")
    axis.set_ylabel("y")
    axis.set_title("Best tour")
    axis.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)