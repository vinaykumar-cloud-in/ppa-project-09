"""
Benchmark Module (benchmark.py)
===============================
This module evaluates and compares the performance of Dijkstra, A* (Manhattan),
and A* (Euclidean) across computational efficiency, node expansion footprint,
and path optimality.

Clean Code Separation:
- Responsible for metrics logging, statistical calculations, and Matplotlib plotting.
- Can be called inside Pygame via keybinding [B] or executed independently via CLI.
"""

import os
import sys
from typing import Dict, List
import matplotlib
# Use Agg backend if headless or default GUI backend
if "pygame" in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from grid import Grid
from algorithms import solve_pathfinding, SearchResult


def run_comparative_benchmark(
    grid: Grid,
    allow_diagonal: bool = False,
    save_path: str = "benchmark_results.png"
) -> Dict[str, SearchResult]:
    """
    Runs Dijkstra and A* variations on the identical map configuration,
    prints a comparison table, and generates a side-by-side Matplotlib chart.

    Returns:
        dict: mapping algorithm names to their SearchResult instances.
    """
    algorithms = [
        "Dijkstra",
        "A* (Manhattan)",
        "A* (Euclidean)"
    ]

    total_free_cells = grid.get_traversable_cells_count()
    results: Dict[str, SearchResult] = {}

    print("\n" + "=" * 70)
    print("PATHFINDING PERFORMANCE BENCHMARK REPORT".center(70))
    print("=" * 70)
    print(f"Grid Dimensions: {grid.rows} x {grid.cols} | Total Free Cells: {total_free_cells}")
    print(f"Start: {grid.start} -> Goal: {grid.goal} | Diagonal Moves: {allow_diagonal}")
    print("-" * 70)
    print(f"{'Algorithm':<18} | {'Found':<6} | {'Explored':<10} | {'Ratio (%)':<10} | {'Cost':<8} | {'Time (ms)':<10}")
    print("-" * 70)

    for algo in algorithms:
        res = solve_pathfinding(grid, algorithm_name=algo, allow_diagonal=allow_diagonal)
        results[algo] = res
        ratio = (res.explored_count / max(1, total_free_cells)) * 100.0
        status_str = "YES" if res.found else "NO"
        print(f"{algo:<18} | {status_str:<6} | {res.explored_count:<10} | {ratio:>8.1f}% | {res.path_cost:<8.1f} | {res.elapsed_ms:>8.2f} ms")

    print("=" * 70)

    # Generate Matplotlib Comparison Plot
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.patch.set_facecolor('#1E1E2E')
    palette = ['#EBA0AC', '#89B4FA', '#A6E3A1']

    names = list(results.keys())
    explored = [results[k].explored_count for k in names]
    costs = [results[k].path_cost for k in names]
    times = [results[k].elapsed_ms for k in names]

    # Chart 1: Explored Nodes
    ax1 = axes[0]
    ax1.set_facecolor('#181825')
    bars1 = ax1.bar(names, explored, color=palette, edgecolor='white', linewidth=1)
    ax1.set_title("Explored Nodes (Lower = Better)", color='white', fontsize=12, fontweight='bold', pad=10)
    ax1.set_ylabel("Nodes Visited", color='white')
    ax1.tick_params(colors='white')
    ax1.grid(axis='y', linestyle='--', alpha=0.3)
    for bar in bars1:
        yval = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, yval + max(1, yval * 0.02), f"{int(yval)}", ha='center', va='bottom', color='white', fontweight='bold')

    # Chart 2: Path Cost (Optimality)
    ax2 = axes[1]
    ax2.set_facecolor('#181825')
    bars2 = ax2.bar(names, costs, color=palette, edgecolor='white', linewidth=1)
    ax2.set_title("Optimal Path Cost / Length", color='white', fontsize=12, fontweight='bold', pad=10)
    ax2.set_ylabel("Total Path Cost", color='white')
    ax2.tick_params(colors='white')
    ax2.grid(axis='y', linestyle='--', alpha=0.3)
    for bar in bars2:
        yval = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, yval + max(0.1, yval * 0.02), f"{yval:.1f}", ha='center', va='bottom', color='white', fontweight='bold')

    # Chart 3: Computation Time
    ax3 = axes[2]
    ax3.set_facecolor('#181825')
    bars3 = ax3.bar(names, times, color=palette, edgecolor='white', linewidth=1)
    ax3.set_title("Computation Time (ms)", color='white', fontsize=12, fontweight='bold', pad=10)
    ax3.set_ylabel("Execution Time (milliseconds)", color='white')
    ax3.tick_params(colors='white')
    ax3.grid(axis='y', linestyle='--', alpha=0.3)
    for bar in bars3:
        yval = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width() / 2, yval + max(0.01, yval * 0.02), f"{yval:.2f} ms", ha='center', va='bottom', color='white', fontweight='bold')

    plt.suptitle("Autonomous Robot Pathfinding Algorithm Comparison", color='white', fontsize=15, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"\n[INFO] Benchmark plot saved successfully to: {os.path.abspath(save_path)}\n")

    return results


if __name__ == "__main__":
    # Test benchmark on a structured maze
    test_grid = Grid(rows=30, cols=40)
    test_grid.generate_recursive_division_maze()
    run_comparative_benchmark(test_grid, allow_diagonal=False)
