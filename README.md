# ppa-project-09
# Autonomous Mobile Robot 2D Pathfinding Simulator

A modular, real-time Python simulation environment designed to prototype, visualize, and benchmark collision-free robot navigation algorithms in a risk-free virtual world.

---

## Clean Code Separation (Modular Architecture)

To ensure high maintainability, code clarity, and ease of explanation during project reviews and viva examinations, the project is strictly divided into decoupled modules:

```
pathfinding_simulator/
├── grid.py               # 2D Map layout, cell states, obstacle painting & maze generation
├── algorithms.py         # Pure search math: Dijkstra, A* (Manhattan, Euclidean) & stepping logic
├── main.py               # Interactive Pygame window, HUD dashboard, animation loop & user controls
├── run_simulator.py      # Entry-point alias (for quick launching)
├── benchmark.py          # Standalone Matplotlib comparative benchmark & chart generator
├── test_pathfinding.py   # Automated unit tests verifying optimality, heuristics & edge cases
├── run_simulator.bat     # One-click Windows batch launcher
├── benchmark_results.png # Generated visual comparison plot
└── README.md             # Complete user documentation & viva preparation guide
```

### Module Responsibilities:
1. **`grid.py`**:
   - Manages the $30 \times 40$ 2D spatial grid representation using `numpy`.
   - Defines cell states via `CellType` enum: `EMPTY`, `OBSTACLE`, `START`, `GOAL`, `OPEN_SET`, `CLOSED_SET`, `PATH`.
   - Implements collision-safe obstacle drawing, erasing, start/goal relocation, and procedural maze generation (Recursive Division).
2. **`algorithms.py`**:
   - Pure mathematical graph-traversal engine without any GUI dependencies.
   - Implements **Dijkstra's Algorithm** with `heapq` priority queue.
   - Implements **A\* Search** with admissible heuristics: **Manhattan Distance** ($L_1$), **Euclidean Distance** ($L_2$), and **Octile Distance**.
   - Features generator stepping (`search_step_generator`) for live 60 FPS animation and synchronous solving (`solve_pathfinding`) for fast benchmarking.
3. **`main.py` / `run_simulator.py`**:
   - Manages the Pygame display, mouse click/drag listeners, and UI button controls.
   - Renders a real-time HUD dashboard displaying computation time (ms), path length, and explored node ratio.
   - Highlights the final collision-free trajectory step-by-step from start to goal.
4. **`benchmark.py`**:
   - Compares Dijkstra vs A* (Manhattan) vs A* (Euclidean) on identical maps.
   - Generates a 3-panel Matplotlib bar chart comparing:
     - Nodes Explored (Search Efficiency)
     - Optimal Path Cost (Optimality Verification)
     - Computation Time in milliseconds

---

## Quick Start & How to Run

### Method 1: Double-Click Launcher (Windows)
Double-click `run_simulator.bat` to launch the simulator immediately.

### Method 2: Command Line
Open a terminal in this directory and execute:
```bash
python main.py
```
*(Or `python run_simulator.py`)*

To run the automated test suite:
```bash
python test_pathfinding.py
```

To run a comparative benchmark directly from CLI:
```bash
python benchmark.py
```

---

## User Controls & Keybinding Cheat Sheet

| Input | Action | Description |
| :--- | :--- | :--- |
| **Left Click + Drag** | Draw Obstacles | Paint impassable barrier walls on the grid |
| **Right Click + Drag** | Erase Obstacles | Remove walls / clear cells back to open space |
| **Drag Start / Goal** | Relocate Markers | Click on Green (Start) or Red (Goal) and drag to any cell |
| `[SPACE]` | Start / Pause | Begin real-time search animation or pause execution |
| `[T]` | **Drive Robot** | **Spawn physical robot agent to drive path with real-time dynamic replanning** |
| `[R]` | Reset Search | Clear frontier, visited nodes, and path while keeping walls |
| `[C]` | Clear Map | Wipe all obstacle walls and search data |
| `[M]` | Maze Generator | Procedurally generates a corridor maze (Recursive Division) |
| `[D]` | Scatter Walls | Generates random obstacle clusters for testing |
| `[1]` | Select Dijkstra | Guaranteed shortest path using uniform-cost search ($h=0$) |
| `[2]` | Select A* Manhattan | Fast directional search using grid Manhattan distance |
| `[3]` | Select A* Euclidean | Direct straight-line heuristic distance search |
| `[4]` | Toggle Diagonal | Switch between 4-directional and 8-directional movement |
| `[UP] / [DOWN]` | Adjust Speed | Cycle animation speeds (1x, 3x, 10x, 30x, 100x steps/frame) |
| `[B]` | Run Benchmark | Benchmarks all algorithms and exports `benchmark_results.png` |

---

## Key Theory & Viva / Review Talking Points

### 1. Why use A* instead of Dijkstra?
- **Dijkstra** explores nodes radially in all directions like an expanding circle because its priority is solely $g(n)$ (cost from start). It does not know where the destination is.
- **A\*** evaluates $f(n) = g(n) + h(n)$, combining past cost with an estimate of remaining distance. It guides the search directly towards the goal, drastically cutting the number of expanded nodes while still guaranteeing the mathematically shortest path.

### 2. What makes a heuristic "Admissible"?
A heuristic $h(n)$ is **admissible** if it never overestimates the true cost to reach the goal:
$$h(n) \le h^*(n)$$
- **Manhattan Distance**: Admissible for 4-connected grid movement because the shortest possible path without obstacles is $|dx| + |dy|$.
- **Euclidean Distance**: Admissible for both 4-connected and 8-connected grid movement because the straight-line physical distance is always $\le$ any path along the grid.

### 4. Live Classroom Demonstration Script (How to Ace Your Review)
1. **Launch**: Launch `run_simulator.bat` or `python main.py`.
2. **Procedural Maze**: Press `[M]` to generate a corridor maze. Show how corridors connect from Start to Goal.
3. **Compare Dijkstra vs A\***:
   - Select Dijkstra (`[1]`) and press `[SPACE]`. Point out how Dijkstra searches radially in a large circle exploring over 60% of the entire grid.
   - Press `[R]`, select A* Manhattan (`[2]`), and press `[SPACE]`. Point out how A* darts straight down the optimal path with ~20% node exploration.
4. **Trigger Benchmarks**: Press `[B]`. Explain the generated `benchmark_results.png` 3-panel chart.
5. **The Showstopper (Dynamic Robot Traversal & Replanning)**:
   - Press `[T]` to spawn the Autonomous Mobile Robot. Watch the robot's heading angle rotate and its forward LiDAR perception cone scan the corridor.
   - **While the robot is driving down the hallway, use Left-Click to draw a wall directly across its path.**
   - Watch the robot halt, flash its hazard detection radar, dynamically replan a detour around the obstacle in real time, and continue safely to the destination!
