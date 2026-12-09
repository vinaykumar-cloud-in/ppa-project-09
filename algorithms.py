"""
Algorithms Module (algorithms.py)
=================================
This module contains the mathematical graph-search logic for autonomous robot navigation:
1. Dijkstra's Algorithm: Guaranteed shortest path on weighted/unweighted graphs without heuristics.
2. A* Search Algorithm: Heuristic-guided search optimizing exploration speed while preserving optimality.
3. Admissible Heuristics: Manhattan Distance, Euclidean Distance, and Octile Distance.

Clean Code Separation:
- Contains PURE search math and graph traversal logic.
- Fully decoupled from Pygame rendering and UI event handling.
- Provides both generator-based stepping (for live 60 FPS animation) and batch solving (for benchmarking).
"""

from dataclasses import dataclass
import heapq
import math
import time
from typing import Callable, Dict, Generator, List, Optional, Set, Tuple

from grid import Grid


# Type aliases
Node = Tuple[int, int]


def manhattan_heuristic(a: Node, b: Node) -> float:
    """
    Manhattan Distance Heuristic: L1 norm.
    Formula: h(n) = |r_a - r_b| + |c_a - c_b|
    
    Admissibility:
    - On a 4-connected grid where each step has cost 1, the Manhattan distance
      never overestimates the true minimal cost to the goal, guaranteeing A* optimality.
    """
    return float(abs(a[0] - b[0]) + abs(a[1] - b[1]))


def euclidean_heuristic(a: Node, b: Node) -> float:
    """
    Euclidean Distance Heuristic: L2 norm (straight-line distance).
    Formula: h(n) = sqrt((r_a - r_b)^2 + (c_a - c_b)^2)
    
    Admissibility:
    - Admissible in both 4-connected and 8-connected grids because the straight-line
      distance between two Euclidean points is the absolute shortest possible physical distance.
    """
    return math.hypot(a[0] - b[0], a[1] - b[1])


def octile_heuristic(a: Node, b: Node) -> float:
    """
    Octile / Diagonal Distance Heuristic.
    Admissible for 8-connected grid movement with diagonal cost sqrt(2).
    """
    dx = abs(a[0] - b[0])
    dy = abs(a[1] - b[1])
    # 1.41421356 is sqrt(2)
    return (dx + dy) + (1.41421356 - 2.0) * min(dx, dy)


def zero_heuristic(a: Node, b: Node) -> float:
    """
    Trivial zero heuristic: h(n) = 0.
    Reduces A* search directly to Dijkstra's algorithm.
    """
    return 0.0


@dataclass
class SearchResult:
    """Encapsulates the final outcome and performance metrics of a pathfinding run."""
    found: bool
    path: List[Node]
    path_cost: float
    explored_count: int
    elapsed_ms: float
    algorithm_name: str


def reconstruct_path(parent_map: Dict[Node, Node], current: Node) -> List[Node]:
    """
    Backtracks from goal node to start node using parent pointers
    and returns the path ordered from Start -> Goal.
    """
    path = [current]
    while current in parent_map:
        current = parent_map[current]
        path.append(current)
    path.reverse()
    return path


def search_step_generator(
    grid: Grid,
    algorithm_name: str = "A* (Manhattan)",
    allow_diagonal: bool = False,
    custom_start: Optional[Node] = None,
    custom_goal: Optional[Node] = None
) -> Generator[dict, None, SearchResult]:
    """
    Step-by-step generator for real-time visual animation in Pygame.
    
    Yields events:
      - {'type': 'frontier', 'node': (r, c)} when a neighbor is discovered
      - {'type': 'visit', 'node': (r, c)} when a node is expanded from priority queue
      - {'type': 'path_step', 'node': (r, c)} during backward trajectory highlight
      - {'type': 'done', 'result': SearchResult} when search completes
    """
    start_time = time.perf_counter()

    # Determine heuristic based on algorithm selection
    if algorithm_name == "Dijkstra":
        heuristic_fn = zero_heuristic
    elif "Manhattan" in algorithm_name:
        heuristic_fn = manhattan_heuristic
    elif "Euclidean" in algorithm_name:
        heuristic_fn = euclidean_heuristic
    elif "Octile" in algorithm_name:
        heuristic_fn = octile_heuristic
    else:
        heuristic_fn = manhattan_heuristic

    start = custom_start if custom_start is not None else grid.start
    goal = custom_goal if custom_goal is not None else grid.goal

    # Immediate edge case: Start is Goal
    if start == goal:
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        res = SearchResult(
            found=True,
            path=[start],
            path_cost=0.0,
            explored_count=1,
            elapsed_ms=elapsed_ms,
            algorithm_name=algorithm_name
        )
        yield {'type': 'done', 'result': res}
        return res

    # Priority queue stores tuples:
    # (f_score, h_score, counter, current_node)
    # Using h_score and insertion counter breaks ties deterministically
    counter = 0
    open_heap = []
    
    # g_score[n] = cost of cheapest path from start to n currently known
    g_score: Dict[Node, float] = {start: 0.0}
    parent_map: Dict[Node, Node] = {}
    
    start_h = heuristic_fn(start, goal)
    heapq.heappush(open_heap, (start_h, start_h, counter, start))
    
    # Track visited / closed set to avoid redundant expansion
    closed_set: Set[Node] = set()
    open_set_nodes: Set[Node] = {start}

    explored_count = 0
    path_found = False
    final_path: List[Node] = []
    total_cost = 0.0

    while open_heap:
        current_f, current_h, _, current = heapq.heappop(open_heap)
        open_set_nodes.discard(current)

        if current in closed_set:
            continue

        closed_set.add(current)
        explored_count += 1

        # Yield visual event for expanding this node (except start/goal markers)
        if current != start and current != goal:
            yield {'type': 'visit', 'node': current}

        # Goal check
        if current == goal:
            path_found = True
            total_cost = g_score[goal]
            final_path = reconstruct_path(parent_map, goal)
            break

        # Explore all valid traversable neighbors
        for neighbor, step_cost in grid.get_neighbors(current[0], current[1], allow_diagonal):
            if neighbor in closed_set:
                continue

            tentative_g = g_score[current] + step_cost

            if neighbor not in g_score or tentative_g < g_score[neighbor]:
                g_score[neighbor] = tentative_g
                parent_map[neighbor] = current
                h = heuristic_fn(neighbor, goal)
                
                # Small tie-breaker multiplier (1 + 1e-4) prefers paths closer to goal
                f = tentative_g + h * 1.0001
                counter += 1
                heapq.heappush(open_heap, (f, h, counter, neighbor))
                
                if neighbor not in open_set_nodes:
                    open_set_nodes.add(neighbor)
                    if neighbor != start and neighbor != goal:
                        yield {'type': 'frontier', 'node': neighbor}

    elapsed_ms = (time.perf_counter() - start_time) * 1000.0

    if path_found:
        # Animate backward path reconstruction
        for p_node in final_path:
            if p_node != start and p_node != goal:
                yield {'type': 'path_step', 'node': p_node}

    result = SearchResult(
        found=path_found,
        path=final_path,
        path_cost=round(total_cost, 2),
        explored_count=explored_count,
        elapsed_ms=round(elapsed_ms, 2),
        algorithm_name=algorithm_name
    )

    yield {'type': 'done', 'result': result}
    return result


def solve_pathfinding(
    grid: Grid,
    algorithm_name: str = "A* (Manhattan)",
    allow_diagonal: bool = False,
    custom_start: Optional[Node] = None,
    custom_goal: Optional[Node] = None
) -> SearchResult:
    """
    Non-generator synchronous execution.
    Runs the algorithm to completion immediately without visual animation delays.
    Ideal for benchmark evaluation, automated unit tests, and live dynamic replanning.
    """
    gen = search_step_generator(grid, algorithm_name, allow_diagonal, custom_start, custom_goal)
    last_res = None
    for step in gen:
        if step['type'] == 'done':
            last_res = step['result']
    return last_res


def replan_path(
    grid: Grid,
    current_node: Node,
    goal_node: Node,
    algorithm_name: str = "A* (Manhattan)",
    allow_diagonal: bool = False
) -> SearchResult:
    """
    Rapidly computes a detour trajectory from the robot's current position to the destination.
    Invoked in real time when dynamic obstacles block the active path.
    """
    return solve_pathfinding(
        grid,
        algorithm_name=algorithm_name,
        allow_diagonal=allow_diagonal,
        custom_start=current_node,
        custom_goal=goal_node
    )
