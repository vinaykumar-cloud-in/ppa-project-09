#TIMMA VINAY KUMAR

"""
Automated Test Suite (test_pathfinding.py)
==========================================
Verifies correctness, edge cases, and optimality guarantees for:
- Dijkstra's Algorithm
- A* Search (Manhattan Heuristic)
- A* Search (Euclidean Heuristic)
- 4-way and 8-way movement
- Trapped / Unreachable destination handling
- Benchmark generation
"""

import unittest
from grid import Grid, CellType
from algorithms import (
    solve_pathfinding,
    manhattan_heuristic,
    euclidean_heuristic,
    octile_heuristic
)
from benchmark import run_comparative_benchmark


class TestPathfinding(unittest.TestCase):

    def setUp(self):
        self.grid = Grid(rows=15, cols=20)
        self.grid.set_start(2, 2)
        self.grid.set_goal(12, 17)

    def test_open_grid_shortest_path(self):
        """Test that Dijkstra and A* both find the optimal path length on an open grid."""
        res_dijkstra = solve_pathfinding(self.grid, "Dijkstra", allow_diagonal=False)
        res_astar = solve_pathfinding(self.grid, "A* (Manhattan)", allow_diagonal=False)

        self.assertTrue(res_dijkstra.found, "Dijkstra should find a path")
        self.assertTrue(res_astar.found, "A* should find a path")
        
        # Manhattan distance on 4-way grid: |12-2| + |17-2| = 10 + 15 = 25
        expected_len = 25.0
        self.assertEqual(res_dijkstra.path_cost, expected_len)
        self.assertEqual(res_astar.path_cost, expected_len)

        # A* with admissible heuristic should explore significantly fewer nodes than uninformed Dijkstra
        self.assertLess(res_astar.explored_count, res_dijkstra.explored_count,
                        "A* must explore fewer nodes than Dijkstra on an open grid")

    def test_wall_obstacle_navigation(self):
        """Test that paths navigate around a solid vertical wall."""
        # Build vertical wall with a doorway
        for r in range(1, 14):
            if r != 7:  # Doorway at row 7
                self.grid.set_obstacle(r, 10, True)

        res_dijkstra = solve_pathfinding(self.grid, "Dijkstra", allow_diagonal=False)
        res_astar = solve_pathfinding(self.grid, "A* (Manhattan)", allow_diagonal=False)

        self.assertTrue(res_dijkstra.found)
        self.assertTrue(res_astar.found)
        self.assertEqual(res_dijkstra.path_cost, res_astar.path_cost)
        self.assertIn((7, 10), res_astar.path, "Path must traverse the doorway at (7, 10)")

    def test_completely_blocked_goal(self):
        """Test graceful handling when the goal is completely sealed off by obstacles."""
        gr, gc = self.grid.goal
        # Surround goal with walls
        for dr in [-1, 0, 1]:
            for dc in [-1, 0, 1]:
                if dr != 0 or dc != 0:
                    self.grid.set_obstacle(gr + dr, gc + dc, True)

        res_dijkstra = solve_pathfinding(self.grid, "Dijkstra", allow_diagonal=False)
        res_astar = solve_pathfinding(self.grid, "A* (Manhattan)", allow_diagonal=False)

        self.assertFalse(res_dijkstra.found, "Dijkstra should report no path")
        self.assertFalse(res_astar.found, "A* should report no path")
        self.assertEqual(len(res_dijkstra.path), 0)
        self.assertEqual(len(res_astar.path), 0)

    def test_start_equals_goal(self):
        """Test edge case where start and goal are the same point."""
        self.grid.goal = self.grid.start
        res = solve_pathfinding(self.grid, "A* (Manhattan)")
        self.assertTrue(res.found)
        self.assertEqual(res.path_cost, 0.0)
        self.assertEqual(len(res.path), 1)

    def test_diagonal_movement_shorter_cost(self):
        """Test that 8-way diagonal movement yields shorter Euclidean path cost than 4-way."""
        res_4way = solve_pathfinding(self.grid, "A* (Euclidean)", allow_diagonal=False)
        res_8way = solve_pathfinding(self.grid, "A* (Euclidean)", allow_diagonal=True)

        self.assertTrue(res_4way.found)
        self.assertTrue(res_8way.found)
        self.assertLess(res_8way.path_cost, res_4way.path_cost, "8-way diagonal path cost should be strictly less")

    def test_dynamic_replanning(self):
        """Test that dynamic replanner detects obstacle on active trajectory and computes a valid detour."""
        initial_res = solve_pathfinding(self.grid, "A* (Manhattan)")
        self.assertTrue(initial_res.found)
        self.assertGreater(len(initial_res.path), 3)

        # Place an obstacle directly at the 2nd waypoint
        hazard_node = initial_res.path[2]
        self.grid.set_obstacle(hazard_node[0], hazard_node[1], True)

        # Check path clearance detection
        self.assertFalse(self.grid.is_path_clear(initial_res.path, from_index=1))

        # Replan detour from 1st waypoint
        current_node = initial_res.path[1]
        replan_res = solve_pathfinding(self.grid, "A* (Manhattan)", custom_start=current_node, custom_goal=self.grid.goal)
        self.assertTrue(replan_res.found)
        self.assertNotIn(hazard_node, replan_res.path, "Detour path must not contain the hazard obstacle")

    def test_benchmark_runner(self):
        """Test that benchmark suite runs on current grid and returns metrics for all 3 algorithms."""
        bench_res = run_comparative_benchmark(self.grid, allow_diagonal=False, save_path="test_benchmark.png")
        self.assertIn("Dijkstra", bench_res)
        self.assertIn("A* (Manhattan)", bench_res)
        self.assertIn("A* (Euclidean)", bench_res)
        for algo, r in bench_res.items():
            self.assertTrue(r.found)
            self.assertGreater(r.explored_count, 0)


if __name__ == "__main__":
    unittest.main()
