"""
Grid Module (grid.py)
=====================
This module manages the 2D spatial environment for the robot pathfinding simulator.
It encapsulates grid coordinates, cell state representations, obstacle drawing,
and automated maze generation.

Clean Code Separation:
- Handles ONLY map layout, cell state representations, and grid geometry.
- Decoupled from pathfinding math (algorithms.py) and Pygame rendering (main.py).
"""

from enum import IntEnum
import random
import numpy as np


class CellType(IntEnum):
    """
    Enumeration of all possible states for a cell in the 2D grid world.
    """
    EMPTY = 0         # Free traversable space
    OBSTACLE = 1      # Impassable barrier (wall)
    START = 2         # Initial robot position
    GOAL = 3          # Destination target position
    OPEN_SET = 4      # Frontier / Discovered nodes awaiting evaluation
    CLOSED_SET = 5    # Explored / Visited nodes
    PATH = 6          # Final collision-free trajectory


class Grid:
    """
    Represents the 2D simulation grid world.

    Attributes:
        rows (int): Number of vertical grid cells.
        cols (int): Number of horizontal grid cells.
        matrix (np.ndarray): 2D integer array containing CellType values.
        start (tuple): (row, col) position of the start node.
        goal (tuple): (row, col) position of the goal node.
    """

    def __init__(self, rows: int = 30, cols: int = 40):
        self.rows = rows
        self.cols = cols
        self.matrix = np.full((rows, cols), CellType.EMPTY, dtype=int)
        
        # Default start and goal locations
        self.start = (rows // 2, cols // 6)
        self.goal = (rows // 2, cols - cols // 6 - 1)
        
        self.matrix[self.start] = CellType.START
        self.matrix[self.goal] = CellType.GOAL

    def in_bounds(self, row: int, col: int) -> bool:
        """Check if a coordinate lies within grid boundaries."""
        return 0 <= row < self.rows and 0 <= col < self.cols

    def is_traversable(self, row: int, col: int) -> bool:
        """Check if a coordinate can be traversed by the robot."""
        if not self.in_bounds(row, col):
            return False
        return self.matrix[row, col] != CellType.OBSTACLE

    def set_start(self, row: int, col: int) -> bool:
        """Relocate the start position."""
        if not self.in_bounds(row, col) or (row, col) == self.goal:
            return False
        # Clear previous start
        prev_r, prev_c = self.start
        self.matrix[prev_r, prev_c] = CellType.EMPTY
        
        self.start = (row, col)
        self.matrix[row, col] = CellType.START
        return True

    def set_goal(self, row: int, col: int) -> bool:
        """Relocate the goal position."""
        if not self.in_bounds(row, col) or (row, col) == self.start:
            return False
        # Clear previous goal
        prev_r, prev_c = self.goal
        self.matrix[prev_r, prev_c] = CellType.EMPTY
        
        self.goal = (row, col)
        self.matrix[row, col] = CellType.GOAL
        return True

    def set_obstacle(self, row: int, col: int, is_obstacle: bool = True) -> bool:
        """Add or remove an obstacle at (row, col). Cannot overwrite start or goal."""
        if not self.in_bounds(row, col):
            return False
        if (row, col) == self.start or (row, col) == self.goal:
            return False
        
        if is_obstacle:
            self.matrix[row, col] = CellType.OBSTACLE
        else:
            self.matrix[row, col] = CellType.EMPTY
        return True

    def clear_search(self):
        """
        Clears search visualization states (OPEN_SET, CLOSED_SET, PATH)
        while preserving all user-drawn obstacles, start, and goal.
        """
        mask = (self.matrix == CellType.OPEN_SET) | \
               (self.matrix == CellType.CLOSED_SET) | \
               (self.matrix == CellType.PATH)
        self.matrix[mask] = CellType.EMPTY
        self.matrix[self.start] = CellType.START
        self.matrix[self.goal] = CellType.GOAL

    def clear_all(self):
        """Wipes all obstacles and search data, keeping only Start and Goal."""
        self.matrix.fill(CellType.EMPTY)
        self.matrix[self.start] = CellType.START
        self.matrix[self.goal] = CellType.GOAL

    def get_traversable_cells_count(self) -> int:
        """Returns the total number of non-obstacle cells in the grid."""
        obstacle_count = np.count_nonzero(self.matrix == CellType.OBSTACLE)
        return (self.rows * self.cols) - obstacle_count

    def is_path_clear(self, path: list, from_index: int = 0) -> bool:
        """
        Checks if the remaining path from `from_index` is completely clear of obstacles.
        Used for real-time collision detection during robot traversal.
        """
        if not path:
            return False
        for i in range(from_index, len(path)):
            r, c = path[i]
            if not self.in_bounds(r, c) or self.matrix[r, c] == CellType.OBSTACLE:
                return False
        return True

    def refresh_path_cells(self, path: list):
        """
        Refreshes PATH cells on the grid matrix while preserving START and GOAL.
        """
        # Clear existing PATH cells
        self.matrix[self.matrix == CellType.PATH] = CellType.EMPTY
        for r, c in path:
            if (r, c) != self.start and (r, c) != self.goal:
                self.matrix[r, c] = CellType.PATH

    def get_neighbors(self, row: int, col: int, allow_diagonal: bool = False):
        """
        Get valid walkable neighbors for node (row, col).
        
        Returns:
            list of tuple: [((neighbor_row, neighbor_col), step_cost), ...]
        """
        # Cardinal directions (Up, Down, Left, Right) with step cost = 1.0
        cardinals = [
            ((-1, 0), 1.0),
            ((1, 0), 1.0),
            ((0, -1), 1.0),
            ((0, 1), 1.0),
        ]
        
        # Diagonal directions (cost = sqrt(2) approx 1.414)
        diagonals = [
            ((-1, -1), 1.4142),
            ((-1, 1), 1.4142),
            ((1, -1), 1.4142),
            ((1, 1), 1.4142),
        ]

        directions = cardinals + (diagonals if allow_diagonal else [])
        neighbors = []

        for (dr, dc), cost in directions:
            nr, nc = row + dr, col + dc
            if self.is_traversable(nr, nc):
                # For diagonal movement, prevent cutting through diagonal walls
                if allow_diagonal and dr != 0 and dc != 0:
                    if not self.is_traversable(row + dr, col) and not self.is_traversable(row, col + dc):
                        continue
                neighbors.append(((nr, nc), cost))

        return neighbors

    def generate_random_obstacles(self, density: float = 0.28):
        """
        Populate the grid with randomly scattered obstacles.
        """
        self.clear_all()
        for r in range(self.rows):
            for c in range(self.cols):
                if (r, c) != self.start and (r, c) != self.goal:
                    if random.random() < density:
                        self.matrix[r, c] = CellType.OBSTACLE

    def generate_recursive_division_maze(self):
        """
        Generates a structured maze with guaranteed corridor connectivity
        using grid-aligned Recursive Division.
        """
        self.clear_all()

        # Add outer boundary walls
        for r in range(self.rows):
            self.matrix[r, 0] = CellType.OBSTACLE
            self.matrix[r, self.cols - 1] = CellType.OBSTACLE
        for c in range(self.cols):
            self.matrix[0, c] = CellType.OBSTACLE
            self.matrix[self.rows - 1, c] = CellType.OBSTACLE

        def add_wall(r1, c1, r2, c2):
            width = c2 - c1
            height = r2 - r1
            if width < 3 or height < 3:
                return

            horizontal = (height > width) if height != width else (random.random() < 0.5)

            if horizontal:
                # Pick a wall row (prefer even rows)
                possible_rows = [r for r in range(r1 + 2, r2 - 1, 2)]
                if not possible_rows:
                    possible_rows = list(range(r1 + 1, r2))
                wall_r = random.choice(possible_rows)

                # Pick a passage column (prefer odd cols)
                possible_passages = [c for c in range(c1, c2 + 1) if c % 2 != 0]
                if not possible_passages:
                    possible_passages = list(range(c1, c2 + 1))
                passage_c = random.choice(possible_passages)

                for c in range(c1, c2 + 1):
                    if c != passage_c and (wall_r, c) != self.start and (wall_r, c) != self.goal:
                        self.matrix[wall_r, c] = CellType.OBSTACLE

                add_wall(r1, c1, wall_r - 1, c2)
                add_wall(wall_r + 1, c1, r2, c2)
            else:
                # Pick a wall col (prefer even cols)
                possible_cols = [c for c in range(c1 + 2, c2 - 1, 2)]
                if not possible_cols:
                    possible_cols = list(range(c1 + 1, c2))
                wall_c = random.choice(possible_cols)

                # Pick a passage row (prefer odd rows)
                possible_passages = [r for r in range(r1, r2 + 1) if r % 2 != 0]
                if not possible_passages:
                    possible_passages = list(range(r1, r2 + 1))
                passage_r = random.choice(possible_passages)

                for r in range(r1, r2 + 1):
                    if r != passage_r and (r, wall_c) != self.start and (r, wall_c) != self.goal:
                        self.matrix[r, wall_c] = CellType.OBSTACLE

                add_wall(r1, c1, r2, wall_c - 1)
                add_wall(r1, wall_c + 1, r2, c2)

        add_wall(1, 1, self.rows - 2, self.cols - 2)

        # Clear immediate vicinity around Start and Goal to ensure initial open freedom
        for pt in [self.start, self.goal]:
            for dr in [-1, 0, 1]:
                for dc in [-1, 0, 1]:
                    nr, nc = pt[0] + dr, pt[1] + dc
                    if 0 < nr < self.rows - 1 and 0 < nc < self.cols - 1:
                        self.matrix[nr, nc] = CellType.EMPTY

        self.matrix[self.start] = CellType.START
        self.matrix[self.goal] = CellType.GOAL
