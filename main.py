#TIMMA VINAY KUMAR

"""
Main Simulator Module (main.py)
================================
This module powers the interactive Pygame GUI window, real-time animation,
user interaction (obstacle painting, moving start/goal), live performance HUD,
and the Physical Robot Traversal Agent with Real-Time Dynamic Obstacle Replanning.

Clean Code Separation:
- Handles Pygame window lifecycle, rendering, event dispatching, and user inputs.
- Delegates map geometry to grid.py.
- Delegates pathfinding and dynamic replanning logic to algorithms.py.
- Delegates comparative graphing to benchmark.py.
"""

import math
import os
import sys
import pygame

from grid import Grid, CellType
from algorithms import search_step_generator, solve_pathfinding, replan_path, SearchResult
from benchmark import run_comparative_benchmark


# ---------------------------------------------------------
# UI Color Palette (Catppuccin Mocha Inspired Theme)
# ---------------------------------------------------------
COLOR_BG = (30, 30, 46)            # Deep dark background
COLOR_PANEL = (24, 24, 37)         # Sidebar panel background
COLOR_PANEL_BORDER = (49, 50, 68)  # Subtle panel boundary
COLOR_TEXT = (205, 214, 244)       # Primary text
COLOR_TEXT_DIM = (166, 173, 200)   # Secondary text
COLOR_ACCENT = (137, 180, 250)     # Focus highlight (Soft Blue)

# Grid Cell States
COLOR_CELL_EMPTY = (40, 42, 54)     # Empty traversable space
COLOR_CELL_OBSTACLE = (17, 17, 27)  # Wall / Barrier
COLOR_CELL_START = (166, 227, 161)  # Robot start node (Neon Green)
COLOR_CELL_GOAL = (243, 139, 168)   # Target destination (Coral Red)
COLOR_CELL_OPEN = (137, 220, 235)   # Frontier / Open Set (Cyan)
COLOR_CELL_CLOSED = (180, 190, 254) # Explored / Closed Set (Periwinkle)
COLOR_CELL_PATH = (249, 226, 175)   # Optimal Path (Luminous Gold)
COLOR_GRID_LINE = (38, 40, 52)      # Grid boundary lines

# Status alert banner colors
COLOR_STATUS_IDLE = (108, 112, 134)
COLOR_STATUS_SEARCHING = (137, 180, 250)
COLOR_STATUS_FOUND = (166, 227, 161)
COLOR_STATUS_NO_PATH = (243, 139, 168)
COLOR_STATUS_REPLAN = (250, 179, 135) # Peach / Amber for replan warnings


class Button:
    """Clickable UI button for the sidebar controls."""
    def __init__(self, rect, text, callback, shortcut=""):
        self.rect = pygame.Rect(rect)
        self.text = text
        self.callback = callback
        self.shortcut = shortcut
        self.is_hovered = False

    def draw(self, surface, font, shortcut_font):
        color = (69, 71, 90) if self.is_hovered else (49, 50, 68)
        border_color = COLOR_ACCENT if self.is_hovered else (88, 91, 112)
        pygame.draw.rect(surface, color, self.rect, border_radius=6)
        pygame.draw.rect(surface, border_color, self.rect, width=1, border_radius=6)

        txt_surf = font.render(self.text, True, COLOR_TEXT)
        txt_rect = txt_surf.get_rect(center=(self.rect.centerx, self.rect.centery - (4 if self.shortcut else 0)))
        surface.blit(txt_surf, txt_rect)

        if self.shortcut:
            sc_surf = shortcut_font.render(self.shortcut, True, COLOR_TEXT_DIM)
            sc_rect = sc_surf.get_rect(center=(self.rect.centerx, self.rect.bottom - 9))
            surface.blit(sc_surf, sc_rect)

    def handle_event(self, event):
        if event.type == pygame.MOUSEMOTION:
            self.is_hovered = self.rect.collidepoint(event.pos)
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self.rect.collidepoint(event.pos):
                self.callback()
                return True
        return False


class RobotAgent:
    """
    Physical Autonomous Mobile Robot (AMR) Entity.
    
    Features:
      - Continuous pixel coordinates (x, y) with smooth waypoint interpolation.
      - Heading angle tracking with directional visual rotation.
      - Forward LiDAR perception scan arc.
      - Traveled wheel track history trail.
      - Real-time collision monitoring & dynamic detour replanning.
    """
    def __init__(self, grid_origin, cell_size):
        self.grid_origin = grid_origin
        self.cell_size = cell_size
        self.active = False
        self.path = []
        self.target_idx = 0
        self.x = 0.0
        self.y = 0.0
        self.heading = 0.0  # In degrees
        self.speed = 2.8    # Pixels per frame
        self.state = "IDLE" # IDLE, DRIVING, PAUSED, HAZARD_DETECTED, REPLANNING, GOAL_REACHED, BLOCKED
        self.replan_count = 0
        self.hazard_timer = 0
        self.scan_angle = 0.0
        self.trail = []
        self.current_cell = (0, 0)

    def spawn(self, path: list):
        """Initializes the robot at the start of the calculated trajectory."""
        if not path:
            return False
        self.path = list(path)
        self.target_idx = 1 if len(path) > 1 else 0
        gx, gy = self.grid_origin
        r0, c0 = self.path[0]
        self.x = gx + c0 * self.cell_size + self.cell_size / 2.0
        self.y = gy + r0 * self.cell_size + self.cell_size / 2.0
        self.current_cell = (r0, c0)
        self.trail = [(self.x, self.y)]
        self.active = True
        self.state = "DRIVING"
        self.hazard_timer = 0
        self.replan_count = 0
        if len(self.path) > 1:
            r1, c1 = self.path[1]
            tx = gx + c1 * self.cell_size + self.cell_size / 2.0
            ty = gy + r1 * self.cell_size + self.cell_size / 2.0
            self.heading = math.degrees(math.atan2(ty - self.y, tx - self.x))
        return True

    def reset(self):
        """Halts and removes the robot from the active map."""
        self.active = False
        self.path = []
        self.target_idx = 0
        self.state = "IDLE"
        self.trail = []
        self.replan_count = 0
        self.hazard_timer = 0

    def update(self, grid: Grid, algorithm_name: str, allow_diagonal: bool):
        """Advances robot kinematics, inspects forward clearance, and triggers dynamic replans."""
        if not self.active or self.state not in ("DRIVING", "HAZARD_DETECTED"):
            return None

        gx, gy = self.grid_origin
        self.scan_angle = (self.scan_angle + 6.0) % 360

        # Real-time collision monitoring: check if path ahead has been obstructed
        if not grid.is_path_clear(self.path, self.target_idx):
            self.state = "HAZARD_DETECTED"
            self.hazard_timer = 40  # Flash warning radar

            # Dynamic Detour Replanning from current cell to Goal
            replan_res = replan_path(
                grid,
                current_node=self.current_cell,
                goal_node=grid.goal,
                algorithm_name=algorithm_name,
                allow_diagonal=allow_diagonal
            )

            if replan_res.found and len(replan_res.path) >= 1:
                self.replan_count += 1
                self.path = replan_res.path
                self.target_idx = 1 if len(self.path) > 1 else 0
                grid.refresh_path_cells(self.path)
                self.state = "DRIVING"
                return ("replanned", replan_res)
            else:
                self.state = "BLOCKED"
                return ("blocked", None)

        if self.hazard_timer > 0:
            self.hazard_timer -= 1

        # Move smoothly towards current waypoint
        if self.target_idx < len(self.path):
            tr, tc = self.path[self.target_idx]
            tx = gx + tc * self.cell_size + self.cell_size / 2.0
            ty = gy + tr * self.cell_size + self.cell_size / 2.0

            dx = tx - self.x
            dy = ty - self.y
            dist = math.hypot(dx, dy)

            if dist > 0.1:
                target_heading = math.degrees(math.atan2(dy, dx))
                diff = (target_heading - self.heading + 180) % 360 - 180
                self.heading = (self.heading + diff * 0.3) % 360

            if dist <= self.speed:
                self.x = tx
                self.y = ty
                self.current_cell = (tr, tc)
                self.trail.append((self.x, self.y))
                self.target_idx += 1
                if self.target_idx >= len(self.path):
                    self.state = "GOAL_REACHED"
                    return ("goal_reached", None)
            else:
                self.x += (dx / dist) * self.speed
                self.y += (dy / dist) * self.speed
                c = int((self.x - gx) // self.cell_size)
                r = int((self.y - gy) // self.cell_size)
                if grid.in_bounds(r, c):
                    self.current_cell = (r, c)
                if len(self.trail) == 0 or math.hypot(self.x - self.trail[-1][0], self.y - self.trail[-1][1]) > 5:
                    self.trail.append((self.x, self.y))

        return None

    def draw(self, surface: pygame.Surface):
        """Renders the robot chassis, orientation arrow, treads, LiDAR beam, and wheel tracks."""
        if not self.active:
            return

        # 1. Draw traveled wheel trail
        if len(self.trail) > 1:
            pygame.draw.lines(surface, (100, 200, 255), False, self.trail, 2)

        rx, ry = int(self.x), int(self.y)
        rad = int(self.cell_size * 0.44)

        # 2. LiDAR Scanning Beam / Perception Arc
        if self.state == "DRIVING":
            scan_surf = pygame.Surface((rad * 6, rad * 6), pygame.SRCALPHA)
            scan_center = (rad * 3, rad * 3)
            cone_angle = 60 # degrees
            for a in range(int(self.heading - cone_angle // 2), int(self.heading + cone_angle // 2), 4):
                rad_a = math.radians(a)
                ex = scan_center[0] + math.cos(rad_a) * (rad * 2.6)
                ey = scan_center[1] + math.sin(rad_a) * (rad * 2.6)
                pygame.draw.line(scan_surf, (137, 220, 235, 35), scan_center, (ex, ey), 2)
            surface.blit(scan_surf, (rx - rad * 3, ry - rad * 3))

        # 3. Hazard Alert Radar Ring
        if self.hazard_timer > 0:
            pulse_rad = rad + int((40 - self.hazard_timer) * 0.6)
            pygame.draw.circle(surface, (243, 139, 168), (rx, ry), pulse_rad, 2)
            pygame.draw.circle(surface, (250, 179, 135), (rx, ry), pulse_rad + 4, 1)

        # 4. Robot Side Treads / Wheels
        heading_rad = math.radians(self.heading)
        perp_rad = heading_rad + math.pi / 2
        wheel_offset = rad * 0.82
        wheel_len = rad * 0.95
        wheel_w = max(2, rad // 4)

        for side in (-1, 1):
            wx = rx + math.cos(perp_rad) * (wheel_offset * side)
            wy = ry + math.sin(perp_rad) * (wheel_offset * side)
            w_start = (wx - math.cos(heading_rad) * (wheel_len / 2), wy - math.sin(heading_rad) * (wheel_len / 2))
            w_end = (wx + math.cos(heading_rad) * (wheel_len / 2), wy + math.sin(heading_rad) * (wheel_len / 2))
            pygame.draw.line(surface, (17, 17, 27), w_start, w_end, wheel_w)

        # 5. Circular Robot Chassis Base
        chassis_color = (250, 179, 135) if self.hazard_timer > 0 else (137, 180, 250)
        pygame.draw.circle(surface, (24, 24, 37), (rx, ry), rad)
        pygame.draw.circle(surface, chassis_color, (rx, ry), rad, 2)
        pygame.draw.circle(surface, (166, 227, 161) if self.state == "GOAL_REACHED" else (137, 220, 235), (rx, ry), rad // 2)

        # 6. Directional Front Heading Arrow / Turret
        front_tip = (rx + math.cos(heading_rad) * (rad * 0.9), ry + math.sin(heading_rad) * (rad * 0.9))
        left_corner = (rx + math.cos(heading_rad + 2.5) * (rad * 0.5), ry + math.sin(heading_rad + 2.5) * (rad * 0.5))
        right_corner = (rx + math.cos(heading_rad - 2.5) * (rad * 0.5), ry + math.sin(heading_rad - 2.5) * (rad * 0.5))
        pygame.draw.polygon(surface, (249, 226, 175), [front_tip, left_corner, right_corner])


class SimulatorApp:
    """
    Main Application controlling the pathfinding simulator.
    """
    def __init__(self):
        pygame.init()
        pygame.display.set_caption("Autonomous Mobile Robot Pathfinding Simulator & Dynamic Replanner")
        
        # Grid parameters
        self.grid_rows = 30
        self.grid_cols = 40
        self.cell_size = 20
        self.grid_origin = (20, 20)  # Top-left margin for the grid
        
        self.grid_width = self.grid_cols * self.cell_size
        self.grid_height = self.grid_rows * self.cell_size

        # Window geometry: Grid width + Margin + Sidebar
        self.sidebar_width = 390
        self.window_width = self.grid_origin[0] + self.grid_width + 20 + self.sidebar_width
        self.window_height = max(self.grid_height + 40, 720)
        
        self.screen = pygame.display.set_mode((self.window_width, self.window_height))
        self.clock = pygame.time.Clock()

        # Fonts
        self.font_title = pygame.font.SysFont("Segoe UI", 20, bold=True)
        self.font_header = pygame.font.SysFont("Segoe UI", 15, bold=True)
        self.font_body = pygame.font.SysFont("Segoe UI", 13)
        self.font_small = pygame.font.SysFont("Segoe UI", 11)
        self.font_badge = pygame.font.SysFont("Segoe UI", 13, bold=True)

        # Environment & State
        self.grid = Grid(self.grid_rows, self.grid_cols)
        self.selected_algo = "A* (Manhattan)"  # Default algorithm
        self.allow_diagonal = False
        self.speed = 10  # Steps to advance per frame (1, 5, 10, 25, 100)
        
        # Search execution state
        self.search_generator = None
        self.is_searching = False
        self.is_finished = False
        self.status_message = "READY: Click/Drag to draw obstacles, SPACE to run"
        self.status_color = COLOR_STATUS_IDLE
        
        # Metrics
        self.latest_result = None
        self.runtime_explored = 0
        self.runtime_cost = 0.0

        # Physical Robot Agent
        self.robot = RobotAgent(self.grid_origin, self.cell_size)

        # Interaction drag state
        self.dragging_node = None  # 'start', 'goal', or None
        self.drawing_mode = None   # 'draw', 'erase', or None
        self.benchmark_notice = ""
        self.benchmark_notice_timer = 0

        self.buttons: list[Button] = []
        self._init_ui_buttons()

    def _init_ui_buttons(self):
        """Constructs interactive sidebar buttons with keyboard shortcuts."""
        bx = self.grid_origin[0] + self.grid_width + 20
        bw = (self.sidebar_width - 30) // 2
        bh = 36
        y = 390

        # Row 1: Start Search | Drive Robot Agent
        self.buttons.append(Button((bx, y, bw, bh), "Start Search", self.start_or_pause_search, "[SPACE]"))
        self.buttons.append(Button((bx + bw + 10, y, bw, bh), "Drive Robot", self.toggle_robot_drive, "[T]"))

        # Row 2: Reset Search | Clear All
        y += bh + 8
        self.buttons.append(Button((bx, y, bw, bh), "Reset Search", self.reset_search, "[R]"))
        self.buttons.append(Button((bx + bw + 10, y, bw, bh), "Clear All", self.clear_all, "[C]"))

        # Row 3: Maze Generator | Random Obstacles
        y += bh + 8
        self.buttons.append(Button((bx, y, bw, bh), "Corridor Maze", self.generate_maze, "[M]"))
        self.buttons.append(Button((bx + bw + 10, y, bw, bh), "Scatter Walls", self.generate_random_walls, "[D]"))

        # Row 4: Benchmark & Matplotlib Plot
        y += bh + 8
        self.buttons.append(Button((bx, y, self.sidebar_width - 20, 32), "Comparative Benchmark & Matplotlib Plot", self.trigger_benchmark, "[B]"))

        # Row 5: Algorithm Selectors
        y += 40
        abw = (self.sidebar_width - 30) // 3
        self.buttons.append(Button((bx, y, abw - 2, 32), "Dijkstra", lambda: self.set_algorithm("Dijkstra"), "[1]"))
        self.buttons.append(Button((bx + abw + 2, y, abw - 2, 32), "A* Manh.", lambda: self.set_algorithm("A* (Manhattan)"), "[2]"))
        self.buttons.append(Button((bx + 2 * abw + 4, y, abw - 2, 32), "A* Eucl.", lambda: self.set_algorithm("A* (Euclidean)"), "[3]"))

        # Row 6: Diagonal Toggle | Speed Selector
        y += 38
        self.buttons.append(Button((bx, y, bw, 32), "Toggle Diagonal", self.toggle_diagonal, "[4]"))
        self.speed_btn = Button((bx + bw + 10, y, bw, 32), f"Speed: {self.speed}x", self.cycle_speed, "[UP / DN]")
        self.buttons.append(self.speed_btn)

    def set_algorithm(self, name: str):
        self.selected_algo = name
        self.reset_search()
        self.status_message = f"Selected {name}. Press SPACE to execute."
        self.status_color = COLOR_STATUS_IDLE

    def toggle_diagonal(self):
        self.allow_diagonal = not self.allow_diagonal
        self.reset_search()
        mode_str = "8-Connected (Diagonal)" if self.allow_diagonal else "4-Connected (Grid)"
        self.status_message = f"Movement mode: {mode_str}"

    def _sync_speed_ui(self):
        """Synchronizes speed across UI labels and physical robot velocity."""
        speeds = [1, 3, 10, 30, 100]
        label_speed = f"{self.speed}x" + (" (Max)" if self.speed == 100 else "")
        if hasattr(self, 'speed_btn'):
            self.speed_btn.text = f"Speed: {label_speed}"
        # Adjust robot velocity proportionally: 1x -> 1.5 px/f, 3x -> 2.5, 10x -> 4.5, 30x -> 8.0, 100x -> 16.0
        speed_vel_map = {1: 1.5, 3: 2.5, 10: 4.5, 30: 8.0, 100: 16.0}
        self.robot.speed = speed_vel_map.get(self.speed, 4.5)

    def increase_speed(self):
        """Accelerate simulation and robot driving speed (triggered by UP arrow)."""
        speeds = [1, 3, 10, 30, 100]
        idx = speeds.index(self.speed) if self.speed in speeds else 2
        if idx < len(speeds) - 1:
            self.speed = speeds[idx + 1]
            self._sync_speed_ui()
            self.status_message = f"Accelerated speed to {self.speed}x"

    def decrease_speed(self):
        """Decelerate simulation and robot driving speed (triggered by DOWN arrow)."""
        speeds = [1, 3, 10, 30, 100]
        idx = speeds.index(self.speed) if self.speed in speeds else 2
        if idx > 0:
            self.speed = speeds[idx - 1]
            self._sync_speed_ui()
            self.status_message = f"Slowed speed to {self.speed}x"

    def cycle_speed(self):
        """Cycles through speed presets: 1x -> 3x -> 10x -> 30x -> 100x."""
        speeds = [1, 3, 10, 30, 100]
        idx = speeds.index(self.speed) if self.speed in speeds else 2
        self.speed = speeds[(idx + 1) % len(speeds)]
        self._sync_speed_ui()
        self.status_message = f"Simulation Speed: {self.speed}x"

    def generate_maze(self):
        self.reset_search()
        self.grid.generate_recursive_division_maze()
        self.status_message = "Generated Recursive Division Corridor Maze"
        self.status_color = COLOR_STATUS_IDLE

    def generate_random_walls(self):
        self.reset_search()
        self.grid.generate_random_obstacles(density=0.28)
        self.status_message = "Scattered random obstacle clusters"
        self.status_color = COLOR_STATUS_IDLE

    def clear_all(self):
        self.search_generator = None
        self.is_searching = False
        self.is_finished = False
        self.robot.reset()
        self.grid.clear_all()
        self.latest_result = None
        self.runtime_explored = 0
        self.runtime_cost = 0.0
        self.status_message = "Grid cleared. Draw barriers or press SPACE to run."
        self.status_color = COLOR_STATUS_IDLE

    def reset_search(self):
        self.search_generator = None
        self.is_searching = False
        self.is_finished = False
        self.robot.reset()
        self.grid.clear_search()
        self.latest_result = None
        self.runtime_explored = 0
        self.runtime_cost = 0.0
        self.status_message = "Search reset. Press SPACE to start."
        self.status_color = COLOR_STATUS_IDLE

    def start_or_pause_search(self):
        if self.robot.active:
            if self.robot.state == "DRIVING":
                self.robot.state = "PAUSED"
                self.status_message = "ROBOT PAUSED. Press T or SPACE to resume."
                self.status_color = COLOR_STATUS_IDLE
            elif self.robot.state == "PAUSED":
                self.robot.state = "DRIVING"
                self.status_message = "ROBOT RESUMED: Traversing path..."
                self.status_color = COLOR_STATUS_SEARCHING
            return

        if self.is_searching:
            self.is_searching = False
            self.status_message = "SEARCH PAUSED. Press SPACE to resume."
            self.status_color = COLOR_STATUS_IDLE
            return

        if self.is_finished:
            self.reset_search()

        if self.search_generator is None:
            self.grid.clear_search()
            self.runtime_explored = 0
            self.runtime_cost = 0.0
            self.search_generator = search_step_generator(
                self.grid,
                algorithm_name=self.selected_algo,
                allow_diagonal=self.allow_diagonal
            )

        self.is_searching = True
        self.status_message = f"SEARCHING with {self.selected_algo}..."
        self.status_color = COLOR_STATUS_SEARCHING

    def toggle_robot_drive(self):
        """Spawns or pauses the physical robot agent on the computed trajectory."""
        if self.robot.active:
            if self.robot.state == "DRIVING":
                self.robot.state = "PAUSED"
                self.status_message = "ROBOT PAUSED. Press [T] to resume drive."
                self.status_color = COLOR_STATUS_IDLE
            elif self.robot.state == "PAUSED":
                self.robot.state = "DRIVING"
                self.status_message = "ROBOT DRIVING: Traversing waypoints..."
                self.status_color = COLOR_STATUS_SEARCHING
            elif self.robot.state in ("GOAL_REACHED", "BLOCKED"):
                self.robot.reset()
                self.toggle_robot_drive()
            return

        # Ensure path is available
        if not self.latest_result or not self.latest_result.found or not self.latest_result.path:
            self.grid.clear_search()
            res = solve_pathfinding(self.grid, self.selected_algo, self.allow_diagonal)
            self.latest_result = res
            if not res.found:
                self.status_message = "Cannot drive: Destination is blocked!"
                self.status_color = COLOR_STATUS_NO_PATH
                return
            self.grid.refresh_path_cells(res.path)
            self.is_finished = True

        success = self.robot.spawn(self.latest_result.path)
        if success:
            self.status_message = "ROBOT DRIVING: Real-time dynamic replanner ACTIVE!"
            self.status_color = COLOR_STATUS_FOUND

    def trigger_benchmark(self):
        self.reset_search()
        self.status_message = "Running comparative benchmark on current map..."
        self.status_color = COLOR_STATUS_SEARCHING
        self.draw()
        pygame.display.flip()

        chart_path = os.path.join(os.path.dirname(__file__), "benchmark_results.png")
        run_comparative_benchmark(self.grid, allow_diagonal=self.allow_diagonal, save_path=chart_path)

        self.benchmark_notice = "Benchmark saved to benchmark_results.png!"
        self.benchmark_notice_timer = 240
        self.status_message = "Benchmark Complete! Chart saved."
        self.status_color = COLOR_STATUS_FOUND

    def handle_mouse_interaction(self, event):
        """Translates screen pixel coordinates to grid cells and handles painting/dragging."""
        if event.type not in (pygame.MOUSEBUTTONDOWN, pygame.MOUSEBUTTONUP, pygame.MOUSEMOTION):
            return

        mx, my = event.pos
        gx, gy = self.grid_origin

        if not (gx <= mx < gx + self.grid_width and gy <= my < gy + self.grid_height):
            if event.type == pygame.MOUSEBUTTONUP:
                self.dragging_node = None
                self.drawing_mode = None
            return

        col = (mx - gx) // self.cell_size
        row = (my - gy) // self.cell_size

        if not self.grid.in_bounds(row, col):
            return

        if event.type == pygame.MOUSEBUTTONDOWN:
            if self.is_searching:
                return

            if (row, col) == self.grid.start and not self.robot.active:
                self.dragging_node = 'start'
            elif (row, col) == self.grid.goal:
                self.dragging_node = 'goal'
            elif event.button == 1:  # Left click: Draw obstacle
                self.drawing_mode = 'draw'
                self.grid.set_obstacle(row, col, True)
                if self.is_finished and not self.robot.active:
                    self.reset_search()
            elif event.button == 3:  # Right click: Erase obstacle
                self.drawing_mode = 'erase'
                self.grid.set_obstacle(row, col, False)
                if self.is_finished and not self.robot.active:
                    self.reset_search()

        elif event.type == pygame.MOUSEBUTTONUP:
            self.dragging_node = None
            self.drawing_mode = None

        elif event.type == pygame.MOUSEMOTION:
            if self.dragging_node == 'start' and not self.robot.active:
                self.grid.set_start(row, col)
                if self.is_finished:
                    self.reset_search()
            elif self.dragging_node == 'goal':
                self.grid.set_goal(row, col)
                if self.is_finished and not self.robot.active:
                    self.reset_search()
            elif self.drawing_mode == 'draw':
                self.grid.set_obstacle(row, col, True)
            elif self.drawing_mode == 'erase':
                self.grid.set_obstacle(row, col, False)

    def update_simulation(self):
        """Advances both the search generator and the physical robot agent."""
        if self.robot.active:
            robot_event = self.robot.update(self.grid, self.selected_algo, self.allow_diagonal)
            if robot_event:
                ev_type, payload = robot_event
                if ev_type == "replanned":
                    self.status_message = f"HAZARD DETECTED! Replan #{self.robot.replan_count} successful!"
                    self.status_color = COLOR_STATUS_REPLAN
                    self.latest_result = payload
                elif ev_type == "blocked":
                    self.status_message = "COLLISION HAZARD: Target blocked with no detour!"
                    self.status_color = COLOR_STATUS_NO_PATH
                elif ev_type == "goal_reached":
                    self.status_message = f"MISSION COMPLETE! Reached goal with {self.robot.replan_count} replans."
                    self.status_color = COLOR_STATUS_FOUND
            return

        if not self.is_searching or self.search_generator is None:
            return

        steps_this_frame = self.speed
        while steps_this_frame > 0:
            try:
                event = next(self.search_generator)
                ev_type = event['type']

                if ev_type == 'frontier':
                    r, c = event['node']
                    if self.grid.matrix[r, c] != CellType.START and self.grid.matrix[r, c] != CellType.GOAL:
                        self.grid.matrix[r, c] = CellType.OPEN_SET

                elif ev_type == 'visit':
                    r, c = event['node']
                    if self.grid.matrix[r, c] != CellType.START and self.grid.matrix[r, c] != CellType.GOAL:
                        self.grid.matrix[r, c] = CellType.CLOSED_SET
                    self.runtime_explored += 1

                elif ev_type == 'path_step':
                    r, c = event['node']
                    if self.grid.matrix[r, c] != CellType.START and self.grid.matrix[r, c] != CellType.GOAL:
                        self.grid.matrix[r, c] = CellType.PATH

                elif ev_type == 'done':
                    self.latest_result = event['result']
                    self.is_searching = False
                    self.is_finished = True
                    self.search_generator = None

                    if self.latest_result.found:
                        self.status_message = f"OPTIMAL PATH FOUND! Cost: {self.latest_result.path_cost}"
                        self.status_color = COLOR_STATUS_FOUND
                    else:
                        self.status_message = "NO PATH FOUND: Destination is completely blocked!"
                        self.status_color = COLOR_STATUS_NO_PATH
                    break

                steps_this_frame -= 1

            except StopIteration:
                self.is_searching = False
                self.is_finished = True
                self.search_generator = None
                break

    def draw_grid(self):
        """Renders the 2D grid matrix with distinct cell colors."""
        gx, gy = self.grid_origin

        color_map = {
            CellType.EMPTY: COLOR_CELL_EMPTY,
            CellType.OBSTACLE: COLOR_CELL_OBSTACLE,
            CellType.START: COLOR_CELL_START,
            CellType.GOAL: COLOR_CELL_GOAL,
            CellType.OPEN_SET: COLOR_CELL_OPEN,
            CellType.CLOSED_SET: COLOR_CELL_CLOSED,
            CellType.PATH: COLOR_CELL_PATH,
        }

        for r in range(self.grid_rows):
            for c in range(self.grid_cols):
                state = self.grid.matrix[r, c]
                rect = pygame.Rect(gx + c * self.cell_size, gy + r * self.cell_size, self.cell_size, self.cell_size)
                pygame.draw.rect(self.screen, color_map[state], rect)

                if state == CellType.START:
                    center = rect.center
                    pygame.draw.circle(self.screen, (20, 60, 20), center, self.cell_size // 3)
                elif state == CellType.GOAL:
                    center = rect.center
                    pygame.draw.circle(self.screen, (80, 20, 20), center, self.cell_size // 3)

                pygame.draw.rect(self.screen, COLOR_GRID_LINE, rect, 1)

        # Outer grid frame
        frame_rect = pygame.Rect(gx, gy, self.grid_width, self.grid_height)
        pygame.draw.rect(self.screen, COLOR_PANEL_BORDER, frame_rect, 2)

        # Draw physical robot agent on top of grid
        self.robot.draw(self.screen)

    def draw_sidebar(self):
        """Renders the metrics dashboard, legends, and button controls."""
        px = self.grid_origin[0] + self.grid_width + 20
        py = self.grid_origin[1]
        pw = self.sidebar_width
        ph = self.grid_height

        panel_rect = pygame.Rect(px, py, pw, ph)
        pygame.draw.rect(self.screen, COLOR_PANEL, panel_rect, border_radius=10)
        pygame.draw.rect(self.screen, COLOR_PANEL_BORDER, panel_rect, width=1, border_radius=10)

        # Title
        title_surf = self.font_title.render("Robot Navigation Lab", True, COLOR_ACCENT)
        self.screen.blit(title_surf, (px + 15, py + 12))
        sub_surf = self.font_small.render("Real-Time Autonomous Pathfinding & Dynamic Replanning", True, COLOR_TEXT_DIM)
        self.screen.blit(sub_surf, (px + 15, py + 36))

        pygame.draw.line(self.screen, COLOR_PANEL_BORDER, (px + 15, py + 54), (px + pw - 15, py + 54), 1)

        # ----------------- Status Banner -----------------
        status_box = pygame.Rect(px + 15, py + 62, pw - 30, 36)
        pygame.draw.rect(self.screen, (30, 30, 46), status_box, border_radius=6)
        pygame.draw.rect(self.screen, self.status_color, status_box, width=2, border_radius=6)
        
        status_surf = self.font_badge.render(self.status_message[:44], True, self.status_color)
        status_rect = status_surf.get_rect(center=status_box.center)
        self.screen.blit(status_surf, status_rect)

        # ----------------- Real-time Metrics Card -----------------
        card_y = py + 106
        card_rect = pygame.Rect(px + 15, card_y, pw - 30, 166)
        pygame.draw.rect(self.screen, (20, 20, 32), card_rect, border_radius=8)
        pygame.draw.rect(self.screen, COLOR_PANEL_BORDER, card_rect, width=1, border_radius=8)

        card_title = self.font_header.render("Performance Telemetry", True, COLOR_TEXT)
        self.screen.blit(card_title, (px + 25, card_y + 8))

        # Metric values
        total_traversable = self.grid.get_traversable_cells_count()
        explored = self.latest_result.explored_count if self.latest_result else self.runtime_explored
        ratio = (explored / max(1, total_traversable)) * 100.0
        cost = self.latest_result.path_cost if self.latest_result else 0.0
        runtime = f"{self.latest_result.elapsed_ms:.2f} ms" if self.latest_result else ("Computing..." if self.is_searching else "0.00 ms")

        robot_status_txt = f"{self.robot.state}" if self.robot.active else "Parked at Start"
        if self.robot.replan_count > 0:
            robot_status_txt += f" (Detours: {self.robot.replan_count})"

        metrics_list = [
            ("Algorithm:", self.selected_algo),
            ("Robot Agent:", robot_status_txt),
            ("Movement:", "8-Way Diagonal" if self.allow_diagonal else "4-Way Grid"),
            ("Computation Time:", runtime),
            ("Explored Footprint:", f"{explored} cells ({ratio:.1f}% space)"),
            ("Trajectory Cost:", f"{cost:.2f} units" if (self.latest_result and self.latest_result.found) else ("Blocked" if (self.latest_result and not self.latest_result.found) else "--")),
        ]

        my = card_y + 32
        for label, val in metrics_list:
            lbl_surf = self.font_body.render(label, True, COLOR_TEXT_DIM)
            val_col = COLOR_STATUS_REPLAN if "Detours" in val else (COLOR_ACCENT if label in ("Algorithm:", "Robot Agent:") else COLOR_TEXT)
            val_surf = self.font_body.render(val, True, val_col)
            self.screen.blit(lbl_surf, (px + 25, my))
            self.screen.blit(val_surf, (px + 165, my))
            my += 21

        # ----------------- Visual Legend -----------------
        legend_y = py + 280
        legend_items = [
            ("Start", COLOR_CELL_START),
            ("Goal", COLOR_CELL_GOAL),
            ("Wall", COLOR_CELL_OBSTACLE),
            ("Frontier", COLOR_CELL_OPEN),
            ("Visited", COLOR_CELL_CLOSED),
            ("Path", COLOR_CELL_PATH),
        ]
        
        lx = px + 18
        for name, col in legend_items:
            pygame.draw.rect(self.screen, col, (lx, legend_y + 3, 12, 12), border_radius=2)
            pygame.draw.rect(self.screen, (200, 200, 200), (lx, legend_y + 3, 12, 12), width=1, border_radius=2)
            txt = self.font_small.render(name, True, COLOR_TEXT_DIM)
            self.screen.blit(txt, (lx + 16, legend_y + 2))
            lx += 58

        pygame.draw.line(self.screen, COLOR_PANEL_BORDER, (px + 15, py + 302), (px + pw - 15, py + 302), 1)

        # ----------------- Controls Guide -----------------
        guide_y = py + 308
        guide_text = [
            "Mouse: Left=Draw Wall | Right=Erase | Drag Start/Goal",
            "Robot Demo: Press [T] to Drive! Draw walls live to trigger Replanning",
            "Shortcuts: [SPACE] Run/Pause | [R] Reset | [C] Clear | [B] Benchmark",
            "Maps: [M] Corridor Maze | [D] Random Clusters | [4] Diagonal",
        ]
        for gline in guide_text:
            gtxt = self.font_small.render(gline, True, COLOR_TEXT_DIM)
            self.screen.blit(gtxt, (px + 15, guide_y))
            guide_y += 18

        pygame.draw.line(self.screen, COLOR_PANEL_BORDER, (px + 15, py + 382), (px + pw - 15, py + 382), 1)

        # ----------------- Render Buttons -----------------
        for btn in self.buttons:
            btn.draw(self.screen, self.font_body, self.font_small)

        if self.benchmark_notice_timer > 0:
            self.benchmark_notice_timer -= 1
            notice_rect = pygame.Rect(px + 15, py + ph - 34, pw - 30, 26)
            pygame.draw.rect(self.screen, (40, 70, 50), notice_rect, border_radius=4)
            notice_surf = self.font_small.render(self.benchmark_notice, True, (180, 255, 180))
            notice_txt_rect = notice_surf.get_rect(center=notice_rect.center)
            self.screen.blit(notice_surf, notice_txt_rect)

    def draw(self):
        """Main redraw cycle."""
        self.screen.fill(COLOR_BG)
        self.draw_grid()
        self.draw_sidebar()

    def run(self):
        """Main application loop."""
        running = True
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False

                button_handled = False
                for btn in self.buttons:
                    if btn.handle_event(event):
                        button_handled = True
                        break

                if button_handled:
                    continue

                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_SPACE:
                        self.start_or_pause_search()
                    elif event.key == pygame.K_t:
                        self.toggle_robot_drive()
                    elif event.key == pygame.K_r:
                        self.reset_search()
                    elif event.key == pygame.K_c:
                        self.clear_all()
                    elif event.key == pygame.K_m:
                        self.generate_maze()
                    elif event.key == pygame.K_d:
                        self.generate_random_walls()
                    elif event.key == pygame.K_b:
                        self.trigger_benchmark()
                    elif event.key == pygame.K_1:
                        self.set_algorithm("Dijkstra")
                    elif event.key == pygame.K_2:
                        self.set_algorithm("A* (Manhattan)")
                    elif event.key == pygame.K_3:
                        self.set_algorithm("A* (Euclidean)")
                    elif event.key == pygame.K_4:
                        self.toggle_diagonal()
                    elif event.key == pygame.K_UP:
                        self.increase_speed()
                    elif event.key == pygame.K_DOWN:
                        self.decrease_speed()

                elif event.type in (pygame.MOUSEBUTTONDOWN, pygame.MOUSEBUTTONUP, pygame.MOUSEMOTION):
                    self.handle_mouse_interaction(event)

            self.update_simulation()
            self.draw()
            pygame.display.flip()
            self.clock.tick(60)

        pygame.quit()
        sys.exit(0)


if __name__ == "__main__":
    app = SimulatorApp()
    app.run()
