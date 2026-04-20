"""
LavaWorld grid environment with multiple rooms connected by doors.

Each state is a tuple (room_id, x, y).
The environment supports exact planning via transition_model().
"""

from __future__ import annotations

import random
from enum import IntEnum
from typing import Any

import numpy as np


class Action(IntEnum):
    UP = 0
    DOWN = 1
    LEFT = 2
    RIGHT = 3


DELTAS = {
    Action.UP: (0, -1),
    Action.DOWN: (0, 1),
    Action.LEFT: (-1, 0),
    Action.RIGHT: (1, 0),
}


class CellType(IntEnum):
    FLOOR = 0
    WALL = 1
    LAVA = 2
    DOOR = 3


AGENT_CELL = 4


def _build_two_room_map(room_size: int) -> dict:
    """Build a two-room LavaWorld.

    Each room is room_size x room_size (including walls on all sides).
    The inner walkable area is (room_size-2) x (room_size-2).
    Rooms are connected by a door in the middle of the shared wall.
    There's a strip of lava adjacent to the door in each room.
    """
    h = room_size
    w = room_size

    rooms = {}
    for rid in range(2):
        grid = np.zeros((w, h), dtype=np.int32)
        # Walls on border
        grid[0, :] = CellType.WALL
        grid[w - 1, :] = CellType.WALL
        grid[:, 0] = CellType.WALL
        grid[:, h - 1] = CellType.WALL
        rooms[rid] = grid

    # Door position: middle of the right wall for room 0, left wall for room 1
    door_y = h // 2

    # Room 0: door on right wall
    rooms[0][w - 1, door_y] = CellType.DOOR
    # Lava flanking the door approach in room 0
    if door_y - 1 >= 1:
        rooms[0][w - 2, door_y - 1] = CellType.LAVA
    if door_y + 1 < h - 1:
        rooms[0][w - 2, door_y + 1] = CellType.LAVA

    # Room 1: door on left wall
    rooms[1][0, door_y] = CellType.DOOR
    # Lava flanking the door approach in room 1
    if door_y - 1 >= 1:
        rooms[1][1, door_y - 1] = CellType.LAVA
    if door_y + 1 < h - 1:
        rooms[1][1, door_y + 1] = CellType.LAVA

    # Door connections: stepping into the door teleports to safe floor in other room
    # Room 0 right door -> Room 1, position (1, door_y) (floor next to left wall)
    # Room 1 left door -> Room 0, position (w-2, door_y) (floor next to right wall)
    door_connections = {
        (0, w - 1, door_y): (1, 1, door_y),
        (1, 0, door_y): (0, w - 2, door_y),
    }

    return {
        "rooms": rooms,
        "door_connections": door_connections,
        "door_y": door_y,
        "room_size": room_size,
    }


class LavaWorldEnv:
    def __init__(self, room_size: int = 7, gamma: float = 0.99,
                 max_steps: int = 100):
        self.room_size = room_size
        self.gamma = gamma
        self.max_steps = max_steps
        self.n_actions = 4

        map_data = _build_two_room_map(room_size)
        self.rooms = map_data["rooms"]
        self.door_connections = map_data["door_connections"]
        self.door_y = map_data["door_y"]
        self.n_rooms = len(self.rooms)

        # Enumerate all walkable states
        self._states = []
        for rid in range(self.n_rooms):
            grid = self.rooms[rid]
            w, h = grid.shape
            for x in range(w):
                for y in range(h):
                    if grid[x, y] == CellType.FLOOR:
                        self._states.append((rid, x, y))
        self._states.sort()

        self._state_to_idx = {s: i for i, s in enumerate(self._states)}
        self._idx_to_state = {i: s for i, s in enumerate(self._states)}
        self.n_states = len(self._states)

        # Current state for step-based interaction
        self._current_state = None
        self._done = False
        self._step_count = 0
        self._rng = random.Random()

    def enumerate_states(self) -> list[tuple[int, int, int]]:
        return list(self._states)

    def state_to_index(self, state: tuple[int, int, int]) -> int:
        return self._state_to_idx[state]

    def index_to_state(self, idx: int) -> tuple[int, int, int]:
        return self._idx_to_state[idx]

    def _get_obs(self, full_obs: bool = False) -> np.ndarray:
        """Return observation: grid of current room (default) or full map, with agent marked."""
        rid, x, y = self._current_state
        if not full_obs:
            grid = self.rooms[rid].copy()
            grid[x, y] = AGENT_CELL
            return grid
        # Full observation: stitch both rooms horizontally
        grids = [self.rooms[r].copy() for r in range(self.n_rooms)]
        # Mark agent
        grids[rid][x, y] = AGENT_CELL
        full_grid = np.concatenate(grids, axis=0)
        return full_grid

    def reset(self, seed: int | None = None, full_obs: bool = False) -> tuple[np.ndarray, dict]:
        """Reset the environment. Returns (observation, info).
        The observation is the grid of the current room only (partial observability).
        If full_obs=True, returns the full map observation.
        """
        if seed is not None:
            self._rng = random.Random(seed)
        self._current_state = self._rng.choice(self._states)
        self._done = False
        self._step_count = 0
        return self._get_obs(full_obs=full_obs), {"state": self._current_state}

    def _deterministic_step(self, state: tuple[int, int, int], action: int) -> tuple[tuple[int, int, int], bool]:
        """Execute one deterministic action. Returns (next_state, terminal).
        Terminal means the agent hit lava (episode ends).
        """
        rid, x, y = state
        dx, dy = DELTAS[Action(action)]
        nx, ny = x + dx, y + dy
        grid = self.rooms[rid]
        w, h = grid.shape

        # Check bounds
        if nx < 0 or nx >= w or ny < 0 or ny >= h:
            return state, False  # stay

        cell = grid[nx, ny]

        if cell == CellType.WALL:
            return state, False  # stay

        if cell == CellType.LAVA:
            # Terminal - agent dies. Return same state but mark terminal.
            return (rid, nx, ny), True

        if cell == CellType.DOOR:
            key = (rid, nx, ny)
            assert key in self.door_connections
            dest = self.door_connections[key]
            return dest, False
        # FLOOR
        return (rid, nx, ny), False

    def step(self, action: int, full_obs: bool = False) -> tuple[np.ndarray, float, bool, bool, dict]:
        """Execute action. Returns (observation, reward, terminated, truncated, info).
        terminated: episode ended due to environment logic (lava).
        truncated: episode ended due to max_steps.
        The observation is the grid of the current room only (partial observability).
        If full_obs=True, returns the full map observation.
        """
        assert not self._done, "Episode is done, call reset()"
        next_state, terminated = self._deterministic_step(self._current_state, action)
        self._current_state = next_state
        self._step_count += 1
        truncated = (not terminated and self.max_steps is not None
                     and self._step_count >= self.max_steps)
        self._done = terminated or truncated
        return self._get_obs(full_obs=full_obs), 0.0, terminated, truncated, {"state": self._current_state}

    def transition_model(self, state: tuple[int, int, int], action: int) -> list[tuple[float, tuple[int, int, int], bool]]:
        """Return list of (probability, next_state, terminal) for given state-action."""
        ns, term = self._deterministic_step(state, action)
        return [(1.0, ns, term)]

    def render(self, full_obs: bool = False) -> np.ndarray:
        """Render the environment as an (H, W, 3) uint8 RGB image.
        If full_obs=True, render the full map; else, only the current room.
        """
        rid, ax, ay = self._current_state
        COLOR_MAP = {
            CellType.FLOOR: (255, 255, 255),   # white
            CellType.WALL: (80, 80, 80),        # dark gray
            CellType.LAVA: (255, 100, 0),       # orange
            CellType.DOOR: (0, 180, 0),         # green
        }
        AGENT_COLOR = (0, 100, 255)              # blue
        cell_px = 16
        if not full_obs:
            grid = self.rooms[rid]
            w, h = grid.shape
            img = np.zeros((h * cell_px, w * cell_px, 3), dtype=np.uint8)
            for x in range(w):
                for y in range(h):
                    color = AGENT_COLOR if (x == ax and y == ay) else COLOR_MAP[grid[x, y]]
                    img[y * cell_px:(y + 1) * cell_px,
                        x * cell_px:(x + 1) * cell_px] = color
            return img
        # Full observation: stitch both rooms horizontally
        grids = [self.rooms[r].copy() for r in range(self.n_rooms)]
        grids[rid][ax, ay] = AGENT_CELL
        full_grid = np.concatenate(grids, axis=0)
        w, h = full_grid.shape
        img = np.zeros((h * cell_px, w * cell_px, 3), dtype=np.uint8)
        for x in range(w):
            for y in range(h):
                color = AGENT_COLOR if full_grid[x, y] == AGENT_CELL else COLOR_MAP[full_grid[x, y]]
                img[y * cell_px:(y + 1) * cell_px,
                    x * cell_px:(x + 1) * cell_px] = color
        return img

    def goal_reward(self, s: tuple, a: int, s_next: tuple, goal: tuple) -> float:
        return 1.0 if s_next == goal else 0.0

    def goal_discount(self, state: tuple, goal: tuple) -> float:
        return 0.0 if state == goal else self.gamma


def make_env(cfg: dict) -> LavaWorldEnv:
    room_size = cfg.get("room_size", 7)
    if room_size < 5:
        raise ValueError(f"room_size must be >= 5, got {room_size}")
    return LavaWorldEnv(
        room_size=room_size,
        gamma=cfg.get("gamma", 0.99),
        max_steps=cfg.get("max_steps", None),
    )
