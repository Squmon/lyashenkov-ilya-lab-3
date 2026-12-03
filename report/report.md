# Program code

## main.py

```python
from solvers import *


solver = TSP_solver_knn(path="kernel.cl")
best_tour, best_len, hist = solver(
    tsp_path="data/ei8246.tsp",
    opt_length=206_171,
    K=2000,
    T0=7.0,
    T_min=0.001,
    r=0.991,
    steps_per_temp=2300,
    init_mode="nn",
    max_reheats = 40,
    Q_stuck = 60,
    Q_grow = 70,
    M = 32,
    knn_probability = 0.99,
    epsilon = 0.00001
)
print("Final best length:", best_len)
```

## solvers.py
```python

import hashlib
import json
import math
import platform
import tempfile
import time
import zipfile
from abc import ABC, abstractmethod
from datetime import datetime
from pathlib import Path

import numpy as np
import pyopencl as cl

from plotting import plot_history, plot_tour

mf = cl.mem_flags
NN_CACHE_DIR = Path(__file__).resolve().parent / ".cache"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "output"
LOG_DTYPE = np.dtype(
    [
        ("temperature", np.float64),
        ("current_length", np.float64),
        ("best_length", np.int64),
        ("gap_percent", np.float64),
    ]
)
REHEAT_LOG_DTYPE = np.dtype(
    [
        ("temperature", np.float64),
        ("current_length", np.float64),
        ("best_length", np.int64),
        ("gap_percent", np.float64),
        ("relative_improvement", np.float64),
        ("stuck_count", np.int32),
        ("is_reheating", np.bool_),
        ("reheat_triggered", np.bool_),
        ("reheats_done", np.int32),
        ("grow_steps_remaining", np.int32),
        ("next_temperature", np.float64),
        ("cycle_temperature_factor", np.float64),
    ]
)
RANDOM_REHEAT_LOG_DTYPE = np.dtype(
    REHEAT_LOG_DTYPE.descr
    + [
        ("active_chains", np.int32),
        ("min_temperature", np.float64),
        ("max_temperature", np.float64),
    ]
)


def load_tsp_instance(tsp_path: str) -> tuple[np.ndarray, np.ndarray]:
    """Read city identifiers and coordinates from a TSPLIB / Waterloo file."""
    coords = []
    city_ids = []
    in_coords = False

    with open(tsp_path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            upper = s.upper()
            if upper == "NODE_COORD_SECTION":
                in_coords = True
                continue
            if upper in ("EOF", "DISPLAY_DATA_SECTION"):
                break
            if in_coords:
                parts = s.split()
                if len(parts) >= 3:
                    city_ids.append(int(parts[0]))
                    x = float(parts[1])
                    y = float(parts[2])
                    coords.append((x, y))

    if not coords:
        raise ValueError(f"Could not read coordinates from {tsp_path}")
    if len(set(city_ids)) != len(city_ids):
        raise ValueError(f"City identifiers must be unique: {tsp_path}")

    coords_flat = np.asarray(coords, dtype=np.float32).reshape(-1)
    if not np.isfinite(coords_flat).all():
        raise ValueError(f"Coordinates must be finite numbers: {tsp_path}")
    return coords_flat, np.asarray(city_ids, dtype=np.int64)


def load_tsp_coords(tsp_path: str) -> np.ndarray:
    """Read (x, y) coordinates from a TSPLIB / Waterloo .tsp file -> float32[2*N]."""
    return load_tsp_instance(tsp_path)[0]


class _SpatialGrid:
    def __init__(self, coords_flat: np.ndarray) -> None:
        if len(coords_flat) % 2:
            raise ValueError("Coordinates must contain x, y pairs")

        self.xs = coords_flat[0::2]
        self.ys = coords_flat[1::2]
        self.n = len(self.xs)
        if self.n == 0 or not np.isfinite(coords_flat).all():
            raise ValueError("Coordinates must be nonempty and finite")

        self.min_x = float(np.min(self.xs))
        self.max_x = float(np.max(self.xs))
        self.min_y = float(np.min(self.ys))
        self.max_y = float(np.max(self.ys))
        coordinate_scale = max(abs(self.min_x), abs(self.max_x), abs(self.min_y), abs(self.max_y), 1.0)
        self.bound_tolerance = 8.0 * math.ulp(coordinate_scale)
        span_x = self.max_x - self.min_x
        span_y = self.max_y - self.min_y

        if span_x == 0.0 and span_y == 0.0:
            self.nx = self.ny = 1
        elif span_x == 0.0:
            self.nx, self.ny = 1, self.n
        elif span_y == 0.0:
            self.nx, self.ny = self.n, 1
        elif span_x >= span_y:
            self.nx = min(self.n, max(1, math.ceil(math.sqrt(self.n) * math.sqrt(span_x / span_y))))
            self.ny = min(self.n, max(1, math.ceil(self.n / self.nx)))
        else:
            self.ny = min(self.n, max(1, math.ceil(math.sqrt(self.n) * math.sqrt(span_y / span_x))))
            self.nx = min(self.n, max(1, math.ceil(self.n / self.ny)))

        self.cell_width = span_x / self.nx if span_x else 0.0
        self.cell_height = span_y / self.ny if span_y else 0.0
        self.cells: dict[tuple[int, int], list[int]] = {}
        self.city_cells: list[tuple[int, int]] = []

        for city in range(self.n):
            cell = self._cell_for(float(self.xs[city]), float(self.ys[city]))
            self.city_cells.append(cell)
            self.cells.setdefault(cell, []).append(city)

    def _cell_for(self, x: float, y: float) -> tuple[int, int]:
        ix = min(self.nx - 1, int((x - self.min_x) / self.cell_width)) if self.cell_width else 0
        iy = min(self.ny - 1, int((y - self.min_y) / self.cell_height)) if self.cell_height else 0
        return ix, iy

    def _ring_cells(self, cx: int, cy: int, radius: int):
        x_low = max(0, cx - radius)
        x_high = min(self.nx - 1, cx + radius)
        y_low = max(0, cy - radius)
        y_high = min(self.ny - 1, cy + radius)

        if radius == 0:
            yield cx, cy
            return

        prev_x_low = max(0, cx - radius + 1)
        prev_x_high = min(self.nx - 1, cx + radius - 1)
        prev_y_low = max(0, cy - radius + 1)
        prev_y_high = min(self.ny - 1, cy + radius - 1)

        if y_low < prev_y_low:
            for ix in range(x_low, x_high + 1):
                yield ix, y_low
        if y_high > prev_y_high:
            for ix in range(x_low, x_high + 1):
                yield ix, y_high
        if x_low < prev_x_low:
            for iy in range(max(y_low, prev_y_low), min(y_high, prev_y_high) + 1):
                yield x_low, iy
        if x_high > prev_x_high:
            for iy in range(max(y_low, prev_y_low), min(y_high, prev_y_high) + 1):
                yield x_high, iy

    def _unsearched_lower_bound(
        self,
        x: float,
        y: float,
        x_low: int,
        x_high: int,
        y_low: int,
        y_high: int,
    ) -> float:
        bounds = []
        if x_low > 0:
            bounds.append(x - (self.min_x + x_low * self.cell_width))
        if x_high < self.nx - 1:
            bounds.append(self.min_x + (x_high + 1) * self.cell_width - x)
        if y_low > 0:
            bounds.append(y - (self.min_y + y_low * self.cell_height))
        if y_high < self.ny - 1:
            bounds.append(self.min_y + (y_high + 1) * self.cell_height - y)
        return min(bounds, default=math.inf)

    def _nearest_unvisited(
        self,
        curr: int,
        visited: np.ndarray,
        remaining: dict[tuple[int, int], int],
    ) -> int:
        cx, cy = self.city_cells[curr]
        x = float(self.xs[curr])
        y = float(self.ys[curr])
        best_city = -1
        best_distance = math.inf

        for radius in range(max(self.nx, self.ny)):
            for cell_x, cell_y in self._ring_cells(cx, cy, radius):
                cell = (cell_x, cell_y)
                if remaining.get(cell, 0) == 0:
                    continue
                for city in self.cells[cell]:
                    if visited[city]:
                        continue
                    dx = float(self.xs[city]) - x
                    dy = float(self.ys[city]) - y
                    distance = int(math.hypot(dx, dy) + 0.5)
                    if distance < best_distance or (distance == best_distance and city < best_city):
                        best_city = city
                        best_distance = distance

            if best_city >= 0:
                x_low = max(0, cx - radius)
                x_high = min(self.nx - 1, cx + radius)
                y_low = max(0, cy - radius)
                y_high = min(self.ny - 1, cy + radius)
                lower_bound = self._unsearched_lower_bound(x, y, x_low, x_high, y_low, y_high)
                if lower_bound > best_distance + 0.5 + self.bound_tolerance:
                    return best_city

        if best_city < 0:
            raise RuntimeError("No unvisited city was found in the spatial grid")
        return best_city

    def tour(self, start_city: int = 0) -> np.ndarray:
        visited = np.zeros(self.n, dtype=bool)
        remaining = {cell: len(cities) for cell, cities in self.cells.items()}
        tour = np.empty(self.n, dtype=np.uint16)

        curr = start_city % self.n
        visited[curr] = True
        remaining[self.city_cells[curr]] -= 1
        tour[0] = curr

        for step in range(1, self.n):
            curr = self._nearest_unvisited(curr, visited, remaining)
            visited[curr] = True
            remaining[self.city_cells[curr]] -= 1
            tour[step] = curr

        return tour


def nearest_neighbor_tour(coords_flat: np.ndarray, start_city: int = 0) -> np.ndarray:
    """Build an exact greedy nearest-neighbor tour using the spatial grid."""
    return _SpatialGrid(coords_flat).tour(start_city)


def _read_nn_cache(cache_path: Path, source_hash: str, n: int) -> dict[int, np.ndarray]:
    if not cache_path.exists():
        return {}

    try:
        with np.load(cache_path, allow_pickle=False) as cache:
            if int(cache["version"]) != 1 or str(cache["source_hash"]) != source_hash:
                return {}
            starts = np.asarray(cache["starts"], dtype=np.int64)
            tours = np.asarray(cache["tours"], dtype=np.uint16)
    except (OSError, ValueError, EOFError, KeyError, zipfile.BadZipFile) as exc:
        raise RuntimeError(f"Could not read the NN cache {cache_path}") from exc

    if tours.ndim != 2 or tours.shape[1] != n or len(starts) != len(tours):
        raise RuntimeError(f"Invalid NN cache structure: {cache_path}")

    expected = np.arange(n, dtype=np.uint16)
    cached = {}
    for start, tour in zip(starts, tours):
        start = int(start)
        if (
            start < 0
            or start >= n
            or start in cached
            or int(tour[0]) != start
            or not np.array_equal(np.sort(tour), expected)
        ):
            raise RuntimeError(f"Invalid route in the NN cache: {cache_path}")
        cached[start] = tour.copy()
    return cached


def _write_nn_cache(cache_path: Path, source_hash: str, tours_by_start: dict[int, np.ndarray]) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    starts = np.asarray(sorted(tours_by_start), dtype=np.uint32)
    tours = np.stack([tours_by_start[int(start)] for start in starts])
    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(
            dir=cache_path.parent,
            prefix=f".{cache_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temp_file:
            temp_path = Path(temp_file.name)
            np.savez(
                temp_file,
                version=np.asarray(1, dtype=np.uint8),
                source_hash=np.asarray(source_hash),
                starts=starts,
                tours=tours,
            )
        temp_path.replace(cache_path)
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()


def random_tour(n: int, rng: np.random.Generator) -> np.ndarray:
    """Build a random valid route, i.e. a permutation of cities 0..n-1."""
    return rng.permutation(np.arange(n, dtype=np.uint16))


def _automatic_reheat_growth_factor(r: float, q_stuck: int, q_grow: int) -> float:
    requested_log_g = math.log(1.1) - math.log(r)
    stable_log_g = -q_stuck * math.log(r) / q_grow
    max_log_g = math.log(np.finfo(np.float32).max)
    return math.exp(min(requested_log_g, stable_log_g, max_log_g))


class _ReheatTemperatureSchedule:
    def __init__(
        self,
        *,
        r: float,
        epsilon: float,
        q_stuck: int,
        q_grow: int,
        g: float,
        max_reheats: int,
        cycle_temperature_factor: float,
    ) -> None:
        self.r = r
        self.epsilon = epsilon
        self.q_stuck = q_stuck
        self.q_grow = q_grow
        self.g = g
        self.max_reheats = max_reheats
        self.cycle_temperature_factor = cycle_temperature_factor
        self.previous_cur_mean: float | None = None
        self.stuck_count = 0
        self.reheats_done = 0
        self.grow_steps_remaining = 0

    def advance(self, temperature: float, cur_mean: float) -> tuple[float, dict[str, object]]:
        previous = self.previous_cur_mean
        if previous is None:
            relative_improvement = math.nan
        else:
            relative_improvement = (previous - cur_mean) / max(
                abs(previous), np.finfo(np.float64).tiny
            )

        is_reheating = self.grow_steps_remaining > 0
        reheat_triggered = False
        if is_reheating:
            self.previous_cur_mean = cur_mean
            self.grow_steps_remaining -= 1
            if self.grow_steps_remaining:
                next_temperature = temperature * self.g
            else:
                next_temperature = temperature * self.r
                self.stuck_count = 0
            logged_stuck_count = 0
        else:
            if previous is not None:
                if relative_improvement <= self.epsilon:
                    self.stuck_count = min(self.stuck_count + 1, self.q_stuck)
                else:
                    self.stuck_count = 0
            self.previous_cur_mean = cur_mean
            logged_stuck_count = self.stuck_count

            if (
                self.stuck_count >= self.q_stuck
                and self.reheats_done < self.max_reheats
            ):
                reheat_triggered = True
                self.reheats_done += 1
                self.grow_steps_remaining = self.q_grow
                next_temperature = temperature * self.g
                self.stuck_count = 0
            else:
                next_temperature = temperature * self.r

        if not math.isfinite(next_temperature) or next_temperature > float(
            np.finfo(np.float32).max
        ):
            raise ValueError("The next temperature does not fit into an OpenCL float32")

        details: dict[str, object] = {
            "relative_improvement": relative_improvement,
            "stuck_count": logged_stuck_count,
            "is_reheating": is_reheating,
            "reheat_triggered": reheat_triggered,
            "reheats_done": self.reheats_done,
            "grow_steps_remaining": self.grow_steps_remaining,
            "next_temperature": next_temperature,
            "cycle_temperature_factor": self.cycle_temperature_factor,
        }
        return next_temperature, details


class _PerChainReheatTemperatureSchedule:
    def __init__(
        self,
        *,
        r: float,
        epsilon: float,
        q_stuck: int,
        q_grow: int,
        g_min: float,
        g_max: float,
        max_reheats: int,
        cycle_temperature_factor: float,
        chain_count: int,
        seed: int,
    ) -> None:
        self.r = r
        self.epsilon = epsilon
        self.q_stuck = q_stuck
        self.q_grow = q_grow
        self.g_min = g_min
        self.g_max = g_max
        self.max_reheats = max_reheats
        self.cycle_temperature_factor = cycle_temperature_factor
        self.rng = np.random.default_rng(seed)
        self.chain_growth_factors = np.full(chain_count, np.nan, dtype=np.float64)
        self.previous_cur_mean: float | None = None
        self.previous_active_mask: np.ndarray | None = None
        self.stuck_count = 0
        self.reheats_done = 0
        self.grow_steps_remaining = 0

    def advance(
        self,
        temperatures: np.ndarray,
        cur_mean: float,
        active_mask: np.ndarray,
    ) -> tuple[np.ndarray, dict[str, object]]:
        temperatures = np.asarray(temperatures, dtype=np.float64)
        active_mask = np.asarray(active_mask, dtype=bool)
        if not active_mask.any():
            raise ValueError("At least one active chain is required to update temperature")

        membership_changed = (
            self.previous_active_mask is not None
            and not np.array_equal(self.previous_active_mask, active_mask)
        )
        previous = None if membership_changed else self.previous_cur_mean
        relative_improvement = (
            math.nan
            if previous is None
            else (previous - cur_mean)
            / max(abs(previous), np.finfo(np.float64).tiny)
        )
        is_reheating = self.grow_steps_remaining > 0
        reheat_triggered = False
        event_growth_factors = np.full(len(temperatures), np.nan, dtype=np.float64)
        next_temperatures = temperatures.copy()

        if membership_changed:
            self.stuck_count = 0
            self.previous_cur_mean = None

        if is_reheating:
            if self.grow_steps_remaining > 1:
                next_temperatures[active_mask] *= self.chain_growth_factors[active_mask]
            else:
                next_temperatures[active_mask] *= self.r
            self.grow_steps_remaining -= 1
            if self.grow_steps_remaining == 0:
                self.stuck_count = 0
            logged_stuck_count = 0
        else:
            if previous is not None:
                if relative_improvement <= self.epsilon:
                    self.stuck_count = min(self.stuck_count + 1, self.q_stuck)
                else:
                    self.stuck_count = 0
            self.previous_cur_mean = cur_mean
            logged_stuck_count = self.stuck_count

            if (
                self.stuck_count >= self.q_stuck
                and self.reheats_done < self.max_reheats
            ):
                reheat_triggered = True
                self.reheats_done += 1
                event_growth_factors[active_mask] = self.rng.uniform(
                    self.g_min,
                    self.g_max,
                    size=int(np.count_nonzero(active_mask)),
                )
                self.chain_growth_factors[:] = np.nan
                self.chain_growth_factors[active_mask] = event_growth_factors[active_mask]
                self.grow_steps_remaining = self.q_grow
                next_temperatures[active_mask] *= event_growth_factors[active_mask]
                self.stuck_count = 0
            else:
                next_temperatures[active_mask] *= self.r

        if (
            not np.isfinite(next_temperatures[active_mask]).all()
            or np.any(
                next_temperatures[active_mask] > float(np.finfo(np.float32).max)
            )
        ):
            raise ValueError("The next temperature does not fit into an OpenCL float32")

        self.previous_cur_mean = cur_mean
        self.previous_active_mask = active_mask.copy()
        details: dict[str, object] = {
            "relative_improvement": relative_improvement,
            "stuck_count": logged_stuck_count,
            "is_reheating": is_reheating,
            "reheat_triggered": reheat_triggered,
            "reheats_done": self.reheats_done,
            "grow_steps_remaining": self.grow_steps_remaining,
            "next_temperature": float(np.mean(next_temperatures[active_mask])),
            "cycle_temperature_factor": self.cycle_temperature_factor,
            "active_chains": int(np.count_nonzero(active_mask)),
            "min_temperature": float(np.min(temperatures[active_mask])),
            "max_temperature": float(np.max(temperatures[active_mask])),
            "event_growth_factors": event_growth_factors,
        }
        return next_temperatures, details


class AbstractTSPSolver(ABC):
    """Shared OpenCL lifecycle and standardized experiment persistence."""

    default_solver_parameters: dict[str, object] = {}

    def __init__(
        self,
        path: str = "kernel.cl",
        device_index: int = 0,
        output_dir: str | Path | None = None,
    ) -> None:
        platforms = cl.get_platforms()
        if not platforms:
            raise RuntimeError("No OpenCL platform was found")

        devices = []
        for platform_info in platforms:
            devices.extend(platform_info.get_devices())
        if not devices:
            raise RuntimeError("No OpenCL device was found")

        self.device = devices[min(device_index, len(devices) - 1)]
        self.ctx = cl.Context([self.device])
        self.queue = cl.CommandQueue(self.ctx)
        kernel_path = Path(path)
        self.kernel_path = kernel_path.resolve()
        self.output_dir = Path(output_dir) if output_dir is not None else DEFAULT_OUTPUT_DIR
        self.constructor_parameters = {
            "kernel_path": str(self.kernel_path),
            "device_index": int(device_index),
            "output_dir": str(self.output_dir.resolve()),
        }

        with kernel_path.open("r", encoding="utf-8") as kernel_file:
            source = kernel_file.read()
        self.program = cl.Program(self.ctx, source).build()
        self.tsp_kernel = getattr(self.program, self.kernel_name)

    @property
    @abstractmethod
    def kernel_name(self) -> str:
        raise NotImplementedError

    @abstractmethod
    def _solve(
        self,
        tsp_path: str,
        coords_flat: np.ndarray,
        n_cities: int,
        config: dict[str, object],
        solver_parameters: dict[str, object],
    ) -> tuple[np.ndarray, int, list[tuple[float, float, int, float]]]:
        raise NotImplementedError

    def ccb(self, array, dtype=None):
        arr = np.asarray(array, dtype=dtype) if dtype is not None else np.asarray(array)
        return cl.Buffer(self.ctx, mf.COPY_HOST_PTR | mf.READ_ONLY, hostbuf=arr)

    def cdb(self, array, dtype=None):
        arr = np.asarray(array, dtype=dtype) if dtype is not None else np.asarray(array)
        return cl.Buffer(self.ctx, mf.COPY_HOST_PTR | mf.READ_WRITE, hostbuf=arr)

    def _init_tours(
        self,
        coords_flat: np.ndarray,
        K: int,
        N: int,
        tsp_path: str,
        init_mode: str,
        seed: int,
    ) -> np.ndarray:
        rng = np.random.default_rng(seed)
        tours = np.empty((K, N), dtype=np.uint16)

        if init_mode == "nn":
            source_hash = hashlib.sha256(Path(tsp_path).read_bytes()).hexdigest()
            cache_path = NN_CACHE_DIR / Path(tsp_path).name
            tours_by_start = _read_nn_cache(cache_path, source_hash, N)
            starts = list(dict.fromkeys(k % N for k in range(K)))
            missing_starts = [start for start in starts if start not in tours_by_start]

            if missing_starts:
                spatial_grid = _SpatialGrid(coords_flat)
                for start in missing_starts:
                    tours_by_start[start] = spatial_grid.tour(start)
                _write_nn_cache(cache_path, source_hash, tours_by_start)

            for k in range(K):
                tours[k] = tours_by_start[k % N]
        elif init_mode == "random":
            for k in range(K):
                tours[k] = random_tour(N, rng)
        else:
            raise ValueError(f"Unknown initialization mode: {init_mode}")
        return tours.reshape(-1)

    def _additional_npz_arrays(self) -> dict[str, np.ndarray]:
        return {}

    @staticmethod
    def save_solution(path: str | Path, solution: np.ndarray) -> None:
        """Save city numbers to a text file or an NPZ archive."""
        solution_path = Path(path)
        solution_path.parent.mkdir(parents=True, exist_ok=True)
        cities = np.asarray(solution, dtype=np.int64).reshape(-1)
        if solution_path.suffix.lower() == ".npz":
            np.savez_compressed(solution_path, solution=cities)
        else:
            np.savetxt(solution_path, cities, fmt="%d")

    @staticmethod
    def load_solution(path: str | Path) -> np.ndarray:
        """Load a solution file, or the latest run archive from a date directory."""
        solution_path = Path(path)
        if solution_path.is_dir():
            archives = list(solution_path.rglob("*.npz"))
            if archives:
                solution_path = max(archives, key=lambda candidate: candidate.stat().st_mtime_ns)
            else:
                text_solutions = list(solution_path.rglob("*_solution.txt"))
                if not text_solutions:
                    raise FileNotFoundError(f"No solutions found in directory: {solution_path}")
                solution_path = max(
                    text_solutions,
                    key=lambda candidate: candidate.stat().st_mtime_ns,
                )
        if solution_path.suffix.lower() == ".npz":
            with np.load(solution_path, allow_pickle=False) as archive:
                if "solution" not in archive:
                    raise ValueError(f"The archive contains no solution array: {solution_path}")
                return np.asarray(archive["solution"], dtype=np.int64).reshape(-1)
        return np.loadtxt(solution_path, dtype=np.int64, comments="#", ndmin=1).reshape(-1)

    @staticmethod
    def _log_temperature(
        temperature: float,
        mean_current: float,
        best_length: int,
        gap_percent: float,
        enabled: bool,
        schedule_details: dict[str, object] | None = None,
    ) -> None:
        if enabled:
            log_line = (
                f"T={temperature:8.4f} | cur_mean={mean_current:10.1f} | "
                f"best={best_length:9d} | gap={gap_percent:6.2f}%"
            )
            if schedule_details is not None:
                relative_improvement = schedule_details["relative_improvement"]
                improvement_text = (
                    "n/a"
                    if not math.isfinite(relative_improvement)
                    else f"{relative_improvement:.5g}"
                )
                log_line += (
                    f" | rel_improve={improvement_text}"
                    f" | stuck={schedule_details['stuck_count']}"
                    f" | heating={schedule_details['is_reheating']}"
                    f" | triggered={schedule_details['reheat_triggered']}"
                    f" | reheats={schedule_details['reheats_done']}"
                    f" | grow_left={schedule_details['grow_steps_remaining']}"
                    f" | next_T={schedule_details['next_temperature']:.6g}"
                )
                if "active_chains" in schedule_details:
                    log_line += (
                        f" | active={schedule_details['active_chains']}"
                        f" | T_range={schedule_details['min_temperature']:.6g}"
                        f"..{schedule_details['max_temperature']:.6g}"
                    )
            print(log_line)

    def __call__(
        self,
        tsp_path: str,
        opt_length: float,
        K: int = 64,
        T0: float = 100.0,
        T_min: float = 0.1,
        r: float = 0.95,
        steps_per_temp: int = 2000,
        init_mode: str = "nn",
        seed: int = 42,
        local_size: int | None = None,
        console_logging: bool = True,
        **solver_parameters,
    ):
        if not isinstance(console_logging, bool):
            raise TypeError("console_logging must be a bool")
        coords_flat, city_ids = load_tsp_instance(tsp_path)
        N = len(city_ids)
        if N < 4:
            raise ValueError("At least four cities are required for 2-opt")
        if N > np.iinfo(np.uint16).max + 1:
            raise ValueError("An OpenCL uint16 route supports at most 65536 cities")
        if K < 1 or steps_per_temp < 1:
            raise ValueError("K and steps_per_temp must be positive")
        if not math.isfinite(opt_length) or opt_length <= 0:
            raise ValueError("opt_length must be a positive finite number")
        if not all(math.isfinite(value) for value in (T0, T_min, r)):
            raise ValueError("Temperature parameters must be finite numbers")
        if T0 < T_min or T_min <= 0 or not 0 < r < 1:
            raise ValueError("Require T0 >= T_min > 0 and 0 < r < 1")
        if local_size is not None and (
            local_size < 1 or local_size > self.device.max_work_group_size
        ):
            raise ValueError(
                f"local_size must be between 1 and {self.device.max_work_group_size}"
            )

        config: dict[str, object] = {
            "K": int(K),
            "T0": float(T0),
            "T_min": float(T_min),
            "r": float(r),
            "steps_per_temp": int(steps_per_temp),
            "init_mode": init_mode,
            "seed": int(seed),
            "local_size": local_size,
            "opt_length": float(opt_length),
            "console_logging": console_logging,
        }
        resolved_solver_parameters = {
            **self.default_solver_parameters,
            **solver_parameters,
        }
        started_at = datetime.now().astimezone()
        start_time = time.perf_counter()
        best_tour, best_length, history = self._solve(
            tsp_path=tsp_path,
            coords_flat=coords_flat,
            n_cities=N,
            config=config,
            solver_parameters=resolved_solver_parameters,
        )
        additional_npz_arrays = self._additional_npz_arrays()
        runtime_seconds = time.perf_counter() - start_time

        best_tour = np.asarray(best_tour, dtype=np.int64).reshape(-1)
        if best_tour.size != N or not np.array_equal(
            np.sort(best_tour), np.arange(N, dtype=np.int64)
        ):
            raise RuntimeError("The solver returned a route that is not a permutation of cities")
        actual_gap = (best_length - opt_length) / opt_length * 100.0
        if any(len(row) > len(REHEAT_LOG_DTYPE.names) for row in history):
            log_dtype = RANDOM_REHEAT_LOG_DTYPE
        elif any(len(row) > 4 for row in history):
            log_dtype = REHEAT_LOG_DTYPE
        else:
            log_dtype = LOG_DTYPE
        log_array = np.empty(len(history), dtype=log_dtype)
        if not len(history):
            raise RuntimeError("The solver finished without temperature records")
        for index, row in enumerate(history):
            if len(row) not in (4, len(log_dtype.names)):
                raise RuntimeError(f"Invalid solver log record: {row!r}")
            if log_dtype in (REHEAT_LOG_DTYPE, RANDOM_REHEAT_LOG_DTYPE):
                default_reheat_row = (
                    float(row[0]),
                    float(row[1]),
                    int(row[2]),
                    float(row[3]),
                    math.nan,
                    0,
                    False,
                    False,
                    0,
                    0,
                    math.nan,
                    1.0,
                )
                if log_dtype is RANDOM_REHEAT_LOG_DTYPE:
                    default_reheat_row += (0, math.nan, math.nan)
                log_array[index] = default_reheat_row
            else:
                log_array[index] = tuple(row)
            for field, value in zip(log_dtype.names, row):
                log_array[field][index] = value
        returned_history = [tuple(row[:4]) for row in history]

        finished_at = datetime.now().astimezone()
        timestamp = started_at.strftime("%Y-%m-%d_%H-%M-%S")
        task_name = Path(tsp_path).stem
        run_stem = f"{task_name}_{self.__class__.__name__}_{timestamp}"
        date_directory = started_at.strftime("%Y-%m-%d")
        date_dir = self.output_dir / task_name / date_directory
        date_dir.mkdir(parents=True, exist_ok=True)
        run_directory_name = f"{started_at.strftime('%H-%M-%S')}_{self.__class__.__name__}"
        suffix = 2
        original_directory_name = run_directory_name
        while (date_dir / run_directory_name).exists():
            run_directory_name = f"{original_directory_name}_{suffix:02d}"
            suffix += 1
        run_dir = date_dir / run_directory_name
        run_dir.mkdir()

        npz_path = run_dir / f"{run_stem}.npz"
        solution_path = run_dir / f"{run_stem}_solution.txt"
        history_plot_path = run_dir / f"{run_stem}_length_vs_temperature.png"
        tour_plot_path = run_dir / f"{run_stem}_best_tour.png"
        report_path = run_dir / f"{run_stem}_run.txt"
        solution_city_ids = city_ids[best_tour]
        if "g_range_multiplier" in resolved_solver_parameters:
            temperature_schedule = (
                "Independent per-chain temperatures; per-chain random g for Q_grow "
                "iterations after active-chain cur_mean stagnation, then shared r cooling"
            )
            stopping_rule = (
                "Stop each chain below T_min and finish when all chains are below T_min"
            )
        elif "Q_stuck" in resolved_solver_parameters:
            temperature_schedule = (
                "T <- r*T; after Q_stuck stagnant cur_mean steps, T <- g*T "
                "for Q_grow steps, at most max_reheats times"
            )
            stopping_rule = "Stop when the next temperature is below T_min"
        else:
            temperature_schedule = "T <- r*T while T >= T_min"
            stopping_rule = "Stop when the next temperature is below T_min"

        metadata = {
            "solver_class": self.__class__.__name__,
            "constructor_parameters": self.constructor_parameters,
            "run_parameters": {
                **config,
                **resolved_solver_parameters,
            },
            "method": {
                "distance": "EUC_2D, Euclidean distance rounded to the nearest integer",
                "neighborhood": "2-opt segment reversal with a four-edge delta",
                "temperature_schedule": temperature_schedule,
                "stopping_rule": stopping_rule,
            },
            "input_file": str(Path(tsp_path).resolve()),
            "input_sha256": hashlib.sha256(Path(tsp_path).read_bytes()).hexdigest(),
            "run_date": date_directory,
            "output_directory": str(run_dir.resolve()),
            "run_directory_name": run_directory_name,
            "started_at": started_at.isoformat(),
            "finished_at": finished_at.isoformat(),
            "runtime_seconds": runtime_seconds,
            "final_length": int(best_length),
            "gap_percent": actual_gap,
            "computer": {
                "hostname": platform.node(),
                "platform": platform.platform(),
                "processor": platform.processor(),
            },
            "opencl_device": {
                "name": self.device.name.strip(),
                "vendor": self.device.vendor.strip(),
                "version": self.device.version.strip(),
                "platform": self.device.platform.name.strip(),
            },
            "artifacts": {
                "archive": str(npz_path),
                "solution": str(solution_path),
                "length_plot": str(history_plot_path),
                "tour_plot": str(tour_plot_path),
                "run_report": str(report_path),
            },
        }
        if "effective_M" in resolved_solver_parameters:
            metadata["method"]["neighborhood"] = (
                "GPU-built EUC_2D nearest-neighbor-guided 2-opt with "
                f"knn_probability={resolved_solver_parameters['knn_probability']}; "
                "remaining moves use random 2-opt; delta uses four edges"
            )
        if additional_npz_arrays:
            metadata["additional_npz_arrays"] = {
                name: list(array.shape)
                for name, array in additional_npz_arrays.items()
            }
            array_descriptions = {
                "chain_temperatures": (
                    "Rows align with logs; columns are chain indices; values are "
                    "temperatures used for each iteration."
                ),
                "chain_active": (
                    "Rows align with logs; columns are chain indices; true means the "
                    "chain was active during that iteration."
                ),
                "reheat_g_by_chain": (
                    "Rows align with reheat_triggered log rows; columns are chain indices; "
                    "NaN marks chains that were inactive at that event."
                ),
            }
            metadata["additional_npz_array_descriptions"] = {
                name: array_descriptions[name]
                for name in additional_npz_arrays
                if name in array_descriptions
            }
        np.savez_compressed(
            npz_path,
            logs=log_array,
            solution=solution_city_ids,
            solution_indices=best_tour.astype(np.uint32),
            metadata_json=np.asarray(json.dumps(metadata, indent=2, default=str)),
            **additional_npz_arrays,
        )
        self.save_solution(solution_path, solution_city_ids)
        plot_history(log_array, history_plot_path)
        plot_tour(coords_flat, best_tour, tour_plot_path)

        with report_path.open("w", encoding="utf-8") as report:
            report.write(f"Solver: {self.__class__.__name__}\n")
            report.write(f"Input: {Path(tsp_path).name}\n")
            report.write(f"Started: {started_at.isoformat()}\n")
            report.write(f"Runtime: {runtime_seconds:.3f} seconds\n")
            report.write(f"Computer: {platform.node()} ({platform.platform()})\n")
            report.write(f"OpenCL device: {self.device.name.strip()}\n")
            report.write(f"Constructor parameters: {json.dumps(self.constructor_parameters)}\n")
            report.write(
                f"Run parameters: {json.dumps(metadata['run_parameters'], sort_keys=True)}\n"
            )
            report.write(
                "Method: simulated annealing with EUC_2D distances and 2-opt reversal; "
                "delta is computed from the four changed edges.\n"
            )
            if "effective_M" in resolved_solver_parameters:
                report.write(
                    "Move selection: GPU-built kNN list with "
                    f"M={resolved_solver_parameters['effective_M']} "
                    f"(requested {resolved_solver_parameters['M']}); "
                    f"knn_probability={resolved_solver_parameters['knn_probability']}.\n"
                )
            report.write(
                f"Initialization: {init_mode}; {K} independent chains; "
                f"{steps_per_temp} moves per temperature.\n"
            )
            if "g_range_multiplier" in resolved_solver_parameters:
                report.write(
                    f"Per-chain cooling: each T_i starts at {T0:g}, uses r={r:g}, "
                    f"and stops below {T_min:g}; run ends when all chains stop.\n"
                )
            else:
                report.write(
                    f"Cooling: T <- {r:g} * T, starting at {T0:g}, "
                    f"stopping below {T_min:g}.\n"
                )
            if "B" in resolved_solver_parameters:
                report.write(
                    "Move lengths are selected from weighted baskets; accepted improvements "
                    "increase the selected weight, then weights decay each temperature.\n"
                )
            if "Q_stuck" in resolved_solver_parameters:
                report.write(
                    "Stagnation: relative cur_mean improvement <= epsilon for Q_stuck "
                    "consecutive cooling iterations.\n"
                )
                report.write(
                    f"Reheating: epsilon={resolved_solver_parameters['epsilon']}, "
                    f"Q_stuck={resolved_solver_parameters['Q_stuck']}, "
                    f"g={resolved_solver_parameters['g']}, "
                    f"Q_grow={resolved_solver_parameters['Q_grow']}, "
                    f"max_reheats={resolved_solver_parameters['max_reheats']}, "
                    f"cycle_factor={resolved_solver_parameters['cycle_temperature_factor']}.\n"
                )
            if "g_range_multiplier" in resolved_solver_parameters:
                report.write(
                    "Each active chain receives an independent random g at reheating; "
                    "routes are never merged. "
                    f"g range=[{resolved_solver_parameters['g_min']}, "
                    f"{resolved_solver_parameters['g_max']}], "
                    f"range multiplier={resolved_solver_parameters['g_range_multiplier']}, "
                    f"cycle factor range=["
                    f"{resolved_solver_parameters['cycle_temperature_factor_min']}, "
                    f"{resolved_solver_parameters['cycle_temperature_factor_max']}].\n"
                )
            report.write(f"Final length: {best_length}\n")
            report.write(f"Optimal length: {opt_length:g}\n")
            report.write(f"Gap: {actual_gap:.4f}%\n\n")
            report.write(f"City-number tour: {solution_path.name}\n")
            report.write("Conclusions: higher T0 permits more uphill moves; r closer to 1 "
                         "cools more gradually, while smaller r cools faster and can freeze "
                         "the search early.\n")
            if best_length == opt_length:
                report.write("This run reached the known reference optimum, so its final gap is 0%.\n\n")
            else:
                report.write(
                    "Any remaining gap is consistent with the finite move budget and cooling "
                    "schedule; try more steps or slower cooling to explore further.\n\n"
                )
            if log_dtype is RANDOM_REHEAT_LOG_DTYPE:
                report.write(
                    "Mean temperature | Mean current length | Best length | Gap (%) | "
                    "Relative improvement | Stuck | Heating | Triggered | Reheats | "
                    "Grow remaining | Next mean temperature | Active chains | "
                    "Min temperature | Max temperature\n"
                )
                for row in log_array:
                    report.write(
                        f"{row['temperature']:.6g} | {row['current_length']:.2f} | "
                        f"{row['best_length']} | {row['gap_percent']:.4f} | "
                        f"{row['relative_improvement']:.6g} | {row['stuck_count']} | "
                        f"{row['is_reheating']} | {row['reheat_triggered']} | "
                        f"{row['reheats_done']} | {row['grow_steps_remaining']} | "
                        f"{row['next_temperature']:.6g} | {row['active_chains']} | "
                        f"{row['min_temperature']:.6g} | {row['max_temperature']:.6g}\n"
                    )
            elif log_dtype is REHEAT_LOG_DTYPE:
                report.write(
                    "Temperature | Mean current length | Best length | Gap (%) | "
                    "Relative improvement | Stuck | Heating | Triggered | Reheats | "
                    "Grow remaining | Next temperature | Cycle factor\n"
                )
                for row in log_array:
                    report.write(
                        f"{row['temperature']:.6g} | {row['current_length']:.2f} | "
                        f"{row['best_length']} | {row['gap_percent']:.4f} | "
                        f"{row['relative_improvement']:.6g} | {row['stuck_count']} | "
                        f"{row['is_reheating']} | {row['reheat_triggered']} | "
                        f"{row['reheats_done']} | {row['grow_steps_remaining']} | "
                        f"{row['next_temperature']:.6g} | "
                        f"{row['cycle_temperature_factor']:.6g}\n"
                    )
            else:
                report.write("Temperature | Mean current length | Best length | Gap (%)\n")
                for row in log_array:
                    report.write(
                        f"{row['temperature']:.6g} | {row['current_length']:.2f} | "
                        f"{row['best_length']} | {row['gap_percent']:.4f}\n"
                    )

        if console_logging:
            print(f"Final best length: {best_length} | gap={actual_gap:.4f}%")
            print(f"Saved run: {npz_path}")
        return best_tour.astype(np.uint16), int(best_length), returned_history


class TSP_solver_basic(AbstractTSPSolver):
    @property
    def kernel_name(self) -> str:
        return "TSP_basic"

    def _create_temperature_schedule(self, config, solver_parameters):
        if solver_parameters:
            raise TypeError(f"Unknown TSP_solver_basic parameters: {sorted(solver_parameters)}")
        return None

    def _advance_temperature(
        self,
        temperature,
        cur_mean,
        schedule_state,
        config,
        active_mask=None,
    ):
        return temperature * config["r"], None

    def _initial_temperature_state(self, config, schedule_state):
        return config["T0"]

    def _active_chain_mask(self, temperature_state, config):
        return np.full(
            config["K"],
            temperature_state >= config["T_min"],
            dtype=bool,
        )

    def _temperature_buffer_values(self, temperature_state):
        return np.asarray([temperature_state], dtype=np.float32)

    def _temperature_for_logging(self, temperature_state, active_mask):
        return float(temperature_state)

    def _additional_kernel_buffers(self, config):
        return ()

    def _prepare_additional_kernel_buffers(
        self,
        config,
        coords_buf,
        cur_tours_buf,
        pK_buf,
        pN_buf,
    ):
        return self._additional_kernel_buffers(config)

    def _launch_tsp_kernel(
        self,
        global_size,
        work_group_size,
        coords_buf,
        cur_tours_buf,
        best_tours_buf,
        cur_lens_buf,
        best_lens_buf,
        pK_buf,
        pN_buf,
        rng_states_buf,
        temperature_buf,
        pSteps_buf,
        additional_kernel_buffers,
    ):
        self.tsp_kernel(
            self.queue,
            global_size,
            work_group_size,
            coords_buf,
            cur_tours_buf,
            best_tours_buf,
            cur_lens_buf,
            best_lens_buf,
            pK_buf,
            pN_buf,
            rng_states_buf,
            temperature_buf,
            pSteps_buf,
            *additional_kernel_buffers,
        )

    def _record_temperature_iteration(
        self,
        temperature_state,
        active_mask,
        schedule_details,
    ):
        return None

    def _solve(self, tsp_path, coords_flat, n_cities, config, solver_parameters):
        schedule_state = self._create_temperature_schedule(config, solver_parameters)

        K = config["K"]
        N = n_cities
        init_tours_flat = self._init_tours(
            coords_flat,
            K,
            N,
            tsp_path=tsp_path,
            init_mode=config["init_mode"],
            seed=config["seed"],
        )
        rng = np.random.default_rng(config["seed"])
        rng_states_host = rng.integers(1, np.iinfo(np.uint32).max, size=K, dtype=np.uint32)
        cur_lens_host = np.full(K, -1, dtype=np.int64)
        best_lens_host = np.full(K, np.iinfo(np.int64).max, dtype=np.int64)
        buffers = []

        try:
            coords_buf = self.ccb(coords_flat, np.float32)
            cur_tours_buf = self.cdb(init_tours_flat, np.uint16)
            best_tours_buf = self.cdb(init_tours_flat.copy(), np.uint16)
            cur_lens_buf = self.cdb(cur_lens_host, np.int64)
            best_lens_buf = self.cdb(best_lens_host, np.int64)
            rng_states_buf = self.cdb(rng_states_host, np.uint32)
            pK_buf = self.ccb([K], np.uint32)
            pN_buf = self.ccb([N], np.uint32)
            pSteps_buf = self.ccb([config["steps_per_temp"]], np.uint32)
            additional_kernel_buffers = self._prepare_additional_kernel_buffers(
                config,
                coords_buf,
                cur_tours_buf,
                pK_buf,
                pN_buf,
            )
            buffers.extend(
                (
                    coords_buf,
                    cur_tours_buf,
                    best_tours_buf,
                    cur_lens_buf,
                    best_lens_buf,
                    rng_states_buf,
                    pK_buf,
                    pN_buf,
                    pSteps_buf,
                    *additional_kernel_buffers,
                )
            )

            local_size = config["local_size"]
            global_size = (
                (int(math.ceil(K / local_size) * local_size),)
                if local_size
                else (K,)
            )
            work_group_size = (local_size,) if local_size else None
            temperature_state = self._initial_temperature_state(config, schedule_state)
            history = []

            while True:
                active_mask = self._active_chain_mask(temperature_state, config)
                if not active_mask.any():
                    break

                pT_buf = self.ccb(
                    self._temperature_buffer_values(temperature_state),
                    np.float32,
                )
                try:
                    self._launch_tsp_kernel(
                        global_size,
                        work_group_size,
                        coords_buf,
                        cur_tours_buf,
                        best_tours_buf,
                        cur_lens_buf,
                        best_lens_buf,
                        pK_buf,
                        pN_buf,
                        rng_states_buf,
                        pT_buf,
                        pSteps_buf,
                        additional_kernel_buffers,
                    )
                    cl.enqueue_copy(self.queue, cur_lens_host, cur_lens_buf)
                    cl.enqueue_copy(self.queue, best_lens_host, best_lens_buf)
                    self.queue.finish()
                finally:
                    pT_buf.release()

                best_global = int(best_lens_host.min())
                mean_cur = float(cur_lens_host[active_mask].mean())
                gap_pct = (best_global - config["opt_length"]) / config["opt_length"] * 100.0
                temperature_for_logging = self._temperature_for_logging(
                    temperature_state,
                    active_mask,
                )
                next_temperature_state, schedule_details = self._advance_temperature(
                    temperature_state,
                    mean_cur,
                    schedule_state,
                    config,
                    active_mask,
                )
                self._record_temperature_iteration(
                    temperature_state,
                    active_mask,
                    schedule_details,
                )
                history_entry = (
                    temperature_for_logging,
                    mean_cur,
                    best_global,
                    gap_pct,
                )
                if schedule_details is not None:
                    log_fields = (
                        "relative_improvement",
                        "stuck_count",
                        "is_reheating",
                        "reheat_triggered",
                        "reheats_done",
                        "grow_steps_remaining",
                        "next_temperature",
                        "cycle_temperature_factor",
                    )
                    if "active_chains" in schedule_details:
                        log_fields += (
                            "active_chains",
                            "min_temperature",
                            "max_temperature",
                        )
                    history_entry += tuple(
                        schedule_details[field]
                        for field in log_fields
                    )
                history.append(history_entry)
                self._log_temperature(
                    temperature_for_logging,
                    mean_cur,
                    best_global,
                    gap_pct,
                    config["console_logging"],
                    schedule_details,
                )
                temperature_state = next_temperature_state

            best_chain = int(np.argmin(best_lens_host))
            all_best_tours = np.empty(K * N, dtype=np.uint16)
            cl.enqueue_copy(self.queue, all_best_tours, best_tours_buf)
            self.queue.finish()
            best_tour = all_best_tours[best_chain * N : (best_chain + 1) * N].copy()
            best_length = int(best_lens_host[best_chain])
            return best_tour, best_length, history
        finally:
            self.queue.finish()
            for buffer in buffers:
                buffer.release()


class TSP_solver_reheating(TSP_solver_basic):
    """Basic simulated annealing with host-side stagnation reheating."""

    default_solver_parameters = {
        "epsilon": 0.001,
        "Q_stuck": 50,
        "Q_grow": 3,
        "g": None,
        "max_reheats": 5,
    }

    def _create_temperature_schedule(self, config, solver_parameters):
        allowed_parameters = {"epsilon", "Q_stuck", "Q_grow", "g", "max_reheats"}
        unknown = set(solver_parameters) - allowed_parameters
        if unknown:
            raise TypeError(
                f"Unknown TSP_solver_reheating parameters: {sorted(unknown)}"
            )

        epsilon = float(solver_parameters["epsilon"])
        q_stuck = int(solver_parameters["Q_stuck"])
        q_grow = int(solver_parameters["Q_grow"])
        max_reheats = int(solver_parameters["max_reheats"])
        if solver_parameters["Q_stuck"] != q_stuck or q_stuck < 1:
            raise ValueError("Q_stuck must be a positive integer")
        if solver_parameters["Q_grow"] != q_grow or q_grow < 1:
            raise ValueError("Q_grow must be a positive integer")
        if solver_parameters["max_reheats"] != max_reheats or max_reheats < 0:
            raise ValueError("max_reheats must be a non-negative integer")
        if not math.isfinite(epsilon) or epsilon < 0:
            raise ValueError("epsilon must be a non-negative finite number")

        requested_g = solver_parameters["g"]
        g_is_automatic = requested_g is None
        if g_is_automatic:
            g = _automatic_reheat_growth_factor(
                config["r"],
                q_stuck,
                q_grow,
            )
        else:
            g = float(requested_g)
        if (
            not math.isfinite(g)
            or g <= 1
            or g > float(np.finfo(np.float32).max)
        ):
            raise ValueError("g must be a finite multiplier greater than 1 that fits in float32")

        log_cycle_factor = q_stuck * math.log(config["r"]) + q_grow * math.log(g)
        if log_cycle_factor > math.log(np.finfo(np.float64).max):
            cycle_temperature_factor = math.inf
        else:
            cycle_temperature_factor = math.exp(log_cycle_factor)

        solver_parameters.update(
            {
                "g_requested": requested_g,
                "g": g,
                "g_mode": "automatic" if g_is_automatic else "explicit",
                "cycle_temperature_factor": cycle_temperature_factor,
            }
        )
        return _ReheatTemperatureSchedule(
            r=config["r"],
            epsilon=epsilon,
            q_stuck=q_stuck,
            q_grow=q_grow,
            g=g,
            max_reheats=max_reheats,
            cycle_temperature_factor=cycle_temperature_factor,
        )

    def _advance_temperature(
        self,
        temperature,
        cur_mean,
        schedule_state,
        config,
        active_mask=None,
    ):
        return schedule_state.advance(temperature, cur_mean)


class TSP_solver_knn(TSP_solver_reheating):
    """Shared-temperature reheating SA with GPU-built nearest-neighbor moves."""

    default_solver_parameters = {
        **TSP_solver_reheating.default_solver_parameters,
        "M": 32,
        "knn_probability": 0.875,
    }

    def __init__(
        self,
        path: str = "kernel.cl",
        device_index: int = 0,
        output_dir: str | Path | None = None,
    ) -> None:
        super().__init__(path, device_index, output_dir)
        self.knn_builder_kernel = cl.Kernel(self.program, "build_knn")
        self.knn_positions_kernel = cl.Kernel(
            self.program,
            "initialize_knn_positions",
        )

    @property
    def kernel_name(self) -> str:
        return "TSP_knn"

    def _create_temperature_schedule(self, config, solver_parameters):
        requested_m = solver_parameters["M"]
        try:
            m = int(requested_m)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError("M must be a positive integer") from error
        if isinstance(requested_m, (bool, np.bool_)) or requested_m != m or m < 1:
            raise ValueError("M must be a positive integer")

        knn_probability = float(solver_parameters["knn_probability"])
        if not math.isfinite(knn_probability) or not 0.0 <= knn_probability <= 1.0:
            raise ValueError("knn_probability must be in the range [0, 1]")

        reheating_parameters = {
            key: value
            for key, value in solver_parameters.items()
            if key not in {"M", "knn_probability", "effective_M"}
        }
        schedule_state = super()._create_temperature_schedule(
            config,
            reheating_parameters,
        )
        solver_parameters.update(reheating_parameters)
        solver_parameters.update(
            {
                "M": m,
                "knn_probability": knn_probability,
            }
        )
        return schedule_state

    def _solve(self, tsp_path, coords_flat, n_cities, config, solver_parameters):
        if n_cities < 4:
            raise ValueError("TSP_solver_knn requires at least four cities")
        if n_cities > np.iinfo(np.uint16).max + 1:
            raise ValueError("TSP_solver_knn supports at most 65536 cities")
        solver_parameters["effective_M"] = min(
            int(solver_parameters["M"]),
            n_cities - 1,
        )
        self._effective_knn_size = int(solver_parameters["effective_M"])
        self._knn_city_count = n_cities
        self._knn_probability = float(solver_parameters["knn_probability"])
        return super()._solve(
            tsp_path,
            coords_flat,
            n_cities,
            config,
            solver_parameters,
        )

    def _prepare_additional_kernel_buffers(
        self,
        config,
        coords_buf,
        cur_tours_buf,
        pK_buf,
        pN_buf,
    ):
        K = int(config["K"])
        N = self._knn_city_count
        M = self._effective_knn_size
        allocated_buffers = []
        scratch_distances_buf = None
        try:
            knn_buf = self.cdb(np.zeros(N * M, dtype=np.uint16), np.uint16)
            allocated_buffers.append(knn_buf)
            scratch_distances_buf = self.cdb(
                np.zeros(N * M, dtype=np.int32),
                np.int32,
            )
            allocated_buffers.append(scratch_distances_buf)
            positions_buf = self.cdb(
                np.zeros(K * N, dtype=np.uint16),
                np.uint16,
            )
            allocated_buffers.append(positions_buf)
            pM_buf = self.ccb([M], np.uint32)
            allocated_buffers.append(pM_buf)
            pProbability_buf = self.ccb(
                [self._knn_probability],
                np.float32,
            )
            allocated_buffers.append(pProbability_buf)

            self.knn_builder_kernel(
                self.queue,
                (N,),
                None,
                coords_buf,
                pN_buf,
                pM_buf,
                knn_buf,
                scratch_distances_buf,
            )
            self.knn_positions_kernel(
                self.queue,
                (K * N,),
                None,
                cur_tours_buf,
                positions_buf,
                pK_buf,
                pN_buf,
            )
            self.queue.finish()
            scratch_distances_buf.release()
            allocated_buffers.remove(scratch_distances_buf)
            return knn_buf, positions_buf, pM_buf, pProbability_buf
        except Exception:
            self.queue.finish()
            for buffer in allocated_buffers:
                buffer.release()
            raise


class TSP_solver_reheating_random_g(TSP_solver_reheating):
    """Reheat independent chains using seeded per-chain growth factors."""

    default_solver_parameters = {
        **TSP_solver_reheating.default_solver_parameters,
        "g_range_multiplier": 2.0,
    }

    @property
    def kernel_name(self) -> str:
        return "TSP_reheating_random_g"

    def _create_temperature_schedule(self, config, solver_parameters):
        range_multiplier = float(solver_parameters["g_range_multiplier"])
        if not math.isfinite(range_multiplier) or range_multiplier <= 1:
            raise ValueError("g_range_multiplier must be a finite number greater than 1")
        float32_max = float(np.finfo(np.float32).max)
        if config["T0"] > float32_max or config["T_min"] > float32_max:
            raise ValueError("T0 and T_min must fit in float32 for OpenCL")

        base_parameters = {
            key: value
            for key, value in solver_parameters.items()
            if key != "g_range_multiplier"
        }
        base_schedule = super()._create_temperature_schedule(
            config,
            base_parameters,
        )
        solver_parameters.update(base_parameters)

        g_min = float(solver_parameters["g"])
        g_max = g_min * range_multiplier
        if not math.isfinite(g_max) or g_max > float32_max:
            raise ValueError("The upper g bound does not fit in float32 for OpenCL")

        q_stuck = int(solver_parameters["Q_stuck"])
        q_grow = int(solver_parameters["Q_grow"])
        log_cycle_factor_max = (
            q_stuck * math.log(config["r"]) + q_grow * math.log(g_max)
        )
        cycle_temperature_factor_max = (
            math.inf
            if log_cycle_factor_max > math.log(np.finfo(np.float64).max)
            else math.exp(log_cycle_factor_max)
        )
        solver_parameters.update(
            {
                "g_range_multiplier": range_multiplier,
                "g_min": g_min,
                "g_max": g_max,
                "cycle_temperature_factor_min": base_schedule.cycle_temperature_factor,
                "cycle_temperature_factor_max": cycle_temperature_factor_max,
            }
        )

        self._chain_temperature_history = []
        self._chain_active_history = []
        self._chain_growth_events = []
        return _PerChainReheatTemperatureSchedule(
            r=config["r"],
            epsilon=float(solver_parameters["epsilon"]),
            q_stuck=q_stuck,
            q_grow=q_grow,
            g_min=g_min,
            g_max=g_max,
            max_reheats=int(solver_parameters["max_reheats"]),
            cycle_temperature_factor=base_schedule.cycle_temperature_factor,
            chain_count=config["K"],
            seed=config["seed"],
        )

    def _initial_temperature_state(self, config, schedule_state):
        return np.full(config["K"], config["T0"], dtype=np.float64)

    def _active_chain_mask(self, temperature_state, config):
        return np.asarray(temperature_state >= config["T_min"], dtype=bool)

    def _temperature_buffer_values(self, temperature_state):
        return temperature_state

    def _temperature_for_logging(self, temperature_state, active_mask):
        return float(np.mean(temperature_state[active_mask]))

    def _additional_kernel_buffers(self, config):
        return (self.ccb([config["T_min"]], np.float32),)

    def _advance_temperature(
        self,
        temperature,
        cur_mean,
        schedule_state,
        config,
        active_mask=None,
    ):
        return schedule_state.advance(temperature, cur_mean, active_mask)

    def _record_temperature_iteration(
        self,
        temperature_state,
        active_mask,
        schedule_details,
    ):
        self._chain_temperature_history.append(temperature_state.copy())
        self._chain_active_history.append(active_mask.copy())
        if schedule_details["reheat_triggered"]:
            self._chain_growth_events.append(
                schedule_details["event_growth_factors"].copy()
            )

    def _additional_npz_arrays(self) -> dict[str, np.ndarray]:
        chain_count = len(self._chain_temperature_history[0]) if self._chain_temperature_history else 0
        growth_events = (
            np.asarray(self._chain_growth_events, dtype=np.float64)
            if self._chain_growth_events
            else np.empty((0, chain_count), dtype=np.float64)
        )
        return {
            "chain_temperatures": np.asarray(
                self._chain_temperature_history,
                dtype=np.float64,
            ),
            "chain_active": np.asarray(
                self._chain_active_history,
                dtype=bool,
            ),
            "reheat_g_by_chain": growth_events,
        }


class TSP_solver_basket(AbstractTSPSolver):
    """Simulated annealing with adaptive weights for reversal-length baskets."""

    default_solver_parameters = {
        "B": 6,
        "initial_weight": 1.0,
        "improvement_bonus": 1.0,
        "decay": 0.95,
        "minimum_weight": 0.0,
    }

    @property
    def kernel_name(self) -> str:
        return "TSP_basket"

    def _solve(self, tsp_path, coords_flat, n_cities, config, solver_parameters):
        allowed_parameters = {
            "B",
            "initial_weight",
            "improvement_bonus",
            "decay",
            "minimum_weight",
        }
        unknown = set(solver_parameters) - allowed_parameters
        if unknown:
            raise TypeError(f"Unknown TSP_solver_basket parameters: {sorted(unknown)}")

        K = config["K"]
        N = n_cities
        basket_count = int(solver_parameters["B"])
        initial_weight = float(solver_parameters["initial_weight"])
        improvement_bonus = float(solver_parameters["improvement_bonus"])
        decay = float(solver_parameters["decay"])
        minimum_weight = float(solver_parameters["minimum_weight"])
        if basket_count != solver_parameters["B"]:
            raise ValueError("B must be an integer")
        if not 1 <= basket_count <= N - 2:
            raise ValueError(f"B must be between 1 and N-2 ({N - 2})")
        if not math.isfinite(initial_weight) or initial_weight <= 0:
            raise ValueError("initial_weight must be a positive finite number")
        if not math.isfinite(improvement_bonus) or improvement_bonus < 0:
            raise ValueError("improvement_bonus must be a non-negative finite number")
        if not math.isfinite(decay) or not 0 < decay <= 1:
            raise ValueError("decay must be in the range (0, 1]")
        if not math.isfinite(minimum_weight) or minimum_weight < 0:
            raise ValueError("minimum_weight must be a non-negative finite number")
        if minimum_weight > initial_weight:
            raise ValueError("minimum_weight must not exceed initial_weight")
        float32_max = np.finfo(np.float32).max
        if max(initial_weight, improvement_bonus, minimum_weight) > float32_max:
            raise ValueError("Weight parameters must fit in float32")

        init_tours_flat = self._init_tours(
            coords_flat,
            K,
            N,
            tsp_path=tsp_path,
            init_mode=config["init_mode"],
            seed=config["seed"],
        )
        rng = np.random.default_rng(config["seed"])
        rng_states_host = rng.integers(1, np.iinfo(np.uint32).max, size=K, dtype=np.uint32)
        weights_host = np.full(K * basket_count, initial_weight, dtype=np.float32)
        cur_lens_host = np.full(K, -1, dtype=np.int64)
        best_lens_host = np.full(K, np.iinfo(np.int64).max, dtype=np.int64)
        buffers = []

        try:
            coords_buf = self.ccb(coords_flat, np.float32)
            cur_tours_buf = self.cdb(init_tours_flat, np.uint16)
            best_tours_buf = self.cdb(init_tours_flat.copy(), np.uint16)
            cur_lens_buf = self.cdb(cur_lens_host, np.int64)
            best_lens_buf = self.cdb(best_lens_host, np.int64)
            rng_states_buf = self.cdb(rng_states_host, np.uint32)
            basket_weights_buf = self.cdb(weights_host, np.float32)
            buffers.extend(
                (
                    coords_buf,
                    cur_tours_buf,
                    best_tours_buf,
                    cur_lens_buf,
                    best_lens_buf,
                    rng_states_buf,
                    basket_weights_buf,
                )
            )

            local_size = config["local_size"]
            global_size = (
                (int(math.ceil(K / local_size) * local_size),)
                if local_size
                else (K,)
            )
            work_group_size = (local_size,) if local_size else None
            T = config["T0"]
            history = []

            while T >= config["T_min"]:
                self.tsp_kernel(
                    self.queue,
                    global_size,
                    work_group_size,
                    coords_buf,
                    cur_tours_buf,
                    best_tours_buf,
                    cur_lens_buf,
                    best_lens_buf,
                    rng_states_buf,
                    basket_weights_buf,
                    np.uint32(K),
                    np.uint32(N),
                    np.uint32(basket_count),
                    np.float32(T),
                    np.uint32(config["steps_per_temp"]),
                    np.float32(decay),
                    np.float32(improvement_bonus),
                    np.float32(minimum_weight),
                )
                cl.enqueue_copy(self.queue, cur_lens_host, cur_lens_buf)
                cl.enqueue_copy(self.queue, best_lens_host, best_lens_buf)
                self.queue.finish()

                best_global = int(best_lens_host.min())
                mean_cur = float(cur_lens_host.mean())
                gap_pct = (best_global - config["opt_length"]) / config["opt_length"] * 100.0
                history.append((T, mean_cur, best_global, gap_pct))
                self._log_temperature(T, mean_cur, best_global, gap_pct, config["console_logging"])
                T *= config["r"]

            best_chain = int(np.argmin(best_lens_host))
            all_best_tours = np.empty(K * N, dtype=np.uint16)
            cl.enqueue_copy(self.queue, all_best_tours, best_tours_buf)
            self.queue.finish()
            best_tour = all_best_tours[best_chain * N : (best_chain + 1) * N].copy()
            best_length = int(best_lens_host[best_chain])
            return best_tour, best_length, history
        finally:
            self.queue.finish()
            for buffer in buffers:
                buffer.release()

```

## plotting.py
```python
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
```

## kernel.cl
```opencl

inline uint xorshift32(uint* state) {
    uint x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

inline int rand_int_range(uint* state, int lo, int hi) {
    uint span = (uint)(hi - lo) + 1u;
    uint r = xorshift32(state);
    uint offset = (uint)(((ulong)r * (ulong)span) >> 32);
    return lo + (int)offset;
}

inline float rand_uniform01(uint* state) {
    uint r = xorshift32(state);
    return (float)(r >> 8) * (1.0f / 16777216.0f);
}

inline int dist_euc2d(global const float* coords, uint idx_a, uint idx_b) {
    float dx = coords[2u * idx_a] - coords[2u * idx_b];
    float dy = coords[2u * idx_a + 1u] - coords[2u * idx_b + 1u];
    return (int)(sqrt(dx * dx + dy * dy) + 0.5f); // round to the nearest integer
}

inline long calculate_total_length(global const float* coords,
                                   global const ushort* tour,
                                   uint N) {
    long total = 0;
    for (uint idx = 0; idx < N; ++idx) {
        uint u = (uint)tour[idx];
        uint v = (uint)tour[(idx + 1u < N) ? (idx + 1u) : 0u];
        total += (long)dist_euc2d(coords, u, v);
    }
    return total;
}

inline void reverse_segment(global ushort* tour, uint i, uint j) {
    while (i < j) {
        ushort tmp = tour[i];
        tour[i] = tour[j];
        tour[j] = tmp;
        ++i;
        --j;
    }
}

__kernel void TSP_basic(global const float* coords,   // 2 * N: [x0, y0, x1, y1, ...]
                        global ushort* cur_tours,    // K * N
                        global ushort* best_tours,   // K * N
                        global long* cur_lens,       // K
                        global long* best_lens,      // K
                        global const uint* K_buf,    // scalar buffer
                        global const uint* N_buf,    // scalar buffer
                        global uint* rng_states,     // K
                        global const float* temp_buf, // scalar buffer
                        global const uint* steps_buf // scalar buffer
) {
    uint gid = (uint)get_global_id(0);
    uint K = K_buf[0];
    uint N = N_buf[0];
    float temp = temp_buf[0];
    uint steps = steps_buf[0];
    if (gid >= K || N < 4u) {
        return;
    }

    uint state = rng_states[gid];
    if (state == 0u) {
        state = 0x9e3779b9u ^ (gid + 1u);
    }

    global ushort* cur_tour = cur_tours + (ulong)gid * (ulong)N;
    global ushort* best_tour = best_tours + (ulong)gid * (ulong)N;

    long cur_len = cur_lens[gid];
    long best_len = best_lens[gid];

    if (cur_len < 0) {
        cur_len = calculate_total_length(coords, cur_tour, N);
        best_len = cur_len;
        for (uint idx = 0; idx < N; ++idx) {
            best_tour[idx] = cur_tour[idx];
        }
    }

    for (uint s = 0; s < steps; ++s) {
        uint i = (uint)rand_int_range(&state, 0, (int)(N - 2u));
        uint max_len = (N - 1u) - i;
        if (max_len > N - 2u) {
            max_len = N - 2u;
        }
        uint seg_len = (uint)rand_int_range(&state, 1, (int)max_len);
        uint j = i + seg_len;

        uint prev_i = (i == 0u) ? (N - 1u) : (i - 1u);
        uint next_j = (j + 1u < N) ? (j + 1u) : 0u;

        uint A = (uint)cur_tour[prev_i];
        uint B = (uint)cur_tour[i];
        uint C = (uint)cur_tour[j];
        uint D = (uint)cur_tour[next_j];

        int old_edges = dist_euc2d(coords, A, B) + dist_euc2d(coords, C, D);
        int new_edges = dist_euc2d(coords, A, C) + dist_euc2d(coords, B, D);
        int delta = new_edges - old_edges;

        bool accept = false;
        if (delta <= 0) {
            accept = true;
        } else if (temp > 1e-9f) {
            float prob = exp(-(float)delta / temp);
            float r = rand_uniform01(&state);
            if (r < prob) {
                accept = true;
            }
        }

        if (accept) {
            reverse_segment(cur_tour, i, j);
            cur_len += (long)delta;

            if (cur_len < best_len) {
                best_len = cur_len;
                for (uint idx = 0; idx < N; ++idx) {
                    best_tour[idx] = cur_tour[idx];
                }
            }
        }
    }

    cur_lens[gid] = cur_len;
    best_lens[gid] = best_len;
    rng_states[gid] = state;
}

__kernel void TSP_reheating_random_g(global const float* coords,
                                    global ushort* cur_tours,
                                    global ushort* best_tours,
                                    global long* cur_lens,
                                    global long* best_lens,
                                    global const uint* K_buf,
                                    global const uint* N_buf,
                                    global uint* rng_states,
                                    global const float* temperature_by_chain,
                                    global const uint* steps_buf,
                                    global const float* T_min_buf) {
    uint gid = (uint)get_global_id(0);
    uint K = K_buf[0];
    if (gid >= K) {
        return;
    }

    uint N = N_buf[0];
    float temp = temperature_by_chain[gid];
    float T_min = T_min_buf[0];
    uint steps = steps_buf[0];
    if (N < 4u || temp < T_min) {
        return;
    }

    uint state = rng_states[gid];
    if (state == 0u) {
        state = 0x9e3779b9u ^ (gid + 1u);
    }

    global ushort* cur_tour = cur_tours + (ulong)gid * (ulong)N;
    global ushort* best_tour = best_tours + (ulong)gid * (ulong)N;
    long cur_len = cur_lens[gid];
    long best_len = best_lens[gid];

    if (cur_len < 0) {
        cur_len = calculate_total_length(coords, cur_tour, N);
        best_len = cur_len;
        for (uint idx = 0; idx < N; ++idx) {
            best_tour[idx] = cur_tour[idx];
        }
    }

    for (uint s = 0; s < steps; ++s) {
        uint i = (uint)rand_int_range(&state, 0, (int)(N - 2u));
        uint max_len = (N - 1u) - i;
        if (max_len > N - 2u) {
            max_len = N - 2u;
        }
        uint seg_len = (uint)rand_int_range(&state, 1, (int)max_len);
        uint j = i + seg_len;

        uint prev_i = (i == 0u) ? (N - 1u) : (i - 1u);
        uint next_j = (j + 1u < N) ? (j + 1u) : 0u;
        uint A = (uint)cur_tour[prev_i];
        uint B = (uint)cur_tour[i];
        uint C = (uint)cur_tour[j];
        uint D = (uint)cur_tour[next_j];

        int old_edges = dist_euc2d(coords, A, B) + dist_euc2d(coords, C, D);
        int new_edges = dist_euc2d(coords, A, C) + dist_euc2d(coords, B, D);
        int delta = new_edges - old_edges;

        bool accept = false;
        if (delta <= 0) {
            accept = true;
        } else if (temp > 1e-9f) {
            float probability = exp(-(float)delta / temp);
            accept = rand_uniform01(&state) < probability;
        }

        if (accept) {
            reverse_segment(cur_tour, i, j);
            cur_len += (long)delta;
            if (cur_len < best_len) {
                best_len = cur_len;
                for (uint idx = 0; idx < N; ++idx) {
                    best_tour[idx] = cur_tour[idx];
                }
            }
        }
    }

    cur_lens[gid] = cur_len;
    best_lens[gid] = best_len;
    rng_states[gid] = state;
}

__kernel void TSP_basket(global const float* coords,
                         global ushort* cur_tours,
                         global ushort* best_tours,
                         global long* cur_lens,
                         global long* best_lens,
                         global uint* rng_states,
                         global float* basket_weights,
                         uint K,
                         uint N,
                         uint B,
                         float temp,
                         uint steps,
                         float decay,
                         float improvement_bonus,
                         float minimum_weight) {
    uint gid = (uint)get_global_id(0);
    if (gid >= K || N < 4u || B == 0u) {
        return;
    }

    uint state = rng_states[gid];
    if (state == 0u) {
        state = 0x9e3779b9u ^ (gid + 1u);
    }

    global ushort* cur_tour = cur_tours + (ulong)gid * (ulong)N;
    global ushort* best_tour = best_tours + (ulong)gid * (ulong)N;
    global float* weights = basket_weights + (ulong)gid * (ulong)B;
    long cur_len = cur_lens[gid];
    long best_len = best_lens[gid];

    if (cur_len < 0) {
        cur_len = calculate_total_length(coords, cur_tour, N);
        best_len = cur_len;
        for (uint idx = 0; idx < N; ++idx) {
            best_tour[idx] = cur_tour[idx];
        }
    }

    uint max_segment = N - 2u;
    for (uint step = 0; step < steps; ++step) {
        float weight_total = 0.0f;
        for (uint basket = 0; basket < B; ++basket) {
            weight_total += weights[basket];
        }

        uint chosen_basket;
        if (weight_total > 0.0f) {
            float target = rand_uniform01(&state) * weight_total;
            float cumulative = 0.0f;
            chosen_basket = B - 1u;
            for (uint basket = 0; basket < B; ++basket) {
                cumulative += weights[basket];
                if (target < cumulative) {
                    chosen_basket = basket;
                    break;
                }
            }
        } else {
            chosen_basket = (uint)rand_int_range(&state, 0, (int)(B - 1u));
        }

        uint seg_min = 1u + (chosen_basket * max_segment) / B;
        uint seg_max = 1u + ((chosen_basket + 1u) * max_segment) / B - 1u;
        uint seg_len = (uint)rand_int_range(&state, (int)seg_min, (int)seg_max);
        uint i = (uint)rand_int_range(&state, 0, (int)(N - 1u - seg_len));
        uint j = i + seg_len;
        uint prev_i = (i == 0u) ? (N - 1u) : (i - 1u);
        uint next_j = (j + 1u < N) ? (j + 1u) : 0u;

        uint A = (uint)cur_tour[prev_i];
        uint city_b = (uint)cur_tour[i];
        uint city_c = (uint)cur_tour[j];
        uint D = (uint)cur_tour[next_j];
        int old_edges = dist_euc2d(coords, A, city_b) + dist_euc2d(coords, city_c, D);
        int new_edges = dist_euc2d(coords, A, city_c) + dist_euc2d(coords, city_b, D);
        int delta = new_edges - old_edges;

        bool accept = false;
        if (delta <= 0) {
            accept = true;
        } else if (temp > 1e-9f) {
            float probability = exp(-(float)delta / temp);
            accept = rand_uniform01(&state) < probability;
        }

        if (accept) {
            reverse_segment(cur_tour, i, j);
            cur_len += (long)delta;
            if (delta < 0) {
                weights[chosen_basket] += improvement_bonus;
            }
            if (cur_len < best_len) {
                best_len = cur_len;
                for (uint idx = 0; idx < N; ++idx) {
                    best_tour[idx] = cur_tour[idx];
                }
            }
        }
    }

    for (uint basket = 0; basket < B; ++basket) {
        float decayed = weights[basket] * decay;
        weights[basket] = fmax(decayed, minimum_weight);
    }

    cur_lens[gid] = cur_len;
    best_lens[gid] = best_len;
    rng_states[gid] = state;
}

inline int knn_pair_greater(int distance_a, uint city_a,
                            int distance_b, uint city_b) {
    return distance_a > distance_b ||
           (distance_a == distance_b && city_a > city_b);
}

inline int knn_pair_less(int distance_a, uint city_a,
                         int distance_b, uint city_b) {
    return distance_a < distance_b ||
           (distance_a == distance_b && city_a < city_b);
}

__kernel void build_knn(global const float* coords,
                        global const uint* N_buf,
                        global const uint* M_buf,
                        global ushort* knn,
                        global int* knn_distances) {
    uint city = (uint)get_global_id(0);
    uint N = N_buf[0];
    uint M = M_buf[0];
    if (city >= N || M == 0u || M >= N) {
        return;
    }

    ulong row_offset = (ulong)city * (ulong)M;
    uint heap_size = 0u;
    for (uint other = 0u; other < N; ++other) {
        if (other == city) {
            continue;
        }

        int candidate_distance = dist_euc2d(coords, city, other);
        ulong candidate_index = row_offset + (ulong)heap_size;
        if (heap_size < M) {
            knn[candidate_index] = (ushort)other;
            knn_distances[candidate_index] = candidate_distance;
            uint child = heap_size;
            ++heap_size;
            while (child > 0u) {
                uint parent = (child - 1u) / 2u;
                ulong child_index = row_offset + (ulong)child;
                ulong parent_index = row_offset + (ulong)parent;
                uint child_city = (uint)knn[child_index];
                uint parent_city = (uint)knn[parent_index];
                if (!knn_pair_greater(
                        knn_distances[child_index], child_city,
                        knn_distances[parent_index], parent_city)) {
                    break;
                }
                ushort city_tmp = knn[child_index];
                knn[child_index] = knn[parent_index];
                knn[parent_index] = city_tmp;
                int distance_tmp = knn_distances[child_index];
                knn_distances[child_index] = knn_distances[parent_index];
                knn_distances[parent_index] = distance_tmp;
                child = parent;
            }
        } else {
            ulong root_index = row_offset;
            uint root_city = (uint)knn[root_index];
            if (!knn_pair_less(
                    candidate_distance, other,
                    knn_distances[root_index], root_city)) {
                continue;
            }

            knn[root_index] = (ushort)other;
            knn_distances[root_index] = candidate_distance;
            uint parent = 0u;
            while (true) {
                uint left = 2u * parent + 1u;
                if (left >= M) {
                    break;
                }
                uint right = left + 1u;
                uint farther_child = left;
                ulong left_index = row_offset + (ulong)left;
                if (right < M) {
                    ulong right_index = row_offset + (ulong)right;
                    if (knn_pair_greater(
                            knn_distances[right_index],
                            (uint)knn[right_index],
                            knn_distances[left_index],
                            (uint)knn[left_index])) {
                        farther_child = right;
                    }
                }

                ulong parent_index = row_offset + (ulong)parent;
                ulong child_index = row_offset + (ulong)farther_child;
                if (!knn_pair_greater(
                        knn_distances[child_index], (uint)knn[child_index],
                        knn_distances[parent_index], (uint)knn[parent_index])) {
                    break;
                }
                ushort city_tmp = knn[child_index];
                knn[child_index] = knn[parent_index];
                knn[parent_index] = city_tmp;
                int distance_tmp = knn_distances[child_index];
                knn_distances[child_index] = knn_distances[parent_index];
                knn_distances[parent_index] = distance_tmp;
                parent = farther_child;
            }
        }
    }
}

__kernel void initialize_knn_positions(global const ushort* cur_tours,
                                       global ushort* positions,
                                       global const uint* K_buf,
                                       global const uint* N_buf) {
    ulong gid = (ulong)get_global_id(0);
    uint K = K_buf[0];
    uint N = N_buf[0];
    ulong total = (ulong)K * (ulong)N;
    if (gid >= total || N == 0u) {
        return;
    }

    uint chain = (uint)(gid / (ulong)N);
    uint index = (uint)(gid % (ulong)N);
    ulong chain_offset = (ulong)chain * (ulong)N;
    uint city = (uint)cur_tours[gid];
    positions[chain_offset + (ulong)city] = (ushort)index;
}

inline void reverse_knn_segment(global ushort* tour,
                                global ushort* positions,
                                uint N,
                                uint chain,
                                uint i,
                                uint j) {
    uint left = i;
    uint right = j;
    while (left < right) {
        ushort city_tmp = tour[left];
        tour[left] = tour[right];
        tour[right] = city_tmp;
        ++left;
        --right;
    }

    ulong chain_offset = (ulong)chain * (ulong)N;
    for (uint index = i; index <= j; ++index) {
        uint city = (uint)tour[index];
        positions[chain_offset + (ulong)city] = (ushort)index;
    }
}

__kernel void TSP_knn(global const float* coords,
                      global ushort* cur_tours,
                      global ushort* best_tours,
                      global long* cur_lens,
                      global long* best_lens,
                      global const uint* K_buf,
                      global const uint* N_buf,
                      global uint* rng_states,
                      global const float* temp_buf,
                      global const uint* steps_buf,
                      global const ushort* knn,
                      global ushort* positions,
                      global const uint* M_buf,
                      global const float* knn_probability_buf) {
    uint gid = (uint)get_global_id(0);
    uint K = K_buf[0];
    uint N = N_buf[0];
    uint M = M_buf[0];
    float temp = temp_buf[0];
    uint steps = steps_buf[0];
    float knn_probability = knn_probability_buf[0];
    if (gid >= K || N < 4u || M == 0u || M >= N) {
        return;
    }

    uint state = rng_states[gid];
    if (state == 0u) {
        state = 0x9e3779b9u ^ (gid + 1u);
    }

    ulong chain_offset = (ulong)gid * (ulong)N;
    global ushort* cur_tour = cur_tours + chain_offset;
    global ushort* best_tour = best_tours + chain_offset;
    global ushort* chain_positions = positions + chain_offset;
    long cur_len = cur_lens[gid];
    long best_len = best_lens[gid];
    if (cur_len < 0) {
        cur_len = calculate_total_length(coords, cur_tour, N);
        best_len = cur_len;
        for (uint index = 0u; index < N; ++index) {
            best_tour[index] = cur_tour[index];
        }
    }

    for (uint step = 0u; step < steps; ++step) {
        uint i;
        uint j;
        bool selected_knn_move = false;
        if (rand_uniform01(&state) < knn_probability) {
            uint idx_a = (uint)rand_int_range(&state, 0, (int)(N - 1u));
            uint city_a = (uint)cur_tour[idx_a];
            uint slot = (uint)rand_int_range(&state, 0, (int)(M - 1u));
            ulong neighbor_index = (ulong)city_a * (ulong)M + (ulong)slot;
            uint city_c = (uint)knn[neighbor_index];
            uint idx_c = (uint)chain_positions[city_c];
            uint position_gap = idx_a > idx_c ? idx_a - idx_c : idx_c - idx_a;
            if (position_gap > 1u && position_gap < N - 1u) {
                uint low = idx_a < idx_c ? idx_a : idx_c;
                uint high = idx_a < idx_c ? idx_c : idx_a;
                i = low + 1u;
                j = high;
                selected_knn_move = true;
            }
        }

        if (!selected_knn_move) {
            i = (uint)rand_int_range(&state, 0, (int)(N - 2u));
            uint max_segment = N - 1u - i;
            if (max_segment > N - 3u) {
                max_segment = N - 3u;
            }
            uint seg_len = (uint)rand_int_range(&state, 1, (int)max_segment);
            j = i + seg_len;
        }

        uint prev_i = i == 0u ? N - 1u : i - 1u;
        uint next_j = j + 1u < N ? j + 1u : 0u;
        uint city_a = (uint)cur_tour[prev_i];
        uint city_b = (uint)cur_tour[i];
        uint city_c = (uint)cur_tour[j];
        uint city_d = (uint)cur_tour[next_j];
        int old_edges = dist_euc2d(coords, city_a, city_b) +
                        dist_euc2d(coords, city_c, city_d);
        int new_edges = dist_euc2d(coords, city_a, city_c) +
                        dist_euc2d(coords, city_b, city_d);
        int delta = new_edges - old_edges;

        bool accept = delta <= 0;
        if (!accept && temp > 1e-9f) {
            accept = rand_uniform01(&state) < exp(-(float)delta / temp);
        }
        if (accept) {
            reverse_knn_segment(cur_tour, positions, N, gid, i, j);
            cur_len += (long)delta;
            if (cur_len < best_len) {
                best_len = cur_len;
                for (uint index = 0u; index < N; ++index) {
                    best_tour[index] = cur_tour[index];
                }
            }
        }
    }

    cur_lens[gid] = cur_len;
    best_lens[gid] = best_len;
    rng_states[gid] = state;
}

```

<div class="page"/>

# Description of the final method

The final method combines independent simulated-annealing chains, common
cooling and reheating control, GPU-based kNN search, and local 2-opt moves.
Each chain evolves independently, but temperature changes are synchronized
on the host. The start route for every chain is constructed using the nearest
neighbor heuristic.

## Host part

The host reads the problem data and creates `K` initial tours. For the best
EI8246 run, `K = 2000` and every chain was initialized with a nearest-neighbor
(NN) route. NN initialization can use different starting cities, which creates
diverse initial solutions while keeping the construction fast.

The host allocates the route, route-length and random-state data for all chains
and starts the temperature from `T0 = 7.0`. The cooling factor is `r = 0.991`,
and the minimum temperature is `T_min = 0.001`. For every temperature, the host
launches the GPU annealing kernel and gives each chain `2300` moves.

After each GPU launch, the host receives only the current and best lengths of
all chains. It calculates:

- the mean current length;
- the global chain-best length;
- the gap with respect to the reference optimum.

The host also controls reheating from the mean current length. If relative
improvement between consecutive temperature iterations does not exceed
`epsilon = 0.001` for `Q_stuck = 100` iterations, the run is considered
stagnant. The temperature is then increased for `Q_grow = 120` iterations.
The reheating factor of the best EI8246 run was
`g = 1.0075624055135244`. After reheating, the method returns to cooling with
`T *= r`. Reheating is stopped after `80` events.

The temperature remains common for all chains. At every iteration all chains
execute the same number of moves at the same temperature, after which the host
updates the common schedule. No individual chain has an independent temperature
and no routes are exchanged between chains.

## Device part

Before annealing, the device prepares an exact list of `M` nearest neighbors
for every city. For the best EI8246 run, `M = 32`. Each city row contains the
`32` closest other cities according to rounded Euclidean (`EUC_2D`) distance.
This list is built once on the GPU and then reused throughout the run.

The device also maintains, for every chain, a city-position array. It stores
the current route position of each city. This makes it possible to locate the
current position of a city in constant time instead of scanning the full route.

For each chain and at each step, the GPU performs one of two 2-opt moves.

### KNN-guided move

With probability `0.99`, the device:

1. chooses a random city position in the current route;
2. obtains the city at that position;
3. chooses one random city from its list of `32` nearest neighbors;
4. finds the chosen neighbor's position in the route;
5. defines a valid route segment whose boundaries are those two positions;
6. reverses this segment.

The kNN branch is useful because it tends to reconnect nearby cities and
produce more relevant local route changes.

### Random 2-opt move

With probability `0.01`, the device chooses an ordinary random route segment
and reverses it. This branch preserves global exploration and is also used
when a selected kNN pair does not define a valid reversal.

### Delta and acceptance

A reversal replaces two tour edges with two new edges. The device computes
the change in route length from only these four edges:

`delta = (new_edge_1 + new_edge_2) - (old_edge_1 + old_edge_2)`.

It does not calculate the complete route length for every move. The full length
is recalculated only when initializing a chain.

The move is accepted when `delta <= 0`. A positive `delta` is accepted with
Metropolis probability:

`P = exp(-delta / T)`.

If accepted, the reversed segment is written into the current route, the
current length is changed by `delta`, and the city-position array is updated
for every city in the segment. If the resulting route is better than that
chain's previous best, the current route becomes the chain's best route.

Each chain has an independent random sequence, while all chains use the same
common temperature and the same kNN table.

## End of the run

Cooling continues until `T` falls below `T_min`. The host then identifies the
chain with the shortest best tour and returns that tour. The best EI8246 route
had length `212822`, compared with the reference optimum `206171`, giving a gap
of `3.2260%`.

<div class="page"/>

# Best result
```
Solver: TSP_solver_knn
Input: ei8246.tsp
Started: 2026-12-03T06:01:53.104832+05:00
Runtime: 811.891 seconds
Computer: pop-os (Linux-7.1.5-76070105-generic-x86_64-with-glibc2.39)
OpenCL device: NVIDIA GeForce GTX 1050 Ti
Run parameters: {"K": 2000, "M": 32, "Q_grow": 120, "Q_stuck": 100, "T0": 7.0, "T_min": 0.001, "console_logging": true, "cycle_temperature_factor": 1.0000000000000029, "effective_M": 32, "epsilon": 0.001, "g": 1.0075624055135244, "g_mode": "automatic", "g_requested": null, "init_mode": "nn", "knn_probability": 0.99, "local_size": null, "max_reheats": 80, "opt_length": 206171.0, "r": 0.991, "seed": 42, "steps_per_temp": 2300}
Method: simulated annealing with EUC_2D distances and 2-opt reversal; delta is computed from the four changed edges.
Move selection: GPU-built kNN list with M=32 (requested 32); knn_probability=0.99.
Initialization: nn; 2000 independent chains; 2300 moves per temperature.
Cooling: T <- 0.991 * T, starting at 7, stopping below 0.001.
Stagnation: relative cur_mean improvement <= epsilon for Q_stuck consecutive cooling iterations.
Reheating: epsilon=0.001, Q_stuck=100, g=1.0075624055135244, Q_grow=120, max_reheats=80, cycle_factor=1.0000000000000029.
Final length: 212822
Optimal length: 206171
Gap: 3.2260%
```
<div class="page"/>
Shortened output (full version in directory `06-01-53_TSP_solver_knn`):

```
Temperature | Mean current length | Best length | Gap (%) | Relative improvement | Stuck | Heating | Triggered | Reheats | Grow remaining | Next temperature | Cycle factor
7 | 257981.89 | 254250 | 23.3200 | nan | 0 | False | False | 0 | 0 | 6.937 | 1
6.937 | 257580.09 | 253762 | 23.0833 | 0.00155747 | 0 | False | False | 0 | 0 | 6.87457 | 1
6.87457 | 257196.19 | 253291 | 22.8548 | 0.00149042 | 0 | False | False | 0 | 0 | 6.8127 | 1
6.8127 | 256828.48 | 252892 | 22.6613 | 0.0014297 | 0 | False | False | 0 | 0 | 6.75138 | 1
...
0.00104915 | 214458.05 | 212822 | 3.2260 | 2.33146e-09 | 100 | False | False | 80 | 0 | 0.00103971 | 1
0.00103971 | 214458.05 | 212822 | 3.2260 | 2.33146e-08 | 100 | False | False | 80 | 0 | 0.00103035 | 1
0.00103035 | 214458.04 | 212822 | 3.2260 | 3.26404e-08 | 100 | False | False | 80 | 0 | 0.00102108 | 1
0.00102108 | 214458.04 | 212822 | 3.2260 | 2.33146e-09 | 100 | False | False | 80 | 0 | 0.00101189 | 1
0.00101189 | 214458.04 | 212822 | 3.2260 | 1.86517e-08 | 100 | False | False | 80 | 0 | 0.00100278 | 1
0.00100278 | 214458.03 | 212822 | 3.2260 | 2.5646e-08 | 100 | False | False | 80 | 0 | 0.000993755 | 1
```

<div class="page"/>

# Graphs

![alt text](06-01-53_TSP_solver_knn/ei8246_TSP_solver_knn_2026-12-03_06-01-53_best_tour.png)

![alt text](06-01-53_TSP_solver_knn/ei8246_TSP_solver_knn_2026-12-03_06-01-53_length_vs_temperature.png)

<div class="page"/>

# Conclusion

The best run produced a route of length `212822`, compared with the reference
length `206171`, giving a gap of `3.2260%`. The final method combines two ideas
that were most effective in the experiments:

1. Host-controlled reheating raises the shared temperature after the mean
   current tour length becomes stagnant.
2. GPU-based kNN-guided 2-opt moves reverse segments that connect to a close
   neighbor, while random 2-opt moves retain global exploration.

The remaining gap is partly explained by the low probability of finding a
precise improving configuration close to the optimum. A promising further
improvement is a more selective move filter, for example checking edge crossings
or limiting candidates to combinations that can remove crossing edges.
