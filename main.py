import hashlib
import math
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pyopencl as cl

mf = cl.mem_flags
NN_CACHE_DIR = Path(__file__).resolve().parent / ".cache"


def load_tsp_coords(tsp_path: str) -> np.ndarray:
    """Читает координаты (x, y) из файла формата TSPLIB / Waterloo (.tsp) -> float32[2*N]."""
    coords = []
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
                    x = float(parts[1])
                    y = float(parts[2])
                    coords.append((x, y))

    if not coords:
        raise ValueError(f"Не удалось прочитать координаты из {tsp_path}")

    return np.asarray(coords, dtype=np.float32).reshape(-1)


class _SpatialGrid:
    def __init__(self, coords_flat: np.ndarray) -> None:
        if len(coords_flat) % 2:
            raise ValueError("Координаты должны содержать пары x, y")

        self.xs = coords_flat[0::2]
        self.ys = coords_flat[1::2]
        self.n = len(self.xs)
        if self.n == 0 or not np.isfinite(coords_flat).all():
            raise ValueError("Координаты должны быть непустыми и конечными")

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
            raise RuntimeError("Не найден непосещенный город в пространственной сетке")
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
    """Строит точный жадный маршрут ближайшего соседа через пространственную сетку."""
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
        raise RuntimeError(f"Не удалось прочитать кэш NN {cache_path}") from exc

    if tours.ndim != 2 or tours.shape[1] != n or len(starts) != len(tours):
        raise RuntimeError(f"Некорректная структура кэша NN {cache_path}")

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
            raise RuntimeError(f"Некорректный маршрут в кэше NN {cache_path}")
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
    """Строит случайный допустимый маршрут (перестановку городов 0..n-1)."""
    return rng.permutation(np.arange(n, dtype=np.uint16))


class TSP_solver_basic:
    def __init__(self, path: str = "kernel.cl", device_index: int = 0) -> None:
        platforms = cl.get_platforms()
        if not platforms:
            raise RuntimeError("Не найдено ни одной платформы OpenCL")

        # Берём первое доступное устройство (на системе с GTX 1050 Ti обычно GPU)
        devices = []
        for p in platforms:
            devices.extend(p.get_devices())
        if not devices:
            raise RuntimeError("Не найдено ни одного устройства OpenCL")

        dev = devices[min(device_index, len(devices) - 1)]
        self.ctx = cl.Context([dev])
        self.queue = cl.CommandQueue(self.ctx)

        with open(path, "r", encoding="utf-8") as f:
            source = f.read()

        self.program = cl.Program(self.ctx, source).build()
        self.tsp_kernel = self.program.TSP_basic

    def ccb(self, array, dtype=None):  # constant / read-only buffer
        arr = np.asarray(array, dtype=dtype) if dtype is not None else np.asarray(array)
        return cl.Buffer(self.ctx, mf.COPY_HOST_PTR | mf.READ_ONLY, hostbuf=arr)

    def cdb(self, array, dtype=None):  # read/write buffer
        arr = np.asarray(array, dtype=dtype) if dtype is not None else np.asarray(array)
        return cl.Buffer(self.ctx, mf.COPY_HOST_PTR | mf.READ_WRITE, hostbuf=arr)

    def _init_tours(
        self,
        coords_flat: np.ndarray,
        K: int,
        N: int,
        tsp_path: str,
        init_mode: str = "nn",
        seed: int = 42,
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
            raise ValueError(f"Неизвестный режим инициализации: {init_mode}")

        return tours.reshape(-1)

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
    ):
        coords_flat = load_tsp_coords(tsp_path)
        N = len(coords_flat) // 2

        rng = np.random.default_rng(seed)
        init_tours_flat = self._init_tours(
            coords_flat,
            K,
            N,
            tsp_path=tsp_path,
            init_mode=init_mode,
            seed=seed,
        )
        rng_states_host = rng.integers(1, np.iinfo(np.uint32).max, size=K, dtype=np.uint32)

        cur_lens_host = np.full(K, -1, dtype=np.int64)
        best_lens_host = np.full(K, np.iinfo(np.int64).max, dtype=np.int64)

        # Буферы на устройстве
        coords_buf = self.ccb(coords_flat, np.float32)
        cur_tours_buf = self.cdb(init_tours_flat, np.uint16)
        best_tours_buf = self.cdb(init_tours_flat.copy(), np.uint16)
        cur_lens_buf = self.cdb(cur_lens_host, np.int64)
        best_lens_buf = self.cdb(best_lens_host, np.int64)
        rng_states_buf = self.cdb(rng_states_host, np.uint32)

        pK_buf = self.ccb([K], np.uint32)
        pN_buf = self.ccb([N], np.uint32)
        pSteps_buf = self.ccb([steps_per_temp], np.uint32)

        global_size = (int(math.ceil(K / (local_size or 64)) * (local_size or 64)),) if local_size else (K,)
        wg_size = (local_size,) if local_size else None

        T = float(T0)
        history = []

        while T >= T_min:
            pT_buf = self.ccb([T], np.float32)

            self.tsp_kernel(
                self.queue,
                global_size,
                wg_size,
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
            )

            cl.enqueue_copy(self.queue, cur_lens_host, cur_lens_buf)
            cl.enqueue_copy(self.queue, best_lens_host, best_lens_buf)
            self.queue.finish()
            pT_buf.release()

            best_global = int(best_lens_host.min())
            mean_cur = float(cur_lens_host.mean())
            gap_pct = (best_global - opt_length) / opt_length * 100.0

            history.append((T, mean_cur, best_global, gap_pct))
            print(f"T={T:8.4f} | cur_mean={mean_cur:10.1f} | best={best_global:9d} | gap={gap_pct:6.2f}%")

            T *= r

        # Забираем лучший маршрут победившей цепи
        best_chain = int(np.argmin(best_lens_host))
        all_best_tours = np.empty(K * N, dtype=np.uint16)
        cl.enqueue_copy(self.queue, all_best_tours, best_tours_buf)
        self.queue.finish()

        best_tour = all_best_tours[best_chain * N : (best_chain + 1) * N].copy()
        best_len = int(best_lens_host[best_chain])

        # Явно освобождаем буферы
        for buf in (
            coords_buf,
            cur_tours_buf,
            best_tours_buf,
            cur_lens_buf,
            best_lens_buf,
            rng_states_buf,
            pK_buf,
            pN_buf,
            pSteps_buf,
        ):
            buf.release()

        return best_tour, best_len, history


if __name__ == "__main__":
    solver = TSP_solver_basic(path="kernel.cl")
    best_tour, best_len, hist = solver(
        tsp_path="data/ei8246.tsp",
        opt_length=206_171,
        K=200,
        T0=2000.0,
        T_min=0.05,
        r=0.98,
        steps_per_temp=5000,
        init_mode="nn",
    )
    print("Final best length:", best_len)