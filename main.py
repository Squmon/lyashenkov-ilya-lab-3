import math
import numpy as np
import pyopencl as cl

mf = cl.mem_flags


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


def nearest_neighbor_tour(coords_flat: np.ndarray, start_city: int = 0) -> np.ndarray:
    """Строит начальный маршрут жадным алгоритмом ближайшего соседа (округление EUC_2D)."""
    n = len(coords_flat) // 2
    xs = coords_flat[0::2]
    ys = coords_flat[1::2]

    visited = np.zeros(n, dtype=bool)
    tour = np.empty(n, dtype=np.uint16)

    curr = start_city % n
    visited[curr] = True
    tour[0] = curr

    for step in range(1, n):
        dx = xs - xs[curr]
        dy = ys - ys[curr]
        dists = (np.sqrt(dx * dx + dy * dy) + 0.5).astype(np.int64)
        dists[visited] = np.iinfo(np.int64).max

        nxt = int(np.argmin(dists))
        visited[nxt] = True
        tour[step] = nxt
        curr = nxt

    return tour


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

    def _init_tours(self, coords_flat: np.ndarray, K: int, N: int, init_mode: str = "nn", seed: int = 42) -> np.ndarray:
        rng = np.random.default_rng(seed)
        tours = np.empty((K, N), dtype=np.uint16)

        if init_mode == "nn":
            for k in range(K):
                tours[k] = nearest_neighbor_tour(coords_flat, start_city=k % N)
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
        init_tours_flat = self._init_tours(coords_flat, K, N, init_mode=init_mode, seed=seed)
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
    # Пример на Western Sahara (wi29.tsp, оптимум 27603)
    best_tour, best_len, hist = solver(
        tsp_path="data/wi29.tsp",
        opt_length=27603,
        K=32,
        T0=50.0,
        T_min=0.05,
        r=0.95,
        steps_per_temp=500,
        init_mode="nn",
    )
    print("Final best length:", best_len)