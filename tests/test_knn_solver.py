import contextlib
import io
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pyopencl as cl

from solvers import (
    TSP_solver_knn,
    TSP_solver_reheating,
    TSP_solver_reheating_random_g,
    load_tsp_coords,
)


class KnnSolverTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.solver = TSP_solver_knn(path="kernel.cl")

    def test_inherits_scalar_reheating_and_uses_shared_temperature(self):
        self.assertEqual(TSP_solver_knn.__bases__, (TSP_solver_reheating,))
        self.assertFalse(issubclass(TSP_solver_knn, TSP_solver_reheating_random_g))
        self.assertEqual(
            self.solver._initial_temperature_state({"T0": 12.0}, None),
            12.0,
        )
        self.assertEqual(
            self.solver._temperature_buffer_values(12.0).shape,
            (1,),
        )

    def test_knn_parameters_are_validated(self):
        params = dict(TSP_solver_knn.default_solver_parameters)
        params.update({"M": 4, "knn_probability": 0.6})
        self.solver._create_temperature_schedule({"r": 0.95}, params)
        self.assertEqual(params["M"], 4)
        self.assertEqual(params["knn_probability"], 0.6)

        for invalid_m in (0, -1, 1.5, True):
            invalid = dict(TSP_solver_knn.default_solver_parameters)
            invalid["M"] = invalid_m
            with self.subTest(M=invalid_m), self.assertRaises(ValueError):
                self.solver._create_temperature_schedule({"r": 0.95}, invalid)

        for probability in (-0.1, 1.1, math.inf):
            invalid = dict(TSP_solver_knn.default_solver_parameters)
            invalid["knn_probability"] = probability
            with self.subTest(knn_probability=probability), self.assertRaises(ValueError):
                self.solver._create_temperature_schedule({"r": 0.95}, invalid)

    def test_gpu_builds_exact_neighbors_and_keeps_positions_consistent(self):
        coordinates = np.asarray(
            [0, 0, 2, 0, 3, 2, 2, 4, 0, 4, -1, 2],
            dtype=np.float32,
        )
        n_cities = coordinates.size // 2
        chain_count = 2
        neighbor_count = 3
        tours = np.asarray(
            [
                [0, 1, 2, 3, 4, 5],
                [5, 3, 1, 4, 0, 2],
            ],
            dtype=np.uint16,
        )
        buffers = []
        queue = self.solver.queue
        try:
            coords_buf = self.solver.ccb(coordinates, np.float32)
            buffers.append(coords_buf)
            pN_buf = self.solver.ccb([n_cities], np.uint32)
            buffers.append(pN_buf)
            pK_buf = self.solver.ccb([chain_count], np.uint32)
            buffers.append(pK_buf)
            pM_buf = self.solver.ccb([neighbor_count], np.uint32)
            buffers.append(pM_buf)
            knn_buf = self.solver.cdb(
                np.zeros(n_cities * neighbor_count, dtype=np.uint16),
                np.uint16,
            )
            buffers.append(knn_buf)
            distances_buf = self.solver.cdb(
                np.zeros(n_cities * neighbor_count, dtype=np.int32),
                np.int32,
            )
            buffers.append(distances_buf)
            cur_tours_buf = self.solver.cdb(tours.reshape(-1), np.uint16)
            buffers.append(cur_tours_buf)
            positions_buf = self.solver.cdb(
                np.zeros(chain_count * n_cities, dtype=np.uint16),
                np.uint16,
            )
            buffers.append(positions_buf)

            self.solver.program.build_knn(
                queue,
                (n_cities,),
                None,
                coords_buf,
                pN_buf,
                pM_buf,
                knn_buf,
                distances_buf,
            )
            self.solver.program.initialize_knn_positions(
                queue,
                (chain_count * n_cities,),
                None,
                cur_tours_buf,
                positions_buf,
                pK_buf,
                pN_buf,
            )
            queue.finish()

            actual_knn = np.empty(n_cities * neighbor_count, dtype=np.uint16)
            positions = np.empty(chain_count * n_cities, dtype=np.uint16)
            cl.enqueue_copy(queue, actual_knn, knn_buf)
            cl.enqueue_copy(queue, positions, positions_buf)
            queue.finish()

            points = coordinates.reshape(-1, 2)
            for city in range(n_cities):
                expected = {
                    other
                    for _, other in sorted(
                        (
                            int(math.floor(np.linalg.norm(points[city] - points[other]) + 0.5)),
                            other,
                        )
                        for other in range(n_cities)
                        if other != city
                    )[:neighbor_count]
                }
                actual = set(
                    actual_knn[city * neighbor_count : (city + 1) * neighbor_count]
                    .astype(int)
                    .tolist()
                )
                self.assertEqual(actual, expected)
                self.assertNotIn(city, actual)
                self.assertEqual(len(actual), neighbor_count)

            for chain, tour in enumerate(tours):
                position_map = positions[
                    chain * n_cities : (chain + 1) * n_cities
                ]
                for index, city in enumerate(tour):
                    self.assertEqual(position_map[int(city)], index)

            best_tours_buf = self.solver.cdb(tours.reshape(-1), np.uint16)
            buffers.append(best_tours_buf)
            cur_lens_buf = self.solver.cdb(
                np.full(chain_count, -1, dtype=np.int64),
                np.int64,
            )
            buffers.append(cur_lens_buf)
            best_lens_buf = self.solver.cdb(
                np.full(chain_count, np.iinfo(np.int64).max, dtype=np.int64),
                np.int64,
            )
            buffers.append(best_lens_buf)
            rng_states_buf = self.solver.cdb(
                np.asarray([17, 91], dtype=np.uint32),
                np.uint32,
            )
            buffers.append(rng_states_buf)
            temp_buf = self.solver.ccb([1000.0], np.float32)
            buffers.append(temp_buf)
            steps_buf = self.solver.ccb([300], np.uint32)
            buffers.append(steps_buf)
            probability_buf = self.solver.ccb([1.0], np.float32)
            buffers.append(probability_buf)

            self.solver.tsp_kernel(
                queue,
                (chain_count,),
                None,
                coords_buf,
                cur_tours_buf,
                best_tours_buf,
                cur_lens_buf,
                best_lens_buf,
                pK_buf,
                pN_buf,
                rng_states_buf,
                temp_buf,
                steps_buf,
                knn_buf,
                positions_buf,
                pM_buf,
                probability_buf,
            )
            updated_tours = np.empty(chain_count * n_cities, dtype=np.uint16)
            updated_positions = np.empty(chain_count * n_cities, dtype=np.uint16)
            current_lengths = np.empty(chain_count, dtype=np.int64)
            best_lengths = np.empty(chain_count, dtype=np.int64)
            cl.enqueue_copy(queue, updated_tours, cur_tours_buf)
            cl.enqueue_copy(queue, updated_positions, positions_buf)
            cl.enqueue_copy(queue, current_lengths, cur_lens_buf)
            cl.enqueue_copy(queue, best_lengths, best_lens_buf)
            queue.finish()

            updated_tours = updated_tours.reshape(chain_count, n_cities)
            updated_positions = updated_positions.reshape(chain_count, n_cities)
            best_tours = np.empty(chain_count * n_cities, dtype=np.uint16)
            cl.enqueue_copy(queue, best_tours, best_tours_buf)
            queue.finish()
            best_tours = best_tours.reshape(chain_count, n_cities)

            def rounded_route_length(route):
                return sum(
                    int(
                        math.floor(
                            np.linalg.norm(points[int(a)] - points[int(b)]) + 0.5
                        )
                    )
                    for a, b in zip(route, np.roll(route, -1))
                )

            for chain, route in enumerate(updated_tours):
                self.assertEqual(sorted(route.tolist()), list(range(n_cities)))
                for index, city in enumerate(route):
                    self.assertEqual(updated_positions[chain, int(city)], index)
                self.assertEqual(rounded_route_length(route), current_lengths[chain])
                self.assertEqual(
                    rounded_route_length(best_tours[chain]),
                    best_lengths[chain],
                )
                self.assertLessEqual(best_lengths[chain], current_lengths[chain])
        finally:
            queue.finish()
            for buffer in buffers:
                buffer.release()

    def test_short_run_caps_m_and_persists_shared_reheat_logs(self):
        with tempfile.TemporaryDirectory() as output_dir:
            solver = TSP_solver_knn(path="kernel.cl", output_dir=output_dir)
            with contextlib.redirect_stdout(io.StringIO()):
                tour, best_length, history = solver(
                    "data/wi29.tsp",
                    27603,
                    K=2,
                    T0=2.0,
                    T_min=1.0,
                    r=0.5,
                    steps_per_temp=2,
                    seed=7,
                    console_logging=False,
                    M=32,
                    knn_probability=0.875,
                    epsilon=1e6,
                    Q_stuck=1,
                    Q_grow=1,
                    g=1.1,
                    max_reheats=1,
                )

            run_dir = next(Path(output_dir).rglob("*_TSP_solver_knn"))
            archive_path = next(run_dir.glob("*.npz"))
            with np.load(archive_path, allow_pickle=False) as archive:
                logs = archive["logs"].copy()
                archived_solution = archive["solution"].copy()
                metadata = json.loads(str(archive["metadata_json"]))
            self.assertEqual(metadata["run_parameters"]["M"], 32)
            self.assertEqual(metadata["run_parameters"]["effective_M"], 28)
            self.assertEqual(metadata["run_parameters"]["knn_probability"], 0.875)
            self.assertEqual(metadata["solver_class"], "TSP_solver_knn")
            self.assertEqual(int(logs["reheat_triggered"].sum()), 1)
            self.assertTrue(all(len(row) == 4 for row in history))
            self.assertEqual(
                solver.load_solution(run_dir.parent).tolist(),
                archived_solution.tolist(),
            )

            coordinates = load_tsp_coords("data/wi29.tsp").reshape(-1, 2)
            actual_length = sum(
                int(math.floor(np.linalg.norm(coordinates[a] - coordinates[b]) + 0.5))
                for a, b in zip(tour, np.roll(tour, -1))
            )
            self.assertEqual(actual_length, best_length)


if __name__ == "__main__":
    unittest.main()
