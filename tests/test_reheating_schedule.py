import math
import unittest

from main import (
    TSP_solver_basic,
    TSP_solver_basket,
    TSP_solver_reheating,
    _ReheatTemperatureSchedule,
    _automatic_reheat_growth_factor,
)


def make_schedule(
    *,
    q_stuck=2,
    q_grow=2,
    epsilon=0.01,
    max_reheats=5,
    r=0.5,
    g=1.2,
):
    cycle_factor = r**q_stuck * g**q_grow
    return _ReheatTemperatureSchedule(
        r=r,
        epsilon=epsilon,
        q_stuck=q_stuck,
        q_grow=q_grow,
        g=g,
        max_reheats=max_reheats,
        cycle_temperature_factor=cycle_factor,
    )


class ReheatTemperatureScheduleTests(unittest.TestCase):
    def test_relative_plateau_triggers_after_q_stuck_steps(self):
        schedule = make_schedule(q_stuck=2)

        first_temperature, first = schedule.advance(100.0, 1000.0)
        second_temperature, second = schedule.advance(first_temperature, 995.0)
        third_temperature, third = schedule.advance(second_temperature, 990.0)

        self.assertTrue(math.isnan(first["relative_improvement"]))
        self.assertEqual(second["stuck_count"], 1)
        self.assertFalse(second["reheat_triggered"])
        self.assertAlmostEqual(second["relative_improvement"], 0.005)
        self.assertEqual(third["stuck_count"], 2)
        self.assertTrue(third["reheat_triggered"])
        self.assertEqual(third["reheats_done"], 1)
        self.assertEqual(third["grow_steps_remaining"], 2)
        self.assertAlmostEqual(third_temperature, second_temperature * schedule.g)

    def test_significant_improvement_resets_plateau_counter(self):
        schedule = make_schedule(q_stuck=2)
        temperature = 100.0
        means = (1000.0, 995.0, 900.0, 899.0, 898.0)
        details = []

        for mean in means:
            temperature, row = schedule.advance(temperature, mean)
            details.append(row)

        self.assertEqual(details[1]["stuck_count"], 1)
        self.assertEqual(details[2]["stuck_count"], 0)
        self.assertEqual(details[3]["stuck_count"], 1)
        self.assertTrue(details[4]["reheat_triggered"])

    def test_heating_runs_for_exactly_q_grow_iterations(self):
        schedule = make_schedule(q_stuck=1, q_grow=3)
        temperature, _ = schedule.advance(100.0, 1000.0)
        temperature, trigger = schedule.advance(temperature, 1000.0)
        self.assertTrue(trigger["reheat_triggered"])

        heating_rows = []
        for _ in range(3):
            temperature, row = schedule.advance(temperature, 1000.0)
            heating_rows.append(row)

        self.assertTrue(all(row["is_reheating"] for row in heating_rows))
        self.assertEqual(
            [row["grow_steps_remaining"] for row in heating_rows],
            [2, 1, 0],
        )
        self.assertAlmostEqual(temperature, 100.0 * schedule.r**2 * schedule.g**3)

    def test_max_reheats_disables_further_triggers(self):
        schedule = make_schedule(q_stuck=1, q_grow=1, max_reheats=1)
        temperature, _ = schedule.advance(100.0, 1000.0)
        temperature, first_trigger = schedule.advance(temperature, 1000.0)
        temperature, _ = schedule.advance(temperature, 1000.0)
        _, after_limit = schedule.advance(temperature, 1000.0)

        self.assertTrue(first_trigger["reheat_triggered"])
        self.assertFalse(after_limit["reheat_triggered"])
        self.assertEqual(after_limit["reheats_done"], 1)

    def test_default_growth_factor_does_not_increase_cycle_temperature(self):
        for r in (0.95, 0.99, 0.999):
            g = _automatic_reheat_growth_factor(r, q_stuck=50, q_grow=3)
            self.assertGreater(g, 1.0)
            self.assertLessEqual(r**50 * g**3, 1.0 + 1e-12)

        self.assertAlmostEqual(
            _automatic_reheat_growth_factor(0.95, 50, 3),
            1.1 / 0.95,
        )

    def test_solver_inherits_only_from_basic_solver(self):
        self.assertTrue(issubclass(TSP_solver_reheating, TSP_solver_basic))
        self.assertFalse(issubclass(TSP_solver_reheating, TSP_solver_basket))

    def test_reheating_defaults_are_resolved_and_recorded(self):
        solver = TSP_solver_reheating.__new__(TSP_solver_reheating)
        parameters = dict(TSP_solver_reheating.default_solver_parameters)
        solver._create_temperature_schedule({"r": 0.95}, parameters)

        self.assertEqual(parameters["Q_stuck"], 50)
        self.assertEqual(parameters["Q_grow"], 3)
        self.assertEqual(parameters["max_reheats"], 5)
        self.assertEqual(parameters["g_mode"], "automatic")
        self.assertAlmostEqual(parameters["g"], 1.1 / 0.95)
        self.assertLessEqual(parameters["cycle_temperature_factor"], 1.0)


if __name__ == "__main__":
    unittest.main()
