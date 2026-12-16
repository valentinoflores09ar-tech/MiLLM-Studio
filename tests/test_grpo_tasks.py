import ast
import unittest

from millm_studio import grpo_tasks
from millm_studio.grpo_tasks import EVAL_TASKS, GRPO_TASKS, TRAIN_TASKS, CodingTask
from millm_studio.train_grpo import verify_python_solution


class TestGRPOTasksBenchmark(unittest.TestCase):
    def test_counts_and_tiers(self):
        self.assertEqual(len(GRPO_TASKS), 40)
        self.assertEqual(len(TRAIN_TASKS), 32)
        self.assertEqual(len(EVAL_TASKS), 8)

        for tier in (1, 2, 3, 4):
            self.assertEqual(
                sum(1 for t in GRPO_TASKS if t.difficulty == tier),
                10,
                f"Expected 10 tasks in tier {tier}",
            )
            self.assertEqual(
                sum(1 for t in TRAIN_TASKS if t.difficulty == tier),
                8,
                f"Expected 8 train tasks in tier {tier}",
            )
            self.assertEqual(
                sum(1 for t in EVAL_TASKS if t.difficulty == tier),
                2,
                f"Expected 2 eval tasks in tier {tier}",
            )

    def test_unique_names_and_disjoint_splits(self):
        all_names = [t.name for t in GRPO_TASKS]
        self.assertEqual(len(all_names), len(set(all_names)))

        train_names = {t.name for t in TRAIN_TASKS}
        eval_names = {t.name for t in EVAL_TASKS}
        self.assertEqual(len(train_names), 32)
        self.assertEqual(len(eval_names), 8)
        self.assertTrue(train_names.isdisjoint(eval_names))
        self.assertEqual(train_names | eval_names, set(all_names))

    def test_task_schema_and_pure_stdlib(self):
        with open(grpo_tasks.__file__, "r", encoding="utf-8") as f:
            tree = ast.parse(f.read())
        imported_modules = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported_modules.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported_modules.add(node.module.split(".")[0])
        self.assertNotIn("torch", imported_modules)

        for task in GRPO_TASKS:
            with self.subTest(task=task.name):
                self.assertIsInstance(task, CodingTask)
                self.assertIn(task.difficulty, (1, 2, 3, 4))
                self.assertTrue(task.prompt.strip())
                self.assertIn(task.name, task.prompt)
                self.assertGreaterEqual(len(task.tests), 3)
                self.assertLessEqual(len(task.tests), 4)
                for assertion in task.tests:
                    self.assertTrue(assertion.startswith("assert "))
                    self.assertNotIn("\n", assertion)

    def test_all_reference_solutions_pass_verifier(self):
        for task in GRPO_TASKS:
            with self.subTest(task=task.name):
                reward, passed, total, reason = verify_python_solution(
                    task.reference_solution,
                    task.tests,
                    timeout_s=3.0,
                )
                self.assertEqual(
                    (reward, passed, total, reason),
                    (1.0, len(task.tests), len(task.tests), "ok"),
                )


if __name__ == "__main__":
    unittest.main()
