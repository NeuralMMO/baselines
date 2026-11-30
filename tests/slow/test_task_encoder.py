import random
import tempfile
import unittest
from pathlib import Path

import pytest

import curriculum_generation.manual_curriculum
from curriculum_generation.task_encoder import TaskEncoder

pytestmark = pytest.mark.slow

LLM_CHECKPOINT = "deepseek-ai/deepseek-coder-1.3b-instruct"

# NOTE: different LLMs will give different embedding dimensions


class TestTaskEncoder(unittest.TestCase):
	def setUp(self):
		self._tmp = tempfile.TemporaryDirectory()
		self.tmp_path = Path(self._tmp.name)

	def tearDown(self):
		self._tmp.cleanup()

	@classmethod
	def setUpClass(cls):
		cls.task_encoder = TaskEncoder(
			LLM_CHECKPOINT, curriculum_generation.manual_curriculum, batch_size=4
		)

	@classmethod
	def tearDownClass(cls):
		cls.task_encoder.close()

	def test_embed_dim(self):
		# The embedding dimension depends on the LLM checkpoint, so we only check
		# that it is a positive, consistent value
		embed_dim = self.task_encoder.embed_dim
		self.assertIsInstance(embed_dim, int)
		self.assertGreater(embed_dim, 0)
		sample = self.task_encoder.get_task_embedding(
			curriculum_generation.manual_curriculum.curriculum[:1]
		)
		self.assertEqual(len(sample[0].embedding), embed_dim)

	def test_task_encoder_api(self):
		# Write into pytest's temp dir so the test never overwrites the real
		# curriculum pickle used by training.
		save_to_file = str(self.tmp_path / "curriculum_with_embedding.pkl")
		task_spec_with_embedding = self.task_encoder.get_task_embedding(
			curriculum_generation.manual_curriculum.curriculum, save_to_file=save_to_file
		)

		for single_spec in task_spec_with_embedding:
			self.assertFalse(sum(single_spec.embedding) == 0)

	def test_get_task_deps_src(self):
		custom_fn = curriculum_generation.manual_curriculum.PracticeInventoryManagement
		fn_src, deps_src = self.task_encoder._get_task_deps_src(custom_fn)

		# Normalize indentation (the repo uses tabs; older versions used spaces)
		def normalize(src):
			return src.expandtabs(4).replace(" ", "")

		self.assertEqual(
			normalize(fn_src),
			normalize(
				"def PracticeInventoryManagement(gs, subject, space, num_tick):\n"
				"return InventorySpaceGE(gs, subject, space) * TickGE(gs, subject, num_tick)\n"
			),
		)
		self.assertTrue("def InventorySpaceGE(" in deps_src)
		self.assertTrue("def TickGE(" in deps_src)

	def test_contruct_prompt(self):
		single_spec = random.choice(curriculum_generation.manual_curriculum.curriculum)
		prompt = self.task_encoder._construct_prompt(
			single_spec.reward_to, single_spec.eval_fn, single_spec.eval_fn_kwargs
		)
		print(prompt)


if __name__ == "__main__":
	unittest.main()
