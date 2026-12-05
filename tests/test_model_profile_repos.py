"""Declared-target registry lookups before any weights are downloaded.

These tests pin the repository-id resolution that ``oryn profile``, download
preflight and the serving default mount rely on.  A variant repository (the
official FP8 release, or a community quantization mirror) must never invent a
different profile: it resolves to the one declared target until its own
``config.json`` is inspected.
"""
import json
import unittest

from budian.model_profile import (
    QWEN4_35B_A3B, REPO_REGISTRY, TARGET_MODEL, describe, for_model_type,
    for_repo_id)


class RepoRegistryTests(unittest.TestCase):
    def test_base_repository_resolves(self):
        self.assertIs(for_repo_id('Qwen/Qwen4-35B-A3B'), TARGET_MODEL)

    def test_official_fp8_variant_resolves_to_the_same_profile(self):
        profile = for_repo_id('Qwen/Qwen4-35B-A3B-FP8')
        self.assertIs(profile, TARGET_MODEL)
        self.assertIn('Qwen/Qwen4-35B-A3B-FP8', REPO_REGISTRY)

    def test_unknown_variant_suffix_falls_back_to_the_base_repository(self):
        for repo in ('Qwen/Qwen4-35B-A3B-NVFP4', 'Qwen/Qwen4-35B-A3B-AWQ'):
            with self.subTest(repo=repo):
                self.assertIs(for_repo_id(repo), TARGET_MODEL)

    def test_unrelated_or_empty_repo_is_not_resolved(self):
        for repo in ('Qwen/Qwen3.5-27B', '', None, 3):
            with self.subTest(repo=repo):
                self.assertIsNone(for_repo_id(repo))

    def test_model_type_lookup_covers_text_and_multimodal_names(self):
        for name in ('qwen4_moe', 'qwen4_moe_text'):
            with self.subTest(name=name):
                self.assertIs(for_model_type(name), TARGET_MODEL)
        self.assertIsNone(for_model_type('qwen3_5_text'))

    def test_describe_is_json_safe_for_the_variant_lookup(self):
        payload = describe(for_repo_id('Qwen/Qwen4-35B-A3B-FP8'))
        json.dumps(payload)
        self.assertEqual(payload['model_type'], 'qwen4_moe')
        self.assertEqual(payload['native_context'], 1_048_576)
        self.assertEqual(payload['engine_defaults']['kv_cache_dtype'], 'nvfp4')


if __name__ == '__main__':
    unittest.main()
