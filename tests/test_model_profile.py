"""Shared model-profile contract: Qwen4-35B-A3B declared facts and validation.

These tests pin the facts that the other consumers (inspect/recommend/startup
summary) rely on: declared geometry, registry lookup and strict rejection of
inconsistent declarations.  Nothing here asserts a measured speed or memory
saving.
"""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from budian import model_profile
from budian.model_profile import (
    FULL_ATTENTION, LINEAR_ATTENTION, QWEN4_35B_A3B, TARGET_MODEL, describe,
    engine_support, for_model_type, for_repo_id, from_model_config, is_qwen4, resolve)

GIB = 2 ** 30

QWEN4_LAYER_TYPES = [LINEAR_ATTENTION, LINEAR_ATTENTION, LINEAR_ATTENTION, FULL_ATTENTION] * 10


def qwen4_declared_config():
    """The declared Qwen4-35B-A3B config family (docs/qwen4-model-facts.md §3.4)."""
    text = {
        'model_type': 'qwen4_moe_text',
        'hidden_size': 2048, 'num_hidden_layers': 40,
        'num_attention_heads': 16, 'num_key_value_heads': 2, 'head_dim': 256,
        'layer_types': list(QWEN4_LAYER_TYPES),
        'max_position_embeddings': 1048576, 'vocab_size': 248320,
        'num_experts': 256, 'num_experts_per_tok': 8,
        'moe_intermediate_size': 512, 'shared_expert_intermediate_size': 512,
        'mtp_num_hidden_layers': 1,
        'mtp': {'hybrid': True, 'layer_types': [FULL_ATTENTION], 'num_hidden_layers': 1,
                'rope_theta': 10000000},
        'linear_num_key_heads': 16, 'linear_key_head_dim': 128,
        'linear_num_value_heads': 32, 'linear_value_head_dim': 128,
        'linear_conv_kernel_dim': 4, 'mamba_ssm_dtype': 'float32',
        'indexer_budget': 2048, 'indexer_compress_ratio': 4,
        'indexer_head_dim': 128, 'indexer_kv_heads': 1, 'indexer_n_heads': 4,
        'rope_parameters': {'mrope_interleaved': True, 'mrope_section': [11, 11, 10],
                            'partial_rotary_factor': 0.25, 'rope_theta': 10000000,
                            'rope_type': 'default'},
    }
    return {'architectures': ['Qwen4MoeForConditionalGeneration'], 'model_type': 'qwen4_moe',
            'text_config': text,
            'vision_config': {'depth': 27, 'hidden_size': 1152, 'model_type': 'qwen4_moe_vision'}}


def dense_declared_config(**text_overrides):
    text = {'hidden_size': 64, 'num_hidden_layers': 2, 'num_attention_heads': 4,
            'num_key_value_heads': 2, 'head_dim': 16, 'max_position_embeddings': 1024,
            'vocab_size': 100}
    text.update(text_overrides)
    return {'architectures': ['DenseFixture'], 'model_type': 'dense_fixture', 'text_config': text}


class Qwen4FactsTests(unittest.TestCase):
    def test_target_model_is_the_declared_qwen4_moe_checkpoint(self):
        self.assertIs(TARGET_MODEL, QWEN4_35B_A3B)
        profile = TARGET_MODEL
        self.assertEqual(profile.name, 'Qwen4-35B-A3B')
        self.assertEqual(profile.repo_id, 'Qwen/Qwen4-35B-A3B')
        self.assertEqual(profile.model_type, 'qwen4_moe')
        self.assertEqual(profile.text_model_type, 'qwen4_moe_text')
        self.assertEqual(profile.architectures, ('Qwen4MoeForConditionalGeneration',))
        self.assertEqual(profile.declaration, 'checkpoint_config')
        self.assertIn('huggingface.co/Qwen/Qwen4-35B-A3B', profile.facts_source)

    def test_declared_text_geometry_matches_the_public_config(self):
        profile = TARGET_MODEL
        self.assertEqual(profile.hidden_size, 2048)
        self.assertEqual(profile.num_hidden_layers, 40)
        self.assertEqual(profile.num_attention_heads, 16)
        self.assertEqual(profile.num_key_value_heads, 2)
        self.assertEqual(profile.head_dim, 256)
        self.assertEqual(profile.max_position_embeddings, 1048576)
        self.assertEqual(profile.native_context, 1048576)
        self.assertEqual(profile.vocab_size, 248320)
        self.assertEqual(profile.partial_rotary_factor, 0.25)
        self.assertEqual(profile.rope_theta, 10000000)
        self.assertEqual(profile.mrope_sections, (11, 11, 10))

    def test_hybrid_attention_split_is_thirty_linear_ten_full(self):
        profile = TARGET_MODEL
        self.assertEqual(len(profile.layer_types), 40)
        self.assertEqual(profile.linear_attention_layers, 30)
        self.assertEqual(profile.full_attention_layers, 10)
        self.assertTrue(profile.hybrid)
        expected = ([LINEAR_ATTENTION] * 3 + [FULL_ATTENTION]) * 10
        self.assertEqual(list(profile.layer_types), expected)

    def test_moe_mtp_and_vision_facts(self):
        profile = TARGET_MODEL
        self.assertTrue(profile.moe)
        self.assertEqual(profile.num_experts, 256)
        self.assertEqual(profile.experts_per_token, 8)
        self.assertEqual(profile.moe_intermediate_size, 512)
        self.assertEqual(profile.shared_expert_intermediate_size, 512)
        self.assertEqual(profile.mtp_layers, 1)
        self.assertTrue(profile.mtp_hybrid)
        self.assertTrue(profile.vision)
        self.assertEqual(profile.vision_layers, 27)
        self.assertEqual(profile.vision_hidden_size, 1152)
        self.assertEqual(profile.linear_attention['mamba_ssm_dtype'], 'float32')
        self.assertEqual(profile.sparse_indexer['indexer_budget'], 2048)


class Qwen4GeometryTests(unittest.TestCase):
    def test_kv_geometry_counts_only_the_ten_full_attention_layers(self):
        geometry = TARGET_MODEL.kv_geometry(2)
        self.assertEqual(geometry['full_attention_layers'], 10)
        self.assertEqual(geometry['linear_attention_layers'], 30)
        # 2 (K+V) * 10 layers * 2 KV heads * 256 head_dim * 2 B (BF16)
        self.assertEqual(geometry['kv_bytes_per_token_per_sequence'], 20480)
        self.assertEqual(geometry['element_bytes'], 2)
        self.assertIn('excludes block/page padding', geometry['scope'])
        self.assertIn('recurrent state', geometry['scope'])

    def test_one_million_token_context_is_twenty_gib_of_bf16_kv(self):
        per_token = TARGET_MODEL.kv_geometry(2)['kv_bytes_per_token_per_sequence']
        self.assertAlmostEqual(per_token * 1048576 / GIB, 20.0, places=1)
        # The old 264K target from the previous dense model would be ~5.16 GiB.
        self.assertAlmostEqual(per_token * 270336 / GIB, 5.16, places=2)

    def test_kv_geometry_scales_with_declared_element_bytes(self):
        self.assertEqual(TARGET_MODEL.kv_geometry(1)['kv_bytes_per_token_per_sequence'], 10240)
        self.assertEqual(TARGET_MODEL.kv_geometry(4)['kv_bytes_per_token_per_sequence'], 40960)
        for bad in (0, -1, 1.5, True):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                TARGET_MODEL.kv_geometry(bad)

    def test_linear_state_is_a_fixed_per_sequence_estimate(self):
        state = TARGET_MODEL.linear_state_estimate()
        self.assertEqual(state['linear_attention_layers'], 30)
        self.assertEqual(state['element_bytes'], 4)  # declared mamba_ssm_dtype=float32
        self.assertEqual(state['conv_elements_per_layer'], 24576)
        self.assertEqual(state['recurrent_elements_per_layer'], 32 * 128 * 128)
        expected = 30 * ((2 * 16 * 128 + 32 * 128) * 3 + 32 * 128 * 128) * 4
        self.assertEqual(state['bytes_per_sequence'], expected)
        self.assertEqual(expected, 65863680)
        self.assertIn('estimate', state['scope'])

    def test_linear_state_is_none_when_fields_are_not_declared(self):
        profile = from_model_config(dense_declared_config())
        self.assertIsNone(profile.linear_state_estimate())


class RegistryTests(unittest.TestCase):
    def test_model_type_and_repo_registries_resolve_to_the_target(self):
        self.assertIs(for_model_type('qwen4_moe'), TARGET_MODEL)
        self.assertIs(for_model_type('qwen4_moe_text'), TARGET_MODEL)
        self.assertIs(for_repo_id('Qwen/Qwen4-35B-A3B'), TARGET_MODEL)
        self.assertIsNone(for_model_type('qwen3_moe'))
        self.assertIsNone(for_model_type(''))
        self.assertIsNone(for_repo_id('Qwen/Qwen4-other'))
        self.assertIsNone(for_repo_id(''))
        self.assertIsNone(for_repo_id(None))
        self.assertTrue(is_qwen4('qwen4_moe'))
        self.assertFalse(is_qwen4('qwen3_moe'))

    def test_as_dict_is_json_safe_and_includes_computed_layer_counts(self):
        value = TARGET_MODEL.as_dict()
        json.dumps(value)  # must be JSON serializable for CLI/API output
        self.assertEqual(value['hybrid'], True)
        self.assertEqual(value['full_attention_layers'], 10)
        self.assertEqual(value['linear_attention_layers'], 30)
        self.assertEqual(value['native_context'], 1048576)
        self.assertEqual(len(value['layer_types']), 40)
        self.assertEqual(value['engine']['kv_cache_dtype'], 'nvfp4')
        self.assertEqual(value['engine']['indexer_kv_dtype'], 'fp8')
        self.assertTrue(value['engine']['required_engine_commit'].startswith('937ab38'))
        self.assertEqual(value['engine']['engine_state'], 'upstream_main_only_not_in_released_tags')
        self.assertEqual(value['engine']['gpu_weight_bytes'], 39_700_000_000)
        self.assertEqual(value['engine']['host_ngram_bytes'], 20_500_000_000)

    def test_describe_reports_declared_geometry_and_engine_defaults(self):
        value = describe(TARGET_MODEL, kv_element_bytes=2)
        json.dumps(value)
        self.assertEqual(value['kv_geometry']['kv_bytes_per_token_per_sequence'], 20480)
        self.assertEqual(value['linear_state']['bytes_per_sequence'], 65863680)
        self.assertEqual(value['engine_defaults']['kv_cache_dtype'], 'nvfp4')
        self.assertEqual(value['engine_defaults']['required_engine_image'], 'vllm/vllm-openai:qwen4')


class StrictValidationTests(unittest.TestCase):
    def test_declared_qwen4_config_is_accepted(self):
        profile = from_model_config(qwen4_declared_config(), name='Qwen4-35B-A3B',
                                    repo_id='Qwen/Qwen4-35B-A3B')
        self.assertEqual(profile.linear_attention_layers, 30)
        self.assertEqual(profile.full_attention_layers, 10)
        self.assertTrue(profile.moe)
        self.assertTrue(profile.vision)
        self.assertEqual(profile.mtp_layers, 1)
        self.assertIsNotNone(profile.linear_state_estimate())

    def test_inconsistent_layer_types_are_rejected_not_guessed(self):
        config = qwen4_declared_config()
        config['text_config']['layer_types'][3] = 'sliding_attention'
        with self.assertRaisesRegex(ValueError, 'full_attention or linear_attention'):
            from_model_config(config)
        config = qwen4_declared_config()
        config['text_config']['layer_types'] = config['text_config']['layer_types'][:39]
        with self.assertRaisesRegex(ValueError, 'layer_types length'):
            from_model_config(config)

    def test_undeclared_or_impossible_fields_are_rejected(self):
        cases = {
            'hidden_size missing': lambda c: c['text_config'].pop('hidden_size'),
            'hidden_size zero': lambda c: c['text_config'].update(hidden_size=0),
            'hidden_size bool': lambda c: c['text_config'].update(hidden_size=True),
            'layers fractional': lambda c: c['text_config'].update(num_hidden_layers=40.5),
            'max context missing': lambda c: c['text_config'].pop('max_position_embeddings'),
            'vocab missing': lambda c: c['text_config'].pop('vocab_size'),
            'vision depth zero': lambda c: c['vision_config'].update(depth=0),
            'experts per token exceeds experts': lambda c: c['text_config'].update(num_experts_per_tok=300),
        }
        for label, mutate in cases.items():
            config = qwen4_declared_config()
            mutate(config)
            with self.subTest(label=label), self.assertRaises(ValueError):
                from_model_config(config)

    def test_head_dim_must_be_declared_or_derivable(self):
        config = dense_declared_config()
        config['text_config'].pop('head_dim')
        self.assertEqual(from_model_config(config).head_dim, 16)
        config = dense_declared_config(head_dim=None)
        del config['text_config']['head_dim']
        config['text_config'].update(hidden_size=65)
        with self.assertRaisesRegex(ValueError, 'head_dim is not declared'):
            from_model_config(config)

    def test_config_must_be_an_object(self):
        for bad in ([], 'text', {'text_config': []}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                from_model_config(bad)

    def test_dense_config_reports_no_hybrid_moe_or_vision(self):
        profile = from_model_config(dense_declared_config())
        self.assertFalse(profile.hybrid)
        self.assertFalse(profile.moe)
        self.assertFalse(profile.vision)
        self.assertEqual(profile.mtp_layers, 0)
        self.assertIsNone(profile.num_experts)
        with self.assertRaisesRegex(ValueError, 'layer types are not declared'):
            profile.kv_geometry(2)


class ResolveTests(unittest.TestCase):
    def test_resolve_keeps_recipe_defaults_but_not_the_constant_facts(self):
        resolved = resolve(qwen4_declared_config())
        self.assertIsNotNone(resolved)
        self.assertEqual(resolved.name, 'Qwen4-35B-A3B')
        self.assertEqual(resolved.repo_id, 'Qwen/Qwen4-35B-A3B')
        self.assertEqual(resolved.engine.kv_cache_dtype, 'nvfp4')
        self.assertTrue(resolved.hybrid)
        self.assertEqual(resolved.full_attention_layers, 10)
        # A user's declared 40 layers wins over the constant only through the
        # declared fields; a corrupt declaration falls back to the constant.
        corrupt = qwen4_declared_config()
        corrupt['text_config']['layer_types'] = [FULL_ATTENTION]
        fallback = resolve(corrupt)
        self.assertIsNotNone(fallback)
        self.assertEqual(fallback.num_hidden_layers, 40)
        self.assertEqual(fallback.engine.kv_cache_dtype, 'nvfp4')

    def test_resolve_returns_none_without_declared_text_config(self):
        self.assertIsNone(resolve(None))
        self.assertIsNone(resolve({}))
        self.assertIsNone(resolve({'model_type': 'qwen4_moe'}))
        self.assertIsNone(resolve({'text_config': 'not-an-object'}))

    def test_resolve_refuses_undeclared_geometry(self):
        report = {'model_type': 'dense_fixture', 'text_config': {'hidden_size': 16}}
        self.assertIsNone(resolve(report))


def write_qwen4_engine_checkout(root):
    """Synthesize the vLLM 1c6a23c qwen4 surface (registry alias + parsers)."""
    base = Path(root)
    registry = base / 'model_executor' / 'models' / 'registry.py'
    registry.parent.mkdir(parents=True, exist_ok=True)
    registry.write_text(
        'MODEL_REGISTRY = {\n'
        '    "Qwen4MoeForConditionalGeneration": ("vllm.models.qwen4_exp", "Qwen4ExpForConditionalGeneration"),\n'
        '    "Qwen4ExpMTP": ("vllm.models.qwen4_exp", "Qwen4ExpMTP"),\n'
        '}\n')
    (base / 'models' / 'qwen4_exp').mkdir(parents=True, exist_ok=True)
    config = base / 'transformers_utils' / 'config.py'
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text('if model_type == "qwen4_moe":\n    config_dict["model_type"] = "qwen4_exp"\n')
    for directory, module in (('tool_parsers', 'qwen4_engine_tool_parser'),
                              ('reasoning', 'qwen4_engine_reasoning_parser')):
        init = base / directory / '__init__.py'
        init.parent.mkdir(parents=True, exist_ok=True)
        init.write_text('REGISTRY = {"qwen4": ("%s", None)}\n' % module)


class EngineSupportTests(unittest.TestCase):
    def test_profile_without_engine_requirement_is_not_applicable(self):
        profile = from_model_config(dense_declared_config())
        with tempfile.TemporaryDirectory() as directory:
            self.assertIsNone(engine_support(profile, directory))

    def test_missing_engine_root_is_never_optimistic(self):
        with tempfile.TemporaryDirectory() as directory:
            missing = str(Path(directory) / 'no-such-vllm')
            support = engine_support(TARGET_MODEL, missing)
        self.assertFalse(support['provides_support'])
        self.assertEqual(support['reason'], 'engine_root_missing')
        self.assertEqual(support['required_commit'], TARGET_MODEL.engine.required_engine_commit)
        self.assertEqual(support['required_image'], 'vllm/vllm-openai:qwen4')

    def test_installed_checkout_provides_support_only_with_qwen4_moe_alias(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            support = engine_support(TARGET_MODEL, root)
            self.assertFalse(support['provides_support'])
            self.assertEqual(support['engine_state'], 'upstream_main_only_not_in_released_tags')
            # The experimental package directory exists in the pre-Qwen4-moe
            # snapshot (ecd1e125) too, so it must never count on its own.
            (root / 'models' / 'qwen4_exp').mkdir(parents=True)
            (root / 'model_executor' / 'models').mkdir(parents=True)
            (root / 'model_executor' / 'models' / 'registry.py').write_text(
                '"Qwen4ExpForCausalLM": ("vllm.models.qwen4_exp", "Qwen4ExpForCausalLM"),'
                ' "Qwen4ExpMTP": ("vllm.models.qwen4_exp", "Qwen4ExpMTP")\n')
            support = engine_support(TARGET_MODEL, root)
            self.assertFalse(support['provides_support'])
            self.assertEqual(support['reason'], 'qwen4_moe_alias_missing')
            self.assertIn('qwen4_moe_alias', support['missing'])
            write_qwen4_engine_checkout(root)
            support = engine_support(TARGET_MODEL, root)
            self.assertTrue(support['provides_support'])
            self.assertEqual(support['reason'], 'supported')
            self.assertEqual(support['missing'], [])
            self.assertTrue(support['checks']['tool_call_parser'])
            self.assertIn('model_executor/models/registry.py', support['checked_markers'])

    def test_nested_vllm_package_root_is_probed(self):
        with tempfile.TemporaryDirectory() as directory:
            write_qwen4_engine_checkout(Path(directory) / 'vllm')
            support = engine_support(TARGET_MODEL, directory)
        self.assertTrue(support['provides_support'])


if __name__ == '__main__':
    unittest.main()
