"""Qwen4-35B-A3B native MTP mounting and the ``qwen4`` parser defaults.

These tests pin only what the checkpoint declares and what the installed engine
exposes: no GPU is required, and nothing here claims a forward-pass speedup.
"""
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

from budian.config import Config
from budian.protocol import resolve_protocol
from budian.speculation import plan, selection, source_family_support


MTP_TENSORS = ['mtp.fc.weight', 'mtp.norm.weight', 'mtp.pre_fc_norm_hidden.weight',
               'mtp.pre_fc_norm_embedding.weight', 'mtp.layers.0.self_attn.q_proj.weight',
               'mtp.layers.0.mlp.gate_proj.weight']
QWEN4_LAYER_TYPES = ['linear_attention', 'linear_attention', 'linear_attention', 'full_attention']


def write_safetensors(root, names):
    header = {name: {'dtype': 'BF16', 'shape': [1], 'data_offsets': [2 * i, 2 * i + 2]}
              for i, name in enumerate(names)}
    raw = json.dumps(header).encode()
    (root / 'model.safetensors').write_bytes(struct.pack('<Q', len(raw)) + raw + b'\0' * (2 * len(names)))


def qwen4_text(**overrides):
    text = {
        'model_type': 'qwen4_moe_text',
        'hidden_size': 2048, 'num_hidden_layers': 4,
        'num_attention_heads': 16, 'num_key_value_heads': 2, 'head_dim': 256,
        'max_position_embeddings': 1048576, 'vocab_size': 248320,
        'layer_types': list(QWEN4_LAYER_TYPES),
        'mtp_num_hidden_layers': 1,
        'mtp': {'hybrid': True, 'num_hidden_layers': 1, 'layer_types': ['full_attention']},
    }
    text.update(overrides)
    return text


def qwen4_checkpoint(root, *, family='qwen4_moe', text=None, tensors=None):
    text = qwen4_text() if text is None else text
    root.mkdir(parents=True, exist_ok=True)
    (root / 'config.json').write_text(json.dumps({
        'architectures': ['Qwen4MoeForConditionalGeneration'],
        'model_type': family, 'text_config': text}))
    write_safetensors(root, MTP_TENSORS if tensors is None else tensors)


def qwen4_config(root=None):
    config = Config()
    config.repository.path = str(root) if root is not None else ''
    return config


def fake_engine(root, *, registry_value='vllm.models.qwen4_exp', define_class=True,
                include_alias=True):
    models = root / 'model_executor/models'
    models.mkdir(parents=True, exist_ok=True)
    entries = [f"'Qwen4ExpMTP': ({registry_value!r}, 'Qwen4ExpMTP')"]
    if include_alias:
        # vLLM maps the HF architecture string to the Qwen4Exp implementation
        # class; the old snapshot lacks this alias, so this entry is the real
        # vLLM-main capability marker.
        entries.insert(0, f"'Qwen4MoeForConditionalGeneration': "
                          f"({registry_value!r}, 'Qwen4ExpForConditionalGeneration')")
    (models / 'registry.py').write_text("mapping = {" + ", ".join(entries) + "}\n")
    (root / 'config').mkdir(exist_ok=True)
    (root / 'config/speculative.py').write_text(
        "types = ('qwen4_exp', 'qwen4_exp_text', 'Qwen4ExpMTP', 'mtp')\n")
    if registry_value == 'qwen4_exp':
        package = models / 'qwen4_exp'
    else:
        package = root / 'models/qwen4_exp'
    (package / 'nvidia').mkdir(parents=True, exist_ok=True)
    (package / '__init__.py').write_text('')
    (package / 'nvidia/mtp.py').write_text(
        'class Qwen4ExpMTP:\n    pass\n' if define_class else 'class SomethingElse:\n    pass\n')


class Qwen4MtpTests(unittest.TestCase):
    def test_auto_mtp_mounts_declared_layer_with_profile_defaults(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            qwen4_checkpoint(root)
            config = qwen4_config(root)
            self.assertIsNone(config.mtp_draft_tokens)
            self.assertIsNone(config.mtp_index_share)
            self.assertTrue(config.mtp_adaptive_verification)
            with patch('budian.speculation.installed_family_support', return_value=True):
                result = plan(config, {})
            self.assertEqual(result['mode'], 'fixed')
            self.assertTrue(result['selection']['enabled'])
            self.assertEqual(result['selection']['family'], 'qwen4_moe')
            self.assertEqual(result['selection']['layers'], 1)
            self.assertTrue(result['selection']['hybrid_attention'])
            self.assertEqual(result['selection']['evidence'], 'structural_only_not_quality_or_speedup')
            self.assertEqual(result['speculative_config'], {
                'method': 'mtp', 'num_speculative_tokens': 3,
                'index_share_for_mtp_iteration': True})
            # Qwen4 auto mode keeps adaptive verification off and says why.
            self.assertEqual(result['adaptive_disabled'], 'qsa_pending_verification')
            self.assertNotIn('enable_adaptive_verification', result['speculative_config'])

    def test_fixed_mtp_does_not_require_the_adaptive_framework(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            qwen4_checkpoint(root)
            config = qwen4_config(root)
            with patch('budian.speculation.installed_family_support', return_value=True), \
                 patch('budian.speculation.installed_support', return_value=False):
                result = plan(config, {})
            # Fixed-depth MTP stays available; only adaptive verification is off.
            self.assertEqual(result['mode'], 'fixed')
            self.assertEqual(result['speculative_config']['num_speculative_tokens'], 3)
            self.assertEqual(result['adaptive_disabled'], 'qsa_pending_verification')

    def test_explicit_config_values_override_profile_defaults(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            qwen4_checkpoint(root)
            config = qwen4_config(root)
            config.mtp_draft_tokens = 2
            config.mtp_index_share = False
            with patch('budian.speculation.installed_family_support', return_value=True):
                result = plan(config, {})
            self.assertEqual(result['speculative_config'], {
                'method': 'mtp', 'num_speculative_tokens': 2,
                'index_share_for_mtp_iteration': False})
            self.assertEqual(result['adaptive_disabled'], 'qsa_pending_verification')

    def test_qwen4_adaptive_verification_is_unconditionally_off(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            qwen4_checkpoint(root)
            config = qwen4_config(root)
            # An explicit enable must not opt qwen4 in: QSA support is pending.
            config.mtp_enabled = True
            result = plan(config, {})
            self.assertEqual(result['mode'], 'fixed')
            self.assertEqual(result['speculative_config']['num_speculative_tokens'], 3)
            self.assertEqual(result['speculative_config']['index_share_for_mtp_iteration'], True)
            self.assertEqual(result['adaptive_disabled'], 'qsa_pending_verification')
            self.assertEqual(result['adaptive_note'],
                             'qwen4_does_not_participate_in_adaptive_verification')
            self.assertNotIn('enable_adaptive_verification', result['speculative_config'])
            # Legacy-compatible switch-off for every other family still works.
            config.mtp_enabled = False
            self.assertEqual(plan(config, {})['mode'], 'disabled')

    def test_nested_mtp_layer_fallback_and_missing_declarations(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            text = qwen4_text()
            text.pop('mtp_num_hidden_layers')
            qwen4_checkpoint(root, text=text)
            config = qwen4_config(root)
            with patch('budian.speculation.installed_family_support', return_value=True):
                result = plan(config, {})
            self.assertTrue(result['selection']['enabled'])
            self.assertEqual(result['selection']['layers'], 1)
            # Without either declaration the auto plan refuses to guess.
            text.pop('mtp')
            (root / 'config.json').write_text(json.dumps({
                'architectures': ['Qwen4MoeForConditionalGeneration'],
                'model_type': 'qwen4_moe', 'text_config': text}))
            with patch('budian.speculation.installed_family_support', return_value=True):
                result = plan(config, {})
            self.assertEqual(result['mode'], 'disabled')
            self.assertEqual(result['selection']['reason'], 'native_mtp_layer_count_not_declared')

    def test_auto_mtp_never_pretends_weights_or_engine_are_available(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            qwen4_checkpoint(root, tensors=['model.layers.0.self_attn.q_proj.weight'])
            config = qwen4_config(root)
            with patch('budian.speculation.installed_family_support', return_value=True):
                result = plan(config, {})
            self.assertEqual(result['mode'], 'disabled')
            self.assertIsNone(result['speculative_config'])
            self.assertEqual(result['selection']['reason'], 'native_mtp_weight_groups_missing')
            # Weights present but no installed loader for this family.
            qwen4_checkpoint(root)
            with patch('budian.speculation.installed_family_support', return_value=False):
                result = plan(config, {})
            self.assertEqual(result['mode'], 'disabled')
            self.assertEqual(result['selection']['reason'], 'inspected_model_mtp_loader_unavailable')
            # Nothing configured at all.
            self.assertEqual(selection(Config())['reason'], 'model_not_configured')

    def test_experimental_qwen4_exp_without_the_moe_alias_is_not_support(self):
        # The old snapshot (ecd1e125) ships vllm/models/qwen4_exp/ and
        # Qwen4ExpMTP, but it has no Qwen4MoeForConditionalGeneration alias and
        # no qwen4_moe config adapter, so it cannot load Qwen4-35B-A3B.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fake_engine(root, include_alias=False)
            self.assertFalse(source_family_support(root, 'qwen4_moe'))
            self.assertFalse(source_family_support(root, 'qwen4_moe_text'))

    def test_registry_package_path_probe_follows_the_installed_module_string(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fake_engine(root)
            self.assertTrue(source_family_support(root, 'qwen4_moe'))
            self.assertTrue(source_family_support(root, 'qwen4_moe_text'))
            # The package may also be registered with a relative module name.
            self.assertTrue(source_family_support(root, 'qwen4_moe'))
            # Missing class definition inside the package is not support.
            (root / 'models/qwen4_exp/nvidia/mtp.py').write_text('class SomethingElse:\n    pass\n')
            self.assertFalse(source_family_support(root, 'qwen4_moe'))
            # A registry entry without the family/class in speculative config is
            # not support either.
            fake_engine(root)
            (root / 'config/speculative.py').write_text("types = ('mtp',)\n")
            self.assertFalse(source_family_support(root, 'qwen4_moe'))
            # No registration at all.
            fake_engine(root)
            (root / 'model_executor/models/registry.py').write_text('# no mapping\n')
            self.assertFalse(source_family_support(root, 'qwen4_moe'))

    def test_relative_single_module_registration_is_still_resolved(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fake_engine(root, registry_value='qwen4_exp')
            self.assertTrue(source_family_support(root, 'qwen4_moe'))


class Qwen4ParserTests(unittest.TestCase):
    def test_local_qwen4_template_selects_qwen4_for_tools_and_reasoning(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            qwen4_checkpoint(root)
            (root / 'chat_template.jinja').write_text(
                '<tool_call>\n<function=get_weather>\n<parameter=city>\nBeijing\n'
                '</parameter>\n</function>\n</tool_call>\n'
                '<|im_start|>assistant\n<think\nchecking</think\nready<|im_end|>')
            result = resolve_protocol(qwen4_config(root))
            self.assertEqual(result['tool_call_parser'], 'qwen4')
            self.assertEqual(result['reasoning_parser'], 'qwen4')
            self.assertEqual(result['parser_source'], 'template_markers')
            self.assertEqual(result['parser_sources'], {'tool_call': 'template_markers',
                                                        'reasoning': 'template_markers'})
            self.assertEqual(result['warnings'], [])
            self.assertTrue(result['enable_auto_tool_choice'])
            self.assertIn('note', result)

    def test_named_target_without_weights_uses_profile_default_with_warning(self):
        config = Config()
        config.repository.repo_id = 'Qwen/Qwen4-35B-A3B'
        result = resolve_protocol(config)
        self.assertEqual(result['tool_call_parser'], 'qwen4')
        self.assertEqual(result['reasoning_parser'], 'qwen4')
        self.assertEqual(result['parser_source'], 'model_profile_default')
        self.assertIn('tool_parser_from_model_profile_default_without_template', result['warnings'])
        self.assertIn('reasoning_parser_from_model_profile_default_without_template', result['warnings'])

    def test_local_qwen4_checkpoint_without_template_uses_profile_default(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            qwen4_checkpoint(root)
            result = resolve_protocol(qwen4_config(root))
            self.assertEqual(result['tool_call_parser'], 'qwen4')
            self.assertEqual(result['reasoning_parser'], 'qwen4')
            self.assertEqual(result['parser_source'], 'model_profile_default')
            self.assertTrue(result['warnings'])

    def test_present_non_qwen4_template_does_not_fake_qwen4_parsers(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            qwen4_checkpoint(root)
            (root / 'chat_template.jinja').write_text('plain custom template without markers')
            result = resolve_protocol(qwen4_config(root))
            self.assertIsNone(result['tool_call_parser'])
            self.assertIsNone(result['reasoning_parser'])
            self.assertIsNone(result['parser_source'])
            self.assertEqual(result['warnings'], [])
            self.assertFalse(result['enable_auto_tool_choice'])

    def test_explicit_parser_override_wins_and_is_labelled(self):
        config = Config()
        config.repository.repo_id = 'Qwen/Qwen4-35B-A3B'
        config.tool_call_parser = 'custom_parser'
        result = resolve_protocol(config)
        self.assertEqual(result['tool_call_parser'], 'custom_parser')
        self.assertEqual(result['reasoning_parser'], 'qwen4')
        self.assertEqual(result['parser_sources']['tool_call'], 'explicit')
        self.assertEqual(result['parser_sources']['reasoning'], 'model_profile_default')
        self.assertEqual(result['parser_source'], 'mixed')
        config.reasoning_parser = None
        result = resolve_protocol(config)
        self.assertIsNone(result['reasoning_parser'])
        self.assertEqual(result['parser_source'], 'explicit')

    def test_non_qwen4_template_keeps_the_previous_parser_mapping(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'chat_template.jinja').write_text(
                '<think>reason</think><tool_call><function=name>')
            result = resolve_protocol(qwen4_config(root))
            self.assertEqual(result['tool_call_parser'], 'qwen3_coder')
            self.assertEqual(result['reasoning_parser'], 'qwen3')
            self.assertEqual(result['parser_source'], 'template_markers')


if __name__ == '__main__':
    unittest.main()
