# Copyright 2023–2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Tests for the FP8 trainer/rollout logprob parity options (fp8_dense_fake_quant, gdn_float32_compute, ...)."""

import unittest
from unittest import mock

from flax import nnx
from flax.linen import partitioning as nn_partitioning
import jax
import jax.numpy as jnp
import numpy as np

from maxtext.common.common_types import MODEL_MODE_TRAIN
from maxtext.configs import pyconfig
from maxtext.layers import moe
from maxtext.layers import quantizations
from maxtext.layers.initializers import nd_dense_init
from maxtext.models import qwen3
from tests.utils.test_helpers import get_test_config_path

_TINY_QWEN3_5 = {
    "model_name": "qwen3.5-35b-a3b",
    "override_model_config": True,
    "run_name": "fp8_rl_parity_test",
    "enable_checkpointing": False,
    "base_emb_dim": 32,
    "base_mlp_dim": 32,
    "base_moe_mlp_dim": 32,
    "base_num_query_heads": 4,
    "base_num_kv_heads": 1,
    "head_dim": 16,
    "vocab_size": 64,
    "num_experts": 4,
    "num_experts_per_tok": 2,
    "shared_experts": 1,
    "gdn_key_head_dim": 8,
    "gdn_value_head_dim": 8,
    "gdn_num_key_heads": 2,
    "gdn_num_value_heads": 4,
    "gdn_chunk_size": 4,
    "base_num_decoder_layers": 4,
    "num_decoder_layers": 4,
    "max_target_length": 8,
    "per_device_batch_size": 1.0,
    "use_mrope": False,
    "scan_layers": True,
    "attention": "dot_product",
    "dtype": "bfloat16",
    "weight_dtype": "float32",
}


def _config(**overrides):
  return pyconfig.initialize(["", get_test_config_path()], **{**_TINY_QWEN3_5, **overrides})


class Fp8FakeQuantConfigTest(unittest.TestCase):
  """`fp8_dense_fake_quant` / `gdn_float32_compute` config validation and quantization wiring."""

  def test_fp8_dense_fake_quant_rejects_incompatible_options(self):
    cases = {
        "quantization": {"quantization": "int8"},
        "use_qwix_quantization": {"use_qwix_quantization": True},
        "weight_dtype": {"weight_dtype": "float8_e4m3fn"},
        "weight_block_size": {"weight_block_size": 128},
        "shard_mode": {"shard_mode": "explicit"},
        "gdn_in_proj_kernel_order": {"gdn_in_proj_kernel_order": True},
        "gdn_fp8_projections": {"gdn_fp8_projections": True},
        "model_call_mode": {"model_call_mode": "inference"},
    }
    for name, overrides in cases.items():
      with self.subTest(name):
        with self.assertRaisesRegex(ValueError, f"fp8_dense_fake_quant=True .*{name}"):
          _config(fp8_dense_fake_quant=True, **overrides)
    self.assertTrue(_config(fp8_dense_fake_quant=True).fp8_dense_fake_quant)

  def test_gdn_float32_compute_requires_jax_gdn_block(self):
    with self.assertRaisesRegex(ValueError, "gdn_float32_compute=True requires a Gated Delta Net decoder_block"):
      pyconfig.initialize(["", get_test_config_path()], run_name="gdn_f32", gdn_float32_compute=True)
    with self.assertRaisesRegex(ValueError, "requires use_tokamax_gdn=False"):
      _config(gdn_float32_compute=True, use_tokamax_gdn=True)
    self.assertTrue(_config(gdn_float32_compute=True).gdn_float32_compute)

  def test_configure_quantization_fake_quant_is_train_only(self):
    config = _config(fp8_dense_fake_quant=True)
    quant = quantizations.configure_quantization(config)
    self.assertIsInstance(quant, quantizations.ServeFp8WeightQuantization)
    self.assertTrue(quant.fake_quant)
    self.assertIsNone(quantizations.configure_quantization(config, quant_mode_str="serve"))

  def test_routed_moe_drops_dense_fake_quant(self):
    config = _config(fp8_dense_fake_quant=True)
    layer = moe.RoutedMoE(
        config=config,
        num_experts=config.num_experts,
        num_experts_per_tok=config.num_experts_per_tok,
        mesh=None,
        kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
        kernel_axes=("embed", "mlp"),
        intermediate_dim=16,
        quant=quantizations.configure_quantization(config),
        rngs=nnx.Rngs(0),
    )
    self.assertIsNone(layer.quant)


class Qwen3ParityPrecisionTest(unittest.TestCase):
  """`gdn_float32_compute`, `norm_topk_prob` float32 routing weights and Qwen3-Next attention precision flags."""

  def _gdn_compute_dtypes(self, config):
    layer = qwen3.Qwen3NextGatedDeltaNet(config=config, dtype=jnp.bfloat16, model_mode=MODEL_MODE_TRAIN, rngs=nnx.Rngs(0))
    x = jax.random.normal(jax.random.PRNGKey(0), (1, 8, config.emb_dim), jnp.bfloat16)
    with mock.patch.object(qwen3, "jax_chunk_gated_delta_rule", wraps=qwen3.jax_chunk_gated_delta_rule) as spy:
      with nn_partitioning.axis_rules(config.logical_axis_rules):
        layer(x, model_mode=MODEL_MODE_TRAIN)
    return {call.kwargs["compute_dtype"] for call in spy.call_args_list}

  def test_gdn_float32_compute_only_changes_the_chunked_rule_dtype_when_on(self):
    self.assertEqual(self._gdn_compute_dtypes(_config()), {jnp.dtype("bfloat16")})
    self.assertEqual(self._gdn_compute_dtypes(_config(gdn_float32_compute=True)), {jnp.float32})

  def test_chunked_rule_float32_is_closer_to_the_float32_reference(self):
    rng = np.random.default_rng(0)
    shape = (1, 8, 2, 8)
    q, k, v = (jnp.asarray(rng.normal(size=shape).astype(np.float32)).astype(jnp.bfloat16) for _ in range(3))
    g = jnp.asarray(-np.abs(rng.normal(size=shape[:3])).astype(np.float32))
    beta = jnp.asarray(rng.uniform(0.1, 0.9, size=shape[:3]).astype(np.float32)).astype(jnp.bfloat16)
    kwargs = {"chunk_size": 4, "use_qk_norm_in_gdn": True}
    ref, _ = qwen3.jax_chunk_gated_delta_rule(
        q.astype(jnp.float32),
        k.astype(jnp.float32),
        v.astype(jnp.float32),
        g,
        beta.astype(jnp.float32),
        compute_dtype=jnp.float32,
        **kwargs,
    )
    out_bf16, _ = qwen3.jax_chunk_gated_delta_rule(q, k, v, g, beta, compute_dtype=jnp.bfloat16, **kwargs)
    out_f32, _ = qwen3.jax_chunk_gated_delta_rule(q, k, v, g, beta, compute_dtype=jnp.float32, **kwargs)
    self.assertEqual(out_f32.dtype, jnp.bfloat16)  # The output keeps the input dtype.

    def err(out):
      return float(jnp.max(jnp.abs(out.astype(jnp.float32) - ref.astype(jnp.float32))))

    self.assertLessEqual(err(out_f32), err(out_bf16))

  def test_norm_topk_prob_normalizes_routing_weights_in_float32(self):
    config = _config(norm_topk_prob=True)
    layer = moe.RoutedMoE(
        config=config,
        num_experts=config.num_experts,
        num_experts_per_tok=config.num_experts_per_tok,
        mesh=None,
        kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
        kernel_axes=("embed", "mlp"),
        intermediate_dim=16,
        dtype=jnp.bfloat16,
        rngs=nnx.Rngs(0),
    )
    logits = jax.random.normal(jax.random.PRNGKey(1), (2, 8, config.num_experts), jnp.float32)
    weights, indices = layer.get_topk(logits, None)
    top_logits = jnp.take_along_axis(logits, indices, axis=-1)
    probs = jax.nn.softmax(top_logits, axis=-1)  # float32, as HF.
    want = (probs / probs.sum(axis=-1, keepdims=True)).astype(jnp.bfloat16)
    self.assertEqual(weights.dtype, jnp.bfloat16)
    np.testing.assert_array_equal(np.asarray(weights, np.float32), np.asarray(want, np.float32))

  def test_full_attention_forwards_float32_precision_flags(self):
    for flag in (False, True):
      with self.subTest(float32_qk_product=flag, float32_logits=flag):
        config = _config(float32_qk_product=flag, float32_logits=flag)
        with nn_partitioning.axis_rules(config.logical_axis_rules):
          layer = qwen3.Qwen3NextFullAttention(
              config=config, mesh=None, model_mode=MODEL_MODE_TRAIN, layer_idx=3, rngs=nnx.Rngs(0)
          )
        self.assertEqual(layer.attention.float32_qk_product, flag)
        self.assertEqual(layer.attention.float32_logits, flag)


if __name__ == "__main__":
  unittest.main()
