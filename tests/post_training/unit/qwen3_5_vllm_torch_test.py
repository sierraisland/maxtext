# Copyright 2026 Google LLC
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

"""Tests for the qwen3_5 -> vllm_torch (vllm-torchtpu) weight layout, bf16 and FP4 routed experts."""

import sys
import unittest

from flax import nnx
from flax.linen import partitioning as nn_partitioning
from flax.traverse_util import flatten_dict
import jax
import jax.numpy as jnp
from jax.sharding import Mesh
import numpy as np

from maxtext.common import common_types as ctypes
from maxtext.configs import pyconfig
from maxtext.integration.tunix.weight_mapping import qwen3_5_vllm_torch
from maxtext.layers import quantizations
from maxtext.utils import maxtext_utils
from maxtext.utils import maxtext_utils_nnx
from maxtext.utils import model_creation_utils
from tests.utils.test_helpers import get_test_config_path

NUM_EXPERTS = 4
EMB = 64
MOE_DIM = 64  # Not a multiple of 128: exercises vllm-torchtpu's [gate | pad | up | pad] padding.
MOE_DIM_ALIGNED = 128
_ROUTED = "mlp.experts.routed_experts."
NUM_LAYERS = 4


def _vllm_torchtpu_quantize_to_native_fp4_kmajor(w, block):
  """Verbatim copy of vllm_torchtpu.layers.core.fused_moe_gmm.quantize_to_native_fp4_kmajor(pack=False)."""
  size_k = w.shape[-2]
  num_blocks = size_k // block
  blocked = w.astype(jnp.float32).reshape(*w.shape[:-2], num_blocks, block, w.shape[-1])
  fp4_max = float(jnp.finfo(jnp.float4_e2m1fn).max)
  abs_max = jnp.max(jnp.abs(blocked), axis=-2, keepdims=True)
  scale = abs_max / fp4_max
  scale_inv = jnp.where(scale == 0, 0.0, 1.0 / scale)
  quantized = jnp.clip(blocked * scale_inv, -fp4_max, fp4_max).astype(jnp.float4_e2m1fn)
  quantized = quantized.reshape(*w.shape[:-2], size_k, w.shape[-1])
  return quantized, scale.astype(jnp.float32)


def _vllm_torchtpu_pad_w13_w2(w13_nk, w2_nk):
  """vllm-torchtpu's `_quantize_and_format_single_moe_weight` padding, on vLLM's [E, N, K] layouts."""
  half = w13_nk.shape[1] // 2
  aligned = (half + 127) // 128 * 128
  pad = np.zeros((w13_nk.shape[0], aligned - half, w13_nk.shape[2]), w13_nk.dtype)
  w13_nk = np.concatenate([w13_nk[:, :half], pad, w13_nk[:, half:], pad], axis=1)
  inter = w2_nk.shape[2]
  aligned = (inter + 127) // 128 * 128
  w2_nk = np.concatenate([w2_nk, np.zeros((w2_nk.shape[0], w2_nk.shape[1], aligned - inter), w2_nk.dtype)], axis=2)
  return w13_nk, w2_nk


def _codes(arr):
  """Raw 4-bit codes of a float4_e2m1fn array."""
  return np.asarray(arr).view(np.uint8) & 0xF


def _dequant(q, scale):
  """q [E, K, N] * scale [E, K // B, 1, N]."""
  e, k, n = q.shape
  kb = scale.shape[1]
  qf = np.asarray(q, np.float32).reshape(e, kb, k // kb, n)
  return (qf * np.asarray(scale, np.float32)).reshape(e, k, n)


class Qwen35VllmTorchLayoutTest(unittest.TestCase):
  """Builds a tiny qwen3_5 model and converts its parameters to the vllm_torch layout."""

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.cfg = cls._make_config()
    mesh = Mesh(maxtext_utils.create_device_mesh(cls.cfg), cls.cfg.mesh_axes)
    rngs = maxtext_utils_nnx.create_nnx_rngs(cls.cfg, rng_key=jax.random.PRNGKey(0))
    with nn_partitioning.axis_rules(cls.cfg.logical_axis_rules):
      model = model_creation_utils.from_config(cls.cfg, mesh=mesh, rngs=rngs, model_mode=ctypes.MODEL_MODE_TRAIN)
    cls.mesh = mesh
    cls.state = nnx.state(model, nnx.Param)
    cls.bf16_out = cls._convert(cls.cfg)

  @staticmethod
  def _make_config(**overrides):
    """Tiny qwen3_5 config (I=64 so the FP4 path pads each w13 half to 128)."""
    kwargs = {
        "run_name": "qwen35_vllm_torch_test",
        "enable_checkpointing": False,
        "log_config": False,
        "skip_jax_distributed_system": True,
        "override_model_config": True,
        "model_name": "qwen3.5-35b-a3b",
        "base_num_decoder_layers": NUM_LAYERS,
        "num_experts": NUM_EXPERTS,
        "num_experts_per_tok": 2,
        "base_emb_dim": EMB,
        "base_num_query_heads": 2,
        "base_num_kv_heads": 2,
        "head_dim": 32,
        "base_mlp_dim": MOE_DIM,
        "base_moe_mlp_dim": MOE_DIM,
        "gdn_key_head_dim": 16,
        "gdn_value_head_dim": 16,
        "gdn_num_key_heads": 2,
        "gdn_num_value_heads": 2,
        "gdn_chunk_size": 4,
        "use_mrope": False,
        "vocab_size": 128,
        "max_target_length": 16,
        "max_prefill_predict_length": 16,
        "per_device_batch_size": 1.0,
        "weight_dtype": "float32",
        "megablox": False,
        "rollout_backend": "vllm_torch",
    }
    kwargs.update(overrides)
    return pyconfig.initialize([sys.argv[0], get_test_config_path()], **kwargs)

  @classmethod
  def _convert(cls, cfg, sampler_tp=1):
    out = qwen3_5_vllm_torch.Qwen35VllmTorchLayout(cfg, cls.mesh, sampler_tp).convert(cls.state)
    return {".".join(k): v for k, v in flatten_dict(out).items()}

  def _expert_source(self, layer):
    """The bf16-path w13 [E, H, 2I] / w2 [E, I, H] of `layer`, as float32."""
    p = f"model.layers.{layer}.mlp.experts.routed_experts."
    return np.asarray(self.bf16_out[p + "w13_weight"], np.float32), np.asarray(self.bf16_out[p + "w2_weight"], np.float32)

  def test_bf16_expert_names_shapes_dtypes(self):
    for layer in range(NUM_LAYERS):
      p = f"model.layers.{layer}.mlp.experts.routed_experts."
      self.assertEqual(self.bf16_out[p + "w13_weight"].shape, (NUM_EXPERTS, EMB, 2 * MOE_DIM))
      self.assertEqual(self.bf16_out[p + "w2_weight"].shape, (NUM_EXPERTS, MOE_DIM, EMB))
      self.assertEqual(self.bf16_out[p + "w13_weight"].dtype, jnp.bfloat16)
      self.assertNotIn(p + "w13_weight_scale_inv", self.bf16_out)
    self.assertIn("model.embed_tokens.weight", self.bf16_out)
    self.assertIn("lm_head.weight", self.bf16_out)
    # qwen3_5 cycle of 4: three Gated DeltaNet layers, then one full-attention layer.
    for layer in range(NUM_LAYERS):
      is_attn = layer % 4 == 3
      self.assertEqual(f"model.layers.{layer}.self_attn.qkv_proj.weight" in self.bf16_out, is_attn)
      self.assertEqual(f"model.layers.{layer}.linear_attn.in_proj_qkvz.weight" in self.bf16_out, not is_attn)

  def test_fp4_expert_names_shapes_dtypes_and_rest_unchanged(self):
    for block, (kb13, kb2) in ((None, (1, 1)), (32, (EMB // 32, MOE_DIM_ALIGNED // 32))):
      with self.subTest(moe_weight_block_size=block):
        cfg = self._make_config(rollout_moe_dtype="fp4", moe_weight_block_size=block)
        out = self._convert(cfg)
        for layer in range(NUM_LAYERS):
          p = f"model.layers.{layer}.mlp.experts.routed_experts."
          self.assertEqual(out[p + "w13_weight"].shape, (NUM_EXPERTS, EMB, 2 * MOE_DIM_ALIGNED))
          self.assertEqual(out[p + "w13_weight"].dtype, jnp.float4_e2m1fn)
          self.assertEqual(out[p + "w13_weight_scale_inv"].shape, (NUM_EXPERTS, kb13, 1, 2 * MOE_DIM_ALIGNED))
          self.assertEqual(out[p + "w13_weight_scale_inv"].dtype, jnp.float32)
          self.assertEqual(out[p + "w2_weight"].shape, (NUM_EXPERTS, MOE_DIM_ALIGNED, EMB))
          self.assertEqual(out[p + "w2_weight"].dtype, jnp.float4_e2m1fn)
          self.assertEqual(out[p + "w2_weight_scale_inv"].shape, (NUM_EXPERTS, kb2, 1, EMB))
        # Everything but the routed experts is the bf16 layout, byte for byte.
        expert_keys = {k for k in out if ".mlp.experts.routed_experts." in k}
        self.assertEqual(set(out) - expert_keys, {k for k in self.bf16_out if ".mlp.experts.routed_experts." not in k})
        for k in set(out) - expert_keys:
          np.testing.assert_array_equal(np.asarray(out[k]), np.asarray(self.bf16_out[k]), err_msg=k)

  def test_fp4_matches_vllm_torchtpu_requant_bytes_and_is_close_to_bf16(self):
    for block in (None, 32):
      with self.subTest(moe_weight_block_size=block):
        out = self._convert(self._make_config(rollout_moe_dtype="fp4", moe_weight_block_size=block))
        for layer in range(NUM_LAYERS):
          p = f"model.layers.{layer}.mlp.experts.routed_experts."
          w13, w2 = self._expert_source(layer)  # bf16 values
          # The rollout's own on-load requant of the same bf16 weights: vLLM [E, N, K] -> pad -> K-major quantize.
          w13_nk, w2_nk = _vllm_torchtpu_pad_w13_w2(w13.transpose(0, 2, 1), w2.transpose(0, 2, 1))
          for name, w_nk in (("w13", w13_nk), ("w2", w2_nk)):
            w_kn = jnp.asarray(w_nk.transpose(0, 2, 1))
            ref_q, ref_s = _vllm_torchtpu_quantize_to_native_fp4_kmajor(w_kn, w_kn.shape[1] if block is None else block)
            np.testing.assert_array_equal(_codes(out[p + f"{name}_weight"]), _codes(ref_q), err_msg=f"{p}{name}")
            np.testing.assert_array_equal(
                np.asarray(out[p + f"{name}_weight_scale_inv"]).view(np.uint32),
                np.asarray(ref_s).view(np.uint32),
                err_msg=f"{p}{name} scale",
            )
          # Dequantized FP4 stays within one FP4 step (<= scale) of bf16, and the padding is exactly zero.
          deq13 = _dequant(out[p + "w13_weight"], out[p + "w13_weight_scale_inv"])
          deq2 = _dequant(out[p + "w2_weight"], out[p + "w2_weight_scale_inv"])
          pad = slice(MOE_DIM, MOE_DIM_ALIGNED)
          np.testing.assert_array_equal(deq13[..., pad], 0.0)
          np.testing.assert_array_equal(deq13[..., MOE_DIM_ALIGNED + MOE_DIM :], 0.0)
          np.testing.assert_array_equal(deq2[:, pad, :], 0.0)
          np.testing.assert_array_equal(np.asarray(out[p + "w13_weight_scale_inv"])[..., pad], 0.0)
          deq13 = np.concatenate([deq13[..., :MOE_DIM], deq13[..., MOE_DIM_ALIGNED : MOE_DIM_ALIGNED + MOE_DIM]], -1)
          deq2 = deq2[:, :MOE_DIM, :]
          for deq, ref in ((deq13, w13), (deq2, w2)):
            tol = np.abs(ref).max() / 6.0 + 1e-12
            self.assertLessEqual(float(np.abs(deq - ref).max()), tol)
            rel = np.linalg.norm(deq - ref) / np.linalg.norm(ref)
            self.assertLess(rel, 0.25)

  def test_fp4_matches_maxtext_fake_quant(self):
    """The emitter and the trainer's FP4 helper (quantize_weight_per_channel) give the same codes and scales."""
    out = self._convert(self._make_config(rollout_moe_dtype="fp4"))
    w13, _ = self._expert_source(0)
    mt_q, mt_s = quantizations.quantize_weight_per_channel(jnp.asarray(w13), weight_dtype=jnp.float4_e2m1fn)
    q = np.asarray(out["model.layers.0.mlp.experts.routed_experts.w13_weight"])
    q = np.concatenate([q[..., :MOE_DIM], q[..., MOE_DIM_ALIGNED : MOE_DIM_ALIGNED + MOE_DIM]], -1)
    s = np.asarray(out["model.layers.0.mlp.experts.routed_experts.w13_weight_scale_inv"])[:, 0]
    s = np.concatenate([s[..., :MOE_DIM], s[..., MOE_DIM_ALIGNED : MOE_DIM_ALIGNED + MOE_DIM]], -1)
    np.testing.assert_array_equal(s.view(np.uint32), np.asarray(mt_s).view(np.uint32))
    np.testing.assert_array_equal(_codes(q), _codes(mt_q))

  def test_fp4_quantizes_bf16_cast_of_f32_trainer_weights_under_jit(self):
    """Regression: FP4 codes come from the bf16 cast of f32 trainer weights, not from the raw f32 values.

    Without an optimization barrier, XLA (on TPU, with excess precision allowed) folds the
    f32 -> bf16 -> f32 round trip, so FP4 is quantized from the raw f32 weights. Weights sitting on an
    FP4 rounding midpoint in bf16 then round the other way once a small f32 update moves them off it.
    """
    # I = 128 needs no [gate | pad | up | pad] padding, like Qwen3.5-35B-A3B (I = 512); the padding's concat
    # would otherwise materialize the bf16 cast and hide the folding.
    i = MOE_DIM_ALIGNED
    cfg = self._make_config(rollout_moe_dtype="fp4", base_moe_mlp_dim=i, base_mlp_dim=i)
    layout = qwen3_5_vllm_torch.Qwen35VllmTorchLayout(cfg, self.mesh, 1)
    rng = np.random.default_rng(0)
    e, h = NUM_EXPERTS, EMB
    base_wi = (rng.standard_normal((e, h, 2 * i)) * 0.02).astype(jnp.bfloat16)
    base_wo = (rng.standard_normal((e, i, h)) * 0.02).astype(jnp.bfloat16)
    # One channel per tensor with scale 2^-6 (absmax 6 * 2^-6) and every e2m1 rounding midpoint below it: all
    # exact in bf16. bf16 rounds each midpoint to even; the f32 value just above it rounds up.
    mids = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], np.float32)

    def midpoint_channel(k):
      col = np.resize(np.concatenate([mids, -mids]), k - 1) * np.float32(2.0**-6)
      return np.concatenate([[6.0 * 2.0**-6], col]).astype(jnp.bfloat16)

    base_wi = np.asarray(base_wi)
    base_wo = np.asarray(base_wo)
    base_wi[0, :, 3] = midpoint_channel(h)
    base_wo[1, :, 5] = midpoint_channel(i)

    # f32 "trainer" weights: bf16 values plus updates far below half a bf16 ulp (2^-9 relative), so their
    # bf16 cast is exactly `base`. The midpoint channels move up by 2^-12 relative; the absmax rows stay put.
    def perturb(base, row_mask):
      b32 = base.astype(np.float32)
      noise = rng.uniform(-(2.0**-12), 2.0**-12, b32.shape).astype(np.float32)
      w = b32 * (1 + noise)
      w[row_mask] = b32[row_mask] * np.float32(1 + 2.0**-12)
      w[:, 0, :] = b32[:, 0, :]
      return w

    mask_wi = np.zeros(base_wi.shape, bool)
    mask_wi[0, 1:, 3] = True
    mask_wo = np.zeros(base_wo.shape, bool)
    mask_wo[1, 1:, 5] = True
    wi32, wo32 = perturb(base_wi, mask_wi), perturb(base_wo, mask_wo)
    np.testing.assert_array_equal(wi32.astype(jnp.bfloat16).view(np.uint16), base_wi.view(np.uint16))
    np.testing.assert_array_equal(wo32.astype(jnp.bfloat16).view(np.uint16), base_wo.view(np.uint16))

    def emit(wi, wo):
      out = {}
      layout._fp4_experts(wi, wo, "", out)  # pylint: disable=protected-access
      return out

    out = jax.jit(emit)(jnp.asarray(wi32), jnp.asarray(wo32))
    ref_q = jax.jit(lambda w, _: _vllm_torchtpu_quantize_to_native_fp4_kmajor(w, w.shape[1]), static_argnums=1)
    padded_bf16 = _vllm_torchtpu_pad_w13_w2(base_wi.transpose(0, 2, 1), base_wo.transpose(0, 2, 1))
    padded_f32 = _vllm_torchtpu_pad_w13_w2(wi32.transpose(0, 2, 1), wo32.transpose(0, 2, 1))
    for name, bf16_nk, f32_nk in zip(("w13", "w2"), padded_bf16, padded_f32):
      q, scale = ref_q(jnp.asarray(np.ascontiguousarray(bf16_nk.transpose(0, 2, 1))), None)  # bf16 in: nothing to fold
      np.testing.assert_array_equal(_codes(out[_ROUTED + name + "_weight"]), _codes(q), err_msg=name)
      np.testing.assert_array_equal(
          np.asarray(out[_ROUTED + name + "_weight_scale_inv"]).view(np.uint32), np.asarray(scale).view(np.uint32)
      )
      # The check is sensitive: quantizing the raw f32 weights gives different codes on the midpoint channel.
      raw_q, _ = ref_q(jnp.asarray(np.ascontiguousarray(f32_nk.transpose(0, 2, 1))), None)
      self.assertGreater(int(np.sum(_codes(raw_q) != _codes(q))), 0, msg=name)

  def test_param_prefix(self):
    out = self._convert(self._make_config(rollout_moe_dtype="fp4", vllm_torch_param_prefix="language_model."))
    self.assertTrue(all(k.startswith("language_model.") for k in out))
    self.assertIn("language_model.model.layers.0.mlp.experts.routed_experts.w13_weight_scale_inv", out)

  def test_rejects_fp8_rollout(self):
    with self.assertRaisesRegex(NotImplementedError, "fp8"):
      qwen3_5_vllm_torch.Qwen35VllmTorchLayout(self._make_config(rollout_moe_dtype="fp8"), self.mesh, 1)


class QuantizeFp4KmajorTest(unittest.TestCase):
  """quantize_fp4_kmajor is bit-identical to vllm-torchtpu's quantizer, including zero blocks and ties."""

  def test_matches_reference_bitwise(self):
    rng = np.random.default_rng(0)
    w = rng.standard_normal((3, 256, 96)).astype(np.float32)
    w[0, :, 5] = 0.0  # all-zero channel: scale 0, not 1e-12
    w[1, :128, 7] = 0.0  # all-zero K block
    w = jnp.asarray(w).astype(jnp.bfloat16)
    for block in (None, 64, 128):
      with self.subTest(block=block):
        q, s = jax.jit(qwen3_5_vllm_torch.quantize_fp4_kmajor, static_argnums=1)(w, block)
        rq, rs = _vllm_torchtpu_quantize_to_native_fp4_kmajor(w, 256 if block is None else block)
        np.testing.assert_array_equal(_codes(q), _codes(rq))
        np.testing.assert_array_equal(np.asarray(s).view(np.uint32), np.asarray(rs).view(np.uint32))
        self.assertEqual(float(np.asarray(s)[0, 0, 0, 5]), 0.0)

  def test_matches_installed_vllm_torchtpu_if_available(self):
    try:
      from vllm_torchtpu.layers.core import fused_moe_gmm  # pylint: disable=import-outside-toplevel
    except ImportError:
      self.skipTest("vllm_torchtpu not installed")
    w = jnp.asarray(np.random.default_rng(1).standard_normal((2, 128, 64)), jnp.bfloat16)
    q, s = qwen3_5_vllm_torch.quantize_fp4_kmajor(w, None)
    rq, rs = fused_moe_gmm.quantize_to_native_fp4_kmajor(w, block=128, pack=False)
    np.testing.assert_array_equal(_codes(q), _codes(rq))
    np.testing.assert_array_equal(np.asarray(s).view(np.uint32), np.asarray(rs).view(np.uint32))

  def test_rejects_indivisible_block(self):
    with self.assertRaisesRegex(ValueError, "not divisible"):
      qwen3_5_vllm_torch.quantize_fp4_kmajor(jnp.zeros((1, 96, 8)), 64)


if __name__ == "__main__":
  unittest.main()
