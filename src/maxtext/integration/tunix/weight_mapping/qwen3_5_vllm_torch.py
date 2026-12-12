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

"""Trainer-side weight layout for Raiden sync into a PyTorch vLLM sampler (Qwen3.5 MoE).

Raiden/tpu-sync pairs trainer and sampler tensors by *name* and moves bytes with
N-D slice resharding only (no transposes, fusion or dtype casts). A
vllm-torchtpu sampler (``Qwen3_5MoeForCausalLM`` on TPU) stores its weights as
vLLM's fused, per-segment tensor-parallel parameters, mostly transposed to
``[n_in, n_out]`` by vllm-torchtpu's unquantized method, and publishes each
rank-local block as a ``tp``-sharded slice of the **rank-major concatenation**
of all ranks' blocks (see ``vllm_torchtpu/rl/raiden_worker_sync.py``).

This module turns the trainer's scanned MaxText ``qwen3_5`` state into exactly
those global tensors, keyed by the vLLM parameter names (``model.layers.N....``,
``model.embed_tokens.weight``, ``lm_head.weight``, ``model.norm.weight``), so a
pure slice transfer lands the bytes in place. Shapes below are for
Qwen3.5-35B-A3B (H=2048, 16 q heads, 2 kv heads, head_dim 256, GDN 16 key /
32 value heads x 128, 256 experts x I=512) but every size is taken from the
config / arrays.

Per-rank local layout of the sampler (``tp`` = sampler tensor parallelism,
``r`` = rank) and the corresponding global tensor produced here:

* ``mlp.experts.routed_experts.w13_weight``  local ``[E/tp, H, 2I]`` -> global ``[E, H, 2I]``
  (= MaxText prefused ``wi``, experts expert-parallel on dim 0).
* ``mlp.experts.routed_experts.w2_weight``   local ``[E/tp, I, H]``  -> ``[E, I, H]`` (= ``wo``).
* ``self_attn.qkv_proj.weight`` stored ``[H, (Q+K+V)/tp]`` with columns
  ``[q_r | k_r | v_r]`` -> global ``[H, Q+K+V]`` = concat over ranks of
  ``[q_r | k_r | v_r]``; ``q_r`` are heads ``[r*16/tp, (r+1)*16/tp)`` x
  ``[q(256) | gate(256)]``.
* ``self_attn.o_proj.weight``  stored ``[Q/tp, H]`` -> ``[Q, H]`` (= ``out.kernel``).
* ``linear_attn.in_proj_qkvz.weight`` kept in vLLM layout ``[(2K+2V)/tp, H]``
  rows ``[q_r; k_r; v_r; z_r]`` -> global rank-major ``[2K+2V, H]``.
* ``linear_attn.in_proj_ba.weight`` stored ``[H, 2*Hv/tp]`` cols ``[b_r | a_r]``
  -> ``[H, 2*Hv]`` rank-major.
* ``linear_attn.conv1d.weight`` ``[(2K+V)/tp, 1, k]`` channels ``[q_r; k_r; v_r]``
  -> ``[2K+V, 1, k]`` rank-major.
* ``linear_attn.out_proj.weight`` stored ``[V/tp, H]`` -> ``[V, H]`` (= ``out_proj.kernel``).
* ``linear_attn.A_log`` (float32), ``dt_bias``: ``[Hv/tp]`` -> ``[Hv]``.
* ``mlp.shared_expert.gate_up_proj.weight`` stored ``[H, 2I/tp]`` cols
  ``[gate_r | up_r]`` -> ``[H, 2I]`` rank-major.
* ``mlp.shared_expert.down_proj.weight`` stored ``[I/tp, H]`` -> ``[I, H]`` (= ``wo.kernel``).
* ``mlp.gate.weight`` ``[E, H]``, ``mlp.shared_expert_gate.weight`` ``[1, H]``, all norm
  scales: replicated, vLLM (HF) layout.
* ``model.embed_tokens.weight`` / ``lm_head.weight`` ``[V/tp, H]`` -> ``[V, H]``.

Dtypes follow the sampler: bf16 everywhere except ``A_log`` (float32).

With ``rollout_moe_dtype=fp4`` the routed experts are instead published exactly as
vllm-torchtpu's FP4 MoE requantization (``MOE_REQUANTIZE_WEIGHT_DTYPE=fp4``,
``fp4_moe_requant.py``) stores them, so the sampler serves what the trainer sends:

* ``mlp.experts.routed_experts.w13_weight``  logical ``float4_e2m1fn`` ``[E, H, 2*I_al]``, K-major
  (K = H), N laid out per expert as ``[gate | pad | up | pad]`` with each half
  zero-padded to ``I_al = round_up(I, 128)``.
* ``mlp.experts.routed_experts.w13_weight_scale_inv`` float32 ``[E, H // B, 1, 2*I_al]``.
* ``mlp.experts.routed_experts.w2_weight``   logical ``float4_e2m1fn`` ``[E, I_al, H]`` (K = I,
  zero-padded to ``I_al``).
* ``mlp.experts.routed_experts.w2_weight_scale_inv`` float32 ``[E, I_al // B, 1, H]``.

``B`` is ``moe_weight_block_size`` (the sampler's ``MOE_REQUANTIZE_BLOCK_SIZE``), or
the whole K (per-channel scales) when unset. The quantizer mirrors
vllm-torchtpu's ``quantize_to_native_fp4_kmajor`` bit for bit (see
``quantize_fp4_kmajor``). The 4-bit leaves are packed two per byte into a
``float8_e4m3fnuz`` carrier by Tunix's Raiden source, not here.

With ``rollout_moe_dtype=fp8`` the routed experts use the same names, shapes and
padding with ``float8_e4m3fn`` values, matching vllm-torchtpu's on-load FP8 MoE
requantization of a BF16 checkpoint (``QUANTIZE_ON_LOAD_PREFIXES=experts``,
``MOE_REQUANTIZE_WEIGHT_DTYPE=float8_e4m3fn``, the default):
``_quantize_and_format_single_moe_weight`` -> ``quantize_tensor``. The quantizer
mirrors ``quantize_tensor`` bit for bit (see ``quantize_fp8_kmajor``); FP8 leaves are
sent as is (no packing).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import math
import re
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np
from flax.traverse_util import flatten_dict, unflatten_dict
from jax.sharding import NamedSharding, PartitionSpec as P

logger = logging.getLogger(__name__)

_LAYER_SLOT_RE = re.compile(r"^layer_(\d+)$")

# Routed-expert parameters live under vllm-torchtpu's VllmMoERunner wrapper (`mlp.experts.routed_experts.*`);
# `mlp.experts.gate` / `mlp.experts._shared_experts` are aliases of `mlp.gate` / `mlp.shared_expert`.
_ROUTED_EXPERTS = "mlp.experts.routed_experts."

# vllm-torchtpu pads each half of w13 (and the K dim of w2) to this alignment before FP4 requantization.
_FP4_MOE_ALIGN = 128


def _round_up(x: int, m: int) -> int:
  return (x + m - 1) // m * m


def _to_host(arr: Any) -> np.ndarray:
  """Host copy of `arr` in its own dtype; gathers across processes (multi-controller) when not fully addressable.

  Every process must call this for a non-fully-addressable array (it is a collective).
  """
  if isinstance(arr, jax.Array) and not arr.is_fully_addressable:
    from jax.experimental import multihost_utils  # pylint: disable=import-outside-toplevel

    return np.asarray(multihost_utils.process_allgather(arr, tiled=True))
  return np.asarray(jax.device_get(arr))


def _save_npy(path: str, host: np.ndarray) -> dict[str, Any]:
  """Saves `host` as .npy (bf16 as uint16 bits, fp4 as uint8 e2m1 codes) and returns its manifest entry."""
  dtype = str(host.dtype)
  if dtype == "bfloat16":
    raw, view = host.view(np.uint16), "uint16 bits of bfloat16"
  elif dtype == "float4_e2m1fn":
    raw, view = host.view(np.uint8) & 0xF, "uint8 e2m1 codes (one per element, logical [.., K, N])"
  elif dtype == "float8_e4m3fn":
    raw, view = host.view(np.uint8), "uint8 bits of float8_e4m3fn (logical [.., K, N])"
  else:
    raw, view = host, dtype
  raw = np.ascontiguousarray(raw)
  np.save(path, raw)
  return {
      "file": os.path.basename(path),
      "dtype": dtype,
      "stored_as": view,
      "shape": list(host.shape),
      "sha256_of_stored": hashlib.sha256(raw.tobytes()).hexdigest(),
  }


def quantize_fp4_kmajor(w: jax.Array, block_size: int | None) -> tuple[jax.Array, jax.Array]:
  """K-major FP4 (E2M1) quantization, bit-identical to vllm-torchtpu's on-load requant.

  Mirrors ``vllm_torchtpu.layers.core.fused_moe_gmm.quantize_to_native_fp4_kmajor``
  (``pack=False``): per K-block absmax scale ``absmax / 6`` in float32, values
  multiplied by the reciprocal scale (0 for an all-zero block), clipped and cast.
  This differs from MaxText's ``quantize_weight_per_channel(weight_dtype=float4_e2m1fn)``
  only in dividing by a ``1e-12``-floored scale, which can round a value lying within
  one float32 ulp of an FP4 midpoint the other way, and stores ``1e-12`` instead
  of 0 for all-zero blocks.

  Args:
    w: ``[..., K, N]`` float weight (cast to float32 here).
    block_size: K-block size, or None for one block over the whole K (per-channel).

  Returns:
    ``(float4_e2m1fn [..., K, N], float32 scale [..., K // block, 1, N])``.
  """
  size_k, size_n = w.shape[-2], w.shape[-1]
  block = size_k if block_size is None else int(block_size)
  if size_k % block:
    raise ValueError(f"FP4 MoE contracting dim {size_k} is not divisible by moe_weight_block_size={block}.")
  blocked = w.astype(jnp.float32).reshape(*w.shape[:-2], size_k // block, block, size_n)
  fp4_max = float(jnp.finfo(jnp.float4_e2m1fn).max)
  scale = jnp.max(jnp.abs(blocked), axis=-2, keepdims=True) / fp4_max
  scale_inv = jnp.where(scale == 0, 0.0, 1.0 / scale)
  q = jnp.clip(blocked * scale_inv, -fp4_max, fp4_max).astype(jnp.float4_e2m1fn)
  return q.reshape(w.shape), scale.astype(jnp.float32)


def _pure_dict(state: Any) -> dict:
  if hasattr(state, "to_pure_dict"):
    return state.to_pure_dict()
  if hasattr(state, "to_dict"):
    return state.to_dict()
  if isinstance(state, dict):
    return state
  raise TypeError(f"unsupported state type {type(state)}")


def _strip_base(flat: dict[tuple, Any]) -> dict[str, Any]:
  out = {}
  for key, value in flat.items():
    key = tuple(str(k) for k in key)
    if key and key[0] in ("base", "params"):
      key = key[1:]
    if key and key[-1] == "value":
      key = key[:-1]
    out[".".join(key)] = getattr(value, "value", value)
  return out


def _kv_heads_for_rank(num_kv_heads: int, tp: int, rank: int) -> list[int]:
  """vLLM QKVParallelLinear kv-head assignment (replicates when tp > kv heads)."""
  if num_kv_heads >= tp:
    per = num_kv_heads // tp
    return list(range(rank * per, (rank + 1) * per))
  rep = tp // num_kv_heads
  return [rank // rep]



def quantize_fp8_kmajor(w: jax.Array, block_size: int | None) -> tuple[jax.Array, jax.Array]:
  """K-major FP8 (E4M3) quantization, bit-identical to vllm-torchtpu's on-load requant.

  Mirrors ``vllm_torchtpu.layers.core.quantization.quantize_tensor`` (float32 input,
  ``quant_dtype=float8_e4m3fn``, ``use_ue8m0=False``) as called by
  ``_quantize_and_format_single_moe_weight`` on vLLM's ``[E, N, K]`` layout with
  ``axis=-1``: per K-block absmax scale ``absmax * float32(1 / 448)`` (a reciprocal
  multiply, not a division), values multiplied by ``1 / scale`` (0 for an all-zero
  block), clipped to +-448 and cast (round to nearest even).

  Args:
    w: ``[..., K, N]`` float weight (cast to float32 here).
    block_size: K-block size, or None for one block over the whole K (per-channel).

  Returns:
    ``(float8_e4m3fn [..., K, N], float32 scale [..., K // block, 1, N])``.
  """
  size_k, size_n = w.shape[-2], w.shape[-1]
  block = size_k if block_size is None else int(block_size)
  if size_k % block:
    raise ValueError(f"FP8 MoE contracting dim {size_k} is not divisible by moe_weight_block_size={block}.")
  blocked = w.astype(jnp.float32).reshape(*w.shape[:-2], size_k // block, block, size_n)
  fp8_max = float(jnp.finfo(jnp.float8_e4m3fn).max)
  scale = jnp.max(jnp.abs(blocked), axis=-2, keepdims=True) * jnp.float32(1.0 / fp8_max)
  scale_inv = jnp.where(scale == 0, 0.0, 1.0 / scale)
  q = jnp.clip(blocked * scale_inv, -fp8_max, fp8_max).astype(jnp.float8_e4m3fn)
  return q.reshape(w.shape), scale.astype(jnp.float32)


_MOE_QUANTIZERS = {"fp4": quantize_fp4_kmajor, "fp8": quantize_fp8_kmajor}


class Qwen35VllmTorchLayout:
  """Builds the vLLM-torch global tensors from a scanned MaxText qwen3_5 state."""

  def __init__(self, config: Any, mesh: jax.sharding.Mesh, sampler_tp: int):
    self.config = config
    self.mesh = mesh
    self.tp = int(sampler_tp)
    if self.tp < 1:
      raise ValueError(f"sampler_tp must be >= 1, got {sampler_tp}")
    self.num_layers = int(config.num_decoder_layers)
    self.cycle = int(getattr(config, "inhomogeneous_layer_cycle_interval", 1) or 1)
    self.scan_axis = int(getattr(config, "param_scan_axis", 1))
    self.scan_layers = bool(getattr(config, "scan_layers", False))
    self.emb = int(config.emb_dim)
    self.num_q_heads = int(config.num_query_heads)
    self.head_dim = int(config.head_dim)
    self.moe_mlp_dim = int(getattr(config, "base_moe_mlp_dim", 0) or config.moe_mlp_dim)
    self.gdn_key_heads = int(config.gdn_num_key_heads)
    self.gdn_value_heads = int(config.gdn_num_value_heads)
    self.gdn_key_head_dim = int(config.gdn_key_head_dim)
    self.gdn_value_head_dim = int(config.gdn_value_head_dim)
    if self.num_q_heads % self.tp:
      raise ValueError(f"num_query_heads={self.num_q_heads} not divisible by sampler tp={self.tp}")
    if self.gdn_key_heads % self.tp or self.gdn_value_heads % self.tp:
      raise ValueError("GDN heads not divisible by sampler tp")
    big = [a for a in mesh.axis_names if mesh.shape[a] > 1]
    self._shard_axes: list[tuple[str, ...]] = []
    if big:
      self._shard_axes.append(tuple(big))
      self._shard_axes.extend((a,) for a in big)
    self._jit_cache: dict[str, Callable] = {}
    moe_dtype = getattr(config, "rollout_moe_dtype", "bf16")
    self.moe_dtype = str(getattr(moe_dtype, "value", moe_dtype) or "bf16")
    if self.moe_dtype not in ("bf16", *_MOE_QUANTIZERS):
      raise NotImplementedError(
          f"rollout_backend=vllm_torch supports rollout_moe_dtype 'bf16', 'fp8' or 'fp4', not {self.moe_dtype!r}."
      )
    self.moe_fp4 = self.moe_dtype == "fp4"
    self.moe_block_size = getattr(config, "moe_weight_block_size", None)
    self.name_prefix = str(getattr(config, "vllm_torch_param_prefix", "") or "")

  # ---------------------------------------------------------------- sharding
  def _out_sharding(self, shape: tuple[int, ...]) -> NamedSharding:
    for axes in self._shard_axes:
      n = math.prod(self.mesh.shape[a] for a in axes)
      for dim, size in enumerate(shape):
        if size % n == 0 and size >= n:
          spec = [None] * len(shape)
          spec[dim] = axes if len(axes) > 1 else axes[0]
          return NamedSharding(self.mesh, P(*spec))
    return NamedSharding(self.mesh, P())

  def _run(self, tag: str, fn: Callable[..., dict[str, jax.Array]], *args: jax.Array) -> dict[str, jax.Array]:
    """Runs `fn` jitted once per `tag`, with per-output shardings from a dry trace."""
    jitted = self._jit_cache.get(tag)
    if jitted is None:
      shapes = jax.eval_shape(fn, *args)
      out_shardings = {k: self._out_sharding(tuple(v.shape)) for k, v in shapes.items()}
      jitted = jax.jit(fn, out_shardings=out_shardings)
      self._jit_cache[tag] = jitted
    return jitted(*args)

  # ---------------------------------------------------------------- helpers
  def _unscan(self, x: jax.Array, repeat: jax.Array | int | None) -> jax.Array:
    if repeat is None or x.ndim <= self.scan_axis:
      return x
    return jax.lax.dynamic_index_in_dim(x, repeat, axis=self.scan_axis, keepdims=False)

  @staticmethod
  def _bf16(x: jax.Array) -> jax.Array:
    return x.astype(jnp.bfloat16)

  def _rank_major(self, blocks_per_rank: Callable[[int], list[jax.Array]], axis: int) -> jax.Array:
    """Concatenates, for r in ranks, the rank's segment blocks along `axis`."""
    parts = []
    for r in range(self.tp):
      parts.extend(blocks_per_rank(r))
    return jnp.concatenate(parts, axis=axis)

  # ------------------------------------------------------------ per-layer fns
  def _common(self, p: dict[str, jax.Array], n: str, out: dict[str, jax.Array]) -> None:
    """Norms, router, routed experts and shared expert of one decoder layer."""
    H, tp = self.emb, self.tp
    I = self.moe_mlp_dim
    out[n + "input_layernorm.weight"] = self._bf16(p["input_layernorm.scale"])
    out[n + "post_attention_layernorm.weight"] = self._bf16(p["post_attention_layernorm.scale"])
    out[n + "mlp.gate.weight"] = self._bf16(p["mlp.routed_experts.gate.kernel"].T)  # [E, H]
    # Routed experts: vllm-torchtpu stores [E_local, H, 2I] (gate|up) and [E_local, I, H],
    # which is MaxText's prefused `wi` / `wo` layout. Drop any MoE padding.
    if "mlp.routed_experts.wi" in p:
      wi = p["mlp.routed_experts.wi"]
      half = wi.shape[-1] // 2
      if half != I:
        wi = jnp.concatenate([wi[..., :I], wi[..., half : half + I]], axis=-1)
    else:
      wi = jnp.concatenate([p["mlp.routed_experts.wi_0"], p["mlp.routed_experts.wi_1"]], axis=-1)
    wo = p["mlp.routed_experts.wo"]
    if wo.shape[1] != I:
      wo = wo[:, :I, :]
    if self.moe_dtype in _MOE_QUANTIZERS:
      self._quantized_experts(wi, wo, n, out)
    else:
      out[n + _ROUTED_EXPERTS + "w13_weight"] = self._bf16(wi)  # [E, H, 2I]
      out[n + _ROUTED_EXPERTS + "w2_weight"] = self._bf16(wo)  # [E, I, H]
    # Shared expert: stored [H, 2I/tp] per rank with cols [gate_r | up_r].
    g = p["mlp.shared_expert.wi_0.kernel"]  # [H, I]
    u = p["mlp.shared_expert.wi_1.kernel"]
    si = g.shape[1] // tp
    out[n + "mlp.shared_expert.gate_up_proj.weight"] = self._bf16(
        self._rank_major(lambda r: [g[:, r * si : (r + 1) * si], u[:, r * si : (r + 1) * si]], axis=1)
    )  # [H, 2I]
    out[n + "mlp.shared_expert.down_proj.weight"] = self._bf16(p["mlp.shared_expert.wo.kernel"])  # [I, H]
    out[n + "mlp.shared_expert_gate.weight"] = self._bf16(p["mlp.shared_expert_gate.kernel"].T)  # [1, H]
    del H

  def _quantized_experts(self, wi: jax.Array, wo: jax.Array, n: str, out: dict[str, jax.Array]) -> None:
    """Routed experts in vllm-torchtpu's FP4 / FP8 requant layout (see the module docstring)."""
    quantize = _MOE_QUANTIZERS[self.moe_dtype]
    I = self.moe_mlp_dim
    i_al = _round_up(I, _FP4_MOE_ALIGN)
    # Quantize from bf16, the precision the sampler's on-load requant and the trainer's
    # fake quantization both start from. The barrier keeps XLA from folding the
    # f32 -> bf16 -> f32 round trip in the quantizer, which would quantize the
    # raw f32 trainer weights instead of their bf16 values.
    wi, wo = jax.lax.optimization_barrier((self._bf16(wi), self._bf16(wo)))
    if i_al != I:
      zeros = jnp.zeros(wi.shape[:-1] + (i_al - I,), wi.dtype)
      wi = jnp.concatenate([wi[..., :I], zeros, wi[..., I:], zeros], axis=-1)
      wo = jnp.concatenate([wo, jnp.zeros((wo.shape[0], i_al - I, wo.shape[2]), wo.dtype)], axis=1)
    w13, w13_scale = quantize(wi, self.moe_block_size)  # [E, H, 2*I_al], [E, H//B, 1, 2*I_al]
    w2, w2_scale = quantize(wo, self.moe_block_size)  # [E, I_al, H], [E, I_al//B, 1, H]
    out[n + _ROUTED_EXPERTS + "w13_weight"] = w13
    out[n + _ROUTED_EXPERTS + "w13_weight_scale_inv"] = w13_scale
    out[n + _ROUTED_EXPERTS + "w2_weight"] = w2
    out[n + _ROUTED_EXPERTS + "w2_weight_scale_inv"] = w2_scale

  def _gdn(self, p: dict[str, jax.Array], n: str, out: dict[str, jax.Array]) -> None:
    """Gated DeltaNet (linear attention) params of one decoder layer."""
    H, tp = self.emb, self.tp
    Hk, Hv, dk, dv = self.gdn_key_heads, self.gdn_value_heads, self.gdn_key_head_dim, self.gdn_value_head_dim
    vpk = Hv // Hk  # value heads per key head
    kpr, vpr = Hk // tp, Hv // tp  # heads per rank
    a = "attention."
    # in_proj_qkvz: MaxText [H, Hk*(dk+dk+vpk*dv+vpk*dv)] grouped per key head as
    # [q_h | k_h | v_{vpk h..} | z_{vpk h..}]; vLLM rank r keeps rows [q_r; k_r; v_r; z_r]
    # in HF (head-major) order, NOT transposed.
    W = p[a + "in_proj_qkvz.kernel"]
    group = dk + dk + vpk * dv + vpk * dv
    t = W.T.reshape(Hk, group, H)
    q = t[:, :dk]
    k = t[:, dk : 2 * dk]
    v = t[:, 2 * dk : 2 * dk + vpk * dv]
    z = t[:, 2 * dk + vpk * dv :]

    def qkvz_blocks(r):
      sl = slice(r * kpr, (r + 1) * kpr)
      return [
          q[sl].reshape(kpr * dk, H),
          k[sl].reshape(kpr * dk, H),
          v[sl].reshape(kpr * vpk * dv, H),
          z[sl].reshape(kpr * vpk * dv, H),
      ]

    out[n + "linear_attn.in_proj_qkvz.weight"] = self._bf16(self._rank_major(qkvz_blocks, axis=0))
    # in_proj_ba: MaxText [H, Hk*(vpk+vpk)] per key head [b.. | a..]; vLLM stores
    # transposed [H, 2*Hv/tp] with cols [b_r | a_r].
    B = p[a + "in_proj_ba.kernel"].reshape(H, Hk, 2 * vpk)
    b = B[..., :vpk]
    aa = B[..., vpk:]

    def ba_blocks(r):
      sl = slice(r * kpr, (r + 1) * kpr)
      return [b[:, sl].reshape(H, kpr * vpk), aa[:, sl].reshape(H, kpr * vpk)]

    out[n + "linear_attn.in_proj_ba.weight"] = self._bf16(self._rank_major(ba_blocks, axis=1))
    # conv1d: MaxText kernel [k, 1, conv_dim] with channels [q; k; v] in HF order;
    # vLLM stores [conv_dim/tp, 1, k] with channels [q_r; k_r; v_r].
    cw = p[a + "conv1d.kernel"].transpose(2, 1, 0)  # [conv_dim, 1, k]
    K, V = Hk * dk, Hv * dv

    def conv_blocks(r):
      return [
          cw[r * kpr * dk : (r + 1) * kpr * dk],
          cw[K + r * kpr * dk : K + (r + 1) * kpr * dk],
          cw[2 * K + r * vpr * dv : 2 * K + (r + 1) * vpr * dv],
      ]

    out[n + "linear_attn.conv1d.weight"] = self._bf16(self._rank_major(conv_blocks, axis=0))
    out[n + "linear_attn.A_log"] = p[a + "A_log"].astype(jnp.float32)  # [Hv], natural order
    out[n + "linear_attn.dt_bias"] = self._bf16(p[a + "dt_bias"])
    out[n + "linear_attn.norm.weight"] = self._bf16(p[a + "norm.rms_norm.scale"])
    out[n + "linear_attn.out_proj.weight"] = self._bf16(p[a + "out_proj.kernel"])  # [V, H] = stored^T concat
    del V

  def _attn(self, p: dict[str, jax.Array], n: str, out: dict[str, jax.Array]) -> None:
    """Full-attention params of one decoder layer."""
    H, tp, hd = self.emb, self.tp, self.head_dim
    a = "attention.attention."
    qk = p[a + "query.kernel"]  # [H, nq, hd*2] (q | gate per head)
    kk = p[a + "key.kernel"]  # [H, nkv', hd]
    vk = p[a + "value.kernel"]
    nq = qk.shape[1]
    # Undo trainer-side kv-head replication (consecutive repeats), if any.
    base_kv = int(getattr(self.config, "num_kv_heads", kk.shape[1]))
    nkv_t = kk.shape[1]
    if nkv_t > base_kv and nkv_t % base_kv == 0:
      rep = nkv_t // base_kv
      kk, vk = kk[:, ::rep], vk[:, ::rep]
    nkv = kk.shape[1]
    qpr = nq // tp

    def qkv_blocks(r):
      heads = _kv_heads_for_rank(nkv, tp, r)
      return [
          qk[:, r * qpr : (r + 1) * qpr].reshape(H, qpr * qk.shape[2]),
          kk[:, heads].reshape(H, len(heads) * hd),
          vk[:, heads].reshape(H, len(heads) * hd),
      ]

    out[n + "self_attn.qkv_proj.weight"] = self._bf16(self._rank_major(qkv_blocks, axis=1))  # [H, Q+K+V]
    out[n + "self_attn.o_proj.weight"] = self._bf16(p[a + "out.kernel"])  # [Q, H]
    out[n + "self_attn.q_norm.weight"] = self._bf16(p[a + "query_norm.scale"])
    out[n + "self_attn.k_norm.weight"] = self._bf16(p[a + "key_norm.scale"])

  def _top(self, p: dict[str, jax.Array]) -> dict[str, jax.Array]:
    return {
        "model.embed_tokens.weight": self._bf16(p["token_embedder.embedding"]),  # [V, H]
        "model.norm.weight": self._bf16(p["decoder.decoder_norm.scale"]),
        "lm_head.weight": self._bf16(p["decoder.logits_dense.kernel"].T),  # [V, H]
    }

  # ----------------------------------------------------------------- driver
  def _is_attention_slot(self, slot_params: dict[str, jax.Array]) -> bool:
    return any(k.startswith("attention.attention.") for k in slot_params)

  @staticmethod
  def _digest_line(arr: Any) -> tuple[float, float, list[float], list[float]]:
    """(L1, P, per-expert L1[:4], per-expert P[:4]) with P = sum_i ((i % 65521) + 1) * v[i] over the row-major
    global flattening (per expert: over that expert's own flattening, so expert 0 matches the global prefix)."""
    host = _to_host(arr)  # native dtype (1 byte per fp4 value), converted one expert at a time
    host = host.reshape(host.shape[0], -1)
    m = host.shape[1]
    w = (np.arange(m, dtype=np.int64) % 65521 + 1).astype(np.float64)
    l1, pos_e, p_global = [], [], 0.0
    for e in range(host.shape[0]):
      v = host[e].astype(np.float32).astype(np.float64)
      l1.append(float(np.abs(v).sum()))
      pos_e.append(float((v * w).sum()))
      p_global += float((v * ((np.arange(m, dtype=np.int64) + e * m) % 65521 + 1)).sum())
    return float(sum(l1)), p_global, l1[:4], pos_e[:4]

  def _log_digests(self, out: dict[str, jax.Array], groups: dict) -> None:
    """Debug (MAXTEXT_VLLM_TORCH_DIGEST=1): position-sensitive digests of the routed experts of the first/last layer.

    For each leaf, logs per expert: the L1 of its values and a position-weighted sum
    sum_i v[i] * ((i % 65521) + 1) over the expert's row-major [K, N] values, both in float64 on the host
    (fp4 leaves use their logical e2m1 values). Unlike the Raiden L1 checksums these change when values move.
    """
    self._digest_round = self._round
    # Quantizer inputs: bf16 casts of the trainer's routed-expert params for layer 0 (local slot 0 or layer_0 /
    # layers_0) and the last layer, with their shardings.
    last = self.num_layers - 1
    for (kind, index, _), params in sorted(groups.items()):
      for short in ("wi_0", "wi_1", "wi", "wo"):
        name = "mlp.routed_experts." + short
        if name not in params:
          continue
        x = params[name]
        picks = []
        if kind == "layer" and index in (0, last):
          picks = [(index, x)]
        elif kind == "local" and self.scan_layers:
          picks = [(0, self._unscan(self._unscan(x, 0), 0))]
        elif kind == "slot" and self.scan_layers:
          r = self.num_layers // self.cycle - 1
          if index == 0:
            picks.append((0, self._unscan(x, 0)))
          if index == self.cycle - 1:
            picks.append((r * self.cycle + index, self._unscan(x, r)))
        for layer, sl in picks:
          l1, pos, el1, epos = self._digest_line(sl.astype(jnp.bfloat16))
          logger.warning(
              "VLLM_TORCH_DIGEST round=%d input layer=%d %s/%s dtype=%s shape=%s sharding=%s bf16_l1=%.6f bf16_pos=%.6f "
              "experts_l1[:4]=%s experts_pos[:4]=%s",
              self._digest_round, layer, kind, name, x.dtype, tuple(x.shape), getattr(x, "sharding", None),
              l1, pos, el1, epos,
          )
    for layer in sorted({0, self.num_layers - 1}):
      for name in ("w13_weight", "w13_weight_scale_inv", "w2_weight", "w2_weight_scale_inv"):
        key = f"model.layers.{layer}.{_ROUTED_EXPERTS}{name}"
        if key not in out:
          continue
        l1, pos, el1, epos = self._digest_line(out[key])
        logger.warning(
            "VLLM_TORCH_DIGEST round=%d output %s dtype=%s shape=%s sharding=%s total_l1=%.6f total_pos=%.6f "
            "experts_l1[:4]=%s experts_pos[:4]=%s",
            self._digest_round, key, out[key].dtype, tuple(out[key].shape), out[key].sharding,
            l1, pos, el1, epos,
        )

  def _dump(self, out: dict[str, jax.Array], top: dict[str, jax.Array], groups: dict) -> None:
    """Debug (MAXTEXT_VLLM_TORCH_DUMP_ROUND=N): dumps trainer params and emitted tensors of round N.

    Writes to $MAXTEXT_VLLM_TORCH_DUMP_DIR (default /workspace/sq_vllm_torch_dump)/round<N>/ on process 0:
    `trainer/<maxtext param path>[.layer<L>].npy` -- the trainer's live params (its own dtype) sliced to layer
    L for layers 0 and the last; `emitted/<rollout name>.npy` -- what the emitter publishes for the same layers
    (fp4 codes, scales, bf16); and `manifest.json` (names, dtypes, shapes, sha256, sharding).
    """
    base = os.environ.get("MAXTEXT_VLLM_TORCH_DUMP_DIR", "/workspace/sq_vllm_torch_dump")
    root = os.path.join(base, f"round{self._round}")
    is_writer = jax.process_index() == 0
    if is_writer:
      os.makedirs(os.path.join(root, "trainer"), exist_ok=True)
      os.makedirs(os.path.join(root, "emitted"), exist_ok=True)
    last = self.num_layers - 1
    manifest: dict[str, Any] = {
        "round": self._round,
        "sampler_tp": self.tp,
        "rollout_moe_dtype": self.moe_dtype,
        "moe_weight_block_size": self.moe_block_size,
        "name_prefix": self.name_prefix,
        "layers": [0, last],
        "trainer": {},
        "emitted": {},
    }

    def save(kind: str, name: str, arr: Any) -> None:
      host = _to_host(arr)  # collective on multi-controller: all processes run it
      if is_writer:
        entry = _save_npy(os.path.join(root, kind, name.replace("/", "_") + ".npy"), host)
        entry["sharding"] = str(getattr(arr, "sharding", None))
        manifest[kind][name] = entry

    # (a) Trainer params, as trained (not cast), for the dumped layers.
    for name in ("decoder.decoder_norm.scale",):
      if name in top:
        save("trainer", name, top[name])
    wanted = (
        "mlp.routed_experts.wi_0",
        "mlp.routed_experts.wi_1",
        "mlp.routed_experts.wi",
        "mlp.routed_experts.wo",
        "mlp.routed_experts.gate.kernel",
        "input_layernorm.scale",
        "attention.out_proj.kernel",
        "attention.attention.out.kernel",
    )
    for (kind, index, _), params in sorted(groups.items()):
      for name in wanted:
        if name not in params:
          continue
        x = params[name]
        picks = []
        if kind == "layer" and index in (0, last):
          picks = [(index, x)]
        elif kind == "local" and self.scan_layers:
          picks = [(0, self._unscan(self._unscan(x, 0), 0))]
        elif kind == "slot" and self.scan_layers:
          r = self.num_layers // self.cycle - 1
          if index == 0:
            picks.append((0, self._unscan(x, 0)))
          if index == self.cycle - 1:
            picks.append((r * self.cycle + index, self._unscan(x, r)))
        for layer, sl in picks:
          save("trainer", f"{kind}.{name}.layer{layer}", sl)
    # (b) Emitted tensors, in rollout naming, for the same layers.
    emitted_names = ["model.norm.weight"]
    for layer in (0, last):
      p = f"model.layers.{layer}."
      emitted_names += [
          p + _ROUTED_EXPERTS + n for n in ("w13_weight", "w13_weight_scale_inv", "w2_weight", "w2_weight_scale_inv")
      ]
      emitted_names += [p + "mlp.gate.weight", p + "input_layernorm.weight"]
      emitted_names += [p + "linear_attn.out_proj.weight", p + "self_attn.o_proj.weight"]
    for name in emitted_names:
      if name in out:
        save("emitted", self.name_prefix + name, out[name])
    if is_writer:
      with open(os.path.join(root, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=1)
      logger.warning(
          "VLLM_TORCH_DUMP round=%d wrote %d trainer + %d emitted tensors to %s",
          self._round,
          len(manifest["trainer"]),
          len(manifest["emitted"]),
          root,
      )

  def convert(self, state: Any) -> dict:
    """Returns a nested dict {model: {layers: {"<l>": {...}}}, lm_head: ...} of jax arrays."""
    flat = _strip_base(flatten_dict(_pure_dict(state)))
    top = {k: v for k, v in flat.items() if ".layers." not in k}
    layers = {k: v for k, v in flat.items() if ".layers." in k}
    out: dict[str, jax.Array] = {}
    out.update(self._run("top", self._top, top))

    # Group per scanned slot ("decoder.layers.layer_<s>.<rest>", cycle > 1), per
    # nested scannable block ("decoder.layers.local_layers.<rest>": slots
    # 0..cycle-2 stacked on scan_axis + 1; "decoder.layers.global_layer.<rest>":
    # the last slot), per scanned stack ("decoder.layers.<rest>", cycle == 1) or
    # per unscanned layer ("decoder.layers_<n>.<rest>").
    _LAYERS_N_RE = re.compile(r"^layers_(\d+)$")
    groups: dict[tuple[str, int, int | None], dict[str, jax.Array]] = {}
    for key, arr in layers.items():
      parts = key.split(".")
      idx = next(i for i, c in enumerate(parts) if c == "layers" or _LAYERS_N_RE.match(c))
      head, rest = parts[idx], parts[idx + 1 :]
      m_n = _LAYERS_N_RE.match(head)
      if m_n:  # unscanned
        groups.setdefault(("layer", int(m_n.group(1)), None), {})[".".join(rest)] = arr
        continue
      m_s = _LAYER_SLOT_RE.match(rest[0]) if rest else None
      if rest and rest[0] == "local_layers":
        groups.setdefault(("local", 0, None), {})[".".join(rest[1:])] = arr
      elif rest and rest[0] == "global_layer":
        groups.setdefault(("slot", self.cycle - 1, None), {})[".".join(rest[1:])] = arr
      elif m_s:
        groups.setdefault(("slot", int(m_s.group(1)), None), {})[".".join(rest[1:])] = arr
      else:
        groups.setdefault(("slot", 0, None), {})[".".join(rest)] = arr

    repeats = self.num_layers // self.cycle if self.scan_layers else 1
    for (kind, index, _), params in sorted(groups.items()):
      is_attn = self._is_attention_slot(params)
      names = sorted(params)
      scanned = kind in ("slot", "local") and self.scan_layers
      nested = kind == "local"

      def layer_fn(*arrays, _names=names, _is_attn=is_attn, _scanned=scanned, _nested=nested):
        n_idx = int(_scanned) + int(_nested)
        idx = arrays[len(arrays) - n_idx :]
        arrs = arrays[: len(arrays) - n_idx]
        repeat = idx[0] if _scanned else None
        p = {k: self._unscan(v, repeat) for k, v in zip(_names, arrs)}
        if _nested:  # after the repeat axis is gone, the local_layers slot axis sits at scan_axis
          p = {k: self._unscan(v, idx[-1]) for k, v in p.items()}
        o: dict[str, jax.Array] = {}
        self._common(p, "", o)
        (self._attn if _is_attn else self._gdn)(p, "", o)
        return o

      if kind == "layer":
        res = self._run(f"layer{index}", layer_fn, *[params[k] for k in names])
        for k, v in res.items():
          out[f"model.layers.{index}." + k] = v
        continue
      slots = range(self.cycle - 1) if nested else (index,)
      for repeat in range(repeats if scanned else 1):
        for slot in slots:
          layer = repeat * self.cycle + slot
          args = [params[k] for k in names] + ([jnp.int32(repeat)] if scanned else [])
          args += [jnp.int32(slot)] if nested else []
          # One trace per slot type: `repeat` (and the nested slot) are traced scalars (dynamic slices).
          tag = f"local-attn{is_attn}" if nested else f"slot{slot}-attn{is_attn}"
          res = self._run(tag, layer_fn, *args)
          for k, v in res.items():
            out[f"model.layers.{layer}." + k] = v

    if os.environ.get("MAXTEXT_VLLM_TORCH_BLOCK", "1") != "0":
      # Finish reading the trainer params before handing back: the next train step may donate them.
      jax.block_until_ready(out)
    self._round = getattr(self, "_round", -1) + 1
    if os.environ.get("MAXTEXT_VLLM_TORCH_DIGEST"):
      self._log_digests(out, groups)
    dump_round = os.environ.get("MAXTEXT_VLLM_TORCH_DUMP_ROUND")
    if dump_round is not None and int(dump_round) == self._round:
      self._dump(out, top, groups)
    total = sum(v.size * v.dtype.itemsize for v in out.values())
    logger.info("qwen3_5 -> vllm_torch layout: %d tensors, %.1f GiB, sampler tp=%d", len(out), total / 2**30, self.tp)
    return unflatten_dict({tuple((self.name_prefix + k).split(".")): v for k, v in out.items()})


def convert_for_vllm_torch(state: Any, config: Any, mesh: jax.sharding.Mesh, sampler_tp: int) -> dict:
  """One-shot helper (constructs the layout object each call; jit caches live on it)."""
  return Qwen35VllmTorchLayout(config, mesh, sampler_tp).convert(state)
