# FlashQLA 原理与 vLLM 0.18.1 Qwen3.5 集成方案

本文分两部分：

1. FlashQLA 的算法背景、核心优化和适用边界。
2. 在当前 vLLM 0.18.1-Qwen3.5 框架下应如何实现 FlashQLA 模块。

结论先行：FlashQLA 不应被当成普通 softmax attention backend 接入
`AttentionBackendEnum`。它更适合作为 Qwen3.5/Qwen3.6 Gated DeltaNet
`chunk_gated_delta_rule` 的 prefill kernel backend，接在当前
`Qwen3_5GatedDeltaNet -> ChunkGatedDeltaRule` 路径上。

## 1. FlashQLA 是什么

FlashQLA 全称可以理解为 Flash Qwen Linear Attention。公开项目
`QwenLM/FlashQLA` 将它描述为一个基于 TileLang 的高性能线性注意力 kernel
库，专门优化 Qwen3.5/Qwen3.6 系列使用的 Gated DeltaNet (GDN) Chunked
Prefill。

官方 README 给出的能力边界：

- 目标算子：GDN `chunk_gated_delta_rule`。
- 主要场景：prefill，尤其是长序列、小 head 数、TP 并行下的 chunked prefill。
- 加速目标：相对 FLA Triton kernel，forward 约 2-3 倍，backward 约 2 倍。
- 依赖：
  - NVIDIA SM90 或更高，也就是 Hopper/H200/H100 级别。
  - CUDA 12.8 或更高。
  - PyTorch 2.8 或更高。
- API 与 Flash Linear Attention (FLA) 风格保持一致。

FlashQLA 不是：

- 普通 softmax attention 的 FlashAttention 替代品。
- vLLM paged attention 的完整替代品。
- decode recurrent update 的完整替代品；公开 API 的重点是 chunked prefill。

## 2. Gated DeltaNet 背景

Qwen3.5 的 `linear_attention` 层使用 Gated DeltaNet。它维护每个 head 的状态矩阵
`S`，而不是像 softmax attention 那样缓存所有历史 K/V 再做 `QK^T`。

一个常见的单步形式可写为：

```text
g_t      = exp(alpha_t)              # 衰减门控，实际实现中常保存 log gate
beta_t   = sigmoid(b_t)              # 更新率
q_tilde  = l2norm(q_t)
k_tilde  = l2norm(k_t)

S_t = g_t * S_{t-1}
      + k_tilde_t outer [ beta_t * (v_t - (g_t * S_{t-1})^T k_tilde_t) ]

o_t = q_tilde_t^T * S_t / sqrt(d_k)
```

直观理解：

- `S_t` 是压缩后的历史记忆。
- `g_t` 控制旧记忆衰减，支持快速遗忘。
- delta rule 让模型对状态做选择性写入，而不是简单累加。
- `beta_t` 控制本 token 更新状态的强度。
- `q/k` L2 normalize 有利于稳定线性注意力状态更新。

vLLM 当前 Qwen3.5 实现中，`fused_gdn_gating()` 生成：

```text
g    = -exp(A_log) * softplus(a + dt_bias)
beta = sigmoid(b)
```

因此在实现 FlashQLA 时要特别确认外部库的 `g` 参数语义：它是期望 log gate，
还是已经 `exp` 过的 gate。当前 vLLM 的 FLA path 传入的是 `g` 本身，而
FlashInfer GDN 适配层会对 `g` 做 `exp(g)` 后再交给 FlashInfer kernel。
FlashQLA README 表示其高层 API 与 FLA 风格一致，最自然的接法是先按 FLA
语义传入 `g`，并用数值测试确认。

## 3. Chunked Prefill 为什么需要专门 kernel

GDN decode 可以按 token recurrent 更新：

```text
S_0 -> S_1 -> S_2 -> ... -> S_T
```

这对单 token decode 很自然，但 prefill 一次要处理整个 prompt。如果完全串行，
长 prompt 的并行度很差。Chunked prefill 把序列切成 chunk，在 chunk 内外利用
线性注意力的代数结构做并行扫描和重组。

难点包括：

- 每个 token 的 `g` 让历史状态以指数形式衰减。
- delta rule 里存在 `v - S^T k` 的状态依赖。
- q/k/v/g/beta 的 head 维度可能不同。
- 变长 batch 需要 `cu_seqlens`。
- 在 TP、小 head 数、长序列场景下，单个 kernel 的 SM 利用率可能不足。

FlashQLA 针对这些问题做三类优化：

1. **Gate-driven intra-card context parallelism**  
   利用 GDN gate 的指数衰减性质，在长序列、小 head 数、TP 场景自动增加卡内
   context parallelism，提高 SM 利用率。

2. **Hardware-friendly algebraic reformulation**  
   重写 GDN chunked prefill 的前向/反向计算，减少 Tensor Core、CUDA Core、
   SFU 开销，同时保持数值精度。

3. **TileLang fused warp-specialized kernels**  
   不是把所有步骤拆成很多小 kernel，也不是做一个巨大 monolithic kernel，
   而是围绕关键阶段做融合，并用 warpgroup specialization 重叠数据搬运、
   Tensor Core 计算和 CUDA Core 计算。

## 4. FlashQLA 与 vLLM 的张量语义契约

FlashQLA README 的高层 API 在这里仅作为 **shape contract** 参考，不是建议在
模型代码里直接堆调用逻辑。源码改造时真正要对齐的是 q/k/v/g/beta/state 的语义：

```python
from flash_qla import chunk_gated_delta_rule

o, final_state = chunk_gated_delta_rule(
    q=q,                         # [B, T, H_q, K]
    k=k,                         # [B, T, H_q, K]
    v=v,                         # [B, T, H_v, V]
    g=g,                         # [B, T, H_v]
    beta=beta,                   # [B, T, H_v]
    scale=scale,
    initial_state=initial_state, # optional, [B, H_v, K, V]
    output_final_state=True,
    cu_seqlens=cu_seqlens,
)
```

vLLM Qwen3.5 在 `Qwen3NextGatedDeltaNet._forward_core()` 的 prefill 分支中已经
整理出高度相近的张量：

```text
query_non_spec:       [1, T, H_k, D_k]
key_non_spec:         [1, T, H_k, D_k]
value_non_spec:       [1, T, H_v, D_v]
g_non_spec:           [1, T, H_v]
beta_non_spec:        [1, T, H_v]
initial_state:        [B, H_v, D_v, D_k] 或与当前 FLA path 约定一致的布局
non_spec_query_start_loc: cu_seqlens
```

实际接入时必须验证 `initial_state` 的最后两个维度顺序。FlashQLA README 写作
`[B, H_v, K, V]`，而 vLLM 当前 state 形状由
`MambaStateShapeCalculator.gated_delta_net_state_shape()` 和 FLA kernel 约定决定。
如果二者顺序不同，需要在 state layout adapter 中用 view/transpose 适配，并保证写回
`ssm_state` 的 layout 不变。

## 5. 当前 vLLM Qwen3.5 的 GDN kernel 选择

相关代码：

- `vllm/model_executor/models/qwen3_5.py`
  - `Qwen3_5GatedDeltaNet`
  - `Qwen3_5DecoderLayer`
  - `Qwen3_5ForCausalLMBase`
- `vllm/model_executor/models/qwen3_next.py`
  - `ChunkGatedDeltaRule`
  - `fi_chunk_gated_delta_rule`
  - `Qwen3NextGatedDeltaNet._forward_core()`
  - `gdn_attention_core`
  - `fused_gdn_gating`
- `vllm/v1/attention/backends/gdn_attn.py`
  - `GDNAttentionMetadataBuilder`
  - `GDNAttentionMetadata`
- `vllm/engine/arg_utils.py`
  - `--gdn-prefill-backend`

当前 CLI 支持：

```text
--gdn-prefill-backend flashinfer
--gdn-prefill-backend triton
```

内部配置写入：

```text
vllm_config.additional_config["gdn_prefill_backend"]
```

`ChunkGatedDeltaRule.__init__()` 根据该配置选择：

- `flashinfer`：如果 CUDA SM90 可用，走 FlashInfer GDN prefill。
- `triton`：走 vLLM 内置 FLA/Triton path。
- `auto`：当前倾向在 SM90 上用 FlashInfer，否则用 Triton/FLA。

## 6. 源码级改造原则：只替换 GDN chunked prefill stage

如果从源代码原理层面看，FlashQLA 接入不应该理解为“在某处调用一次
`flash_qla.chunk_gated_delta_rule`”。更准确的改造目标是：把 vLLM 当前
Qwen3.5 GDN core 分成稳定的五个 stage，然后只替换第四个 stage。

当前 `Qwen3NextGatedDeltaNet._forward_core()` 的真实计算边界是：

```text
stage 0: Qwen3_5GatedDeltaNet.forward()
         in_proj_qkvz / in_proj_ba
         -> mixed_qkv, z, b, a

stage 1: causal conv1d
         mixed_qkv -> conv 后的 q/k/v
         同时更新 conv_state

stage 2: rearrange q/k/v
         mixed_qkv_non_spec -> query_non_spec/key_non_spec/value_non_spec

stage 3: GDN gate
         a, b, A_log, dt_bias -> g_non_spec, beta_non_spec

stage 4: GDN chunked prefill
         query/key/value/g/beta/initial_state/cu_seqlens
         -> core_attn_out_non_spec, final_state

stage 5: state 写回和输出合并
         final_state -> ssm_state
         core_attn_out_non_spec -> core_attn_out
```

FlashQLA 应该替换的是 **stage 4**。不要在第一版里改：

- Qwen3.5 checkpoint 投影布局。
- `Qwen3_5GatedDeltaNet.forward()` 的三段结构。
- `torch.ops.vllm.gdn_attention_core` 这个 custom op 边界。
- `GDNAttentionMetadataBuilder` 的 prefill/decode/spec decode 分类。
- causal conv1d 的状态更新。
- decode 的 `fused_sigmoid_gating_delta_rule_update`。
- sampler、scheduler、OutputProcessor。

这样做的原因是：FlashQLA 优化的是 GDN chunked prefill 的并行 scan/reformulation
kernel，而不是完整 Qwen3.5 layer。源代码里只有 stage 4 同时满足：

1. 输入已经是 FlashQLA 需要的 q/k/v/g/beta。
2. batch 已经由 `GDNAttentionMetadata` 切成 non-spec prefill 片段。
3. 初始 recurrent state 已经从 `ssm_state` gather 出来。
4. 返回的 final state 可以直接写回 `ssm_state`。

### 6.1 先抽象 GDN prefill kernel，而不是把逻辑塞进模型类

当前 `ChunkGatedDeltaRule` 同时承担三件事：

1. 读取 `additional_config["gdn_prefill_backend"]`。
2. 判断 FlashInfer/Triton 可用性。
3. 调具体 kernel。

如果要从源码结构上接 FlashQLA，建议把“GDN prefill kernel 选择”从
`Qwen3NextGatedDeltaNet` 模型逻辑里抽出来，形成一个很薄的内部抽象，例如：

```text
vllm/model_executor/layers/gdn/prefill.py
  GDNPrefillBackendName = Literal["auto", "triton", "flashinfer", "flashqla"]
  GDNPrefillInputs
  GDNPrefillKernel
  TritonFLAPrefillKernel
  FlashInferPrefillKernel
  FlashQLAPrefillKernel
  select_gdn_prefill_kernel(...)
```

其中 `GDNPrefillInputs` 不是为了包装 API，而是为了把源码里的语义固定下来：

```text
q:             [1, T, H_k, D_k]，conv 后、可选 L2 norm 前/后需明确
k:             [1, T, H_k, D_k]
v:             [1, T, H_v, D_v]
log_gate:      [1, T, H_v]，当前 vLLM 的 g 是负值 log/decay 语义
beta:          [1, T, H_v]
initial_state: [B, H_v, D_v, D_k]，vLLM ssm_state 原生布局
cu_seqlens:    non_spec_query_start_loc
scale:         D_k ** -0.5
```

这个抽象的价值在于：后续所有 backend 都必须声明自己接受的是哪一种 gate 语义、
哪一种 state layout、是否在 kernel 内做 q/k L2 norm。FlashQLA 的差异就不会
散落在 `qwen3_next.py` 的模型代码里。

### 6.2 源码里必须显式处理的三类语义差异

#### 6.2.1 gate 语义：log gate 还是 exp gate

当前 vLLM 的 `fused_gdn_gating()` 生成：

```text
g = -exp(A_log) * softplus(a + dt_bias)
beta = sigmoid(b)
```

这个 `g` 更接近 log decay / negative decay 参数。现有源码里已经有一个信号：

- FLA/Triton path：把 `g` 原样传给 `fla_chunk_gated_delta_rule`。
- FlashInfer path：在 `fi_chunk_gated_delta_rule()` 中把 `g` 转成 `exp(g)`。

因此源代码改造时不能只“换函数名”。需要在 `FlashQLAPrefillKernel` 中明确：

```text
if FlashQLA 语义 == FLA 语义:
    flashqla_g = g
elif FlashQLA 语义 == FlashInfer 语义:
    flashqla_g = exp(g.float())
else:
    fail fast
```

这一步必须由数值测试决定，而不是从函数名猜测。测试应固定同一组 q/k/v/g/beta
和 initial_state，比较 FLA/Triton 输出和 FlashQLA 输出，确认是否需要 `exp`。

#### 6.2.2 state layout：vLLM 原生是 `[H_v, D_v, D_k]`

`MambaStateShapeCalculator.gated_delta_net_state_shape()` 定义的 temporal state 是：

```text
(num_v_heads / tp, head_v_dim, head_k_dim)
```

也就是每个 sequence slot 的 `ssm_state` 逻辑布局为：

```text
[H_v, D_v, D_k]
```

而 FlashQLA README 示例写的是：

```text
initial_state: [B, H_v, K, V]
```

如果 FlashQLA 真的要求 `[H_v, D_k, D_v]`，源码里就需要在 stage 4 前后做布局适配：

```text
vllm_initial_state = ssm_state[indices]          # [B, H_v, D_v, D_k]
flashqla_state = transpose_last2(vllm_initial_state)

flashqla_out, flashqla_final_state = FlashQLA(...)

vllm_final_state = transpose_last2(flashqla_final_state)
ssm_state[indices] = vllm_final_state
```

但这个 transpose 可能引入额外 copy。更好的源码策略是：

1. 先写一个 layout adapter，保证正确性。
2. benchmark 后再决定是否在 FlashQLA kernel 侧支持 vLLM 原生 `[D_v, D_k]`
   layout，避免 prefill 热路径多一次 transpose/copy。

#### 6.2.3 q/k L2 norm：避免重复 normalize

当前 `_forward_core()` 调用：

```text
self.chunk_gated_delta_rule(..., use_qk_l2norm_in_kernel=True)
```

也就是说，FLA path 预期 kernel 内部对 q/k 做 L2 normalize。FlashInfer 适配层
目前会在 Python 侧调用 `l2norm_fwd(q)` 和 `l2norm_fwd(k)`，再进 FlashInfer。

FlashQLA 接入时源码必须选一个明确策略：

- 如果 FlashQLA kernel 内部包含 L2 norm：保持 `q/k` 原样传入。
- 如果 FlashQLA kernel 不包含 L2 norm：在 `FlashQLAPrefillKernel` 中复用
  `l2norm_fwd()`。
- 不允许同时做两次 L2 norm。

所以 `FlashQLAPrefillKernel` 的源代码里应该保留一个显式开关或断言，而不是把
`use_qk_l2norm_in_kernel` 悄悄忽略。

### 6.3 `_forward_core()` 的源码修改方式

`_forward_core()` 中 stage 4 当前是：

```text
initial_state = ssm_state[non_spec_state_indices_tensor].contiguous()
initial_state[~has_initial_state, ...] = 0
core_attn_out_non_spec, last_recurrent_state = self.chunk_gated_delta_rule(...)
ssm_state[non_spec_state_indices_tensor] = last_recurrent_state.to(ssm_state.dtype)
```

源码级改造后，这里仍然应该保持这个控制流，只把
`self.chunk_gated_delta_rule` 的实现替换成 backend-neutral kernel object：

```text
initial_state = gather_vllm_ssm_state(...)
initial_state = zero_missing_initial_state(initial_state, has_initial_state)

core_attn_out_non_spec, final_state = self.gdn_prefill_kernel(
    q=query_non_spec,
    k=key_non_spec,
    v=value_non_spec,
    g=g_non_spec,
    beta=beta_non_spec,
    initial_state=initial_state,
    cu_seqlens=non_spec_query_start_loc,
    output_final_state=True,
    semantic_context={
        "state_layout": "vllm_hdv_dk",
        "gate_semantics": "log_decay",
        "qk_l2norm": "kernel",
    },
)

ssm_state[non_spec_state_indices_tensor] = adapt_state_back(final_state)
```

这里的重点不是 `semantic_context` 这个具体名字，而是源码必须显式保存这三种
语义，不能靠读者猜。

### 6.4 `ChunkGatedDeltaRule` 应该从 CustomOp 变成 kernel selector 吗

当前 `ChunkGatedDeltaRule` 继承 `CustomOp`。如果保持最小改动，可以继续沿用它，
但建议把它的角色收敛为 selector：

```text
ChunkGatedDeltaRule
  __init__:
      self.kernel = select_gdn_prefill_kernel(...)

  forward:
      return self.kernel.forward(...)
```

这样 `Qwen3NextGatedDeltaNet` 不需要知道 FlashQLA、FlashInfer、FLA 的区别。

如果未来 GDN 被更多模型复用，可以进一步把 `ChunkGatedDeltaRule` 移出
`qwen3_next.py`，例如放到：

```text
vllm/model_executor/layers/gdn/chunked_prefill.py
```

这比把更多 backend 判断堆在 `qwen3_next.py` 里更可维护。

### 6.5 为什么不改 `GDNAttentionMetadataBuilder`

FlashQLA 不需要新的调度语义。它仍然使用：

- `num_prefills`
- `has_initial_state`
- `non_spec_query_start_loc`
- `non_spec_state_indices_tensor`
- spec/non-spec token reorder

这些已经由 `GDNAttentionMetadataBuilder` 产出。除非 FlashQLA 要求额外的
block-level planning tensor，否则不应修改 metadata builder。第一版可以在
FlashQLA kernel 内部根据 `cu_seqlens` 自己做 chunk planning。

如果后续为了性能需要提前构造 TileLang plan，可以再给 `GDNAttentionMetadata`
增加可选字段，例如：

```text
flashqla_chunk_plan: torch.Tensor | None
flashqla_split_k: torch.Tensor | None
```

但这属于性能优化阶段，不是正确性接入的必要条件。

### 6.6 为什么不改 decode

FlashQLA 公开重点是 chunked prefill。当前 decode 在源码里走：

```text
fused_sigmoid_gating_delta_rule_update(...)
```

这个路径按 token 更新 `ssm_state`，并且有 packed non-spec decode fast path。
把 decode 强行并入 FlashQLA prefill kernel 会破坏：

- decode CUDA graph 捕获假设。
- spec decode 的 state index 处理。
- packed recurrent decode fast path。
- 单 token latency。

因此第一版源码原则是：

```text
prefill: 可选 FlashQLA
decode: 保持现有 fused recurrent update
```

## 7. 推荐集成方式：新增 GDN prefill backend

推荐实现目标：

```bash
vllm serve <qwen3.5-model> --gdn-prefill-backend flashqla
```

以及可选的自动选择：

```bash
vllm serve <qwen3.5-model> --gdn-prefill-backend auto
```

其中 `auto` 可以按策略选择：

```text
FlashQLA 可用 -> FlashQLA
否则 FlashInfer GDN 可用 -> FlashInfer
否则 -> Triton/FLA
```

为了保守，也可以先只支持显式 `flashqla`，不改变 `auto` 默认优先级，避免用户在
未预期的环境中触发新的 TileLang/JIT 编译路径。

### 7.1 为什么不做普通 AttentionBackend

vLLM 普通 `AttentionBackendEnum` 面向的是：

```text
Attention.forward(q, k, v, kv_cache, attn_metadata)
```

也就是 full attention / paged KV cache 路径。Qwen3.5 GDN 路径不是这个接口：

- 它由 `Qwen3_5GatedDeltaNet.forward()` 调用自定义 op。
- 它使用 `MambaSpec` state cache，而不是 `FullAttentionSpec` KV cache。
- 它的 metadata 是 `GDNAttentionMetadata`，不是 FlashAttention/Triton
  metadata。
- 它的核心 prefill 算子是 `chunk_gated_delta_rule(q, k, v, g, beta, state)`。

所以最小且贴合现有架构的改法是扩展 `ChunkGatedDeltaRule` 的 backend，而不是
新增 `AttentionBackendEnum.FLASH_QLA`。

## 8. 代码改造清单

### 8.1 CLI 和配置

文件：`vllm/engine/arg_utils.py`

把类型和 choices 从：

```python
gdn_prefill_backend: Literal["flashinfer", "triton"] | None = None
```

扩展为：

```python
gdn_prefill_backend: Literal["flashinfer", "triton", "flashqla"] | None = None
```

并把 parser choices 改成：

```python
choices=["flashinfer", "triton", "flashqla"]
```

如果希望支持文档化的 `auto` 显式值，也可以把 choices 扩成：

```python
choices=["auto", "flashinfer", "triton", "flashqla"]
```

不过当前实现用 `None` 表示 auto，因此不一定需要新增 `auto` choice。

### 8.2 FlashQLAPrefillKernel 的源码职责

建议不要把 FlashQLA 代码写成一个裸函数散落在 `qwen3_next.py`。源码上应该有一个
清晰的 `FlashQLAPrefillKernel`，它只负责 **stage 4 的语义适配和 kernel 执行**。

推荐文件位置：

```text
vllm/model_executor/layers/gdn/prefill.py
```

或在第一版为了减少文件移动，先放在 `qwen3_next.py`，但类边界仍按下面设计。

`FlashQLAPrefillKernel` 至少要承担以下职责：

```text
FlashQLAPrefillKernel.forward(inputs):
    1. validate_platform()
       - CUDA
       - SM90+
       - flash_qla import 成功
       - 必要时校验 CUDA/PyTorch 版本

    2. canonicalize_qk()
       - 判断 FlashQLA 是否已经在 kernel 内做 L2 norm
       - 如果没有，复用 l2norm_fwd(q/k)
       - 禁止重复 normalize

    3. canonicalize_gate()
       - vLLM g 是 log/negative-decay 语义
       - 根据 FlashQLA 实际语义决定传 g 还是 exp(g)
       - 这个分支必须由数值测试锁定

    4. canonicalize_state_layout()
       - vLLM ssm_state 是 [B, H_v, D_v, D_k]
       - 如果 FlashQLA 要 [B, H_v, D_k, D_v]，在这里转置
       - 返回 final_state 前转回 vLLM 原生 layout

    5. run_flashqla_prefill()
       - 只执行 GDN chunked prefill
       - 不碰 conv_state
       - 不碰 decode recurrent update
       - 不碰 core_attn_out 的最终 merge 逻辑

    6. normalize_return_protocol()
       - 始终返回 (output, final_state)
       - output shape 要和 FLA path 一致
       - final_state dtype/layout 要能写回 ssm_state
```

也就是说，外部 FlashQLA 函数调用只是第 5 步。真正的源码改造重点是前后四个
语义桥接步骤。

一个更接近源码设计的伪结构是：

```text
class FlashQLAPrefillKernel:
    name = "flashqla"

    def __init__(self, qk_norm_mode, gate_mode, state_layout):
        self.qk_norm_mode = qk_norm_mode
        self.gate_mode = gate_mode
        self.state_layout = state_layout

    def forward(self, inputs):
        q, k = self._adapt_qk_norm(inputs.q, inputs.k)
        gate = self._adapt_gate(inputs.g)
        state = self._adapt_state_to_flashqla(inputs.initial_state)

        output, final_state = self._run(q, k, inputs.v, gate, inputs.beta, state)

        final_state = self._adapt_state_to_vllm(final_state)
        return output, final_state
```

其中 `_run()` 才是具体调用 FlashQLA kernel 的地方。其余方法是为了保证 vLLM
源码的状态语义不被外部 kernel 反向污染。

### 8.3 可用性检测

建议新增轻量 helper：

```python
def _flashqla_is_available() -> bool:
    if not current_platform.is_cuda():
        return False
    if not current_platform.is_device_capability(90):
        return False
    try:
        import flash_qla  # noqa: F401
    except ImportError:
        return False
    return True
```

如果要严格匹配官方要求，可以额外检查：

```python
torch.version.cuda >= "12.8"
torch.__version__ >= "2.8"
```

版本字符串比较要使用 `packaging.version.parse`，不要用普通字符串比较。

### 8.4 ChunkGatedDeltaRule 后端选择

当前 `ChunkGatedDeltaRule.__init__()` 中：

```python
backend = additional_config.get("gdn_prefill_backend", "auto")
```

建议改成三路选择：

```text
backend == "flashqla":
    如果可用，使用 FlashQLA。
    如果不可用，显式选择时建议 raise RuntimeError，避免用户以为已启用。

backend == "flashinfer":
    保持当前逻辑。

backend == "triton":
    保持当前 FLA/Triton 逻辑。

backend == "auto":
    第一阶段建议保持现状，不自动启用 FlashQLA。
    等测试覆盖和依赖环境稳定后，可改为 FlashQLA > FlashInfer > Triton。
```

实现后 `ChunkGatedDeltaRule` 不需要暴露 backend-specific `forward_*()` 这类模型侧分支，
而是持有一个统一 kernel：

```text
class ChunkGatedDeltaRule(CustomOp):
    def __init__(self):
        self.kernel = select_gdn_prefill_kernel(vllm_config)

    def forward(self, ...):
        inputs = GDNPrefillInputs(...)
        return self.kernel.forward(inputs)
```

这样 `_forward_core()` 和 Qwen3.5/Qwen3Next 模型类都不直接感知 FlashQLA 的
gate/layout/qk-norm 细节。

### 8.5 warmup 和 JIT 编译

`Qwen3NextGatedDeltaNet._warmup_prefill_kernels()` 已经会在 profile 阶段用
`T = 16, 32, 64` 的 dummy 张量调用 `self.chunk_gated_delta_rule()`，目的是在
KV/Mamba cache 大量分配前完成 autotune/JIT。

FlashQLA 基于 TileLang，首次调用也可能触发编译。因此应复用这条 warmup 路径，
并在 log 中明确：

```text
Using FlashQLA GDN prefill kernel; first run may JIT-compile TileLang kernels.
```

如果 FlashQLA 对不同 head 配置、TP 配置、chunk size 还有额外编译 key，warmup
长度和张量形状需要覆盖 Qwen3.5 实际配置。

### 8.6 dependency 管理

不要把 FlashQLA 作为 vLLM 默认强依赖，建议做 optional dependency：

```text
flash_qla import 成功且平台满足条件 -> 可用
否则 -> 不可用
```

原因：

- FlashQLA 当前硬件/软件要求高。
- vLLM 的通用 wheel 不一定使用 CUDA 12.8 / PyTorch 2.8。
- 非 Hopper 环境不应因为缺少 FlashQLA 影响普通 Qwen3.5 推理。

如果需要在项目依赖中声明，建议放入专门 extra，例如：

```text
pip install vllm[flashqla]
```

但实际是否能发布到 PyPI、包名是否稳定，需要以 FlashQLA 项目发布状态为准。

## 9. 端到端数据路径：接入 FlashQLA 后

接入后，Qwen3.5 linear attention prefill 路径应变成：

```text
Qwen3_5DecoderLayer.forward()
  -> Qwen3_5GatedDeltaNet.forward()
      -> in_proj_qkvz / in_proj_ba
      -> torch.ops.vllm.gdn_attention_core(...)
          -> Qwen3NextGatedDeltaNet._forward_core()
              -> causal_conv1d_fn(...)
              -> fused_gdn_gating(...)
              -> ChunkGatedDeltaRule.kernel.forward()
                  -> FlashQLAPrefillKernel
              -> write final_state back to ssm_state
      -> RMSNormGated(core_attn_out, z)
      -> out_proj
```

decode 路径保持：

```text
fused_sigmoid_gating_delta_rule_update(...)
```

除非 FlashQLA 后续提供专门 decode update kernel，否则不建议把 decode 也强行接到
FlashQLA prefill API。

## 10. 数值兼容性检查

FlashQLA 接入最容易出错的点：

1. **g 的语义**  
   vLLM FLA path 传 `g`，FlashInfer path 传 `exp(g)`。FlashQLA 若与 FLA 一致，
   应传 `g`；否则需要显式转换。

2. **state layout**  
   README 写 `[B, H_v, K, V]`，vLLM state 可能是 `[B, H_v, D_v, D_k]`
   或 kernel 内部约定的等价布局。必须用测试确认。

3. **q/k L2 norm**  
   vLLM 调用 `chunk_gated_delta_rule(..., use_qk_l2norm_in_kernel=True)`。
   FlashQLA 如果不支持该参数，就要确认它默认是否做 L2 norm。否则需要在
   `FlashQLAPrefillKernel` 的 q/k adapter 中调用 `l2norm_fwd(q)` 和
   `l2norm_fwd(k)`。

4. **dtype**  
   `g` 在 vLLM 中是 float32，`beta` 可能跟随输入 dtype。FlashQLA 若要求特定 dtype，
   kernel adapter 要做最小必要转换，并避免破坏最终 state dtype。

5. **varlen batch**  
   `cu_seqlens` 必须和 `non_spec_query_start_loc` 一致。spec decode 混合场景中，
   FlashQLA 只应处理 non-spec prefill 分支。

6. **output_final_state**  
   prefill 需要 final state 写回 `ssm_state`。如果 `output_final_state=False`
   用于 warmup 或特殊路径，返回协议要和现有 FLA path 对齐。

## 11. 测试方案

### 11.1 单元测试：CLI 和配置

覆盖：

- `--gdn-prefill-backend flashqla` 能被 parser 接受。
- `EngineArgs.gdn_prefill_backend` 会写入 `additional_config["gdn_prefill_backend"]`。
- 非法值仍被拒绝。

可参考：

- `vllm/engine/arg_utils.py`
- 现有 engine args 测试文件。

### 11.2 单元测试：backend selection

用 monkeypatch 模拟：

- 非 CUDA 环境。
- CUDA 但非 SM90。
- SM90 但 `flash_qla` import 失败。
- SM90 且 `flash_qla` import 成功。

验证显式 `flashqla` 的行为。推荐显式选择不可用时 fail fast：

```text
RuntimeError: GDN prefill backend 'flashqla' requires flash_qla, CUDA >= 12.8,
PyTorch >= 2.8, and SM90+.
```

### 11.3 kernel 数值测试

在 H100/H200 上构造 Qwen3.5 典型 shape：

```text
B: 1..N
T: 16, 32, 64, 256, 4096
H_k: Qwen3.5 TP 后 key heads
H_v: Qwen3.5 TP 后 value heads
D_k: linear_key_head_dim
D_v: linear_value_head_dim
```

比较：

```text
FLA/Triton chunk_gated_delta_rule
FlashQLA chunk_gated_delta_rule
```

检查：

- output max/mean error
- final_state max/mean error
- varlen `cu_seqlens`
- `has_initial_state=True/False`
- dtype: bf16/fp16

### 11.4 模型级 smoke test

在支持 FlashQLA 的环境运行：

```bash
vllm serve <Qwen3.5 model> --gdn-prefill-backend flashqla
```

或离线：

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="<Qwen3.5 model>",
    engine_args={"gdn_prefill_backend": "flashqla"},
)
out = llm.generate(["你好，介绍一下 Gated DeltaNet"], SamplingParams(max_tokens=32))
```

实际 API 参数写法需以 vLLM 当前 `LLM` 构造参数为准；核心验证点是
`additional_config["gdn_prefill_backend"] == "flashqla"`。

### 11.5 性能测试

至少比较：

- Triton/FLA
- FlashInfer GDN
- FlashQLA

指标：

- prefill latency
- end-to-end time to first token
- long prompt throughput
- 显存峰值
- 首次请求 JIT 编译耗时和 warmup 效果

必须区分：

- 首次运行，包括 JIT/TileLang 编译。
- warmup 后稳定运行。

## 12. 可能的代码结构

推荐结构化版本：

```text
vllm/engine/arg_utils.py
  - gdn_prefill_backend Literal/choices 增加 flashqla

vllm/model_executor/layers/gdn/prefill.py
  - GDNPrefillInputs
  - GDNPrefillKernel
  - TritonFLAPrefillKernel
  - FlashInferPrefillKernel
  - FlashQLAPrefillKernel
  - select_gdn_prefill_kernel()

vllm/model_executor/models/qwen3_next.py
  - ChunkGatedDeltaRule 持有 self.kernel
  - ChunkGatedDeltaRule.forward() 委托 self.kernel.forward()
  - Qwen3NextGatedDeltaNet._forward_core() 控制流不变
```

如果第一版只做最小侵入，也可以先不新建目录，而是在 `qwen3_next.py` 中按同样
类边界实现：

```text
class GDNPrefillInputs
class TritonFLAPrefillKernel
class FlashInferPrefillKernel
class FlashQLAPrefillKernel
def select_gdn_prefill_kernel(...)
```

但不建议长期把 backend 选择、平台探测、layout/gate 语义适配继续堆在
`Qwen3NextGatedDeltaNet` 模型类里，因为这些逻辑不是模型结构，而是 GDN prefill
kernel 层的职责。

最终希望源码依赖方向是：

```text
Qwen3_5GatedDeltaNet / Qwen3NextGatedDeltaNet
  -> ChunkGatedDeltaRule
      -> GDNPrefillKernel interface
          -> FlashQLAPrefillKernel / FlashInferPrefillKernel / TritonFLAPrefillKernel
```

## 13. 与现有 attention backend 体系的关系

当前仓库有两套相关但不同的后端体系：

### 13.1 普通 attention backend

文件：

- `vllm/v1/attention/backends/registry.py::AttentionBackendEnum`
- `vllm/v1/attention/selector.py::get_attn_backend`
- `vllm/model_executor/layers/attention/attention.py`

面向 full attention，处理：

- paged KV cache
- q/k/v softmax attention
- FlashAttention/FlashInfer/Triton/FlexAttention

### 13.2 Mamba/GDN attention backend

文件：

- `vllm/v1/attention/backends/registry.py::MambaAttentionBackendEnum`
- `vllm/v1/attention/selector.py::get_mamba_attn_backend`
- `vllm/v1/attention/backends/gdn_attn.py`
- `vllm/model_executor/layers/mamba/abstract.py`

面向 Mamba-like / linear attention state cache，处理：

- `MambaSpec`
- conv/SSM/GDN state
- GDN metadata

FlashQLA 属于第二类中的一个 GDN prefill kernel，而不是第一类 full attention
backend。

## 14. 实施风险和建议

| 风险 | 说明 | 建议 |
| --- | --- | --- |
| 依赖版本过高 | FlashQLA 要求 CUDA 12.8+、PyTorch 2.8+ | 做 optional import，显式选择不可用时报错 |
| state layout 不一致 | vLLM 与 FlashQLA 对 `[K, V]` 维度顺序可能不同 | 先写 kernel 对比测试，再接模型 |
| g 语义不一致 | FLA 和 FlashInfer 适配层对 `g` 的处理不同 | 用小 shape 比较 output/final_state，明确是否需要 `exp` |
| JIT 编译耗时 | TileLang 首次运行可能编译 | 复用 `_warmup_prefill_kernels()`，并记录日志 |
| auto 行为改变 | 默认启用新 kernel 可能影响稳定性 | 第一阶段只支持显式 `flashqla` |
| decode 覆盖不足 | FlashQLA 公开重点是 prefill | decode 暂不改，保留现有 recurrent update |
| 非 Qwen3.5 模型误用 | GDN path 也被其他 hybrid 模型复用 | 后端名是 GDN prefill backend，应保证 shape/semantics 通用或加模型限制 |

## 15. 推荐分阶段路线

### 阶段 1：显式实验开关

- 增加 `--gdn-prefill-backend flashqla`。
- 仅显式选择时启用。
- 不改变 `auto`。
- 不改 decode。
- 做 FLA vs FlashQLA 数值测试。

### 阶段 2：稳定性和性能验证

- 在 H100/H200 上跑 Qwen3.5 dense/MoE、多种 TP 和 prompt 长度。
- 确认 warmup 能覆盖 TileLang 编译 key。
- 加入 CI 中可跳过的 GPU 标记测试。

### 阶段 3：auto 策略

在满足以下条件后，考虑：

```text
auto: FlashQLA -> FlashInfer -> Triton/FLA
```

前提：

- FlashQLA 包发布稳定。
- vLLM 目标 CUDA/PyTorch 环境满足要求。
- Qwen3.5/Qwen3.6 覆盖充分。
- 回退逻辑和错误信息清晰。

## 16. 最终落点

在 vLLM 0.18.1-Qwen3.5 中，FlashQLA 的最佳落点是：

```text
Qwen3.5 linear_attention prefill
  -> Qwen3_5GatedDeltaNet
  -> Qwen3NextGatedDeltaNet._forward_core()
  -> ChunkGatedDeltaRule
  -> flash_qla.chunk_gated_delta_rule
```

这条路径能最大限度复用 vLLM 已有的：

- request 调度
- chunked prefill 批处理
- `GDNAttentionMetadataBuilder`
- Mamba/GDN state cache
- Qwen3.5 projection、gating、output projection
- sampler 和输出处理

同时只替换最需要优化的 GDN chunked prefill kernel，工程风险相对可控。
