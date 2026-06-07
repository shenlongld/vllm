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
FlashInfer GDN wrapper 会对 `g` 做 `exp(g)` 后再调用 FlashInfer。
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

## 4. FlashQLA API 与 vLLM 当前张量是否匹配

FlashQLA README 的高层 API：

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
如果二者顺序不同，需要在 wrapper 中用 view/transpose 适配，并保证写回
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

## 6. 推荐集成方式：新增 GDN prefill backend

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

### 6.1 为什么不做普通 AttentionBackend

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

## 7. 代码改造清单

### 7.1 CLI 和配置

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

### 7.2 FlashQLA wrapper

文件：`vllm/model_executor/models/qwen3_next.py`

新增 wrapper，形态类似当前 `fi_chunk_gated_delta_rule()`：

```python
def flashqla_chunk_gated_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor,
    output_final_state: bool,
    cu_seqlens: torch.LongTensor | None = None,
    use_qk_l2norm_in_kernel: bool = True,
):
    from flash_qla import chunk_gated_delta_rule as chunk_gated_delta_rule_flashqla

    if not use_qk_l2norm_in_kernel:
        # 如果 FlashQLA 只支持 kernel 内 L2 norm，需要在这里明确报错；
        # 如果支持原始 q/k，则按 API 参数透传。
        ...

    return chunk_gated_delta_rule_flashqla(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        scale=q.shape[-1] ** -0.5,
        initial_state=initial_state,
        output_final_state=output_final_state,
        cu_seqlens=cu_seqlens,
    )
```

需要在真实实现中处理：

- `initial_state` layout 是否和 FlashQLA 一致。
- FlashQLA 返回的 `final_state` dtype/layout 是否可直接写回 `ssm_state`。
- q/k L2 norm 是由 FlashQLA 内部完成，还是需要复用 `l2norm_fwd()`。
- `g` 是否要 `exp(g)`。
- `output_final_state=False` 时返回值是否和当前 FLA path 一致。

### 7.3 可用性检测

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

### 7.4 ChunkGatedDeltaRule 后端选择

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

实现后可得到：

```python
if use_flashqla:
    self._forward_method = self.forward_flashqla
elif use_flashinfer:
    self._forward_method = self.forward_cuda
else:
    self._forward_method = self.forward_native
```

并新增：

```python
def forward_flashqla(...):
    return flashqla_chunk_gated_delta_rule(...)
```

### 7.5 warmup 和 JIT 编译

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

### 7.6 dependency 管理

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

## 8. 端到端数据路径：接入 FlashQLA 后

接入后，Qwen3.5 linear attention prefill 路径应变成：

```text
Qwen3_5DecoderLayer.forward()
  -> Qwen3_5GatedDeltaNet.forward()
      -> in_proj_qkvz / in_proj_ba
      -> torch.ops.vllm.gdn_attention_core(...)
          -> Qwen3NextGatedDeltaNet._forward_core()
              -> causal_conv1d_fn(...)
              -> fused_gdn_gating(...)
              -> ChunkGatedDeltaRule.forward_flashqla()
                  -> flash_qla.chunk_gated_delta_rule(...)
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

## 9. 数值兼容性检查

FlashQLA 接入最容易出错的点：

1. **g 的语义**  
   vLLM FLA path 传 `g`，FlashInfer path 传 `exp(g)`。FlashQLA 若与 FLA 一致，
   应传 `g`；否则需要显式转换。

2. **state layout**  
   README 写 `[B, H_v, K, V]`，vLLM state 可能是 `[B, H_v, D_v, D_k]`
   或 kernel 内部约定的等价布局。必须用测试确认。

3. **q/k L2 norm**  
   vLLM 调用 `chunk_gated_delta_rule(..., use_qk_l2norm_in_kernel=True)`。
   FlashQLA 如果不支持该参数，就要确认它默认是否做 L2 norm。否则需要在 wrapper
   前调用 `l2norm_fwd(q)` 和 `l2norm_fwd(k)`。

4. **dtype**  
   `g` 在 vLLM 中是 float32，`beta` 可能跟随输入 dtype。FlashQLA 若要求特定 dtype，
   wrapper 要做最小必要转换，并避免破坏最终 state dtype。

5. **varlen batch**  
   `cu_seqlens` 必须和 `non_spec_query_start_loc` 一致。spec decode 混合场景中，
   FlashQLA 只应处理 non-spec prefill 分支。

6. **output_final_state**  
   prefill 需要 final state 写回 `ssm_state`。如果 `output_final_state=False`
   用于 warmup 或特殊路径，返回协议要和现有 FLA path 对齐。

## 10. 测试方案

### 10.1 单元测试：CLI 和配置

覆盖：

- `--gdn-prefill-backend flashqla` 能被 parser 接受。
- `EngineArgs.gdn_prefill_backend` 会写入 `additional_config["gdn_prefill_backend"]`。
- 非法值仍被拒绝。

可参考：

- `vllm/engine/arg_utils.py`
- 现有 engine args 测试文件。

### 10.2 单元测试：backend selection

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

### 10.3 kernel 数值测试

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

### 10.4 模型级 smoke test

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

### 10.5 性能测试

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

## 11. 可能的代码结构

最小改动版本：

```text
vllm/engine/arg_utils.py
  - gdn_prefill_backend Literal/choices 增加 flashqla

vllm/model_executor/models/qwen3_next.py
  - 新增 flashqla_chunk_gated_delta_rule()
  - 新增 _flashqla_is_available()
  - ChunkGatedDeltaRule 增加 forward_flashqla()
  - ChunkGatedDeltaRule.__init__ 增加选择逻辑
```

如果希望结构更清晰，可以把 wrapper 拆到新文件：

```text
vllm/model_executor/layers/fla/ops/flashqla.py
```

或：

```text
vllm/model_executor/layers/gdn/flashqla.py
```

但当前 GDN 相关调用集中在 `qwen3_next.py`，第一版可以先保持局部改动，等多个模型
复用后再抽象。

## 12. 与现有 attention backend 体系的关系

当前仓库有两套相关但不同的后端体系：

### 12.1 普通 attention backend

文件：

- `vllm/v1/attention/backends/registry.py::AttentionBackendEnum`
- `vllm/v1/attention/selector.py::get_attn_backend`
- `vllm/model_executor/layers/attention/attention.py`

面向 full attention，处理：

- paged KV cache
- q/k/v softmax attention
- FlashAttention/FlashInfer/Triton/FlexAttention

### 12.2 Mamba/GDN attention backend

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

## 13. 实施风险和建议

| 风险 | 说明 | 建议 |
| --- | --- | --- |
| 依赖版本过高 | FlashQLA 要求 CUDA 12.8+、PyTorch 2.8+ | 做 optional import，显式选择不可用时报错 |
| state layout 不一致 | vLLM 与 FlashQLA 对 `[K, V]` 维度顺序可能不同 | 先写 kernel 对比测试，再接模型 |
| g 语义不一致 | FLA 和 FlashInfer wrapper 对 `g` 的处理不同 | 用小 shape 比较 output/final_state，明确是否需要 `exp` |
| JIT 编译耗时 | TileLang 首次运行可能编译 | 复用 `_warmup_prefill_kernels()`，并记录日志 |
| auto 行为改变 | 默认启用新 kernel 可能影响稳定性 | 第一阶段只支持显式 `flashqla` |
| decode 覆盖不足 | FlashQLA 公开重点是 prefill | decode 暂不改，保留现有 recurrent update |
| 非 Qwen3.5 模型误用 | GDN path 也被其他 hybrid 模型复用 | 后端名是 GDN prefill backend，应保证 shape/semantics 通用或加模型限制 |

## 14. 推荐分阶段路线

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

## 15. 最终落点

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
