# vLLM Qwen3.5 推理全流程梳理

本文面向当前仓库的 vLLM V1 引擎和 Qwen3.5 实现，按照一个输入元素 `x`
从外部请求进入系统，到模型 forward、采样、输出回传的路径展开。这里的 `x`
可以是自然语言文本片段、OpenAI chat message 中的一段内容、已经编码好的
token id，或者多模态场景中插入到文本 token 序列里的占位元素。进入 GPU
执行前，它最终都会被规整为一批扁平化 token、position、采样参数和调度元数据。

## 1. 先看 Qwen3.5 在仓库中的定位

Qwen3.5 的主要实现文件是：

- `vllm/model_executor/models/qwen3_5.py`
- `vllm/model_executor/models/qwen3_next.py`
- `vllm/v1/attention/backends/gdn_attn.py`
- `vllm/model_executor/layers/mamba/abstract.py`

注册入口在 `vllm/model_executor/models/registry.py`：

- `Qwen3_5ForConditionalGeneration -> qwen3_5.Qwen3_5ForConditionalGeneration`
- `Qwen3_5MoeForConditionalGeneration -> qwen3_5.Qwen3_5MoeForConditionalGeneration`
- `Qwen3_5MTP` / `Qwen3_5MoeMTP` 用于 MTP speculative 路径

Qwen3.5 不是单纯的普通 decoder-only softmax attention 模型。当前实现把
Qwen3.5 建成 Qwen3Next 风格的混合架构：

- `Qwen3_5ForConditionalGeneration`：多模态外壳，内部持有视觉塔和
  `language_model`。
- `Qwen3_5ForCausalLM` / `Qwen3_5MoeForCausalLM`：纯语言模型核心。
- `Qwen3_5Model`：embedding、decoder layers、final norm。
- `Qwen3_5DecoderLayer`：根据 `config.layer_types` 在每层选择：
  - `linear_attention`：`Qwen3_5GatedDeltaNet`，也就是 Gated DeltaNet
    线性注意力。
  - `full_attention`：`Qwen3NextAttention`，也就是普通 causal softmax
    attention。
- MLP 部分根据模型类型选择 dense MLP 或 sparse MoE。

因此，Qwen3.5 的“注意力”有两条路径：

1. full attention 层走 vLLM 标准 `Attention` 后端、KV cache 和 paged attention。
2. linear attention 层走 GDN/Mamba 风格状态缓存、`GDNAttentionMetadata`、
   causal conv1d 和 gated delta rule。

## 2. 全局时序图

```mermaid
flowchart TD
    X["输入 x: text / token ids / chat messages / multimodal placeholders"]
    R["Renderer / tokenizer / input preprocessor"]
    EReq["EngineCoreRequest(prompt_token_ids, sampling_params, mm_features...)"]
    FE["LLMEngine / AsyncLLM frontend"]
    Core["EngineCore"]
    Sch["Scheduler + KV/Mamba cache manager"]
    Exec["Executor"]
    Runner["GPUModelRunner"]
    Meta["Attention metadata builders"]
    Model["Qwen3_5ForConditionalGeneration / Qwen3_5ForCausalLM"]
    Layers["Qwen3_5DecoderLayer x N"]
    GDN["linear_attention: Qwen3_5GatedDeltaNet"]
    Full["full_attention: Qwen3NextAttention -> Attention backend"]
    Logits["compute_logits"]
    Sample["Sampler"]
    OutProc["OutputProcessor + detokenizer"]
    Y["输出 token / text / OpenAI response"]

    X --> R --> EReq --> FE --> Core --> Sch --> Exec --> Runner
    Runner --> Meta --> Model --> Layers
    Layers --> GDN --> Logits
    Layers --> Full --> Logits
    Logits --> Sample --> Sch --> Core --> FE --> OutProc --> Y
```

## 3. 输入元素 x 如何变成 EngineCoreRequest

### 3.1 OpenAI Server 路径

典型在线服务入口是 OpenAI 兼容 API：

1. HTTP 层接收 chat/completion 请求。
2. Chat renderer 把 messages、tools、reasoning 相关配置转成 prompt 文本或 token。
3. tokenizer 把文本 `x_text` 编码成 `prompt_token_ids = [x_0, x_1, ...]`。
4. 输入处理器把 prompt、采样参数、多模态特征封装成 `EngineCoreRequest`。

关键文件：

- `vllm/entrypoints/openai/chat_completion/api_router.py`
- `vllm/entrypoints/openai/chat_completion/serving.py`
- `vllm/renderers/base.py`
- `vllm/renderers/hf.py`
- `vllm/v1/engine/input_processor.py`

对于用户给出的 `x`：

- 如果 `x` 是 chat message，先走 chat template 和 tokenizer。
- 如果 `x` 已经是 `TokensPrompt`，可以直接成为 token id 序列。
- 如果 `x` 带图像/视频，文本侧会有多模态占位 token，真实特征通过
  `mm_features` 随请求进入后续流程。

### 3.2 Python 离线路径

离线 API 入口是 `vllm/entrypoints/llm.py` 的 `LLM.generate()`。它最终也会将
输入规整为 prompt token、采样参数和 request id，然后调用同一套 V1 engine。

### 3.3 EngineCoreRequest 的意义

`EngineCoreRequest` 是前端到 engine core 的边界对象，核心字段包括：

- `request_id`
- `prompt_token_ids`
- `prompt_embeds`
- `mm_features`
- `sampling_params`
- adapter、LoRA、trace、priority 等运行时信息

从这一步开始，`x` 不再以原始字符串存在，而是进入“token 序列 + 元数据”的
推理世界。

## 4. Engine frontend 到 EngineCore

前端对象包括：

- 同步：`vllm/v1/engine/llm_engine.py::LLMEngine`
- 异步：`vllm/v1/engine/async_llm.py::AsyncLLM`
- 兼容别名：
  - `vllm/engine/llm_engine.py::LLMEngine = V1LLMEngine`
  - `vllm/engine/async_llm_engine.py::AsyncLLMEngine = AsyncLLM`

主要流程：

1. `LLMEngine.add_request()` / `AsyncLLM.add_request()`
2. `InputProcessor.process_inputs()`
3. `EngineCoreClient.add_request()`
4. 通过 in-process 或 ZMQ/multiprocessing 通道把请求送到 `EngineCore`

进入 `EngineCore` 后，请求会变成内部 `Request` 对象，并进入 scheduler 的
waiting/running 队列。

## 5. EngineCore.step：一次推理 step 的骨架

`vllm/v1/engine/core.py::EngineCore.step()` 是核心循环。一次 step 可以抽象为：

```text
scheduler_output = Scheduler.schedule()
model_output = Executor.execute_model(scheduler_output)
sampled = Executor.sample_tokens(...)
engine_outputs = Scheduler.update_from_output(scheduler_output, sampled)
```

其中：

- `Scheduler.schedule()` 决定本 step 哪些 request 可以运行、每个 request
  运行多少 token、是否是 prefill/chunked prefill/decode 混合批。
- cache manager 为 full attention 分配 KV blocks，为 GDN/Mamba 层分配状态页。
- `Executor` 把调度结果发给 worker。
- worker 的 `GPUModelRunner` 准备张量并调用 Qwen3.5 模型。
- sampler 生成下一个 token。
- scheduler 更新 request 状态、停止条件、输出 token。

V1 调度不是简单的“先全部 prefill，再全部 decode”两阶段状态机。它以
`num_computed_tokens`、`num_tokens_with_spec`、KV/Mamba cache 预算为中心，
允许 chunked prefill、decode、spec decode 在同一个 step 中组合。

## 6. GPUModelRunner：把调度结果变成模型输入

关键文件是 `vllm/v1/worker/gpu_model_runner.py`。它负责：

1. 接收 `SchedulerOutput`。
2. 更新 request 到 runner 内部状态。
3. 构建本 step 的扁平化 `input_ids`。
4. 构建 `positions`。
5. 构建 `slot_mapping`、block table 和 attention metadata。
6. 设置 `forward_context`。
7. 调用 `self.model(...)`。
8. 对最后一个 pipeline rank 的 hidden states 调 `compute_logits()`。
9. 暂存 logits/hidden states，再由 `sample_tokens()` 采样。

模型看到的不是二维 `[batch, seq]`，而是按本 step 实际要算的 token 拼接后的
扁平张量：

```text
input_ids:  [num_scheduled_tokens]
positions:  [num_scheduled_tokens] 或多模态 mrope 形态
hidden:     [num_scheduled_tokens, hidden_size]
```

对于输入元素 `x_i`，它在 runner 中会对应一个 token id 和一个 position。它
属于哪个 request、在逻辑序列的哪个位置、写入哪个 cache block/state slot，
由调度元数据和 cache 元数据共同决定。

## 7. Qwen3.5 模型 forward 主路径

### 7.1 多模态外壳

`Qwen3_5ForConditionalGeneration` 包含视觉塔和语言模型。多模态推理时：

1. 视觉塔处理 image/video 输入。
2. `_merge_multimodal_embeddings()` 把视觉 embeddings 合并到文本 embeddings。
3. `forward()` 调用 `self.language_model.model(...)`。

纯文本时，可以理解为直接进入语言模型：

```text
Qwen3_5ForCausalLM.forward()
  -> Qwen3_5Model.forward()
```

### 7.2 Qwen3_5Model.forward

`Qwen3_5Model` 继承 Qwen3Next 的模型骨架。主要步骤：

1. pipeline first rank：
   - `input_ids -> embed_tokens(input_ids)`，或直接使用 `inputs_embeds`。
   - 初始化 `residual = None`。
2. 逐层调用 `Qwen3_5DecoderLayer`。
3. pipeline 中间 rank 返回 `IntermediateTensors`。
4. pipeline last rank 做 final RMSNorm。

抽象代码形态：

```text
hidden_states = embed(x_i)
residual = None
for layer in layers:
    hidden_states, residual = layer(positions, hidden_states, residual)
hidden_states = final_norm(hidden_states, residual)
```

## 8. Qwen3_5DecoderLayer：混合 attention 层

`Qwen3_5DecoderLayer` 根据 `layer_type` 分两类：

```text
if layer_type == "linear_attention":
    Qwen3_5GatedDeltaNet(...)
elif layer_type == "full_attention":
    Qwen3NextAttention(...)
```

每层的共同骨架：

1. `input_layernorm`
2. attention 或 GDN
3. 可选 layer scale
4. `post_attention_layernorm`
5. dense MLP 或 sparse MoE
6. 返回新的 `hidden_states, residual`

因此，输入元素 `x_i` 的 hidden state 在每层都会经历：

```text
norm(x_i)
  -> linear_attention 或 full_attention
  -> residual merge
  -> norm
  -> MLP/MoE
```

## 9. linear_attention：Qwen3_5GatedDeltaNet 路径

`Qwen3_5GatedDeltaNet` 是 Qwen3.5 最关键的特殊路径。它继承
`Qwen3NextGatedDeltaNet`，但覆盖了投影权重布局，以适配 Qwen3.5 checkpoint：

- `create_qkvz_proj()`：把 `in_proj_qkv` 和 `in_proj_z` 融合到
  `in_proj_qkvz`。
- `create_ba_proj()`：把 `in_proj_b` 和 `in_proj_a` 融合到 `in_proj_ba`。
- `forward()` 中 Qwen3.5 不需要 Qwen3Next 的 query/key/value 重排逻辑。

### 9.1 输入投影

对本层输入 hidden states：

```text
mixed_qkvz = in_proj_qkvz(hidden_states)
mixed_qkv, z = split(mixed_qkvz)
ba = in_proj_ba(hidden_states)
b, a = chunk(ba)
```

其中：

- `mixed_qkv` 包含 GDN 的 q/k/v。
- `z` 是输出门控/归一化相关分支。
- `a`、`b` 经过 gating 逻辑生成 GDN 的 `g` 和 `beta`。

### 9.2 gdn_attention_core 自定义 op

Qwen3.5 forward 调用：

```text
torch.ops.vllm.gdn_attention_core(
    mixed_qkv, b, a, core_attn_out, layer_prefix
)
```

该 op 在 `qwen3_next.py` 中通过 `direct_register_custom_op()` 注册。它不是完整
attention 层，而只包住“causal conv1d + recurrent GDN core”这一段：

```text
gdn_attention_core(...)
  -> get_forward_context()
  -> forward_context.no_compile_layers[layer_name]
  -> layer._forward_core(...)
```

这样做的目的：

- 投影和输出投影仍留在普通 PyTorch/vLLM layer 中。
- GDN core 可以避开部分 torch.compile 限制。
- forward context 能提供本 step 的 `GDNAttentionMetadata` 和 state cache。

### 9.3 GDN metadata

GDN metadata 来自 `vllm/v1/attention/backends/gdn_attn.py`：

- `GDNAttentionBackend`
- `GDNAttentionMetadataBuilder`
- `GDNAttentionMetadata`

`Qwen3NextGatedDeltaNet.mamba_type` 返回 `"gdn_attention"`。它通过
`MambaBase.get_kv_cache_spec()` 暴露 `MambaSpec`，再由
`MAMBA_TYPE_TO_BACKEND_MAP` 映射到 `GDN_ATTN` 后端。

GDN metadata 会区分：

- prefill token 数
- decode token 数
- speculative decode token 数
- 是否有初始 state
- spec/non-spec 的 token 重排索引
- Mamba/GDN state block table
- causal conv1d metadata

### 9.4 GDN state cache

GDN 不使用普通 full attention 的 K/V cache。它的 cache 是 Mamba 风格状态：

```text
kv_cache = (conv_state, ssm_state)
```

状态形状由 `Qwen3NextGatedDeltaNet.get_state_shape()` 和
`MambaStateShapeCalculator.gated_delta_net_state_shape()` 决定。Qwen3.5 在
`get_mamba_state_shape_from_config()` 中按：

- tensor parallel size
- `linear_num_key_heads`
- `linear_num_value_heads`
- `linear_key_head_dim`
- `linear_value_head_dim`
- `linear_conv_kernel_dim`
- speculative token 数

计算 state cache 的形状。

Qwen3.5 当前不支持 `--mamba-cache-mode=all`，会要求使用 align 或其他受支持模式。

### 9.5 GDN prefill 和 decode 的计算分支

在 `_forward_core()` 中：

1. 取出 `forward_context.attn_metadata[self.prefix]`。
2. 取出本层 `conv_state` 和 `ssm_state`。
3. 对 `mixed_qkv` 先做 causal conv1d：
   - prefill：`causal_conv1d_fn`
   - decode：`causal_conv1d_update`
4. 把 conv 后的 q/k/v reshape 成：
   - `q`: `[1, T, H_k, D_k]`
   - `k`: `[1, T, H_k, D_k]`
   - `v`: `[1, T, H_v, D_v]`
5. prefill 时通过 `fused_gdn_gating()` 生成：
   - `g = -exp(A_log) * softplus(a + dt_bias)`
   - `beta = sigmoid(b)`
6. prefill 调用 `self.chunk_gated_delta_rule(...)`。
7. decode 调用 `fused_sigmoid_gating_delta_rule_update(...)` 或 packed decode
   fast path。
8. 把 final recurrent state 写回 `ssm_state`。
9. 把 attention core 输出写到 `core_attn_out`。

对单个输入 token `x_i` 来说，GDN 层不是回看完整历史 KV，而是读取并更新一个
按 head 维护的 recurrent state：

```text
state_i = GDNUpdate(state_{i-1}, q_i, k_i, v_i, g_i, beta_i)
out_i = Project(query_i, state_i)
```

prefill 时为了并行，会把序列按 chunk 组织；decode 时通常是一步一步更新 state。

### 9.6 输出投影

GDN core 生成 `core_attn_out` 后，Qwen3.5 做：

```text
core_attn_out = RMSNormGated(core_attn_out, z)
core_attn_out = rearrange(... h d -> ... (h d))
output = out_proj(core_attn_out)
```

随后回到 decoder layer 的残差和 MLP/MoE 流程。

## 10. full_attention：Qwen3NextAttention 路径

full attention 层是普通 causal attention：

```text
qkv = qkv_proj(hidden_states)
q, k, v = split(qkv)
q = q_norm(q)
k = k_norm(k)
q, k = rotary_emb(positions, q, k)
attn_output = Attention(q, k, v)
optional sigmoid gate
output = o_proj(attn_output)
```

其中 `Attention` 是标准 vLLM attention layer：

- 文件：`vllm/model_executor/layers/attention/attention.py`
- backend 选择：`vllm/v1/attention/selector.py`
- CUDA 常见后端：
  - FlashAttention
  - FlashInfer
  - Triton attention
  - FlexAttention fallback

full attention 使用 paged KV cache：

```text
K/V of x_i -> slot_mapping -> physical KV block
attention(q_i, K_cache[0..i], V_cache[0..i])
```

注意：这条 full attention 路径和 FlashQLA 不是同一类算子。FlashQLA 目标是 GDN
chunked prefill，而不是 softmax attention 的替代品。

## 11. logits 和采样

Qwen3.5 模型 forward 返回 hidden states 后：

1. `Qwen3_5ForCausalLMBase.compute_logits()`
2. `LogitsProcessor(lm_head, hidden_states)`
3. `GPUModelRunner.sample_tokens()`
4. `vllm/v1/sample/sampler.py::Sampler`

采样器根据 `SamplingParams` 执行：

- temperature
- top-k / top-p
- min-p
- repetition / presence / frequency penalty
- bad words / allowed token masks
- greedy 或 multinomial sampling
- logprobs 计算

输出是新的 token id，例如 `y_t`。

在 autoregressive decode 中，`y_t` 会成为下一轮 step 的输入 token：

```text
x_{next} = y_t
```

因此，用户看到的是循环：

```text
输入 prompt tokens -> prefill -> sample y_0
y_0 -> decode -> sample y_1
y_1 -> decode -> sample y_2
...
```

## 12. Scheduler 输出回传和文本组装

采样结果回到 scheduler：

1. `Scheduler.update_from_output()` 更新 request 的 token 序列。
2. 检查 stop token、stop string、max tokens、EOS。
3. 构造 `EngineCoreOutput`。
4. 前端 `OutputProcessor.process_outputs()` 做增量 detokenize。
5. OpenAI serving 层组装 streaming chunk 或 full response。

关键文件：

- `vllm/v1/core/sched/scheduler.py`
- `vllm/v1/engine/output_processor.py`
- `vllm/outputs.py`
- `vllm/entrypoints/openai/chat_completion/serving.py`

对外部用户来说，最终看到的是：

- OpenAI compatible JSON
- streaming delta
- 或 `LLM.generate()` 返回的 `RequestOutput`

## 13. x 的完整生命周期小结

以一个文本 token `x_i` 为例：

```text
1. x_i 来自 tokenizer，成为 prompt_token_ids 的一个元素。
2. request 被 InputProcessor 封装为 EngineCoreRequest。
3. Scheduler 决定 x_i 在哪个 step 被计算。
4. KV/Mamba cache manager 为 x_i 所属 request 准备 cache/state 位置。
5. GPUModelRunner 把 x_i 放进扁平 input_ids，并生成 position 和 metadata。
6. embedding 把 x_i 变为 hidden vector。
7. 每个 Qwen3.5 decoder layer 处理该 hidden vector：
   a. linear_attention 层：读写 GDN conv_state/ssm_state。
   b. full_attention 层：读写 paged K/V cache。
   c. MLP/MoE 更新 hidden vector。
8. final norm 后得到最后层 hidden state。
9. lm_head + logits_processor 得到 vocabulary logits。
10. sampler 选出下一个 token y。
11. output processor 把 y detokenize 成文本片段。
12. y 在下一轮 decode 中成为新的输入 token。
```

## 14. 关键代码索引

| 子系统 | 文件 / 符号 |
| --- | --- |
| OpenAI chat 入口 | `vllm/entrypoints/openai/chat_completion/api_router.py` |
| OpenAI serving | `vllm/entrypoints/openai/chat_completion/serving.py` |
| Renderer / tokenizer | `vllm/renderers/base.py`, `vllm/renderers/hf.py` |
| 输入处理 | `vllm/v1/engine/input_processor.py` |
| 同步 engine | `vllm/v1/engine/llm_engine.py` |
| 异步 engine | `vllm/v1/engine/async_llm.py` |
| Engine core | `vllm/v1/engine/core.py` |
| Scheduler | `vllm/v1/core/sched/scheduler.py` |
| KV cache manager | `vllm/v1/core/kv_cache_manager.py`, `vllm/v1/core/single_type_kv_cache_manager.py` |
| Worker | `vllm/v1/worker/gpu_worker.py` |
| GPU runner | `vllm/v1/worker/gpu_model_runner.py` |
| Qwen3.5 主实现 | `vllm/model_executor/models/qwen3_5.py` |
| Qwen3Next/GDN 基类 | `vllm/model_executor/models/qwen3_next.py` |
| GDN metadata backend | `vllm/v1/attention/backends/gdn_attn.py` |
| Mamba/GDN cache spec | `vllm/model_executor/layers/mamba/abstract.py`, `vllm/v1/kv_cache_interface.py` |
| 标准 attention layer | `vllm/model_executor/layers/attention/attention.py` |
| attention backend 选择 | `vllm/v1/attention/selector.py` |
| attention backend registry | `vllm/v1/attention/backends/registry.py` |
| Sampler | `vllm/v1/sample/sampler.py` |
| 输出处理 | `vllm/v1/engine/output_processor.py` |

## 15. 排查推理问题时的观察点

如果 Qwen3.5 推理结果、性能或显存异常，建议按顺序看：

1. 输入是否按预期被 tokenizer 和 renderer 处理。
2. `config.layer_types` 是否正确区分 linear/full attention。
3. `--mamba-cache-mode` 是否设置为 Qwen3.5 支持的模式。
4. full attention backend 是否符合硬件和 dtype。
5. GDN prefill backend 是 Triton/FLA 还是 FlashInfer。
6. `GDNAttentionMetadata` 中 prefill/decode/spec decode 分类是否符合请求状态。
7. GDN state cache 是否被正确索引并写回。
8. sampler 参数和 stop 条件是否导致输出提前结束。
