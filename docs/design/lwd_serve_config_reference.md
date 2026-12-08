# LWD 五模型 `vllm serve` 参数对照

集中式主栏统一取社区 `vllm-project/vllm-ascend` 的 `v0.30.0` 正式 tag，采用单机集中式示例。HCCL 和 UCX 列记录桌面边侧命令实际传入的参数。`—` 表示命令未显式传入。备注中的边侧规则以解析后的 `lwd_config.role=edge` 为准，HCCL 和 UCX 都适用。[社区正式版](https://github.com/vllm-project/vllm-ascend/releases/tag/v0.30.0)

Qwen3.8-27B 的两列边侧值按 Qwen3.6-27B 脚本整理，仅供参考。模型路径和拓扑文件使用占位值，IP、端口及容量参数待核对。边侧脚本缺省的选项保留为缺省，已知默认值单独标注。

## Qwen3.6-27B

集中式采用 Atlas 800I A2/A3 单机 W8A8。[集中式单机命令](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/Qwen3.5-27B-Qwen3.6-27B.md#L301-L321) · HCCL 命令 `qwen3.6-edge-hccl.sh:35` · UCX 命令 `qwen3.6-edge-ucx.sh:34`

| 参数 | 集中式单机 | HCCL 边侧 | UCX 边侧 | 备注 |
| --- | --- | --- | --- | --- |
| 模型路径 | `Eco-Tech/Qwen3.6-27B-w8a8` | `/weight/Qwen3.6-27B` | `/weight/Qwen3.6-27B` | — |
| `--served-model-name` | `qwen3.6` | `qwen3.6` | `qwen3.6` | — |
| `--host` | `0.0.0.0` | `0.0.0.0` | `0.0.0.0` | — |
| `--port` | `8000` | `8015` | `7500` | — |
| `--master-addr` | — | `76.76.26.194` | `194.32.1.2` | — |
| `--master-port` | — | `12501` | `29525` | — |
| `--data-parallel-size` | `1` | —（默认 `1`） | —（默认 `1`） | **已有校验。** LWD 边侧启动时 DP 必须为 `1`，省略时按默认值参与校验。 |
| `--tensor-parallel-size` | `2` | `1` | `1` | **需校验。** LWD 边侧有效 TP 必须为 `1`。HCCL 已检查 TP 与拓扑 ranks 一致，UCX 需在启动阶段检查 TP。 |
| `--pipeline-parallel-size` | —（默认 `1`） | `1` | `1` | **已有校验。** LWD 边侧 PP 必须为 `1`，省略时按默认值参与校验。 |
| `--quantization` | `ascend` | — | — | **需校验。** 非量化权重省略 `--quantization`。量化权重使用与权重元数据匹配的量化方式。边侧实际权重量化状态需核对。 |
| `--dtype` | `bfloat16` | — | — | — |
| `--max-model-len` | `133120` | `262144` | `262144` | — |
| `--max-num-batched-tokens` | `16384` | `8192` | `8192` | — |
| `--max-num-seqs` | `32` | `128` | `128` | — |
| `--gpu-memory-utilization` | `0.85` | `0.92` | `0.92` | — |
| `--trust-remote-code` | 启用 | 启用 | 启用 | — |
| `--reasoning-parser` | `qwen3` | — | — | — |
| `--allowed-local-media-path` | `/` | — | — | — |
| `--mm-encoder-tp-mode` | `data` | — | — | — |
| `--mm-processor-cache-gb` | `0` | — | `0` | 边侧仅在 UCX 脚本显式设置，值与集中式相同。 |
| `--mm-processor-cache-type` | `shm` | — | `shm` | 边侧仅在 UCX 脚本显式设置，值与集中式相同。UCX 模板原拼写为 `--mm_processor_cache_type="shm"`。 |
| Prefix cache | —（默认开启） | `--no-enable-prefix-caching` | `--no-enable-prefix-caching` | — |
| `--async-scheduling` | — | 启用 | 启用 | — |
| `--speculative-config` | `{"method":"qwen3_5_mtp","num_speculative_tokens":3}` | — | — | **需校验。** LWD 边侧禁用投机推理，样例均省略 `--speculative-config`。 |
| `--compilation-config.cudagraph_mode` | `FULL_DECODE_ONLY` | `NONE` | `NONE` | **需校验。** LWD 边侧最终生效的图模式必须为 `NONE`。 |
| `--compilation-config.cudagraph_capture_sizes` | `[1,4,8,12,16,20,24,28,32,36,40,44,48,52,56,60,64,68,72,76,80,84,88,92,96,100,104,108,112,116,120,124,128]` | — | — | — |
| `--additional-config.enable_cpu_binding` | `true` | `true` | `true` | — |
| `--additional-config.lwd_config.path` | — | `/home/g30057870/1e1c/qwen/194-189/hccl/lwd_topology.yaml` | `/home/w00984835/1e1c/ucx/qwen3.6_194_193/cfg_130_15_single_host.yaml` | **已有校验。** 解析拓扑并校验配置。UCX 命令通过该路径选择 Host 数据面，属于 **UCX 传输**。 |
| `--additional-config.lwd_config.role` | — | `edge` | `edge` | **已有校验。** 边侧使用 `edge`。按解析后的角色触发边侧校验。 |
| `--additional-config.lwd_config.instance_id` | — | `0` | `0` | **已有校验。** 实例 ID 必须存在于拓扑的 `edges` 中。 |

## Qwen3.8-27B

集中式采用 Atlas 800I A2/A3 单机 W8A8。[集中式单机命令](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/Qwen3.8-27B.md#L384-L405) · HCCL 模板 `qwen3.6-edge-hccl.sh:35` · UCX 模板 `qwen3.6-edge-ucx.sh:34`

| 参数 | 集中式单机 | HCCL 边侧（参考） | UCX 边侧（参考） | 备注 |
| --- | --- | --- | --- | --- |
| 模型路径 | `Eco-Tech/Qwen3.8-27B-w8a8` | `<Qwen3.8-27B 本地权重路径>` | `<Qwen3.8-27B 本地权重路径>` | — |
| `--served-model-name` | `qwen3.8` | `qwen3.8` | `qwen3.8` | — |
| `--host` | `0.0.0.0` | `0.0.0.0` | `0.0.0.0` | — |
| `--port` | `8000` | `8015` | `7500` | — |
| `--master-addr` | — | `76.76.26.194` | `194.32.1.2` | — |
| `--master-port` | — | `12501` | `29525` | — |
| `--data-parallel-size` | `1` | —（默认 `1`） | —（默认 `1`） | **已有校验。** LWD 边侧启动时 DP 必须为 `1`，省略时按默认值参与校验。 |
| `--tensor-parallel-size` | `2` | `1` | `1` | **需校验。** LWD 边侧有效 TP 必须为 `1`。HCCL 已检查 TP 与拓扑 ranks 一致，UCX 需在启动阶段检查 TP。 |
| `--pipeline-parallel-size` | —（默认 `1`） | `1` | `1` | **已有校验。** LWD 边侧 PP 必须为 `1`，省略时按默认值参与校验。 |
| `--quantization` | `ascend` | — | — | **需校验。** 非量化权重省略 `--quantization`。量化权重使用与权重元数据匹配的量化方式。边侧实际权重量化状态需核对。 |
| `--dtype` | `bfloat16` | — | — | — |
| `--max-model-len` | `133120` | `262144` | `262144` | — |
| `--max-num-batched-tokens` | `16384` | `8192` | `8192` | — |
| `--max-num-seqs` | `32` | `128` | `128` | — |
| `--gpu-memory-utilization` | `0.85` | `0.92` | `0.92` | — |
| `--trust-remote-code` | 启用 | 启用 | 启用 | — |
| `--reasoning-parser` | `qwen3` | — | — | — |
| `--allowed-local-media-path` | `/` | — | — | — |
| `--mm-encoder-tp-mode` | `data` | — | — | — |
| `--mm-processor-cache-gb` | `0` | — | `0` | 边侧仅在 UCX 参考模板显式设置，值与集中式相同。 |
| `--mm-processor-cache-type` | `shm` | — | `shm` | 边侧仅在 UCX 参考模板显式设置，值与集中式相同。UCX 模板原拼写为 `--mm_processor_cache_type="shm"`。 |
| Prefix cache | `--enable-prefix-caching` | `--no-enable-prefix-caching` | `--no-enable-prefix-caching` | — |
| `--async-scheduling` | — | 启用 | 启用 | — |
| `--speculative-config` | `{"method":"qwen3_5_mtp","num_speculative_tokens":3}` | — | — | **需校验。** LWD 边侧禁用投机推理，样例均省略 `--speculative-config`。 |
| `--compilation-config.cudagraph_mode` | `FULL_DECODE_ONLY` | `NONE` | `NONE` | **需校验。** LWD 边侧最终生效的图模式必须为 `NONE`。 |
| `--compilation-config.cudagraph_capture_sizes` | `[1,4,8,12,16,20,24,28,32,36,40,44,48,52,56,60,64,68,72,76,80,84,88,92,96,100,104,108,112,116,120,124,128]` | — | — | — |
| `--additional-config.enable_cpu_binding` | `true` | `true` | `true` | — |
| `--additional-config.lwd_config.path` | — | `<Qwen3.8 HCCL 拓扑 YAML>` | `<Qwen3.8 UCX 拓扑 YAML>` | **已有校验。** 解析拓扑并校验配置。UCX 命令通过该路径选择 Host 数据面，属于 **UCX 传输**。 |
| `--additional-config.lwd_config.role` | — | `edge` | `edge` | **已有校验。** 边侧使用 `edge`。以下发给引擎的解析结果为准应用边侧规则。 |
| `--additional-config.lwd_config.instance_id` | — | `0` | `0` | **已有校验。** 实例 ID 必须存在于拓扑的 `edges` 中。 |

## DeepSeek-V4-Flash

集中式采用 A3 单机 W8A8 + DSpark。[集中式单机命令](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L285-L313) · HCCL 命令 `dsv4-edge-hccl.sh:23` · UCX 命令 `dsv4-edge-ucx.sh:35`

| 参数 | 集中式单机 | HCCL 边侧 | UCX 边侧 | 备注 |
| --- | --- | --- | --- | --- |
| 模型路径 | `/path/to/DeepSeek-V4-Flash-0731-w8a8` | `/weight/DeepSeek-V4-Flash-w8a8-mtp` | `/weight/DeepSeek-V4-Flash-w8a8-mtp` | — |
| `--served-model-name` | `dsv4` | `dsv4` | `dsv4` | — |
| `--host` | — | `0.0.0.0` | `0.0.0.0` | — |
| `--port` | `8000` | `6500` | `6500` | — |
| `--master-addr` | — | `76.76.26.194` | `194.32.2.2` | — |
| `--master-port` | — | `12511` | `29525` | — |
| `--data-parallel-size` | `4` | `1` | —（默认 `1`） | **已有校验。** LWD 边侧启动时 DP 必须为 `1`，省略时按默认值参与校验。 |
| `--tensor-parallel-size` | `4` | `1` | `1` | **需校验。** LWD 边侧有效 TP 必须为 `1`。HCCL 已检查 TP 与拓扑 ranks 一致，UCX 需在启动阶段检查 TP。 |
| `--pipeline-parallel-size` | —（默认 `1`） | —（默认 `1`） | `1` | **已有校验。** LWD 边侧 PP 必须为 `1`，省略时按默认值参与校验。边侧仅在 UCX 脚本显式设置。 |
| `--enable-expert-parallel` | 启用 | — | 启用 | 边侧仅在 UCX 脚本显式设置，值与集中式相同。 |
| `--quantization` | `ascend` | `ascend` | `ascend` | **需校验。** 非量化权重省略 `--quantization`。量化权重使用与权重元数据匹配的量化方式。 |
| `--max-model-len` | `1048576` | `133120` | `133120` | — |
| `--max-num-batched-tokens` | `10240` | `8192` | `8192` | — |
| `--max-num-seqs` | `64` | `120` | `120` | — |
| `--gpu-memory-utilization` | `0.9` | `0.9` | `0.90` | — |
| `--block-size` | `32` | `128` | `128` | — |
| `--safetensors-load-strategy` | — | — | `prefetch` | **已有通用校验。** 多线程加载仅允许 `lazy` 或省略加载策略。边侧仅在 UCX 脚本显式设置。 |
| `--model-loader-extra-config.enable_multithread_load` | `true` | `true` | — | **已有通用校验。** 多线程加载与 `prefetch` 互斥。 |
| `--model-loader-extra-config.num_threads` | `128` | `128` | — | **已有通用校验。** 显式设置时须为正整数。`128` 是脚本值。 |
| `--trust-remote-code` | — | — | 启用 | 边侧仅在 UCX 脚本显式设置。 |
| `--tokenizer-mode` | `deepseek_v4` | `deepseek_v4` | `deepseek_v4` | — |
| `--tool-call-parser` | `deepseek_v4` | `deepseek_v4` | `deepseek_v4` | — |
| `--reasoning-parser` | `deepseek_v4` | `deepseek_v4` | `deepseek_v4` | — |
| `--enable-auto-tool-choice` | 启用 | 启用 | 启用 | — |
| Prefix cache | — | `--no-enable-prefix-caching` | `--no-enable-prefix-caching` | — |
| `--enable-chunked-prefill` | — | — | 启用 | 边侧仅在 UCX 脚本显式设置。 |
| `--attention_config.indexer_kv_dtype` | `int8` | — | `int8` | 边侧仅在 UCX 脚本显式设置，值与集中式相同。 |
| `--async-scheduling` | — | — | 启用 | 边侧仅在 UCX 脚本显式设置。 |
| `--speculative-config` | `{"method":"dspark","num_speculative_tokens":7,"enforce_eager":true}` | — | — | **需校验。** LWD 边侧禁用投机推理，样例均省略 `--speculative-config`。 |
| `--compilation-config.cudagraph_mode` | `FULL_DECODE_ONLY` | `NONE` | `NONE` | **需校验。** LWD 边侧最终生效的图模式必须为 `NONE`。 |
| `--additional-config.enable_cpu_binding` | `true` | `true` | `true` | — |
| `--additional-config.ascend_compilation_config.enable_npugraph_ex` | `true` | `true` | — | — |
| `--additional-config.ascend_compilation_config.enable_static_kernel` | `false` | `false` | — | — |
| `--additional-config.multistream_overlap_shared_expert` | `true` | — | `false` | 边侧仅在 UCX 脚本显式设置。 |
| `--additional-config.lwd_config.path` | — | `/home/g30057870/1e1c/dsv4/194-189/hccl/194-189-dsv4-v1.yaml` | `/home/g30057870/1e1c/dsv4/194-189/ucx/194-189-1e1c.yaml` | **已有校验。** 解析拓扑并校验配置。UCX 命令通过该路径选择 Host 数据面，属于 **UCX 传输**。 |
| `--additional-config.lwd_config.role` | — | `edge` | `edge` | **已有校验。** 边侧使用 `edge`。以下发给引擎的解析结果为准应用边侧规则。 |
| `--additional-config.lwd_config.instance_id` | — | `0` | `0` | **已有校验。** 实例 ID 必须存在于拓扑的 `edges` 中。 |
| `--additional-config.enable_dsa_cp` | `true` | — | — | — |

## DeepSeek-V4.1-Flash

集中式采用 A3 单机混合部署。[集中式单机命令](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4.1-Flash.md#L336-L367) · HCCL 命令 `dsv4.1-edge-hccl.sh:23` · UCX 命令 `dsv4.1-edge-ucx.sh:32`

| 参数 | 集中式单机 | HCCL 边侧 | UCX 边侧 | 备注 |
| --- | --- | --- | --- | --- |
| 模型路径 | `<YOUR_MODEL_PATH>` | `/weight/DeepSeek-V4.1-Flash-1017-w4a8` | `/weight/DeepSeek-V4.1-Flash-1017-w4a8` | — |
| `--served-model-name` | `dsv41` | `dsv41` | `dsv41` | — |
| `--host` | `0.0.0.0` | `0.0.0.0` | `0.0.0.0` | — |
| `--port` | `8000` | `7400` | `6500` | — |
| `--master-addr` | — | `76.76.26.194` | `194.32.2.2` | — |
| `--master-port` | — | `29601` | `29525` | — |
| `--data-parallel-size` | `4` | `1` | —（默认 `1`） | **已有校验。** LWD 边侧启动时 DP 必须为 `1`，省略时按默认值参与校验。 |
| `--tensor-parallel-size` | `4` | `1` | `1` | **需校验。** LWD 边侧有效 TP 必须为 `1`。HCCL 已检查 TP 与拓扑 ranks 一致，UCX 需在启动阶段检查 TP。 |
| `--pipeline-parallel-size` | —（默认 `1`） | —（默认 `1`） | `1` | **已有校验。** LWD 边侧 PP 必须为 `1`，省略时按默认值参与校验。边侧仅在 UCX 脚本显式设置。 |
| `--enable-expert-parallel` | 启用 | — | 启用 | 边侧仅在 UCX 脚本显式设置，值与集中式相同。 |
| `--quantization` | `ascend` | `ascend` | `ascend` | **需校验。** 非量化权重省略 `--quantization`。量化权重使用与权重元数据匹配的量化方式。 |
| `--max-model-len` | `150000` | `1048576` | `133120` | — |
| `--max-num-batched-tokens` | `8192` | `8192` | `8192` | — |
| `--max-num-seqs` | `32` | `120` | `120` | — |
| `--gpu-memory-utilization` | `0.9` | `0.90` | `0.90` | — |
| `--block-size` | `128` | `128` | `128` | — |
| `--safetensors-load-strategy` | `lazy` | `lazy` | `lazy` | **已有通用校验。** 多线程加载仅允许 `lazy` 或省略加载策略。 |
| `--model-loader-extra-config.enable_multithread_load` | — | `true` | `true` | **已有通用校验。** 多线程加载与 `prefetch` 互斥。受影响一体机的机型范围待确认，HCCL 和 UCX 的脚本值均保留。 |
| `--model-loader-extra-config.num_threads` | — | `128` | `128` | **已有通用校验。** 显式设置时须为正整数。`128` 是脚本值。 |
| `--trust-remote-code` | — | 启用 | 启用 | — |
| `--tokenizer` | — | — | `/home/w00984835/1e1c/ucx/dsv41_194_189/tokenizer` | 边侧仅在 UCX 脚本显式设置。 |
| `--tokenizer-mode` | `deepseek_v41` | `deepseek_v41` | `deepseek_v41` | — |
| `--tool-call-parser` | `deepseek_v41` | `deepseek_v41` | `deepseek_v41` | — |
| `--reasoning-parser` | `deepseek_v41` | `deepseek_v41` | `deepseek_v41` | — |
| `--enable-auto-tool-choice` | 启用 | 启用 | 启用 | — |
| Prefix cache | — | `--no-enable-prefix-caching` | `--no-enable-prefix-caching` | — |
| `--enable-chunked-prefill` | — | — | 启用 | 边侧仅在 UCX 脚本显式设置。 |
| `--async-scheduling` | 启用 | — | 启用 | 边侧仅在 UCX 脚本显式设置，值与集中式相同。 |
| `--speculative-config` | — | — | — | **需校验。** LWD 边侧禁用投机推理，边侧样例均省略 `--speculative-config`。其他场景的 DSpark 见补充配置。 |
| `--compilation-config.cudagraph_mode` | `FULL_DECODE_ONLY` | — | `NONE` | **需校验。** LWD 边侧最终生效的图模式必须为 `NONE`。HCCL 脚本省略了整个 `--compilation-config`，最终生效模式待确认。边侧仅在 UCX 脚本显式设置。 |
| `--engram-config.cpu_offload` | `true` | — | — | Ascend 启动时会清除边侧 Engram 配置。 |
| `--engram-config.dp_shared_memory` | `true` | — | — | Ascend 启动时会清除边侧 Engram 配置。 |
| `--additional-config.enable_cpu_binding` | `true` | `true` | `true` | — |
| `--additional-config.ascend_compilation_config.enable_npugraph_ex` | `true` | — | — | — |
| `--additional-config.ascend_compilation_config.enable_static_kernel` | `false` | — | — | — |
| `--additional-config.enable_dsa_cp` | `true` | — | — | — |
| `--additional-config.enable_flashcomm1` | `true` | — | — | — |
| `--additional-config.enable_shared_expert_dp` | `true` | — | — | — |
| `--additional-config.multistream_overlap_shared_expert` | — | — | `false` | 边侧仅在 UCX 脚本显式设置。 |
| `--additional-config.lwd_config.path` | — | `/home/w00984835/1e1c/HCCL/dsv41_194_189/lwd_a2_1node_1117.yaml` | `/home/g30057870/1e1c/dsv41/194-189/ucx/dsv41-ucx-1e1c.yaml` | **已有校验。** 解析拓扑并校验配置。UCX 命令通过该路径选择 Host 数据面，属于 **UCX 传输**。 |
| `--additional-config.lwd_config.role` | — | `edge` | `edge` | **已有校验。** 边侧使用 `edge`。以下发给引擎的解析结果为准应用边侧规则。 |
| `--additional-config.lwd_config.instance_id` | — | `0` | `0` | **已有校验。** 实例 ID 必须存在于拓扑的 `edges` 中。 |
| `--additional-config.enable_fused_mc2` | `1` | — | — | — |

## GLM-5.3-Flash

集中式采用 A3 单机 W8A8。[集中式单机命令](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/GLM5.3-Flash.md#L264-L284) · HCCL 命令 `glm5.3-edge-hccl.sh:29` · UCX 命令 `glm5.3-ucx/glm5.3-edge-ucx.sh:31`

| 参数 | 集中式单机 | HCCL 边侧 | UCX 边侧 | 备注 |
| --- | --- | --- | --- | --- |
| 模型路径 | `Eco-Tech/GLM-5.3-Flash-w8a8` | `/home/extra/GLM-5.3-Flash-w8a8` | `/home/extra/GLM-5.3-Flash-w8a8` | — |
| `--served-model-name` | `glm` | `glm5` | `glm5` | — |
| `--host` | `0.0.0.0` | `0.0.0.0` | `0.0.0.0` | — |
| `--port` | `8000` | `8998` | `8998` | — |
| `--master-addr` | — | `76.76.26.17` | `17.32.2.2` | — |
| `--master-port` | — | `29998` | `29998` | — |
| `--api-server-count` | `1` | `1` | `1` | — |
| `--data-parallel-size` | `1` | —（默认 `1`） | `1` | **已有校验。** LWD 边侧启动时 DP 必须为 `1`，省略时按默认值参与校验。边侧仅在 UCX 脚本显式设置。 |
| `--tensor-parallel-size` | `16` | `1` | `1` | **需校验。** LWD 边侧有效 TP 必须为 `1`。HCCL 已检查 TP 与拓扑 ranks 一致，UCX 需在启动阶段检查 TP。 |
| `--pipeline-parallel-size` | —（默认 `1`） | `1` | `1` | **已有校验。** LWD 边侧 PP 必须为 `1`，省略时按默认值参与校验。 |
| `--enable-expert-parallel` | 启用 | 启用 | 启用 | — |
| `--quantization` | `ascend` | `ascend` | `ascend` | **需校验。** 非量化权重省略 `--quantization`。量化权重使用与权重元数据匹配的量化方式。 |
| `--seed` | `1024` | `1024` | `1024` | — |
| `--max-model-len` | `1048576` | `133100` | `133100` | — |
| `--max-num-batched-tokens` | `8192` | `8192` | `8192` | — |
| `--max-num-seqs` | `32` | `40` | `40` | — |
| `--gpu-memory-utilization` | `0.92` | `0.92` | `0.92` | — |
| `--kv-cache-dtype` | `int8` | — | — | — |
| `--safetensors-load-strategy` | `prefetch` | `prefetch` | `prefetch` | **已有通用校验。** 多线程加载仅允许 `lazy` 或省略加载策略。 |
| `--trust-remote-code` | 启用 | 启用 | 启用 | — |
| `--tool-call-parser` | — | `glm47` | `glm47` | — |
| `--reasoning-parser` | — | `glm45` | `glm45` | — |
| `--enable-auto-tool-choice` | — | 启用 | 启用 | — |
| `--limit-mm-per-prompt` | `{"image":1,"video":0}` | — | `{"image":1,"video":0}` | 边侧仅在 UCX 脚本显式设置，值与集中式相同。 |
| Prefix cache | — | `--no-enable-prefix-caching` | `--no-enable-prefix-caching` | — |
| `--async-scheduling` | — | 启用 | 启用 | — |
| `--speculative-config` | `{"num_speculative_tokens":5,"method":"deepseek_mtp","enforce_eager":false}` | — | — | **需校验。** LWD 边侧禁用投机推理，样例均省略 `--speculative-config`。 |
| `--compilation-config.cudagraph_mode` | `FULL_DECODE_ONLY` | `NONE` | `NONE` | **需校验。** LWD 边侧最终生效的图模式必须为 `NONE`。 |
| `--additional-config.multistream_overlap_shared_expert` | `true` | `true` | `true` | — |
| `--additional-config.enable_sparse_li_c8` | — | — | `true` | 边侧仅在 UCX 脚本显式设置。 |
| `--additional-config.enable_fused_mc2` | — | — | `0` | 边侧仅在 UCX 脚本显式设置。 |
| `--additional-config.lwd_config.path` | — | `/home/w30087557/glm5.3-flash/1e1c/topology_glm.yaml` | `/home/w30087557/glm5.3-flash/1e1c_ucx/topology_glm.yaml` | **已有校验。** 解析拓扑并校验配置。UCX 命令通过该路径选择 Host 数据面，属于 **UCX 传输**。 |
| `--additional-config.lwd_config.role` | — | `edge` | `edge` | **已有校验。** 边侧使用 `edge`。以下发给引擎的解析结果为准应用边侧规则。 |
| `--additional-config.lwd_config.instance_id` | — | `0` | `0` | **已有校验。** 实例 ID 必须存在于拓扑的 `edges` 中。 |

## 其他场景的集中式配置

以下补充来自同一 `v0.30.0` tag，包含 950 系列、其他硬件单机、PD 分离、KV Cache Pool、双机集中式以及正文给出的可选参数。表中列出单机主命令未显式传入的参数或字段，也列出会影响边侧校验口径的几个取值变化。链接指向代表性命令或说明。

### Qwen3.6-27B

| 参数或 JSON 字段 | 文档取值及场景 | 边侧校验备注 |
| --- | --- | --- |
| `--block-size` | 512 的倍数，默认 512 · [950DT C8 权重说明](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/Qwen3.5-27B-Qwen3.6-27B.md#L481-L484) | 按权重、硬件及缓存布局验证。 |
| `--dtype` | `float16` · [Atlas 300I DUO 单机](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/Qwen3.5-27B-Qwen3.6-27B.md#L395-L408) | — |
| `--enable-prefix-caching` | `true` · [长共享前缀说明](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/Qwen3.5-27B-Qwen3.6-27B.md#L334) | — |
| `--kv-cache-dtype` | `mxfp8` · [950DT 单机 W8A8C8](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/Qwen3.5-27B-Qwen3.6-27B.md#L449-L468) | 按权重、硬件及缓存布局验证。 |
| `--mamba-ssm-cache-dtype` | `float16` · [Atlas 300I DUO 单机](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/Qwen3.5-27B-Qwen3.6-27B.md#L395-L408) | 按权重、硬件及缓存布局验证。 |
| `--max-model-len` | `16384` · [Atlas 300I DUO 单机](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/Qwen3.5-27B-Qwen3.6-27B.md#L395-L408)<br>`153600` · [950DT 单机 W8A8C8](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/Qwen3.5-27B-Qwen3.6-27B.md#L449-L468) | — |
| `--no-enable-prefix-caching` | `true` · [关闭缓存的文档说明](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/Qwen3.5-27B-Qwen3.6-27B.md#L334) | — |
| `--prefix-match-unit` | `16` · [长共享前缀说明](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/Qwen3.5-27B-Qwen3.6-27B.md#L334) | 开启 prefix cache 时适用，必须整除每个 KV cache group 的 block size。 |
| `--additional-config.ascend_compilation_config.enable_npugraph_ex` | `false` · [Atlas 300I DUO 单机](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/Qwen3.5-27B-Qwen3.6-27B.md#L395-L408) | — |
| `--additional-config.enable_flashcomm1` | `true` · [950DT 单机 W8A8C8](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/Qwen3.5-27B-Qwen3.6-27B.md#L449-L468) | — |

### Qwen3.8-27B

| 参数或 JSON 字段 | 文档取值及场景 | 边侧校验备注 |
| --- | --- | --- |
| `--block-size` | 512 的倍数，默认 512 · [950DT C8 权重说明](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/Qwen3.8-27B.md#L282-L285) | 按权重、硬件及缓存布局验证。 |
| `--dtype` | `float16` · [Atlas 300I DUO 单机](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/Qwen3.8-27B.md#L450-L463) | — |
| `--kv-cache-dtype` | `mxfp8` · [950DT 单机 W8A8C8](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/Qwen3.8-27B.md#L249-L269) | 按权重、硬件及缓存布局验证。 |
| `--mamba-ssm-cache-dtype` | `float16` · [Atlas 300I DUO 单机](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/Qwen3.8-27B.md#L450-L463) | 按权重、硬件及缓存布局验证。 |
| `--max-model-len` | `256000` · [950PR 单机 W8A8](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/Qwen3.8-27B.md#L318-L337)<br>`16384` · [Atlas 300I DUO 单机](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/Qwen3.8-27B.md#L450-L463) | — |
| `--no-enable-prefix-caching` | `true` · [关闭缓存的文档说明](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/Qwen3.8-27B.md#L419) | — |
| `--prefix-match-unit` | `16` · [长共享前缀说明](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/Qwen3.8-27B.md#L419) | 开启 prefix cache 时适用，必须整除每个 KV cache group 的 block size。 |
| `--additional-config.ascend_compilation_config.enable_npugraph_ex` | `false` · [Atlas 300I DUO 单机](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/Qwen3.8-27B.md#L450-L463) | — |
| `--additional-config.enable_flashcomm1` | `true` · [950DT 单机 W8A8C8](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/Qwen3.8-27B.md#L249-L269)、[950PR 单机 W8A8](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/Qwen3.8-27B.md#L318-L337) | — |

### DeepSeek-V4-Flash

| 参数或 JSON 字段 | 文档取值及场景 | 边侧校验备注 |
| --- | --- | --- |
| `--data-parallel-address` | `$5` · [950DT PD Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L593-L637)、[950DT PD Decode](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L665-L713)、[A3 PD Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L926-L967)<br>`$head_ip` · [A2 2P2D DSpark Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L1742-L1761)、[A2 2P2D DSpark Decode](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L1806-L1823)、[A2 PD + KV Pool Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L2758-L2777) | 分布式实例的启动参数。LWD 边侧仍按 DP=`1` 校验。 |
| `--data-parallel-rank` | `$4` · [950DT PD Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L593-L637)、[950DT PD Decode](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L665-L713)、[A3 PD Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L926-L967)<br>`$p_rank` · [A2 2P2D DSpark Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L1742-L1761)、[A2 PD + KV Pool Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L2758-L2777)<br>`$global_rank` · [A2 2P2D DSpark Decode](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L1806-L1823)、[A2 PD + KV Pool Decode](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L2941-L2958) | 分布式实例的启动参数。LWD 边侧仍按 DP=`1` 校验。 |
| `--data-parallel-rpc-port` | `$6` · [950DT PD Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L593-L637)、[950DT PD Decode](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L665-L713)、[A3 PD Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L926-L967)<br>`12321` · [A2 2P2D DSpark Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L1742-L1761)、[A2 2P2D DSpark Decode](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L1806-L1823)、[A2 PD + KV Pool Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L2758-L2777) | 分布式实例的启动参数。LWD 边侧仍按 DP=`1` 校验。 |
| `--decode-context-parallel-size` | `1` · [A2 2P2D DSpark Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L1742-L1761)、[A2 PD + KV Pool Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L2758-L2777) | **已有校验。** LWD 拒绝 PCP/DCP 大于 `1`。 |
| `--pipeline-parallel-size` | `1` · [A2 2P2D DSpark Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L1742-L1761)、[A2 PD + KV Pool Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L2758-L2777) | **已有校验。** LWD 边侧 PP 必须为 `1`。 |
| `--prefill-context-parallel-size` | `1` · [950DT 单机 DSpark](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L205-L227)<br>`$8` · [950DT PD Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L593-L637)、[950DT PD Decode](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L665-L713)、[A3 PD DSpark Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L1225-L1268)<br>`8` · [A2 2P2D DSpark Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L1742-L1761)、[A2 PD + KV Pool Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L2758-L2777) | **已有校验。** LWD 拒绝 PCP/DCP 大于 `1`。 |
| `--api-server-count` | `4` · [A2 2P2D DSpark Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L1742-L1761)、[A2 PD + KV Pool Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L2758-L2777) | — |
| `--async-scheduling` | `true` · [950DT PD Decode](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L665-L713)、[A3 PD DSpark Decode](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L1295-L1347)、[A2 2P2D DSpark Decode](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L1806-L1823) | — |
| `--attention_config.indexer_kv_dtype` | `fp8` · [950DT 单机 DSpark](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L205-L227)、[950DT PD Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L593-L637)、[950DT PD Decode](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L665-L713) | 按权重、硬件及缓存布局验证。 |
| `--enable-chunked-prefill` | `true` · [950DT 单机 DSpark](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L205-L227)、[A2 2P2D DSpark Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L1742-L1761)、[A2 PD + KV Pool Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L2758-L2777) | — |
| `--enable-prefix-caching` | `true` · [A2 2P2D DSpark Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L1742-L1761)、[A3 PD + Memcache Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L2343-L2407)、[A2 PD + KV Pool Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L2758-L2777) | — |
| `--enforce-eager` | `true` · [950DT PD Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L593-L637)、[A3 PD Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L926-L967)、[A3 PD DSpark Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L1225-L1268) | — |
| `--host` | `$local_ip` · [950DT PD Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L593-L637)、[950DT PD Decode](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L665-L713)、[950DT PD + Memcache Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L1946-L2007)<br>`0.0.0.0` · [A3 PD Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L926-L967)、[A3 PD Decode](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L993-L1043)、[A3 PD DSpark Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L1225-L1268) | — |
| `--kv-cache-dtype` | `fp8` · [950DT 单机 DSpark](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L205-L227)、[950DT PD Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L593-L637)、[950DT PD Decode](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L665-L713)<br>`turboquant_4bit_nc` · [集中式 Compress-4](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L408-L412)<br>`bfloat16` · [950PR/950DT FAQ 的 KV cache 备选](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L3152) | 按权重、硬件及缓存布局验证。 |
| `--no-disable-hybrid-kv-cache-manager` | `true` · [950DT 单机 DSpark](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L205-L227)、[A2 单机 DSpark](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L373-L393)、[950DT PD Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L593-L637) | — |
| `--no-enable-prefix-caching` | `true` · [A2 单机 MTP](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L329-L357)、[950DT PD Decode](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L665-L713)、[A3 PD Decode](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L993-L1043) | — |
| `--safetensors-load-strategy` | `prefetch` · [950DT 单机 DSpark](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L205-L227) | **已有通用校验。** 多线程权重加载与 `prefetch` 互斥。 |
| `--seed` | `1024` · [950DT PD Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L593-L637)、[950DT PD Decode](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L665-L713)、[A3 PD Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L926-L967) | — |
| `--trust-remote-code` | `true` · [950DT PD Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L593-L637)、[950DT PD Decode](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L665-L713)、[A3 PD Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L926-L967) | — |
| `--additional-config.combine_quant_mode` | `4` · [950DT PD Decode](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L665-L713)、[950DT PD + Memcache Decode](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L2043-L2107) | — |
| `--additional-config.enable_fused_mc2` | `0` · [950DT PD Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L593-L637)、[950DT PD + Memcache Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L1946-L2007)<br>`1` · [A3 PD DSpark Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L1225-L1268)、[A2 2P2D DSpark Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L1742-L1761)、[A3 PD + Memcache Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L2343-L2407) | — |
| `--additional-config.enable_shared_expert_dp` | `true` · [950DT 单机 DSpark](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L205-L227)、[950DT PD Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L593-L637)、[950DT PD Decode](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L665-L713) | — |
| `--additional-config.recompute_scheduler_enable` | `true` · [950DT PD Decode](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L665-L713)、[A3 PD Decode](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L993-L1043)、[A3 PD DSpark Decode](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L1295-L1347) | — |
| `--speculative-config.enforce_eager` | `false` · [950DT PD Decode](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L665-L713)、[950DT PD + Memcache Decode](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L2043-L2107) | **需校验。** LWD 边侧禁用投机推理。 |
| `--speculative-config.method` | `mtp` · [A3 单机 MTP](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L243-L269)、[A2 单机 MTP](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L329-L357)、[A3 PD Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L926-L967) | **需校验。** LWD 边侧禁用投机推理。 |
| `--speculative-config.num_speculative_tokens` | `5` · [950DT 单机 DSpark](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L205-L227)、[950DT PD Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L593-L637)、[950DT PD Decode](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L665-L713)<br>`1` · [A3 单机 MTP](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L243-L269)、[A2 单机 MTP](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L329-L357)、[A3 PD Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L926-L967) | **需校验。** LWD 边侧禁用投机推理。 |
| `--kv-transfer-config` | `MooncakeConnectorV2` · [950DT PD](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L593-L640)<br>`MooncakeHybridConnector` · [A3/A2 PD](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L926-L977)<br>`MultiConnector（Mooncake + AscendStoreConnector）` · [950DT/A3/A2 KV Pool](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L1946-L2017) | PD/KV Pool 配置。LWD 角色与链路由 LWD 拓扑决定。 |

### DeepSeek-V4.1-Flash

| 参数或 JSON 字段 | 文档取值及场景 | 边侧校验备注 |
| --- | --- | --- |
| `--data-parallel-address` | `$5` · [950DT PD Decode](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4.1-Flash.md#L558-L608)、[950DT PD Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4.1-Flash.md#L673-L719)、[A3 PD Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4.1-Flash.md#L973-L1015)<br>`$NODE0_IP` · [A2 两机集中式](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4.1-Flash.md#L2658-L2694) | 分布式实例的启动参数。LWD 边侧仍按 DP=`1` 校验。 |
| `--data-parallel-rank` | `$4` · [950DT PD Decode](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4.1-Flash.md#L558-L608)、[950DT PD Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4.1-Flash.md#L673-L719)、[A3 PD Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4.1-Flash.md#L973-L1015) | 分布式实例的启动参数。LWD 边侧仍按 DP=`1` 校验。 |
| `--data-parallel-rpc-port` | `$6` · [950DT PD Decode](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4.1-Flash.md#L558-L608)、[950DT PD Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4.1-Flash.md#L673-L719)、[A3 PD Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4.1-Flash.md#L973-L1015)<br>`13399` · [A2 两机集中式](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4.1-Flash.md#L2658-L2694) | 分布式实例的启动参数。LWD 边侧仍按 DP=`1` 校验。 |
| `--data-parallel-size-local` | `1` · [950DT PD Decode](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4.1-Flash.md#L558-L608)、[950DT PD Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4.1-Flash.md#L673-L719)、[950DT PD + Memcache Decode](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4.1-Flash.md#L1740-L1808) | 分布式实例的启动参数。LWD 边侧仍按 DP=`1` 校验。 |
| `--data-parallel-start-rank` | `1` · [A2 两机集中式第二台](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4.1-Flash.md#L2650-L2663) | 分布式实例的启动参数。LWD 边侧仍按 DP=`1` 校验。 |
| `--headless` | `true` · [A2 两机集中式第二台](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4.1-Flash.md#L2653-L2663) | — |
| `--prefill-context-parallel-size` | `8` · [950DT PD 实验性 PCP Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4.1-Flash.md#L775-L799) | **已有校验。** LWD 拒绝 PCP/DCP 大于 `1`。 |
| `--enable-prefix-caching` | `true` · [950DT PD Decode](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4.1-Flash.md#L558-L608)、[950DT PD Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4.1-Flash.md#L673-L719)、[A3 PD Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4.1-Flash.md#L973-L1015) | — |
| `--enforce-eager` | `true` · [950DT PD Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4.1-Flash.md#L673-L719)、[A3 PD Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4.1-Flash.md#L973-L1015)、[A2 PD Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4.1-Flash.md#L1355-L1397) | — |
| `--max-num-batched-tokens` | `4096` · [950DT 单机](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4.1-Flash.md#L285-L312)、[950DT PD Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4.1-Flash.md#L673-L719)、[A2 PD Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4.1-Flash.md#L1355-L1397)<br>`1024` · [950DT PD Decode](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4.1-Flash.md#L558-L608)、[950DT PD + Memcache Decode](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4.1-Flash.md#L1740-L1808)<br>`512` · [A3 PD Decode](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4.1-Flash.md#L1062-L1107)、[A3 PD + Memcache Decode](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4.1-Flash.md#L2245-L2308)<br>`400` · [A2 PD Decode](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4.1-Flash.md#L1466-L1512)、[PD + Mooncake KV Pool Decode](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4.1-Flash.md#L2531-L2595) | — |
| `--no-enable-prefix-caching` | `true` · [A3 PD Decode](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4.1-Flash.md#L1062-L1107)、[A2 PD Decode](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4.1-Flash.md#L1466-L1512)、[950DT PD + Memcache Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4.1-Flash.md#L1879-L1943) | — |
| `--seed` | `1024` · [A3 PD Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4.1-Flash.md#L973-L1015)、[A3 PD Decode](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4.1-Flash.md#L1062-L1107)、[A2 PD Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4.1-Flash.md#L1355-L1397) | — |
| `--trust-remote-code` | `true` · [950DT 单机](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4.1-Flash.md#L285-L312)、[950DT PD Decode](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4.1-Flash.md#L558-L608)、[950DT PD Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4.1-Flash.md#L673-L719) | — |
| `--additional-config.combine_quant_mode` | `4` · [950DT 单机](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4.1-Flash.md#L285-L312)、[950DT PD Decode](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4.1-Flash.md#L558-L608)、[950DT PD + Memcache Decode](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4.1-Flash.md#L1740-L1808) | — |
| `--additional-config.enable_pcp_o_proj_weight_sharding` | `true` · [950DT PD 实验性 PCP Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4.1-Flash.md#L793-L799) | PCP Prefill 的实验配置，受 LWD 的 PCP 限制。 |
| `--additional-config.multistream_dsv4_dsa_overlap` | `true` · [950DT 单机](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4.1-Flash.md#L285-L312)、[950DT PD Decode](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4.1-Flash.md#L558-L608)、[950DT PD Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4.1-Flash.md#L673-L719) | — |
| `--additional-config.multistream_engram_overlap` | `true` · [950DT 单机](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4.1-Flash.md#L285-L312)、[950DT PD Decode](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4.1-Flash.md#L558-L608)、[950DT PD + Memcache Decode](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4.1-Flash.md#L1740-L1808)<br>`false` · [950DT PD Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4.1-Flash.md#L673-L719)、[950DT PD + Memcache Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4.1-Flash.md#L1879-L1943) | — |
| `--additional-config.multistream_overlap_shared_expert` | `true` · [950DT 单机](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4.1-Flash.md#L285-L311)、[950DT PD Decode](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4.1-Flash.md#L558-L608)、[A2 两机集中式](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4.1-Flash.md#L2658-L2694) | A3 单机主表省略该项。 |
| `--additional-config.recompute_scheduler_enable` | `true` · [A3 PD Decode](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4.1-Flash.md#L1062-L1107)、[A2 PD Decode](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4.1-Flash.md#L1466-L1512)、[A3 PD + Memcache Decode](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4.1-Flash.md#L2245-L2308) | — |
| `--additional-config.scheduler_config.recompute_scheduler_enable` | `true` · [950DT PD Decode](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4.1-Flash.md#L558-L608)、[950DT PD + Memcache Decode](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4.1-Flash.md#L1740-L1808) | — |
| `--speculative-config.enforce_eager` | `false` · [950DT 单机](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4.1-Flash.md#L285-L312)、[950DT PD Decode](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4.1-Flash.md#L558-L608)、[950DT PD + Memcache Decode](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4.1-Flash.md#L1740-L1808)<br>`true` · [950DT PD Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4.1-Flash.md#L673-L719)、[A3 PD Decode](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4.1-Flash.md#L1062-L1107)、[A2 PD Decode](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4.1-Flash.md#L1466-L1512) | **需校验。** LWD 边侧禁用投机推理。 |
| `--speculative-config.method` | `dspark` · [950DT 单机](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4.1-Flash.md#L285-L312)、[950DT PD Decode](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4.1-Flash.md#L558-L608)、[950DT PD Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4.1-Flash.md#L673-L719) | **需校验。** LWD 边侧禁用投机推理。 |
| `--speculative-config.num_speculative_tokens` | `5` · [950DT 单机](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4.1-Flash.md#L285-L312)、[950DT PD Decode](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4.1-Flash.md#L558-L608)、[950DT PD Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4.1-Flash.md#L673-L719) | **需校验。** LWD 边侧禁用投机推理。 |
| `--kv-transfer-config` | `MooncakeHybridConnector` · [950DT/A3/A2 PD](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4.1-Flash.md#L558-L609)<br>`MultiConnector（MooncakeHybridConnector + AscendStoreConnector）` · [Memcache 或 Mooncake KV Pool](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/DeepSeek-V4.1-Flash.md#L2427-L2488) | PD/KV Pool 配置。LWD 角色与链路由 LWD 拓扑决定。 |

### GLM-5.3-Flash

| 参数或 JSON 字段 | 文档取值及场景 | 边侧校验备注 |
| --- | --- | --- |
| `--data-parallel-address` | `$node0_ip` · [A2 两机集中式主节点](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/GLM5.3-Flash.md#L340-L361)、[A2 两机集中式第二台](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/GLM5.3-Flash.md#L389-L411)<br>`$5` · [950DT PD Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/GLM5.3-Flash.md#L535-L578)、[950DT PD Decode](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/GLM5.3-Flash.md#L599-L639)、[A3 PD Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/GLM5.3-Flash.md#L763-L797) | 分布式实例的启动参数。LWD 边侧仍按 DP=`1` 校验。 |
| `--data-parallel-rank` | `$4` · [950DT PD Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/GLM5.3-Flash.md#L535-L578)、[950DT PD Decode](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/GLM5.3-Flash.md#L599-L639)、[A3 PD Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/GLM5.3-Flash.md#L763-L797) | 分布式实例的启动参数。LWD 边侧仍按 DP=`1` 校验。 |
| `--data-parallel-rpc-port` | `12321` · [A2 两机集中式主节点](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/GLM5.3-Flash.md#L340-L361)、[A2 两机集中式第二台](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/GLM5.3-Flash.md#L389-L411)<br>`$6` · [950DT PD Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/GLM5.3-Flash.md#L535-L578)、[950DT PD Decode](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/GLM5.3-Flash.md#L599-L639)、[A3 PD Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/GLM5.3-Flash.md#L763-L797) | 分布式实例的启动参数。LWD 边侧仍按 DP=`1` 校验。 |
| `--data-parallel-size-local` | `1` · [A2 两机集中式主节点](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/GLM5.3-Flash.md#L340-L361)、[A2 两机集中式第二台](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/GLM5.3-Flash.md#L389-L411)、[A2 PD Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/GLM5.3-Flash.md#L1030-L1073) | 分布式实例的启动参数。LWD 边侧仍按 DP=`1` 校验。 |
| `--data-parallel-start-rank` | `1` · [A2 两机集中式第二台](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/GLM5.3-Flash.md#L389-L411) | 分布式实例的启动参数。LWD 边侧仍按 DP=`1` 校验。 |
| `--headless` | `true` · [A2 两机集中式第二台](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/GLM5.3-Flash.md#L389-L411) | — |
| `--async-scheduling` | `true` · [A2 PD Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/GLM5.3-Flash.md#L1030-L1073)、[A2 PD Decode](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/GLM5.3-Flash.md#L1167-L1210) | — |
| `--attention_config.indexer_kv_dtype` | `int8` · [A2 PD Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/GLM5.3-Flash.md#L1030-L1073)、[A2 PD Decode](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/GLM5.3-Flash.md#L1167-L1210) | 按权重、硬件及缓存布局验证。 |
| `--enable-auto-tool-choice` | `true` · [950DT PD Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/GLM5.3-Flash.md#L535-L578)、[950DT PD Decode](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/GLM5.3-Flash.md#L599-L639)、[A3 PD Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/GLM5.3-Flash.md#L763-L797) | — |
| `--enable-chunked-prefill` | `true` · [A2 PD Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/GLM5.3-Flash.md#L1030-L1073)、[A2 PD Decode](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/GLM5.3-Flash.md#L1167-L1210) | — |
| `--enable-prefix-caching` | `true` · [950DT PD Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/GLM5.3-Flash.md#L535-L578)、[950DT PD Decode](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/GLM5.3-Flash.md#L599-L639)、[A2 PD Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/GLM5.3-Flash.md#L1030-L1073) | — |
| `--enforce-eager` | `true` · [A2 PD Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/GLM5.3-Flash.md#L1030-L1073) | — |
| `--kv-cache-dtype` | `fp8` · [950DT 单机](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/GLM5.3-Flash.md#L227-L244)、[950DT PD Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/GLM5.3-Flash.md#L535-L578)、[950DT PD Decode](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/GLM5.3-Flash.md#L599-L639) | 按权重、硬件及缓存布局验证。 |
| `--mamba-cache-mode` | 由包含 AscendStoreConnector 的配置自动选择，示例省略该 CLI · [A2 PD + KV Pool 说明](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/GLM5.3-Flash.md#L1655-L1663) | 文档描述自动选择，未纳入启动命令。 |
| `--prefix-cache-retention-interval` | `None` · [A3 PD Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/GLM5.3-Flash.md#L763-L797)、[A2 PD Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/GLM5.3-Flash.md#L1030-L1073)、[A2 PD Decode](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/GLM5.3-Flash.md#L1167-L1210) | — |
| `--reasoning-parser` | `glm47` · [950DT PD Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/GLM5.3-Flash.md#L535-L578)、[950DT PD Decode](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/GLM5.3-Flash.md#L599-L639)、[A3 PD Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/GLM5.3-Flash.md#L763-L797) | — |
| `--skip-mm-profiling` | `true` · [A2 PD Decode](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/GLM5.3-Flash.md#L1167-L1210) | — |
| `--tool-call-parser` | `glm47` · [950DT PD Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/GLM5.3-Flash.md#L535-L578)、[950DT PD Decode](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/GLM5.3-Flash.md#L599-L639)、[A3 PD Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/GLM5.3-Flash.md#L763-L797) | — |
| `--additional-config.ascend_compilation_config.enable_static_kernel` | `true` · [A2 PD Decode](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/GLM5.3-Flash.md#L1167-L1210) | — |
| `--additional-config.enable_cpu_binding` | `true` · [950DT PD Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/GLM5.3-Flash.md#L535-L578) | — |
| `--additional-config.enable_dsa_cp` | `true` · [950DT PD Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/GLM5.3-Flash.md#L535-L578)、[A3 PD Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/GLM5.3-Flash.md#L763-L797) | — |
| `--additional-config.enable_flashcomm1` | `true` · [950DT PD Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/GLM5.3-Flash.md#L535-L578)、[A3 PD Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/GLM5.3-Flash.md#L763-L797)、[A3 PD Decode](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/GLM5.3-Flash.md#L842-L874) | — |
| `--additional-config.enable_fused_mc2` | `0` · [950DT PD Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/GLM5.3-Flash.md#L535-L578)<br>`1` · [A3 PD Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/GLM5.3-Flash.md#L763-L797) | — |
| `--additional-config.enable_prefill_mc2` | `true` · [A3 PD Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/GLM5.3-Flash.md#L763-L797) | — |
| `--additional-config.enable_shared_expert_dp` | `true` · [950DT PD Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/GLM5.3-Flash.md#L535-L578)、[950DT PD Decode](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/GLM5.3-Flash.md#L599-L639)、[A3 PD Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/GLM5.3-Flash.md#L763-L797) | — |
| `--additional-config.mc2_comm_alg` | `hierarchy` · [A2 PD Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/GLM5.3-Flash.md#L1030-L1073)、[A2 PD Decode](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/GLM5.3-Flash.md#L1167-L1210) | — |
| `--additional-config.recompute_scheduler_enable` | `true` · [950DT PD Decode](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/GLM5.3-Flash.md#L599-L639)、[A3 PD Decode](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/GLM5.3-Flash.md#L842-L874) | — |
| `--compilation-config.cudagraph_capture_sizes` | `[1,2,4,8,16,32,64,96,128]` · [950DT 单机](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/GLM5.3-Flash.md#L227-L244)<br>`[4,8,16,32,64,96,128]` · [A2 两机集中式主节点](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/GLM5.3-Flash.md#L340-L361)、[A2 两机集中式第二台](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/GLM5.3-Flash.md#L389-L411)<br>`[1,2,4,8,16,32,64,128,256,512]` · [950DT PD Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/GLM5.3-Flash.md#L535-L578) | 图捕获档位随场景选择。边侧最终图模式为 `NONE`。 |
| `--profiler-config.profiler` | `torch` · [A2 PD Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/GLM5.3-Flash.md#L1030-L1073)、[A2 PD Decode](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/GLM5.3-Flash.md#L1167-L1210) | — |
| `--profiler-config.torch_profiler_dir` | `./profiling` · [A2 PD Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/GLM5.3-Flash.md#L1030-L1073)<br>`./profile` · [A2 PD Decode](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/GLM5.3-Flash.md#L1167-L1210) | — |
| `--profiler-config.torch_profiler_with_stack` | `false` · [A2 PD Prefill](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/GLM5.3-Flash.md#L1030-L1073)、[A2 PD Decode](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/GLM5.3-Flash.md#L1167-L1210) | — |
| `--speculative-config.enforce_eager` | `true` · [950DT 单机](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/GLM5.3-Flash.md#L227-L244)、[A2 两机集中式主节点](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/GLM5.3-Flash.md#L340-L361)、[A2 两机集中式第二台](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/GLM5.3-Flash.md#L389-L411) | **需校验。** LWD 边侧禁用投机推理。 |
| `--speculative-config.num_speculative_tokens` | `3` · [950DT 单机](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/GLM5.3-Flash.md#L227-L244)、[A2 两机集中式主节点](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/GLM5.3-Flash.md#L340-L361)、[A2 两机集中式第二台](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/GLM5.3-Flash.md#L389-L411) | **需校验。** LWD 边侧禁用投机推理。 |
| `--kv-transfer-config` | `MooncakeConnectorV2` · [950DT/A3/A2 PD](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/GLM5.3-Flash.md#L535-L588)<br>`MultiConnector（MooncakeConnectorV2 + AscendStoreConnector）` · [A3 PD + Memcache](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/GLM5.3-Flash.md#L1454-L1528)、[A2 PD + Mooncake KV Pool](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/GLM5.3-Flash.md#L1655-L1736) | PD/KV Pool 配置。LWD 角色与链路由 LWD 拓扑决定。 |

## 校验依据

- HCCL 在配置阶段检查 TP 与拓扑 rank 数，LWD 并行校验拒绝 PP 大于 `1`。边侧 DP 在引擎启动时检查。[并行配置校验](https://github.com/vllm-data-comm/vllm/blob/5aa1954408973df263a696d1bcd0063032effdc2/vllm/distributed/lwd/lwd_parallel_groups.py#L200-L265) · [边侧 DP 校验](https://github.com/vllm-data-comm/vllm/blob/5aa1954408973df263a696d1bcd0063032effdc2/vllm/v1/engine/core.py#L1537-L1565)
- UCX 边侧的 Host 数据面要求 TP 为 `1`。两种传输都从 `lwd_config.path` 读取拓扑。[Host 数据面约束](https://github.com/vllm-data-comm/vllm/blob/5aa1954408973df263a696d1bcd0063032effdc2/docs/design/lwd_host_data_plane.md#L47-L69) · [LWD 配置入口](https://github.com/vllm-data-comm/vllm/blob/5aa1954408973df263a696d1bcd0063032effdc2/vllm/config/lwd/entry.py#L41-L51)
- 通用加载器校验多线程开关、线程数和加载策略的组合。[加载器校验](https://github.com/vllm-data-comm/vllm/blob/5aa1954408973df263a696d1bcd0063032effdc2/vllm/model_executor/model_loader/default_loader.py#L115-L164)
