# LWD 边云消息协议改造方案

更新日期为 2026-12-01。用户维护边端，运营商维护云端。边端在握手时报自己的通信版本，云端保存到这条连接的会话里，后续双方都按这个版本收发。这样运营商可以先升级云端软件，用户仍可使用改造后的 v5 边端。

本轮改的是 ZeroMQ 上的业务控制消息。UP 和 DOWN 张量走部署配置指定的数据面，`device` 使用 HCCL，`host` 使用 UCX。同一连接的边云仍要配套部署模型、权重切分、tokenizer、runner 和张量格式。 [控制面设计](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/docs/design/lwd_control_plane.md) · [数据面设计](https://github.com/vllm-data-comm/vllm/blob/7182eb8d866253058f175102803a5e833db7af14/docs/design/lwd_host_data_plane.md#L3-L14)

评审意见：
通信版本兼容改造的遗留问题
1. 梳理lwd_message中现存字段，列出对应字段作用。划分当前版本的固定字段+可变字段（修正：reasoning_parser_kwargs应放到固定字段里面）
2. 提取extra字段后，按照当前通信请求是否需要该字段来解析（设计类似列表[1 1 1 0 0 0 1 1 1 1]，1解析0不解析），而不是单独按版本选给每个版本维护对应的字段
3. 验证：以dsv4为例，让一些字段不解析，边为老版本，云为新版本，看是否能够正常跨版本通信。


## 1. 改造基线

| 用途 | 提交和分支 |
| --- | --- |
| vLLM 实现基线 | [`7182eb8d`](https://github.com/vllm-data-comm/vllm/commit/7182eb8d866253058f175102803a5e833db7af14)，包含 [vLLM #117](https://github.com/vllm-data-comm/vllm/pull/117) |
| 两侧 vllm-ascend | [`7fa0b7b`](https://github.com/vllm-data-comm/vllm-ascend/commit/7fa0b7b336be62d5a603df1310fc495ac335e0ae)，包含 [vllm-ascend #74](https://github.com/vllm-data-comm/vllm-ascend/pull/74) |

从改造后的 v5 开始，业务消息使用固定字段和独立的 `extra`。边端报版本，云端按连接记录并选择编解码，升级后的云端继续服务使用 v5 的边端。 [v5 封装和握手改造](https://github.com/Chloe-orz/vllm-maintomain/commit/1784677033c3c68f3f99a4d98fff3b0171cad13c)

**兼容起点是改造后的 v5。** 基线 `7182eb8d` 也报版本号 `5`，但其旧格式把可变字段直接铺在消息里。本次部署的边端和云端均需使用本分支的 v5 格式。链路版本仍是 1，握手报的业务消息版本仍是 5。 [基线消息定义](https://github.com/vllm-data-comm/vllm/blob/7182eb8d866253058f175102803a5e833db7af14/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L21-L45) · [测试版缺失 extra 的处理](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L465-L488)

## 2. 哪些字段固定，哪些字段可变

### 2.1 按 class 列固定字段

**固定**指从改造后的 v5 起，后续版本继续使用同一个字段名、类型和含义。固定字段沿用主干的类型和默认值。实际包里，消息用 `type` 标记类型，固定字段和 `extra` 并列放在消息上，`extra` 本身是每条业务消息都要带的字节块。表中字段数只统计固定业务字段。改造后的 v5 共有 10 种顶层业务消息和 1 个批内结构，共 66 个固定业务字段。 [消息类型定义](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L303-L317)

| 消息 / 方向 | 固定字段 | 可变字段 | 作用或需要继续考虑的点 |
| --- | --- | --- | --- |
| `LwdRequestNotify` · 边 → 云 | **21 个**。<br>请求信息：`request_id`、`num_prompt_tokens`。<br>生成与停止：`max_tokens`、`min_tokens`、`ignore_eos`、`stop_token_ids`、`eos_token_id`。<br>采样：`temperature`、`top_p`、`top_k`、`min_p`、`seed`、`repetition_penalty`、`presence_penalty`、`frequency_penalty`。<br>缓存：`block_hashes`、`prefix_hit_tokens`、`prefix_nonce`、`skip_reading_prefix_cache`。<br>输出控制：`structured_outputs`、`reasoning_ended`。 | `image_placeholder_spans`、`mrope_positions`、`reasoning_parser_kwargs` | 登记请求并告诉云端怎么生成。约束解码的规则和初始思考状态是固定字段，模型或聊天模板传给推理解析器的参数放进 `extra`。 [请求定义](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L62-L102) · [边端填写扩展](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_engine.py#L983-L1029) |
| `LwdRangeNotify` · 边 → 云 | **2 个**。`seqno`、`items`。 | — | `seqno` 把通知和 UP 数据配在一起，`items` 是这一批的输入段列表。 [定义](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L50-L59) |
| `LwdRangeItem` · `LwdRangeNotify.items` 中的一项 | **5 个**。`request_id`、`offset`、`num_tokens`、`is_refill`、`prefix_nonce`。 | `has_mrope` | 告诉云这是哪个请求的哪段输入、是否为补发。边端组普通输入段时用 `has_mrope` 标记这条请求有没有 M-RoPE 位置。 [主干组包](https://github.com/vllm-data-comm/vllm/blob/7182eb8d866253058f175102803a5e833db7af14/vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_scheduler.py#L1034-L1053) · [定义](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L32-L47) · [改造后组包](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_scheduler.py#L1035-L1058) |
| `LwdAbortNotify` · 边 → 云 | **2 个**。`request_id`、`prefix_nonce`。 | — | 取消指定请求的指定轮次。 [定义](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L187-L193) |
| `LwdC2eNotify` · 云 → 边 | **8 个**。`hidden_num_elements`、`top_id_ths`、`num_accepted_tokens`、`req_ids`、`finish_reasons`、`down_seqno`、`token_ids`、`prefix_nonces`。 | — | 告诉边端本步结果属于哪些请求、如何配对 DOWN 张量、如何找回 token，以及请求是否结束。`token_ids` 用于诊断。 [定义](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L263-L285) |
| `LwdCloudParamsNotify` · 云 → 边 | **10 个**。`max_num_batched_tokens`、`max_num_seqs`、`num_speculative_tokens`、`dp_coordinator_addr`、`prefix_caching`、`hash_block_size`、`prefix_alignment_tokens`、`prefix_alignment_required`、`prefix_use_eagle`、`prefix_hash_block_size`。 | — | 握手后发送云端调度和缓存配置。`prefix_use_eagle` 沿用调度器 `use_eagle()` 的分类，里面也包含 `mtp`。 [定义](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L216-L237) · [云端取值](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/control_cloud_scheduler/lwd_cloud_engine.py#L285-L301) · [MTP 分类](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/config/speculative.py#L2049-L2053) |
| `LwdPrefixReadyNotify` · 云 → 边 | **5 个**。`request_id`、`hit_tokens`、`nonce`、`error`、`replay_start`。 | — | 返回前缀缓存命中值和边端起发位置。`replay_start=-1` 时使用 `hit_tokens` 作为起点。 [定义](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L240-L249) · [边端应用起点](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_prefix_control.py#L129-L144) |
| `LwdRefillNotify` · 云 → 边 | **4 个**。`request_id`、`start_row`、`end_row`、`prefix_nonce`。 | — | 要求边端补发输入的 `[start_row, end_row)` 范围，带请求轮次。 [定义](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L252-L260) |
| `LwdGenChainNotify` · 边 → 云 | **3 个**。`request_id`、`block_hashes`、`block_size`。 | — | 结构表示输入加已生成内容的完整哈希链。两版能解码，云端常规分发会丢弃。后续是否保留整条消息待确认。 [定义](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L196-L202) · [云端分发](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/control_cloud_scheduler/lwd_cloud_engine.py#L573-L587) |
| `LwdFinishNotify` · 边 → 云 | **5 个**。`request_id`、`prompt_tokens`、`completion_tokens`、`full_block_hashes`、`publish_cache`。 | — | 结构表示结束时的用量、哈希链和是否发布缓存。两版能解码，云端常规分发会丢弃。现有结束信息走 `LwdC2eNotify.finish_reasons`，用量由 API 路径组织。后续是否保留整条消息待确认。 [定义](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L205-L213) · [云端分发](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/control_cloud_scheduler/lwd_cloud_engine.py#L573-L587) · [API 用量](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/entrypoints/openai/chat_completion/serving.py#L853-L879) |
| `LwdCloudHeartbeat` · 云 → 边 | **1 个**。`boot_id`。 | — | 边端用心跳判断云端连接是否活着，并用 `boot_id` 判断云进程是否重新启动。 [定义](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L288-L300) |

旧盘点中列过 `prefix_probe_succeeded`。该字段在本轮实现基线已经移除。方案目前确认 `LwdRequestNotify` 有 21 个固定字段和 3 个可变字段。 [移除字段的主干提交](https://github.com/vllm-data-comm/vllm/commit/87186194) · [当前请求定义](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L71-L102)

### 2.2 `lwd_messages.py` 怎么改

主干把字段直接放在消息类里。改造方案保留原有消息类和固定字段，从 v5 起为边 → 云、云 → 边各定义一份 `extra` 格式。发包在 `lwd_encode_message()` 里先写 `extra`，再编码整包。收包在原来的两个方向解码函数内先读外层，再按连接版本读 `extra`。

本节对应从主干拉出的 `feat/lwd-message-extra` 实现。可直接对照 [本分支的消息代码](../../vllm/v1/lwd_control/lwd_comm/lwd_messages.py)。此前的 GitHub 链接和原测试分支记录留作历史参考。

#### 主干与改造后的类对照

```text
主干 main · 11 个类                        改造方案 v5 · 14 个类
lwd_messages.py                            lwd_messages.py
└─ LwdMessage                              ├─ LwdMessage
   ├─ LwdEdgeToCloudMessage                │  ├─ LwdEdgeToCloudMessage
   │  ├─ LwdRequestNotify                  │  │  ├─ LwdRequestNotify       + extra: bytes
   │  ├─ LwdRangeNotify                    │  │  ├─ LwdRangeNotify         + extra: bytes
   │  │  └─ items: list[LwdRangeItem]      │  │  │  └─ items: list[LwdRangeItem]
   │  │     └─ LwdRangeItem                │  │  │     └─ LwdRangeItem     + extra: bytes | LwdExtra
   │  ├─ LwdAbortNotify                    │  │  ├─ LwdAbortNotify         + extra: bytes
   │  ├─ LwdGenChainNotify                 │  │  ├─ LwdGenChainNotify      + extra: bytes
   │  └─ LwdFinishNotify                   │  │  └─ LwdFinishNotify        + extra: bytes
   └─ LwdCloudToEdgeMessage                │  └─ LwdCloudToEdgeMessage
      ├─ LwdCloudParamsNotify              │     ├─ LwdCloudParamsNotify   + extra: bytes
      ├─ LwdCloudHeartbeat                 │     ├─ LwdCloudHeartbeat      + extra: bytes
      ├─ LwdC2eNotify                      │     ├─ LwdC2eNotify           + extra: bytes
      ├─ LwdPrefixReadyNotify              │     ├─ LwdPrefixReadyNotify   + extra: bytes
      └─ LwdRefillNotify                   │     └─ LwdRefillNotify        + extra: bytes
                                           └─ LwdExtra          组包和收包时保存 extra 的字段值
                                              ├─ LwdEdgeToCloudExtraV5
                                              ├┄ LwdEdgeToCloudExtraV6（后续）
                                              ├┄ LwdEdgeToCloudExtraV7（后续）
                                              ├─ LwdCloudToEdgeExtraV5
                                              ├┄ LwdCloudToEdgeExtraV6（后续）
                                              └┄ LwdCloudToEdgeExtraV7（后续）
```

`LwdMessage`、`LwdEdgeToCloudMessage` 和 `LwdCloudToEdgeMessage` 是类型别名。主干有 10 个顶层消息类和 1 个批内 `LwdRangeItem`，改造方案增加图中右下角的 3 个类。 [主干消息类](https://github.com/vllm-data-comm/vllm/blob/7182eb8d866253058f175102803a5e833db7af14/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L30-L115) · [消息方向](https://github.com/vllm-data-comm/vllm/blob/7182eb8d866253058f175102803a5e833db7af14/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L308-L325) · [改造后的请求和输入段定义](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L32-L102)

#### extra 装什么，放在哪里

登记请求时，`LwdEdgeEngineCore` 在 `_lwd_notify_request()` 里用 `LwdExtra` 填好整条请求的 `extra`，再交给发送入口。组输入批次时，`LwdEdgeScheduler` 在 `_lwd_build_range_items()` 里给每个输入段填自己的 `extra`。 [边端构造并发送](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_engine.py#L994-L1029)

| 放在什么地方 | 方案确定的可变字段 | 用途 |
| --- | --- | --- |
| `LwdRequestNotify.extra` | `mrope_positions`，`bytes`，默认 `b""` | 登记请求时发送整条输入的三轴位置。 [改造后填写位置](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_engine.py#L994-L1000) |
| `LwdRequestNotify.extra` | `image_placeholder_spans`，`list[int]`，默认 `[]` | 给 DSV4.1 云端图像路由提供图片占位的起点、长度和 token ID。例如 `[12, 4, 32000]` 表示从 token 下标 `12` 开始，连续 `4` 个 token 都使用占位 ID `32000`。 [DSV4.1 字段生成](https://github.com/vllm-data-comm/vllm/blob/7182eb8d866253058f175102803a5e833db7af14/vllm/v1/lwd_control/lwd_model/lwd_model_family.py#L154-L179) |
| `LwdRequestNotify.extra` | `reasoning_parser_kwargs`，`str`，默认 `""` | 把聊天模板交给推理解析器的参数写成 JSON，例如思考模式相关参数。 [边端打包](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_engine.py#L983-L1000) |
| `LwdRangeNotify.items[i].extra` | `has_mrope`，`bool`，默认 `False` | 标记这个输入段所属的请求是否带 M-RoPE 位置。 [边端建 item](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_scheduler.py#L1035-L1058) |
| 边 → 云的 `LwdRangeNotify.extra`、`LwdAbortNotify.extra` 等 | v5 的 `extra` 里没有字段 | 整批可以在外层带自己的 `extra`，每个输入段也有自己的 `extra`。这些外层位置在 v5 发送 `{}` 编成的字节。 |
| 云 → 边的五类消息的 `extra` | `LwdCloudToEdgeExtraV5` 当前无字段 | 云参数、心跳、结果、前缀准备和补发通知都带 `extra`，v5 解开是 `{}`。以后云端要下发新字段，定义在对应的新版本云 → 边格式里。 [发送和收包检查](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L431-L510) |

本分支里，云端的 `LwdCloudParamsNotify`、`LwdPrefixReadyNotify`、`LwdRefillNotify` 和 `LwdC2eNotify` 通过 `_lwd_send_until_queued()` 在队列满时重试，`LwdCloudHeartbeat` 直接由 `_lwd_send()` 发送。两条路径最后都用 `lwd_encode_message()` 编码，连接用 v5 时，它会给这些消息的 `extra` 填上 `{}` 编成的字节。 [云端通知发送函数](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/control_cloud_scheduler/lwd_cloud_engine.py#L359-L369) · [缓存与补发通知](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/control_cloud_scheduler/lwd_cloud_engine.py#L420-L453) · [结果通知](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/control_cloud_scheduler/lwd_cloud_engine.py#L1365-L1371) · [心跳](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/control_cloud_scheduler/lwd_cloud_engine.py#L1090-L1094)

顶层 `type` 决定按哪个消息类读。对 `LwdRangeNotify`，`items: list[LwdRangeItem]` 规定批内每项按哪个类读。下面是第 7 批的例子，图里展示三块 `extra` 分别解开后的样子。 [改造后的批次和 item](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L32-L59) · [v5 外层和输入段解码](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L473-L510)

```text
LwdRangeNotify，seqno=7
├─ extra = {}                        整批的 extra，v5 解开是 {}
└─ items
   ├─ LwdRangeItem，请求 A
   │  └─ extra = {'has_mrope': True}  A 有 M-RoPE 位置
   └─ LwdRangeItem，请求 B
      └─ extra = {}                  B 的 has_mrope 取默认值 False
```

#### 主干与改造后的函数对照

按文件顶层函数统计，主干有 7 个。改造后有 9 个，其中 4 个沿用、3 个修改、2 个新增。写入 `extra` 和读取 `extra` 都直接放在原有的 3 个收发函数里。

| 主干 `7182eb8d` | 按方向拆分的 v5 方案 | 职责和变化 |
| --- | --- | --- |
| `lwd_encode_message(message)` | `lwd_encode_message(message, *, message_version=LWD_MESSAGE_VERSION, extra=None)` | **修改**。主干直接把收到的消息对象编码成整包。改造后在同一个函数内根据消息类确定方向，按方向和连接版本写好 `extra`，再编码整包。 |
| `lwd_decode_edge_to_cloud(data)` | `lwd_decode_edge_to_cloud(data, *, message_version)` | **修改**。云端先读外层，检查 `extra` 是非空字节，再按版本解码。收到批次时，对每个输入段也做这两步。返回 `(msg, extra)`。 |
| `lwd_decode_cloud_to_edge(data)` | `lwd_decode_cloud_to_edge(data, *, message_version)` | **修改**。边端先读外层，检查 `extra` 是非空字节，再按版本解码。v5 解开是 `{}`。返回 `(msg, extra)`。 |
| `lwd_encode_structured_outputs(params)` | `lwd_encode_structured_outputs(params)` | **沿用**。把约束解码的参数和后端写成 JSON，放进固定字段 `structured_outputs`。 |
| `lwd_decode_structured_outputs(payload, params_cls)` | `lwd_decode_structured_outputs(payload, params_cls)` | **沿用**。从 JSON 重建约束解码参数。 |
| `lwd_encode_reasoning_parser_kwargs(kwargs)` | `lwd_encode_reasoning_parser_kwargs(kwargs)` | **沿用**。把推理解析器参数写成 JSON，改造后由调用方把结果放进 `LwdExtra`。 |
| `lwd_decode_reasoning_parser_kwargs(payload)` | `lwd_decode_reasoning_parser_kwargs(payload)` | **沿用**。从 JSON 读回参数字典，空串返回 `None`。 |
| — | `lwd_supports_message_version(message_version)` | **新增**。检查该版本是否已在 `_LWD_EXTRA_FORMATS` 登记两个方向的格式类。 |
| — | `_lwd_extra_format(message_version, direction)` | **新增**。按连接版本和方向返回格式类。 |

[主干收发函数](https://github.com/vllm-data-comm/vllm/blob/7182eb8d866253058f175102803a5e833db7af14/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L324-L351) · [JSON 辅助函数](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L105-L164) · [旧测试版的 v5 实现参考](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L355-L428) · [本分支的收发函数](https://github.com/Chloe-orz/vllm-maintomain/blob/7521a7b5c712bc50142ab0033397e09e4b5a72ae/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L375-L468)

##### 三个收发函数的代码摘录

以下摘自当前 v5 实现，`# ...` 表示省略的原代码。

###### 1. `lwd_encode_message()` 发包

主干直接编码整条消息。改造后按连接版本和消息方向选 `extra` 格式，将消息和各输入段的 `extra` 分别编码成字节，再编码整包。 [完整代码](https://github.com/Chloe-orz/vllm-maintomain/blob/7521a7b5c712bc50142ab0033397e09e4b5a72ae/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L375-L427)

```python
extra_type = _lwd_extra_format(message_version, direction)
# ...
for part in (message, *range_items):
    fields = extra if part is message and extra is not None else part.extra
    # ... 按 extra_type 整理字段并编码成 wire_extra
    if isinstance(part, LwdRangeItem):
        items.append(msgspec.structs.replace(part, extra=wire_extra))
    else:
        message_extra = wire_extra

if isinstance(message, LwdRangeNotify):
    message = msgspec.structs.replace(message, extra=message_extra, items=items)
else:
    message = msgspec.structs.replace(message, extra=message_extra)
return msgspec.msgpack.encode(message)
```

###### 2. `lwd_decode_edge_to_cloud()` 云端收包

先读消息的固定字段，得到的 `extra` 还是字节。再按连接版本解 `extra`。收到输入批次时，逐项解码校验每个输入段自己的 `extra`。 [完整代码](https://github.com/Chloe-orz/vllm-maintomain/blob/7521a7b5c712bc50142ab0033397e09e4b5a72ae/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L430-L450)

```python
message = _LWD_EDGE_TO_CLOUD_DECODER.decode(data)
# ... 检查消息的 extra 是非空字节
extra_type = _lwd_extra_format(message_version, "edge_to_cloud")
wire_extra = msgspec.msgpack.decode(message.extra, type=extra_type)
# ... 把 wire_extra 转回 LwdExtra

if isinstance(message, LwdRangeNotify):
    for item in message.items:
        # ... 检查这个输入段的 extra 是非空字节
        msgspec.msgpack.decode(item.extra, type=extra_type)
return message, extra
```

###### 3. `lwd_decode_cloud_to_edge()` 边端收包

先读固定字段，再用云到边的格式解 `extra`。当前 v5 的格式里没有字段，`extra` 带的是 `{}` 编成的字节。 [完整代码](https://github.com/Chloe-orz/vllm-maintomain/blob/7521a7b5c712bc50142ab0033397e09e4b5a72ae/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L453-L468)

```python
message = _LWD_CLOUD_TO_EDGE_DECODER.decode(data)
# ... 检查消息的 extra 是非空字节
extra_type = _lwd_extra_format(message_version, "cloud_to_edge")
wire_extra = msgspec.msgpack.decode(message.extra, type=extra_type)
# ... 把 wire_extra 转回 LwdExtra
return message, extra
```

#### 这些函数实际怎么接起来

##### 发包

```text
主干 7182eb8d                                  │  改造方案 v5
                                               │
云端通知走重试发送时                           │  云端通知走重试发送时
_lwd_send_until_queued(peer, message)          │  _lwd_send_until_queued(peer, message, extra=None)
  ↓                                            │    ↓  把 extra 传给 _lwd_send
_lwd_send(peer, message)                       │  _lwd_send(peer, message, extra=...)
  │                                            │    ↓
  │                                            │  LwdControlPlane.message_version(peer)  取连接版本
  ↓                                            │    ↓
lwd_encode_message(message)                    │  lwd_encode_message(message, message_version=version, extra=...)
  │                                            │    ├─ 按消息类确定方向，再用 _lwd_extra_format(version, direction) 取格式类
  │                                            │    ├─ 将每块 extra 的字段填进所选格式类，用 msgspec.msgpack.encode() 写成字节
  │                                            │    │  每条消息、每个输入段都要带 extra。
  │                                            │    │  内容有值就编码进去，内容为空就发 {} 编成的字节。
  └─ msgspec.msgpack.encode(message)           │    └─ msgspec.msgpack.encode(message)  连同固定字段编码整包
  ↓                                            │    ↓
_lwd_sender.send(peer, payload)  入队          │  _lwd_sender.send(peer, payload)  入队
```

##### 收包

```text
主干 7182eb8d                                  │  改造方案 v5
                                               │
边→云（云端接收）                              │  边→云（云端接收）
_lwd_on_payload(peer, payload)                 │  _lwd_on_payload(peer, payload)
  │                                            │    ├─ version = LwdControlPlane.message_version(peer)  取版本供后面使用
  ↓                                            │    ↓
_lwd_decode(payload)                           │  _lwd_decode(payload, message_version=version)
  ↓                                            │    ↓
lwd_decode_edge_to_cloud(payload)              │  lwd_decode_edge_to_cloud(payload, message_version=version)
  └─ 读外层消息                                │    ├─ 先按 type 读外层，拿到 msg 和里面的 extra 字节
  │                                            │    ├─ 检查 msg.extra 是非空字节
  │                                            │    ├─ extra_type = _lwd_extra_format(version, "edge_to_cloud")
  │                                            │    ├─ msgspec.msgpack.decode(msg.extra, type=extra_type)  读出后转为 LwdExtra
  │                                            │    ├─ 收到输入批次时，逐个检查 item.extra 是非空字节，再按同一格式类解码
  │                                            │    └─ 返回 (msg, extra)
  ↓                                            │    ↓
_lwd_dispatch_message(peer, msg)               │  _lwd_dispatch_message(peer, msg, extra)
                                               │
云→边（边端接收）                              │  云→边（边端接收）
_lwd_on_payload(peer, payload)                 │  _lwd_on_payload(peer, payload)
  │                                            │    ├─ version = LwdControlPlane.message_version(peer)  取版本供后面使用
  ↓                                            │    ↓
_lwd_decode(payload)                           │  _lwd_decode(payload, message_version=version)
  ↓                                            │    ↓
lwd_decode_cloud_to_edge(payload)              │  lwd_decode_cloud_to_edge(payload, message_version=version)
  └─ 读外层消息                                │    ├─ 先按 type 读外层，拿到 msg 和里面的 extra 字节
  │                                            │    ├─ 检查 msg.extra 是非空字节
  │                                            │    ├─ extra_type = _lwd_extra_format(version, "cloud_to_edge")
  │                                            │    ├─ msgspec.msgpack.decode(msg.extra, type=extra_type)  v5 内容是 {}，转为 LwdExtra()
  │                                            │    └─ 返回 (msg, extra)
  ↓                                            │    ↓
_lwd_dispatch_message(peer, msg)               │  _lwd_dispatch_message(peer, msg, extra)
```

收包入口 `_lwd_on_payload()` 先取连接版本，再通过 `_lwd_decode()` 传给本端的解码函数。云端的 `LwdCloudEngineCoreMixin` 调 `lwd_decode_edge_to_cloud()`，边端的 `LwdEdgeEngineCore` 调 `lwd_decode_cloud_to_edge()`。这两个函数都先读外层，再按同一条连接的版本号选格式来解 `extra`。

批次里的输入段解码校验后保留原始字节。字节检查或解码失败时，`_lwd_on_payload()` 丢弃整包。 [改造后云端选方向](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/control_cloud_scheduler/lwd_cloud_engine.py#L333-L334) · [改造后边端选方向](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_engine.py#L443-L444) · [批次及 item 解码](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L465-L488)

[主干发包入口](https://github.com/vllm-data-comm/vllm/blob/7182eb8d866253058f175102803a5e833db7af14/vllm/v1/lwd_control/control_scheduler/lwd_base_engine.py#L306-L309) · [主干收包入口](https://github.com/vllm-data-comm/vllm/blob/7182eb8d866253058f175102803a5e833db7af14/vllm/v1/lwd_control/control_scheduler/lwd_base_engine.py#L570-L582) · [改造后发包入口](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/control_scheduler/lwd_base_engine.py#L308-L321) · [改造后收包入口](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/control_scheduler/lwd_base_engine.py#L582-L597) · [连接版本查询](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/lwd_comm/lwd_control_plane.py#L550-L555)

<details>
<summary>更多源码位置</summary>

- **消息结构和方向**　[主干类型和解码器](https://github.com/vllm-data-comm/vllm/blob/7182eb8d866253058f175102803a5e833db7af14/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L308-L351) · [改造后的类型和解码器](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L303-L331) · [主干的方向解码函数](https://github.com/vllm-data-comm/vllm/blob/7182eb8d866253058f175102803a5e833db7af14/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L332-L351)
- **扩展字段、编解码和业务调用**　[逐项解码](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L473-L488) · [边端构造请求数据](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_engine.py#L994-L1003) · [按版本选编解码](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L375-L399) · [主干登记请求](https://github.com/vllm-data-comm/vllm/blob/7182eb8d866253058f175102803a5e833db7af14/vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_engine.py#L988-L1007)
- **v5 测试版的格式和编码**　[v5 扩展结构和编解码](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L320-L372) · [编解码登记结构](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L375-L386) · [批次及 item 编码](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L437-L462) · [v5 转换与登记](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L334-L386)

</details>

#### 加 v6、v7、v8 要改哪里

##### 1. 新增有变化的方向格式

在 `lwd_messages.py` 给格式变化的方向新增类，写清字段名、类型和默认值。已发布版本的类、字段含义、默认值和登记项全部保留。外层消息的 `type` 和固定字段继续按原规则读写。 [当前 v5 的定义和登记方式](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L334-L399)

| 版本 | 边 → 云格式变化时新增 | 云 → 边格式变化时新增 |
| --- | --- | --- |
| v6 | `LwdEdgeToCloudExtraV6` | `LwdCloudToEdgeExtraV6` |
| v7 | `LwdEdgeToCloudExtraV7` | `LwdCloudToEdgeExtraV7` |
| v8 | `LwdEdgeToCloudExtraV8` | `LwdCloudToEdgeExtraV8` |

##### 2. 按字段变化决定还要改什么

边到云和云到边都按下面三种字段变化处理。

| 变化 | 开发人员要补的代码 |
| --- | --- |
| 从已有的 `LwdExtra` 里增减要传的字段，字段名和类型一致 | 在**新版对应方向的格式类**里增减字段。发送时只取该类声明的字段，接收时按同名字段填回 `LwdExtra`。旧版仍要传的字段保留在 `LwdExtra` 和旧版格式类里。 |
| 换字段名或类型，实际信息还是同一项 | 在**新版格式类**里加 `from_lwd_extra()` 和 `to_lwd_extra()`。前者把 `LwdExtra` 的字段值填成新版格式，后者把读出的新版值还原到 `LwdExtra`。发包和收包仍由原来的三个函数调用 MsgPack，有转换方法时才用它换值。 |
| 要传原来没有的信息 | 给 `LwdExtra` 加对应字段和默认值，在**发送方**拿到实际值并填入，在**接收方**用到这项信息的地方读取它。新版的方向格式声明这个字段。旧版连接读不到该值时，接收方按默认值保持原来的行为。 |

`_lwd_send()` 已经接收 `extra`，边端的 `_lwd_send_to_cloud()` 已经会把它传下去。本轮在 `lwd_cloud_engine.py` 的 `_lwd_send_until_queued()` 增加可选参数 `extra: LwdExtra | None = None`，重试时调用 `self._lwd_send(peer, message, extra=extra)`。目前云回边的 v5 `extra` 里没有字段，调用处使用默认的 `None`，v5 的 `{}` 字节由 `lwd_encode_message()` 生成。以后通知要发新信息，就在调用处传入填好的 `LwdExtra`。 [通用发送函数](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/control_scheduler/lwd_base_engine.py#L308-L321) · [边端发送函数](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_engine.py#L551-L581) · [边端通知处理](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_engine.py#L459-L506)

##### 3. 登记新版的两个方向

在 `_LWD_EXTRA_FORMATS` 加两条记录，键是 `(连接版本, 方向)`，值是格式类。假设 v6 只改边 → 云，云 → 边的 v6 登记直接用 v5 的格式类。

```python
_LWD_EXTRA_FORMATS = {
    (5, "edge_to_cloud"): LwdEdgeToCloudExtraV5,
    (5, "cloud_to_edge"): LwdCloudToEdgeExtraV5,
    (6, "edge_to_cloud"): LwdEdgeToCloudExtraV6,
    (6, "cloud_to_edge"): LwdCloudToEdgeExtraV5,
}
```

如果发布时云 → 边也改了格式，`(6, "cloud_to_edge")` 就登记 `LwdCloudToEdgeExtraV6`。两个方向都登记好，再把 `LWD_MESSAGE_VERSION` 更新为 `6`。云端收发都用这条连接记下的版本号，所以 v6 云端连 v5 边端时，两个方向仍查 `(5, 方向)`，继续用 v5 的写法和读法。 [版本常量](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L20-L28) · [当前版本读写入口](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L355-L399)

##### 4. 验证旧连接和新连接

| 组合 | 检查什么 |
| --- | --- |
| v5 边 + v5 云 | 确认旧包仍可读，两个方向的固定字段和 `extra` 内容符合定版的 v5 格式。 |
| v5 边 + v6 云 | 同一请求检查两个方向。云读边端的 v5 字段，云回边也按 v5 写。带 M-RoPE 的输入段仍发 `has_mrope=True`，云回边的 v5 `extra` 解开是 `{}`。 |
| v6 边 + v6 云 | 变动的方向出现新版字段并能还原成正确的 `LwdExtra`。沿用旧格式的方向仍按登记的类读写。 |
| 边端报未登记的版本 | 云端在握手时拒绝连接。 |

验收以本分支的 v5 格式为起点。上表的跨版本组合留到新版发布时验证。

## 3. 边云怎么握手、发包和收包

主干握手时要求边云消息版本相同。改造后，云端允许边端报自己支持的较早版本，前提是该版本的两个方向都已登记。链路版本 `LWD_LINK_PROTOCOL_VERSION` 仍是 1，单独校验。 [主干握手校验](https://github.com/vllm-data-comm/vllm/blob/7182eb8d866253058f175102803a5e833db7af14/vllm/v1/lwd_control/lwd_comm/lwd_handshake.py#L188-L192) · [链路版本和 Hello 字段](https://github.com/Chloe-orz/vllm-maintomain/blob/7521a7b5c712bc50142ab0033397e09e4b5a72ae/vllm/v1/lwd_control/lwd_comm/lwd_link_protocol.py#L31-L73)

下图以本次实现的 v5 边端连 v5 云端为例。

```mermaid
sequenceDiagram
    participant E as 用户边端 v5
    participant C as 运营商云端 v5

    Note over E,C: 1 握手定连接版本
    E->>C: LwdLinkHello，message_version = 5
    Note over E: 报的是边端的 LWD_MESSAGE_VERSION
    C->>C: _mismatch_reason()<br/>校验链路版本、身份、DP 和 runner
    C->>C: 检查边端版本不高于云端<br/>lwd_supports_message_version(5)
    Note over C: 查 _LWD_EXTRA_FORMATS<br/>确认 v5 的两个方向都已登记

    alt 握手通过
        C->>C: 在 _LwdEdgeSession 中记录 message_version = 5
        C-->>E: LwdLinkAccept
        Note over E: 连接上继续使用这次 Hello 报的版本 5
        C-->>E: 首条配置 LwdCloudParamsNotify，按 v5 发送
        E->>E: lwd_decode_cloud_to_edge() 按 v5 读配置

        Note over E,C: 2 边端发包
        Note over E: 登记请求时用 LwdExtra 填 LwdRequestNotify 的 extra<br/>发输入批次时，每个 LwdRangeItem 带自己的 extra
        E->>E: _lwd_send() 查目标连接版本 5<br/>lwd_encode_message() 先写 extra，再编码整包
        Note over E: DSV4 纯文本输入段的 has_mrope 默认为 False<br/>item.extra 和批次外层的 extra 都带 {} 编成的字节
        E->>C: 固定字段 + 边到云 v5 extra

        Note over E,C: 3 云端收包
        C->>C: _lwd_on_payload() 取连接版本 5<br/>传给 lwd_decode_edge_to_cloud()
        Note over C: 先读固定字段，再按 v5 解 extra<br/>输入批次逐项检查并解码 item.extra
        C->>C: _lwd_dispatch_message() 交给云端业务处理

        Note over E,C: 4 云回边也用同一个连接版本
        C->>C: _lwd_send() 查目标连接版本 5<br/>lwd_encode_message() 按云到边 v5 格式编码
        C-->>E: 前缀准备、心跳或结果通知<br/>固定字段 + 云到边 v5 extra
        E->>E: _lwd_on_payload() 取连接版本 5<br/>传给 lwd_decode_cloud_to_edge()
        Note over E: 先读固定字段，再按 v5 解 extra<br/>当前云回边的 v5 extra 读出 {}
    else 握手失败
        C-->>E: LwdLinkReject
    end
```

### 按当前 v5 代码看四步

1. **握手时记下边端版本。** 边端把 `LWD_MESSAGE_VERSION` 填进 `LwdLinkHello.message_version`。云端在 `_mismatch_reason()` 里检查边端版本是否高于自己，再用 `lwd_supports_message_version()` 查 `_LWD_EXTRA_FORMATS` 里是否登记了这个版本的两个方向。握手通过后，`on_hello()` 把版本保存到 `_LwdEdgeSession`，然后回 `LwdLinkAccept`。边端继续用自己在这条连接的 `Hello` 里报的版本。 [边端报版本](https://github.com/Chloe-orz/vllm-maintomain/blob/7521a7b5c712bc50142ab0033397e09e4b5a72ae/vllm/v1/lwd_control/lwd_comm/lwd_control_plane.py#L628-L640) · [云端校验和保存](https://github.com/Chloe-orz/vllm-maintomain/blob/7521a7b5c712bc50142ab0033397e09e4b5a72ae/vllm/v1/lwd_control/lwd_comm/lwd_handshake.py#L162-L222) · [查两个方向的登记](https://github.com/Chloe-orz/vllm-maintomain/blob/7521a7b5c712bc50142ab0033397e09e4b5a72ae/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L351-L361)

2. **边端发包时按连接版本写 `extra`。** `LwdEdgeEngineCore` 登记时填整条请求的 `extra`，`LwdEdgeScheduler` 给每个输入段填自己的 `extra`。`_lwd_send()` 调用 `LwdControlPlane.message_version(peer)` 取这条连接的版本，再把版本交给 `lwd_encode_message()`。它按方向和版本选格式，先把各块 `extra` 写成字节，再连同固定字段一起编码发出。 [登记请求](https://github.com/Chloe-orz/vllm-maintomain/blob/7521a7b5c712bc50142ab0033397e09e4b5a72ae/vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_engine.py#L975-L1031) · [组输入段](https://github.com/Chloe-orz/vllm-maintomain/blob/7521a7b5c712bc50142ab0033397e09e4b5a72ae/vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_scheduler.py#L1035-L1058) · [查连接版本](https://github.com/Chloe-orz/vllm-maintomain/blob/7521a7b5c712bc50142ab0033397e09e4b5a72ae/vllm/v1/lwd_control/lwd_comm/lwd_control_plane.py#L550-L556) · [发包入口](https://github.com/Chloe-orz/vllm-maintomain/blob/7521a7b5c712bc50142ab0033397e09e4b5a72ae/vllm/v1/lwd_control/control_scheduler/lwd_base_engine.py#L307-L319) · [编码](https://github.com/Chloe-orz/vllm-maintomain/blob/7521a7b5c712bc50142ab0033397e09e4b5a72ae/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L375-L427)

3. **收包时先取连接版本，进对应函数后先读固定字段。** `_lwd_on_payload()` 先查来源连接的版本。云端的 `_lwd_decode()` 调 `lwd_decode_edge_to_cloud()`，边端的 `_lwd_decode()` 调 `lwd_decode_cloud_to_edge()`。两个函数都先读固定字段，再用连接版本和方向解 `extra`。`LwdRangeNotify` 的每个输入段也在云端这一步逐项解码校验。读完后交给 `_lwd_dispatch_message()`。 [收包入口](https://github.com/Chloe-orz/vllm-maintomain/blob/7521a7b5c712bc50142ab0033397e09e4b5a72ae/vllm/v1/lwd_control/control_scheduler/lwd_base_engine.py#L580-L594) · [云端入口](https://github.com/Chloe-orz/vllm-maintomain/blob/7521a7b5c712bc50142ab0033397e09e4b5a72ae/vllm/v1/lwd_control/control_cloud_scheduler/lwd_cloud_engine.py#L333-L336) · [边端入口](https://github.com/Chloe-orz/vllm-maintomain/blob/7521a7b5c712bc50142ab0033397e09e4b5a72ae/vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_engine.py#L444-L447) · [两个方向的解码](https://github.com/Chloe-orz/vllm-maintomain/blob/7521a7b5c712bc50142ab0033397e09e4b5a72ae/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L430-L468)

4. **云回边继续用这条连接的版本。** 云端发首条 `LwdCloudParamsNotify`，以及后续的前缀准备、心跳和结果通知时，都经 `_lwd_send()` 取同一条连接的版本。用于重试的 `_lwd_send_until_queued()` 会把 `extra` 传给它。边端报 v5 时，云端用 `LwdCloudToEdgeExtraV5` 格式发，边端按同一份格式解开，目前读出的是 `{}`。 [首条配置和重试入口](https://github.com/Chloe-orz/vllm-maintomain/blob/7521a7b5c712bc50142ab0033397e09e4b5a72ae/vllm/v1/lwd_control/control_cloud_scheduler/lwd_cloud_engine.py#L338-L375) · [云端读取握手版本](https://github.com/Chloe-orz/vllm-maintomain/blob/7521a7b5c712bc50142ab0033397e09e4b5a72ae/vllm/v1/lwd_control/lwd_comm/lwd_control_plane.py#L1042-L1043) · [云回边 v5 格式](https://github.com/Chloe-orz/vllm-maintomain/blob/7521a7b5c712bc50142ab0033397e09e4b5a72ae/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L341-L354)

## 4. 验证

### 4.1 本分支的 v5 验证

消息和握手聚焦测试通过 24 项，覆盖边云两路消息往返、会话保存已登记版本，以及拒绝缺失或方向错误的 `extra`。

本地 ZeroMQ 回环通过 10 种控制消息。边、云两端各自从握手记录读出 v5，收到的请求保留了图片占位、M-RoPE 位置和推理解析器参数。同一批的两个输入段分别读出 `{"has_mrope": true}` 和 `{}`，五种云回边消息的 `extra` 均读出 `{}`。

本地 CPU 的协议用例只验证控制消息。真实推理、NPU、数据面和 CI 结果以该分支后续测试为准。

### 4.2 历史测试分支

下面记录此前的跨版本试验。试验字段和字段明细日志只用于原测试分支。

#### 测试版 v6 改了什么

为了单独验证按连接选版本，我们在 v5 的基础上做了一个 v6 测试版。固定字段沿用 v5，v6 的 `extra` 用必传的 `mrope_position_axes` 替换 v5 的 `has_mrope`。普通输入段发 `0`，带三轴 M-RoPE 的输入段发 `3`。这样看字段就能判断云端用的是哪一版格式。随后将 v5 和 v6 的 `[comm][wire]` 都改为 INFO，真机可以沿用原来的启动命令。 [v6 测试改动](https://github.com/Chloe-orz/vllm-maintomain/commit/72fd362b2aae845abdca954260845904b81d22c5) · [v6 扩展和转换](https://github.com/Chloe-orz/vllm-maintomain/blob/697ba21117937383a6dfd523e503fcd248151b5b/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L355-L397) · [测试版线上格式](https://github.com/Chloe-orz/vllm-maintomain/blob/697ba21117937383a6dfd523e503fcd248151b5b/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L334-L365)

v6 测试提交的 `lwd_messages.py` 一共有 **15 个类、17 个函数**。相对 v5 新增 `LwdExtraV6`、`_lwd_encode_v6_extra()`、`_lwd_decode_v6_extra()` 和两版共用的 `_lwd_business_extra()`。 [v6 的类和转换函数](https://github.com/Chloe-orz/vllm-maintomain/blob/697ba21117937383a6dfd523e503fcd248151b5b/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L355-L407)

| 测试版 | 提交和分支 |
| --- | --- |
| v5 测试版 | [`8ac35754`](https://github.com/Chloe-orz/vllm-maintomain/commit/8ac357542d3cd3e634173ee548fd891051b25663)，[`test/lwd-communication-v5-info`](https://github.com/Chloe-orz/vllm-maintomain/tree/test/lwd-communication-v5-info) |
| v6 测试版 | [`697ba211`](https://github.com/Chloe-orz/vllm-maintomain/commit/697ba21117937383a6dfd523e503fcd248151b5b)，[`test/lwd-communication-v5-v6`](https://github.com/Chloe-orz/vllm-maintomain/tree/test/lwd-communication-v5-v6) |

#### 提交搭配和通过标准

沿用原来能看到 INFO 的启动命令。每组打一条 DSV4 纯文本请求，在边端和云端各搜一次。实际运行使用各自的日志文件。

```bash
grep -F '[comm][wire]' vllm.log | grep -F 'LwdRangeItem'
```

| 组合 | 边端 / 云端提交 | 同一个 `request_id` 应看到什么 |
| --- | --- | --- |
| v5 → v6 | `8ac35754` / `697ba211` | 边端 `edge encode` 和云端 `cloud decode` 都是 `INFO`、`version=5`、`extra_fields=[]`、`extra_values={}`。这条连接的云端按 v5 读输入段。 |
| v6 → v6 | `697ba211` / `697ba211` | 两侧都是 `INFO`、`version=6`、`extra_fields=['mrope_position_axes']`、`extra_values={'mrope_position_axes': 0}`。这条连接使用 v6 新字段，`0` 表示没有 M-RoPE 数据。 |

验收时把三件事对上。先看握手的 `message version`，再用同一个请求 ID 对照边端的 `edge encode` 和云端的 `cloud decode`，最后确认这条请求能正常返回结果。握手行只证实登记了版本，字段行才显示实际发出的 `extra` 有哪些字段、云端用哪一版读到了什么。`extra_fields` 打印线上字段名，`extra_values` 打印日志允许展示的标量值，例如 M-RoPE 轴数。 [日志实现](https://github.com/Chloe-orz/vllm-maintomain/blob/697ba21117937383a6dfd523e503fcd248151b5b/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L440-L466)

#### 当时验证的结果

下面是本地 ZeroMQ 联通验证中纯文本输入段的日志，省略了时间和文件名前缀。

```text
INFO [comm][wire] edge encode LwdRangeItem version=5 request_id='text' extra_fields=[] extra_values={}
INFO [comm][wire] cloud decode LwdRangeItem version=5 request_id='text' extra_fields=[] extra_values={}
INFO [comm][wire] edge encode LwdRangeItem version=6 request_id='text' extra_fields=['mrope_position_axes'] extra_values={'mrope_position_axes': 0}
INFO [comm][wire] cloud decode LwdRangeItem version=6 request_id='text' extra_fields=['mrope_position_axes'] extra_values={'mrope_position_axes': 0}
```

- **本地已验证。** 用构造的 v5、v6 请求和输入段走真实 ZeroMQ，核对了上述两组 INFO 日志。构造的带 M-RoPE 输入段也验证了 v5 的 `has_mrope=True` 和 v6 的 `mrope_position_axes=3`。反向回复覆盖心跳和 `LwdPrefixReadyNotify`，边端按各自版本读到了响应。单测还覆盖不支持版本、缺失 `extra`、格式错误以及用错版本解析。本轮复跑 v6 的握手和消息测试共 35 项通过，v5 的协议和日志聚焦测试共 12 项通过。v6 的结构化输出实测用例遇到本地 `pycares` 依赖问题，改动前也能复现，本轮聚焦测试排除了该项。 [握手和反向回包用例](https://github.com/Chloe-orz/vllm-maintomain/blob/697ba21117937383a6dfd523e503fcd248151b5b/tests/v1/lwd_control/test_lwd_handshake.py#L66-L121) · [字段打印、缺失和错格式用例](https://github.com/Chloe-orz/vllm-maintomain/blob/697ba21117937383a6dfd523e503fcd248151b5b/tests/v1/lwd_control/test_lwd_messages.py#L310-L425)
- **真机已确认。** DSV4 纯文本的字段日志已经可见。真机结果按上表留存同一请求的边云两行和 API 返回结果。图文、约束解码和前缀缓存属于后续的真机功能回归。

## 附录 · 历史 GitHub 链接

<details>
<summary>展开原方案的代码和版本历史链接</summary>

这些链接用于追溯之前的分析基线。上文的字段和验证结果对应本轮测试提交。

- **版本历史** · [v0.23.0 消息定义](https://github.com/vllm-data-comm/vllm/blob/release/v0.23.0/vllm/v1/lwd_control/control_communication/lwd_notify.py) · [主线 ZMQ 改造 #11](https://github.com/vllm-data-comm/vllm/pull/11) · [v1 初版文件](https://github.com/vllm-data-comm/vllm/blob/750904f3cfc3f9fbd946b901faedeb45052c33f9/vllm/v1/lwd_control/lwd_comm/lwd_messages.py) · [v1 后期 #44](https://github.com/vllm-data-comm/vllm/pull/44) · [v2 #47](https://github.com/vllm-data-comm/vllm/pull/47) · [v3 #48](https://github.com/vllm-data-comm/vllm/pull/48) · [v4 #61](https://github.com/vllm-data-comm/vllm/pull/61) · [v1 的逐段字段约定](https://github.com/vllm-data-comm/vllm/blob/750904f3cfc3f9fbd946b901faedeb45052c33f9/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L23-L34)
- **多模态路径** · [旧云调度器如何传位置](https://github.com/vllm-data-comm/vllm/blob/f6732db80f723f8ec308da9965c92bdac23df500/vllm/v1/lwd_control/control_cloud_scheduler/lwd_cloud_scheduler.py#L518-L535) · [当前 runner 如何写整段位置](https://github.com/vllm-data-comm/vllm-ascend/blob/main/vllm_ascend/worker/lwd_cloud_model/lwd_cloud_model_runner.py#L245-L259)
- **现有消息和连接入口** · [主线基线](https://github.com/vllm-data-comm/vllm/commit/87790a8799c2c0ba8a698c67fa13313290c1531) · [当前消息定义](https://github.com/vllm-data-comm/vllm/blob/87790a8799c2c0ba8a698c67fa13313290c1531/vllm/v1/lwd_control/lwd_comm/lwd_messages.py) · [现有方向联合类型和标签](https://github.com/vllm-data-comm/vllm/blob/main/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L270-L307) · [云端握手会话](https://github.com/vllm-data-comm/vllm/blob/main/vllm/v1/lwd_control/lwd_comm/lwd_handshake.py#L90-L150)

### 字段回查链接

- **`LwdRequestNotify`** · [边端构造](https://github.com/vllm-data-comm/vllm/blob/87790a8799c2c0ba8a698c67efa13313290c1531/vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_engine.py#L465-L519) · [整段长度的登记和读取](https://github.com/vllm-data-comm/vllm/blob/87790a8799c2c0ba8a698c67efa13313290c1531/vllm/v1/lwd_control/control_cloud_scheduler/lwd_cloud_engine.py#L563-L612) · [EOS 和 `ignore_eos` 的实际处理](https://github.com/vllm-data-comm/vllm/blob/87790a8799c2c0ba8a698c67efa13313290c1531/vllm/sampling_params.py#L690-L718) · [文法约束对状态和缺省值的处理](https://github.com/vllm-data-comm/vllm/blob/87790a8799c2c0ba8a698c67efa13313290c1531/vllm/v1/structured_output/__init__.py#L235-L254) · [云端校验维数和字节数](https://github.com/vllm-data-comm/vllm-ascend/blob/main/vllm_ascend/worker/lwd_cloud_model/lwd_cloud_model_runner.py#L1039-L1052) · [云端把参数交给所选解析器](https://github.com/vllm-data-comm/vllm/blob/87790a8799c2c0ba8a698c67efa13313290c1531/vllm/v1/structured_output/__init__.py#L88-L113) · [边端模型处理](https://github.com/vllm-data-comm/vllm/blob/3d3f2ac12e7ddeb34b92ae87884c423b785b16a6/vllm/v1/lwd_control/lwd_model/lwd_model_family.py#L154-L188) · [边端组包](https://github.com/vllm-data-comm/vllm/blob/3d3f2ac12e7ddeb34b92ae87884c423b785b16a6/vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_engine.py#L434-L457) · [云端保存](https://github.com/vllm-data-comm/vllm/blob/3d3f2ac12e7ddeb34b92ae87884c423b785b16a6/vllm/v1/lwd_control/control_cloud_scheduler/lwd_cloud_engine.py#L687-L706) · [Ascend runner 读取](https://github.com/vllm-data-comm/vllm-ascend/blob/a0643031408450ee082f8d16410a7c368af4d968/vllm_ascend/worker/lwd_cloud_model/lwd_cloud_model_runner.py#L295-L310) · [云端取预留命中值](https://github.com/vllm-data-comm/vllm/blob/87790a8799c2c0ba8a698c67efa13313290c1531/vllm/v1/lwd_control/control_cloud_scheduler/lwd_cloud_engine.py#L402-L432) · [云端比较业务版本号](https://github.com/vllm-data-comm/vllm/blob/87790a8799c2c0ba8a698c67efa13313290c1531/vllm/v1/lwd_control/lwd_comm/lwd_handshake.py#L158-L167) · [DSV4.1 的 v5 版本号](https://github.com/vllm-data-comm/vllm/blob/3d3f2ac12e7ddeb34b92ae87884c423b785b16a6/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L21-L24) · [DSV4.1 新增字段](https://github.com/vllm-data-comm/vllm/blob/3d3f2ac12e7ddeb34b92ae87884c423b785b16a6/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L87-L95) · [新 main 图片占位字段](https://github.com/vllm-data-comm/vllm/blob/fe659eb57d052c9c65cacaf3495309e52ac210a4/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L89-L92) · [按模型选择图片占位处理](https://github.com/vllm-data-comm/vllm/blob/fe659eb57d052c9c65cacaf3495309e52ac210a4/vllm/v1/lwd_control/lwd_model/lwd_model_family.py#L209-L220)
- **`LwdRangeNotify`** · [定义](https://github.com/vllm-data-comm/vllm/blob/main/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L30-L56) · [云端配对和登记](https://github.com/vllm-data-comm/vllm/blob/main/vllm/v1/lwd_control/control_cloud_scheduler/lwd_cloud_engine.py#L553-L605) · [重连替换旧会话](https://github.com/vllm-data-comm/vllm/blob/87790a8799c2c0ba8a698c67efa13313290c1531/vllm/v1/lwd_control/lwd_comm/lwd_handshake.py#L129-L150) · [云端按序拆 UP 数据](https://github.com/vllm-data-comm/vllm-ascend/blob/main/vllm_ascend/worker/lwd_cloud_model/lwd_cloud_worker.py#L471-L485)
- **`LwdRangeItem`** · [定义](https://github.com/vllm-data-comm/vllm/blob/87790a8799c2c0ba8a698c67efa13313290c1531/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L30-L46) · [边端构造](https://github.com/vllm-data-comm/vllm/blob/87790a8799c2c0ba8a698c67efa13313290c1531/vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_scheduler.py#L956-L992)
- **`LwdAbortNotify`** · [定义](https://github.com/vllm-data-comm/vllm/blob/87790a8799c2c0ba8a698c67efa13313290c1531/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L202-L208) · [云端取消](https://github.com/vllm-data-comm/vllm/blob/87790a8799c2c0ba8a698c67efa13313290c1531/vllm/v1/lwd_control/control_cloud_scheduler/lwd_cloud_engine.py#L636-L662) · [云端取消条件和清理](https://github.com/vllm-data-comm/vllm/blob/87790a8799c2c0ba8a698c67efa13313290c1531/vllm/v1/lwd_control/control_cloud_scheduler/lwd_cloud_engine.py#L636-L663)
- **`LwdC2eNotify`** · [定义](https://github.com/vllm-data-comm/vllm/blob/main/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L270-L303) · [构造 unembed 批次](https://github.com/vllm-data-comm/vllm/blob/87790a8799c2c0ba8a698c67efa13313290c1531/vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_scheduler.py#L1132-L1153) · [正常结果和诊断回包各自组包](https://github.com/vllm-data-comm/vllm/blob/87790a8799c2c0ba8a698c67efa13313290c1531/vllm/v1/lwd_control/control_cloud_scheduler/lwd_cloud_scheduler.py#L457-L524) · [边端按请求顺序读结果](https://github.com/vllm-data-comm/vllm/blob/87790a8799c2c0ba8a698c67efa13313290c1531/vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_scheduler.py#L490-L524)
- **`LwdCloudParamsNotify`** · [定义](https://github.com/vllm-data-comm/vllm/blob/87790a8799c2c0ba8a698c67efa13313290c1531/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L228-L248) · [云端填写](https://github.com/vllm-data-comm/vllm/blob/87790a8799c2c0ba8a698c67efa13313290c1531/vllm/v1/lwd_control/control_cloud_scheduler/lwd_cloud_engine.py#L262-L278) · [边端采用配置](https://github.com/vllm-data-comm/vllm/blob/87790a8799c2c0ba8a698c67efa13313290c1531/vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_engine.py#L126-L202) · [边端记录探测粒度](https://github.com/vllm-data-comm/vllm/blob/87790a8799c2c0ba8a698c67efa13313290c1531/vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_engine.py#L136-L148) · [边端设置通用缓存配置](https://github.com/vllm-data-comm/vllm/blob/87790a8799c2c0ba8a698c67efa13313290c1531/vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_engine.py#L171-L198)
- **`LwdPrefixReadyNotify`** · [定义](https://github.com/vllm-data-comm/vllm/blob/87790a8799c2c0ba8a698c67efa13313290c1531/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L251-L257) · [云端发送](https://github.com/vllm-data-comm/vllm/blob/main/vllm/v1/lwd_control/control_cloud_scheduler/lwd_cloud_engine.py#L332-L368) · [边端匹配轮次及处理结果](https://github.com/vllm-data-comm/vllm/blob/87790a8799c2c0ba8a698c67efa13313290c1531/vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_prefix_control.py#L103-L135) · [新 main 的 `replay_start`](https://github.com/vllm-data-comm/vllm/blob/fe659eb57d052c9c65cacaf3495309e52ac210a4/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L256-L264) · [云端填写发送起点](https://github.com/vllm-data-comm/vllm/blob/fe659eb57d052c9c65cacaf3495309e52ac210a4/vllm/v1/lwd_control/control_cloud_scheduler/lwd_cloud_engine.py#L332-L358) · [边端应用发送起点](https://github.com/vllm-data-comm/vllm/blob/fe659eb57d052c9c65cacaf3495309e52ac210a4/vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_scheduler.py#L783-L803)
- **`LwdRefillNotify`** · [定义](https://github.com/vllm-data-comm/vllm/blob/87790a8799c2c0ba8a698c67efa13313290c1531/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L260-L266) · [云端调度](https://github.com/vllm-data-comm/vllm/blob/main/vllm/v1/lwd_control/control_cloud_scheduler/lwd_cloud_scheduler.py#L158-L206) · [start_row, end_row)` 切出补发数据，组包前再检查请求和轮次。新版要保留范围单位和边界，覆盖补发排队期间的取消或重试。 [边端校验范围与轮次](https://github.com/vllm-data-comm/vllm/blob/87790a8799c2c0ba8a698c67efa13313290c1531/vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_scheduler.py#L841-L871) · [补发出队时再核对请求](https://github.com/vllm-data-comm/vllm/blob/87790a8799c2c0ba8a698c67efa13313290c1531/vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_scheduler.py#L907-L942)
- **`LwdGenChainNotify`** · [定义](https://github.com/vllm-data-comm/vllm/blob/87790a8799c2c0ba8a698c67efa13313290c1531/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L210-L215) · [云端分发](https://github.com/vllm-data-comm/vllm/blob/main/vllm/v1/lwd_control/control_cloud_scheduler/lwd_cloud_engine.py#L500-L546)
- **`LwdFinishNotify`** · [定义](https://github.com/vllm-data-comm/vllm/blob/87790a8799c2c0ba8a698c67efa13313290c1531/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L218-L225) · [云端常规消息分发](https://github.com/vllm-data-comm/vllm/blob/87790a8799c2c0ba8a698c67efa13313290c1531/vllm/v1/lwd_control/control_cloud_scheduler/lwd_cloud_engine.py#L524-L546)
- **固定 · 请求信息（2）** · [边端登记](https://github.com/vllm-data-comm/vllm/blob/87790a8799c2c0ba8a698c67efa13313290c1531/vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_engine.py#L487-L495) · [云端登记请求](https://github.com/vllm-data-comm/vllm/blob/87790a8799c2c0ba8a698c67efa13313290c1531/vllm/v1/lwd_control/control_cloud_scheduler/lwd_cloud_engine.py#L537-L546) · [输入长度的登记与读取](https://github.com/vllm-data-comm/vllm/blob/87790a8799c2c0ba8a698c67efa13313290c1531/vllm/v1/lwd_control/control_cloud_scheduler/lwd_cloud_engine.py#L553-L612)
- **固定 · 生成与停止（5）** · [共用字段表](https://github.com/vllm-data-comm/vllm/blob/87790a8799c2c0ba8a698c67efa13313290c1531/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L182-L199) · [边端取值](https://github.com/vllm-data-comm/vllm/blob/87790a8799c2c0ba8a698c67efa13313290c1531/vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_engine.py#L465-L495)
- **固定 · 采样（8）** · [边端组包](https://github.com/vllm-data-comm/vllm/blob/87790a8799c2c0ba8a698c67efa13313290c1531/vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_engine.py#L465-L475) · [云端重建配置](https://github.com/vllm-data-comm/vllm/blob/87790a8799c2c0ba8a698c67efa13313290c1531/vllm/v1/lwd_control/control_cloud_scheduler/lwd_cloud_engine.py#L725-L734)
- **固定 · 共用可选前缀缓存（5）** · [五项字段写入](https://github.com/vllm-data-comm/vllm/blob/87790a8799c2c0ba8a698c67efa13313290c1531/vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_engine.py#L489-L507) · [云端接收哈希、轮次和探测状态](https://github.com/vllm-data-comm/vllm/blob/87790a8799c2c0ba8a698c67efa13313290c1531/vllm/v1/lwd_control/control_cloud_scheduler/lwd_cloud_engine.py#L678-L734) · [原生命中预留](https://github.com/vllm-data-comm/vllm/blob/87790a8799c2c0ba8a698c67efa13313290c1531/vllm/v1/lwd_control/control_cloud_scheduler/lwd_cloud_engine.py#L383-L420) · [恢复时读取标记](https://github.com/vllm-data-comm/vllm/blob/87790a8799c2c0ba8a698c67efa13313290c1531/vllm/v1/lwd_control/control_cloud_scheduler/lwd_cloud_scheduler.py#L158-L177) · [缓存启用条件](https://github.com/vllm-data-comm/vllm/blob/87790a8799c2c0ba8a698c67efa13313290c1531/vllm/v1/lwd_control/control_cloud_scheduler/lwd_prefix_cache.py#L192-L239)
- **固定 · 共用可选结构化输出（1）** · [边端打包规则](https://github.com/vllm-data-comm/vllm/blob/87790a8799c2c0ba8a698c67efa13313290c1531/vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_engine.py#L508-L515) · [云端重建规则并初始化文法](https://github.com/vllm-data-comm/vllm/blob/87790a8799c2c0ba8a698c67efa13313290c1531/vllm/v1/lwd_control/control_cloud_scheduler/lwd_cloud_engine.py#L607-L619) · [结构化输出管理器](https://github.com/vllm-data-comm/vllm/blob/87790a8799c2c0ba8a698c67efa13313290c1531/vllm/v1/structured_output/__init__.py#L115-L131)
- **固定 · 共用可选思考状态（1）** · [边端取值](https://github.com/vllm-data-comm/vllm/blob/87790a8799c2c0ba8a698c67efa13313290c1531/vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_engine.py#L476-L486) · [云端回填](https://github.com/vllm-data-comm/vllm/blob/87790a8799c2c0ba8a698c67efa13313290c1531/vllm/v1/lwd_control/control_cloud_scheduler/lwd_cloud_engine.py#L704-L715) · [云端文法起点判断](https://github.com/vllm-data-comm/vllm/blob/87790a8799c2c0ba8a698c67efa13313290c1531/vllm/v1/structured_output/__init__.py#L225-L254)
- **按模型能力封装（1）** · [边端能力和输入判断](https://github.com/vllm-data-comm/vllm/blob/87790a8799c2c0ba8a698c67efa13313290c1531/vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_scheduler.py#L741-L798) · [Qwen3.5 复用 Qwen3-VL](https://github.com/vllm-data-comm/vllm/blob/87790a8799c2c0ba8a698c67efa13313290c1531/vllm/model_executor/models/qwen3_5.py#L472-L478)
- **按解析器封装（1）** · [云端构造所选解析器](https://github.com/vllm-data-comm/vllm/blob/87790a8799c2c0ba8a698c67efa13313290c1531/vllm/v1/structured_output/__init__.py#L82-L113) · [Qwen3](https://github.com/vllm-data-comm/vllm/blob/87790a8799c2c0ba8a698c67efa13313290c1531/vllm/parser/qwen3.py#L224-L237) · [DSV4](https://github.com/vllm-data-comm/vllm/blob/87790a8799c2c0ba8a698c67efa13313290c1531/vllm/parser/deepseek_v4.py#L238-L258) · [DSV4.1](https://github.com/vllm-data-comm/vllm/blob/87790a8799c2c0ba8a698c67efa13313290c1531/vllm/parser/deepseek_v41.py#L64)

### 旧方案其他引用

- [新 main 基线](https://github.com/vllm-data-comm/vllm/commit/fe659eb57d052c9c65cacaf3495309e52ac210a4) · [新 main 的 v5 消息定义](https://github.com/vllm-data-comm/vllm/blob/fe659eb57d052c9c65cacaf3495309e52ac210a4/vllm/v1/lwd_control/lwd_comm/lwd_messages.py) · [此前分析基线](https://github.com/vllm-data-comm/vllm/commit/87790a8799c2c0ba8a698c67efa13313290c1531) · [此前 v5 消息定义](https://github.com/vllm-data-comm/vllm/blob/87790a8799c2c0ba8a698c67efa13313290c1531/vllm/v1/lwd_control/lwd_comm/lwd_messages.py)
- [边云权重切分](https://github.com/vllm-data-comm/vllm/blob/main/docs/design/lwd_weight_split.md#L72-L82) · [边端填命中数](https://github.com/vllm-data-comm/vllm/blob/fe659eb57d052c9c65cacaf3495309e52ac210a4/vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_engine.py#L493-L513) · [原生云端取预留命中值](https://github.com/vllm-data-comm/vllm/blob/fe659eb57d052c9c65cacaf3495309e52ac210a4/vllm/v1/lwd_control/control_cloud_scheduler/lwd_cloud_engine.py#L421-L451) · [边端组包和 UP 顺序](https://github.com/vllm-data-comm/vllm/blob/87790a8799c2c0ba8a698c67efa13313290c1531/vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_scheduler.py#L800-L838)
- [云端按连接去重](https://github.com/vllm-data-comm/vllm/blob/87790a8799c2c0ba8a698c67efa13313290c1531/vllm/v1/lwd_control/control_cloud_scheduler/lwd_cloud_engine.py#L553-L576) · [字段默认值](https://github.com/vllm-data-comm/vllm/blob/87790a8799c2c0ba8a698c67efa13313290c1531/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L30-L45) · [普通组包](https://github.com/vllm-data-comm/vllm/blob/87790a8799c2c0ba8a698c67efa13313290c1531/vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_scheduler.py#L976-L985) · [补发组包](https://github.com/vllm-data-comm/vllm/blob/87790a8799c2c0ba8a698c67efa13313290c1531/vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_scheduler.py#L929-L936)
- [云端从请求消息读取位置](https://github.com/vllm-data-comm/vllm/blob/87790a8799c2c0ba8a698c67efa13313290c1531/vllm/v1/lwd_control/control_cloud_scheduler/lwd_cloud_engine.py#L704-L718) · [云端拆包实际读取的字段](https://github.com/vllm-data-comm/vllm/blob/87790a8799c2c0ba8a698c67efa13313290c1531/vllm/v1/lwd_control/control_cloud_scheduler/lwd_cloud_engine.py#L582-L604) · [DSV4.1 发布线对应接收](https://github.com/vllm-data-comm/vllm/blob/3d3f2ac12e7ddeb34b92ae87884c423b785b16a6/vllm/v1/lwd_control/control_cloud_scheduler/lwd_cloud_engine.py#L565-L586) · [云端取值](https://github.com/vllm-data-comm/vllm/blob/87790a8799c2c0ba8a698c67efa13313290c1531/vllm/v1/lwd_control/control_cloud_scheduler/lwd_cloud_engine.py#L180-L189)
- [`use_eagle()` 包含 MTP](https://github.com/vllm-data-comm/vllm/blob/87790a8799c2c0ba8a698c67efa13313290c1531/vllm/config/speculative.py#L1909-L1913) · [边 → 云解码类型](https://github.com/vllm-data-comm/vllm/blob/87790a8799c2c0ba8a698c67efa13313290c1531/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L294-L309) · [云端分发](https://github.com/vllm-data-comm/vllm/blob/87790a8799c2c0ba8a698c67efa13313290c1531/vllm/v1/lwd_control/control_cloud_scheduler/lwd_cloud_engine.py#L466-L478) · [消息丢弃入口](https://github.com/vllm-data-comm/vllm/blob/87790a8799c2c0ba8a698c67efa13313290c1531/vllm/v1/lwd_control/control_scheduler/lwd_base_engine.py#L141-L153)
- [边 → 云解码类型](https://github.com/vllm-data-comm/vllm/blob/87790a8799c2c0ba8a698c67efa13313290c1531/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L294-L307) · [结束码读取](https://github.com/vllm-data-comm/vllm/blob/87790a8799c2c0ba8a698c67efa13313290c1531/vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_scheduler.py#L596-L602) · [云端发送用量事件](https://github.com/vllm-data-comm/vllm/blob/87790a8799c2c0ba8a698c67efa13313290c1531/vllm/v1/lwd_control/control_cloud_scheduler/lwd_cloud_engine.py#L799-L826) · [边端读结果](https://github.com/vllm-data-comm/vllm/blob/87790a8799c2c0ba8a698c67efa13313290c1531/vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_scheduler.py#L488-L524)
- [边端位置生成](https://github.com/vllm-data-comm/vllm/blob/87790a8799c2c0ba8a698c67efa13313290c1531/vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_scheduler.py#L782-L798) · [调度器传位置](https://github.com/vllm-data-comm/vllm/blob/main/vllm/v1/lwd_control/control_cloud_scheduler/lwd_cloud_scheduler.py#L338-L343) · [云端检查和写入](https://github.com/vllm-data-comm/vllm-ascend/blob/main/vllm_ascend/worker/lwd_cloud_model/lwd_cloud_model_runner.py#L1039-L1055) · [v5 字段约定](https://github.com/vllm-data-comm/vllm/blob/87790a8799c2c0ba8a698c67efa13313290c1531/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L89-L105)
- [云端保存轮次和探测状态](https://github.com/vllm-data-comm/vllm/blob/87790a8799c2c0ba8a698c67efa13313290c1531/vllm/v1/lwd_control/control_cloud_scheduler/lwd_cloud_engine.py#L704-L723) · [边端过滤旧轮次结果](https://github.com/vllm-data-comm/vllm/blob/87790a8799c2c0ba8a698c67efa13313290c1531/vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_scheduler.py#L502-L518) · [消息类和编解码](https://github.com/vllm-data-comm/vllm/blob/main/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L294-L331) · [v5 版本校验的原有动机](https://github.com/vllm-data-comm/vllm/blob/87790a8799c2c0ba8a698c67efa13313290c1531/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L3-L24)
- [v5 引入 #68](https://github.com/vllm-data-comm/vllm/pull/68) · [reasoning 变更 #78](https://github.com/vllm-data-comm/vllm/pull/78) · [v5 请求消息](https://github.com/vllm-data-comm/vllm/blob/87790a8799c2c0ba8a698c67efa13313290c1531/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L59-L118) · [模型注册表](https://github.com/vllm-data-comm/vllm/blob/87790a8799c2c0ba8a698c67efa13313290c1531/vllm/model_executor/models/registry.py#L375-L382)
- [边端探测结果处理](https://github.com/vllm-data-comm/vllm/blob/87790a8799c2c0ba8a698c67efa13313290c1531/vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_engine.py#L357-L382) · [云端结构化输出校验](https://github.com/vllm-data-comm/vllm/blob/87790a8799c2c0ba8a698c67efa13313290c1531/vllm/v1/lwd_control/control_cloud_scheduler/lwd_cloud_engine.py#L725-L748) · [握手定义](https://github.com/vllm-data-comm/vllm/blob/main/vllm/v1/lwd_control/lwd_comm/lwd_link_protocol.py#L60-L90) · [边端如何报版本](https://github.com/vllm-data-comm/vllm/blob/main/vllm/v1/lwd_control/lwd_comm/lwd_control_plane.py#L578-L594)
- [当前云端等号校验](https://github.com/vllm-data-comm/vllm/blob/main/vllm/v1/lwd_control/lwd_comm/lwd_handshake.py#L129-L178) · [云端登记连接](https://github.com/vllm-data-comm/vllm/blob/main/vllm/v1/lwd_control/lwd_comm/lwd_control_plane.py#L788-L811) · [第一条配置](https://github.com/vllm-data-comm/vllm/blob/main/vllm/v1/lwd_control/control_cloud_scheduler/lwd_cloud_engine.py#L300-L312) · [引擎收发](https://github.com/vllm-data-comm/vllm/blob/main/vllm/v1/lwd_control/control_scheduler/lwd_base_engine.py#L126-L157)
- [云端握手](https://github.com/vllm-data-comm/vllm/blob/main/vllm/v1/lwd_control/lwd_comm/lwd_handshake.py#L90-L199) · [边端处理 Accept](https://github.com/vllm-data-comm/vllm/blob/main/vllm/v1/lwd_control/lwd_comm/lwd_handshake.py#L61-L86) · [边端登记](https://github.com/vllm-data-comm/vllm/blob/main/vllm/v1/lwd_control/lwd_comm/lwd_control_plane.py#L659-L708) · [注册与发送](https://github.com/vllm-data-comm/vllm/blob/main/vllm/v1/lwd_control/lwd_comm/lwd_control_plane.py#L164-L235)
- [收包与出站队列](https://github.com/vllm-data-comm/vllm/blob/main/vllm/v1/lwd_control/lwd_comm/lwd_control_plane.py#L407-L525) · [边端解码](https://github.com/vllm-data-comm/vllm/blob/main/vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_engine.py#L210-L211) · [云端配置与解码](https://github.com/vllm-data-comm/vllm/blob/main/vllm/v1/lwd_control/control_cloud_scheduler/lwd_cloud_engine.py#L300-L368) · [云端请求构造](https://github.com/vllm-data-comm/vllm/blob/87790a8799c2c0ba8a698c67efa13313290c1531/vllm/v1/lwd_control/control_cloud_scheduler/lwd_cloud_engine.py#L667-L748)
- [现有消息测试](https://github.com/vllm-data-comm/vllm/blob/main/tests/v1/lwd_control/test_lwd_messages.py) · [现有握手测试](https://github.com/vllm-data-comm/vllm/blob/main/tests/v1/lwd_control/test_lwd_handshake.py) · [现有多连接测试](https://github.com/vllm-data-comm/vllm/blob/main/tests/v1/lwd_control/test_lwd_control_plane_multi_link.py)

### 上一版引用的测试代码

- [控制面设计](https://github.com/Chloe-orz/vllm-maintomain/blob/697ba21117937383a6dfd523e503fcd248151b5b/docs/design/lwd_control_plane.md) · [测试版缺失 extra 的处理](https://github.com/Chloe-orz/vllm-maintomain/blob/697ba21117937383a6dfd523e503fcd248151b5b/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L503-L525) · [消息类型定义](https://github.com/Chloe-orz/vllm-maintomain/blob/697ba21117937383a6dfd523e503fcd248151b5b/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L303-L317) · [请求定义](https://github.com/Chloe-orz/vllm-maintomain/blob/697ba21117937383a6dfd523e503fcd248151b5b/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L62-L102)
- [边端填写扩展](https://github.com/Chloe-orz/vllm-maintomain/blob/697ba21117937383a6dfd523e503fcd248151b5b/vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_engine.py#L983-L1029) · [定义](https://github.com/Chloe-orz/vllm-maintomain/blob/697ba21117937383a6dfd523e503fcd248151b5b/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L50-L59) · [定义](https://github.com/Chloe-orz/vllm-maintomain/blob/697ba21117937383a6dfd523e503fcd248151b5b/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L32-L47) · [边端建 item](https://github.com/Chloe-orz/vllm-maintomain/blob/697ba21117937383a6dfd523e503fcd248151b5b/vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_scheduler.py#L1035-L1058)
- [定义](https://github.com/Chloe-orz/vllm-maintomain/blob/697ba21117937383a6dfd523e503fcd248151b5b/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L187-L193) · [定义](https://github.com/Chloe-orz/vllm-maintomain/blob/697ba21117937383a6dfd523e503fcd248151b5b/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L263-L285) · [定义](https://github.com/Chloe-orz/vllm-maintomain/blob/697ba21117937383a6dfd523e503fcd248151b5b/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L216-L237) · [云端取值](https://github.com/Chloe-orz/vllm-maintomain/blob/697ba21117937383a6dfd523e503fcd248151b5b/vllm/v1/lwd_control/control_cloud_scheduler/lwd_cloud_engine.py#L285-L301)
- [MTP 分类](https://github.com/Chloe-orz/vllm-maintomain/blob/697ba21117937383a6dfd523e503fcd248151b5b/vllm/config/speculative.py#L2049-L2053) · [定义](https://github.com/Chloe-orz/vllm-maintomain/blob/697ba21117937383a6dfd523e503fcd248151b5b/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L240-L249) · [边端应用起点](https://github.com/Chloe-orz/vllm-maintomain/blob/697ba21117937383a6dfd523e503fcd248151b5b/vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_prefix_control.py#L129-L144) · [start_row, end_row)` 范围，带请求轮次。 [定义](https://github.com/Chloe-orz/vllm-maintomain/blob/697ba21117937383a6dfd523e503fcd248151b5b/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L252-L260)
- [定义](https://github.com/Chloe-orz/vllm-maintomain/blob/697ba21117937383a6dfd523e503fcd248151b5b/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L196-L202) · [云端分发](https://github.com/Chloe-orz/vllm-maintomain/blob/697ba21117937383a6dfd523e503fcd248151b5b/vllm/v1/lwd_control/control_cloud_scheduler/lwd_cloud_engine.py#L573-L587) · [定义](https://github.com/Chloe-orz/vllm-maintomain/blob/697ba21117937383a6dfd523e503fcd248151b5b/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L205-L213) · [API 用量](https://github.com/Chloe-orz/vllm-maintomain/blob/697ba21117937383a6dfd523e503fcd248151b5b/vllm/entrypoints/openai/chat_completion/serving.py#L853-L879)
- [定义](https://github.com/Chloe-orz/vllm-maintomain/blob/697ba21117937383a6dfd523e503fcd248151b5b/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L288-L300) · [当前请求定义](https://github.com/Chloe-orz/vllm-maintomain/blob/697ba21117937383a6dfd523e503fcd248151b5b/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L71-L102) · [字段、默认值和转换函数](https://github.com/Chloe-orz/vllm-maintomain/blob/697ba21117937383a6dfd523e503fcd248151b5b/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L320-L407) · [云端构造请求](https://github.com/Chloe-orz/vllm-maintomain/blob/697ba21117937383a6dfd523e503fcd248151b5b/vllm/v1/lwd_control/control_cloud_scheduler/lwd_cloud_engine.py#L980-L999)
- [云端发原生前缀结果](https://github.com/Chloe-orz/vllm-maintomain/blob/697ba21117937383a6dfd523e503fcd248151b5b/vllm/v1/lwd_control/control_cloud_scheduler/lwd_cloud_engine.py#L387-L432) · [云端预留并回报命中](https://github.com/Chloe-orz/vllm-maintomain/blob/697ba21117937383a6dfd523e503fcd248151b5b/vllm/v1/lwd_control/control_cloud_scheduler/lwd_cloud_engine.py#L509-L539) · [Hello 定义](https://github.com/Chloe-orz/vllm-maintomain/blob/697ba21117937383a6dfd523e503fcd248151b5b/vllm/v1/lwd_control/lwd_comm/lwd_link_protocol.py#L63-L90) · [边端报版本](https://github.com/Chloe-orz/vllm-maintomain/blob/697ba21117937383a6dfd523e503fcd248151b5b/vllm/v1/lwd_control/lwd_comm/lwd_control_plane.py#L628-L640)
- [云端保存和校验](https://github.com/Chloe-orz/vllm-maintomain/blob/697ba21117937383a6dfd523e503fcd248151b5b/vllm/v1/lwd_control/lwd_comm/lwd_handshake.py#L159-L222) · [组请求](https://github.com/Chloe-orz/vllm-maintomain/blob/697ba21117937383a6dfd523e503fcd248151b5b/vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_engine.py#L972-L1029) · [取连接版本](https://github.com/Chloe-orz/vllm-maintomain/blob/697ba21117937383a6dfd523e503fcd248151b5b/vllm/v1/lwd_control/lwd_comm/lwd_control_plane.py#L550-L555) · [发送入口](https://github.com/Chloe-orz/vllm-maintomain/blob/697ba21117937383a6dfd523e503fcd248151b5b/vllm/v1/lwd_control/control_scheduler/lwd_base_engine.py#L308-L321)
- [逐项编码](https://github.com/Chloe-orz/vllm-maintomain/blob/697ba21117937383a6dfd523e503fcd248151b5b/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L469-L500) · [接收入口](https://github.com/Chloe-orz/vllm-maintomain/blob/697ba21117937383a6dfd523e503fcd248151b5b/vllm/v1/lwd_control/control_scheduler/lwd_base_engine.py#L582-L597) · [逐项解码](https://github.com/Chloe-orz/vllm-maintomain/blob/697ba21117937383a6dfd523e503fcd248151b5b/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L503-L537) · [首条配置发送](https://github.com/Chloe-orz/vllm-maintomain/blob/697ba21117937383a6dfd523e503fcd248151b5b/vllm/v1/lwd_control/control_cloud_scheduler/lwd_cloud_engine.py#L333-L356)
- [云端查握手记录](https://github.com/Chloe-orz/vllm-maintomain/blob/697ba21117937383a6dfd523e503fcd248151b5b/vllm/v1/lwd_control/lwd_comm/lwd_control_plane.py#L1033-L1047) · [默认扩展块](https://github.com/Chloe-orz/vllm-maintomain/blob/697ba21117937383a6dfd523e503fcd248151b5b/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L417-L424) · [编码细节](https://github.com/Chloe-orz/vllm-maintomain/blob/697ba21117937383a6dfd523e503fcd248151b5b/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L475-L493) · [当前版本读写入口](https://github.com/Chloe-orz/vllm-maintomain/blob/697ba21117937383a6dfd523e503fcd248151b5b/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L368-L437)

</details>
