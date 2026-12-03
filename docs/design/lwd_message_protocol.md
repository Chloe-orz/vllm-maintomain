# LWD 边云消息协议改造方案

更新日期为 2026-12-03。用户维护边端，运营商维护云端。握手沿用链路版本 `1` 的校验，移除 `Hello` 里的业务消息版本 `message_version` 和对应校验。两处 `extra` 都以字典放进消息，收包时和固定字段一起读出 `extra` 里的字段名。认识的字段才解值，未知字段打 ERROR 后跳过。

本轮改的是 ZeroMQ 上的业务控制消息。UP 和 DOWN 张量走部署配置指定的数据面，`device` 使用 HCCL，`host` 使用 UCX。同一连接的边云仍要配套部署模型、权重切分、tokenizer、runner 和张量格式。 [控制面设计](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/docs/design/lwd_control_plane.md) · [数据面设计](https://github.com/vllm-data-comm/vllm/blob/7182eb8d866253058f175102803a5e833db7af14/docs/design/lwd_host_data_plane.md#L3-L14)

评审意见原文

通信版本兼容改造的遗留问题

1. 梳理lwd_message中现存字段，列出对应字段作用。划分当前版本的固定字段+可变字段（修正：reasoning_parser_kwargs应放到固定字段里面）
2. 提取extra字段后，按照当前通信请求是否需要该字段来解析（设计类似列表[1 1 1 0 0 0 1 1 1 1]，1解析0不解析），而不是单独按版本选给每个版本维护对应的字段
3. 验证：以dsv4为例，让一些字段不解析，边为老版本，云为新版本，看是否能够正常跨版本通信。

## 1. 改造基线

| 用途 | 提交和分支 |
| --- | --- |
| vLLM 实现基线 | [`7182eb8d`](https://github.com/vllm-data-comm/vllm/commit/7182eb8d866253058f175102803a5e833db7af14)，包含 [vLLM #117](https://github.com/vllm-data-comm/vllm/pull/117) |
| 两侧 vllm-ascend | [`7fa0b7b`](https://github.com/vllm-data-comm/vllm-ascend/commit/7fa0b7b336be62d5a603df1310fc495ac335e0ae)，包含 [vllm-ascend #74](https://github.com/vllm-data-comm/vllm-ascend/pull/74) |

本分支从 `7182eb8d` 拉出。本轮把业务消息拆成固定字段和 `extra`，两边都按字段名读写 `extra`。 [主干消息定义](https://github.com/vllm-data-comm/vllm/blob/7182eb8d866253058f175102803a5e833db7af14/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L21-L45)

**兼容验证以首个使用字典 `extra` 并按字段名解码的边端为旧边端。** 这一版遇到未知字段就记日志、跳过。新云沿用同样的握手格式、固定字段和 `extra` 的读写规则，在此基础上增删可变字段，再和旧边端联调。此前的 v5、v6 试验见第 4 节。 [历史 v5 封装和握手改造](https://github.com/Chloe-orz/vllm-maintomain/commit/1784677033c3c68f3f99a4d98fff3b0171cad13c) · [历史测试版的 extra 校验](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L465-L488)

## 2. 字段清单与 `extra` 收发设计

### 2.1 按消息类逐字段说明

本表覆盖 10 种业务消息和批内的 `LwdRangeItem`，一共 **81 行**。其中有 **67 个固定字段、11 个 `extra` 容器、3 个放进 `extra` 的可变字段**。`LwdRequestNotify` 有 22 个固定字段，包含 `reasoning_parser_kwargs`。

- **固定**字段直接放在消息或 `item` 上。字段值可以随请求变化，字段名、类型和含义由协议约定。
- **容器**是消息自己的 `extra` 或 `item.extra`。包里这两处都是字典，没有可变字段就放 `{}`。创建消息或 `item` 时，内存里的默认值是 `None`。
- **可变**字段放在对应的 `extra` 字典里。这三个字段在表里每个只列一次。当前云 → 边的 `extra` 都是 `{}`。

`msgspec` 编码顶层消息时会写入 `type`，接收端据此选择消息类。`LwdRangeNotify.items` 的元素类型是 `LwdRangeItem`。表中“必填”表示创建消息时需要给值。 [改造前的消息定义](../../vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L27-L345) · [改造前按版本编码和校验](../../vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L374-L467)

| 消息 / 方向 | 字段 | 类型 / 默认值 | 分类 | 实际作用 |
| --- | --- | --- | --- | --- |
| `LwdRequestNotify` · 边 → 云 | `request_id` | `str`，必填 | 固定 | 要登记的请求 ID。云端用它查这个请求的输入、缓存和回包去向。 |
| `LwdRequestNotify` · 边 → 云 | `num_prompt_tokens` | `int`，必填 | 固定 | 整条输入的 token 数。云端按这个长度建占位，收到输入分段后据此判断还差多少。 |
| `LwdRequestNotify` · 边 → 云 | `max_tokens` | `int`，`16` | 固定 | 这条输出最多生成多少个 token。达到上限后，云端结束生成。 |
| `LwdRequestNotify` · 边 → 云 | `block_hashes` | `list[bytes]`，`[]` | 固定 | 把输入的完整缓存块逐块算成哈希。云端核对块数后，可用这串哈希查哪些开头内容已有缓存。 |
| `LwdRequestNotify` · 边 → 云 | `prefix_nonce` | `int`，`0` | 固定 | 这次请求登记的轮次号。云端记在请求上，缓存准备、补发和回结果时带回对应轮次。 |
| `LwdRequestNotify` · 边 → 云 | `skip_reading_prefix_cache` | `bool`，`False` | 固定 | 设为 `True` 时，云端跳过为这次请求查已有前缀缓存，按未命中处理。 |
| `LwdRequestNotify` · 边 → 云 | `temperature` | `float`，`1.0` | 固定 | 控制云端选下一个 token 有多随机。值越低越倾向选概率高的 token，`0` 表示直接选概率最高的。 |
| `LwdRequestNotify` · 边 → 云 | `top_p` | `float`，`1.0` | 固定 | 把候选按概率从高到低排，累计概率达到这个值就停止纳入候选。`1.0` 表示不做这层筛选。 |
| `LwdRequestNotify` · 边 → 云 | `top_k` | `int`，`0` | 固定 | 只从概率最高的前几个 token 里选。`0` 表示不限制候选数量。 |
| `LwdRequestNotify` · 边 → 云 | `min_p` | `float`，`0.0` | 固定 | 候选概率低于最高概率乘上这个值时，云端把它筛掉。`0.0` 表示不做这层筛选。 |
| `LwdRequestNotify` · 边 → 云 | `seed` | `int` 或 `None`，`None` | 固定 | 为这条请求的随机采样指定种子。`None` 表示请求没有指定种子。 |
| `LwdRequestNotify` · 边 → 云 | `repetition_penalty` | `float`，`1.0` | 固定 | 云端用边端传的值设置重复惩罚。采样规则里，大于 `1.0` 会降低选中重复 token 的概率。 |
| `LwdRequestNotify` · 边 → 云 | `presence_penalty` | `float`，`0.0` | 固定 | 云端看 token 在已生成内容里有没有出现过。正值会给出现过的 token 扣分，出现次数不改变这次扣分。 |
| `LwdRequestNotify` · 边 → 云 | `frequency_penalty` | `float`，`0.0` | 固定 | 云端按 token 在已生成内容里出现的次数调整分数。设为正值时，出现越多，扣分越多。 |
| `LwdRequestNotify` · 边 → 云 | `ignore_eos` | `bool`，`False` | 固定 | 设为 `True` 时，生成模型的结束标记 EOS 后仍可继续，直到碰到其他停止条件。 |
| `LwdRequestNotify` · 边 → 云 | `stop_token_ids` | `list[int]`，`[]` | 固定 | 请求指定的停止 token 列表。满足最少生成长度后，云端生成其中任意一个就结束。 |
| `LwdRequestNotify` · 边 → 云 | `min_tokens` | `int`，`0` | 固定 | 至少生成多少个 token。达到这个数之前，云端过滤 EOS 和请求指定的停止 token。 |
| `LwdRequestNotify` · 边 → 云 | `eos_token_id` | `int` 或 `None`，`None` | 固定 | 边端从 tokenizer 得到的模型结束标记 ID。云端建采样参数时用它认出 EOS。`None` 表示没有传这个 ID。 |
| `LwdRequestNotify` · 边 → 云 | `prefix_hit_tokens` | `int`，`0` | 固定 | 边端发登记消息时记录的已计算 token 数。网关探查命中时，它表示边端准备从哪里开始发输入。当前云端根据缓存预留结果和实际到达的输入安排计算，代码里未见直接读取该字段。 |
| `LwdRequestNotify` · 边 → 云 | `structured_outputs` | `str`，`""` | 固定 | 把输出约束和边端选定的处理后端装成 JSON。云端编译规则，每步只允许选符合规则的 token。空串表示普通请求。 |
| `LwdRequestNotify` · 边 → 云 | `reasoning_ended` | `bool` 或 `None`，`None` | 固定 | 边端判断请求是不是已经结束思考。云端用这个初始状态判断什么时候开始按输出规则限制 token。`None` 表示边端未给初始判断。 |
| `LwdRequestNotify` · 边 → 云 | `reasoning_parser_kwargs` | `str`，`""` | 固定 | 边端把推理解析器参数写成 JSON，云端用同一组参数判断思考段在哪里结束。例如请求可以传入开关控制是否思考。 |
| `LwdRequestNotify` · 边 → 云 | `extra` | 字典，内存默认 `None` | 容器 | 装整条请求的可变字段，例如图片占位和 M-RoPE 三轴位置。云端解开后把这些数据挂到请求上。 |
| `LwdRequestNotify.extra` · 边 → 云 | `image_placeholder_spans` | `list[int]`，`[]` | 可变 | 每三个数是一段图片占位的起点、长度和 token ID。例如 `[12, 4, 32000]` 表示从下标 `12` 起的 4 个位置用同一个占位 ID。DSV4.1 云端据此给图片 token 路由并识别 Engram 的图片区域。 |
| `LwdRequestNotify.extra` · 边 → 云 | `mrope_positions` | `bytes`，`b""` | 可变 | 整条输入的三轴位置，每个 token 对应三个 64 位整数。边端为要用 M-RoPE 的多模态请求算一次，云端模型按这些位置处理输入。 |
| `LwdRangeNotify` · 边 → 云 | `seqno` | `int`，必填 | 固定 | 这条连接上的输入批次编号。云端用它把通知和随后到的 UP 数据配对，也会忽略已处理过的旧编号。 |
| `LwdRangeNotify` · 边 → 云 | `items` | `list[LwdRangeItem]`，`[]` | 固定 | 列出这一批的所有 `item`，每个 `item` 对应一段输入。云端按列表里的顺序把 UP 数据分给各请求。 |
| `LwdRangeNotify` · 边 → 云 | `extra` | 字典，内存默认 `None` | 容器 | 整条 `LwdRangeNotify` 自己的 `extra`，和 `items` 同一层。本轮发 `{}`。 |
| `LwdRangeItem` · 边 → 云 | `request_id` | `str`，必填 | 固定 | 本段输入属于哪个请求。云端用它找到对应请求。 |
| `LwdRangeItem` · 边 → 云 | `offset` | `int`，必填 | 固定 | 本段在整条输入里的起点。云端据此放置收到的数据，例如从下标 `128` 开始。 |
| `LwdRangeItem` · 边 → 云 | `num_tokens` | `int`，必填 | 固定 | 本段有多少个 token。云端用每段的长度拆分整批 UP 数据。 |
| `LwdRangeItem` · 边 → 云 | `is_refill` | `bool`，`False` | 固定 | 为 `True` 时，这段是应云端要求补发的。云端把标记交给接收侧，区分补发和普通输入。 |
| `LwdRangeItem` · 边 → 云 | `prefix_nonce` | `int`，`0` | 固定 | 本段所属请求的轮次号。云端接收侧用它把补发数据对到当时的请求轮次。 |
| `LwdRangeItem` · 边 → 云 | `extra` | 字典，内存默认 `None` | 容器 | 装这个 `item` 的可变字段。云端将收到且认识的字段解成 `LwdExtra`，放回 `item.extra`。解完没有字段时用 `None`。 |
| `LwdRangeItem.extra` · 边 → 云 | `has_mrope` | `bool`，`False` | 可变 | 标记这个 `item` 所属请求有没有 M-RoPE 位置。云端收到这个字段就保留在 `item.extra` 里。推理用的三轴位置随请求登记传来。 |
| `LwdAbortNotify` · 边 → 云 | `request_id` | `str`，必填 | 固定 | 云端要取消的请求 ID。云端取消对应请求，并释放它的缓存预留。 |
| `LwdAbortNotify` · 边 → 云 | `prefix_nonce` | `int`，`0` | 固定 | 带上取消时的请求轮次。云端过滤已处理过或未知轮次的取消，并记住取消先于登记到达的轮次。`0` 是旧消息的默认值。 |
| `LwdAbortNotify` · 边 → 云 | `extra` | 字典，内存默认 `None` | 容器 | 取消消息本轮没有可变字段，`extra` 发 `{}`。 |
| `LwdC2eNotify` · 云 → 边 | `hidden_num_elements` | `int`，必填 | 固定 | 这一批 DOWN 隐状态有多少个元素。边端据此准备接收。`0` 表示这批不带 DOWN 隐状态，例如只通知结束或开启诊断直通。 |
| `LwdC2eNotify` · 云 → 边 | `top_id_ths` | `list[list[int]]`，必填 | 固定 | 云端选中的 token 在候选里的排名，按请求分组。边端结合 DOWN 隐状态和这些排名找回真正的 token ID。 |
| `LwdC2eNotify` · 云 → 边 | `num_accepted_tokens` | `list[int]`，必填 | 固定 | 列出这一步每条请求实际接收了几个新 token。普通回包里，边端据此切分结果并判断要交付多少 token。 |
| `LwdC2eNotify` · 云 → 边 | `req_ids` | `list[str]`，必填 | 固定 | 这一批回给哪些请求，按结果的顺序排列。边端据此把 token、结束原因和轮次对到各请求。 |
| `LwdC2eNotify` · 云 → 边 | `finish_reasons` | `list[int]`，`[]` | 固定 | 按请求排列的结束原因。`-1` 表示还在生成，其他值是结束原因编号，例如达到长度上限或报错。 |
| `LwdC2eNotify` · 云 → 边 | `down_seqno` | `int`，`-1` | 固定 | 这一批 DOWN 隐状态的编号。边端用它把结果通知和隐状态配对。诊断直通省掉 DOWN 隐状态时会填 `-1`。 |
| `LwdC2eNotify` · 云 → 边 | `token_ids` | `list[list[int]]`，`[]` | 固定 | 诊断直通时直接带云端已选好的 token ID，边端可直接交付。普通回包通过排名找回 token，字段为空。 |
| `LwdC2eNotify` · 云 → 边 | `prefix_nonces` | `list[int]`，`[]` | 固定 | 与 `req_ids` 一一对应的请求轮次号。有这份列表时，边端跳过属于旧轮次的结果。 |
| `LwdC2eNotify` · 云 → 边 | `extra` | 字典，内存默认 `None` | 容器 | 结果通知本轮没有可变字段，`extra` 发 `{}`。 |
| `LwdCloudParamsNotify` · 云 → 边 | `max_num_batched_tokens` | `int`，必填 | 固定 | 云端每步允许调度的 token 总数。边端收到配置时核对双方的值。 |
| `LwdCloudParamsNotify` · 云 → 边 | `max_num_seqs` | `int`，必填 | 固定 | 云端每步最多一起调度多少条请求。边端收到配置时核对双方的值。 |
| `LwdCloudParamsNotify` · 云 → 边 | `num_speculative_tokens` | `int`，必填 | 固定 | 云端公布每步最多可预猜几个 token，`0` 表示未配置推测解码。边端收到后记录到配置快照，自己的调度预算取本地配置。 |
| `LwdCloudParamsNotify` · 云 → 边 | `dp_coordinator_addr` | `str`，`""` | 固定 | 云端 DP 协调器地址。有地址时边端创建客户端，需要时通知它启动第一轮协同调度。空串表示没有可用地址。 |
| `LwdCloudParamsNotify` · 云 → 边 | `prefix_caching` | `bool`，`False` | 固定 | 云端是否开启前缀缓存。边端启动时核对双方开关，避免一边等缓存准备通知、另一边不开缓存。 |
| `LwdCloudParamsNotify` · 云 → 边 | `hash_block_size` | `int`，`0` | 固定 | 云端用多少个 token 算一个缓存块的哈希。原生前缀缓存开启时，边端用这个粒度重建哈希计算并校验命中长度。 |
| `LwdCloudParamsNotify` · 云 → 边 | `prefix_alignment_tokens` | `int`，`0` | 固定 | 云端要求的输入分段对齐粒度。强制对齐开启且数值大于零时，边端按这个值选段长。 |
| `LwdCloudParamsNotify` · 云 → 边 | `prefix_alignment_required` | `bool`，`False` | 固定 | 是否要求边端按云端给的粒度切输入。开启时，且粒度大于零，边端选段长会用 `prefix_alignment_tokens`。 |
| `LwdCloudParamsNotify` · 云 → 边 | `prefix_use_eagle` | `bool`，`False` | 固定 | 云端报告调度器的 `use_eagle()` 判断结果，包含 MTP 等方式。边端记录这个值，并核对各云 DP 的缓存能力是否一致。 |
| `LwdCloudParamsNotify` · 云 → 边 | `prefix_hash_block_size` | `int`，`0` | 固定 | 给网关前缀探查用的哈希粒度。边端按云实例和 DP 保存这个值，向这朵云探查时用它算输入哈希。 |
| `LwdCloudParamsNotify` · 云 → 边 | `extra` | 字典，内存默认 `None` | 容器 | 云端配置通知本轮没有可变字段，`extra` 发 `{}`。 |
| `LwdPrefixReadyNotify` · 云 → 边 | `request_id` | `str`，必填 | 固定 | 拿到缓存准备结果的请求 ID。边端用它找到正在等待这份结果的请求。 |
| `LwdPrefixReadyNotify` · 云 → 边 | `hit_tokens` | `int`，必填 | 固定 | 云端为本次请求确认可复用的开头 token 数。消息未指定重发起点时，边端从这个位置开始发后续输入。 |
| `LwdPrefixReadyNotify` · 云 → 边 | `nonce` | `int`，必填 | 固定 | 这份缓存准备结果对应的请求轮次。和本地等待中的 `prefix_nonce` 对上时，边端才继续处理。 |
| `LwdPrefixReadyNotify` · 云 → 边 | `error` | `str`，`""` | 固定 | 缓存准备失败的原因。非空时边端结束等待并取消请求，空串时继续应用命中结果。 |
| `LwdPrefixReadyNotify` · 云 → 边 | `replay_start` | `int`，`-1` | 固定 | 云端要求边端从输入的哪个位置开始发。这个值在命中范围里面时，边端会把其后的已命中输入一起发回来。`-1` 表示从 `hit_tokens` 开始发。 |
| `LwdPrefixReadyNotify` · 云 → 边 | `extra` | 字典，内存默认 `None` | 容器 | 缓存准备通知本轮没有可变字段，`extra` 发 `{}`。 |
| `LwdRefillNotify` · 云 → 边 | `request_id` | `str`，必填 | 固定 | 要补发输入的请求 ID。边端找到原输入后，按要求重新算对应的一段 embedding 并发送。 |
| `LwdRefillNotify` · 云 → 边 | `start_row` | `int`，必填 | 固定 | 补发从哪个输入下标开始，包含该下标。 |
| `LwdRefillNotify` · 云 → 边 | `end_row` | `int`，必填 | 固定 | 补发到哪个输入下标之前。比如从 `8` 到 `12`，就补发下标 `8` 至 `11`。 |
| `LwdRefillNotify` · 云 → 边 | `prefix_nonce` | `int`，`0` | 固定 | 这次补发对应的请求轮次。边端核对当前请求，轮次不符就丢弃通知。 |
| `LwdRefillNotify` · 云 → 边 | `extra` | 字典，内存默认 `None` | 容器 | 补发通知本轮没有可变字段，`extra` 发 `{}`。 |
| `LwdGenChainNotify` · 边 → 云 | `request_id` | `str`，必填 | 固定 | 约定表示待更新哈希链的请求 ID。当前可解码，云端业务分发会丢弃这条消息。 |
| `LwdGenChainNotify` · 边 → 云 | `block_hashes` | `list[bytes]`，`[]` | 固定 | 约定携带截至当时的整串块哈希，覆盖输入和已生成 token。当前云端业务分发不应用这份哈希链。 |
| `LwdGenChainNotify` · 边 → 云 | `block_size` | `int`，`0` | 固定 | 约定表示这串哈希中每块有多少个 token。当前云端业务分发不读取这个块大小。 |
| `LwdGenChainNotify` · 边 → 云 | `extra` | 字典，内存默认 `None` | 容器 | 哈希链通知本轮没有可变字段，`extra` 发 `{}`。 |
| `LwdFinishNotify` · 边 → 云 | `request_id` | `str`，必填 | 固定 | 约定表示已结束的请求 ID。当前可解码，云端业务分发会丢弃这条消息。实际结束状态随 `LwdC2eNotify.finish_reasons` 回传。 |
| `LwdFinishNotify` · 边 → 云 | `prompt_tokens` | `int`，必填 | 固定 | 约定表示结束时的输入 token 数。当前对外返回的用量由 API 路径整理。 |
| `LwdFinishNotify` · 边 → 云 | `completion_tokens` | `int`，必填 | 固定 | 约定表示结束时生成的 token 数。当前对外返回的用量由 API 路径整理。 |
| `LwdFinishNotify` · 边 → 云 | `full_block_hashes` | `list[bytes]`，`[]` | 固定 | 约定携带结束时的最终块哈希链，覆盖输入和生成结果中的完整块。当前云端业务分发不应用这份链。 |
| `LwdFinishNotify` · 边 → 云 | `publish_cache` | `bool`，`True` | 固定 | 约定表示请求结束后是否把缓存交给后续请求复用。当前云端业务分发不读取这个开关。 |
| `LwdFinishNotify` · 边 → 云 | `extra` | 字典，内存默认 `None` | 容器 | 请求结束通知本轮没有可变字段，`extra` 发 `{}`。 |
| `LwdCloudHeartbeat` · 云 → 边 | `boot_id` | `str`，必填 | 固定 | 云端进程每次启动时生成的编号。边端收到心跳会刷新连接活跃时间，发现编号变了就判断云端进程重启过。 |
| `LwdCloudHeartbeat` · 云 → 边 | `extra` | 字典，内存默认 `None` | 容器 | 心跳本轮没有可变字段，`extra` 发 `{}`。 |

#### 按消息类对照源码

- 请求登记和采样。 [边端填写请求](../../vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_engine.py#L975-L1031) · [云端恢复请求和采样参数](../../vllm/v1/lwd_control/control_cloud_scheduler/lwd_cloud_engine.py#L948-L1030) · [采样参数的含义](../../vllm/sampling_params.py#L296-L341) · [云端判断思考状态](../../vllm/v1/structured_output/__init__.py#L293-L321) · [整条请求的模型字段](../../vllm/v1/lwd_control/lwd_model/lwd_model_family.py#L86-L199)
- 输入分段、补发和取消。 [边端给输入段编号](../../vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_scheduler.py#L866-L904) · [云端按批次准备接收](../../vllm/v1/lwd_control/control_cloud_scheduler/lwd_cloud_engine.py#L826-L878) · [边端核对轮次和补发范围](../../vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_scheduler.py#L907-L1020) · [云端处理取消](../../vllm/v1/lwd_control/control_cloud_scheduler/lwd_cloud_engine.py#L911-L942)
- 云端配置和缓存准备。 [云端填写配置](../../vllm/v1/lwd_control/control_cloud_scheduler/lwd_cloud_engine.py#L285-L300) · [边端核对缓存能力](../../vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_engine.py#L403-L430) · [边端接收云端配置](../../vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_engine.py#L512-L549) · [推测解码方式分类](../../vllm/config/speculative.py#L2049-L2053) · [边端处理缓存准备结果](../../vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_prefix_control.py#L111-L147)
- 推理结果和心跳。 [云端生成回包](../../vllm/v1/lwd_control/control_cloud_scheduler/lwd_cloud_scheduler.py#L487-L575) · [边端按轮次交付结果](../../vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_scheduler.py#L583-L614) · [边端准备接收 DOWN 数据](../../vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_scheduler.py#L1212-L1236) · [边端记录心跳与启动编号](../../vllm/v1/lwd_control/control_edge_scheduler/lwd_heartbeat.py#L103-L147)
- `LwdGenChainNotify` 和 `LwdFinishNotify` 目前可解码，云端业务分发会丢弃这两种消息。 [云端业务分发](../../vllm/v1/lwd_control/control_cloud_scheduler/lwd_cloud_engine.py#L579-L594)

此前的 GitHub 源码对照如下。

- [消息类型定义](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L303-L317) · [请求定义](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L62-L102) · [边端填写扩展](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_engine.py#L983-L1029) · [输入批次定义](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L50-L59)
- [主干组包](https://github.com/vllm-data-comm/vllm/blob/7182eb8d866253058f175102803a5e833db7af14/vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_scheduler.py#L1034-L1053) · [输入段定义](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L32-L47) · [改造后组包](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_scheduler.py#L1035-L1058) · [取消通知定义](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L187-L193)
- [结果通知定义](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L263-L285) · [云端配置定义](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L216-L237) · [云端取值](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/control_cloud_scheduler/lwd_cloud_engine.py#L285-L301) · [MTP 分类](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/config/speculative.py#L2049-L2053)
- [缓存准备通知定义](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L240-L249) · [边端应用起点](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_prefix_control.py#L129-L144) · [补发通知定义](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L252-L260) · [哈希链通知定义](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L196-L202)
- [云端分发](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/control_cloud_scheduler/lwd_cloud_engine.py#L573-L587) · [结束通知定义](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L205-L213) · [API 用量](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/entrypoints/openai/chat_completion/serving.py#L853-L879) · [心跳定义](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L288-L300)
- [请求字段补充](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L71-L102)

旧盘点中列过 `prefix_probe_succeeded`，本轮代码基线已移除。 [移除字段的主干提交](https://github.com/vllm-data-comm/vllm/commit/87186194)

### 2.2 统一 `extra` 的写法和读法

`extra` 有两处。

- **消息自己的 `extra`** 和消息的固定字段在同一层。例如 `LwdRequestNotify.extra` 和 `request_id` 同层，`LwdRangeNotify.extra` 和 `seqno`、`items` 同层。
- **`item.extra`** 在下一层。`LwdRangeNotify.items` 里每个 `item` 都是一个 `LwdRangeItem`，它的 `extra` 和它自己的 `request_id`、`offset` 同层。

**每条消息、每个 `item` 都要带 `extra` 字典。内容为空就放 `{}`，整包一起编码。** 收包时先读出固定字段和 `extra` 的字段名，值暂存在 `msgspec.Raw` 里。认识的字段按定义解码，未知字段打 ERROR 后跳过，没发的字段保持默认值。

下面直接对照主干 `7182eb8d` 和评审后的改造方案。 [主干消息定义](https://github.com/vllm-data-comm/vllm/blob/7182eb8d866253058f175102803a5e833db7af14/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L30-L115) · [主干消息方向](https://github.com/vllm-data-comm/vllm/blob/7182eb8d866253058f175102803a5e833db7af14/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L308-L325)

#### 主干与改造后的类对照

```text
主干 7182eb8d · 11 个类                  │  改造后 · 12 个类
lwd_messages.py                          │  lwd_messages.py
└─ LwdMessage                            │  ├─ LwdMessage
   ├─ LwdEdgeToCloudMessage              │  │  ├─ LwdEdgeToCloudMessage
   │  ├─ LwdRequestNotify                │  │  │  ├─ LwdRequestNotify  + extra
   │  ├─ LwdRangeNotify                  │  │  │  ├─ LwdRangeNotify  + extra
   │  │  └─ items: list[LwdRangeItem]    │  │  │  │  └─ items: list[LwdRangeItem]
   │  │     └─ LwdRangeItem              │  │  │  │     └─ LwdRangeItem  + extra
   │  ├─ LwdAbortNotify                  │  │  │  ├─ LwdAbortNotify  + extra
   │  ├─ LwdGenChainNotify               │  │  │  ├─ LwdGenChainNotify  + extra
   │  └─ LwdFinishNotify                 │  │  │  └─ LwdFinishNotify  + extra
   └─ LwdCloudToEdgeMessage              │  │  └─ LwdCloudToEdgeMessage
      ├─ LwdCloudParamsNotify            │  │     ├─ LwdCloudParamsNotify  + extra
      ├─ LwdCloudHeartbeat               │  │     ├─ LwdCloudHeartbeat  + extra
      ├─ LwdC2eNotify                    │  │     ├─ LwdC2eNotify  + extra
      ├─ LwdPrefixReadyNotify            │  │     ├─ LwdPrefixReadyNotify  + extra
      └─ LwdRefillNotify                 │  │     └─ LwdRefillNotify  + extra
                                         │  └─ LwdExtra  统一定义 extra 的字段、类型和默认值
```

10 个顶层消息类和 `LwdRangeNotify.items` 里的 `LwdRangeItem` 都保留。图里的 `LwdMessage` 和两个方向是类型别名。`LwdExtra` 是代码里填值和取值用的类。

- 边端登记请求时，`LwdEdgeEngineCore` 用 `LwdExtra` 填整条请求的 `image_placeholder_spans` 和 `mrope_positions`。`reasoning_parser_kwargs` 放在请求的固定字段里。 [边端登记请求](../../vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_engine.py#L975-L1031)
- 组输入批次时，`LwdEdgeScheduler` 逐个填 `item.extra`。目前 `item.extra` 只带 `has_mrope`。 [边端建 item](../../vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_scheduler.py#L1035-L1058)

#### 主干与改造后的函数对照

| 位置 | 主干 `7182eb8d` | 改造后 |
| --- | --- | --- |
| `lwd_encode_message()` | 接收 `message`，直接编码整包。 | 接收 `message` 和可选的 `extra`。按字段名填好消息和各个 `item` 的 `extra` 字典，再把整包编码一次。 |
| `lwd_decode_edge_to_cloud()` | 云端直接解消息，返回消息对象。 | 云端一次读出固定字段和 `extra` 的字段名，再解认识的值，返回 `(message, extra)`。第二项是消息自己的 `extra` 解出的值。`LwdRangeNotify.items` 里每个 `item` 解出的字段留在自己的 `item.extra`。 |
| `lwd_decode_cloud_to_edge()` | 边端直接解消息，返回消息对象。 | 边端一次读出固定字段和 `extra` 的字段名，再解认识的值，返回 `(message, extra)`。云端发来空字典 `{}` 时，函数返回 `(message, LwdExtra())`。 |
| `lwd_encode_structured_outputs()`、`lwd_decode_structured_outputs()` | 把输出约束写成 JSON，或从 JSON 读回来。 | 继续读写固定字段 `structured_outputs`。 |
| `lwd_encode_reasoning_parser_kwargs()`、`lwd_decode_reasoning_parser_kwargs()` | 把推理解析器参数写成 JSON，或从 JSON 读回来。 | 继续读写固定字段 `reasoning_parser_kwargs`。 |

边云各走原来的解码入口。收发时按字段名处理 `extra`。

#### 发包和收包的调用顺序

```text
主干 7182eb8d                           │  改造后
发包                                    │  发包
_lwd_send(peer, message)                │  _lwd_send(peer, message, extra=...)
  ↓                                     │    ↓
lwd_encode_message(message)             │  lwd_encode_message(message, extra=...)
  ↓ 直接编码整包                        │    ↓ 填 extra 字典，整包编码一次
_lwd_sender.send(peer, payload)         │  _lwd_sender.send(peer, payload)

收包                                    │  收包
_lwd_on_payload(peer, payload)          │  _lwd_on_payload(peer, payload)
  ↓                                     │    ↓
_lwd_decode(payload)                    │  _lwd_decode(payload)
  ├─ 云端 lwd_decode_edge_to_cloud()    │    ├─ 云端 lwd_decode_edge_to_cloud()
  └─ 边端 lwd_decode_cloud_to_edge()    │    └─ 边端 lwd_decode_cloud_to_edge()
  ↓ 直接读消息字段                      │    ↓ 一起读固定字段和 extra 字段名，再解认识的值
_lwd_dispatch_message(peer, msg)        │  _lwd_dispatch_message(peer, msg, extra)
```

云端通知在队列满时通过 `_lwd_send_until_queued()` 重试，改造后由它把 `extra` 传给 `_lwd_send()`。心跳直接走 `_lwd_send()`。 [主干云端重试入口](https://github.com/vllm-data-comm/vllm/blob/7182eb8d866253058f175102803a5e833db7af14/vllm/v1/lwd_control/control_cloud_scheduler/lwd_cloud_engine.py#L358-L385) · [主干发包入口](https://github.com/vllm-data-comm/vllm/blob/7182eb8d866253058f175102803a5e833db7af14/vllm/v1/lwd_control/control_scheduler/lwd_base_engine.py#L306-L309) · [主干收包入口](https://github.com/vllm-data-comm/vllm/blob/7182eb8d866253058f175102803a5e833db7af14/vllm/v1/lwd_control/control_scheduler/lwd_base_engine.py#L570-L582)

#### 收到一个 `extra` 后怎么读

顶层的 `type` 决定用哪个消息类读固定字段。`LwdRangeNotify.items` 里的每一项按 `LwdRangeItem` 读。以当前字段为例，`LwdRequestNotify.extra` 认识图片占位和 M-RoPE 位置，`LwdRangeItem.extra` 认识 `has_mrope`。

整包解码时，`msgspec` 直接读出固定字段和 `extra` 字典。字典里是字段名和 `msgspec.Raw`，`Raw` 引用的是这个值在原始包里的那段数据。下面按名字查，只解认识的值。

```python
fields = part.extra
values = {}

for name, raw_value in fields.items():
    decoder = known_fields.get(name)  # 当前消息或 item 认识的字段及其解码器
    if decoder is None:
        lwd_logger.error(
            "[comm] %s.extra: unknown field %r; skipped", type(part).__name__, name
        )
        continue
    values[name] = decoder.decode(raw_value)
```

`extra` 必须是字典，空字典 `{}` 也有效。缺少 `extra`、类型不是字典，或认识的字段值类型不对，都走原来的解码报错路径。

消息自己的 `extra` 解成 `LwdExtra`，作为第二个返回值，随后把 `message.extra` 设回 `None`。每个 `item` 解出的 `LwdExtra` 直接放回自己的 `item.extra`，没有解出任何字段就用 `None`。这样后续处理拿到的是解出的值，原始包里的 `Raw` 随字典一起释放。

整批消息照常交给 `_lwd_dispatch_message()`。处理函数和主干一样，从消息和 `item` 里取下一步需要的字段。收到 `has_mrope` 就把它留在 `item.extra` 里，当前准备接收数据的函数只取批次编号、请求 ID、起点、长度、轮次和补发标记。以后用到 `item.extra` 里的值，直接从已解好的对象取。 [主干处理输入批次](https://github.com/vllm-data-comm/vllm/blob/7182eb8d866253058f175102803a5e833db7af14/vllm/v1/lwd_control/control_cloud_scheduler/lwd_cloud_engine.py#L817-L869)

后续新增字段时，在 `LwdExtra` 定义字段名、类型和默认值，写清楚它属于哪种消息自己的 `extra`，或者属于 `item.extra`。发送方在对应的 `extra` 填值，接收方从同一处取。删字段或改名时，按 2.3 处理。

### 2.3 按收到的 `extra` 字段解码

两个方向的业务消息都带 `extra` 字典，目前只有边发云的消息会往里面填字段。两边收包时一起读出固定字段和 `extra` 的字段名。认识的按定义解值，未知的打 ERROR、跳过字段值。

#### 边发云怎么处理

场景一、二讲的是边发云的 `LwdEdgeToCloudMessage`，包括消息自己的 `extra` 和 `LwdRangeNotify.items` 里的 `item.extra`。边端填字段，云端读字段。

- 边端登记请求时，`LwdRequestNotify.extra` 可以带 `image_placeholder_spans` 和 `mrope_positions`。发输入批次时，每个 `LwdRangeItem.extra` 可以带 `has_mrope`。
- 云端用 `lwd_decode_edge_to_cloud()` 收包。对于 `LwdRangeNotify`，整包解码直接读出消息自己的 `LwdRangeNotify.extra` 和每个 `item.extra` 的字段名，再分别解其中认识的值。

[边发云的消息类型](../../vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L303-L309) · [改造前的云端解码](../../vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L429-L449)

#### 云回边怎么处理

场景三讲的是 `LwdCloudToEdgeMessage` 这一组消息的 `extra`。云端的配置、前缀缓存准备、补发、推理结果和心跳这五种消息都带 `extra`。**这五种消息的 `extra` 目前都是 `{}`，给以后新增字段留位置。** 边端走 `lwd_decode_cloud_to_edge()`，一起读出固定字段和 `extra` 的字段名，再解认识的值。 [云回边的消息类型](../../vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L310-L316) · [改造前的边端解码](../../vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L452-L467)

#### 场景一 · 边发云的 `extra`，云端删了字段，边端仍在发

云端下掉某个功能，或者下掉 Qwen3.6 这样的模型时，可能会从边发云的消息中删掉对应的 `extra` 字段。边端继续发这个字段时，云端按下面的步骤处理。

1. 云端先读 `request_id`、`offset`、`num_tokens` 等固定字段。
2. 云端扫 `extra` 里的字段名，按定义解码它认识的字段。
3. 扫到云端已经删掉的字段时，打一条 ERROR，写清消息类型和字段名。跳过这个字段的值，继续读后面的字段。

请求能正常处理就照常回包，错误日志留在云端。

比如删掉 `LwdRangeItem.extra` 里的 `has_mrope` 时，日志如下。

```text
ERROR [LWD][comm] LwdRangeItem.extra: unknown field 'has_mrope'; skipped
```

字段改名也按场景一处理。边端仍发旧名字时，云端对旧名字打 ERROR，跳过它的值。新名字按没收到处理。等实际有版本要改名时，再决定怎么兼容旧名字。

#### 场景二 · 边发云的 `extra`，云端认识了新字段，边端没发

云端新增了某个功能或模型，并在对应的边发云消息中识别新的 `extra` 字段。这条请求用不上该功能或模型，边端也就不发这个字段。

1. 边端照常发固定字段和这条请求已有的 `extra` 字段。没有任何 `extra` 字段时，就在包里放 `{}`。
2. 云端读完固定字段，只解包里实际带来、且它认识的 `extra` 字段。
3. 包里没有新增字段，云端就继续处理请求。这种缺省情况不报错。

比如云端软件新增了 Qwen4 支持，这条请求仍按 DSV4 运行。边端没发 Qwen4 的专用字段，云端照常读包里带来的字段。

#### 场景三 · 云回边的 `extra`，云端加字段或删字段

**新增字段**。在共用的 `LwdExtra` 里定义字段名、类型和默认值，写明它属于哪种云回边消息。云端组这条回包时填值，通过 `_lwd_send()` 发出。走 `_lwd_send_until_queued()` 的通知把 `extra` 一起传下去。

边端认识这个字段就读它，处理回包时取用。遇到不认识的字段就打 ERROR 日志，记下消息类型和字段名，跳过该字段的值，继续读取回包。

**删除字段**。如果仍受支持的边端少了这个字段也能处理回包，云端就可以删。如果还有边端必须用它，云端就在这类回包的组包代码里继续填，保留原来的字段名、类型和含义。等依赖它的边端退出支持范围，再从回包里删掉。哪个字段必须发，等对应字段加入时再写进这类回包的规则。

## 3. 边云怎么握手、发包和收包

握手从 `LwdLinkHello` 移除 `message_version`，去掉对应的校验和会话记录。链路版本 `LWD_LINK_PROTOCOL_VERSION` 仍是 `1`，沿用已有校验。业务消息按第 2 节的规则读写 `extra`。 [主干握手校验](https://github.com/vllm-data-comm/vllm/blob/7182eb8d866253058f175102803a5e833db7af14/vllm/v1/lwd_control/lwd_comm/lwd_handshake.py#L183-L192) · [改造前的链路版本和 Hello 字段](https://github.com/Chloe-orz/vllm-maintomain/blob/7521a7b5c712bc50142ab0033397e09e4b5a72ae/vllm/v1/lwd_control/lwd_comm/lwd_link_protocol.py#L31-L73)

下图从边端注册开始，画到双方收发业务消息。

```mermaid
sequenceDiagram
    participant E as 用户边端
    participant C as 运营商云端

    Note over E,C: 1 握手注册
    E->>C: LwdLinkHello，link_version = 1
    C->>C: _mismatch_reason()<br/>校验链路版本、拓扑、身份、DP 和 runner

    alt 握手通过
        C->>C: on_hello() 登记边端会话
        C-->>E: LwdLinkAccept，link_version = 1
        E->>E: on_reply() 核对握手回包
        C-->>E: 首条配置 LwdCloudParamsNotify
        E->>E: lwd_decode_cloud_to_edge() 读配置

        Note over E,C: 2 边端发包
        Note over E: 登记请求时用 LwdExtra 填 LwdRequestNotify.extra<br/>发输入批次时，分别编码 LwdRangeNotify.extra 和各个 item.extra
        E->>E: _lwd_send() 调 lwd_encode_message()<br/>填 extra 字典，整包编码一次
        E->>C: 固定字段 + 边发云的 extra

        Note over E,C: 3 云端收包
        C->>C: _lwd_on_payload() 经 _lwd_decode()<br/>走 lwd_decode_edge_to_cloud()
        Note over C: 一起读出固定字段和 extra 字段名，再解认识的值<br/>每个 item 解出的字段留在自己的 item.extra
        C->>C: _lwd_dispatch_message() 交给云端业务处理

        Note over E,C: 4 云回边
        C->>C: _lwd_send() 调 lwd_encode_message()<br/>本轮云回边的 extra 是空字典 {}
        C-->>E: 前缀准备、心跳或结果通知<br/>固定字段 + 云回边的 extra
        E->>E: _lwd_on_payload() 经 _lwd_decode()<br/>走 lwd_decode_cloud_to_edge()
        Note over E: 一起读出固定字段和 extra 字段名，再解认识的值
    else 握手失败
        C-->>E: LwdLinkReject
    end
```

### 按收发顺序看四步

1. **握手注册。** 边端发 `LwdLinkHello`。云端在 `_mismatch_reason()` 检查链路版本、拓扑、身份、DP 和 runner。通过后，`on_hello()` 登记会话并回 `LwdLinkAccept`，边端通过 `on_reply()` 核对回包。 [改造前的边端发 Hello](https://github.com/Chloe-orz/vllm-maintomain/blob/7521a7b5c712bc50142ab0033397e09e4b5a72ae/vllm/v1/lwd_control/lwd_comm/lwd_control_plane.py#L628-L640) · [改造前的云端握手](https://github.com/Chloe-orz/vllm-maintomain/blob/7521a7b5c712bc50142ab0033397e09e4b5a72ae/vllm/v1/lwd_control/lwd_comm/lwd_handshake.py#L162-L222) · [改造前的版本登记](https://github.com/Chloe-orz/vllm-maintomain/blob/7521a7b5c712bc50142ab0033397e09e4b5a72ae/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L351-L361)

2. **边端发包。** `LwdEdgeEngineCore` 登记时填 `LwdRequestNotify.extra`，`LwdEdgeScheduler` 给批次里的各个 `item` 填 `item.extra`。`_lwd_send()` 调 `lwd_encode_message()`，把各处 `extra` 填成字典，再连同固定字段一起编码发出。 [登记请求](https://github.com/Chloe-orz/vllm-maintomain/blob/7521a7b5c712bc50142ab0033397e09e4b5a72ae/vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_engine.py#L975-L1031) · [组 item](https://github.com/Chloe-orz/vllm-maintomain/blob/7521a7b5c712bc50142ab0033397e09e4b5a72ae/vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_scheduler.py#L1035-L1058) · [改造前查连接版本](https://github.com/Chloe-orz/vllm-maintomain/blob/7521a7b5c712bc50142ab0033397e09e4b5a72ae/vllm/v1/lwd_control/lwd_comm/lwd_control_plane.py#L550-L556) · [改造前的发包入口](https://github.com/Chloe-orz/vllm-maintomain/blob/7521a7b5c712bc50142ab0033397e09e4b5a72ae/vllm/v1/lwd_control/control_scheduler/lwd_base_engine.py#L307-L319) · [改造前的编码](https://github.com/Chloe-orz/vllm-maintomain/blob/7521a7b5c712bc50142ab0033397e09e4b5a72ae/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L375-L427)

3. **云端收包。** `_lwd_on_payload()` 经 `_lwd_decode()` 调 `lwd_decode_edge_to_cloud()`，一起读出固定字段和 `extra` 的字段名，再解认识的值。`LwdRangeNotify.items` 里每个 `item` 解出的字段留在自己的 `item.extra`，整批消息交给 `_lwd_dispatch_message()`。 [改造前的收包入口](https://github.com/Chloe-orz/vllm-maintomain/blob/7521a7b5c712bc50142ab0033397e09e4b5a72ae/vllm/v1/lwd_control/control_scheduler/lwd_base_engine.py#L580-L594) · [改造前的云端入口](https://github.com/Chloe-orz/vllm-maintomain/blob/7521a7b5c712bc50142ab0033397e09e4b5a72ae/vllm/v1/lwd_control/control_cloud_scheduler/lwd_cloud_engine.py#L333-L336)

4. **云回边。** 云端的五种业务消息都走 `_lwd_send()`。走 `_lwd_send_until_queued()` 重试的通知把 `extra` 一起传下去。本轮这五种消息的 `extra` 都是 `{}`。边端走 `lwd_decode_cloud_to_edge()`，一起读出固定字段和 `extra` 的字段名，再解认识的值。 [首条配置和重试入口](https://github.com/Chloe-orz/vllm-maintomain/blob/7521a7b5c712bc50142ab0033397e09e4b5a72ae/vllm/v1/lwd_control/control_cloud_scheduler/lwd_cloud_engine.py#L338-L375) · [改造前查握手版本](https://github.com/Chloe-orz/vllm-maintomain/blob/7521a7b5c712bc50142ab0033397e09e4b5a72ae/vllm/v1/lwd_control/lwd_comm/lwd_control_plane.py#L1042-L1043) · [改造前的云回边格式](https://github.com/Chloe-orz/vllm-maintomain/blob/7521a7b5c712bc50142ab0033397e09e4b5a72ae/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L341-L354) · [改造前的边端入口](https://github.com/Chloe-orz/vllm-maintomain/blob/7521a7b5c712bc50142ab0033397e09e4b5a72ae/vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_engine.py#L444-L447) · [改造前的两路解码](https://github.com/Chloe-orz/vllm-maintomain/blob/7521a7b5c712bc50142ab0033397e09e4b5a72ae/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L430-L468)

### 去掉业务消息版本要改的文件

| 文件 | 改法 |
| --- | --- |
| `lwd_link_protocol.py` | 从 `LwdLinkHello` 删除 `message_version`。`Hello` 和 `Accept` 继续带 `link_version`。 [Hello 定义](https://github.com/Chloe-orz/vllm-maintomain/blob/7521a7b5c712bc50142ab0033397e09e4b5a72ae/vllm/v1/lwd_control/lwd_comm/lwd_link_protocol.py#L63-L84) |
| `lwd_handshake.py` | `_mismatch_reason()` 删掉业务消息版本校验。`on_hello()` 删掉同一会话里比较业务消息版本的判断，`_LwdEdgeSession` 删掉这个字段，`message_version_of()` 一起删除。链路版本、拓扑、身份、DP 和 runner 的校验沿用现有流程。 [云端握手和会话](https://github.com/Chloe-orz/vllm-maintomain/blob/7521a7b5c712bc50142ab0033397e09e4b5a72ae/vllm/v1/lwd_control/lwd_comm/lwd_handshake.py#L111-L222) |
| `lwd_control_plane.py` | 边端在 `__init__()` 和运行中加连接的 `_open_pending_link()` 里创建 `Hello`，两处都去掉 `message_version`。删除 `message_version(peer)`、`_handshake_message_version()` 和边云两侧的实现。`LwdControlSender.send()` 继续检查对端是否已注册。 [启动时建 Hello](https://github.com/Chloe-orz/vllm-maintomain/blob/7521a7b5c712bc50142ab0033397e09e4b5a72ae/vllm/v1/lwd_control/lwd_comm/lwd_control_plane.py#L628-L642) · [加连接时建 Hello](https://github.com/Chloe-orz/vllm-maintomain/blob/7521a7b5c712bc50142ab0033397e09e4b5a72ae/vllm/v1/lwd_control/lwd_comm/lwd_control_plane.py#L709-L732) · [查版本入口](https://github.com/Chloe-orz/vllm-maintomain/blob/7521a7b5c712bc50142ab0033397e09e4b5a72ae/vllm/v1/lwd_control/lwd_comm/lwd_control_plane.py#L550-L571) |
| `lwd_base_engine.py` | `_lwd_send()` 直接调 `lwd_encode_message(message, extra=extra)`。`_lwd_on_payload()` 直接调 `_lwd_decode(payload)`。两处都删掉查对端业务消息版本的代码，`_lwd_decode()` 的签名同步去掉版本参数。 [发包入口](https://github.com/Chloe-orz/vllm-maintomain/blob/7521a7b5c712bc50142ab0033397e09e4b5a72ae/vllm/v1/lwd_control/control_scheduler/lwd_base_engine.py#L307-L319) · [收包入口](https://github.com/Chloe-orz/vllm-maintomain/blob/7521a7b5c712bc50142ab0033397e09e4b5a72ae/vllm/v1/lwd_control/control_scheduler/lwd_base_engine.py#L580-L599) |
| `lwd_cloud_engine.py`、`lwd_edge_engine.py` | 两侧 `_lwd_decode()` 都只接收 `payload`。云端调 `lwd_decode_edge_to_cloud(payload)`，边端调 `lwd_decode_cloud_to_edge(payload)`。 [云端解码入口](https://github.com/Chloe-orz/vllm-maintomain/blob/7521a7b5c712bc50142ab0033397e09e4b5a72ae/vllm/v1/lwd_control/control_cloud_scheduler/lwd_cloud_engine.py#L333-L336) · [边端解码入口](https://github.com/Chloe-orz/vllm-maintomain/blob/7521a7b5c712bc50142ab0033397e09e4b5a72ae/vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_engine.py#L444-L447) |
| `lwd_messages.py` | 编码函数和两个方向的解码函数都去掉 `message_version` 参数。删除 `LWD_MESSAGE_VERSION`、按版本定义的 `extra` 类、`_LWD_EXTRA_FORMATS`、`_lwd_extra_format()` 和 `lwd_supports_message_version()`。按第 2 节的规则读写 `extra`。 [改造前按版本选格式](https://github.com/Chloe-orz/vllm-maintomain/blob/7521a7b5c712bc50142ab0033397e09e4b5a72ae/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L330-L386) |

## 4. 验证

### 4.1 本轮测试方案

从本轮字典 `extra` 的实现拉出测试分支。每组只发一条请求，改动只放在对应的测试端。边、云启动时都设 `VLLM_LWD_LOG_LEVEL=INFO`，每组留存边云日志和 API 回包。下面是验收条件，真机结果待验证。

#### 场景一 · 云端分别跳过消息和 item 里的字段

##### 用 DSV4 验证跨版本通信

边、云都用现有的 DSV4 文本模型（`DeepseekV4ForCausalLM`），每组发同一条纯文本请求。DSV4 的正常组包里没有 `mrope_positions` 和 `has_mrope`，直接发请求触发不了这两条 ERROR。测试边端把测试值加到发出去的控制消息里，模拟旧边仍在发。数据面用 DSV4 正常生成的内容。 [DSV4 模型配置](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/main/config.json) · [边端模型类型与 M-RoPE 字段](../../vllm/v1/lwd_control/lwd_model/lwd_model_family.py#L58-L76) · [item 组包](../../vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_scheduler.py#L1043-L1051)

| 组别 | 测试边端发什么 | 测试云端怎么改 | 验收条件 |
| --- | --- | --- | --- |
| 基线 | 照常发。 | 照常收。 | API 正常返回，云端没有针对这两个字段的 ERROR。 |
| 1A · 消息里的字段 | 只给 `LwdRequestNotify.extra.mrope_positions` 放一段非空的测试字节。 | 从 `LwdRequestNotify` 的 `_LWD_EXTRA_FIELDS` 登记里删 `mrope_positions`。 | 云端打 `LwdRequestNotify.extra: unknown field 'mrope_positions'; skipped` 的 ERROR。请求仍登记，传给 runner 的位置仍为空，API 正常返回。 |
| 1B · item 里的字段 | 只给一个 `LwdRangeItem.extra` 填 `has_mrope=True`。 | 从 `LwdRangeItem` 的 `_LWD_EXTRA_FIELDS` 登记里删 `has_mrope`。 | 云端打 `LwdRangeItem.extra: unknown field 'has_mrope'; skipped` 的 ERROR。同一批次仍处理，API 正常返回。 |

用本节末尾的 DSV4 `curl` 命令。边端记下实际发出的字段名，云端搜表里的 ERROR、`request added req=` 和 `[pre-recv] HINT seqno=`。每组用冷缓存，确保发出批次。这样用一套 DSV4 部署就能把三个场景的通信都跑一遍。 [未知字段处理](../../vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L341-L373) · [云端收包日志](../../vllm/v1/lwd_control/control_cloud_scheduler/lwd_cloud_engine.py#L824-L897)

##### 用同一条 M-RoPE 图文请求验证真实模型行为

边、云都用 `Qwen/Qwen3.6-27B` 的同一份模型权重，开启图片输入。模型配置里有 `mrope_section`，团队旧分支也用过这个模型做真机验证。先用本轮代码跑通基线。三组都用同一张图、同一句话和同样的参数，每组从冷缓存开始，确保边端实际发出 `LwdRangeNotify`。 [Qwen 模型配置](https://huggingface.co/Qwen/Qwen3.6-27B/blob/main/config.json) · [项目真机验证记录](lwd_model_runner_v2.md#102-新主线-npu-st-出口)

**怎么发请求**。准备一张左右物体不同的 PNG 或 JPEG。把下面保存成 `send_image.py`，从客户端打到**边端**的 OpenAI 兼容入口。`qwen36` 换成部署时的模型服务名。脚本把本地图片放进 `image_url`，打印 API 回包里的请求 ID、回答和 `finish_reason`。

```python
import base64
import mimetypes
import os
import sys
from pathlib import Path

from openai import OpenAI

base_url, model, image_path = sys.argv[1:]
image = Path(image_path)
mime, _ = mimetypes.guess_type(image.name)
if mime not in {"image/png", "image/jpeg"}:
    raise SystemExit("Expected a PNG or JPEG image")
encoded = base64.b64encode(image.read_bytes()).decode("ascii")
image_url = f"data:{mime};base64,{encoded}"

client = OpenAI(
    base_url=base_url,
    api_key=os.getenv("VLLM_API_KEY") or "EMPTY",
    max_retries=0,
)
response = client.chat.completions.create(
    model=model,
    messages=[
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": image_url}},
                {"type": "text", "text": "请分别描述图像左侧和右侧各有什么。"},
            ],
        }
    ],
    temperature=0,
    max_completion_tokens=128,
    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
)
print(response.model_dump_json(indent=2))
```

```bash
uv run --no-project --with openai python send_image.py \
  'http://<边端IP>:<端口>/v1' qwen36 ./mrope-test.png
```

[vLLM 图文请求文档](https://docs.vllm.ai/en/latest/features/multimodal_inputs/#image-inputs) · [社区 Python 示例](https://github.com/vllm-project/vllm/blob/main/examples/generate/multimodal/openai_chat_completion_client_for_multimodal.py) · [社区图文请求测试](https://github.com/vllm-project/vllm/blob/main/tests/entrypoints/multimodal/openai/chat_completion/test_vision.py) · [Qwen 图文请求示例](https://huggingface.co/Qwen/Qwen3.6-27B#instruct-or-non-thinking-mode)

**云端怎么改**。每组从同一个基线开始，边端一直用基线。只从云端 `lwd_messages.py` 的 `_LWD_EXTRA_FIELDS` 删一项，`LwdExtra`、模型和 runner 都照旧。 [字段登记与未知字段日志](../../vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L341-L373)

| 组别 | 云端改动 | 必须看到的结果 |
| --- | --- | --- |
| 基线 | 两个字段都识别。 | 边端发出非空的 `LwdRequestNotify.extra.mrope_positions`，至少一个 `item.extra.has_mrope` 为 `true`。云端登记请求、处理批次，runner 拿到非空的完整位置。API 正常回答图里的内容。 |
| 1A · 只跳过 `mrope_positions` | 在 `LwdRequestNotify` 的登记里删 `mrope_positions`。 | 云端打 `LwdRequestNotify.extra: unknown field 'mrope_positions'; skipped` 的 ERROR，仍登记请求。`image_placeholder_spans` 和 `item.extra.has_mrope` 照常解码。runner 收到的位置字节数为 `0`。记录 API 是返回答案、报错还是没有完成。 |
| 1B · 只跳过 `has_mrope` | 在 `LwdRangeItem` 的登记里删 `has_mrope`。 | 云端打 `LwdRangeItem.extra: unknown field 'has_mrope'; skipped` 的 ERROR，同一个批次继续处理。runner 收到的位置字节数和摘要都与基线一致，API 正常回答图里的内容。 |

**看哪些日志**。边端搜 `request metadata family: LwdMropeModelFamily` 和 `range announced`。云端搜上表的两条 ERROR、`request added req=`，以及 `[pre-recv] HINT seqno=`。用同一轮的请求时间、请求 ID 和 `seqno` 对照。未知字段的 ERROR 只有类名和字段名，所以每组只打一个请求。同一请求可以分成多个 `item`，1B 有多条相同 ERROR 也正常。 [边端模型类型](../../vllm/v1/lwd_control/lwd_model/lwd_model_family.py#L209-L220) · [边端批次日志](../../vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_scheduler.py#L875-L885) · [云端收包日志](../../vllm/v1/lwd_control/control_cloud_scheduler/lwd_cloud_engine.py#L824-L897)

测试分支临时记录三处数据。边端编码前记 `request_id`、`mrope_positions` 字节数以及每个 `item.extra.has_mrope`。云端处理消息时记 `image_placeholder_spans` 是否保留、`item.extra.has_mrope` 是否解出。runner 读位置时记 `request_id`、字节数和 SHA-256 摘要。这样能确认是云端跳过了字段，也能区分「控制消息收到了」和「图文推理还能正常跑」。1A 的验收看 ERROR、请求登记和位置字节数，答案只记录现象。照片和位置原值都无需写进日志。 [云端写入位置](../../vllm/v1/lwd_control/control_cloud_scheduler/lwd_cloud_engine.py#L977-L997) · [runner 读取位置](../../vllm/v1/worker/gpu/lwd/model_state.py#L60-L81)

#### 场景二 · 云端新增边发云字段，边端这次没发

边、云用同一份 DSV4，发一条纯文本请求。边端继续用基线。云端只在测试版中给 `LwdRequestNotify.extra` 加一个 `new_feature_hint`，类型 `int | None`，默认 `None`，模拟新功能或新模型多认识了一个字段。核对边端发出的字段名里没有它，云端取到 `None`，仍登记请求并正常回包。云端日志里没有针对 `new_feature_hint` 的 ERROR。

#### 场景三 · 云回边新增或删除 `extra` 字段

继续用 DSV4 纯文本，选 `LwdC2eNotify` 这一种推理结果通知。云端在测试版里通过 `_lwd_send_until_queued(..., extra=...)` 给回包加测试字段。边端从 `lwd_decode_cloud_to_edge()` 收包，测试时记录字段和回包处理结果。 [云端重试发送](../../vllm/v1/lwd_control/control_cloud_scheduler/lwd_cloud_engine.py#L359-L379) · [云端发送推理结果](../../vllm/v1/lwd_control/control_cloud_scheduler/lwd_cloud_engine.py#L1354-L1376)

| 子场景 | 怎么做 | 必须看到的结果 |
| --- | --- | --- |
| 云端新增字段 | 云回边在 `LwdC2eNotify.extra` 里发 `new_reply_hint`，边端仍用基线。 | 边端打 `LwdC2eNotify.extra: unknown field 'new_reply_hint'; skipped` 的 ERROR，继续接收推理结果，API 正常返回。 |
| 云端删了可省略的字段 | 测试边端认识 `optional_reply_hint`，缺省时用 `None`。云端先发一次，再去掉字段重发。 | 边端先收到实际值，云端删字段后边端取到 `None`，两次 API 都正常返回。字段缺省时没有针对它的 ERROR。 |
| 老边端仍需要该字段 | 给测试边端加一个检查，要求能读到 `required_reply_hint`。云端升级后按原名、原类型、原含义继续发。再用一轮故意漏发作对照。 | 保留字段时，边端检查和 API 都通过。故意漏发时，测试检查报告缺少 `required_reply_hint`。 |

场景一的 DSV4 测试和场景二、三用同一条纯文本请求，`dsv4` 换成部署时的模型服务名。

```bash
curl -sS 'http://<边端IP>:<端口>/v1/chat/completions' \
  -H 'Content-Type: application/json' \
  -H "Authorization: Bearer ${VLLM_API_KEY:-EMPTY}" \
  -w '\nHTTP %{http_code}\n' \
  -d '{"model":"dsv4","messages":[{"role":"user","content":"用一句话介绍深圳。"}],"temperature":0,"max_completion_tokens":128}'
```

### 4.2 历史记录 · 按版本收发的 v5

消息和握手聚焦测试通过 24 项，覆盖边云两路消息往返、会话保存已登记版本，以及拒绝缺失或方向错误的 `extra`。

本地 ZeroMQ 回环通过 10 种控制消息。边、云两端各自从握手记录读出 v5，收到的请求保留了图片占位、M-RoPE 位置和推理解析器参数。同一批的两个输入段分别读出 `{"has_mrope": true}` 和 `{}`，五种云回边消息的 `extra` 均读出 `{}`。

本地 CPU 的协议用例只验证控制消息。真实推理、NPU、数据面和 CI 结果以该分支后续测试为准。

### 4.3 历史记录 · v5、v6 测试分支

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

### 历史实现的其他源码链接

- [主干消息类](https://github.com/vllm-data-comm/vllm/blob/7182eb8d866253058f175102803a5e833db7af14/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L30-L115) · [消息方向](https://github.com/vllm-data-comm/vllm/blob/7182eb8d866253058f175102803a5e833db7af14/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L308-L325) · [改造后的请求和输入段定义](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L32-L102) · [边端构造并发送](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_engine.py#L994-L1029)
- [改造后填写位置](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_engine.py#L994-L1000) · [DSV4.1 字段生成](https://github.com/vllm-data-comm/vllm/blob/7182eb8d866253058f175102803a5e833db7af14/vllm/v1/lwd_control/lwd_model/lwd_model_family.py#L154-L179) · [发送和收包检查](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L431-L510) · [原测试版填写方式](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_engine.py#L983-L1000)
- [云端通知发送函数](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/control_cloud_scheduler/lwd_cloud_engine.py#L359-L369) · [缓存与补发通知](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/control_cloud_scheduler/lwd_cloud_engine.py#L420-L453) · [结果通知](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/control_cloud_scheduler/lwd_cloud_engine.py#L1365-L1371) · [心跳](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/control_cloud_scheduler/lwd_cloud_engine.py#L1090-L1094)
- [改造后的批次和 item](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L32-L59) · [v5 外层和输入段解码](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L473-L510) · [主干收发函数](https://github.com/vllm-data-comm/vllm/blob/7182eb8d866253058f175102803a5e833db7af14/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L324-L351) · [JSON 辅助函数](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L105-L164)
- [旧测试版的 v5 实现参考](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L355-L428) · [本分支的收发函数](https://github.com/Chloe-orz/vllm-maintomain/blob/7521a7b5c712bc50142ab0033397e09e4b5a72ae/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L375-L468) · [完整代码](https://github.com/Chloe-orz/vllm-maintomain/blob/7521a7b5c712bc50142ab0033397e09e4b5a72ae/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L430-L450) · [完整代码](https://github.com/Chloe-orz/vllm-maintomain/blob/7521a7b5c712bc50142ab0033397e09e4b5a72ae/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L453-L468)
- [改造后云端选方向](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/control_cloud_scheduler/lwd_cloud_engine.py#L333-L334) · [改造后边端选方向](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_engine.py#L443-L444) · [主干发包入口](https://github.com/vllm-data-comm/vllm/blob/7182eb8d866253058f175102803a5e833db7af14/vllm/v1/lwd_control/control_scheduler/lwd_base_engine.py#L306-L309) · [主干收包入口](https://github.com/vllm-data-comm/vllm/blob/7182eb8d866253058f175102803a5e833db7af14/vllm/v1/lwd_control/control_scheduler/lwd_base_engine.py#L570-L582)
- [改造后发包入口](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/control_scheduler/lwd_base_engine.py#L308-L321) · [改造后收包入口](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/control_scheduler/lwd_base_engine.py#L582-L597) · [连接版本查询](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/lwd_comm/lwd_control_plane.py#L550-L555) · [主干类型和解码器](https://github.com/vllm-data-comm/vllm/blob/7182eb8d866253058f175102803a5e833db7af14/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L308-L351)
- [改造后的类型和解码器](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L303-L331) · [主干的方向解码函数](https://github.com/vllm-data-comm/vllm/blob/7182eb8d866253058f175102803a5e833db7af14/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L332-L351) · [逐项解码](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L473-L488) · [边端构造请求数据](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_engine.py#L994-L1003)
- [按版本选编解码](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L375-L399) · [主干登记请求](https://github.com/vllm-data-comm/vllm/blob/7182eb8d866253058f175102803a5e833db7af14/vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_engine.py#L988-L1007) · [v5 扩展结构和编解码](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L320-L372) · [编解码登记结构](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L375-L386)
- [批次及 item 编码](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L437-L462) · [v5 转换与登记](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L334-L386) · [当前 v5 的定义和登记方式](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L334-L399) · [边端发送函数](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_engine.py#L551-L581)
- [边端通知处理](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_engine.py#L459-L506) · [版本常量](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L20-L28) · [当前版本读写入口](https://github.com/Chloe-orz/vllm-maintomain/blob/8ac357542d3cd3e634173ee548fd891051b25663/vllm/v1/lwd_control/lwd_comm/lwd_messages.py#L355-L399)

</details>
