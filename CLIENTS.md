# 调用本机模型服务：给其他项目的说明

最后实测：2026-12-22，两个模型都在 8080 上跑过。服务本身的部署和运维见 `README.md`。

## 可以直接粘贴给其他任务的上下文

```text
本机模型服务（OpenAI 兼容）
- 地址：http://127.0.0.1:8080/v1 ，只有 POST /v1/chat/completions 和 GET /v1/models；不需要 API key，SDK 必填时随便写，如 "local"。
- 只能从这台 Windows 电脑本机访问。云端任务、其他机器、浏览器网页都不能直接调用。
- 由调用方用 model 字段决定模型，名字必须完全一致，写错返回 404：
  - muse-glimmer-1.5-30b-uncensored-iq4_xs：首选。短编码任务、通用问答。总会先思考。上下文 98304。
  - qwen3.8-flash-next-iq3_s：日中翻译、低延迟短回答、固定格式的批量任务。默认不思考。上下文 131072。
- 显存同时只放一个模型。空闲 15 分钟卸载；首次加载或换模型：Glimmer 约 10 秒，Flash-Next 约 25 秒。一个任务从头到尾固定用一个模型，不要交替。
- 请求排队，同时只执行一个；并发不会更快。客户端超时至少 300 秒，长任务用 900 秒。
- 思考强度用 reasoning_effort。Glimmer 只用 low / medium / high / xhigh，不传就是 low；不要传 none（实测会变成长时间思考）或 minimal（报 400）。Flash-Next 不传就是不思考，需要思考时传 low / high / xhigh。
- 思考内容在 message.reasoning_content，答案在 message.content，只读 content。
- 支持流式、tools、response_format 的 json_schema。只支持文本，不要发图片（Glimmer 会报 500 并卸载模型）。
- 不要直接连后端的随机端口，不要自行重启或停止服务，不要改 D:\Work\LocalModelService\service.json。
```

## 选哪个模型

| 用途 | 建议 | 依据 |
| --- | --- | --- |
| 短编码、修错 | Glimmer，low | SCREEN-02：3/3 通过，中位 28 秒；Flash-Next 不思考时 1/3 到 2/3 |
| 日中翻译、游戏台词 | Flash-Next | 0.67 秒对 0.9 秒，译文更自然 |
| 固定 JSON 的短任务 | 都可以，Flash-Next 更快 | 朝凪格式 58 个请求的对比 |
| 长上下文的 agent 任务 | 未定，先用 Flash-Next | 22 轮回放 85 秒对 113 秒；Glimmer 的长任务质量没有测过 |

依据都是小样本，只能当作起点。换模型前，用自己的任务跑几条再定。

采样参数：Glimmer 编码测试用的是 `temperature 1.0, top_p 0.95, top_k 64`；Flash-Next 不思考时，编码用 0.6 比 0 稳定
（0 出现过反复检查停不下来），翻译和固定格式用 0 到 0.3。

## 示例

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local", timeout=900)
r = client.chat.completions.create(
    model="muse-glimmer-1.5-30b-uncensored-iq4_xs",
    messages=[{"role": "user", "content": "写一个去重但保持顺序的 Python 函数。"}],
    max_tokens=2000,
    reasoning_effort="low",
)
print(r.choices[0].message.content)
```

`GET /v1/models` 列出全部可用模型，首选排第一。想固定模型就写死名字；想跟随首选就取第一个。
查询时要带 User-Agent（常见 SDK 都会带），不带的只看得到首选。

## 细节

- **max_tokens**：按答案长度写即可。Glimmer 的思考也占额度，服务会自动多加 2048。服务还会把 Glimmer 的思考限制在（加完 2048 后）max_tokens 的 66%，到了就让它停下写答案，所以长材料用 medium / high 也不会再思考占满、答案为空。想自己定思考上限时传 `reasoning_budget_tokens`，服务就不再改。不传 max_tokens 时没有这个限制。
  仍要检查 `finish_reason`，`length` 表示被截断。
- **优先级**：请求头 `X-Request-Priority`，-10 到 10，默认 0。有人在等的用 10，后台批量用负数。正在执行的请求不会被抢占。
- **标明来源**：请求头 `X-Client-Name: <项目名>`，控制台的请求记录里就能分清是谁调用的。只记元数据，不记内容。
- **提前加载**：`POST /v1/keep-alive`，`{"seconds": 1200, "load": true}`。只能加载首选模型，不能指定。
- **释放显存**：`POST /v1/sleep`，请求体 `{}`。会影响所有调用方，只在确实要用显卡时调用；有请求时返回 409。
- **查询状态**：`GET /status`。看显存里是谁用 `loaded_model`，`effective_model` 始终是首选。查询不会加载模型。

## 出错时

| 状态 | 含义 | 处理 |
| --- | --- | --- |
| 400 | 参数不被模型接受 | 看 `error.message`，不要原样重试 |
| 403 | 不是本机调用，或请求带了浏览器 Origin | 改由本机后端调用 |
| 404 `MODEL_NOT_FOUND` | 模型名写错或已更换 | 重新读 `/v1/models` |
| 429 | 队列已满（32 个） | 等待后重试，减少并发 |
| 502 | 后端出错，或答案不符合 JSON 格式 | 固定格式任务可重试一次 |
| 503 | 模型加载失败或在恢复中 | 等 3 秒以上再试，最多几次 |
| 504 | 排队加执行超过 900 秒 | 缩短任务 |
| 连接被拒绝 | 服务没有运行 | 看门狗约 1 分钟内会拉起；手动关闭的不会 |
