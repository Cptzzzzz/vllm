# vLLM Source Flow Trace

This trace was ported to the current fork from base commit
`3b39fd284aa3bcfcad57736cdd5ddb9eb4b746d2` on branch `flow-tracing`.
The editable package used for verification reported
`0.1.dev18749+g3b39fd284.d20260715.precompiled`.

## Enable And Run

Flow logging is disabled by default and records metadata only. It does not log
prompt text, generated text, token IDs, or sampling values.

```bash
cd /root/vllm
VLLM_FLOW_TRACE=1 HF_HUB_DISABLE_TELEMETRY=1 \
  .venv/bin/vllm serve Qwen/Qwen3-0.6B \
  --host 127.0.0.1 \
  --port 18000 \
  --gpu-memory-utilization 0.65 \
  --max-model-len 2048 \
  --max-num-seqs 8 \
  --enforce-eager \
  > /tmp/vllm-current-flow-trace.log 2>&1
```

`--enforce-eager` removes compilation and CUDA Graph setup from this control-flow
run. Remove it when measuring production throughput.

```bash
curl --noproxy '*' http://127.0.0.1:18000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  --data '{
    "model": "Qwen/Qwen3-0.6B",
    "messages": [{"role": "user", "content": "Reply with exactly: trace ok"}],
    "temperature": 0,
    "max_tokens": 12,
    "stream": false,
    "chat_template_kwargs": {"enable_thinking": false}
  }'
```

On 2026-07-15, this current source checkout returned HTTP 200 with `trace ok`.
The response used 18 prompt tokens and 3 completion tokens. The runtime selected
the V2 model runner, loaded 1.12 GiB of weights, and emitted every Step from 1
through 17. Logs and responses are runtime artifacts under `/tmp`, not source
artifacts committed to this repository.

## Step Map

| Step | Ownership boundary | Source owner |
| --- | --- | --- |
| 1 | CLI parses and selects `serve` | `vllm/entrypoints/cli/main.py` |
| 2 | API server startup begins | `vllm/entrypoints/openai/api_server.py` |
| 3 | Engine configuration and EngineCore are created | API server, `vllm/v1/engine/core.py` |
| 4 | Rank-local GPU worker is initialized | `vllm/v1/worker/gpu_worker.py` |
| 5 | Model weights are loaded | V1/V2 GPU model runners |
| 6 | OpenAI application is ready | `vllm/entrypoints/openai/api_server.py` |
| 7 | Chat HTTP request is accepted | chat `api_router.py` |
| 8 | Chat template is rendered and tokenized | chat `serving.py` |
| 9 | AsyncLLM registers output state and enqueues | `vllm/v1/engine/async_llm.py` |
| 10 | EngineCore accepts the request | `vllm/v1/engine/core.py` |
| 11 | Scheduler assigns token and KV-cache budgets | `vllm/v1/core/sched/scheduler.py` |
| 12 | GPU worker executes the scheduled batch | `vllm/v1/worker/gpu_worker.py` |
| 13 | GPU model runner performs the forward pass | V1/V2 GPU model runners |
| 14 | Sampler selects next-token IDs | V1/V2 GPU model runners |
| 15 | Scheduler applies GPU output to request state | `vllm/v1/core/sched/scheduler.py` |
| 16 | API process detokenizes, collects, and yields output | output processor and AsyncLLM |
| 17 | HTTP response completes or a stream opens | chat `api_router.py` |

Steps 11 through 16 repeat during decode. With asynchronous scheduling, the
next GPU iteration can start before the API process consumes the prior output,
so timestamps can interleave. Request IDs and token counts retain causality.

## Design Notes In Source

The adjacent `Problem:`, `Core idea:`, and `Method:` comments explain why each
major owner exists:

- API serving adapts OpenAI transport into engine inputs and keeps protocol
  details outside the inference core.
- AsyncLLM decouples concurrent request submission from output consumption by
  joining both sides with a request ID and a per-request collector.
- EngineCore owns the serialized scheduling/execution loop behind an async
  client boundary.
- Scheduler allocates bounded token and KV-cache capacity continuously instead
  of treating prefill and decode as unrelated queues.
- Worker owns rank-local CUDA/NCCL state; model runners hide V1/V2 execution,
  attention backend, and sampling details behind a common batch contract.
- OutputProcessor converts batched engine output into incremental per-request
  results and wakes the matching async consumer.

## Inspect The Trace

```bash
rg 'Step [0-9]+:' /tmp/vllm-current-flow-trace.log
```
