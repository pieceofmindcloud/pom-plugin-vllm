# vLLM stages over the POM link: design

Status: option A implemented, 2026-11-19. Fork branch `pom` (merges of
`feature/pp-stream-transport`): stream-joined stages, one process group each,
checked with two stages of Qwen3-0.6B (even and uneven ranges): on one GPU the
answers equal the whole model's. A stage may run several tensor-parallel
ranks (the stage's rank 0 holds the stream and relays to the others), and the
stages may differ in tensor-parallel size; checked on a machine with an RTX
3060 and an RTX 5060 Ti with TP 2 + 1, 1 + 2 and 1 + 1. Where a stage runs on
a different GPU architecture the greedy answers may part after a few dozen
tokens (different kernels, the same with TP 1 + 1), never on one GPU. The
plugin runs two stages (`launch::StageRole`), each on all the GPUs the deploy
gives its machine, and adapts the stream to the POM's request/answer link
(`src/stage.rs`). Tensor parallelism needs room in `/dev/shm` for vLLM's
worker queues (a container's 64 MB default is not enough: give it
`--shm-size`, 8 GB here). Not yet: more than two stages, the micro-pipelining
(calls run one after the other), a ROCm runtime.

Proposal, 2026-11-18. Fork `pieceofmindcloud/vllm`, branch `pom`
(from the official v0.34.0, the release `engine.lock` pins).

## Goal

One model served by several machines, each running a range of its layers,
with the hidden states carried by the POM (`engine.link`, the stage link the
node bridges between machines: QUIC, relays, NAT, the deployment's
`hidden_state_dtype`), on any GPU vendor per machine.

## What vLLM already has

vLLM's pipeline parallelism (`--pipeline-parallel-size`) runs one scheduler
(on the head) and one worker per stage, in lockstep:

- per step the head sends the scheduler output to every worker
  (`MessageQueue`: shared memory locally, ZMQ TCP across nodes);
- each stage runs its layers (`make_layers` + `get_pp_indices`,
  `VLLM_PP_LAYER_PARTITION` sets the cut) and sends `IntermediateTensors`
  (`hidden_states`, `residual`) to the next stage (`isend_tensor_dict`, NCCL);
- the last stage samples and broadcasts the sampled tokens back to the
  earlier stages (`PPHandler`, a dedicated NCCL communicator).
- startup: a `torch.distributed` TCP store and a gloo group.

Prefix caching, chunked prefill, speculative decoding and the KV cache of
each stage's layers all work on that model unchanged.

## Option A (recommended): vLLM's PP, every cross-stage byte on one link

Keep vLLM's scheduler and lockstep stages; replace the transports between
stages with one framed stream per adjacent pair, which the POM bridges.

Fork branches (neutral, proposable upstream as "socket pipeline transport"):

1. `feature/pp-stream-transport` - a PP transport selected by an option
   (`--pp-transport stream`, `--pp-prev-addr`, `--pp-next-listen`): the
   hidden-state tensor dicts, the sampled-token broadcast and the scheduler
   output travel as length-prefixed frames on a TCP stream between adjacent
   stages, staged through host memory (so a CUDA stage and a ROCm stage
   interoperate). The broadcast of the scheduler output and the sampled
   tokens is relayed hop by hop along the chain.
2. `feature/pp-standalone-stages` - each stage is its own process group of
   size `tp` (no global `torch.distributed` world across machines): the
   stage's rank and layer range come from the options, `is_first_rank` /
   `is_last_rank` from the position in the chain. No TCP store, no gloo, no
   NCCL across machines.
3. `feature/pp-wire-dtype` - the frame carries the tensors in f32, f16 or
   bf16 as asked; the POM may narrow them on the wire.

Plugin: `STAGES = true`, `STAGE_RANGES` for the architectures vLLM runs; the
first stage serves the link (`engine.link`), the last connects to
`prev_port`. The POM's contract has the last stage take the requests; with
standalone stages (branch 2) the scheduler and the OpenAI server run on the
last stage, which drives the earlier ones over the link, so the contract
holds unchanged.

Cost: medium (a transport and a stage bootstrap; the model code is untouched).
Risk: the lockstep step pays one link round trip per step, as llama.cpp's
pipeline does; micro-batching (vLLM's in-flight steps) hides part of it.

## Option B: an independent engine per stage (Strata's model)

Each machine runs a full vLLM engine on its range; the last stage takes the
requests and asks the earlier stage for the hidden rows of each batch,
mirroring the KV memory operations. Needs a hidden-state input path in the
model runner for every step (vLLM has `prompt_embeds` for the prompt only),
a stage server mode for the earlier engine and request/KV mirroring.
Cost: high (model runner, scheduler and KV manager surgery); every vLLM
upgrade conflicts.

## Recommendation

Option A. Order: 2 (standalone stages on one machine, two processes, NCCL
off) -> 1 (stream transport, two processes on loopback) -> plugin `STAGES`
on two machines -> 3.
