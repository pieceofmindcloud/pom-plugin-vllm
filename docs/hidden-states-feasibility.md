# Splitting a model across machines with the official vLLM

Status: assessment, 2026-11-18, against vLLM v0.34.0 (`engine.lock`).

## What the plugin does today (official vLLM, no fork)

One machine serves the whole model: `bin/server` runs vLLM's
OpenAI-compatible server on loopback (`src/launch.rs`) with prefix caching
(the prompt cache across turns), several sequences at once and, when the
deployment chose more than one GPU, tensor parallelism over those GPUs. The
chosen GPUs reach vLLM through `CUDA_VISIBLE_DEVICES` / `HIP_VISIBLE_DEVICES`.
vLLM reads GGUF for the architectures in `launch::ARCHITECTURES`.

## Can the POM carry vLLM's hidden states between machines without a fork?

vLLM already splits a model into pipeline stages (`--pipeline-parallel-size`,
across machines with `--nnodes/--node-rank/--master-addr`, no Ray needed).
At a stage boundary the last layer's output is an `IntermediateTensors`
(`hidden_states`, `residual`) sent with `get_pp_group().isend_tensor_dict`
(`vllm/distributed/parallel_state.py`). Three official extension points
touch that path:

| Hook | Official | What it gives |
|---|---|---|
| `vllm.platform_plugins` entry point: a platform subclass whose `get_device_communicator_cls()` returns our communicator; with `use_cpu_custom_send_recv` the PP group calls `device_communicator.send_tensor_dict` / `recv_tensor_dict` | yes | **the hidden states of every stage boundary pass through our code**, so they can be carried over the POM's stage link (`engine.link`) in the deployment's `hidden_state_dtype` |
| `vllm.general_plugins` entry point (`ModelRegistry.register_model`) | yes | a model class of our own, loaded in every worker |
| `VLLM_PP_LAYER_PARTITION` | yes | the layer cut of each stage, so the POM's planner decides the ranges |

What stays outside the POM even with those hooks: vLLM's control plane.
The head node's scheduler drives the remote stages through a TCP store
(`--master-addr/port`), a gloo CPU group and a ZMQ message queue. They need a
direct TCP path between the machines (a LAN or a VPN such as Tailscale), and
every stage must run the same vLLM build: NVIDIA with NVIDIA or AMD with
AMD, never mixed, because the stages form one `torch.distributed` world.

So, without a fork:

1. **Possible now:** one model over several machines with vLLM's own
   pipeline parallelism, the POM choosing the machines, the ranges
   (`VLLM_PP_LAYER_PARTITION`) and starting head and workers. Hidden states
   travel over vLLM's own transport.
2. **Possible with a platform plugin (no fork):** the same, with the hidden
   states captured by our communicator and sent over the POM link (QUIC,
   relays, the wire dtypes). The control plane still needs the direct path.
3. **Needs the fork (`pieceofmindcloud/vllm`):** the POM model of a split,
   where each machine runs an independent engine on its range and only
   hidden states cross (the contract Strata implements: `stages`,
   `engine.link`, any GPU vendor per stage, machines behind NAT). vLLM has no
   official way to take a hidden state as the input of a running request's
   decode step (`prompt_embeds` covers the prompt only), so this is a
   `feature/*` branch in the model runner.

Recommendation: ship 1 (whole model, L0 to L4) now, prove 2 on two NVIDIA
machines on the same VPN, and open the fork only if NAT traversal or mixed
vendors are required.
