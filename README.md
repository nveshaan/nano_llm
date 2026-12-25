# Nano LLM

This repo contains a checklist of modern LLM techniques implemented from first principles at the nanoscale. Every technique is a switch on a shared codebase (a 10M- to 100M-parameter GPT trained on a small corpus), so each notebook implements the idea, trains it against the baseline, and shows what changed. Detailed analysis with a hint of mechanistic interpretability is provided along with the code. It builds on the components in [deep_learning](https://github.com/nveshaan/deep_learning).

> For a better experience with notebooks, it is recommended to view the repository at
> https://nbviewer.org/github/nveshaan/nano_llm/tree/main/

> Everything is sized for a 24 GB Apple Silicon Mac (PyTorch `mps`, MLX where useful). Some effects only appear at scale, so notebooks say plainly when a small-scale result may not transfer. Items marked *(concept)* are explained or simulated rather than trained, because they need real hardware.

## Foundations

**Pipeline**
- [ ] Tokenization: BPE from scratch
- [ ] Baseline GPT
- [ ] Training Loop: data packing, bf16, gradient accumulation, checkpointing
- [ ] Sampling: temperature, top-k, top-p, min-p
- [ ] Evaluation: perplexity, calibration

## Architecture

**Positions, Normalization & Feed-Forward**
- [ ] RoPE
- [ ] Context Extension: YaRN
- [ ] RMSNorm, Pre-Norm vs Post-Norm
- [ ] QK-Norm
- [ ] SwiGLU

**Residuals**
- [ ] Manifold-Constrained Hyper-Connections (mHC)
- [ ] Block Attention Residuals

**Attention**
- [ ] KV Cache Compression
  - MQA & GQA
  - MLA: Multi-Head Latent Attention
- [ ] Restricted Attention
  - Sliding Window & Global Attention
  - DeepSeek Sparse Attention
  - Compressed Attention (CSA / HCA)
- [ ] Gated Attention
- [ ] Attention Sinks

**Linear & Recurrent**
- [ ] Linear Attention
- [ ] Selective SSM (Mamba)
- [ ] Gated DeltaNet
- [ ] Hybrids: linear layers interleaved with full attention (3:1)

**Sparsity & Memory**
- [ ] MoE: top-k routing, shared experts, load balancing
- [ ] LatentMoE
- [ ] Engram: conditional memory via n-gram lookup

**Depth & Objectives**
- [ ] Looped Transformers: partial-stack looping
- [ ] Adaptive Loop Depth
- [ ] Multi-Token Prediction

**Alternative Paradigms**
- [ ] Masked Diffusion LM (LLaDA)
- [ ] Byte-Level Models

## Pretraining

**Optimization**
- [ ] AdamW vs Muon
- [ ] Cosine vs Warmup-Stable-Decay
- [ ] muP

**Precision & Stability**
- [ ] Low-Precision Formats: bf16, NVFP4 (simulated)
- [ ] Loss Spikes & Gradient Clipping

**Data & Scaling**
- [ ] Deduplication & Quality Filtering
- [ ] Synthetic Data & Rephrasing
- [ ] Scaling Laws: fit your own Chinchilla curves

**Systems**
- [ ] Tiled Attention (FlashAttention)
- [ ] Distributed Parallelism *(concept)*

## Post-Training

**Alignment & RL**
- [ ] SFT & Chat Templates
- [ ] Reward Models & RLHF with PPO
- [ ] DPO
- [ ] RL with Verifiable Rewards
  - GRPO
  - DAPO
- [ ] Multi-Turn Tool-Use RL

**Distillation & Adaptation**
- [ ] Knowledge Distillation
- [ ] LoRA & QLoRA

**Reasoning**
- [ ] Chain-of-Thought
- [ ] Test-Time Scaling: self-consistency, budget forcing
- [ ] Latent Reasoning

## Inference

**Decoding**
- [ ] KV Cache & Prefix Caching
- [ ] Continuous Batching *(concept)*
- [ ] Constrained Decoding

**Speculative Decoding**
- [ ] Draft-Model Speculation
- [ ] EAGLE-3
- [ ] DFlash: parallel block drafting

**Compression**
- [ ] Weight Quantization: GPTQ, AWQ
- [ ] KV Cache Quantization & Eviction

## Systems

**Applications**
- [ ] Retrieval-Augmented Generation
- [ ] Tool Use & Agent Loops
- [ ] Vision-Language: LLaVA-style projector

**Evaluation**
- [ ] Benchmarks & Contamination
- [ ] Long-Context: needle-in-a-haystack

<!--
baseline - karpathy's nanogpt/nanochat, raschka's build a llm from scratch + llm architecture gallery, andrej's tokenizer video
speedruns - keller jordan's modded-nanogpt (optimizer and architecture benchmark)
arch - deepseek-v4 (2606.19348), qwen3.8-next (2608.30320), kimi linear (2510.26692), engram (2601.07372), mamba, gated deltanet
arch (late 2026) - deepseek-v4.1 tech report, attention residuals (2603.15031), raschka's gallery and "how llms build on each other" timelines for glm-5.4, inkling 2, dory, qwen4
loops - huginn (2502.05171), ouro (2510.25741), loopformer (2602.11451), closing the loop (2610.00673)
optim - muon
precision - nvfp4 pretraining (2509.25149)
rl - deepseekmath/r1 (grpo), dapo, berkeley rl-for-post-training lecture
agentic - summarization-based context management (2510.06727)
diffusion - llada
inference - eagle-3, dflash (2602.06036), kivi, snapkv
-->
