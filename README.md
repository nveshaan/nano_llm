# Nano LLM

This repo contains a checklist of modern LLM techniques implemented from first principles, at nano scale. Every technique is a switch on one shared codebase (a 10M to 100M parameter GPT trained on a small corpus), so each notebook implements the idea, trains it against the baseline, and shows what changed. Detailed analysis with a hint of mechanistic interpretability is provided along with the code. It builds on the components in [deep_learning](https://github.com/nveshaan/deep_learning).

> For a better experience with notebooks, it is recommended to view the repository at
> https://nbviewer.org/github/nveshaan/nano_llm/tree/main/

> Everything is sized for a 24 GB Apple silicon Mac (PyTorch `mps`, MLX where useful). The list keeps one representative per idea rather than every variant. Some effects only appear at scale, so notebooks say plainly when a small-scale result may not transfer.

## Foundations

- [ ] Tokenization: BPE from scratch
- [ ] Baseline GPT & Training Loop: data packing, bf16, gradient accumulation, clipping, checkpointing
- [ ] Sampling: temperature, top-k, top-p, min-p
- [ ] Evaluation: perplexity, calibration

## Architecture

**Core Block**
- [ ] RoPE
- [ ] RMSNorm & Pre-Norm vs Post-Norm
- [ ] SwiGLU
- [ ] Manifold-Constrained Hyper-Connections (mHC)

**Attention**
- [ ] GQA
- [ ] MLA: Multi-Head Latent Attention
- [ ] Sliding Window Attention & Attention Sinks
- [ ] Sparse Attention: learned indexer (DeepSeek Sparse Attention)

**Linear & Recurrent**
- [ ] Selective SSM (Mamba)
- [ ] Gated DeltaNet
- [ ] Hybrid: linear layers interleaved with full attention

**Sparsity & Memory**
- [ ] MoE: top-k routing and load balancing
- [ ] Engram: conditional memory via n-gram lookup

**Looped Models**
- [ ] Looped Transformer: shared middle block
- [ ] Adaptive Depth: halting

**Objectives & Paradigms**
- [ ] Multi-Token Prediction
- [ ] Masked Diffusion LM (LLaDA)

## Pretraining

- [ ] Optimizers: AdamW vs Muon
- [ ] Schedules: Cosine vs Warmup-Stable-Decay
- [ ] Scaling Laws: fit your own Chinchilla curves
- [ ] Data: deduplication and quality filtering

## Post-Training

- [ ] SFT & Chat Templates
- [ ] DPO
- [ ] GRPO
- [ ] LoRA
- [ ] Knowledge Distillation
- [ ] Chain-of-Thought
- [ ] Test-Time Scaling: best-of-N, self-consistency
- [ ] Latent Reasoning

## Inference

- [ ] KV Cache
- [ ] Speculative Decoding: draft model
- [ ] Weight Quantization: GPTQ

## Applications

- [ ] Retrieval-Augmented Generation
- [ ] Tool Use & Agent Loops

<!--
baseline - karpathy's nanogpt/nanochat, raschka's build a llm from scratch + llm architecture gallery, andrej's tokenizer video
speedruns - keller jordan's modded-nanogpt (optimizer and architecture benchmark)
arch - deepseek-v4 (2606.19348), qwen3.8-next (2608.30320), kimi linear (2510.26692), minimax sparse attention (2606.13392), engram (2601.07372), mamba, gated deltanet
arch (late 2026) - deepseek-v4.1 tech report, attention residuals (2603.15031), raschka's gallery for glm-5.4, inkling 2, dory, qwen4
loops - huginn (2502.05171), ouro (2510.25741), loopformer (2602.11451), parcae (2604.12946), closing the loop (2610.00673), iso-depth scaling (2604.21106), looped latent attention (2607.15456), loopmtp (2608.03624), looped diffusion (2605.26106)
optim - muon, muon+ (2602.21545), soap/muon at scale (2607.20548)
precision - nvfp4 pretraining (2509.25149)
rl - deepseekmath/r1 (grpo), dapo, gspo, berkeley rl-for-post-training lecture
agentic - summarization-based context management (2510.06727)
diffusion - llada, diffusiongemma (2608.00146), fast-dllm
inference - eagle-3, dflash (2602.06036), kivi, snapkv
-->
