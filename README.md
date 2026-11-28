# Nano LLM

This repo contains a checklist of modern LLM techniques implemented from first principles, at small scale. Every technique is a switch on one shared codebase (a 10M to 100M parameter GPT trained on a small corpus), so each notebook implements the idea, trains it against the baseline, and shows what changed. Detailed analysis with a hint of mechanistic interpretability is provided along with the code. It builds on the components in [deep_learning](https://github.com/nveshaan/deep_learning) and pairs with [foundation_models](https://github.com/nveshaan/foundation_models), where pretrained models are analysed rather than built.

> For a better experience with notebooks, it is recommended to view the repository at
> https://nbviewer.org/github/nveshaan/nano_llm/tree/main/

> Everything is sized for a 24 GB Apple silicon Mac (PyTorch `mps`, MLX where useful). Some effects only appear at scale, so notebooks say plainly when a small-scale result may not transfer. Items marked *(concept)* are explained or simulated rather than trained, because they need real hardware.

## Foundations

**Pipeline**
- [ ] Tokenization: BPE from scratch
- [ ] Baseline GPT
- [ ] Data Loading & Packing
- [ ] Training Loop: bf16, gradient accumulation, checkpointing
- [ ] Sampling: temperature, top-k, top-p, min-p
- [ ] Evaluation: perplexity, calibration

## Architecture

**Positional Encodings**
- [ ] RoPE
- [ ] ALiBi
- [ ] Context Extension: NTK-aware scaling, YaRN
- [ ] NoPE & Hybrid Position Schemes

**Normalization & Residuals**
- [ ] RMSNorm
- [ ] Pre-Norm vs Post-Norm
- [ ] QK-Norm
- [ ] Hyper-Connections & Manifold-Constrained Hyper-Connections (mHC)
- [ ] Gated Multi-Branch Residuals

**Feed-Forward**
- [ ] SwiGLU & GLU Variants

**Attention Variants**
- [ ] MQA & GQA
- [ ] MLA: Multi-Head Latent Attention
- [ ] Sliding Window & Global Attention
- [ ] Attention Sinks
- [ ] Gated Attention
- [ ] Cross-Layer KV Sharing

**Sparse Attention**
- [ ] NSA: Native Sparse Attention
- [ ] MoBA: Mixture of Block Attention
- [ ] Learned Indexer Sparse Attention (DeepSeek Sparse Attention)
- [ ] Compressed Attention (CSA / HCA, DeepSeek-V4)
- [ ] Block-Sparse Attention co-designed with GQA (MiniMax Sparse Attention)

**Linear & Recurrent**
- [ ] Linear Attention
- [ ] Selective SSM (Mamba)
- [ ] Gated DeltaNet
- [ ] Kimi Delta Attention
- [ ] Hybrids: linear/recurrent layers interleaved with full attention (3:1)

**Sparsity & Memory**
- [ ] MoE: top-k routing, load balancing, shared and fine-grained experts
- [ ] Hash Routing
- [ ] Engram: conditional memory via n-gram lookup
- [ ] N-gram Embeddings

**Depth & Objectives**
- [ ] Multi-Token Prediction
- [ ] Looped / Recurrent-Depth Transformers (Huginn, Ouro)
- [ ] Encode-Think-Decode: looping selected layers of a pretrained model

**Alternative Paradigms**
- [ ] Masked Diffusion LM (LLaDA)
- [ ] Block Diffusion
- [ ] Byte-Level Models

## Pretraining

**Optimizers**
- [ ] AdamW
- [ ] Muon
- [ ] Muon Variants: NorMuon, Muon+, MuonClip
- [ ] SOAP

**Schedules & Hyperparameters**
- [ ] Cosine vs Warmup-Stable-Decay
- [ ] Learning Rate & Batch Size Scaling
- [ ] muP

**Precision**
- [ ] Mixed Precision: bf16, FP8 *(concept)*
- [ ] Microscaling Formats: MXFP4, NVFP4 (simulated)
- [ ] Quantization-Aware Training

**Stability**
- [ ] Z-Loss
- [ ] Logit Soft-Capping
- [ ] Loss Spikes & Gradient Clipping

**Data**
- [ ] Deduplication
- [ ] Quality Filtering
- [ ] Synthetic Data & Rephrasing
- [ ] Curriculum & Annealing

**Scaling**
- [ ] Scaling Laws: fit your own Chinchilla curves
- [ ] Overtraining & Token-to-Parameter Ratios
- [ ] MoE Sparsity Scaling

**Systems**
- [ ] Online Softmax & Tiled Attention (FlashAttention)
- [ ] Gradient Checkpointing
- [ ] DDP, FSDP, Tensor / Pipeline / Expert Parallelism *(concept)*

## Post-Training

**Supervised**
- [ ] SFT & Chat Templates

**Preference Optimization**
- [ ] Reward Models
- [ ] RLHF with PPO
- [ ] DPO
- [ ] IPO, KTO, SimPO

**RL with Verifiable Rewards**
- [ ] GRPO
- [ ] Dr. GRPO
- [ ] DAPO: clip-higher, dynamic sampling, token-level loss
- [ ] GSPO: sequence-level ratios
- [ ] CISPO

**Agentic RL**
- [ ] Multi-Turn Tool-Use RL
- [ ] Turn-Level Credit Assignment
- [ ] Context Management: summarization-based RL beyond the context window

**Distillation & Adaptation**
- [ ] Knowledge Distillation
- [ ] LoRA, QLoRA, DoRA
- [ ] Model Merging

**Reasoning**
- [ ] Chain-of-Thought
- [ ] Self-Consistency & Best-of-N
- [ ] Process Reward Models
- [ ] Budget Forcing & Test-Time Scaling
- [ ] Latent Reasoning

## Inference

**Decoding**
- [ ] KV Cache
- [ ] Paged KV Cache
- [ ] Prefix Caching
- [ ] Continuous Batching *(concept)*
- [ ] Constrained & Structured Decoding

**Speculative Decoding**
- [ ] Draft-Model Speculation
- [ ] Medusa
- [ ] EAGLE-3
- [ ] Native MTP Drafting
- [ ] DFlash: parallel block drafting from target hidden states

**Compression**
- [ ] Weight Quantization: GPTQ, AWQ
- [ ] FP4 Inference: NVFP4 (simulated)
- [ ] KV Cache Quantization
- [ ] KV Cache Eviction
- [ ] Training for KV Compressibility

**Diffusion Decoding**
- [ ] Parallel Unmasking & Confidence-Based Decoding
- [ ] Block-Wise KV Cache for Diffusion LMs

## Systems

**Applications**
- [ ] Retrieval-Augmented Generation
- [ ] Tool Use & Agent Loops
- [ ] Vision-Language: LLaVA-style projector

**Evaluation**
- [ ] Benchmarks & Contamination
- [ ] Long-Context: needle-in-a-haystack
- [ ] LLM-as-Judge

<!--
baseline - karpathy's nanogpt/nanochat, raschka's build a llm from scratch + llm architecture gallery, andrej's tokenizer video
speedruns - keller jordan's modded-nanogpt (optimizer and architecture benchmark)
arch - deepseek-v4 (2606.19348), qwen3.8-next (2608.30320), kimi linear (2510.26692), minimax sparse attention (2606.13392), engram (2601.07372), mamba, gated deltanet
loops - huginn (2502.05171), ouro (2510.25741)
optim - muon, muon+ (2602.21545), soap/muon at scale (2607.20548)
precision - nvfp4 pretraining (2509.25149)
rl - deepseekmath/r1 (grpo), dapo, gspo, berkeley rl-for-post-training lecture
agentic - summarization-based context management (2510.06727)
diffusion - llada, diffusiongemma (2608.00146), fast-dllm
inference - eagle-3, dflash (2602.06036), kivi, snapkv
-->
