# Module 11 — Frontier architectures: reading a 2026 model config

## Purpose

Use the course's cost models to inspect two real 2026 open-weight architectures
directly from their `config.json`:

- **Mistral Large 4** (October 2026, 1T total / 52B active): sparse attention in
  every layer, with indexer reuse and cross-layer KV sharing;
- **GLM-5.3-Flash** (August 2026, 320B total / 18B active): a 3:1 hybrid where
  three of every four layers are linear-recurrent and the remaining layers are
  sparse.

Both target a context window of \(2^{20} = 1{,}048{,}576\) tokens. Because
Mixture of Experts (Module 8) already made the MLP sparse, **attention** is what
hits the wall at long context—in two distinct ways:

1. **Training bottleneck:** quadratic \(\mathcal{O}(T^2)\) attention compute
   overtakes the active MoE MLP;
2. **Inference bottleneck:** per-request KV-cache memory and decode HBM traffic
   grow linearly with \(T\).

Each exotic key in a frontier `config.json` attacks one of these two walls—and
exposes a new bottleneck right behind it.

!!! note "Session 27 · no required lab"
    This is a lecture with an optional pen-and-paper exercise and adds no coding
    assignment or report. Serving schedulers and speculative decoding follow in
    [Module 10](10-serving.md) (Session 28).

## Learning goals

By the end of the session, students should be able to:

- explain why sparse MoE models hit the \(\mathcal{O}(T^2)\) attention training
  wall earlier than dense models, and why MLA fixes decode memory rather than
  training FLOPs;
- contrast **DeepSeek Sparse Attention (DSA)** and **chunk-wise Kimi Delta
  Attention (KDA)** as two ways to break the training attention wall;
- compute per-token KV-cache bytes, decode HBM read traffic, fixed recurrent
  state, and the cache–state crossover from a real `config.json`;
- identify the **next bottleneck** each optimization exposes (the
  \(\mathcal{O}(T)\) indexer scan in Mistral Large 4; the fixed FP32 state floor
  and lossy recall in GLM-5.3-Flash).

---

## 1. Open two real configs & name the two walls

If you open the published `config.json` of **Mistral Large 4** or
**GLM-5.3-Flash**, half the attention fields did not exist in GPT-2 (Module 1):

| Field (`config.json`) | Mistral Large 4 (1T / 52B) | GLM-5.3-Flash (320B / 18B) |
| --- | --- | --- |
| `hidden_size`, `num_hidden_layers` | 6144, 72 | 4096, 45 |
| `max_position_embeddings` | 1,048,576 (\(2^{20}\)) | 1,048,576 (\(2^{20}\)) |
| Attention layer pattern | 72 × MLA + DSA | 34 × KDA + 11 × MLA + DSA (`KKKD`) |
| `kv_lora_rank` / `qk_rope_head_dim` | 512 / 64 (1 in 4 layers NoPE) | 512 / 0 (all 11 layers NoPE) |
| Indexer (`index_n_heads`, `dim`, `topk`) | 32, 128, 2048 · 44 `full`, 28 `shared` | 32, 128, 2048 · 11 `full`, pooled ×4 |
| Cross-layer KV sharing | 9 late NoPE layers read layer 35 | none |
| Linear state (KDA) | — | 64 heads × \(128\times128\) (FP32) |
| MoE (routed / active / shared) | 128 / 4 / 1 (\(d_{ff}=6144\)) | 288 / 8 / 1 (\(d_{ff}=2048\)) |

<figure markdown="span">
  ![Layer-by-layer attention pattern for Mistral Large 4 and GLM-5.3-Flash. Mistral Large 4 has 72 MLA+DSA layers, 44 with their own indexer and 9 late layers reusing layer 35's KV cache. GLM-5.3-Flash alternates three KDA recurrent layers and one MLA+DSA layer.](../assets/figures/frontier-layer-patterns.svg){ loading=lazy }
  <figcaption>Layer patterns read directly from each model's <code>config.json</code>.</figcaption>
</figure>

Why do both configs look so different from a standard Transformer? Because MoE
already decoupled parameter capacity from MLP FLOPs, leaving **two walls** at
\(T = 2^{20}\):

1. **The training wall (compute, Modules 4 & 8).** In Mistral Large 4, five
   active SwiGLU experts (4 routed + 1 shared) cost a fixed
   \(2\times 5\times 3\times 6144^2 \approx 1.13\text{ GFLOPs}\) per token per
   layer in forward. Dense causal attention grows linearly per token
   (\(\mathcal{O}(T^2)\) over the sequence): it overtakes the entire active MoE
   MLP around **\(T \approx 55\text{k}\)** and reaches **\(21.5\text{ GFLOPs}\)**
   (\(19\times\) the MLP) at \(T = 1\text{M}\).
2. **The inference wall (memory & bandwidth, Module 9).** For one decode step of
   one request at cached length \(T\), the bytes read from HBM are roughly

\[
\underbrace{\frac{\text{weights}_{\text{active}}}{B_{\text{eff}}}}_{\text{amortized over the batch}}
\;+\;
\underbrace{L_{\text{attn}}\;T\;e\;b}_{\text{KV cache, per request}}
\;+\;
\underbrace{\text{state}}_{\text{fixed, per request}} ,
\]

with \(e\) elements cached per token and layer. Batching amortizes active
weights (partly under MoE), while the cache belongs to **one** request. Even a
7B-scale GQA-8 model (32 layers, 8 KV heads of width 128, BF16) needs
128 KiB/token—**128 GiB for a single 1M-token request**.

<div class="formula-highlight" markdown>

<span style="font-size: 1.3em; font-weight: 700;">Two walls at 1M tokens: quadratic attention in training, per-request state in decode. Every fix moves the bottleneck.</span>

</div>

---

## 2. Bottleneck 1 — Training: breaking \(\mathcal{O}(T^2)\) attention

<figure markdown="span">
  ![Left: forward GFLOPs per token per layer vs context length from 4k to 1M for Mistral Large 4 shapes. Dense attention crosses the active MoE MLP at ~55k and reaches 19x MLP at 1M, while DSA stays much lower and KDA stays flat. Right: DSA scans in FP8 then attends to top-2048; KDA splits sequences into parallel GEMM chunks linked by a fixed state.](../assets/figures/frontier-training-flops.svg){ loading=lazy }
  <figcaption>Left: why sparse MoE makes dense attention dominate training early. Right: the two routes used by Mistral Large 4 and GLM-5.3-Flash.</figcaption>
</figure>

### First, why MLA alone does not fix training

Module 9 introduced multi-head latent attention (MLA), which caches one compact
latent \(c_t\in\mathbb{R}^{d_c}\) (\(d_c=512\)) per token and layer. During
**decode**, MLA folds \(W^{UK}\) into the query and reads only \(c_t\) from HBM.
During **training** (and prefill), however, folding \(W^{UK}\) would widen the
attention dot product from \(d_h\) to \(d_c=512\), *increasing* FLOPs. Training
therefore expands \(c_t \to K, V\) and runs standard FlashAttention—which is
still \(\mathcal{O}(T^2)\). MLA solves the **inference** cache wall; breaking
the **training** wall requires changing which positions attend to which.

### Route 1 — DeepSeek Sparse Attention (DSA): scan cheaply, attend to top-\(k\)

Introduced in [DeepSeek-V3.2](https://arxiv.org/abs/2512.02556) and used in all
72 layers of **Mistral Large 4** (plus the 11 attention layers of
**GLM-5.3-Flash**), DSA puts a lightweight **lightning indexer** in front of
MLA. For query position \(t\) and each earlier position \(s\), \(H^I\) small
indexer heads score relevance:

\[
I_{t,s}=\sum_{j=1}^{H^I} w_{t,j}\,\operatorname{ReLU}\!\left(q^{I}_{t,j}\cdot k^{I}_{s}\right),
\qquad
\mathcal{S}_t=\operatorname{top-}k_s\;I_{t,s},
\qquad
o_t=\operatorname{Attn}\!\big(q_t,\{c_s: s\in\mathcal{S}_t\}\big).
\]

Both models use \(H^I=32\) indexer heads of width \(128\) and \(k=2048\).

- **Core attention caps at \(\mathcal{O}(Tk)\).** For any sequence beyond 2k
  tokens, full MLA attention stays flat at about \(0.084\text{ GFLOPs}\)/token
  per layer in Mistral Large 4.
- **Why the remaining \(\mathcal{O}(T^2)\) indexer still wins:** an indexer pair
  does only \(32\times 128 \approx 4\text{k}\) multiply–adds—about **\(5\times\)
  fewer FLOPs** than unabsorbed training FlashAttention (and **~\(17\times\)
  fewer** than absorbed decode MLA)—and runs in **FP8**. Sharing the indexer
  across 28 of Mistral Large 4's 72 layers lowers the average indexer cost
  further to ~\(2.7\text{ GFLOPs}\)/token in FP8 at 1M.

!!! warning "DSA is trained in, not toggled on"
    In DeepSeek-V3.2, a dense warmup first trains the indexer to match dense
    attention distributions, and then the full model continues training with
    top-\(k\) selection. Switching on top-\(k\) pruning in an arbitrary dense
    checkpoint breaks quality.

### Route 2 — Kimi Delta Attention (KDA): linear \(\mathcal{O}(T)\) chunked training

Introduced in [Kimi Linear](https://arxiv.org/abs/2510.26692) and used in 34 of
**GLM-5.3-Flash**'s 45 layers (three of every four), KDA replaces softmax
attention with a gated delta-rule recurrence maintaining one matrix state
\(S_t\in\mathbb{R}^{d_k\times d_v}\) per head:

\[
S_t=\big(I-\beta_t\,k_tk_t^{\top}\big)\operatorname{Diag}(\alpha_t)\,S_{t-1}
+\beta_t\,k_t v_t^{\top},
\qquad
o_t=S_t^{\top}q_t .
\]

- \(\alpha_t\in(0,1)^{d_k}\) is a per-channel forget gate (Gated DeltaNet uses a
  scalar per head); \(\beta_t\) is a write strength that erases the old value
  stored along \(k_t\) before writing \(v_t\).
- **How it stays fast on GPUs during training:** naive RNNs (Module 1) step one
  token at a time and starve Tensor Cores (Module 4). KDA splits the sequence
  into fixed chunks: **within each chunk**, updates turn into parallel GEMMs,
  while **across chunks** only the state \(S\) is passed forward. Training
  compute is \(\mathcal{O}(T)\)—completely flat per token.
- **The training & quality trade-off:** Context Parallelism (Module 8) can no
  longer ring-pass K/V blocks on KDA layers; it must pass recurrent states
  across ranks. And because a fixed \(d_k\times d_v\) matrix is **lossy
  memory**, GLM-5.3-Flash keeps **11 sparse MLA layers** (one in four) for exact
  retrieval of arbitrary past tokens.

---

## 3. Bottleneck 2 — Inference: per-request decode memory & traffic

<figure markdown="span">
  ![Left: log-log chart of per-request memory vs context length from 1k to 1M comparing 7B GQA-8, Mistral Large 4, and GLM-5.3-Flash, highlighting the 136 MiB fixed floor and ~11k state-equals-cache crossover. Right: linear bar chart of decode reads per token at 1M showing dense MLA at 76.1 GB, Mistral Large 4's indexer scan dropping from 10.0 GB to 6.1 GB with sharing while sparse attention is only 0.17 GB, and GLM-5.3-Flash at 0.41 GB + 0.14 GB state.](../assets/figures/frontier-inference-tradeoff.svg){ loading=lazy }
  <figcaption>Left: cache vs. fixed-state memory crossover. Right: how DSA shifts Mistral Large 4's decode traffic from attention onto the indexer scan.</figcaption>
</figure>

### Common foundation: MLA with and without RoPE

At decode time, HBM bandwidth dominates. Both architectures therefore run MLA
with **weight absorption** (Module 9), streaming only the compressed latent
\(c_t\) (\(d_c=512\)) plus any decoupled positional key \(k_t^R\):

| Layer type | \(d_c\) | \(d_R\) | Cached elements |
| --- | ---: | ---: | ---: |
| Mistral Large 4, RoPE layers (54 of 72) | 512 | 64 | 576 |
| Mistral Large 4, NoPE layers (18 of 72, 1 in 4) | 512 | 0 | 512 *(padded to 576 in uniform pages)* |
| GLM-5.3-Flash, all 11 MLA layers (NoPE) | 512 | 0 | 512 |

**Why NoPE works:** when neighboring layers already encode sequence order
(RoPE layers in Mistral Large 4, or KDA recurrence in GLM-5.3-Flash), attention
layers need no rotary embeddings—removing \(d_R\) and eliminating RoPE
extrapolation at 1M tokens.

### Route 1 in decode: Mistral Large 4 — when the indexer becomes the bottleneck

Using BF16 uniform 576-element latent pages (vLLM's layout) and FP8 indexer keys
(128 B + 4 B scale = 132 B):

\[
\underbrace{63\times 576\times 2}_{72{,}576\ \text{B latent}}
+\underbrace{44\times 132}_{5{,}808\ \text{B indexer}}
=78{,}384\ \text{B}\approx\mathbf{76.5\ \text{KiB per token}}.
\]

*(Packing the 9 KV-owning NoPE layers unpadded at 512 elements saves only
1.1 KiB/token, or 1.5%; with an FP8 latent cache, vLLM reports 47,136 B/token.)*
At \(T=2^{20}\), one request still occupies **76.5 GiB** in BF16—MLA and sharing
shrink the constant factor, not the \(\mathcal{O}(T)\) growth.

Now check **decode HBM traffic per token** for one request at \(T = 2^{20}\):

| Term (per request, \(T=2^{20}\)) | Bytes read | What it tells us |
| --- | ---: | --- |
| Dense MLA without DSA (63 latent tables) | 76.1 GB | Intractable per token |
| Sparse MLA attention (\(72\times 2048\times 1152\)) | **0.17 GB** | DSA crushes attention reads |
| Indexer scan if all 72 layers owned one | 10.0 GB | **New dominant per-request term** |
| Indexer scan with 44 owned (28 `shared`) | **6.1 GB** | What `indexer_types: shared` cuts |
| Active weights (FP8), shared across the batch | ~52 GB | Amortized by batching |

This explains **both** sharing fields in Mistral Large 4's `config.json`:

- **Indexer sharing (`indexer_types`, 28 `shared` layers)** reuses the
  **top-2048 selection** of the previous `full` layer (while keeping its own
  queries and latents). It directly attacks the dominant **indexer scan**,
  cutting it from 10.0 GB to 6.1 GB and saving 28 layers of indexer keys.
- **Cross-layer KV sharing (`kv_source_layers`)** reuses the **cache** itself:
  nine late NoPE layers (39, 43, …, 71) write no latent and attend over layer
  35's cache (also NoPE), cutting latent memory by 12.5% independently of
  indexer sharing.

??? info "Optional depth: How Mistral Large 4 almost wasn't a DSA model (the checkpoint surgery)"
    Mistral Large 4 did **not** begin pretraining as a DSA architecture. Its
    [technical report](https://www.alphaxiv.org/abs/2611.mistral-large-4)
    documents how an early efficiency stack failed on agentic tasks—and how
    **checkpoint surgery** produced the exact quirks visible in `config.json`:

    1. **The original 16× KV-compression stack (no DSA).** To shrink KV cache
       by \(16\times\) over full attention, pretraining started with three
       stacked tricks: **3:1 Sliding Window Attention (SWA)** (512-token window,
       RoPE) alternating with NoPE global layers; **Cross-Layer Attention
       sharing (CLA)** (every second global layer reused the previous global
       layer's KV); and **YOCO** (second-half global layers 39, 43, …, 71
       reused the halfway anchor at **layer 35**, also giving \(1.7\times\)
       faster two-stage prefill at 1M).
    2. **The hidden "agentic penalty."** Pretraining perplexity and MMLU Redux
       looked completely normal. Only intermediate SFT cooldowns on long-horizon
       agentic benchmarks (**SWE-bench Verified**, **BrowseComp**) exposed a
       sharp regression: SWE-bench fell progressively from full attention →
       SWA → CLA, even at identical validation perplexity.
    3. **Model surgery on the end-of-Phase-1 checkpoint.** Rather than
       restarting 1T pretraining from scratch, Mistral modified the checkpoint
       before Phase 2 (then trained for ~2/3 of Phase 2 + midtraining):
       - **Removed SWA:** opened all 512-token windows to full context, adding
         learnable frequencies (**LeRoPE**) and per-head query scaling
         (**SSMax**). Probes at 32k later confirmed converted layers placed
         ~55% of attention mass past 512 tokens (vs. 67% for native global
         layers).
       - **Removed CLA:** copied KV-producer weights from the adjacent global
         layer so those layers gained independent KV caches.
       - **Kept YOCO (layer 35 → 39, 43, …, 71):** removing YOCO across half the
         network disrupted loss far more and scored *worse* under the available
         recovery budget (\(8\times 10^{23}\) FLOPs test)—which is why those
         exact 9 layers still read layer 35's KV in the shipped config.
    4. **Retrofitting DSA—and why indexer sharing starts at L16.** Undoing SWA
       and CLA restored agentic quality but gave up the \(16\times\) efficiency
       win. Mistral therefore adapted the converted full-attention checkpoint to
       **DSA** (\(k=2048\)) in two stages: **Stage 1** (~15.1B tokens, frozen
       main model, KL-distilling the indexers) and **Stage 2** (~198B tokens,
       joint sparse training with LM + auxiliary KL loss). Cross-layer analysis
       showed that the **former SWA layers** inside each 3-layer group from
       **layer 16 onward** still had highly similar attention patterns—so each
       group shares a single indexer (the 28 `shared` layers in `config.json`).

    **Course lesson:** language-modeling perplexity can hide long-horizon
    architectural regressions, and real frontier configs often carry the
    historical fingerprints of mid-run engineering interventions.

### Route 2 in decode: GLM-5.3-Flash — cache shrinkage vs. fixed-state floor

GLM-5.3-Flash keeps MLA+DSA in only 11 of its 45 layers (with NoPE, \(d_R=0\)):

\[
\text{growing cache: }\;
\underbrace{11\times 512\times 2}_{11{,}264\ \text{B}}
+\underbrace{11\times 132}_{1{,}452\ \text{B}}
=12{,}716\ \text{B}\approx\mathbf{12.4\ \text{KiB per token}},
\]

in exchange for a **fixed per-request KDA state** in FP32:

\[
\text{fixed state: }\;
34\ \text{layers}\times 64\times 128\times 128\times 4\ \text{B}
=\mathbf{136\ \text{MiB}} \quad (+\approx 5\ \text{MiB conv cache}).
\]

With only 11 indexers, each scoring pools of 4 tokens (`index_kpool: 4`, read
from the config and Transformers code), the 1M-token decode scan drops to
\(11\times (2^{20}/4)\times 132 \approx 0.38\text{ GB}\) (+ 0.03 GB sparse
attention + 0.14 GB KDA state).

**The crossover.** The fixed state equals the growing cache at

\[
T^{*} = \frac{136\ \text{MiB}}{12{,}716\ \text{B/token}} \approx \mathbf{11\text{k tokens}}.
\]

| Context \(T\) | Mistral Large 4 | GLM-5.3-Flash (cache + state) | Ratio |
| ---: | ---: | ---: | ---: |
| 4k | 0.30 GiB | 0.18 GiB | \(1.6\times\) |
| 32k | 2.4 GiB | 0.52 GiB | \(4.6\times\) |
| 128k | 9.6 GiB | 1.7 GiB | \(5.7\times\) |
| 1M | 76.5 GiB | 12.5 GiB | \(6.1\times\) |

Below ~11k tokens, GLM-5.3-Flash's per-request footprint is mostly fixed state:
short-prompt, high-concurrency chat gains far less than the 1M-token headline
suggests. How serving engines schedule short vs. long requests under finite GPU
memory is the focus of **Session 28** ([Module 10](10-serving.md)).

---

## 4. Side-by-side synthesis: two bottlenecks, two routes

| | Mistral Large 4 | GLM-5.3-Flash |
| --- | --- | --- |
| **Core bet** | Every layer sparse; share selections & caches | 3 of 4 layers recurrent; 1 of 4 sparse |
| **Training fix** | DSA: \(\mathcal{O}(Tk)\) attn + cheap FP8 indexer (2-stage training) | KDA: \(\mathcal{O}(T)\) chunk-wise GEMMs in 34 layers + DSA in 11 |
| **Inference fix** | MLA (576 elems) + 28 shared indexers + 9 shared KV layers | NoPE MLA in 11 layers (12.4 KiB/tok) + 4-token pooled indexers |
| **Next bottleneck exposed** | **6.1 GB** per-request indexer scan & **76.5 GiB** \(\mathcal{O}(T)\) cache at 1M | **136 MiB** fixed state floor (11k crossover), state-passing CP, lossy recall |
| **What evidence to ask for** | Decode ITL vs. context length up to 1M (is the indexer scan hidden?) | Multi-needle / multi-hop retrieval vs. an all-attention baseline |

!!! note "Other keys you will see in the full `config.json`"
    Real frontier configs also tune non-attention bottlenecks—for example,
    **MoE granularity** (Mistral's 4 large experts vs. GLM's 8 finer experts,
    trading All-to-All overlap from Module 8 against routing flexibility),
    **multi-token prediction (`MTP`)** heads (reusable for speculative decoding
    in Module 10), and **manifold-constrained hyper-connections (`mHC`)** in
    GLM-5.3-Flash (a 4-stream doubly stochastic residual that improves depth
    stability at the cost of a \(4\times\) wider residual activation). Those are
    optional reading in the references below; the two attention bottlenecks
    above drive the 1M-token story.

---

## 5. Optional exercise: audit an unseen config

The following model is **invented** for optional practice (in class if time
permits, or for self-study). Treat it like a fresh open-weight release.

| Field | Value |
| --- | --- |
| `hidden_size` | 5120 |
| `num_hidden_layers` | 48, repeating `GGGM` (`G`: gated DeltaNet, `M`: MLA) |
| MLA (`M` layers) | `kv_lora_rank` 512, `qk_rope_head_dim` 64, **dense** (no indexer) |
| Linear (`G` layers) | 40 heads, \(d_k=d_v=128\), FP32 state |
| Model size (given) | 287B total / 17.8B active (MoE: 256 routed, top-8, +1 shared) |

1. **Training bottleneck:** Why does keeping the 12 `M` layers *dense* (no DSA)
   hurt long-context training more in this 287B/17.8B MoE than in a 287B dense
   model—and what changes for Context Parallelism (Module 8) between the `G` and
   `M` layers?
2. **Inference cache:** Compute KV-cache bytes per token in BF16 (and compare
   with an all-MLA 48-layer version).
3. **Fixed state & crossover:** Compute the fixed FP32 recurrent state per
   request, the context length where cache equals state, and total per-request
   memory at \(T=128\text{k}\).
4. **Evidence:** Which two measurements or evaluations would you ask the authors
   for before trusting this architecture?

??? success "One possible answer"
    1. Because MoE activates only 17.8B parameters per token, active MLP FLOPs
       are small; the 12 dense \(\mathcal{O}(T^2)\) MLA layers therefore take a
       much larger share of training step time at 128k–1M than they would in a
       287B dense model. For Context Parallelism, the 12 `M` layers use
       Ring-style K/V block passing while the 36 `G` layers must pass recurrent
       states sequentially across CP ranks.
    2. \(12 \times (512 + 64) \times 2\ \text{B} = 13{,}824\ \text{B} = 13.5\ \text{KiB/token}\)
       (an all-MLA 48-layer model would need \(54\ \text{KiB/token}\)).
    3. Fixed state: \(36 \times 40 \times 128 \times 128 \times 4\ \text{B} = 90\ \text{MiB}\).
       Crossover: \(90\ \text{MiB} / 13.5\ \text{KiB} \approx 6.8\text{k tokens}\).
       At 128k: \(1.69\ \text{GiB}\) cache + \(0.09\ \text{GiB}\) state
       \(\approx 1.78\ \text{GiB}\) (against \(6.75\ \text{GiB}\) for all-MLA).
    4. (a) **Quality:** multi-needle and multi-hop long-context retrieval
       against an all-attention baseline trained on the same tokens (perplexity
       alone hides lossy-state failures); (b) **Systems:** measured decode ITL
       and prefill throughput across context length (4k → 128k+), since the 12
       dense MLA layers still scan \(\mathcal{O}(T)\) latents at decode and
       \(\mathcal{O}(T^2)\) in prefill.

## Exit ticket

1. Why does MLA shrink decode KV memory without removing the \(\mathcal{O}(T^2)\)
   training attention bottleneck?
2. DSA keeps an \(\mathcal{O}(T^2)\) indexer in training and an
   \(\mathcal{O}(T)\) indexer scan in decode. Why does it still pay—and how does
   Mistral Large 4 attack the scan that remains?
3. How does KDA keep \(\mathcal{O}(T)\) training fast on GPUs, and below what
   context length does GLM-5.3-Flash spend more memory on fixed state than on KV
   cache?
4. Why can GLM-5.3-Flash's 11 MLA layers be NoPE?

## Expected output

There is no required deliverable or report for this session. If you complete the
optional Model X exercise, write down the four answers above plus one sentence
per architecture stating the bottleneck it removes and the new bottleneck it
creates.

## A note on sources

Architecture fields come from the published `config.json` files. FLOPs and byte
counts are computed from them in this module. Cache sizes depend on the serving
implementation (latent dtype, indexer key format, page padding), so always state
your convention. Statements about *why* a choice was made are marked as
interpretation when no primary source gives a reason.

## References

- [Mistral Large 4 technical report](https://www.alphaxiv.org/abs/2611.mistral-large-4),
  [`config.json`](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/blob/main/config.json),
  [Hugging Face release post](https://huggingface.co/blog/mistral-large4) and
  [vLLM day-0 post](https://vllm.ai/blog/2026-10-29-mistral-large-4)
  — SWA/CLA/YOCO checkpoint surgery, two-stage DSA retrofit, indexer and KV sharing, production cache sizes;
- [GLM-5.3-Flash `config.json`](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/main/config.json),
  [Transformers model page](https://huggingface.co/docs/transformers/en/model_doc/glm5_next) and
  [Raschka (2026) — GLM-5.3-Flash architecture notes](https://sebastianraschka.com/blog/2026/glm-5-3-flash-architecture-notes.html);
- [DeepSeek-V3.2 (2025)](https://arxiv.org/abs/2512.02556)
  — DeepSeek Sparse Attention, lightning indexer, and two-stage training;
- [Kimi Linear (2025)](https://arxiv.org/abs/2510.26692) and
  [Gated Delta Networks (2024)](https://arxiv.org/abs/2412.06464)
  — Kimi Delta Attention, chunk-wise parallel training, and 3:1 NoPE MLA hybrids;
- [DeepSeek-V2 (2024)](https://arxiv.org/abs/2405.04434)
  — multi-head latent attention (Module 9);
- *Optional reading on other config fields:*
  [mHC: Manifold-Constrained Hyper-Connections (2025)](https://arxiv.org/abs/2512.24880),
  [GLM-5 technical report (2026)](https://arxiv.org/abs/2602.15763).

---

[:material-file-pdf-box: View Lecture Slides (PDF)](../slides/11-frontier-architectures.pdf){ .md-button target="_blank" }
[:material-code-tags: Optional companion material](../companion/11-frontier-architectures.md){ .md-button .md-button--primary }
