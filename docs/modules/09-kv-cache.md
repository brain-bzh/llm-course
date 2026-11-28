# Module 9 — KV-cached decoding

## Purpose

Derive the repeated work in naive autoregressive generation, remove it without
changing model outputs, and understand the new memory-bandwidth bottleneck that
the optimization creates.

The intuition follows
[KV Cache Explained Intuitively](https://medium.com/@saad.ahmed1926q/kv-cache-explained-intuitively-2b425a36dfc7):
past tokens do not change when a new token is appended, so their keys and
values should not be recomputed. This module makes that intuition precise in
shapes, bytes and correctness tests.

## Learning goals

By the end of the module, students should be able to:

- distinguish prefill from decode;
- explain why K and V are reusable but a new Q is still required;
- derive KV-cache shapes and byte cost for MHA, MQA and GQA;
- explain what MLA caches instead of K and V, and why it is a trained design;
- explain why cached decode often becomes memory-bandwidth-bound;
- handle position offsets, masks and maximum context correctly;
- design an equivalence test for cached and uncached logits;
- benchmark time to first token separately from per-token decode latency.

## Autoregressive generation without a cache

Given a prompt \(x_{1:P}\), the model predicts \(x_{P+1}\), appends it, then
runs again on \(x_{1:P+1}\). If the full prefix is passed on every step, layer
\(\ell\) repeatedly computes

\[
K^{(\ell)}_{1:t} = H^{(\ell)}_{1:t}W_K^{(\ell)},
\qquad
V^{(\ell)}_{1:t} = H^{(\ell)}_{1:t}W_V^{(\ell)}
\]

for tokens whose hidden states were already processed in previous steps.

Causality gives the key invariant: appending token \(x_{t+1}\) cannot change
the layer outputs, keys or values at positions \(1,\ldots,t\). The new token
may attend to the past; the past may not attend to the new token.

Therefore the model can store old K/V tensors once and compute only the new
token's projections at the next decode step. To emit \(n\) tokens after a prompt
of length \(P\), naive decoding pushes
\(\sum_{i=1}^{n}(P+i-1) \approx nP + n^2/2\) token-positions through every
layer, whereas cached decoding projects each token once: \(P + (n - 1)\)
positions (for \(P = 512, n = 512\), roughly \(393{,}000\) vs \(1{,}023\)
positions).

<div class="formula-highlight" markdown>

<span style="font-size: 1.3em; font-weight: 700;">Cache past keys and values: less repeated computation, more memory to manage.</span>

</div>

## Two phases with different shapes

<figure markdown="span">
  ![Prompt prefill builds the cache and samples y1; decoding y1 updates the cache and samples y2.](../assets/figures/serving-prefill-decode.svg){ loading=lazy }
  <figcaption>Prefill produces the first output token; each later decode step processes the previous output.</figcaption>
</figure>

### Prefill

The prompt of \(P\) tokens is processed together.

- query length: \(P\);
- key/value length: \(P\);
- large matrix multiplications and a triangular attention pattern;
- creates the initial KV cache;
- usually compute-intensive for substantial prompts.

### Decode

One new token is processed at a time.

- query length: 1 per active sequence;
- key/value length: current context \(T\);
- computes one new K and V per layer and appends them;
- reads all visible cached K/V for attention;
- often bandwidth-bound because matrices are skinny and model/cache bytes must
  be read for very little new-token work.

Prefill's final prompt-position logits produce the first sampled output token
$y_1$. The next model call consumes $y_1$, appends its K/V and produces logits
for $y_2$. This difference is why a user sees an initial pause followed by a stream of
tokens. The corresponding metrics are time to first token (TTFT) and inter-token
latency (ITL), or its reciprocal tokens/s for one request.

## Cached attention, one layer

At decode step \(t\), let the new hidden state be
\(h_t \in \mathbb{R}^{B\times1\times d}\). Compute

\[
q_t = h_t W_Q, \qquad k_t = h_t W_K, \qquad v_t = h_t W_V.
\]

Append the new entries:

\[
K_{1:t} = \mathrm{concat}(K_{1:t-1}, k_t),
\qquad
V_{1:t} = \mathrm{concat}(V_{1:t-1}, v_t).
\]

Then calculate only the new output row:

\[
o_t = \mathrm{softmax}\left(
\frac{q_t K_{1:t}^{\top}}{\sqrt{d_h}}
\right)V_{1:t}.
\]

The attention score for one head has shape \(B\times1\times T\), not
\(B\times T\times T\). The cache avoids recomputing old projections and old
query outputs. It does not make attention independent of context length: each
new query still reads and scores visible keys.

<figure markdown="span">
  ![Past key-value projections remain in a layer-local cache. The new token produces one query, key and value; its key and value append to the cache while the query scans all visible cached positions.](../assets/figures/kv-cache-decode.svg){ loading=lazy }
  <figcaption>One decode step appends one K/V pair per layer and computes only the newest attention row.</figcaption>
</figure>

<figure markdown="span">
  ![Each Transformer layer retains keys and values for the cached token positions.](../assets/figures/kv-cache-layers.svg){ loading=lazy }
  <figcaption>Each request has logically separate K and V state at every layer.</figcaption>
</figure>

## Cache shape and memory

Let:

- \(B\): active sequences;
- \(L\): layers;
- \(T\): cached tokens per sequence;
- \(H_{kv}\): key/value heads;
- \(d_h\): head dimension;
- \(b\): bytes per cache element.

K and V at one layer have shape

\[
B \times H_{kv} \times T \times d_h.
\]

The total cache is therefore

\[
M_{KV} = 2LBH_{kv}Td_hb,
\]

where the factor 2 represents K and V.

### Worked example — MHA

For a Llama-2-7B-shaped configuration with \(L=32\), \(H_{kv}=32\),
\(d_h=128\), BF16 (2 bytes), and one sequence:

\[
\text{bytes/token}
= 2 \times 32 \times 32 \times 128 \times 2
= 524{,}288 \text{ bytes}
\]

or 0.5 MiB per cached token. A 4096-token context needs 2 GiB of KV
cache for one sequence, before allocator/block overhead. Sixteen concurrent
requests at \(T=4096\) require 32 GiB of KV state alone—more than the
~14 GiB of BF16 model weights.

This calculation explains why the cache, rather than the model weights, can
limit serving concurrency.

## Cache layout choices

Because the output length is unknown in advance, how a growing cache is
allocated matters as much as its raw byte count. A simple educational cache can
preallocate

```text
[batch, layers, kv_heads, max_context, head_dim]
```

or keep one K/V tensor per layer. Production kernels often prefer different
orders for contiguous head/token access and vectorized loads.

<figure markdown="span">
  ![Concatenation copies the cache into a larger buffer each step, preallocation reserves idle capacity up front, and paged attention allocates fixed-size blocks on demand through a block table.](../assets/figures/kv-cache-allocation.svg){ loading=lazy }
  <figcaption>Three allocation strategies for a growing KV cache; paged attention is developed in Module 10.</figcaption>
</figure>

### Append with concatenation

- simplest to understand;
- repeatedly allocates and copies growing tensors;
- obscures the intended benefit in a benchmark.

### Preallocated contiguous cache

- write K/V into position `cache_position`;
- avoids repeated reallocation;
- reserves the maximum length up front;
- wastes capacity when request lengths vary.

### Paged cache

- allocates fixed-size token blocks on demand;
- maps logical positions through a block table;
- reduces external fragmentation and leaves slack only in the last block;
- requires specialized attention kernels and a cache manager.

Paged allocation is a serving-system topic (Module 10); the mathematical K/V
values remain the same.

## Why cached decode is often bandwidth-bound

Prefill processes \(P\) tokens at once, reusing the model weights across all
\(P\) tokens in dense matrix-matrix products (high arithmetic intensity,
compute-bound). Decode produces only one new token per sequence, turning those
operations into skinny vector-matrix products while still reading:

- a large fraction of the model weights;
- all visible KV entries for each active sequence;
- small new-token activations.

\[
t_{\text{decode}} \gtrsim \frac{\text{weight bytes read} + \text{KV bytes read}}{BW_{\text{effective}}}
\]

Increasing the batch of concurrent sequences increases weight reuse and
throughput, but also consumes more KV memory and may worsen latency. Shrinking
per-token KV bytes therefore helps twice: it raises **concurrency** (capacity)
and reduces **bytes moved per decode step** (speed).

This is the serving trade-off developed in Module 10:

```text
larger active batch
  → better weight reuse and throughput
  → more cache residency and scheduling delay
  → potentially worse per-request latency
```

## MHA, MQA and GQA

The number of query heads does not determine cache size; the number of KV heads
does.

| Attention type | Query heads | KV heads | Relative KV bytes |
| --- | ---: | ---: | ---: |
| Multi-head attention (MHA) | \(H_q\) | \(H_q\) | \(1\) |
| Grouped-query attention (GQA) | \(H_q\) | \(H_{kv}<H_q\) | \(H_{kv}/H_q\) |
| Multi-query attention (MQA) | \(H_q\) | 1 | \(1/H_q\) |

Queries remain separate, but several query heads share the same K/V head. This
reduces cache capacity and bandwidth, with a possible quality trade-off that is
decided during model design/training. Converting an already trained MHA model
to MQA by reshaping tensors is not generally equivalent.

<figure markdown="span">
  ![Four query heads use four KV heads in MHA, two in GQA, and one in MQA.](../assets/figures/mha-gqa-mqa.svg){ loading=lazy }
  <figcaption>Fewer stored KV heads reduce cache size while query heads remain distinct.</figcaption>
</figure>

### Example

If \(H_q=32\):

- MHA with 32 KV heads uses the full cache above;
- GQA with 8 KV heads uses one quarter as many KV bytes;
- MQA with 1 KV head uses one thirty-second as many.

## Multi-head latent attention (MLA)

GQA and MQA shrink the cache by sharing K/V heads, and at \(H_{kv}=1\) every
query head reads the same keys and values. Multi-head latent attention, introduced
with [DeepSeek-V2](https://arxiv.org/abs/2405.04434), moves along a different
axis: it keeps a distinct key and value for every head, but makes all of them
linear readouts of one small latent per token, and caches the latent instead
of K and V.

<figure markdown="span">
  ![Layer input x_t projects into a shared latent c_t and a RoPE positional key k^R_t, which are cached per token. Per-head content keys and values are linear readouts of c_t and are not cached.](../assets/figures/mla-latent-cache.svg){ loading=lazy }
  <figcaption>MLA caches only the shared latent \(c_t\) and positional key \(k^R_t\) (\(d_c + d_R\) elements per token and layer).</figcaption>
</figure>

For a layer input \(x_t\) and head \(i\):

\[
c_t = W^{DKV}x_t,\qquad
k^C_{t,i} = W^{UK}_i c_t,\qquad
v_{t,i} = W^{UV}_i c_t,\qquad
k^R_t = \operatorname{RoPE}\!\left(W^{KR}x_t\right).
\]

Only two things are stored per token and layer:

- the shared latent \(c_t\), of width \(d_c \ll H d_h\);
- a small positional key \(k^R_t\), of width \(d_R\), shared by all heads.

The attention score adds a content term and a positional term:

\[
s^{(i)}_{t,j} =
\big\langle q^C_{t,i},\, W^{UK}_i c_j \big\rangle
+ \big\langle q^R_{t,i},\, k^R_j \big\rangle,
\qquad
o_{t,i} = \sum_{j\le t}
\operatorname{softmax}_j\!\left(\frac{s^{(i)}_{t,j}}{\sqrt{d_h+d_R}}\right)
W^{UV}_i c_j .
\]

**Why position is separate.** RoPE rotates a key by an angle that depends on
its position. Applied to \(W^{UK}_i c_j\), that rotation would sit between the
query and \(W^{UK}_i\), and the content path would no longer be a fixed linear
map of the latent. MLA therefore rotates only the small key \(k^R_j\) and
leaves the content path position-free.

**No K/V is rebuilt at decode.** Because
\(\langle q, W^{UK}_i c_j\rangle = \langle W^{UK\top}_i q, c_j\rangle\), the one
new query is projected down to width \(d_c\) and scored against the cached
latents directly. \(W^{UV}_i\) folds into the output projection in the same
way, since
\(\sum_j a_j W^{UV}_i c_j = W^{UV}_i \sum_j a_j c_j\).

### What each design caches

Write \(e\) for the elements cached per token and per layer, so that
\(M = L\,B\,T\,e\,b\).

| Design | Cached per token and layer | \(e\) | Example \(e\) | One request, \(T=4096\) |
| --- | --- | ---: | ---: | ---: |
| MHA | K/V pair per head | \(2H_qd_h\) | 8192 | 2 GiB |
| GQA | K/V pair per KV head | \(2H_{kv}d_h\) | 2048 | 512 MiB |
| MLA | latent + positional key | \(d_c+d_R\) | 576 | 144 MiB |
| MQA | one K/V pair | \(2d_h\) | 256 | 64 MiB |

The example uses \(L=32\), \(H_q=32\), \(d_h=128\) and BF16, GQA with
\(H_{kv}=8\), and MLA with \(d_c=4d_h=512\) and \(d_R=d_h/2=64\), the ratios
used by DeepSeek-V2. At these ratios MLA costs as much as GQA with 2.25 KV
heads, while each head still has its own keys and values.

!!! warning "A different design, not an exact compression"
    MLA cannot be applied exactly to an arbitrary pretrained MHA model: generic
    per-head K and V are not linear readouts of one \(d_c\)-wide latent. Like
    GQA's sharing pattern, the latent is part of the architecture and is
    trained in.

## Position and mask correctness

When the model receives \(N_{\text{new}}\) new tokens after \(T\) cached tokens
(0-indexed), their positions continue at \(T,\ldots,T+N_{\text{new}}-1\)—they
never restart at zero. Learned absolute embeddings and RoPE must use this cache
offset, and the attention mask must take rows \(T,\ldots,T+N_{\text{new}}-1\) of
the full causal matrix across all \(T+N_{\text{new}}\) key columns.

<figure markdown="span">
  ![7 by 7 causal matrix where T=4 positions are cached and 3 new queries use rows T through T+2 across all T+3 columns.](../assets/figures/kv-cache-mask-offset.svg){ loading=lazy }
  <figcaption>With \(T\) cached tokens, new queries use rows \(T,\ldots,T+N_{\text{new}}-1\) of the causal mask across all \(T+N_{\text{new}}\) keys.</figcaption>
</figure>

!!! tip "Interactive KV Cache & Chunked Prefill Lab"
    Step through naive decoding, standard prefill + decode, and chunked prefill
    with a live causal attention mask, position offsets, and an interactive
    0-based mask-bug toggle. Compare MHA, GQA-8, MLA, and MQA memory footprints,
    then switch tabs to explore PagedAttention, continuous batching, and
    TTFT/ITL operating curves.

    [:material-play-circle-outline: Launch KV Cache & Serving Lab](../demos/continuous-batching.html#kv-cache){ .md-button .md-button--primary target="_blank" }

For a single unpadded sequence, a new query at the end may attend to every
cached key, so no triangular mask is needed inside the \(1\times T\) row.
Batched variable-length sequences still need metadata or masks that prevent:

- one sequence attending to another sequence's cache;
- attention to uninitialized capacity;
- attention past a sliding-window boundary;
- padding from being treated as real context.

When a rolling context drops old tokens, learned absolute positions and RoPE
semantics require an explicit policy. Cropping the cache and resetting positions
is not automatically equivalent to running the model on the cropped text.

## What the cache must represent

A cache entry is valid only for a particular:

- model and exact weights;
- layer and attention layout;
- input token prefix;
- position-encoding state;
- adapter/LoRA selection, when applicable;
- dtype and possibly quantization scheme.

Editing an earlier token invalidates all downstream K/V because its change can
alter later hidden states. Appending preserves the cache; modifying the middle
does not.

Beam search or branching generation can share the common-prefix blocks, then
fork cache ownership when hypotheses diverge. Copying the entire prefix for
every branch is correct but memory-inefficient.

## Correctness before speed

For a fixed prompt and model in evaluation mode:

1. run an uncached forward pass on the full prompt and record final-position
   logits at every generated step;
2. prefill the cache on the same prompt;
3. decode one token at a time with explicit position offsets;
4. compare cached and uncached logits, not only sampled token IDs;
5. feed a prompt in **two chunks**: a wrong causal mask offset passes every
   single-token decode step and fails here;
6. repeat across multiple lengths, batch sizes and cache boundaries.

Use greedy decoding for the end-to-end token test. Its tokens should agree when
the winning logit remains stable; near ties can change the argmax even when
logits are within tolerance. Stochastic sampling can also diverge after tiny
floating-point differences even when both paths are correct.

Test these failure-prone cases:

- one-token prompt;
- prompt exactly at one cache block or allocation boundary;
- variable-length batch;
- maximum context length;
- context overflow policy;
- cache reset followed by a new request;
- shared prefix followed by divergent suffixes.

State numerical tolerances by dtype. Bitwise identity is not guaranteed when
the cached path changes kernel shape or reduction order.

## Benchmark prefill and decode separately

Warm up the model and report:

| Measurement | Fix | Vary |
| --- | --- | --- |
| prefill latency | batch, output length | prompt length |
| decode ITL | prompt/cache length, batch | generated position |
| single-request tokens/s | prompt and output length | cached vs uncached |
| cache memory | model, dtype | batch and context length |
| throughput | workload distribution | active sequences |

Do not report only end-to-end average tokens/s. A faster long generation can
still have worse TTFT, and a short prompt can hide the cache benefit.

## In-class investigation

### Part A — hand trace

For the sequence `the cat sat` and one attention head:

1. mark which Q/K/V vectors are computed during prefill;
2. append `down` and mark the newly computed vectors;
3. identify every cached vector read for the new attention row;
4. explain why old output rows are unnecessary for next-token prediction.

### Part B — memory calculator

Compute bytes/token, bytes/request and maximum theoretical concurrent requests
for four attention layouts: MHA, GQA with 8 KV heads, MQA, and MLA with
\(d_c=4d_h\), \(d_R=d_h/2\). Reserve model
weights and a declared workspace margin before dividing remaining VRAM.

### Part C — scaling curves

Plot:

- TTFT versus prompt length;
- ITL versus cached context length;
- peak memory versus batch × context;
- cached/uncached speedup versus generated length.

Explain each curve from the work and bytes moved, not only from measurements.

## Exit ticket

1. Why can past K/V be reused after appending a token?
2. Why is only the new query needed during decode?
3. Which dimension makes MQA's cache smaller than MHA's, and what does MLA
   store instead of K and V?
4. Why does KV caching trade compute for memory rather than make decoding free?
5. What positional bug occurs if every decode token is assigned position zero?

## Expected output

A cached decoder whose logits match the uncached reference within tolerance,
plus a report separating prefill latency, decode ITL, cache memory and
cached-versus-uncached throughput across context lengths.

## References

- [KV Cache Explained Intuitively](https://medium.com/@saad.ahmed1926q/kv-cache-explained-intuitively-2b425a36dfc7)
  — accessible progression from causal attention to cache reuse;
- [Fast Transformer Decoding: One Write-Head is All You Need](https://arxiv.org/abs/1911.02150)
  — multi-query attention and decode bandwidth;
- [GQA: Training Generalized Multi-Query Transformer Models](https://arxiv.org/abs/2305.13245)
  — grouped-query attention as the intermediate design;
- [DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model](https://arxiv.org/abs/2405.04434)
  — multi-head latent attention: a cached low-rank latent with decoupled RoPE;
- [Continuous batching from first principles](https://huggingface.co/blog/continuous_batching)
  — visual connection from KV caching to multi-request serving.

---

[:material-file-pdf-box: View Lecture Slides (PDF)](../slides/09-kv-cache.pdf){ .md-button target="_blank" }
[:material-play-circle-outline: KV Cache & Serving Lab](../demos/continuous-batching.html#kv-cache){ .md-button target="_blank" }
[:material-code-tags: Practical Companion Guide](../companion/09-kv-cache.md){ .md-button .md-button--primary }

