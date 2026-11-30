# Module 8 — More Axes of Parallelism

## Purpose

Propose and test a feasible multidimensional parallelization strategy from model size,
context length, batch target, expert sparsity, and physical cluster topology.

Context parallelism (CP), pipeline parallelism (PP), expert parallelism (EP),
data parallelism (DP/FSDP), and tensor parallelism (TP) each target different
scaling bottlenecks—parameter capacity, activation memory, context length,
or compute throughput. Crucially, they exhibit wildly different communication
volumes, collective patterns, and network latency sensitivities.

The main reference is the
[Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook),
extended here with expert parallelism and explicit assumptions for mapping process groups onto hardware.

---

## Learning goals

By the end of the module, students should be able to:

- distinguish sequence parallelism from context parallelism;
- explain why attention makes sequence sharding non-local and trace ring attention with online softmax;
- explain causal load imbalance and zig-zag sequence placement;
- derive pipeline bubble ratios and activation-memory trade-offs for AFAB and 1F1B;
- trace Expert Parallelism (EP) token routing and All-to-All communication volumes;
- count devices from independent rank axes and distinguish subdivisions of DP;
- defend a network placement using payload, frequency, overlap, and measured bandwidth.

---

## Two different sequence-axis ideas

The terminology is overloaded, so this course uses a strict distinction:

| Technique | Where sequence is sharded | Main purpose |
| :--- | :--- | :--- |
| **Sequence parallelism (SP)** | Only operations outside TP regions, such as normalization and residual/dropout | Remove replicated activation residency created by TP |
| **Context parallelism (CP)** | Through the full Transformer layer, including attention | Make very long sequences fit in VRAM and divide their quadratic compute |

SP is a direct companion to tensor parallelism within a TP group. CP is an
orthogonal parallel axis used when the sequence length $T$ (e.g. 32k–1M tokens)
exceeds single-device memory.

---

## Ring attention for context parallelism

LayerNorm, RMSNorm, and MLP projections act independently on each token. If
a sequence is partitioned across $N_{cp}$ context-parallel ranks, each rank holds $T/N_{cp}$
tokens and evaluates these operations locally without communication.

Attention is different: token $i$ must attend to all preceding keys and values
$j \le i$. After sequence sharding, each rank holds local queries $Q_r$ but only
a subset of keys and values $(K_r, V_r)$.

In **ring attention**, ranks form a logical communication ring:

1. Each rank issues an asynchronous non-blocking send of its local $(K, V)$ chunk
   to rank $r+1$, and receives the chunk from rank $r-1$.
2. Concurrently, the rank computes scaled dot-product attention between its local
   queries $Q_r$ and its current $(K, V)$ chunk.
3. The running attention output and normalization factors are updated on the fly
   using the online softmax formula:
   
   $$m_{\text{new}} = \max(m_{\text{prev}}, m_{\text{curr}}), \quad l_{\text{new}} = e^{m_{\text{prev}} - m_{\text{new}}} l_{\text{prev}} + e^{m_{\text{curr}} - m_{\text{new}}} l_{\text{curr}}.$$
4. Repeat for $N_{cp}-1$ shifts until all KV blocks have circulated.

### Causal load imbalance & zig-zag placement

In causal language modeling, tokens only attend to past positions. Contiguous
chunking ($[0, T/N_{cp})$ on rank 0, $[T/N_{cp}, 2T/N_{cp})$ on rank 1, etc.) leaves rank 0
processing fewer valid key blocks than rank $N_{cp}-1$. The imbalance depends on
which masked blocks the kernel skips and whether transfers overlap compute.

**Zig-zag placement** distributes paired non-contiguous sub-chunks across ranks
(e.g., assigning chunk $i$ and chunk $2N_{cp} - 1 - i$ to the same rank), balancing ideal valid-pair counts for equally sized chunks. Runtime also
depends on kernel efficiency and communication.

<figure markdown="span">
  ![Eight sequence chunks mapped contiguously and in early-late pairs across four GPUs, with their illustrative causal tile counts.](../assets/figures/cp-causal-pairing.svg){ loading=lazy }
  <figcaption>Paired chunks balance valid causal tiles in this equal-chunk example.</figcaption>
</figure>

Counting each diagonal tile as one, contiguous assignments have 3, 7, 11 and
15 valid tiles per rank; the paired assignments have 9 each. This is a count of
potential non-masked tiles, not a timing prediction; diagonal work, kernel
skipping, packing and communication affect runtime.

For a simple forward ring with $N_{cp}$ ranks, local batch $B$, sequence length $T$,
KV width $H_{kv}d_h$ and $b$ bytes per element, $N_{cp}-1$ full-block sends per rank
move approximately $(N_{cp}-1)2B(T/N_{cp})H_{kv}d_hb$ bytes per rank. This counts K and V,
and assumes equal chunks without causal communication skipping. Backward and
weight-gradient synchronization add communication; overlap and topology govern
the exposed cost. See the [Megatron Core context-parallel guide](https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/features/context_parallel.html).

---

## Expert Parallelism (EP)

In Mixture of Experts (MoE) models, dense MLP layers are replaced with $E$
sparsely activated experts. Each token is dynamically routed by a gating network
to its top-$k$ experts ($k \ll E$), and only the selected experts' outputs are
combined using routing weights:

$$y(x) = \sum_{e \in \operatorname{top-}k(x)} p_e(x)\,\operatorname{MLP}_e(x).$$

Total parameters scale with $E$, while active compute per token scales only with
top-$k$.

<figure markdown="span">
  ![Left: a large dense MLP processes every token. Right: a Mixture of Experts router activates only top-k experts out of E and combines them with routing weights.](../assets/figures/moe-dense-vs-routed.svg){ loading=lazy }
  <figcaption>MoE architecture: a top-k router activates a sparse subset of expert MLPs per token.</figcaption>
</figure>

**Expert Parallelism (EP)** shards the $E$ expert networks across $N_{ep}$ devices:
each rank hosts $E / N_{ep}$ experts. Compared with naively replicating all
experts on every GPU, splitting experts across GPUs halves expert memory per
device (for $N_{ep}=2$) and concentrates routed tokens into larger, higher-utilization
expert GEMMs—at the cost of All-to-All dispatch and return communication.
Uneven routing can overload one rank; capacity limits or balancing policies
change both runtime and model behavior. Shared attention weights are not divided
by EP merely because experts are.

<figure markdown="span">
  ![Left: two GPUs replicate both E0 and E1 with local top-1 routing and batch size 1 per expert. Right: GPU 0 owns E0 and GPU 1 owns E1, exchanging remote tokens via All-to-All so each expert processes a balanced batch of 2 tokens.](../assets/figures/ep-replicated-vs-split.svg){ loading=lazy }
  <figcaption>Replicated experts vs. Expert Parallelism on two GPUs under balanced top-1 routing.</figcaption>
</figure>

This illustrates the forward dispatch. After expert computation, outputs return
to their source ranks and are restored to token order. With top-$k$, a token can
have several assignments and its expert outputs are combined using routing weights.

### Token routing and All-to-All communication

Because tokens in a batch on rank $r$ may be assigned to experts located on any
other rank, EP requires an **All-to-All** collective:

```
[Tokens on Rank 0..R-1] ──(Gate & Dispatch)──> [All-to-All] ──> [Local Experts compute]
                                                                     │
[Returned Hidden States] <──(Combine Weights)── <─── [All-to-All] ───┘
```

1. **Dispatch All-to-All:** Every rank packs tokens destined for remote experts
   and executes `all_to_all_single`, receiving tokens routed to its local experts.
2. **Local Computation:** Each rank processes incoming tokens through its assigned
   expert MLPs.
3. **Combine All-to-All:** Hidden state activations are transmitted back to their
   originating ranks via a second `all_to_all_single` collective and linearly
   weighted by the gate softmax probabilities.

### EP communication volume

Let $n$ be the number of source tokens owned by a rank, $k$ the selected experts
per token, $d$ the hidden width, and $b$ the bytes per activation element.
Dispatch plus combine has payload approximately $2n k d b$ in forward; backward
adds approximately the same again. Local routes do not use the network. With
uniform routing across $N_{ep}$ ranks, a simple estimate multiplies by
$1-1/N_{ep}$. Declare the token layout before setting $n$: TP/SP can change whether
tokens are replicated or partitioned. Metadata, padding, skew, and protocol
traffic are additional costs.

### Load balancing and capacity

An overloaded expert makes its rank a straggler; underfilled experts may run
small, inefficient matrix multiplications. Monitor tokens per expert and rank,
max-to-mean load, dispatch/combine time, and any dropped-token rate. Balancing
can use auxiliary router losses or other routing policies. Capacity limits,
padding and optional token dropping can bound or regularize shapes, but affect
memory, compute, and potentially model behavior. See the
[Megatron Core MoE guide](https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/features/moe.html).

---

## Pipeline parallelism (PP)

Pipeline parallelism partitions the model *by depth*: layers $1 \dots L$ are
divided across $N_{pp}$ sequential stages. Running a single full batch ($M=1$)
through the pipeline leaves stages idle for half the time on two stages;
splitting the batch into $M$ micro-batches shrinks the proportion of idle bubble
slots, and interleaving forward and backward passes (1F1B) releases activations
earlier.

<figure markdown="span">
  ![Two pipeline stages comparing Naive (M=1, 50% idle), AFAB (M=3, 25% idle, shorter makespan), and 1F1B (M=3, 25% idle, earlier B0) on a shared time axis.](../assets/figures/pp-schedules-comparison.svg){ loading=lazy }
  <figcaption>Comparing Naive, AFAB, and 1F1B schedules on two stages for the same total batch size.</figcaption>
</figure>

### All-forward-all-backward (AFAB / GPipe)

All $M$ micro-batches execute forward through the pipeline before backward
starts. Each micro-batch then traverses the stages in reverse depth order; the
order of micro-batches is schedule-dependent.

- **Bubble fraction:** $F_{\text{bubble}} = \frac{N_{pp} - 1}{M + N_{pp} - 1}$. Under balanced stage times and negligible communication, $F_{\text{bubble}}<0.1$
  requires $M>9(N_{pp}-1)$. At $N_{pp}=4,M=16$, the fraction is $3/19\approx15.8\%$.
- **Activation residency:** Stage 1 must hold activations for all $M$ micro-batches
  in memory until backward begins, causing severe activation memory spikes.

### One-forward-one-backward (1F1B)

After a stage-dependent warmup, each stage alternates executing
one forward micro-batch and one backward micro-batch:

- Frees activations immediately after each backward micro-step.
- Reduces the number of outstanding micro-batch activations to roughly the
  pipeline depth in the standard non-interleaved schedule. It does not guarantee
  that a model fits: weights, buffers, and activation sizes still matter.
- Has the same ideal bubble fraction as AFAB under the balanced schedule model,
  while reducing activation residency.

### Interleaved and zero-bubble schedules

Interleaved 1F1B assigns multiple non-consecutive virtual stages to each
physical device (e.g. device 0 runs layers 1–4 and 17–20). In an ideal balanced model, $v$ virtual stages can reduce the bubble term
roughly by $v$, while introducing more boundary transfers. Actual benefit depends
on schedule constraints, micro-batch count, stage balance, and communication.

### Communication at a stage boundary

For a boundary activation of shape $B\times T\times d$ with $b$ bytes
per element, one forward activation and one backward gradient transfer about
$2BTdb$ bytes per micro-batch across that boundary, assuming matching
dtypes and shapes. Link bandwidth, latency, stage imbalance and overlap control
how much transfer is visible in step time. More micro-batches mean more messages;
total bytes also depend on the global batch and schedule.

### Interactive pipeline schedule simulator

To explore how these pipeline schedules behave under different numbers of stages ($N_{pp}$; $p$ in the simulator) and micro-batches ($M$; $m$ in the simulator), launch the dedicated interactive simulator:

!!! tip "Interactive Visualization Lab"
    Experiment with Naive, GPipe / AFAB, 1F1B, and Interleaved 1F1B schedules in a visual step-by-step simulator. Distinguish idle/useful ratio $r=(N_{pp}-1)/M$ from idle/total fraction $r/(1+r)$, track activation memory accumulation across GPUs, and watch peer-to-peer tensor transfers along stage boundaries.

    [:material-play-circle-outline: Launch Pipeline Parallelism Simulator](../demos/pipeline-parallelism.html){ .md-button .md-button--primary target="_blank" }

---

## Composition: layouts and network speed

A rank layout is a tensor of device coordinates $(dp, tp, cp, pp)$, where a
process group holds all ranks that vary along a single axis. For example, with
$W=8$ GPUs across two 4-GPU nodes ($N_{dp}=4$, $N_{tp}=2$, $N_{cp}=N_{pp}=1$),
adjacent GPUs inside each node form TP pairs while corresponding ranks across
pairs form DP groups—and FSDP or EP subdivide $N_{dp}$ without adding devices:

<figure markdown="span">
  ![Two 4-GPU nodes with TP pairs inside each node and a DP group {0, 2, 4, 6} spanning nodes. FSDP and EP subdivide N_dp without multiplying the device count.](../assets/figures/parallelism-mesh-subgroups.svg){ loading=lazy }
  <figcaption>An 8-GPU device mesh (N_dp=4, N_tp=2) showing how TP stays intra-node while FSDP and EP reuse N_dp.</figcaption>
</figure>

The same logical tensor can be mapped differently to physical GPUs, changing which
links carry each collective. GPU links inside a node typically have different
bandwidth and latency from the inter-node fabric; actual topology and achieved
transfer rates matter.

### Map communication to the network

There is no universally optimal nesting of PP, DP, FSDP, EP, TP, and CP.
Place the chattiest, most latency-sensitive groups on the fastest fabric
according to the exposed communication on their critical path:

<figure markdown="span">
  ![Hardware interconnect hierarchy mapping TP and CP to intra-node NVLink, EP to fast scale-up domains, and PP, DP, and FSDP to inter-node InfiniBand or RoCE.](../assets/figures/parallelism-interconnect-hierarchy.svg){ loading=lazy }
  <figcaption>Mapping parallelism dimensions from fastest intra-node interconnects to inter-node fabrics.</figcaption>
</figure>

| Group | Main transfer | Placement question |
| --- | --- | --- |
| PP | Boundary activations and their gradients per micro-batch | Can transfer finish before the next stage needs it? |
| DP | Gradient buckets, normally once per optimizer update with accumulation | How much reduction remains after backward finishes? |
| FSDP | Parameter gathers and gradient reduce-scatter | Do gathering and prefetch fit the bandwidth and memory budget? |
| TP | Frequent activation collectives inside each layer | Are local matrix products large enough to amortize collective latency? |
| CP | KV blocks and attention-gradient exchanges | Can attention compute hide transfers at this context length? |
| EP | Routed-token dispatch and combine | Does the fabric support the routing pattern without one rank becoming a straggler? |

TP often benefits from the fastest local fabric; that is a starting hypothesis,
not an NVLink-only restriction or a universal eight-device limit. PP can reduce
the volume crossing a slower link, but its boundaries can still stall. DDP
bucket overlap hides some communication only when sufficient compute is available.
Measure achieved bandwidth and exposed time rather than dividing by an advertised
aggregate link rate and declaring the result optimal.

For an ideal ring all-reduce of payload $S$ bytes over $W$ ranks, bytes **sent per
rank** are $2(W-1)S/W$. This excludes received bytes and latency. A parameter
count becomes a payload only after specifying precision and sharding. For FSDP,
also specify how often weights are resharded and whether gradients synchronize
on each micro-batch; “three times parameters per optimizer step” is not universal.

<div class="formula-highlight" markdown>

<span style="font-weight: 700;">GPU layout and communication speed dictates how to compose the parallel dimensions.</span>

</div>

## Compose the parallel dimensions

For this course's balanced teaching layout, define independent coordinates:

$$W=N_{dp}\times N_{tp}\times N_{cp}\times N_{pp}.$$

Here \(W\) is the total world size. In Modules 5–6 data parallelism is the only
axis, so there \(W=N_{dp}\).

- $N_{pp}$: pipeline stages;
- $N_{tp}$: tensor-parallel degree;
- $N_{cp}$: context-parallel degree;
- $N_{dp}$: total data-parallel degree, counting independent micro-batches.

**FSDP is a state-sharding choice within $N_{dp}$.** Let $N_{fsdp}$ divide $N_{dp}$. There are
$N_{dp}/N_{fsdp}$ replica groups, each sharding state over $N_{fsdp}$ ranks. Ordinary DDP has $N_{fsdp}=1$;
full sharding across the whole DP group has $N_{fsdp}=N_{dp}$. Do not multiply by $N_{fsdp}$ again.

**EP can subdivide $N_{dp}$.** In the simple MoE layout used here, $N_{ep}$ divides $N_{dp}$:
experts are distributed across $N_{ep}$ ranks and each expert has $N_{dp}/N_{ep}$ replicas.
Shared and expert parameters have different synchronization groups. Do not
multiply the device count by $N_{ep}$ again. Production layouts can use different
expert TP degrees or fold axes differently; derive their rank groups explicitly.
See [Megatron's parallel configuration](https://docs.nvidia.com/megatron-core/developer-guide/latest/apidocs/core/core.model_parallel_config.html).

!!! tip "Interactive Visualization Lab"
    Compose TP, CP, EP, PP, and DP on a modelled multi-node cluster. The composer maps every rank to a physical GPU, draws each process group, flags groups that cross the inter-node network, and estimates per-GPU memory, per-axis communication, and step time. Reorder the axes to see why TP usually sits innermost and PP outermost.

    [:material-play-circle-outline: Launch Parallelism Composer](../demos/parallelism-composer.html){ .md-button .md-button--primary target="_blank" }

The companion calculator supports either FSDP or EP under these assumptions.
It rejects combined EP/FSDP layouts rather than guessing the expert shard groups.
For micro-batch size $B$ and $M$ micro-batches per update (the pipeline's $M$;
without a pipeline this is the accumulation count $K$ of Module 2):

$$\text{global tokens/update}=B\,T\,M\,N_{dp}.$$

Neither CP nor TP creates extra training examples.

### Persistent state is not peak memory

For a declared mixed-precision AdamW layout, count parameter copies, gradients,
two moments, and any master weights separately. DDP replicates these states.
FSDP shards persistent state but temporarily materializes larger parameter units.
EP distributes expert parameters while shared layers remain replicated over EP.

Add activation residency, gathered weights, collective buffers, allocator reserve,
and the largest-stage imbalance before testing whether a run fits. The calculator
reports **average persistent state per rank**, not peak VRAM or a fit guarantee.

## Strategy playbook and case studies

Follow the cheapest parallel axis that removes the binding constraint, then
measure exposed communication and step time:

<figure markdown="span">
  ![Four-step parallelism decision flowchart: 1. Fits on 1 GPU -> DDP; 2. State OOM -> FSDP or EP; 3. Activations or wide layers OOM -> CP or intra-node TP; 4. Exceeds 1 node -> TP inside node plus PP across nodes plus DP/FSDP.](../assets/figures/parallelism-decision-playbook.svg){ loading=lazy }
  <figcaption>Step-by-step decision playbook for choosing a multidimensional parallelism layout.</figcaption>
</figure>

### Case A — model fits, short context, 64 devices

Start with $N_{dp}=64$ and the other independent degrees at one. Compare strong
scaling at fixed global batch with weak scaling at fixed local batch. DDP can
still be communication-bound; a model fitting on one GPU does not ensure speedup.

### Case B — 512 devices, dense model

One candidate is $N_{tp}=8,N_{pp}=4,N_{dp}=16,N_{cp}=1$, with $N_{fsdp}=16$ for state sharding. It uses
512 devices, not 8192. Compare another layout at the same global token budget.
Neither the device identity nor static-state estimate proves memory fit.

### Case C — long-context training on 32 devices

One candidate is $N_{cp}=8,N_{tp}=4,N_{dp}=N_{pp}=1$. CP divides token activations and attention
work, but adds per-layer communication. Estimate training activations and
backward state; an inference KV-cache formula alone is not a training-memory budget.

### Case D — four experts within a data-parallel group

For $N_{dp}=4,N_{tp}=2,N_{pp}=N_{cp}=1$, the world contains eight devices. Choosing $N_{ep}=4$ still
uses eight devices. Each expert-TP rank holds a slice of one expert, while
shared attention parameters remain replicated across the four EP ranks.

## In-class investigation

1. For $N_{pp}=4,M=16$, calculate idle/total fraction and idle/useful ratio. Find the
   smallest integer $M$ giving an ideal bubble below 10%. Compare AFAB and 1F1B
   activation residency in the [simulator](../demos/pipeline-parallelism.html).
2. Trace four ranks and eight equally sized causal context chunks. Pair early
   and late chunks and explain which imbalance the pairing addresses.
3. For $n=8192,d=4096,k=2,b=2,N_{ep}=8$, estimate EP dispatch/combine payload for
   forward and backward. State the routing and token-ownership assumptions.
4. Draw the rank coordinates for Case D. Identify which parameters EP distributes
   and which it replicates. Explain why multiplying by EP again is incorrect.
5. Propose two placements across eight 8-GPU nodes. Mark transfers crossing nodes,
   specify a bandwidth measurement, and state what evidence would reject your choice.
   Use the [parallelism composer](../demos/parallelism-composer.html){ target="_blank" }
   to check which groups cross nodes, then say which of its assumptions you would
   test first.

## Exit ticket

1. Which dimensions create new examples in the global batch?
2. Why can identical device counts have different persistent memory per rank?
3. When can pipeline transfers or DP reductions remain exposed?
4. Why does expert routing imbalance affect both memory and throughput?
5. Which omitted memory terms must be measured before claiming a model fits?

---

## References

- [The Ultra-Scale Playbook — Context Parallelism](https://huggingface.co/spaces/nanotron/ultrascale-playbook#context-parallelism)
  — ring attention, causal balancing, and scaling results;
- [The Ultra-Scale Playbook — Pipeline Parallelism](https://huggingface.co/spaces/nanotron/ultrascale-playbook#pipeline-parallelism)
  — AFAB, 1F1B, interleaving, and bubble analysis;
- [The Ultra-Scale Playbook — Finding the Best Training Configuration](https://huggingface.co/spaces/nanotron/ultrascale-playbook#finding-the-best-training-configuration)
  — multidimensional selection workflow;
- [The Ultimate MoE Training Handbook](https://huggingface.co/spaces/huggingface/moe-blogpost)
  — expert parallelism, All-to-All communication, routing mechanisms, and Megatron-LM configurations;
- [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)
  — DualPipe overlapping schedule and multi-node EP/TP architecture;
- [Megatron-LM: Training Multi-Billion Parameter Language Models](https://arxiv.org/abs/1909.08053)
  — foundational tensor and pipeline parallelism derivations.

---

[:material-file-pdf-box: View Lecture Slides (PDF)](../slides/08-context-pipeline.pdf){ .md-button target="_blank" }
[:material-play-circle-outline: Pipeline Simulator](../demos/pipeline-parallelism.html){ .md-button target="_blank" }
[:material-play-circle-outline: Parallelism Composer](../demos/parallelism-composer.html){ .md-button target="_blank" }
[:material-code-tags: Practical Companion Guide](../companion/08-context-pipeline.md){ .md-button .md-button--primary }
