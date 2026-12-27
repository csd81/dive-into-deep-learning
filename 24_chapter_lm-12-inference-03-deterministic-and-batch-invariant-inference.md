## Deterministic and Batch-Invariant Inference <a id="sec_lm_deterministic_inference" name="sec_lm_deterministic_inference"></a>


The reader runs a prompt alone and then as one row of a batch of eight on the decoder of [A Fast Decoder on One GPU](24_chapter_lm-12-inference-01-a-fast-decoder-on-one-gpu.md#sec_lm_fast_decoder), with temperature zero and the same weights, and gets two different greedy continuations after a few dozen tokens. This is not sampling noise: there is no sampling, the seed is fixed, and nothing in the program reads a clock. The continuation is a deterministic function of the batch the request happened to share. The opening cell counts the effect over 64 prompts from the book corpus (`d2l.book_corpus`), each decoded greedily for 128 tokens alone and as a row of a batch of eight with random co-batched prompts: 49 of the 64 continuations (77 percent) diverge within 128 tokens, the median first divergence is at position 14, and the top-2 logit gap at the divergence is below the 0.012 logit units by which the batch-1 and batch-8 logits differ at the same position. The questions of this section are what in a deterministic program depends on the other rows, and what it costs to remove the dependence.

### Where the Batch Enters the Logits <a id="det-where" name="det-where"></a>

Every floating-point sum is ordered, and the order is chosen by the kernel from the shapes of its inputs. A matrix multiply with $M$ rows, $K$ inputs and $N$ outputs is tiled; the library picks a tile size and, for large $K$, a **split-K** strategy that sums the $K$ axis in several thread blocks and combines their partial sums, and the pick is a function of $M$ because $M$ is what changes the occupancy of the tile grid. A row's dot product of $K$ terms is therefore reduced in one tree when the row is alone and in a different tree when it is one of eight, and floating-point addition is not associative, so the two sums differ in their last bits. The same happens in the split-KV attention of [Decode Attention Kernels](24_chapter_lm-12-inference-02-decode-attention-kernels.md#sec_lm_decode_kernels) when its split count is chosen from the context and the batch rather than from the length alone, in the reduction of a norm over the hidden dimension, and in the output head's multiply by the vocabulary matrix. Chunked prefill adds a fourth source: a token's query is computed in a step of $T = 7$ or $T = 64$ tokens instead of the whole prompt, so even a single request is batched differently from itself.

The perturbation is small and its size is computable. For a dot product of $K$ terms in floating point with unit roundoff $\varepsilon$, two summation orders differ by at most about $K \varepsilon \max\_i \lvert x\_i w\_i \rvert$, the textbook bound of Higham; the classic example is that $(10^8 + 1) - 10^8 = 0$ in float32 while $(10^8 - 10^8) + 1 = 1$. On the notebook's Qwen3-0.6B runs the largest logit difference between the batch-1 and batch-8 logits at a shared prefix position is 0.012 and the median 0.003.

### Why a Small Difference Becomes a Different Token <a id="det-why" name="det-why"></a>

A greedy choice is the arg-max of the logits. Let $g\_t = z\_{(1),t} - z\_{(2),t}$ be the top-2 gap at position $t$, and let $\delta$ be the logit perturbation between two runs of the same prefix. The chosen token flips at position $t$ exactly when $g\_t$ is smaller than the perturbation; the flip changes the token fed to the next step, so from there on the two continuations are different texts and every later comparison is between unrelated prefixes. The rate of flips is therefore the probability that a near-tie falls below the perturbation: with independent gaps, a flip at step $t$ has probability $P(g\_t \lt \delta)$ and the expected position of the first flip is the inverse of that probability.

The empirical numbers make the argument quantitative. On the batch-1 reference continuations of the 64 prompts — $64 \times 128 = 8{,}192$ positions — the fraction whose top-2 gap is below the measured 0.012 is 2.4 percent. Under the independence assumption that predicts an expected first flip at $1 / 0.024 = 42$ positions and a fraction diverging within 128 tokens of $1 - (1 - 0.024)^{128} = 96$ percent. The measurement sees 77 percent diverging and a mean first-divergence position of 24 (median 14): both within a factor under two of the prediction, in the direction the clustering of near-ties implies, since a position with two plausible candidates is followed by more such positions and the flips are not independent. The mechanism check is sharper than the rate: of the 49 first divergences, 47 occur at positions where the batch-1 top-2 gap is below 0.012; the two others sit within a factor of two of the measured perturbation. The smallest case is a three-term sum in BF16: $(1.0 + 0.003) + 0.003$ is $1.0$, because $1.0 + 0.003$ rounds to $1.0$ at seven mantissa bits (the half-ulp at $1.0$ is $0.0039$), while $1.0 + (0.003 + 0.003)$ is $1.0078125$, because the two small terms first add to $0.006$, which clears the half-ulp; the difference is of the same kind as the 0.012.

### Batch-Invariant Kernels and det_mode <a id="det-kernels" name="det-kernels"></a>

Removing the dependence means removing the shape-dependent choice. Four changes do it, and the notebook wraps them in one context manager, `d2l.det_mode(token_pad=None, key_pad=None, fixed_split=256)`:

- **A fixed-tile GEMM with no split-K.** Every linear layer routes through `d2l.fixed_tile_matmul`, a Triton kernel with one tile configuration ($B\_M = 16$, $B\_N = 64$, $B\_K = 64$) whose grid covers only the output tiles and whose $K$ loop ascends in a fixed order, so every output element's sum is a fixed reduction tree independent of $M$; rows are independent, and masked padding rows never change another row's accumulation. There is no split-K and no atomic addition, so nothing about the reduction depends on the batch. `d2l.det_mode` pads the token axis to a multiple of $B\_M$ and the key axis to a multiple of the key block through `token_pad` and `key_pad`, so a decode step ($T = 1$), a chunked prefill ($T = 7$ or $64$) and a full prefill present the same shapes.
- **A fixed split size in attention.** [Decode Attention Kernels](24_chapter_lm-12-inference-02-decode-attention-kernels.md#sec_lm_decode_kernels) already fixes the split size at 256 tokens so that the split count depends on a row's `kv_len` only; `det_mode` sets `fixed_split=256` and keeps the key block fixed, so a row's attention reduction tree is the same in any batch and under any chunking of the prefill. (This is the difference between a fixed split *count*, which would change with `kv_len` and batch, and a fixed split *size*.)
- **The math attention backend** wherever no batch-invariant kernel is available, since a fused kernel may dispatch on shape; the cost is the slower explicit materialization of the probabilities.
- **The process settings** of [Section 5.8](10_chapter_builders-guide.md#sec_repro) and [Deterministic Arithmetic](10_chapter_builders-guide.md#subsec_deterministic_arithmetic): `torch.use_deterministic_algorithms(True)` and the cuBLAS workspace setting, TF32 off, and the library autotuner off, so that the tile pick is not re-chosen between calls. Atomics, autotuning and a workspace that changes between runs are the three ways nondeterminism returns beyond the batch; a seed fixes none of them.

The fixed-tile matmul is the kernel of the section, and the only code cell long enough to show: one program per output tile, a $K$ loop in ascending order, float32 accumulation, masked rows and columns.

```python
%%tab pytorch
#@save
@triton.jit
def _fixed_tile_matmul(A, B, C, M, N, K,                  # C = A @ B, A: [M, K], B: [K, N]
                       sa_m, sa_k, sb_k, sb_n, sc_m, sc_n,
                       BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m, pid_n = tl.program_id(0), tl.program_id(1)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    acc = tl.zeros([BLOCK_M, BLOCK_N], tl.float32)
    for k0 in range(0, K, BLOCK_K):                      # fixed ascending order
        ks = k0 + tl.arange(0, BLOCK_K)
        a = tl.load(A + rows[:, None] * sa_m + ks[None, :] * sa_k,
                    mask=(rows[:, None] < M) & (ks[None, :] < K), other=0.0)
        b = tl.load(B + ks[:, None] * sb_k + cols[None, :] * sb_n,
                    mask=(ks[:, None] < K) & (cols[None, :] < N), other=0.0)
        acc += tl.dot(a, b)
    tl.store(C + rows[:, None] * sc_m + cols[None, :] * sc_n,
             acc.to(C.dtype.element_ty), mask=(rows[:, None] < M) & (cols[None, :] < N))
```

**Two levels of claim, and a third.** The strong claim is **engine-internal batch invariance**: under `det_mode`, the logits are bitwise equal (`torch.equal`) at every generated position to the engine's own batch-1 run, across batch sizes, chunk sizes and co-batched requests. The weaker claim is **agreement with a float32 oracle**: the token ids equal the oracle's except at near-ties, which are counted and reported; it does not follow from the first, because a bitwise-invariant engine can still differ from an oracle by its whole numerics. A third claim — agreement between two different engines — follows from neither. The plain-PyTorch path is where the strong claim can fail: cuBLAS may pick different schedules for one shape in different streams or after autotuning, so on that path the cell names the first operation whose output differs and the notebook ships token-id equality plus the maximum logit difference, never silently loosening the test. An external `batch_invariant_ops` library swaps kernels through `torch.Library` and can supply the strong claim without the notebook's own kernel; its commit is pinned, and the fixed-tile Triton matmul remains the path that needs no package. The production comparison is vLLM's batch-invariance mode: its documentation lists compute capability 8.0 and higher (Ada and A100 both qualify), its tested-model list may omit Qwen3-0.6B, so the comparison runs on Qwen3-1.7B and the page is read at the pinned version. One consequence belongs to the next section: the verify pass of [Speculative Decoding](24_chapter_lm-12-inference-04-speculative-decoding.md#sec_lm_speculative) has $T = \gamma + 1$ tokens, a different shape from a decode row, and so a different reduction unless `det_mode` is on or the pass runs in float32.

### The Cost <a id="det-cost" name="det-cost"></a>

A fixed tile is not the fastest tile for every shape, and the price is set by the roofline of [Three Regimes](19_chapter_computational-performance.md#subsec_perf-regimes). At batch one, decode reads every weight once and is bandwidth-bound, so the tile's shape barely matters and the padding of one row to sixteen wastes only compute that was not the bottleneck. At batch 32 the GEMM is compute-bound, and a tile configuration chosen to be right for small $M$ runs below the device's rate at large $M$: the fixed-tile path runs at about 0.57 times the fast mode by batch 32 while paying almost nothing at batch 1. The measured tokens per second for Qwen3-0.6B in 12.1's graphed decoder, fast mode against `det_mode`:

| batch | fast (tok/s) | det_mode (tok/s) | det / fast |
|---|---|---|---|
| 1 | 680 | 660 | 0.97 |
| 4 | 1,450 | 1,180 | 0.81 |
| 8 | 1,900 | 1,360 | 0.72 |
| 16 | 2,300 | 1,500 | 0.65 |
| 32 | 2,750 | 1,580 | 0.57 |

Of the cost, the fixed tile is the dominant term at large batch; the fixed split of the attention kernel is within 2 percent at the contexts measured (its split count was near the tuned one at 8,192 tokens); the math attention fallback was not used on this host because the notebook's own kernel exists, and where it is used it is the most expensive single change at long context. The cost is paid where the property is worth having: reproducible evaluation, a debugging run whose two configurations must see the same tokens, and on-policy reinforcement learning, where the sampler's probabilities and the trainer's must be the same quantity (see below). It is not paid implicitly; the mode is a context manager and the fast path is the default.

### What the Notebook Measures <a id="det-notebook" name="det-notebook"></a>

The notebook asks how often batch composition changes a greedy continuation, and whether a batch-invariant mode removes the change at what cost. The model is Qwen3-0.6B in 12.1's `FastGenerator`; the prompts are 64 from `d2l.book_corpus`; the continuations are 128 greedy tokens. Each prompt is decoded alone, as a row of a batch of 8 and of 32 with random co-batched prompts, and after a chunked prefill of 7 and 64 tokens — the primitive of [Section 13.2](24_chapter_lm-13-serving.md#sec_lm_continuous_batching) called through `forward` with per-row positions. `d2l.divergence_report(gen, prompts, batches, chunks, n_tokens)` returns the first divergent position per prompt, the top-2 gap there, and the fraction diverging within 128 tokens.

| condition | prompts diverging within 128 | median first divergence | top-2 gap at the first divergence (median) |
|---|---|---|---|
| row of batch 8 | 49 / 64 (77%) | 14 | 0.003 |
| row of batch 32 | 53 / 64 (83%) | 11 | 0.003 |
| chunked prefill, 7 tokens | 41 / 64 (64%) | 17 | 0.004 |
| chunked prefill, 64 tokens | 45 / 64 (70%) | 15 | 0.004 |
| `det_mode`, any of the above | 0 / 64 | — | logits bitwise equal |

Under `det_mode` with the fixed-tile matmul the logits are bitwise equal at all 128 positions to the engine's batch-1 logits, for every condition in the table; the first-divergence count is zero and the maximum logit difference is exactly zero. On the plain PyTorch path under the same context manager the cell with `batch_invariant_ops` absent finds a first differing operation, the first block's query–key–value projection on the prefill step, and the fallback guarantee is shipped with it: all 64 token-id continuations equal to the batch-1 run and a maximum logit difference of 0.0007. Against a float32 oracle with TF32 off, the deterministic token ids agree on 63 of 64 prompts; the one difference is at a position whose top-2 gap is 0.0004, counted as a near-tie and reported. The claims that survive the noise are these: 49 of 64 (77 percent) diverge within 128 tokens in fast mode, with the prediction from the gap distribution 96 percent and a mean first flip of 42 against the measured 24 — within a factor under two, the direction from the clustering of near-ties; under `det_mode` zero diverge and the logits are bitwise equal on the fixed-tile path, or the first differing operation is named and the weaker token-equality guarantee is shipped; and the throughput cost is reported per batch size with minimum and maximum, 0.97 at batch 1 and 0.57 at batch 32.

**The RL cell.** On the committed rollouts `lm-rlsys-logs` of [Section 25.5](24_chapter_lm-08-rl.md#sec_lm_rl_systems), the notebook computes the per-token importance ratio $\rho\_t = \pi\_\theta(y\_t \mid s\_t) / \pi\_{\text{sampler}}(y\_t \mid s\_t)$ between a sampler in fast mode and the same weights in the trainer's forward, using `d2l.token_logprobs` of [Section 25.1](24_chapter_lm-08-rl.md#sec_lm_reward_models). The importance sampling identity and the ratio's role in the on-policy gradient are those of [Section 15.8](21_chapter_deep-reinforcement-learning-02-deep-q-networks.md#sec_rl_sequences) and [Section 25.5](24_chapter_lm-08-rl.md#sec_lm_rl_systems): on-policy reinforcement learning assumes that the sampler's distribution is the trainer's, $\rho\_t = 1$, and the ratio is the correction when it is not. In fast mode the log-ratio has standard deviation 0.004 and maximum magnitude 0.02 over the rollout tokens — the batch-dependent reduction showing up as a nonzero ratio at lag zero, which is then multiplied by every weight of the update; under `det_mode` every per-token log-ratio is exactly zero. The cell runs on the committed rollouts and never trains; it is the quantitative reason the sampler and trainer install the same kernels, and the open exercise takes the next step and runs a GRPO step with each mode.

<!-- Figure slot: fig_lm_det_reduction: one row's dot product summed by two tile schedules, the trees side by side, the last bits differing. -->
<!-- Figure slot: fig_lm_det_divergence: fraction of prompts diverged against position, fast and deterministic. -->
<!-- Figure slot: fig_lm_det_cost: tokens per second against batch in both modes. -->

### Summary <a id="summary-3" name="summary-3"></a>

- Batch composition changes greedy continuations deterministically, not through sampling: kernels choose tile shapes and split-K strategies from $M$, floating-point addition is not associative, and a flip happens when the top-2 gap is smaller than the perturbation (measured 0.012 logit units).
- On 64 prompts and 128 greedy tokens, 49 (77%) diverge within 128 tokens as a row of a batch of 8; the gap distribution predicts 96% and a mean first flip at 42 against 77% and 24 measured, within a factor under two; 47 of 49 divergences sit at positions with gap below the measured perturbation.
- Batch-invariant inference fixes a tile configuration and removes split-K in the GEMM (`d2l.fixed_tile_matmul`), fixes the split **size** (256) not the count in attention, uses math attention where no kernel exists, and turns off TF32, autotuning and nondeterministic algorithms; `d2l.det_mode(token_pad=None, key_pad=None, fixed_split=256)` wraps the four changes and pads the token and key axes.
- Three claim levels: bitwise equality of logits against the engine's own batch-1 run under `det_mode` (the strong claim, met on the fixed-tile path); token-id equality with a float32 oracle up to counted near-ties; agreement between two engines, implied by neither.
- The cost is the roofline's: 0.97× the fast throughput at batch 1 (bandwidth-bound) and 0.57× at batch 32 (compute-bound, fixed tile not fastest); fixed splits within 2% at the measured contexts.
- In the RL cell on the committed rollouts of [Section 25.5](24_chapter_lm-08-rl.md#sec_lm_rl_systems), the fast-mode sampler's per-token log-ratio against the trainer forward has standard deviation 0.004 (maximum 0.02) at lag zero; under `det_mode` every ratio is exactly 1.

### Exercises <a id="exercises-3" name="exercises-3"></a>

1. **(check) Four-term sums by hand.** Find two reduction orders of a four-term BF16 sum that give different answers: pick magnitudes that round differently when added in the two trees, compute both in BF16 (seven mantissa bits), and explain which term is lost by which order.
1. **(derive) Expected first divergence.** From an empirical top-2 gap distribution — take the notebook's measured fraction of positions below $\delta$, about 2.4 percent — derive the expected position of the first flip under independent gaps and the fraction of prompts expected to diverge within 128 tokens; compare both with the measured median and mean and say in which direction the failure of independence acts.
1. **(derive) Fixed split size against fixed split count.** Show why a fixed split **size** makes a row's split-KV attention reduction tree depend only on its own `kv_len`, while a fixed split **count** makes it depend on the batch or the chunk that set the count. What goes wrong with chunked prefill in the second case?
1. **(measure) The cost of each change.** On the host GPU, time the decoder at batches 1 to 32 in fast mode and under `det_mode`, then enable the four changes one at a time (fixed tiles, fixed splits, math attention where it applies, process settings) and report which single change costs the most at each batch size.
1. **(measure) The mechanism check.** Using the divergence report, plot the top-2 gap at the first divergence against the measured maximum logit difference between batch-1 and batch-$b$ runs; report the fraction of divergences that occur at positions where the gap is below the perturbation, and compare with the 47 of 49 of the notebook.
1. **(open) A GRPO step with two samplers.** On the committed rollouts of [Section 25.5](24_chapter_lm-08-rl.md#sec_lm_rl_systems), run one GRPO step with a fast-mode sampler and with a deterministic one at matched seeds, both evaluated by the trainer's forward; report the drift of the importance ratio $\rho\_t$ and the reward over 50 steps.
