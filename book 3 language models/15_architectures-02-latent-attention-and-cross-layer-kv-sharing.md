# Advanced Architectures — Part 2 of 3

Part 2 of 3 of [Advanced Architectures](15_architectures.md).

## Latent Attention and Cross-Layer KV Sharing <a id="sec_lm_mla" name="sec_lm_mla"></a>

[Architecture Configurations](15_architectures-01-architecture-configurations.md#sec_lm_reading_architectures) counted a dense GQA cache as $L \cdot 2 H\_{kv} d\_h e$ bytes per token: Qwen3-8B in bf16 is 147,456 bytes per token, 4.83 GB for 32,768 tokens. A latent vector of width 512 per token would store the same information in $512 \cdot 2 = 1{,}024$ bytes per layer instead of $2 H\_{kv} d\_h \cdot 2 = 4{,}096$, four times less, but re-expanding it to keys and values at every decode step would seem to trade cache for compute. Multi-head latent attention (MLA), introduced in DeepSeek-V2 and shipped in DeepSeek-V3, avoids re-expansion: the key up-projection is absorbed into the query and the value up-projection into the output projection, turning decode into multi-query attention against one latent head of width $r$ plus a decoupled rotary slice of width $d\_r$.

DeepSeek-V3 has 61 layers, 128 query heads with key content dimension $d\_n = 128$ and value dimension $d\_v = 128$, latent rank $r = 512$ and decoupled rotary dimension $d\_r = 64$. Stored explicitly for every head, keys and values would cost $61 \times 2 \times (128 \times (128 + 64) + 128 \times 128) = 4{,}997{,}120$ bytes per token; the latent costs $61 \times 2 \times (512 + 64) = 70{,}272$ bytes per token, exactly `config_stats(DeepSeek-V3).cache_bytes_per_token` — 71 times less than expanded and 2.1 times less than Qwen3-8B's.

### The Low-Rank Cache and Its Two Projections <a id="mla-latent" name="mla-latent"></a>

MLA factorizes each layer's keys and values through a shared latent per token. For hidden state $h\_t \in \mathbb{R}^{d}$, $W\_{DK} \in \mathbb{R}^{r \times d}$ produces the cached latent $c\_t = W\_{DK} h\_t \in \mathbb{R}^{r}$; $W\_{KR} \in \mathbb{R}^{d\_r \times d}$ produces the decoupled rotary key $k\_t^R = \mathrm{RoPE}\_t(W\_{KR} h\_t) \in \mathbb{R}^{d\_r}$, one vector shared by all query heads and cached beside the latent, so the per-token cache is $(r + d\_r)$ elements per layer. Up-projections $W\_{UK} \in \mathbb{R}^{H d\_n \times r}$ and $W\_{UV} \in \mathbb{R}^{H d\_v \times r}$ re-expand the latent to keys and values. On the query side, $W\_{DQ} \in \mathbb{R}^{r\_q \times d}$ compresses the hidden state, $W\_{UQ} \in \mathbb{R}^{H d\_n \times r\_q}$ expands to content queries, and a shared rotary query $q\_t^R = \mathrm{RoPE}\_t(W\_{QR} h\_t) \in \mathbb{R}^{d\_r}$ serves all heads.

The score of query $t$ against key $j$ splits into content and rotary terms,

$$s\_{t,j} = \sum\_{i=1}^{H} q\_{t,i}^{C\\,\top} k\_{j,i}^{C} + q\_t^{R\\,\top} k\_j^{R}, \qquad k\_{j,i}^{C} = W\_{UK,i} c\_j, \quad k\_{j,i}^{R} = \text{the shared } k\_j^R,$$

with head $i$'s value $V\_{j,i} = W\_{UV,i} c\_j$. In the **expanded** path the up-projections are materialized once per key token: the cache stores keys and values of width $d\_n$ and $d\_v$ per head and decode runs ordinary grouped-query attention. In the **latent re-expand** path the cache stores only $c\_j$ and $k\_j^R$; each decode step re-expands the cached latents, paying $2 H (d\_n + d\_v) r$ FLOPs per context token per layer — 33.6 million at DeepSeek-V3's dimensions. The **absorbed** path does not re-expand: it moves the up-projection across the dot product.

**Key absorption** is associativity: for head $i$,

$$q\_{t,i}^{C\\,\top} \left(W\_{UK,i} c\_j\right) = \left(W\_{UK,i}^{\top} q\_{t,i}^{C}\right)^{\top} c\_j = \tilde q\_{t,i}^{\top} c\_j,$$

with absorbed query $\tilde q\_{t,i} = W\_{UK,i}^{\top} q\_{t,i}^C \in \mathbb{R}^{r}$, computed once per query and layer; the score against every key is then a width-<span></span>$r$ inner product against $c\_j$ plus small rotary terms. **Value absorption** reorders after the weighted sum: $\sum\_j a\_{t,j}^{(i)} W\_{UV,i} c\_j = W\_{UV,i}(\sum\_j a\_{t,j}^{(i)} c\_j)$, and $W\_{O,i}$ commutes past the sum to give $W\_{O,i} W\_{UV,i} (\sum\_j a\_{t,j}^{(i)} c\_j)$. Absorbed decode computes attention over stored latents with absorbed queries, a width-<span></span>$r$ weighted sum, and the on-the-fly composition $W\_{O,i} W\_{UV,i}$ (an effective $d \times r$ map). Every head attends to the same $c\_j$ with its own absorbed query, so the operation is multi-query attention: one key-value "head" of width $r$ plus the rotary slice $d\_r$, queried by $H$ absorbed queries.

| dimension | DeepSeek-V3 | Kimi K2 | unit |
|---|---|---|---|
| hidden width $d$ | 7,168 | 7,168 | channels |
| query heads $H$ | 128 | 64 | heads |
| query content dim $d\_n$ | 128 | 128 | channels |
| value dim $d\_v$ | 128 | 128 | channels |
| key-value latent rank $r$ | 512 | 512 | channels |
| query latent rank $r\_q$ | 1,536 | 1,536 | channels |
| decoupled rotary $d\_r$ | 64 | 64 | channels |
| cache per token per layer | 576 values / 1,152 bytes | 576 / 1,152 | bf16 |

### Why Rotary Position Blocks Absorption <a id="mla-rope" name="mla-rope"></a>

The identity holds because $W\_{UK}$ does not depend on position. If rotary embedding were applied after the up-projection, the key would be $W\_{UK} c\_j$ rotated by $R\_j$, and the score would be

$$q\_{t,i}^{C\\,\top} R\_j W\_{UK,i} c\_j = \left(W\_{UK,i}^{\top} R\_j^{\top} q\_{t,i}^{C}\right)^{\top} c\_j = \tilde q\_{t,i}(j)^{\top} c\_j.$$

The absorbed query now depends on $j$ through $R\_j^{\top}$; no single $\tilde q\_{t,i}$ can be dotted with every cached latent, since each key position needs its own absorbed query (at $2 H d\_n r$ per key, the re-expansion's cost in another form). Rotations do not commute with $W\_{UK}$ in general, so rotated channels must stay out of the absorbed path. MLA decouples: the cached key is the unrotated latent $c\_j$ plus a small rotated vector $k\_j^R$ of width $d\_r$, and the score adds $q\_t^{R\\,\top} k\_j^R$ separately. The $d\_r$ channels carry positions; the $r$ latent channels are position-free and absorb.

The cost is a cache fraction and a small score term: the cache grows from $r$ to $r + d\_r$ elements, $64/(512+64) = 11.1$ percent at DeepSeek-V3's dimensions; the rotary term costs $2 d\_r$ FLOPs per key pair, negligible against $2 H r$, and is one head's work for all $H$ heads. A **NoPE** MLA layer needs no decoupled slice: its cache is $r$ elements per token.

A small case ($d\_n = d\_v = 8$, $r = 4$, $d\_r = 2$, $H = 2$) confirms associativity for one query and key; rotating $W\_{UK,1} c$ instead of the decoupled slice leaves a difference $q\_1^{\top}(R\_j - I) W\_{UK,1} c$ of the same order as either term. The notebook's seeded case agrees to $10^{-10}$ in float64 and $10^{-5}$ relative in float32; applying RoPE after the up-projection gives relative error of order one.

### The Three Decode Strategies and Their Costs <a id="mla-decode-cost" name="mla-decode-cost"></a>

For one query against context $n$, the three strategies differ in bytes, FLOPs and intensity. The **expanded cache** stores 81,920 bytes per token per layer at DeepSeek-V3's dimensions and costs about $2 H (d\_n + d\_v) = 65{,}536$ FLOPs per context token per layer: about 0.8 FLOPs per byte, memory-bound ([Section 13.1](05_computational-performance.md#sec_perf_model)). The **latent re-expand** cache stores 1,152 bytes per token per layer but re-expansion costs $2 H (d\_n + d\_v) r = 33.6$ million FLOPs per context token, about 29,200 FLOPs per byte — overwhelmingly compute-bound and slower than reading the expanded cache. The **absorbed** path reads the same 1,152 bytes and computes absorbed scores and latent-weighted sums, about 278,528 FLOPs per context token per layer, 242 FLOPs per byte.

At 242 FLOPs per byte absorbed is above the A100 ridge of about 156 and compute-bound; the expanded cache is memory-bound; latent re-expand loses. Absorbed intensity scales with head count, roughly $1.78 H$ at $r = 512$, $d\_r = 64$, crossing 156 near $H \approx 88$ ("about 90 heads"); Kimi K2's 64 heads give about 114 FLOPs per byte, below the ridge. The notebook's timing arm measures four paths (GQA 128:8, MLA expanded, latent re-expand, absorbed) over contexts 1k to 32k and batches 1, 4, 16 at DeepSeek-V3's dimensions, fits step time to $\tau\_0 + \tau\_1 n b$, and compares with the decode model's prediction; a bootstrap on $\tau\_1$ gives the crossover interval.

Prefill reverses the ranking. For $T$ tokens, expanded projects every latent once and runs $T \times T$ attention at expanded head width; absorbed forms $H$ absorbed queries per token and scores pairs at $2 H r$ versus expanded's $2 H (d\_n + d\_v)$. At $r = 512$ against $d\_n + d\_v = 256$, absorbed costs about 3.4 times the expanded attention FLOPs at large $T$, so prefill runs expanded — expand the cache once, compute full attention, switch to absorbed for decode — and a serving engine keeps the latent as page layout.

Re-expansion is about 120 times absorbed's arithmetic; absorbed is not "cheap" either (278,528 against expanded's 65,536) but reads 71 times fewer bytes. The ordering is a ratio of chip ridge to intensity, recomputed from `d2l.chip_specs()`.

### Cross-Layer Sharing and the Conversion of a Trained GQA <a id="mla-sharing-conversion" name="mla-sharing-conversion"></a>

**Cross-layer attention** (CLA) shares one layer's key-value cache with adjacent layers: a group computes attention against a cache only the owner stores and updates, and borrowers read the owner's keys and values. Factor two halves cache bytes; factor one reproduces the ordinary model. It is not free compression: each layer's queries were trained against its own keys, so a borrower's queries must be rotated and transformed consistently with the owner's keys. `d2l.CrossLayerKV(share=2)` halves bytes and `share=1` reproduces outputs to $10^{-6}$; `d2l.cla_gpt(vocab, d, H, Hkv, L, share)` builds a small stacked model. Configurations carry the sharing fields (`kv_source_layer_ids` in the V4 line); a borrower gets no per-token term in the cache formula, and V4.1-Flash's 2.5 entries per token across encoder layers is the cross-layer, cross-ratio count. A borrower rotating its queries twice or not at all is a correctness bug a logits check catches at the first token.

**Converting trained GQA** to MLA is a low-rank approximation of its key and value projections. A GQA layer holds $W\_K, W\_V \in \mathbb{R}^{d \times H\_{kv} d\_h}$; MLA wants a rank-<span></span>$r$ latent matching the original projections' outputs on the model's activations. Stack $W = [W\_K; W\_V] \in \mathbb{R}^{d \times 2 H\_{kv} d\_h}$ and seek $U \in \mathbb{R}^{d \times r}$, $V = [V\_K; V\_V] \in \mathbb{R}^{r \times 2 H\_{kv} d\_h}$ minimizing reconstruction error. The data-free **joint SVD** truncates $W$, setting $W\_{DK} = V^\top$, $W\_{UK} = U$; its error is the tail of $W$'s singular values (Eckart-Young, [Low-Rank Approximation](04_mdl-probability-statistics-06-maximum-likelihood.md#sec_mdl_svd-low-rank)), optimal in Frobenius norm for isotropic inputs.

The **activation-aware** factorization weights the error by input covariance. With $\Sigma = \mathbb{E}[h h^\top]$ and Cholesky $\Sigma = L L^\top$, let $\tilde W = W L$, $\tilde h = L^{-1} h$; then $\Vert(W - UV) h\Vert^2 = \Vert(\tilde W - U V L)\tilde h\Vert^2$, and the optimal rank-<span></span>$r$ approximation $\mathrm{SVD}\_r(W L)$ gives $U$ and $V = \tilde V L^{-1}$ (the whitened SVD `eq_lm_mla_awsvd`, reducing to joint SVD at $\Sigma = I$). It fits trained outputs better at the same rank, at the cost of a calibration pass and Cholesky inverse. The TransMLA rank argument is $r \approx 2 H\_{kv} d\_h$: a GQA layer holds at most $2 H\_{kv} d\_h$ independent key-value directions, so a latent at least that wide represents it exactly; smaller $r$ is the approximation whose loss the conversion curve measures.

Recovery and checks: Qwen3-0.6B is converted at ranks $r \in \\{32, 64, 128, 256, 512\\}$ with GPT-2 124M (no rotary) as control, 0 and 200 recovery steps at $2 \times 10^{-5}$ and three seeds at $r = 128$; full-rank checks reproduce GPT-2 logits to $10^{-4}$ and prefill-expanded attention to $10^{-5}$ fp32; conversion without recovery is a capability probe. Traps: `num_key_value_heads` is a compatibility field (128 in V3); `mla_use_nope` leaves rotary slots (Kimi K3 still allocates 64 rope slots, shape 576 × 7,168); a borrower must rotate consistently with its owner. Library: `d2l.joint_svd_kv`, `d2l.mha_to_mla`, `d2l.MLAAttention`, `d2l.MLACache`; `MLAAttention` matches Transformers' `DeepseekV3Attention` with `rope_scaling=None` within $10^{-5}$.

### The Absorption Algebra in Full <a id="mla-algebra" name="mla-algebra"></a>

Stack query content queries as $Q\_t^C \in \mathbb{R}^{H \times d\_n}$, the latent as $c\_j \in \mathbb{R}^r$, and $W\_{UK} \in \mathbb{R}^{H d\_n \times r}$ with head blocks $W\_{UK,i} \in \mathbb{R}^{d\_n \times r}$. Expanded keys are $K\_j = W\_{UK} c\_j$, viewed as rows $k\_{j,i}^C = W\_{UK,i} c\_j$. The content score of head $i$ is

<a id="eq_lm_mla_absorb" name="eq_lm_mla_absorb"></a>

$$Q\_{t,i}^C W\_{UK,i} c\_j = \bigl(W\_{UK,i}^{\top} Q\_{t,i}^{C\top}\bigr)^{\top} c\_j.$$

The absorbed query is $\tilde q\_{t,i} = W\_{UK,i}^{\top} q\_{t,i}^C \in \mathbb{R}^r$; stacking heads gives $\tilde Q\_t \in \mathbb{R}^{H \times r}$, and head $i$'s score against key $j$ is entry $i$ of $\tilde Q\_t c\_j$ plus the shared rotary term $q\_t^R k\_j^{R\top}$. Absorbed queries depend only on the query token and $W\_{UK}$, are computed once per query, and are reused for every cached key; for a batch of $b$ queries the score tensor is a batched multiply with $H r$ inner dimensions.

On the value side, with post-softmax weight $a\_{b,i,j}$, $y\_{b,i} = \sum\_j a\_{b,i,j} W\_{UV,i} c\_j = W\_{UV,i} z\_{b,i}$ where $z\_{b,i} = \sum\_j a\_{b,i,j} c\_j \in \mathbb{R}^r$; $W\_{O,i} \in \mathbb{R}^{d \times d\_v}$ then gives $W\_{O,i} y\_{b,i}$, so the composition $W\_{O,i} W\_{UV,i} \in \mathbb{R}^{d \times r}$ is applied on the fly. Merging would hold $H d r$ parameters instead of $H(d\_v r + d d\_v)$ — at DeepSeek-V3's dimensions $4.70 \times 10^8$ against $1.26 \times 10^8$ — changing parameter count, traffic and quantization; sequential application keeps the trained map.

The query path compresses the hidden state ($r\_q = 1{,}536 = 3r$) and expands to heads; $\tilde Q\_t = W\_{UQ}^{\top}(W\_{DQ} h\_t)$ costs $2 H d\_n r\_q$ multiply-adds, part of the fitted $\tau\_0$. The rotary query is not absorbed because it multiplies only the shared $d\_r$-wide rotary key.

With rotation matrix $R\_j \in \mathbb{R}^{d\_n \times d\_n}$ at position $j$, applying RoPE to up-projected key content would give

<a id="eq_lm_mla_rope" name="eq_lm_mla_rope"></a>

$$Q\_{t,i}^C R\_j W\_{UK,i} c\_j = \bigl(W\_{UK,i}^{\top} R\_j^{\top} Q\_{t,i}^{C\top}\bigr)^{\top} c\_j,$$

and the absorbed query $W\_{UK,i}^\top R\_j^\top q\_{t,i}^C$ depends on $j$ through $R\_j^\top$. Rotations do not commute with a general $W\_{UK,i}$, so no $j$-independent $\tilde q\_{t,i}$ reproduces the scores; computing $R\_j^\top q$ per key costs $O(d\_n)$ per key per head, the expanded dot product's order. Decoupled MLA keeps rotation out of the latent: $c\_j$ is unrotated and absorbed, and a separate $d\_r$-wide key $k\_j^R = \mathrm{RoPE}\_j(W\_{KR} h\_j)$ enters every head as $q\_t^R(k\_j^R)^\top$.

The activation-aware factorization: with $\Sigma = \frac{1}{N}\sum\_{i=1}^{N} h\_i h\_i^\top$ regularized by $\epsilon I$ and Cholesky $\Sigma = L L^\top$, $\sum\_i \Vert(W - UV)h\_i\Vert^2 = \mathrm{tr}((W-UV)\Sigma(W-UV)^\top)$ becomes, with $\tilde W = W L$, $\tilde V = V L$,

<a id="eq_lm_mla_awsvd" name="eq_lm_mla_awsvd"></a>

$$\min\_{U, V} \left\\| (\tilde W - U \tilde V) \right\\|\_F^2, \qquad \tilde W = W L, \quad V = \tilde V L^{-1},$$

so the truncated SVD $\tilde W \approx U\_r \tilde V\_r$ gives $U = U\_r$, $V = \tilde V\_r L^{-1}$; at $\Sigma = I$ this is data-free joint SVD.

### The Absorbed Path in a Serving Engine <a id="mla-serving" name="mla-serving"></a>

`kv_a_proj_with_mqa` produces latent and rotary key together, shape $576 \times 7{,}168$ at DeepSeek-V3's dimensions (512 latent plus 64 rotary); `kv_b_proj` holds $W\_{UK}$ and $W\_{UV}$; `q_a_proj` and `q_b_proj` are the $r\_q$ and up-projections. A cache page stores 576 values per token per layer for full MLA layers; a paged block holds $576 \times \text{block\\_size}$ values per layer rather than a GQA page's $2 H\_{kv} d\_h \times \text{block\\_size}$, and padding centers on the non-power-of-two 576-wide vector. The absorbed decode kernel takes the latent page, the current token's absorbed queries $\tilde Q\_t$ and rotary query, and outputs the latent-weighted sum per head, which the output side applies through the up- and output-projection factors.

Batching changes which path pays: at batch 1 a decode step reads 1,152 bytes per context token per layer plus weights; at batch $b$ the latent page is read once for the batch, so cache read per query falls by $b$ while absorbed queries' fixed cost multiplies by $b$ — the $\tau\_0(b) + \tau\_1 n b$ model fits both. At batch $b$ the kernel has $2 b n H r$ score and $2 b n H r$ value-sum FLOPs plus shared rotary $2 b n d\_r$; the absorbed-versus-expanded crossover also moves with batch.

Prefill runs expanded over the prompt and writes $c\_j$, $k\_j^R$ to the cache; decode runs absorbed against the latent page. Chunked prefill mixes them: earlier latents absorbed, within-chunk tokens expanded. The unfused fallback on Ada (SDPA has no fused kernel for the 576-wide head) makes measured latencies upper bounds relative to Blackwell FlashMLA. MLA's shape compression multiplies with post-training compression: [KV-Cache Quantization](13_inference-03-kv-cache-quantization.md#sec_lm_kv_quantization) shrinks entry bits and [KV-Cache Eviction and Selective Reading](13_inference-03-kv-cache-quantization.md#sec_lm_kv_eviction) drops entries, both applying to the latent page as to any cache.

### Released MLA and Cross-Layer Configurations <a id="mla-released" name="mla-released"></a>

Cache totals follow layer count and the two dimensions: DeepSeek-V2's 60 layers give $60 \times 2 \times 576 = 69{,}120$ bytes per token; DeepSeek-V3's 61 layers 70,272; GLM-5's 78 layers $89{,}856$. This is the cache formula's MLA term $(r + d\_r)e\ell$; comparing models requires dividing by layer count to compare rank. Kimi K2's 64 query heads lower absorbed intensity below the A100 ridge, while its per-layer cache is the same 1,152 bytes.

In a sharing group one owner's cache is stored and borrowers point at it via `kv_source_layer_ids`; the cache sums over owners only, and borrowers rotate queries against the owner's keys with its position convention. DeepSeek-V4 adds `compress_ratios` and a single KV head of width 512; V4.1-Flash's 890 bytes of global KV per token follow from 2.5 entries per token across encoder layers (three ratio-2 layers, one ratio-1 layer) times 288 bytes of a 512-channel fp4 latent with block scales plus 68 bytes of indexer key. The cache becomes a ratio-weighted count of entries at different widths, read per layer from the configuration.

Compatibility fields: `num_key_value_heads` at 128 in DeepSeek-V3 does not enter the MLA formula; `mla_use_nope` leaves the decoupled rotary slots in the weights (576 numbers per token per layer even in Kimi K3, whose `kv_a_proj_with_mqa` is 576 by 7,168); a borrower has no cache, so summing 576 per layer overcounts. Read shapes from weights and the layer list from the configuration, and print disagreements.

### Converting GQA to MLA: Algorithm and Checks <a id="mla-conversion-algo" name="mla-conversion-algo"></a>

Four steps per attention layer. First, extract $W\_K$, $W\_V$ and stack $W = [W\_K; W\_V] \in \mathbb{R}^{d \times 2 H\_{kv} d\_h}$. Second, choose rank $r$ from the cache budget and compute the factorization: data-free joint SVD truncates $W$; activation-aware computes $\Sigma$ on a calibration slice, its Cholesky $L$, whitened $\tilde W = W L$, truncates its SVD, and returns $U$, $V = \tilde V L^{-1}$. Third, build the MLA down- and up-projections from $W \approx UV$: $W\_{DK} = V^\top$, with key and value halves unfolded into stored $W\_{UK}$, $W\_{UV}$; a full-rank check ($r = 2 H\_{kv} d\_h$) reproduces original logits to $10^{-4}$ in the GPT-2 control. Fourth, copy query-side weights (or factorize $W\_Q$), the output projection $W\_O$, and add the decoupled rotary slice; partial-RoPE pairs kept in content are the ones MHA2MLA reports as keepable (unverified) — at Qwen3-0.6B, keeping 8 of 32 rotary pairs is the exercise's choice.

The loss curve has three regimes: exact at $r = 2 H\_{kv} d\_h$; truncation error rising with the singular-value tail below; inability to distinguish keys and values sharing a latent at very low rank. Activation-aware lies below data-free where activations are anisotropic and may tie it otherwise. Recovery changes the endpoint: 200 steps at $2 \times 10^{-5}$ recover part of the loss, and the rank where recovered loss returns to the original's interval is the operating point for Qwen3-0.6B, not a general claim.

Checks: prefill-expanded attention equals a full forward in fp32 to $10^{-5}$; absorbed decode reproduces explicit decode to $10^{-5}$ fp32 and the measured bf16 floor; full-rank joint SVD reproduces $W$ to $10^{-5}$ relative; full-rank `mha_to_mla` on GPT-2 reproduces logits to $10^{-4}$; a random antisymmetric rotation after the up-projection breaks absorption at relative error of order one. Traps: partial-RoPE pairing (book `_rope` rotates adjacent pairs, Transformers half-split); Qwen3-0.6B's tied embedding and head (conversion touches only attention); unchanged `rms_norm_eps`. Conversion trades cache bytes (from 1,536 values per token per layer) for weights.

### What the Notebook's Measurements Establish <a id="mla-limits" name="mla-limits"></a>

Claims concern one randomly initialized layer at DeepSeek-V3's dimensions, four decode strategies, and one 0.6B conversion — not that MLA is better than GQA in general. The layer's attention patterns are not a trained model's and its timing is the kernel's; $\tau\_0$, $\tau\_1$ are properties of chip, batch and unfused kernel. The A100 prediction of about twice as fast per context token is for these dimensions; a Blackwell card with a fused kernel changes the crossover, recomputed from `d2l.chip_specs()`. bf16 equality carries the measured floor; a different accumulation order can shift it without changing the conclusion. Conversion results are Qwen3-0.6B's; activation-aware may tie data-free; recovery measures reference-data loss, not downstream capabilities.

Practical rule: choose MLA's cache when long-context KV memory binds and decode can absorb ~242 FLOPs per byte; run prefill expanded; read layer list, rank and rotary slice from shapes; convert GQA only with a rank curve, calibration set and recovery measurement.

### Worked Cache Accounting and the Rank Budget <a id="mla-worked" name="mla-worked"></a>

An MLA layer uses $(r + d\_r)e$ bytes per token per layer; a budget $B$ over $L$ layers solves $r = B/(L e) - d\_r$: DeepSeek-V3's 70,272 bytes over 61 layers in bf16 gives $r = 70{,}272/(61 \times 2) - 64 = 512$; Qwen3-8B's 147,456 over 36 layers gives $r = 147{,}456/72 - 64 = 1{,}984$, above the original's $2 H\_{kv} d\_h = 2{,}048$ minus the slice, so conversion is nearly exact; halving the budget gives $r = 960$, below the original width. A NoPE layer drops $d\_r$, gaining 64 latent channels for the same bytes.

| model | layers $L$ | $r$ | $d\_r$ | bytes per token at bf16 | note |
|---|---|---|---|---|---|
| DeepSeek-V2 | 60 | 512 | 64 | 69,120 | the first MLA release |
| DeepSeek-V3 | 61 | 512 | 64 | 70,272 | shipped MLA at scale |
| GLM-5 | 78 | 512 | 64 | 89,856 | the layer count sets the row |
| DeepSeek-V4.1-Flash | -- | 512-channel fp4 | -- | 890 | 2.5 entries per token, ratio-weighted, with indexer key |
| Qwen3-8B (GQA, for contrast) | 36 | $H\_{kv} = 8$, $d\_h = 128$ | -- | 147,456 | not MLA |

The V4.1-Flash row is the cross-layer count, an assumption in `axis_notes`. An MLA conversion of Qwen3-8B at rank 512 with 36 layers costs $36 \times 2 \times 576 = 41{,}472$ bytes per token, 3.6 times less than its 147,456-byte GQA cache.

The query rank $r\_q$ is chosen separately from the cache rank: DeepSeek-V3's $r\_q = 1{,}536 = 3r$ makes the query projection larger than the key-value down-projection. The absorbed query cost $2 H d\_n r$ does not depend on $r\_q$ (it is formed from the content query after up-projection), while the query latent's projections cost $2 r\_q d + 2 r\_q H d\_n$. A conversion may keep the original query projection or initialize a latent at $r\_q = r$ from a factorization of $W\_Q$. Cache rank, query rank and $d\_r$ are the four numbers of an MLA layer's arithmetic.

### Worked Absorbed-Decode FLOPs and the Fixed Per-Query Cost <a id="mla-fixed-cost" name="mla-fixed-cost"></a>

The absorbed step time is a per-query fixed cost plus a per-context slope, the notebook's $\tau\_0 + \tau\_1 n b$. Per query token per layer at DeepSeek-V3's dimensions: query down-projection $2 d r\_q = 22.0$ million; query up-projection $2 r\_q H d\_n = 50.3$ million; key absorption $2 H d\_n r = 16.8$ million; $W\_{UV}$ $2 H d\_v r = 16.8$ million; output projection $2 H d\_v d = 234.9$ million; plus small rotary projections. The sum is about 341 million FLOPs per query token per layer — output projection dominating — or 20.8 billion per token over 61 layers, about 104 microseconds at 200 TFLOP/s. The context slope is 278,528 FLOPs per context token per layer, 17.0 million over 61 layers: 1.39 × 10^11 FLOPs per token at 8,192 context (0.70 ms), 0.087 ms at 1,024. The slope equals the fixed cost at about $20.8 \times 10^9 / 17.0 \times 10^6 = 1{,}224$ tokens: below it absorbed decode is dominated by per-query projections, above it by context scores; at very short context the expanded path can be faster.

A pre-merged $W\_O W\_{UV}$ would not reduce output FLOPs (it would be $2 H d r$, larger by $r/d\_v = 4$ times). Reducing $r\_q = 3r$ lowers fixed cost at the price of query capacity. `d2l.mla_decode_cost(H, dn, dr, dv, r, n, strategy, bytes_per=2)` returns flops, bytes and intensity for the three strategies; the notebook checks outputs agree while cost dictionaries differ.

### What the Notebook Measures <a id="mla-notebook" name="mla-notebook"></a>

One layer at DeepSeek-V3 dimensions ($d = 7{,}168$, $H = 128$, $r = 512$, $r\_q = 1{,}536$, $d\_n = 128$, $d\_r = 64$, $d\_v = 128$) with random bf16 weights tests whether explicit and absorbed paths agree in bf16 and when absorbed MLA decode beats an 8-KV-head GQA layer of the same query width. Arms: GQA 128:8 (`d2l.GQAAttention`), MLA expanded, MLA latent re-expand, MLA absorbed; sweep $n \in \\{1\text{K}, \ldots, 32\text{K}\\}$ and batch $\in \\{1, 4, 16\\}$, fifty warm-up and two hundred timed steps via CUDA events and graphs, five repetitions; step time fitted to $\tau\_0 + \tau\_1 n b$ and compared with the decode model from `d2l.chip_specs()`.

The conversion arm converts Qwen3-0.6B at ranks $r \in \\{32, 64, 128, 256, 512\\}$ with oracle, data-free and activation-aware SVD on a 64,000-token calibration slice, with GPT-2 124M as clean control; recovery runs 0 and 200 steps at $2 \times 10^{-5}$, three seeds at $r = 128$. An optional third measurement trains MLA, GQA and a two-layer-sharing model from scratch at width 256 with two seeds. Checks: prefill-expanded-then-decode-absorbed equals a full forward within $10^{-5}$ fp32; `MLAAttention` against Transformers' `DeepseekV3Attention` with `rope_scaling=None` within $10^{-5}$; `CrossLayerKV(share=2)` halves bytes and `share=1` reproduces outputs within $10^{-6}$; `joint_svd_kv` and `mha_to_mla` full-rank checks within $10^{-5}$/<span></span>$10^{-4}$.

Three claims survive noise: paths agree in bf16 within the measured floor; the latency crossover exists where arms' min-max ranges do not overlap, with a bootstrap on $\tau\_1$; conversion curves carry paired intervals, with activation-aware allowed to tie data-free. Reused pieces: `d2l.GQAAttention`, `d2l.rope`, `d2l.load_qwen3`, `d2l.config_stats`, `d2l.chip_specs`, `d2l.ServingModel`, `d2l.paired_bootstrap` and the `attn_factory` seam; T1 (at most 10 GiB), artifact `lm-arch-mla-conversion`. Hardware notes: SDPA has no fused kernel for a 576-wide head on Ada, so measurement says "unfused"; FlashMLA's 2026-09-30 release dropped Hopper, so latencies are upper bounds; if `chip_specs()` lacks the row, measure bandwidth with a copy and FLOPs with a matmul; the expanded arm at batch 16 and $n = 32$<span></span>K may not fit and is dropped.

<!-- Figure slot: fig_lm_mla_absorb: data flow of the explicit and absorbed paths with the decoupled rotary slice. -->
<!-- Figure slot: fig_lm_mla_latency: decode step time against context for the four arms at three batch sizes, with the 5.3 prediction. -->
<!-- Figure slot: fig_lm_mla_conversion: loss against rank by conversion method, with and without recovery. -->
<!-- Table slot: tab_lm_mla_strategies: V3 and Kimi K2 dimensions. -->
<!-- Table slot: tab_lm_mla_cache_released: cache bytes per token for the released MLA models. -->

### Summary <a id="summary-3" name="summary-3"></a>

- MLA caches one latent $c\_t = W\_{DK} h\_t$ of rank $r$ plus a shared decoupled rotary slice $d\_r$ per token per layer; DeepSeek-V3's cache is $61 \times 2 \times 576 = 70{,}272$ bytes per token, 71 times less than expanded and 2.1 times less than Qwen3-8B's 147,456.
- Key absorption $q\_{t,i}^{C\top} W\_{UK,i} c\_j = (W\_{UK,i}^\top q\_{t,i}^C)^\top c\_j$ and value absorption turn decode into multi-query attention over one latent head of width $r$ plus $d\_r$; absorption is a reordering, never a pre-merge ($W\_O W\_{UV}$ is 3.7 times larger).
- Rotary embeddings block absorption because $R\_j$ makes the absorbed query position-dependent; the decoupled slice carries rotation at 11.1 percent of the cache; NoPE MLA avoids it.
- Decode per context token per layer at V3 dimensions: expanded 81,920 bytes and 65,536 FLOPs (0.8 FLOPs/byte); latent re-expand 1,152 bytes and 33.6M FLOPs (about 120 times absorbed); absorbed 1,152 bytes and 278,528 FLOPs (242 FLOPs/byte, above the A100 ridge; crossing near $H \approx 90$, Kimi K2's 64 heads stay below). Prefill runs expanded (about 3.4 times the attention FLOPs).
- Cross-layer sharing halves cache at `share=2`; converting GQA is a joint rank-<span></span>$r$ SVD of $[W\_K; W\_V]$, activation-aware via whitening with the input covariance's Cholesky factor, with rank argument $r \approx 2 H\_{kv} d\_h$ and recovery measured on Qwen3-0.6B (GPT-2 as no-RoPE control).

### Exercises <a id="exercises-3" name="exercises-3"></a>

1. **(derive) FLOPs per token for both paths.** For DeepSeek-V3's dimensions, derive absorbed decode FLOPs per context token per layer and the expanded path's, and the re-expansion's ratio to absorbed (about 120).
1. **(derive) The ridge-crossing head count.** With $r = 512$, $d\_r = 64$ and absorbed intensity about $2 H r/(r + d\_r)$ times the per-pair constant, find the head count crossing an A100's 156 FLOPs per byte (about 90) and check Kimi K2's 64 heads.
1. **(derive) The GQA-to-MLA rank argument.** Show a GQA layer holds at most $2 H\_{kv} d\_h$ key-value directions, so $r = 2 H\_{kv} d\_h$ conversion is exact, and evaluate for Qwen3-0.6B ($H\_{kv} = 8$, $d\_h = 128$).
1. **(open) One latent shared across two layers.** In the from-scratch arm, share one latent between two adjacent layers (`share=2`), train with two seeds, and compare loss and cache bytes with MLA and GQA at width 256.

## Softmax Attention Refinements <a id="sec_lm_attention_refinements" name="sec_lm_attention_refinements"></a>

A softmax head's weights are nonnegative and sum to one, so a head with no useful key still outputs a convex combination of values and cannot emit zero. GPT-2-class models show the symptom: most heads dump a third to half of their attention mass on the first token. The four refinements here are released models' answers: a learned **sink** gives the head a place to park unused mass; an output **gate** lets it scale its contribution to zero without a sink; **partial rotary positions with interleaved NoPE layers** change which channels carry position and which layers rotate; and **local-global window layouts** make the cache a mix of growing and bounded layers.

The opening probe runs Qwen3-1.7B, Qwen3.5-2B and Gemma 4 E2B on the same 2,000-token passages, measuring attention mass on position 0, the ratio of maximum to median residual-stream magnitude, and the fraction of near-zero gate values. The models differ in all three — Gemma 4 E2B sees only 512 tokens in most layers yet works at 128K — but these are pointers, not ablations; the controlled experiment is the small-scale training arm.

### Attention Sinks: Where the Unused Mass Goes <a id="attn-sinks" name="attn-sinks"></a>

A head's output is $y = \sum\_j p\_j v\_j$ with $p\_j = e^{l\_j}/\sum\_i e^{l\_i}$, a convex combination of values; since weights are nonnegative and sum to one, $y$ lies in the values' convex hull and cannot be zero unless zero is in that hull. A head meant to pass its input unchanged would like to emit approximately zero; with uncentered values, the closest it gets is the hull point nearest the origin. The learned or emergent solution is a token whose value is nearly zero but whose key is a high-logit target: the head puts most mass there and the rest's contribution becomes small. The **first token** is the natural target — seen by every query, its hidden state out of distribution after the first layer — and massive activations (a few hidden dimensions growing to thousands at the first token and delimiter tokens) make its value small in relevant directions and large in a few channels other layers use.

The **learned sink** of gpt-oss makes this explicit: the layer adds one extra key with a learned scalar logit $s$ and zero value (or a learned sink vector per the configuration). Since the sink's value is zero, the output is $\sum\_j p\_j v\_j$ over real keys with $p\_j = e^{l\_j}/(\sum\_i e^{l\_i} + e^s)$; dividing by $\sum\_i e^{l\_i} = e^{\mathrm{LSE}}$ gives weights $\hat p\_j \sigma(\mathrm{LSE} - s)$ and

$$y\_{\text{sink}} = \sigma\left(\mathrm{LSE} - s\right)\\, y\_{\text{standard}},$$

with $\mathrm{LSE} = \log \sum\_{i=1}^{n} e^{l\_i}$. A learned sink logit is exactly one extra zero-value key acting as a sigmoid gate controlled by the margin between the real log-sum-exp and $s$: when $\mathrm{LSE} \ll s$ the gate is small; when a real key has a large logit the gate is near one. Smallest case: logits $(2, 1, 0)$ give $\mathrm{LSE} = 2.313$; with $s = 3$ the scale is $\sigma(-0.687) = 0.335$.



$$\sum\_{j \ne \text{sink}} p\_j \le \frac{n e^{l\_{\text{sink}} - m}}{e^{l\_{\text{sink}}}} = n e^{-m}$$

when the sink dominates the denominator, so the output norm is at most $V n e^{-m}$. Requiring $\Vert y\Vert \le \varepsilon$ gives $m \ge \ln(n V / \varepsilon)$: the margin grows logarithmically with key count and value bound over tolerance (margins at $2^{20}$ against $2^{14}$ keys are about 18.5 and 12.9). A fixed first-token logit eventually loses suppression as context grows; the learned sink $s$ tracks the range the model meets.

### Output Gates: Letting a Head Emit Zero <a id="attn-gates" name="attn-gates"></a>

An **output gate** multiplies a head's output by a data-dependent elementwise factor before the output projection: $y\_i = g\_t \odot (p\_t V)\_i$ with $g\_t = \sigma(W\_g x\_t + b\_g)$ of the head's output width. Qwen3.5 doubles the query projection: `q_proj` splits into query content and gate logits; with 8 heads of width 256 the gate adds $H d\_h d$ parameters per layer and $2 H d\_h d$ FLOPs per token, comparable to one attention projection. A sigmoid gate can set $g\_t \approx 0$ and emit zero directly without a zero-value token; its decision depends on the current token, not competition among keys. At Qwen3-0.6B's dimensions a gate would add $16 \times 128 \times 1{,}024 \approx 2.1$ million parameters per layer, about 10 percent of a block.

Gate and sink solve the same problem in different spaces: a sink changes attention weights so real-values contribution is scaled down; an output gate multiplies after the weighted sum, per output channel. In the T0 toy, baseline concentrates on a few positions, the **gate** arm spreads attention and learns to turn output off, and the **sink** arm keeps concentration plus a sink column; all reach similar toy loss and the claim is the diagnostic difference. A model can combine gate and sink (gpt-oss's sink and gated attention are independent).

The gradient has two factors, $\partial y\_i/\partial g\_i = (pV)\_i$ and $\partial g\_i/\partial z\_i = g\_i(1-g\_i)$, so a gate saturated at zero or one moves slowly; released gates initialize near the bias letting about half the output pass. Placement matters: before the output projection the gate width is $d\_v$ or $d\_h$; after, width $d$ and map $d \times d$. Qwen3.5's gate is on the head's output before projection via the doubled query projection; a per-channel gate masks individual channels, while a per-head scalar gate would be only $H$ parameters and is not used. A "swish" gate is a variant with a different nonlinearity; the library takes `gate` as `sigmoid`, `swish` or none.

### Positions: Partial Rotary and Interleaved NoPE <a id="attn-positions" name="attn-positions"></a>

**Partial RoPE** rotates only a fraction $p\_{\text{rot}}$ of each head's channels, the first $p\_{\text{rot}} d\_h$ in adjacent or half-split pairs, leaving the rest position-free like NoPE content channels. The field is `partial_rotary_factor` or `rope_frac`; the book rotates the first channels, the inverse of some libraries' convention, and the loader maps the permutation.

The **static pairs** argument explains which fraction is useful. A rotary pair at frequency $\theta^{-2k/d\_h}$ has wavelength $2\pi\theta^{2k/d\_h}$; a pair whose wavelength exceeds the context never completes a cycle and behaves almost like a content channel, while a short-wavelength pair carries fine relative position. For Qwen3.5-2B at $\theta = 10^7$ and 262,144 context, 10 of its 32 rotary pairs are static (brute force over Qwen3-8B, Qwen3.5-2B, GLM-4.5, gpt-oss-120b and K3 is the exercise's count). Partial RoPE at `rope_frac` 0.25 keeps the short-wavelength quarter rotating and drops the long-wavelength three quarters, changing little within the training context and changing extrapolation beyond it. The theta below which no pair is static at a given context is approximately $5.9 \times 10^4$.

**Interleaved NoPE layers** drop rotation entirely in some layers: SmolLM3-3B removes it in every fourth layer. A mixed stack can extend beyond training length better because NoPE attention depends on content, which generalizes, while rotary frequencies limit extrapolation. The measurement is pure extrapolation without a scaling method — length generalization, not YaRN or interpolation, which is [Positional Information](02_attention-02-positional-information.md#sec_positional-information)'s subject. The notebook's fourth arm trains partial RoPE at 0.25 with every fourth layer NoPE; the copy task at lookbacks $\\{L/4, L/2, L, 2L, 4L\\}$ measures beyond $L$, and a gain at $4L$ bought with a loss at $L$ is a trade-off.

Partial RoPE with MLA is a cross-link: its unrotated channels are not MLA's decoupled rotary slice. MLA rotates a separate small key slice and leaves the latent unrotated so the up-projection absorbs; partial RoPE rotates a fraction of content channels inside the head with no separate cache slice; a NoPE layer drops rotation for the whole layer.

### Local-Global Layouts: The Cache as a Dial <a id="attn-layouts" name="attn-layouts"></a>

A fraction $f\_g$ of layers are full-attention (global) and the rest use a sliding window of width $w$. The cache per sequence at context $n$ is

$$\text{bytes}(n) = 2 H\_{kv} d\_h e \cdot L \cdot \left(f\_g\\, n + (1 - f\_g)\\,\min(n, w)\right),$$

affine in $n$ with slope proportional to $f\_g$ and intercept proportional to $(1 - f\_g) w$. Gemma 4's windows are 512 tokens for E2B and E4B and 1,024 for 12B, 26B-A4B and 31B; the ratio is read from `layer_types`, not the card's prose. gpt-oss-120b alternates 128-token sliding windows with full layers: the cache grows 36,864 bytes per token and the windowed layers hold a bounded 4.7 MB per sequence. At short context below $w$ all layers grow; at long context global layers dominate, and maximum concurrency is set by that slope plus the bounded intercept. The ratio also sets effective attention span: tokens attend the full history only through global layers.

Two smaller refinements: **per-layer embeddings** (Gemma 4 E models) give each layer a small input embedding table indexed by token id, added or concatenated before the layer; it stores capacity in parameters and traffic rather than FLOPs, like the lookup-memory axis. **Differential attention** computes two query-key sets whose softmax maps are subtracted, cancelling common mass; it appears in one sentence and a check cell, not a full arm.

The release table (`tab_lm_attn_released`) records per model the sink (learned or absent), output gate, rotary scheme (full, partial with fraction, NoPE layers), local-global windows and layer ratio, and per-layer embedding, each with its source field. The positions table (`tab_lm_attn_positions`) records theta, rotated channels and static-pair count for Qwen3-8B, Qwen3.5-2B, GLM-4.5, gpt-oss-120b and K3.

### The Algebra of Sinks, the Margin and the Convex Hull <a id="attn-sink-algebra" name="attn-sink-algebra"></a>

Let real keys have logits $l\_1, \ldots, l\_n$ and values $v\_1, \ldots, v\_n$, with $V = \max\_j \lVert v\_j\rVert$, $Z = \sum\_i e^{l\_i} = e^{\mathrm{LSE}}$, and ordinary output $y = \sum\_j \hat p\_j v\_j$ with $\hat p\_j = e^{l\_j}/Z$. A learned zero-value sink adds a key of logit $s$; the softmax over $n + 1$ keys gives the real weights

<a id="eq_lm_sink_equiv" name="eq_lm_sink_equiv"></a>

$$p\_j = \frac{e^{l\_j}}{Z + e^{s}} = \frac{e^{\mathrm{LSE}}}{e^{\mathrm{LSE}} + e^{s}}\\,\frac{e^{l\_j}}{Z} = \sigma(\mathrm{LSE} - s)\\,\hat p\_j,$$

and sink weight $\sigma(s - \mathrm{LSE})$, so $y\_{\text{sink}} = \sigma(\mathrm{LSE} - s)\\,y$. The identity is exact and is an implementation trick: a kernel computes the real keys' $\mathrm{LSE}$, scales the standard output, and adds the sink's learned value if it has one. A per-head learned $s$ (gpt-oss) gives each head its own threshold; $\mathrm{LSE}$ grows with key count and logit magnitude, so the gate is context-dependent.

The **margin bound**: with a real sink token at position 0 of logit $l\_0$ and approximately zero value, and every other key's logit at most $l\_0 - m$ for $m \ge 0$:

<a id="eq_lm_sink_margin" name="eq_lm_sink_margin"></a>

$$\sum\_{j \ge 1} p\_j = \frac{\sum\_{j \ge 1} e^{l\_j}}{e^{l\_0} + \sum\_{j \ge 1} e^{l\_j}} \le \frac{n e^{l\_0 - m}}{e^{l\_0}} = n e^{-m},$$

using $n$ terms each at most $e^{l\_0 - m}$. With $\lVert v\_j\rVert \le V$, the output norm is at most $V n e^{-m}$, and $\lVert y\rVert \le \varepsilon$ follows from $m \ge \ln(n V / \varepsilon)$. The required margin grows by one natural-log unit per factor of $e$ in $n$; at $n = 2^{20}$ against $2^{14}$ the $\ln n$ term is 13.86 against 9.70 (full margins 18.5 against 12.9 include $\ln(V/\varepsilon)$). A fixed-margin sink loses its guarantee as context grows; the learned $s$ stays in range.

The **convex-hull baseline** without a sink:

<a id="eq_lm_sink_hull" name="eq_lm_sink_hull"></a>

$$\min\_{p \in \Delta\_n} \left\\| \sum\_{j=1}^{n} p\_j v\_j \right\\| = \mathrm{dist}\\!\left(0,\ \mathrm{conv}\\{v\_1, \ldots, v\_n\\}\right).$$

A zero value makes the distance zero; a learned zero-value sink adds the origin by construction; a gate bypasses the question because the output is multiplied after the combination. A sink adds the origin, a gate scales the result to zero, and the margin says how small a non-zero high-logit key can make the output.

### The Gate's Arithmetic, Its Parameter Cost and Its Gradient <a id="attn-gate-arith" name="attn-gate-arith"></a>

For one head the output gate is $y\_i = g\_i \odot (A\_i V)$ where $A\_i$ is normalized attention weights, $V$ values, and $g\_i = \sigma(W\_g x\_t)\_i$ of width $d\_h$ or $d\_v$. Qwen3.5 computes the gate from a doubled query projection: $2 H d\_h$ channels, first $H d\_h$ queries and second $H d\_h$ gate logits, sharing the input and adding $H d\_h d$ weights per layer. With 8 heads of width 256 that is $H d\_h = 2{,}048$ gate channels, adding $2{,}048 \times d$ parameters per layer; FLOPs are $2 H d\_h d$ per token, the query projection's second half.

The gradient has two factors and a saturation: with $z\_i$ gate logits and $u\_i = (A\_i V)\_i$, $y\_i = \sigma(z\_i) u\_i$; the gradient is $\sigma(z\_i)$ for $u\_i$ and $\sigma(z\_i)(1 - \sigma(z\_i)) u\_i$ for $z\_i$. At $\sigma(z\_i)$ near zero output and gradient vanish; near one the gate is open and its derivative vanishes. A closed gate cannot easily reopen, so initialization and bias matter. The **swish** variant $\mathrm{swish}(z) = z\\,\sigma(z)$ is unbounded above and can amplify, not a drop-in "gate to zero"; it is a separate library arm. Placement matters: before the output projection the gate width is $d\_v$ or $d\_h$; after, width $d$ and map $d \times d$. Qwen3.5's gate is on the head's output before projection, transcribed by `RefinedAttention(gate='sigmoid')`; a per-channel gate suppresses individual channels, while a per-head scalar gate would be only $H$ parameters and is not used.

The T0 toy trains one attention layer with baseline, sink and gate arms to the same loss; all reach the toy's loss within noise, and the claim is the diagnostic difference. Checks compare the sink identity against a concatenated softmax and the gate against a literal Qwen3.5 transcription.

### Rotary Frequencies, Static Pairs and Interleaving <a id="attn-rotary" name="attn-rotary"></a>

RoPE rotates each adjacent (or half-split) pair of channels by an angle proportional to position: for pair $k$ at position $t$, angle $t \omega\_k$ with $\omega\_k = \theta^{-2k/d\_h}$ for $k = 0, \ldots, d\_h/2 - 1$. The pair's contribution to the query-key dot product oscillates with position difference $\Delta = t - s$ as $\cos(\Delta \omega\_k)$, $\sin(\Delta \omega\_k)$; a pair with period $2\pi/\omega\_k$ much larger than the context sees $\Delta \omega\_k \ll 1$ everywhere and contributes nearly constant $\cos \approx 1$, $\sin \approx 0$ — a **static pair**. Qwen3.5-2B with $\theta = 10^7$ has 10 of 32 pairs static at 262,144; the cutoff is $\omega\_k \lt 2\pi/n$. Partial RoPE rotates only the first $p\_{\text{rot}} d\_h$ channels — the high-frequency pairs — leaving long-wavelength pairs unrotated. The theta below which no pair is static solves the lowest-frequency pair $\theta^{-2(d\_h/2-1)/d\_h} \ge 2\pi/n$; with the large-<span></span>$d\_h$ approximation $\theta \ge n/(2\pi)$, for $n = 262{,}144$ this is $\theta \ge 41{,}715$, and the exercise's "about $5.9 \times 10^4$" is the exact finite-<span></span>$d\_h$ count.

**Rotation layout** is a convention mismatch: adjacent-pair rotation (the book's `_rope` rotates $(x\_0, x\_1), (x\_2, x\_3), \ldots$) versus half-split (Transformers rotates $x\_k$ with $x\_{k + d\_h/2}$). The layouts are permutations; a model trained in one loaded into code assuming the other must permute at load, and the notebook's loader does so with a permutation test. Partial RoPE applies its fraction in whatever layout the model uses. `RefinedAttention` carries `rope_frac` and a layout flag, checked against `apply_rotary_pos_emb` of `modeling_qwen3_5.py`.

**Interleaved NoPE layers** set rotation to identity for a subset of layers — every fourth in SmolLM3-3B — rather than a subset of channels. A NoPE layer's attention is content-based similarity, with position only from content (the causal mask still tells a query which positions exist). Rotary frequencies extend imperfectly, content attention is not tied to a frequency, so a mixed stack can generalize better. The measurement is the copy task at lookbacks beyond training length with no scaling; the notebook's fourth arm combines partial RoPE at 0.25 with every fourth layer NoPE; a gain at $4L$ with a loss at $L$ is a trade.

### Window Masks, Bounded Caches and the Cost of Attention with Windows <a id="attn-window-cost" name="attn-window-cost"></a>

A sliding-window layer masks every query to the previous $w$ keys plus itself; the mask is a causal band and the cache stores the most recent $w$ keys and values per layer. Per query token the score and value products cost $2 H d\_h \min(n, w)$ FLOPs per layer, and the cache reads $2 H\_{kv} d\_h e \min(n, w)$ bytes per token per layer, so the per-token FLOPs' context slope is multiplied by $f\_g$ plus $w/n$ times the local fraction once the window saturates. A model with window 128 and one full layer in four grows at a quarter of the full model's slope after 128 tokens; at 128,000 context the bounded part is the local layers' fixed caches $2 H\_{kv} d\_h e \cdot w$ each. gpt-oss-120b's alternating pattern has 36,864 growing bytes per token and a bounded 4.7 MB per sequence — the total fixed caches across windowed layers, not per token. A serving engine's cache capacity at context $n$ is the sum of global layers' $n$-token caches and local layers' $w$-token caches; maximum concurrency at fixed memory is that capacity divided by the per-sequence total.

Windows interact with sinks and eviction: a windowed layer with sinks keeps a few initial tokens (StreamingLLM) beside the recent window so the softmax denominator has a stable place for unused mass, the training-free relative of a trained windowed model. A trained local-global model makes a fraction of layers global so tokens attend the full context there; window layers' masks are architecture, not eviction, and their cache never exceeds $w$ entries. The mask must be causal within the window, verified against the band mask of [Windowed Linear Attention](03_transformers-01-the-transformer-block.md#subsec_attn-receptive-field).

Per-layer fields: `layer_types` names each mixer and `sliding_window` is the width (or a per-layer list). The list is the source of truth for $f\_g$; cards' prose ratios are not used. A non-uniform list (gpt-oss's alternation) is summed per layer as in the general cache formula; checks verify the sum against `d2l.config_memory`, and `sliding_window` null is full attention, not window zero.

### What the Released Configurations Show <a id="attn-released" name="attn-released"></a>

The refinements differ in age and prevalence. Learned sinks appear in gpt-oss as per-head sink logits; output gates in Qwen3.5's doubled query projection; partial RoPE at a quarter of channels in Qwen3.5 with $\theta = 10^7$ and 256-wide heads; interleaved NoPE in SmolLM3-3B; local-global windows in Gemma 4 (512 for E2B/E4B, 1,024 for 12B/26B-A4B/31B, ratio from `layer_types`) and gpt-oss's alternating 128-token windows. `tab_lm_attn_released` collects these per model with the field name; the configuration is the source, card prose a pointer checked against it. The family is a menu; hybrid models' attention layers can similarly carry a gate and partial RoPE.

The opening probe's metrics are pointers: the three models show different first-token mass, residual ratios and gate-value fractions. Concluding a gate lowers first-token mass because Qwen3.5 has both reads a confounded correlation; the trained 138-million-parameter arm is the controlled experiment, and even there the four variants share a reference recipe that is not the released models'. The honest claim: each mechanism is measurable at small scale and released configurations show they are used; that any released model's loss is lower because of one is outside what the chapter measures.

Configuration-reading checks recur: read `layer_types` for the window ratio; `sliding_window` null means full attention; read `rope_theta` and `rope_scaling` before counting static pairs; `rope_frac` applies to the first channels in the library convention, with half-split layouts permuted at load; a doubled query projection is split at load; a learned sink's logit is per-head.

### The Diagnostic Battery and the Noise Floor <a id="attn-diagnostics" name="attn-diagnostics"></a>

**First-token mass** is the attention weight a query at position 64 assigns to position 0, read from eager attention weights on a 2,000-token passage, per head and averaged over queries with the head axis reported. **Residual magnitude** is the residual stream's largest coordinate over the median, with the layer and position of the maximum reported (a massive channel at the first token and at a delimiter are different mechanisms). **Gate activity** is the fraction of gate values below a threshold for models with gates; a model without a gate reports absent rather than zero. The three are cheap, deterministic on fixed passages, and each has a null reading on a small reference model.

The **first-divergence rule** compares per-layer outputs with a reference implementation, flagging the first layer whose relative error exceeds three times the previous layer's. A discrepancy at layer 0 growing smoothly is a global convention (embedding scale, norm epsilon, rotary layout); a jump at one layer is a layer-level mismatch (gate split, partial-rotary permutation, norm convention); a final-layer-only difference is a head or loss issue. The noise floor is measured on the same prompts: the bf16-versus-fp32 difference of the same implementation, so logits against Transformers are compared with twice that floor rather than a fixed tolerance. Limits: probes are confounded observations, first-divergence localizes but does not explain, and trained arms are at a smaller scale; differences below repeat spread, twice the noise floor, or with bootstrap intervals covering zero are reported as no difference detected.

### What the Notebook's Claims Establish <a id="attn-limits" name="attn-limits"></a>

Claims are bounded by the reference recipe's scale and the four arms' design. The 138-million-parameter model's absolute losses are not released models'; a variant's win or tie is within seed noise. First-token mass and residual magnitude depend on the probe's passages (2,000 tokens from the book's corpus), query position (64) and head set; claims compare arms on the same probe rather than against released models' probes. Copy accuracy beyond training length is a small synthetic measure; open-ended loss beyond $L$ against within $L$ is a hypothesis about long-context training, not proof of extrapolation. The local-global formula is exact arithmetic checked with `d2l.config_memory`; the serving consequence is the systems chapters' measurement.

Interactions are not all measured: sink plus gate, partial RoPE with sink, windowed layer with sink — released models combine them while notebook arms isolate each against baseline. A controlled factorial is beyond the chapter's budget; a fifth arm (per-layer embeddings) in the exercises shows the follow-up shape. Checks against library oracles (`GptOssAttention`, `Qwen3_5Attention`, `apply_rotary_pos_emb`) guarantee the arms compute what their names say; seed ranges and paired intervals provide noise-level guarantees, and claims survive both.

Answer: unused mass goes to a sink; a learned sink is an extra zero-value key scaling output by $\sigma(\mathrm{LSE} - s)$; a gate grants a learned zero without a sink; partial RoPE and NoPE trade rotation for extrapolation; local-global layouts make the cache a dial.

### Worked Window and Cache Numbers for Released Layouts <a id="attn-window-numbers" name="attn-window-numbers"></a>

For gpt-oss-120b's alternating 128-token windows, growing layers' per-token bytes are 36,864: with 36 layers alternating, 18 growing layers each store $2 H\_{kv} d\_h e = 2 \times 8 \times 64 \times 2 = 2{,}048$ bytes per token, and $18 \times 2{,}048 = 36{,}864$; the 18 windowed layers each hold at most $128 \times 2{,}048 = 262{,}144$ bytes per sequence, so $18 \times 262{,}144 = 4{,}718{,}592$ bytes $= 4.7$ MB. All 36 layers full attention would grow at $36 \times 2{,}048 = 73{,}728$ bytes per token and hold 9.66 GB at 131,072 tokens; alternating holds $36{,}864 \times 131{,}072 + 4{,}718{,}592 = 4.83$ GB plus 4.7 MB. Below 128 tokens both patterns store every key; between 128 and 131,072 windowed layers saturate and only growing layers pay the slope.

Gemma 4 uses windows 512 (E2B, E4B) and 1,024 (12B, 26B-A4B, 31B), with $f\_g$ from `layer_types`. For uniform $f\_g$ and window $w$, $2 H\_{kv} d\_h e \cdot L \cdot (f\_g n + (1 - f\_g)\min(n, w))$: at $n \le w$ all layers grow; at $n \gt w$ the slope is $f\_g$ times the full model's and the intercept is $(1 - f\_g) L \cdot 2 H\_{kv} d\_h e \cdot w$. Windowed layers stop growing, so at 32K global layers dominate, while at 1K the classes are nearly equal. A window above maximum context never binds, so check the window against maximum context before quoting a saving. The mask follows the layer list: `sliding_attention` gets a band of width `sliding_window` plus the causal diagonal, `full_attention` the full causal triangle; the check against the band mask of [Windowed Linear Attention](03_transformers-01-the-transformer-block.md#subsec_attn-receptive-field) is the identity.

### What the Notebook Measures <a id="attn-notebook" name="attn-notebook"></a>

The notebook asks what a learned sink, a gated output, and partial RoPE with NoPE layers each change in loss, first-token mass, maximum activation and length generalization when trained from the start. Its model is the reference scale (138 million active parameters); arms are baseline (GQA, full RoPE, QK-norm), sink, sigmoid gate, and partial RoPE at 0.25 with every fourth layer NoPE. All four train on the same tokens; seed 0 for all, seeds 1 and 2 for baseline to measure noise $\sigma$; about thirty minutes each on one A100, about three and a half hours total.

Metrics: validation loss on `lm-fwedu-val`; attention mass on position 0 from query 64; maximum-to-median residual magnitude; copy accuracy against lookbacks $\\{L/4, L/2, L, 2L, 4L\\}$ on `d2l.repeat_copy_task`; loss beyond $L$ against within $L$; throughput and parameter count. Checks precede runs: `RefinedAttention(sink=True)` against Transformers' `GptOssAttention` on a small configuration within $10^{-5}$; `RefinedAttention(gate='sigmoid')` against a literal `Qwen3_5Attention` transcription within $10^{-5}$; partial RoPE against `apply_rotary_pos_emb` of `modeling_qwen3_5.py` within $10^{-6}$; interleaved against half-split layouts exactly up to permutation; the window mask against the band mask; parameter counts against `config_stats`. The T0 toy checks the sink identity against a concatenated softmax exactly and against $\sigma(\mathrm{LSE}-s)$ times SDPA within $10^{-6}$, bisects the margin for $n = 2^k$, $k = 1$ to 14, with slope one in $\ln n$, and checks partial-rotary static-pair counts against brute force.

Four claims survive noise: first-token mass falls beyond noise in sink and gate arms; loss ties within two sigma are expected and reported as ties; copy accuracy beyond $L$ carries a bootstrap over 64 sequences; a gain at $4L$ with a loss at $L$ is a trade-off. Reused pieces: `d2l.train_lm_steps`, `d2l.load_reference_model`, `d2l.load_hf`, `d2l.GQAAttention`, `d2l.rope`, `d2l.config_stats`, `d2l.paired_bootstrap`; the T1 reduction uses `d2l.GPT` at width 256, six blocks, context 256, three seeds per variant; released-model probes fit in 12 GiB with eager attention at 2K. Artifact: `lm-arch-refine-logs`.

### Summary <a id="summary-4" name="summary-4"></a>

- A softmax head's output is a convex combination of its values and cannot be zero without a sink, a gate or a value at the origin; most GPT-2-class heads park a third to half of their attention mass on the first token.
- A learned sink logit $s$ is one extra key of logit $s$ and zero value: output is standard attention scaled by $\sigma(\mathrm{LSE} - s)$; a zero-value key exceeding others by $m$ bounds output norm by $n V e^{-m}$, so the margin grows as $\ln(nV/\varepsilon)$ and reaches about 18.5 at $2^{20}$ keys.
- An output gate multiplies the head's output by a sigmoid gate from the hidden state (Qwen3.5's doubled query projection, $H d\_h d$ extra parameters per layer); it lets a head emit zero without a sink, with saturation as failure mode.
- Partial RoPE rotates only the first fraction of channels and leaves low-frequency pairs static (10 of 32 for Qwen3.5-2B at $\theta = 10^7$, 262,144); interleaved NoPE drops rotation in every fourth layer (SmolLM3-3B); extrapolation without scaling measures the architecture, and partial RoPE's unrotated channels are not MLA's decoupled slice.
- Local-global layouts make the cache a dial: $2 H\_{kv} d\_h e L(f\_g n + (1-f\_g)\min(n,w))$; Gemma 4's windows are 512 (E2B, E4B) and 1,024 (12B, 26B-A4B, 31B); gpt-oss-120b's 128-token windows give 36,864 growing bytes per token against a 4.7 MB bounded cache. Per-layer embeddings (Gemma 4 E) and differential attention are one-paragraph pointers; 138M arms report first-token mass falls for sink and gate, loss ties, and copy accuracy beyond $L$.

### Exercises <a id="exercises-4" name="exercises-4"></a>

1. **(derive) Cache bytes for a ratio and window.** For global ratio $f\_g$, window $w$ and context $n$, derive cache bytes per sequence from the local-global formula and evaluate at $n = 131{,}072$ for gpt-oss-120b: 4.83 GB growing against 9.66 GB all-global, and 4.72 MB bounded.
1. **(derive) The sink as a gate.** Show a head with sink logit $s$ and zero value outputs $\sigma(\mathrm{LSE} - s)$ times standard attention, and derive the margin $m \ge \ln(n V/\varepsilon)$ for a zero-value key to bound output norm by $\varepsilon$.
1. **(derive) Static rotary pairs.** For $r = 64$ and $\theta = 10^7$, count rotary pairs whose wavelength exceeds a 262,144-token context (10) and find the $\theta$ below which no pair is static (about $5.9 \times 10^4$).
1. **(measure) Window size against loss.** At T1, compare window sizes 128, 512 and 1,024 on the local-global arm and report loss, copy accuracy and cache bytes at fixed context.
1. **(open) Per-layer embeddings as a fifth arm.** Add a per-layer input table of vocabulary size at small width to the T1 arms with three seeds, and report loss, memory and the table's parameter share against the four arms.
