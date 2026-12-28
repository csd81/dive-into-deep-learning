# Advanced Architectures — Part 1 of 3

Part 1 of 3 of [Advanced Architectures](15_architectures.md).

## Architecture Configurations <a id="sec_lm_reading_architectures" name="sec_lm_reading_architectures"></a>

The configuration files of Qwen3-0.6B and Gemma 4 E2B do not yield the cards' parameter counts from the obvious fields: flattening Qwen3-8B and DeepSeek-V4.1-Flash gives 26 keys against 87, and one repository carries three different "parameter counts" — a 552B backbone in the report, 763,205,315,794 elements in the safetensors index, and the $12 L d^2$ estimate — none of which agree, each right for a different question. This section asks what a technical report leaves out and how the reader notices.

### The Configuration File and Its Canonical Form <a id="arch-config-file" name="arch-config-file"></a>

A released `config.json` has a flat core (model type and class, vocabulary $V$, hidden width $d$, layer count $L$, head counts, feed-forward width, activation and norm constants, position limits, dtype) plus optional family-specific fields: a per-layer mixer list, a latent KV rank, expert counts and grouping, a residual multiplier, hash-table dimensions, multi-token-prediction heads and a quantization block. A dense Qwen3-0.6B file has about two dozen fields; DeepSeek-V4.1-Flash has 87. Reading them needs a canonical form independent of family spelling.

| concept | common spellings | canonical field |
|---|---|---|
| hidden width | `hidden_size`, `d_model`, `n_embd` | `d` |
| layer count | `num_hidden_layers`, `n_layer`, `num_layers` | `L` |
| query heads | `num_attention_heads`, `n_head` | `H` |
| key-value heads | `num_key_value_heads`, `n_head_kv` | `H_kv` |
| head width | `head_dim`, `d_head` | `d_h` (default $d / H$) |
| feed-forward width | `intermediate_size`, `n_inner` | `f` |
| vocabulary | `vocab_size` | `V` |
| maximum positions | `max_position_embeddings`, `n_positions` | `n_{\text{max}}` |
| rotary fraction | `partial_rotary_factor`, `rotary_pct` | `p_{\text{rot}}` (default 1) |
| tied output head | `tie_word_embeddings` | `tied` (default false) |

Three defaults matter because they are silent when wrong. `head_dim` defaults to $d/H$; Qwen3 sets 128 with $d=1{,}024$ and 16 heads, giving a query width of 2,048 rather than 1,024, so a reader assuming $H d\_h = d$ miscounts. `tie_word_embeddings` defaults to false; a tied checkpoint counted as untied doubles its embedding table (Qwen3-0.6B's 596,049,920 includes one table, Qwen3-8B's 8,190,735,360 includes two). `partial_rotary_factor` defaults to one and is sometimes expressed as a pair of dimensions. Each filled default carries a visible note and the source field.

Lists are indexed by layer. `layer_types` names each mixer (`full_attention`, `sliding_attention`, a linear-attention name, or a family string); `num_key_value_heads` and `kv_lora_rank` may be scalars or per-layer lists; `compress_ratios` includes extra MTP entries (43 for a 40-layer V4). The canonicalizer checks every per-layer list against $L$ (or $L$ plus declared MTP heads) and never pads: a short list is a configuration error. Nested configurations (`text_config`, `vision_config`, `audio_config`) are flattened to prefixed components; Qwen3.5-2B's 1,881,825,088 text-backbone, 331,416,576 vision and 60,828,160 MTP parameters are three such components in one file.

Neighbouring metadata is not the configuration: `generation_config.json` holds sampling defaults; `tokenizer_config.json` the chat template and special tokens; `quantization_config` the storage format and scales; and `model.safetensors.index.json` the tensor-to-shard map and total size. Read architecture first, then quantization, tokenizer and generation as provenance, and the index last as the independent census; disagreements are printed with both values.

Unconsumed keys — training flags, family-specific scalars, fields newer releases added — go to a `notes` list with name and value; nothing is guessed. The canonical output is the derived numbers, the consumed fields with sources, and the unconsumed fields in `notes`.

### The Design Axes of a Configuration <a id="arch-axes" name="arch-axes"></a>

The fields group into design axes that the rest of the chapter takes one at a time:

| axis | fields | section |
|---|---|---|
| token mixing | `layer_types`, `full_attention_interval`, `sliding_window`, `index_topk`, `compress_ratios` | 31.4 to 31.6 |
| KV layout | `num_key_value_heads`, `kv_lora_rank`, `kv_source_layer_ids` | 31.3 |
| feed-forward | `num_experts`, `num_experts_per_tok`, `moe_intermediate_size`, `n_group`, `topk_group` | 31.2 |
| lookup memory | `engram_*`, `ngram_*`, `ple_*` | 31.2 |
| residual and norms | `hc_mult`, `hc_count`, `mhc`, `attn_res_block_size`, QK-norm | 31.7 |
| positions | `rope_theta`, `partial_rotary_factor`, `rope_scaling`, NoPE | 31.4 |
| output heads | `num_nextn_predict_layers`, `mtp_*`, `dspark_*` | 29.5 |
| tokenization and numerics | `vocab_size`, tied embeddings, `quantization_config`, `expert_dtype` | 20.6, 21.3, 28 |

`d2l.LayerSpec` names the mixer (`gqa`, `swa`, `mla`, `dsa`, `gdn`, `kda`, `lightning`, `csa2`) and the feed-forward kind (`dense`, `moe`, `latent_moe`); `@d2l.register_arch(model_type)` registers a plan of at most thirty lines, the only model-specific code. `d2l.config_stats(config)` returns a `ConfigStats` with `total_params`, `active_params`, `params_by_group`, `flops_fixed`, `flops_per_ctx_token`, `cache_bytes_per_token`, `cache_bytes_bounded`, `state_bytes` and `layers`, plus `flops_per_token(ctx, mode)` and `cache_bytes(ctx)`.

### What Each Axis Means and Where It Shows <a id="arch-axes-detail" name="arch-axes-detail"></a>

**Token mixing** is what each layer does with context: `full_attention` attends every previous token, `sliding_attention` a window of width `sliding_window` (possibly with learned sinks), sparse attention only the blocks its indexer selects, and linear attention (gated DeltaNet or KDA) carries a fixed recurrent state. A hybrid states `layer_types` directly or generates it from `full_attention_interval` (every $j$-th layer full); the two must produce the same per-layer list. The mixer determines which layers add to the per-token cache and which to the sequence state.

**KV layout** describes how attention keys and values are represented: `num_key_value_heads` for grouped-query attention (equal to query heads for MHA, one for MQA), `kv_lora_rank` plus `qk_rope_head_dim` for MLA, and `kv_source_layer_ids` for cross-layer reuse. A configuration may hold one layout per layer, so cache arithmetic is per layer.

**Feed-forward** is dense (`intermediate_size`, activation) or sparse (`num_experts`, `num_experts_per_tok`, `moe_intermediate_size`), with shared experts, `scoring_func`, routing groups (`n_group`, `topk_group`), `norm_topk_prob`, `decoder_sparse_step` and the auxiliary coefficient. A latent mixture adds `routed_expert_hidden_size`, a second width that never appears as `hidden_size`. This axis is owned by [Mixture-of-Experts Design at Scale](#sec_lm_moe_design).

**Lookup memory** collects tables that store facts rather than multiply them: hashed n-gram tables (`engram_*`, `ngram_*`) and per-layer embeddings (`ple_*`). They count in parameters and decode traffic but add no matrix-product FLOPs; V4.1-Flash's 196.6 billion table elements beside its 552-billion backbone are the caution.

**Residual and norms** covers the ordinary residual add, the multi-stream residual of `hc_mult` and `hc_count`, `attn_res_block_size`, QK-norm and norm placement. An `hc_mult` of four means four streams where a reader might assume one, and the projections' shapes must match. The axis is owned by [The Residual Stream across Depth](15_architectures-03-learned-sparse-attention.md#sec_lm_residual_stream).

**Positions** is the rotary scheme — `rope_theta`, `partial_rotary_factor`, `rope_scaling` — and the NoPE layers that omit positions. A mixed scheme is read from the configuration's list. The axis belongs to [Softmax Attention Refinements](15_architectures-02-latent-attention-and-cross-layer-kv-sharing.md#sec_lm_attention_refinements) and [Latent Attention and Cross-Layer KV Sharing](15_architectures-02-latent-attention-and-cross-layer-kv-sharing.md#sec_lm_mla).

**Output heads** is the vocabulary projection (tied or untied) and the multi-token-prediction heads of `num_nextn_predict_layers` with their `mtp_*` or `dspark_*` fields. An MTP head is a whole extra layer's weights — DeepSeek-V3's 13.5 billion elements — stored even when deployment does not use it; [Section 29.5](13_inference-02-speculative-decoding.md#sec_lm_drafters) owns the method.

**Tokenization and numerics** covers vocabulary padding, tied versus untied heads, stored dtype, quantization configuration and `expert_dtype`. A padded vocabulary counts in the embedding table; a packed fp4 or MXFP4 checkpoint's elements are not its bytes and the header gives the packed shape. Tokenization is [Chapter 20](04_data.md#chap_lm_data), quantization [Chapter 28](12_compression.md#chap_lm_compression); here the axis supplies the count and byte multiplier.

Shape constraints catch confusions before any count is believed: projection inputs equal the stream width (times residual streams); head dimensions times head count equal projection output width; active experts do not exceed total experts; per-layer lists match layer count; declared dtype or quantization contradicting header shapes is flagged. `d2l.check_config` prints violated constraints.

### From Fields to Parameters, FLOPs and Cache <a id="arch-derived" name="arch-derived"></a>

For a dense GQA block of width $d$, $H$ query heads and $H\_{kv}$ key-value heads of width $d\_h$, and a SwiGLU feed-forward of width $f$, attention holds $2 d H d\_h + 2 d H\_{kv} d\_h$ parameters (query and output projections each $d \times H d\_h$, key and value each $d \times H\_{kv} d\_h$) and the feed-forward holds $3 d f$, plus norms and biases. The total sums over layers plus embedding and untied head, tied tensors counted once. When $H d\_h = d$ the attention term is $2d^2 + 2 d H\_{kv} d\_h$; when it is not (Qwen3-0.6B's 16 heads of width 128 at $d=1{,}024$), the query and output projections are rectangular. Active parameters are those multiplied per token: a mixture counts shared and non-expert weights in full and routed experts at the top-<span></span>$k$ share. FLOPs per token are affine in context length,

$$\text{FLOPs}(\ell) = \text{flops\\_fixed} + \ell \cdot \text{flops\\_per\\_ctx\\_token},$$

because feed-forward and projections cost a fixed amount while attention adds a term proportional to $\ell$. Cache per token for dense GQA is $L \cdot 2 H\_{kv} d\_h e$; an MLA layer comes from `kv_lora_rank` plus `qk_rope_head_dim`; a linear layer holds a fixed state in `state_bytes` instead. Qwen3-8B's row is 8,190,735,360 elements and 147,456 cache bytes per token in bf16, $36 \cdot 2 \cdot 8 \cdot 128 \cdot 2$.

Residuals are named rather than absorbed. gpt-oss-20b and 120b differ from their headers by 768 and 4,608 elements, the router biases ($24 \times 32$ and $36 \times 128$); DeepSeek-V3's 671.0B backbone against 684.5B in the index is its 13.5B MTP module; Qwen3.5-2B splits into 1,881,825,088 text, 331,416,576 vision and 60,828,160 MTP. V4.1-Flash's stated 890 bytes of global KV per token follows from 2.5 cache entries per token (three ratio-2 encoder layers and one ratio-1 layer among the `kv_source_layer_ids`) times 288 bytes of 512-channel fp4 latent with block scales plus 68 bytes of indexer key — an inferred layout marked as an assumption.

### Worked Parameter Counts <a id="arch-worked" name="arch-worked"></a>

For Qwen3-8B, $d = 4{,}096$, $L = 36$, $H = 32$, $H\_{kv} = 8$, $d\_h = 128$, $f = 12{,}288$, $V = 151{,}936$, untied: query and output projections $2 d H d\_h = 33{,}554{,}432$; key and value $2 d H\_{kv} d\_h = 8{,}388{,}608$; attention 41,943,040; SwiGLU $3 d f = 150{,}994{,}944$; a block's matrices 192,937,984, plus norms 192,946,176; thirty-six blocks 6,946,062,336; embedding and head $2 V d = 1{,}244{,}659{,}712$; final norm 4,096. The sum is 8,190,726,144 against the index's 8,190,735,360, a residual of 9,216 (the QK-norm weights are $36 \times (4{,}096 + 1{,}024) = 184{,}320$, larger than the difference, showing the residual mixes norm layout details). The dominant terms (feed-forward, attention, two vocabulary tables) account for 99.9 percent.

Qwen3-0.6B is the same arithmetic with a rectangular projection: $d = 1{,}024$, $L = 28$, $H = 16$, $H\_{kv} = 8$, $d\_h = 128$, $f = 3{,}072$, $V = 151{,}936$, tied. Query and output $2 \times 1{,}024 \times 2{,}048 = 4{,}194{,}304$; K and V $2 \times 1{,}024 \times 1{,}024 = 2{,}097{,}152$; attention 6,291,456; feed-forward $3 \times 1{,}024 \times 3{,}072 = 9{,}437{,}184$; a block 15,728,640 plus norms; twenty-eight blocks 440,401,920 plus norms; tied embedding/head 155,582,464; total 596,049,920, matching the index. Using the square form $d^2$ for query and output would undercount by 4.2 million per layer, 117 million over the model.

Qwen3-30B-A3B has $d = 2{,}048$, $L = 48$, $H = 32$, $H\_{kv} = 4$, $d\_h = 128$, expert width $f\_{\text{expert}} = 768$, $E = 128$, top-<span></span>$k = 8$. One layer's attention is $2 \times 2{,}048 \times 4{,}096 = 16{,}777{,}216$ plus $2 \times 2{,}048 \times 512 = 2{,}097{,}152$, or 18,874,368; the router is $d E = 262{,}144$; routed experts are $E \times 3 d f\_{\text{expert}} = 603{,}979{,}776$; a layer is 623,116,288, forty-eight layers 29,909,581,824, plus embedding and head $622{,}329{,}856$, giving about 30.53 billion total. Active per token: $18{,}874{,}368 + 262{,}144 + 8 \times 3 \times 2{,}048 \times 768 = 56{,}874{,}752$ per layer, 2.73 billion over layers, about 3.35 billion with embedding and head. Both counts come from the same fields.

A latent mixture adds a projection pair and shrinks the routed width: Kimi K3's full-width experts would hold 59.2 billion parameters, its latent-width experts 29.6 billion, and the $2 d d\_l$ projections about 0.17 percent of the total. The formula is $E \times 3 d\_l f$ plus $2 d d\_l$ plus shared experts; the ratio $2 d d\_l / (E \cdot 3 d\_l f)$ shows the projections are negligible at large $E$.

Every worked count ends with a group census (embedding, head, attention, linear mixer, dense feed-forward, routed and shared experts, router, norms, lookup tables, MTP, vision), each with derived value, header value, difference and explanation: the total can agree while two groups disagree in opposite directions.

### Cache and State Bytes for Every Mixer <a id="arch-cache" name="arch-cache"></a>

Three regimes appear. A **full-attention GQA layer** stores $2 H\_{kv} d\_h e$ bytes per token for $e$ bytes per element; $L$ such layers store $L \cdot 2 H\_{kv} d\_h e$. An **MLA layer** stores the compressed latent and decoupled rotary key, $(r\_{kv} + d\_{\text{rope}}) e$ bytes per token, plus the indexer key when present. A **sliding-window layer** stores at most `sliding_window` tokens, $2 H\_{kv} d\_h e \cdot \min(\ell, W)$ per sequence; a **linear-attention layer** stores a fixed recurrent state per sequence and layer in `state_bytes`. With `layer_types` telling which term applies,

$$\text{cache\\_bytes}(\ell) = \sum\_{l \in \text{full}} 2 H\_{kv,l} d\_{h,l} e \\, \ell + \sum\_{l \in \text{swa}} 2 H\_{kv,l} d\_{h,l} e \\, \min(\ell, W\_l) + \sum\_{l \in \text{MLA}} (r\_{kv,l} + d\_{\text{rope},l}) e \\, \ell + \sum\_{l \in \text{linear}} \text{state}\_l.$$

`cache_bytes_per_token` is the slope of the full and MLA sums for long $\ell$; `cache_bytes_bounded` is the asymptotic per-sequence total including windows and states, which a long-context server provisions.

Qwen3-8B: $36 \cdot 2 \cdot 8 \cdot 128 \cdot 2 = 147{,}456$ bytes per token; 32,768 tokens hold 4.83 GB in bf16. An MLA stack on DeepSeek-V3-like numbers — 61 layers with $r\_{kv} = 512$ and $d\_{\text{rope}} = 64$ at two bytes — gives $61 \cdot (512 + 64) \cdot 2 = 70{,}272$ bytes per token, 9.0 GB at 128k; a GQA stack with 128 KV heads of width 64 would need 2.0 million bytes per token. An MLA configuration's `num_key_value_heads` can stay at a compatibility value (128 for V3) that means nothing for the cache. A hybrid's cache is the mixed sum: slope from full and MLA layers, intercept from windows and states.

The recurrent state's formula is explicit: a gated DeltaNet or KDA layer carries a state matrix per head plus decay scalars; with $H$ heads, head width $d\_h$ and state dimension $d\_s$, the state is $H d\_h d\_s e$ bytes per sequence per layer, independent of length. At short context the state term can dominate; at long context the full layers' slope does. The `state_bytes` field is this sum, used as the lower bound in [Hybrid Models at Scale](15_architectures-03-learned-sparse-attention.md#sec_lm_hybrids_at_scale).

### FLOPs, Active Parameters and the Two Phases <a id="arch-flops" name="arch-flops"></a>

`flops_per_token(ctx, mode)` composes fixed and context terms. Forward matrix products cost $2 P\_{\text{active}}$ FLOPs per token; attention adds a context term: with $H$ query heads of width $d\_h$, one query pairs with $\ell$ keys on average (more precisely $(\ell + 1)/2$) and each pair costs $2 H d\_h$ for the score plus $2 H d\_h$ for the weighted sum, so the causal term is $2 H d\_h \ell = 2 d\_q \ell$ per layer per token, $d\_q = H d\_h$; over $L$ layers `flops_per_ctx_token` $= 2 L d\_q$. Sliding-window layers cap pairs at $\min(\ell, W)$; sparse layers add the indexer and selected blocks; linear layers contribute to `flops_fixed`. Training multiplies by three (forward plus backward), and the backward of attention carries the same factor. The vocabulary head adds $2 V d$ per supervised token if counted as compute.

For Qwen3-8B, `flops_per_ctx_token` $= 2 \times 36 \times 4{,}096 = 294{,}912$; the forward attention term is 1.21 GFLOPs per token at $\ell = 4{,}096$ against fixed $2P = 16.38$ GFLOPs (7.4 percent, the $\varepsilon\_a \approx 7$ percent quoted in the parallelism sections), 9.66 GFLOPs at 32,768 (59 percent), and 38.6 GFLOPs at 131,072. For Qwen3-0.6B, `flops_per_ctx_token` $= 2 \times 28 \times 2{,}048 = 114{,}688$ and fixed $1.19$ GFLOPs; at 32,768 attention is 3.76 GFLOPs, more than three times the linear work.

Prefill processes $\ell$ tokens at once: weights read once, matrix products $2 P\_{\text{active}} \ell$, attention $\sim 2 L d\_q \ell^2$; it is compute-bound above the ridge. Decode generates one token against a cache of $\ell$ keys: the same $2 P\_{\text{active}} + 2 L d\_q \ell$ FLOPs, but each token reads $2P$ bytes of weights, so decode is memory-bound on weights until the batch is large; the attention term reads $2 H\_{kv} d\_h e \\, \ell$ bytes per token per layer. A reported FLOPs-per-token figure must name its phase and multiplier: forward-only, forward plus backward (three times), or a decode bandwidth number.

### The Design Table and Reading a Report <a id="arch-table" name="arch-table"></a>

`d2l.design_table(registry, core_only=True)` regenerates one row per model and one column per axis from pinned configurations: release date, family, total and active parameters, active fraction, layers, attention mix, cache bytes per token, state bytes, expert count, top-<span></span>$k$, shared count, score function, dense-prefix layers, position scheme, residual scheme, shipped heads and weight dtype. A generated table cannot silently disagree with its configurations.

A report is read with a schema: architecture fields tagged disclosed, in-config or inferred; training fields recording tokens, stages, optimizer and precision; systems fields recording parallelism, hardware and MFU; each claim carrying an evidence type (ablation, final-model-only or none), baseline and budget. `d2l.ReportSchema` and `d2l.check_report` hold it, and reconciliation is recorded in each row's `axis_notes`. DeepSeek's releases are worked examples of configurations as diffs (V2 MLA; V3 sigmoid scoring with bias balancing, MTP, block-scaled fp8; V3.2 indexer fields; V4 `compress_ratios`, `hc_mult` 4, `num_hash_layers`, single 512-wide KV head, 1M context; V4.1-Flash cross-layer KV and index reuse, Engram tables, drafting module), and V4 and V4.1 each change several axes at once.

"Parameters" has at least five meanings — total, active, backbone, checkpoint elements, bytes — and a sentence must say which. Packed fp4/MXFP4 tensors make the Hub API count elements while the header gives the packed shape ("off by two"). Lookup tables cost memory and traffic, not FLOPs (V4.1-Flash's 196.6B table elements). `num_key_value_heads` is meaningless for MLA; `mla_use_nope` does not remove rope slots from the weights. A configuration can lag its report or weights; print the disagreement. A field name is not a mechanism: `hc_mult` is residual-stream count; `compress_ratios` is per layer with extra MTP entries.

### The Report Schema and Its Evidence Tags <a id="arch-report-schema" name="arch-report-schema"></a>

The schema turns a report's prose into checkable fields. **Architecture fields** record each axis's value with a provenance tag: *disclosed* (stated in the report), *in-config* (read from the configuration, report silent), or *inferred* (derived or assumed). **Training fields** record token count, stages, optimizer and precision. **Systems fields** record parallelism, hardware and MFU; `systems.not_disclosed` is a normal state. Each claim carries its evidence type, baseline and budget: *ablation* names the ablation and baseline; *final-model-only* has no controlled comparison; *none* is an assertion without a measurement. A comparison across releases — V3 against V4 — changes several axes, so it is final-model-only for every individual axis.

`d2l.check_report` validates the schema and flags three classes: a *contradiction* (a disclosed field disagreeing with the configuration, printed with both values and sources), a *missing-source* (an in-config field with no configuration entry, sent to `notes`), and an *unmarked-assumption* (an inferred field whose assumption is not written in `axis_notes`). V4.1-Flash's 890-byte derivation is valid only because the 2.5 cache entries per token assumption is written down. The output is a per-row table of fields, values, sources and flags.

The schema records omissions: missing stage split, token count, hardware or MFU limits what a row can compare on; `not_disclosed` MFU means an architectural, not systems, comparison, and a missing `budget` is a `none` compute-curve fits cannot use.

### Case Studies in Reconciliation <a id="arch-reconcile" name="arch-reconcile"></a>

**gpt-oss-20b and 120b.** Configuration and header agree on every matrix and differ on exactly the router biases: $24 \times 32 = 768$ and $36 \times 128 = 4{,}608$. A difference of 768 in 21 billion is the signature of an omitted field; the header caught it. **DeepSeek-V3.** The 671.0B report backbone against 684.5B in the index is the 13.5B multi-token-prediction module, a whole extra set of heads and layers, filed under output heads. **Qwen3.5-2B.** One file holds a text backbone of 1,881,825,088, a vision tower of 331,416,576 and an MTP head of 60,828,160, summing to 2,274,069,824; "2B" names the text backbone's leading digit, and a vision deployment that ignores the tower under-provisions memory. **V4.1-Flash.** The 890 bytes of KV per token is a layout assumption: 2.5 cache entries per token (three ratio-2 encoder layers, one ratio-1 layer among `kv_source_layer_ids`) times (288 bytes of 512-channel fp4 latent with block scales plus 68 bytes of indexer key). The 288 is 512 channels at four bits (256 bytes) plus one 16-bit scale per 32 channels (32 bytes); the 2.5 entries and fp4 layout are assumptions in `axis_notes`.

Two rows are disagreement records rather than reconciliations. **Kimi K3.** The configuration total is within 0.5 percent of the Hub figure, but the active count differs from the report's by up to 3 percent; both are printed as table entries only, because no header arbitrates a definition of "active". **Qwen3.8-Flash-Next.** The index's 179,999,981,459 elements and the derived count disagree and no report exists; the row stays configuration-only with both numbers and the residual is an open question.

The configuration-as-diff reading, from a ten-line key-diff printer over pinned configurations:

| release | fields added (configuration diff) | axes changed |
|---|---|---|
| V2 | `kv_lora_rank`, `qk_rope_head_dim` (MLA) | KV layout |
| V3 | sigmoid `scoring_func` with bias-controlled balancing, `num_nextn_predict_layers`, block-scaled fp8 | feed-forward, output heads, numerics |
| V3.2 | indexer fields (`index_topk` and its dims) | token mixing |
| V4 (April 2026) | `compress_ratios`, `hc_mult` 4, `num_hash_layers`, single KV head of width 512, 1M context | token mixing, residual, lookup, KV, positions |
| V4.1-Flash | cross-layer KV (`kv_source_layer_ids`) and index reuse, Engram tables (`engram_*`), drafting module (`dspark_*`) | KV, lookup memory, output heads |

The last two rows each change several axes at once, which is why the chapter's experiments change one axis at a time.

### The Traps of Configuration Reading <a id="arch-traps" name="arch-traps"></a>

| meaning | what it counts | formula or source | example |
|---|---|---|---|
| total | every stored parameter of the model | sum of the config's terms | Qwen3-8B 8.19B |
| active | parameters multiplied for one token | non-experts plus top-<span></span>$k$ share | Qwen3-30B-A3B 3.3B |
| backbone | the report's main network, excluding MTP/vision/lookup | report's table or section | DeepSeek-V4.1-Flash 552B |
| checkpoint elements | every element in the safetensors index | index `total_size` or header census | V4.1-Flash 763,205,315,794 |
| bytes | storage size of the checkpoint | elements × bytes per element | 98 GB for 8.19B at 12 bytes/parameter of training state |

The same 552B backbone and 763.2B checkpoint elements differ by 196.6B of lookup tables plus drafting and other modules; a comparison must use the same row on both sides.

**Packed tensors** store two fp4 values per byte or blocks with scales; the Hub API counts packed tensors as elements, the header gives the packed shape. Use the format's own pack factor, never the dtype name; lookup-table elements are ordinary, unpacked parameters.

**Lookup tables and MTP modules** are parameters with different jobs: tables cost memory and traffic but no dense-matmul FLOPs; an MTP head has FLOPs when used and stored bytes always. The design table separates total, active and checkpoint elements.

**Compatibility fields are not mechanisms.** An MLA config's `num_key_value_heads` of 128 describes nothing in the cache; `mla_use_nope` leaves rope slots in the weights; a padded `vocab_size` is not a larger language; `sliding_window` null is not zero. **Configurations lag reports and weights**: print disagreements via provenance tags and `axis_notes`, and refresh pinned snapshots each edition.

**The bounded cache is not the per-token cache.** A hybrid or sliding-window model can quote a small per-token slope while its windows and recurrent states fill a large fixed budget. Provision from `cache_bytes_bounded`, not the slope alone.

### What the Notebook Measures <a id="arch-notebook" name="arch-notebook"></a>

The notebook asks whether the closed forms reproduce released checkpoints' parameter counts and cache bytes exactly for the families the book's layers cover, and to a named residual otherwise. It reads about a dozen core configurations (the Qwen3 ladder, Qwen3-30B-A3B, Qwen3.5-2B and 35B-A3B, Qwen3.6-35B-A3B, Qwen3.8-27B, Gemma 4 E2B and 26B-A4B, SmolLM3-3B, gpt-oss-120b, DeepSeek-V3, V4-Flash, V4.1-Flash, Kimi K3) plus extended rows from pinned snapshots. No weights are downloaded: safetensors headers are read by HTTP range request (first 8 bytes give the header length; sharded indexes handled; packed fp4 and MXFP4 unpacked by format).

The procedure derives each quantity, compares with the header census at group level (embedding, head, attention, linear mixer, dense feed-forward, routed and shared experts, router, norms, lookup tables, MTP, vision), and prints derived, header, difference and "explained by". Cache bytes are compared with `d2l.config_memory` (exact for dense models, within 0.1% for hybrids' recurrent state) and with `lm-arch-expected`. A `FlopCounterMode` check on a width-256 random instance of the Qwen3-8B plan must agree within 5%, and the report schema is filled for DeepSeek-V4.1-Flash and Kimi K3. The claim is exact agreement for the dense, MoE and MLA families (confirmed on Qwen3-8B, Qwen3-30B-A3B, Qwen3-235B-A22B and DeepSeek-V2 at blueprint time), with Kimi K3's total within 0.5% of the Hub figure and active count within 3% of the report's. Gemma 4 needs `@d2l.register_arch('gemma4')`, with per-layer embeddings as a lookup-table group and `layer_types` windows of 512 or 1,024 tokens.

Nothing here is empirical, so there is no noise check: report numbers are expected values and no coefficient is fitted; `AutoModel.from_config` on the meta device is an independent census where available. A gated repository is read from its pinned snapshot, an uncertain unpack factor gets one test and a `notes` entry, and a release with no report stays configuration-only.

<!-- Figure slot: fig_lm_design_axes: one decoder block annotated with the axes and the sections that own them. -->
<!-- Figure slot: fig_lm_arch_census: where the parameters live: backbone, experts, lookup tables, vision, MTP per model on a log axis with the report's headline total marked; cache bytes per token split into growing and bounded, fixed state hatched per sequence, not per token. -->
<!-- Figure slot: fig_lm_arch_axes_timeline: four small multiples over release date. -->

### Summary <a id="summary" name="summary"></a>

- A configuration is read on eight axes — token mixing, KV layout, feed-forward, lookup memory, residual and norms, positions, output heads, tokenization/numerics — after canonicalization: spellings map to one field, defaults (`head_dim`, `tie_word_embeddings`, `partial_rotary_factor`) carry sources, per-layer lists must match, nested configs are prefixed, unknown keys go to `notes`.
- `d2l.config_stats` turns a pinned configuration into total and active parameters, FLOPs and cache bytes. The attention term is $2 d H d\_h + 2 d H\_{kv} d\_h$ (not $d^2$ alone when $H d\_h \ne d$): Qwen3-8B's block is 192,937,984 parameters, Qwen3-0.6B's total 596,049,920 tied, Qwen3-30B-A3B 30.53B total and 3.35B active.
- Cache is a per-layer sum: full GQA and MLA layers scale with context, sliding windows cap at $W$, recurrent layers add a fixed `state_bytes` intercept. `cache_bytes_per_token` is the slope and `cache_bytes_bounded` the long-context total; Qwen3-8B is 147,456 bytes per token, an MLA stack 70,272.
- Forward FLOPs per token are $2P\_{\text{active}} + \ell \cdot \text{flops\\_per\\_ctx\\_token}$ with attention slope $2L d\_q$: attention is 7.4% of linear work for Qwen3-8B at 4k, 59% at 32k, and larger than linear for Qwen3-0.6B at 32k; training triples it and decode is bounded by the weight read.
- Residuals are itemized: gpt-oss router biases 768/4,608, DeepSeek-V3's 13.5B MTP module, Qwen3.5-2B's text/vision/MTP split, V4.1-Flash's inferred 890-byte KV layout; Kimi K3's 0.5%/3% rows and Qwen3.8-Flash-Next's unresolved index difference are printed as table entries.
- The design table is regenerated from pinned configurations; reports are read with a schema tagging fields disclosed, in-config or inferred, with per-claim evidence (ablation, final-model-only, none), baseline and budget, and disagreements never tuned away.

### Exercises <a id="exercises" name="exercises"></a>

1. **(derive) Four numbers from one repository.** Derive backbone parameters, index elements, active parameters in decode and in prefill for one released repository, and say which question each answers.
1. **(derive) Cache of a hybrid with MLA.** Derive the cache bytes per token for a hybrid with MLA layers (Kimi Linear or Kimi K3) and compare with its configuration-derived state bytes.
1. **(measure) Indexes against reports.** Find which released indexes disagree with their reports, including Qwen3.8-Flash-Next's 179,999,981,459 elements, and name each residual.
1. **(check) A residual census row.** Take one model's header, run the group census, and write its residual row (derived, header, difference, explained by) by hand.
1. **(derive) Rectangular attention.** For $d = 1{,}024$, 16 query heads, 8 KV heads and head width 128, compute attention parameters both ways and state the error of the square form over 28 layers.
1. **(derive) Cache at two context lengths.** For a 32-layer hybrid with 16 full GQA layers ($H\_{kv} = 8$, $d\_h = 128$, bf16), 12 sliding-window layers ($W = 4{,}096$) and 4 linear layers (8 MB state each), derive `cache_bytes_per_token`, `cache_bytes_bounded` and the cache at 32k; say which term dominates at 2k and 32k.
1. **(measure) A table of FLOPs.** Using `d2l.config_stats` on pinned Qwen3-8B and Qwen3-0.6B configurations, compute forward FLOPs per token at 2k, 8k, 32k and 128k, and the context where attention equals the fixed term.
1. **(check) A default that bites.** Remove `head_dim` or flip `tie_word_embeddings` in a canonicalized configuration, run the census, and report the difference and the check that catches it.
1. **(open) A configuration diff across three releases.** Pin three configurations from one family, run the key-diff printer, and assign each added field to an axis and evidence tag.

## Mixture-of-Experts Design at Scale <a id="sec_lm_moe_design" name="sec_lm_moe_design"></a>

A released mixture is the small model's eight-of-sixty-four layer at a different design point: a frontier model chooses eight of 256 small experts plus a shared one, and a newer generation sixteen of 896 behind a latent projection. The configuration fields that express those choices differ across families. This section asks what fixes the number of experts, what the router's score and normalization change, and where a model keeps knowledge that no arithmetic needs.

A three-billion-active mixture is a three-billion-parameter model for arithmetic and a thirty-billion-parameter model for memory and decode traffic: Qwen3-30B-A3B has 30.5 billion total, 3.3 billion active, and a 61 GB bf16 checkpoint. Treating "3B active" as "a 3B model" sizes deployment for a tenth of the weights. The second half turns to memory that is not arithmetic: Engram's hashed n-gram tables, shipped behind V4.1-Flash's 552-billion backbone, and the routing-trace measurement of expert specialization.

### The Sparsity Axes and What They Buy <a id="moe-axes" name="moe-axes"></a>

An MoE feed-forward replaces the dense SwiGLU triple with $E$ expert triples and a router: each token scores the $E$ experts, selects top-<span></span>$k$, and multiplies its hidden vector by the selected experts, weighted by gate probabilities. A shared expert may run for every token, early layers may stay dense, a latent projection may shrink the routed width, and a lookup block may sit beside the layer.

**Total** includes every expert, the router, shared experts and everything outside the layer. **Active** is what one token multiplies: attention, router, shared experts, dense prefix and top-<span></span>$k$ routed experts. For Qwen3-30B-A3B (128 experts of width 768, $d=2{,}048$, top-8, no shared expert or latent), one expert holds $3 d f = 4{,}718{,}592$, 128 hold 603,979,776 per layer, attention and router add 19,136,512, giving 623,116,288 per layer and about 30.53 billion total. One token's routed experts contribute $8 \times 4{,}718{,}592 = 37{,}748{,}736$ per layer, about 3.35 billion active. The ratio 30.5 to 3.35 is the sparsity factor $S$; the expert fraction multiplied per token is $k/E = 6.25$ percent.

Training FLOPs scale with active parameters, so a fixed-compute mixture holds far more parameters than a dense model. Decode traffic scales with total parameters read: the checkpoint occupies 61 GB however a token routes (a dense 3.3B model would occupy 6.6 GB), and a decode step reads dense weights plus the fraction of experts the batch touches. At large batch the read is shared and its per-token cost falls; the decode model has total parameters in the byte term and active in the FLOP term. "A 3B-active MoE is a 3B model" is true for FLOPs, false for memory, traffic and capacity.

**Granularity** is the second axis: holding active expert width $A$ fixed, a model can use $k$ experts of width $A$ (coarse) or $kG$ experts of width $A/G$ and choose $kG$ (fine). Finer experts give the router more combinations at the same active count, at the price of larger total, router matrix and per-expert state. Released models have moved toward fine granularity: DeepSeek-V3's 256 experts of width 2,048 at $d=7{,}168$, top-8 plus a shared expert; Kimi K2's 384; Kimi K3's 896 with 16 active behind a latent of width 3,584. Krajewski et al.'s fit for loss against granularity at fixed active parameters has an optimum that depends on the total budget, so granularity is a co-design, not a constant.

| model | routed experts $E$ | top-<span></span>$k$ | shared | expert width | hidden $d$ | latent width | dense prefix | score |
|---|---|---|---|---|---|---|---|---|
| Qwen3-30B-A3B | 128 | 8 | 0 | 768 | 2,048 | -- | 0 | softmax, scaled |
| DeepSeek-V3 | 256 | 8 | 1 | 2,048 | 7,168 | -- | 3 | sigmoid, normalized top-<span></span>$k$, bias controller |
| DeepSeek-V4 | -- | -- | -- | -- | -- | -- | -- | sqrt-softplus |
| Kimi K2 | 384 | 8 | 1 | 2,048 | 7,168 | -- | 1 | sigmoid, normalized top-<span></span>$k$, bias controller |
| Kimi K3 | 896 | 16 | -- | -- | 7,168 | 3,584 | 1 | sigmoid, normalized top-<span></span>$k$, bias controller |
| GLM / MiniMax | -- | -- | -- | -- | -- | -- | 3 (GLM) | sigmoid, bias controller |

$E$, $k$, expert width and latent presence drive the arithmetic: the first two set the active share, expert width sets a routed expert's parameters, latent sets what crosses the wire. The **dense prefix** gives early routers stable representations: the first layers see raw embeddings and must form the residual stream, so routing at layer 0 splits the representation before features exist. Counts vary — 3 in V3 and GLM, 1 in Kimi, 0 in Qwen3 MoE and gpt-oss — a choice paid for in router variance that the bias controller offsets.

### Router Design in Released Models <a id="moe-routers" name="moe-routers"></a>

The router is a matrix $d \times E$, a score function, a top-<span></span>$k$ selection and a normalization. Three score families appear. **Softmax with scaling**: L2-normalized input multiplied by a scale before the softmax over all $E$ experts; DeepSeek-V2 uses scale 16, Qwen3 MoE has its own scaling factor. **Sigmoid with normalized top-<span></span>$k$ and a bias controller**: independent sigmoid scores, selection by biased scores, weights from unbiased sigmoid scores normalized to sum to one; DeepSeek-V3 uses scale 2.5 and a per-expert bias $b\_i$ updated by $b\_i \leftarrow b\_i + \gamma(\tfrac{1}{E} - f\_i)$ from batch load $f\_i$ (auxiliary-loss-free balancing); K2, K3, GLM and MiniMax use the same family. **Square-root softplus** of V4: $\sqrt{\mathrm{softplus}(z\_i)}$, positive and smooth with a lighter tail than sigmoid; V4 also adds `num_hash_layers`, hashed routing of early layers.

The choices are not interchangeable. Softmax weights sum to one over all $E$ and renormalize top-<span></span>$k$, so a logit affects others through the denominator; sigmoid scores are independent and the bias controls selection without entering the gradient; the bias update raises underloaded experts without changing gate weights. $\gamma$ is small, such as $10^{-3}$; too fast oscillates, too slow lets imbalance persist.

**Group-limited routing** places experts in 8 groups: DeepSeek-V3 selects the top 4 groups by top-2 expert score, masks logits outside them to $-\infty$, then takes global top-<span></span>$k$. This caps distinct destination nodes — at most 4 — and the all-to-all fan-out. Its cost is a coarser choice and group-level rather than expert-level balance. A single-group model such as Kimi K2 uses no limit, accepting larger fan-out.

**Normalization** (`norm_topk_prob`) divides selected scores by their sum, making the output a convex combination; unnormalized weights vary with the token. Scale, normalization and score gradient interact, so a controlled experiment fixes all three.

### Dispatch Bytes and Latents <a id="moe-bytes" name="moe-bytes"></a>

At the node level, a token's distinct destination nodes determine the bytes crossing the wire. With $k$ experts drawn over $n$ nodes with replacement and equally likely per node, the probability a fixed node receives none is $(1 - 1/n)^k$, so

$$\mathbb{E}[\text{nodes}] = n\left(1 - \left(1 - \frac{1}{n}\right)^k\right).$$

With the no-deduplication bound $k$ and a node-limited routing cap $M$, the expected count is the minimum of the three. A copy crosses to each visited node twice per pass (dispatch and combine), and the backward repeats both, so wire bytes per token per layer are $4 \times \mathbb{E}[\text{nodes}] \times d\_{\text{dispatch}} \times e\_b$. The with-replacement formula agrees with a million-token Monte Carlo at $E = 256$, $n = 8$ to three decimals.

Worked case: $d = 4{,}096$, top-<span></span>$k = 8$, $E = 64$, $n = 8$, two-byte dispatch gives $\mathbb{E}[\text{nodes}] = 8(1 - (7/8)^8) = 5.25$, so $4 \times 5.25 \times 4{,}096 \times 2 = 172{,}032$ bytes per layer (about 168 KiB), against the no-dedup bound of $4 \times 8 \times 4{,}096 \times 2$. A latent of half width $d\_l = 2{,}048$ halves dispatch to 86,016 bytes; the down-projection precedes dispatch and the up-projection follows combine, adding a small term proportional to $d d\_l$ instead of the experts' $k \cdot 3 d\_l f$. Kimi K3's latent is 3,584 of 7,168 (half width): its 16 of 896 experts over 8 nodes touch $8(1 - (7/8)^{16}) = 7.06$ nodes uncapped, and a latent of about 4,061 would equalize its traffic with V3's four-node cap; the shipped 3,584 sits below that and pays less.

At decode, the number of experts a batch touches sets weight traffic: for $b$ tokens, an expert is chosen by at least one with probability $1 - (1 - k/E)^b$, so expected distinct experts loaded is $E(1 - (1 - k/E)^b)$. At $E = 256$, $k = 8$, $b = 64$, 87 percent of experts are touched; at $b = 1$, 8 of 256 (3.1 percent) plus dense weights. Finer experts lower $k/E$ and the small-batch fraction. `d2l.moe_dispatch_bytes` returns per-token bytes with the replacement formula, node cap and latent width.

Node-internal all-to-all crosses NVLink (hundreds of GB/s) and is cheap beside FLOPs; across nodes it crosses the network at 15 or 50 GB/s, making the dispatch-to-compute ratio the `rho_EP` of [Section 23.6](07_parallelism-03-expert-parallelism.md#sec_lm_expert_parallel). Node limits and latents are co-designed with the interconnect.

### Hashed Lookup Memory: Engram <a id="subsec_lm_moe_lookup" name="subsec_lm_moe_lookup"></a>

Engram adds a lookup block that stores facts in tables indexed by hashed n-grams and looks them up beside the MoE layer, buying capacity with memory and traffic rather than FLOPs. It hashes up to four-token n-grams into rows of one or more tables: the reference configuration uses about 384 million rows per table and eight heads of width 256, reading a handful of rows per token. A gate initialized near zero combines the retrieved vectors with the hidden state, so the block starts as identity and learns its contribution. The rows count in total parameters, checkpoint bytes and decode traffic, and add no dense-matmul FLOPs.

The economics mirror the expert layer: an expert is read only when selected, so a small batch touches few experts; a lookup table's rows are read when their n-gram appears, and its total is huge while a few hundred vectors are read per token. Hashing spreads contexts uniformly, keeping the table footprint large and addresses unpredictable; lookup bandwidth is rows read times width per token. Table size is a capacity knob outside active parameters and FLOPs, which is why V4.1-Flash holds 196.6 billion table elements beyond its 552-billion backbone; [Architecture Configurations](15_architectures-01-architecture-configurations.md#sec_lm_reading_architectures) counts them as a lookup-memory group.

DeepSeek-V4.1-Flash ships Engram tables; Qwen3.8-Flash-Next carries the fields as `ngram_*` and `ple_*`; V4's `num_hash_layers` is the related hashed-routing field. The chapter's miniature — a gated lookup block trained beside a small dense or MoE layer — checks the gradient and read traffic, not the released tables. The distinction is remembering versus computing: a routed expert computes a function of the hidden state, a lookup returns a stored vector keyed by recent tokens. A model mixing the two is large in total memory, small in active FLOPs and medium in decode traffic; provisioning reads all three from the configuration.

### The Sparsity Scaling Law and the Optimum at Fixed FLOPs <a id="moe-law" name="moe-law"></a>

At a fixed training FLOP budget $C$ and token count $D$, a model with $N$ total parameters and sparsity factor $S$ (total over active, $S \ge 1$) has $N/S$ active parameters and spends, following Abnar et al. structurally without importing coefficients,

$$C = 6 \frac{N}{S} D, \qquad\text{so}\qquad D = \frac{C S}{6 N}$$

on dense matrix products. The loss depends on total, data and granularity $G$; the notebook's fixed-active sweep fits

$$L(S, G) = e + \left(a + g\\,G^{-\gamma}\right) S^{-\alpha}$$

in log space with residual bootstrap for exponent intervals. The $S^{-\alpha}$ term is the diminishing return of more total parameters at fixed active; $g G^{-\gamma}$ is the granularity penalty inside the coefficient, where the signs of $g$ and $\gamma$ decide whether finer experts help or hurt. The sweep crosses $G \in \\{1, 2, 4, 8\\}$ with $S \in \\{2, 4, 8, 16\\}$ at fixed active compute plus a dense arm on the 138-million-active reference model, one seed per cell and two extra seeds at $(8,4)$ and dense; exponents are reported to one digit with intervals, and the paper's published exponents are not compared, only sign and shape.

The optimum at fixed FLOPs is root finding: eliminating $N = C S/(6D)$ makes the loss a function of $(S, D)$ on the budget line, and the interior optimum is where the derivative along that line vanishes; the notebook solves by bisection and checks against a $200 \times 200$ brute-force grid. At small $C$, active compute dominates and a dense or near-dense model wins; at large $C$, more budget goes to total parameters and granularity, so the optimal sparsity factor grows with budget. Exponents from sixteen points at one scale have wide intervals; an optimum extrapolated beyond the grid is a hypothesis.

Two accounting subtleties: matched active parameters are not matched FLOPs when granularity changes, because router, shared-expert and dispatch costs grow with $E$, so the sweep uses sorted dispatch; and the router's score, normalization and bias controller interact with the loss, so the sweep fixes the router (sigmoid, normalized top-<span></span>$k$, bias controller at $10^{-3}$, no auxiliary loss) across cells. The fitted $g G^{-\gamma}$ is sub-leading against $a$, so loss changes more with $S$ than $G$ at this scale; a cell wins only if the gap exceeds two standard deviations of the three-seed cells and the paired interval excludes zero, and a tie is reported as a tie with its diagnostics.

### Expert Specialization on a Released Model <a id="moe-specialization" name="moe-specialization"></a>

Does a trained router send math tokens to different experts than prose tokens? The notebook commits routing traces of Qwen3-30B-A3B over FineWeb-Edu, FineMath and python-edu (about 100,000 tokens each; ids and expert choices stored, not the text) and computes per-expert load per domain, routing entropy and a specialization score. The statistic compares observed per-domain histograms with a null in which tokens' experts are permuted across positions, drawn 1,000 times; experts below a token-count threshold are dropped with a bootstrap interval. The method follows OLMoE's measured study, which found modest specialization that interacts with load.

**Load balance** is whether each expert receives similar token counts across the batch; **specialization** is whether its tokens share a domain or feature beyond a shuffled assignment. A model can be perfectly balanced and unspecialized, or specialized and imbalanced. Balance losses and the bias controller target balance, not specialization, and a strong balance loss can flatten both. The notebook reports the rank correlation between domain share and overall load and the permutation-test specialization per domain, intervals clustered by prompt; a nonzero excess surviving the test is evidence of learned specialization, a null is reported as a null, and routing traces alone do not show that weights encode a domain.

Limits: one model at one checkpoint; domain labels are coarse, since the same word can occur in both corpora; and 100,000-token samples give rare experts few tokens. The section states the method and sign; the integers are in `lm-arch-routing-qwen3-30b` with intervals. Finding specialization in a fine-grained model and none in a coarse one is a hypothesis, not a law.

### Balancing the Router: Auxiliary Loss, Bias and Normalization <a id="moe-balancing" name="moe-balancing"></a>

Three mechanisms oppose router collapse. The **auxiliary loss** adds $\alpha\_{\text{aux}} E \sum\_{i=1}^{E} f\_i P\_i$, where $f\_i$ is the fraction of tokens whose top-<span></span>$k$ contains expert $i$ and $P\_i$ the mean router probability for $i$; it is minimized when hard loads and soft probabilities are uniform, and its gradient reaches every logit through $P\_i$. Its coefficient usually lies between $10^{-3}$ and $10^{-2}$ of the task loss: too small and the router collapses, too large and it is pushed toward non-optimal uniformity. Its weakness is that it changes the objective.

The **bias controller** of DeepSeek-V3 and later sigmoid models moves selection, not weights: each expert has a scalar bias $b\_i$ added only for top-<span></span>$k$ selection, updated after each batch by $b\_i \leftarrow b\_i + \gamma(\tfrac{1}{E} - f\_i)$ without differentiation. Overloaded experts' biases fall, underloaded ones rise, and gate weights stay unbiased. It is a feedback loop: large $\gamma$ oscillates, small $\gamma$ lets collapse persist, and small-batch load statistics are noisy, so rate and batch size are chosen together. The notebook's reference router uses sigmoid scores, normalized top-<span></span>$k$, bias controller at $10^{-3}$ and no auxiliary loss, and checks that imbalance falls without changing the task-loss slope. A model can combine controller and small auxiliary weight.

**Normalization and scaling** change geometry, not balance. V2 multiplies L2-normalized input by scale 16 before softmax; V3 uses sigmoid scale 2.5. A larger scale concentrates soft weights and lowers the effective number of participating experts; a small scale flattens them. Normalized top-<span></span>$k$ makes the output a convex combination; unnormalized selected scores let a token's total weight vary. Score, scale and normalization interact and cannot be compared across families as if only the loss differed.

Router collapse has a recognizable curve: without balancing, $f\_i$ concentrates, routing entropy falls, and loss stalls because the effective active parameter count shrinks. Diagnostics record the load histogram, entropy and maximum load against $k/E$; the auxiliary coefficient, bias spread and logit scale are the three knobs.

### Shared Experts, Latents and the Arithmetic of a Layer <a id="moe-shared" name="moe-shared"></a>

A **shared expert** is a dense feed-forward block run for every token beside the routed experts; its output is added to the weighted routed sum. It holds common computation so routed experts specialize, and its parameters count in both total and active: with $s$ shared experts of width $f\_s$, a layer's active expert term is $s \cdot 3 d f\_s + k \cdot 3 d f\_r$. DeepSeek-V3's shared expert of width 2,048 beside 256 routed experts of width 2,048 is one ninth of the active expert width and a small part of the total. It also damps router mistakes, since a token whose routed experts are wrong still gets shared computation, and its gradient is dense on every token.

A **latent mixture** (LatentMoE) projects the hidden state down before the experts and back up after: $z = W\_{\text{down}} x$, routed experts at width $d\_l$, weighted sum, then $W\_{\text{up}}$ (with optional nonlinearity). The projections add $2 d d\_l$ parameters per layer and $2 d d\_l$ FLOPs each way per token, while experts hold $E \cdot 3 d\_l f$ instead of $E \cdot 3 d f$ and dispatch at width $d\_l$. Kimi K3's latent is 3,584 at hidden width 7,168: routed parameters and dispatch bytes halve, and the projection adds $2 \times 7{,}168 \times 3{,}584$ parameters per layer (about 0.17 percent of total at large $E$). The ratio $2 d d\_l / (E \cdot 3 d\_l f) = 2 d / (3 E f)$ is small when $E f$ is large and grows for few experts. The cost is capacity: experts see a compressed input.

Per layer, attention contributes $2 d H d\_h + 2 d H\_{kv} d\_h$, the router $d E$, routed experts $E \cdot 3 d\_{\text{exp}} f$, shared experts $s \cdot 3 d\_{\text{exp}} f\_s$ ($d\_{\text{exp}} = d\_l$ for a latent mixture), the latent projections $2 d d\_l$, plus norms and biases. In `config_stats`'s group census routed and shared experts are separate: for Qwen3-30B-A3B the expert group dominates and attention is 18.9 million of 623 million.

### Prefill, Decode and the Roofline of a Sparse Step <a id="moe-roofline" name="moe-roofline"></a>

Per token the dense matrix products cost $2 P\_{\text{active}}$ FLOPs in the forward, where $P\_{\text{active}}$ counts dense weights, router, shared experts and top-<span></span>$k$ routed experts. Per step the weights read are dense $2 P\_{\text{dense}}$ bytes plus routed experts' $2 P\_{\text{expert}} \cdot f\_{\text{touch}}$ bytes, with $f\_{\text{touch}} = 1 - (1 - k/E)^b$ for batch $b$ under uniform routing. The arithmetic intensity is

$$\text{intensity}(b) = \frac{2 P\_{\text{active}} b}{2\left(P\_{\text{dense}} + P\_{\text{expert}}\left(1 - (1 - k/E)^b\right)\right)}.$$

At $b = 1$ the denominator is the active parameters, so the single-token intensity is one FLOP per byte, as for a dense model; as $b$ grows it tends toward $P\_{\text{active}}/P\_{\text{total}}$, which for Qwen3-30B-A3B is 3.3/30.5 = 0.108 FLOPs per byte, reaching the ridge point $\pi/\beta$ only at a batch tens of times larger than a dense model's. A mixture stays memory-bound at decode until a much larger batch.

Prefill differs in two ways: it processes $T$ tokens at once, so the touched fraction approaches one and expert weights are read once rather than per token; and it includes the attention slope $2 L d\_q T^2$ with grouped expert matmuls that are compute-bound when each expert's token segment is wide enough to fill a tile. At small prompts, launch and padding overhead matter, which is why chunked prefill keeps expert segments wide. Prefill throughput is set by active FLOPs and the attention slope, decode by bytes read.

The router adds a small term: $2 d E$ FLOPs per token, tiny against $2 P\_{\text{active}}$, but top-<span></span>$k$ sorting grows with $E$ and may synchronize; dispatch and combine add the all-to-all bytes and scatter/gather traffic. `d2l.moe_dispatch_bytes` and the roofline formula separate arithmetic, weight-read, touched-expert and dispatch terms.

### Capacity, Dropless Dispatch and the Grouped Kernel <a id="moe-kernels" name="moe-kernels"></a>

Implementation choices change throughput, not mathematics. The five implementations of [Section 23.6](07_parallelism-03-expert-parallelism.md#sec_lm_expert_parallel) — per-expert loop, padded batched product, static capacity buffer, dropless grouped product, GPU-initiated dispatch — carry over to one node. A capacity buffer holds a fixed number of tokens per expert (a factor times expected load) and drops overflow; it needs no host synchronization, but changes the function when load exceeds capacity. Dropless execution exchanges per-destination counts, pads to the largest count and runs a grouped product skipping padding; it keeps every token and pays the counts exchange and possibly a device-to-host read. Sorted dispatch — sort tokens by expert, run a grouped kernel over contiguous segments — matches the dense-gather layer's mathematics; checks are `torch._grouped_mm` against the loop within $10^{-5}$, sorted dispatch against the dense-gather layer within $10^{-5}$ in fp32 and $3 \times 10^{-3}$ in bf16, gradients within $10^{-4}$ relative.

The capacity buffer interacts with balancing: a bias controller keeps load near uniform, so the capacity factor can be modest (1.25 in the chapter's table) with little overflow; without balancing the factor must rise or tokens drop. Padding fraction rises with load variance, so an imbalanced router costs both dropped tokens and padded rows. The notebook reports imbalance, touched-expert fraction and padding fraction beside the loss.

Grouped-kernel efficiency sets feasible granularity at small scale: with $E$ experts and segment $bk/E$, the matmul is efficient only when segments fill a tile; at T1 scale ($E$ up to 128) segments are short and the loop or padded product is the fallback. If $E = 128$ exceeds 34 GiB, halve the micro-batch and double accumulation; if the sorted loop is slow, use `torch._grouped_mm` or cap $E$ at 64.

| mechanism | what it moves | changes the objective | cost | failure mode |
|---|---|---|---|---|
| auxiliary loss $\alpha\_{\text{aux}} E \sum f\_i P\_i$ | soft probabilities and hard loads through the logits | yes, by the term | one scalar per batch | over-flat routing; coefficient trade |
| bias controller $b\_i \leftarrow b\_i + \gamma(1/E - f\_i)$ | selection scores only | no (bias not differentiated) | a bias vector and a load statistic | oscillation vs slow response; batch noise |
| score scale and normalized top-<span></span>$k$ | weight sharpness and sum | router geometry, not balance | none | saturation; sum-to-one coupling |
| shared expert | dense common computation | capacity and load damping | $3 d f\_s$ always active | none at small width; memory |
| latent projection | routed width | capacity and wire width | $2 d d\_l$ per layer | compressed capacity; mapping cost |

### Capacity, Balance and the Load Statistics <a id="moe-capacity" name="moe-capacity"></a>

Under uniform routing with $E$ experts, top-<span></span>$k$ and batch $b$, tokens per expert are approximately binomial with mean $\mu = bk/E$ and variance $\sigma^2 = bk \frac{1}{E}(1 - \frac{1}{E})$. For Qwen3-30B-A3B with $E = 128$, $k = 8$, $b = 4{,}096$, $\mu = 256$ and $\sigma = 15.7$; mean plus three standard deviations is about 303 tokens (factor 1.18), overflowing with probability roughly $10^{-3}$ per expert per batch, and factor 1.25 (320 tokens) is four standard deviations. A trained router's load is not uniform: the bias controller drives $f\_i$ toward $1/E$ at rate $\gamma$, while batch sampling noise (standard deviation about $\sigma/b$) sets the floor the controller chases; $\gamma$ must be small relative to that noise or biases oscillate. Diagnostics record load fraction, deviation from $1/E$, bias and entropy.

Skewed load also raises dispatch and kernel costs: the expected distinct nodes is computed under uniform selection, and a skewed load concentrates tokens on few nodes, raising the touched-expert fraction at decode. The all-to-all time is set by the busiest rank, not the mean, so load variance across ranks is what capacity buffers and balancing reduce. The sweep reports the per-rank load histogram beside the loss.

### What the Notebook Measures <a id="moe-notebook" name="moe-notebook"></a>

The notebook asks: at fixed active compute and tokens, how does validation loss move with total parameters and granularity, and does the optimum sit inside the grid? Its model is the reference model (138 million active parameters) with every feed-forward after layer 0 replaced by `d2l.MoEFFN` at the dense feed-forward's active width, no shared expert, sigmoid scores with normalized top-<span></span>$k$, bias controller at $10^{-3}$, no auxiliary loss and sorted dispatch. The grid is $G \in \\{1,2,4,8\\}$ by $S \in \\{2,4,8,16\\}$ plus dense: seventeen runs on the same token count, the largest ($E = 128$) at most eight minutes on one GPU, one seed per cell and two extra seeds at $(8,4)$ and dense. Loss is fitted in log space to $e + (a + g G^{-\gamma}) S^{-\alpha}$ with residual bootstrap; the optimum is found by root finding and checked against a $200 \times 200$ grid.

The second measurement commits routing traces of Qwen3-30B-A3B over three domains (about 100,000 tokens each) on a T2 pair, with load, entropy and a 1,000-permutation shuffle baseline for specialization; ids and statistics are committed, not text. Checks precede fits: sorted dispatch against the dense-gather layer within $10^{-5}$ fp32 and $3 	imes 10^{-3}$ bf16; gradients within $10^{-4}$ relative; `torch._grouped_mm` against the per-expert loop within $10^{-5}$; routers against Transformers' `Qwen3MoeSparseMoeBlock` and `DeepseekV3MoE`; latent form against K3's equation 11; root finding against the grid; `config_stats` matching an `MoEFFN` layer's count. The claim that survives noise is diminishing-return loss improvement with total parameters at fixed active, exponents to one digit with intervals, and cells winning only if the gap exceeds two standard deviations and the paired interval excludes zero.

The T1 reduction (`cfg.scale='t1'`) uses `d2l.GPT` at width 256 with six blocks on a 20-million-token slice, dense plus $(S, G) \in \\{(4,1), (16,1), (4,4), (16,4)\\}$, two seeds at ninety seconds each with the fit skipped; routing statistics are computed from the committed traces on CPU. Reused pieces are `d2l.load_reference_model`, `d2l.PackedStream`, `d2l.a2a_bytes`, `d2l.config_stats`, `d2l.paired_bootstrap` and the `ffn_factory` seam of `d2l.TransformerBlock`; artifacts are `lm-arch-moe-sweep` (JSONL plus `fit.json`) and `lm-arch-routing-qwen3-30b` (`.npz`, int16 ids, about 40 MB). If $E = 128$ exceeds 34 GiB, halve the micro-batch and double accumulation; Qwen3-30B-A3B runs on a T2 pair with `device_map='auto'`. If the fitted optimum falls outside the swept range the notebook reports "optimum not found in the grid" with the fitted shape, rather than extrapolating.

<!-- Figure slot: fig_lm_moe_axes: the sparsity axes on one layer: expert count, top-k, shared expert, latent width, lookup table. -->
<!-- Figure slot: fig_lm_moe_sweep: loss against total parameters at fixed active, by granularity; tokens per second; load imbalance. -->
<!-- Figure slot: fig_lm_moe_a2a: all-to-all bytes per token against top-k with and without a latent and with node limits. -->
<!-- Figure slot: fig_lm_moe_lookup: the Engram miniature: hashed n-gram rows, gate, and the MoE layer's parallel path. -->

### Summary <a id="summary-2" name="summary-2"></a>

- A sparse feed-forward layer is described by total versus active parameters, granularity $G$, shared experts, latent width, dense-prefix layers and lookup memory. Qwen3-30B-A3B's 30.5B total and 3.3B active share the same fields; the 61 GB bf16 checkpoint sets decode traffic by the total while training FLOPs follow the active count.
- Router choices are co-designed: softmax with scaling (V2, Qwen3) against sigmoid with normalized top-<span></span>$k$ and a bias controller (V3, K2, K3, GLM, MiniMax) against V4's square-root softplus; group-limited routing (V3: 8 groups, 4 chosen) caps destination nodes; dense prefixes (3 in V3/GLM, 1 in Kimi, 0 in Qwen3 MoE/gpt-oss) stabilize early routing.
- Dispatch bytes per token per layer are $4 \times \min(\mathbb{E}[\text{nodes}], M) \times d\_{\text{dispatch}} \times e\_b$ with $\mathbb{E}[\text{nodes}] = n(1-(1-1/n)^k)$: $n = 8$, $k = 8$ visits 5.25 nodes, 172,032 bytes, 86,016 with a half-width latent; the touched-expert fraction $1-(1-k/E)^b$ sets decode weight traffic.
- Engram's hashed n-gram lookup tables (up to 4-grams, about 384M rows per table, 8 heads of 256) store facts, cost memory and traffic but no dense FLOPs, are gated in near zero, and ship in V4.1-Flash and Qwen3.8-Flash-Next's `ngram_*`/`ple_*` fields.
- At fixed training FLOPs $C = 6(N/S)D$, the law $L(S, G) = e + (a + g G^{-\gamma}) S^{-\alpha}$ fits the fixed-active sweep; the optimum is found by root finding and checked against a $200 \times 200$ grid, with exponents reported to one digit and never extrapolated.
- Specialization is measured from domain routing traces against a 1,000-permutation baseline; load balance is not specialization.

### Exercises <a id="exercises-2" name="exercises-2"></a>

1. **(derive) The inference cost model.** Derive bytes read per decode step as a function of batch size, $E(1-(1-k/E)^b)$ times expert weight bytes plus dense weights; find the batch where read per token falls below a dense model of active size, and evaluate for Qwen3-30B-A3B ($E = 128$, $k = 8$, 61 GB).
1. **(derive) The touched fraction under non-uniform routing.** For a load distribution $p\_i$, derive the expected touched fraction of a batch of $b$ tokens, show uniformity minimizes it by Jensen's inequality, and compute the effect of a twice-skewed top expert at $E = 256$, $k = 8$, $b = 64$.
1. **(derive) The latent width that equalizes traffic.** For K3's 16 of 896 experts over 8 nodes, compute the uncapped expected node count (7.06) and the latent width that matches V3's four-node traffic; compare with the shipped 3,584 of 7,168.
1. **(derive) Zero-computation experts.** With $E = 8$, $k = 8$ and 2 zero-computation identity experts, compute expected active experts and effective compute; state the saving and routing constraint.
1. **(measure) Load imbalance against domain skew.** Train the T1 mixture on skewed FineWeb-Edu, FineMath and python-edu and report per-layer load imbalance, router entropy and touched fraction against a balanced run.
1. **(measure) Granularity one against eight.** At $S = 8$, compare $G = 1$ and $G = 8$ with three seeds each; report the loss gap and paired interval, and whether it is a tie or a win.
