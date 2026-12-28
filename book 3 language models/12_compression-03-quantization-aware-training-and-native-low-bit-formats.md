# Model Compression — Part 3 of 3

Part 3 of 3 of [Model Compression](12_compression.md).

## Quantization-Aware Training and Native Low-Bit Formats <a id="sec_lm_qat" name="sec_lm_qat"></a>

In [Reconstruction-Based Quantization](12_compression-01-quantization-for-inference.md#sec_lm_gptq) GPTQ brought Qwen3-1.7B from round-to-nearest's 13.21 to 12.55 perplexity while BF16 stayed at 11.42, and no calibration set, damping or group size recovered the rest; in [Quantized Fine-Tuning](08_finetuning.md#sec_lm_qlora) adapters learned around an error in a frozen four-bit base they could not change. The opening cell puts the two together on Qwen3-0.6B, body at INT4 group 128 with embedding and head in BF16: WikiText-2 perplexity 19.84 round-to-nearest, 17.62 GPTQ, and 17.36 after a few hundred optimizer steps with the quantizer in the forward pass. The third is lower because the weights moved while the quantizer watched them, not because the grid or calibration changed.

This section asks how a gradient passes through rounding whose derivative is zero, what a fair comparison holds fixed, and which tensors should move. The first is a **straight-through estimator** (backward identity inside the clipping range, zero outside, so the latent weight keeps receiving gradients); the second is a control trained without the quantizer on the same tokens. The closing question is the shipping format: MXFP4 (power-of-two scale per 32) and NVFP4 (E4M3 scale per 16) change scale rule, clipping and effective bits, and a model trained through one quantizer does not automatically fit another.

### Fake Quantization and the Latent Weight <a id="qat-fake" name="qat-fake"></a>

**Fake quantization** rounds a tensor onto a format's grid and writes the values back in a wide type, measuring accuracy, not speed or memory; the arms are labelled **simulated (fake quantization)**. The **latent weight** $W$ is what the optimizer updates; $\hat{W} = Q(W)$ is what the forward pass multiplies with. For $Y = X\hat{W}^\top$ the loss depends on $W$ only through $\hat{W}$, and the chain rule asks for $\partial\hat{W}/\partial W$ — zero almost everywhere.

For a group of $g$ consecutive input columns, a signed $b$-bit grid with $n = p = q\_{\max} = 2^{b-1} - 1$ (7 at four bits, 3 at three), scale $s$ and zero point $z$ (asymmetric layout of Section 28.3):

$$\hat w = Q(w) = z + s \cdot \mathrm{clip}\!\left(\mathrm{round}\!\left(\frac{w - z}{s}\right),\, -n,\, p\right).$$

The scale is set per group by the absmax rule of Section 28.1, $s = \max(\lvert w - z \rvert)/q\_{\max}$, with $z$ at the group midpoint or zero; Section 24.5 writes the same grid in the `d2l.QTensor` layout. **Post-training quantization** fixes weights and picks codes and scales (round-to-nearest, GPTQ's sweep, or a rotation changing coordinates). In **quantization-aware training** latent weights are trainable and the forward pass uses $Q(W)$ every step, so a weight near a rounding boundary can cross it — something post-training quantization cannot do.

The backward pass needs an estimator for $\partial Q/\partial W$ (clipped STE, collapsing to the identity with a detached absmax scale); the scale can be learned (the **one-difference refinement**) with the LSQ rule. The BF16 control, data slices, validation-chosen learning rates and distillation loss make the comparison meaningful.

### The Straight-Through Estimator <a id="qat-ste" name="qat-ste"></a>

The quantizer is a staircase with derivative zero wherever it exists, so a true backward pass would hand the latent weight no gradient. The **straight-through estimator** (STE) of Bengio, Léonard and Courville replaces the derivative by a surrogate in the backward pass while leaving the forward pass exact; its unclipped form is the `RoundSTE` cell of [Section 5.4](10_builders-guide.md#sec_custom_layer). This section defines the clipped variant `d2l.FakeQuantSTE`.

1. **Quantizer and parameters.** With $s, z$ fixed, write $u = (w-z)/s$; the code is $k = \mathrm{clip}(\mathrm{round}(u), -n, p)$ and $\hat w = z + s k$, a staircase with steps at half-integers of $u$.
2. **True derivative.** Between steps $k$ is constant and $\partial\hat w/\partial w = 0$; at a step it is undefined. For every visited $w$ the true derivative is zero.
3. **Clipped surrogate.** With clipping range $[-ns, ps]$ in weight units,

   $$\frac{\partial \hat w}{\partial w} = \begin{cases} 1, & -n s \lt w - z \lt p s, \\\\ 0, & \text{otherwise.} \end{cases}$$

   This is the derivative of the **clamped identity** $\mathrm{clamp}(w-z,-ns,ps)$: gradient passes through inside the range and is zero once clipped. The forward pass still uses the staircase; only the backward pass changes.
4. **Absmax scaling with clip ratio one reduces to the identity STE.** With $s = \max\_j\lvert w\_j - z\rvert/q\_{\max}$, the bounds $ns = ps = \max\_j\lvert w\_j - z\rvert$ cover the group, no entry lies outside, and $\partial\hat w/\partial w = 1$ everywhere. Every latent weight receives the BF16 gradient; the estimator does no clipping because the range was chosen to make clipping unnecessary. With a detached absmax scale, QAT differs from BF16 training only by the forward staircase ("detached absmax STE").
5. **A learnable scale turns on the LSQ rule.** When $s$ is a parameter, differentiating $z + sk$ with the straight-through substitution gives

   $$\frac{\partial \hat w}{\partial s} = k - \frac{w - z}{s} \quad \text{inside the range}, \qquad \frac{\partial \hat w}{\partial s} = \begin{cases} -n, & (w - z)/s \lt -n, \\\\ p, & (w - z)/s \gt p. \end{cases}$$

   The inside term is the **quantization residual** $k - u$, in $[-1/2, 1/2]$ and mean zero over a spread grid; the outside terms are the plateau slopes. This is the gradient rule of **Learned Step Size Quantization** (LSQ, Esser et al.). Entries outside the range get zero weight gradient and nonzero scale gradient — the scale brings them back; inside, the scale gradient is the residual, so a group already on grid points gets little signal. The true derivative at fixed code would be $k$; LSQ substitutes $k - u$.
6. **What it is the gradient of.** A surrogate, not the forward map. The loss is evaluated at the staircase, so the gradient is biased; it works because the bias points downhill on average. Each number should name its surrogate (detached absmax, learned scale with LSQ, or learned zero point).
7. **The smallest case.** A three-bit signed grid over $[-6,6]$: $q\_{\max} = 3$, $s = 2$, levels $\lbrace -6,-4,-2,0,2,4,6\rbrace$. True derivative 0, clipped STE 1 on $(-6,6)$ and 0 outside, LSQ $k-u$ inside and $\mp 3$ outside:

   | $w$ | code $k$ | $\hat w = 2k$ | true $\partial \hat w/\partial w$ | STE $\partial \hat w/\partial w$ | LSQ $\partial \hat w/\partial s$ |
   |---|---|---|---|---|---|
   | 0.7 | 0 | 0 | 0 | 1 | $0 - 0.35 = -0.35$ |
   | 2.7 | 1 | 2 | 0 | 1 | $1 - 1.35 = -0.35$ |
   | 7.4 | 3 (clipped) | 6 | 0 | 0 | $+3$ |
   | $-6.5$ | $-3$ (clipped) | $-6$ | 0 | 0 | $-3$ |

   The figure `fig_lm_qat_ste` draws the staircase with the true, straight-through and scale derivatives. `d2l.FakeQuantSTE` implements the two backward rules; a check cell compares it with `RoundSTE` on the unclipped case.

### Learnable Scales and the One-Difference Refinement <a id="qat-scales" name="qat-scales"></a>

The refinement makes each group's scale (and optionally its zero point) a learned parameter, initialized at the absmax value $s\_0 = \max\_j\lvert w\_j-z\rvert/q\_{\max}$ so step zero matches the detached-scale forward. Under training the scale follows the LSQ rule: entries near the top with alternating residuals give a small mean gradient, clipped entries push it outward with a constant term, and weights concentrated on one side of a code push it that way. The symmetric arm trains only $s$; the asymmetric arm also learns only $s$, because the zero point's gradient is small and fixing it keeps the experiment a one-change comparison.

Three practical points: a learned scale needs its own gradient scale (LSQ multiplies by a factor depending on weights per scale and grid size; the notebook uses separate learning rates for weights and scales, chosen on validation and printed); a group whose weights all sit on grid points has zero scale gradient; and the estimator must be labelled on every number, since detached absmax with identity STE and learned scale with LSQ are different procedures. Arms F and G use learned per-group scales with LSQ and print the mean scale displacement; the opening cell's third number uses the same recipe.

### The Cost of Training Through a Quantizer <a id="qat-memory" name="qat-memory"></a>

Full-weight QAT keeps **full-precision latent weights** with full optimizer state. Four bytes for the weight, four for the gradient and eight for AdamW's two moments give 16 bytes per parameter:

$$16 \times 0.6 \times 10^9 \text{ bytes} \approx 9.6 \text{ GB}$$

held at once before activations, with BF16 autocast and activation checkpointing; the F and G runs peak within 14 GiB, fitting the one-GPU slot. If exceeded, the two repairs that preserve the matched-budget rule are an 8-bit optimizer (blockwise-quantized moments, about 6.0 GB total) or a smaller batch with gradient accumulation to the same tokens; either is stated beside the row and applied to the BF16 control.

The ledger explains the arm design: the BF16 control B needs the same 9.6 GB and no quantizer; adapter arm E needs only the packed base plus a rank-32 adapter, well under a gigabyte; distillation arm G adds the frozen teacher's forward pass temporarily. The INT4 arms start from GPTQ model D of Section 28.3 (packed body about 0.3 GB for Qwen3-0.6B); latent masters for E, F and G initialize from its dequantized weights; embedding and head stay in BF16 and are not trained. Layout: two codes per byte, one BF16 scale and one BF16 zero per 128 channels, 4.25 effective bits for the body.

### The Fair Comparison <a id="qat-fair" name="qat-fair"></a>

A few hundred steps on a training corpus improve a language model by themselves, so the notebook runs every trained arm on the same tokens, optimizer steps and data order, plus a **BF16 control** with no quantizer (arm B). On Qwen3-0.6B the base A is 16.21 WikiText-2 perplexity and the control B is 15.73: 0.48 points of domain adaptation come from the training tokens alone, so any quantized arm's drop must be read against both D (its post-training starting point) and B (the model that never saw a quantizer).

Matched conditions:

- **Tokens.** FineWeb-Edu slices drawn with the arm's seed, disjoint from the calibration array and the held-out FineWeb-Edu slice; evaluation is WikiText-2 test windows (`d2l.window_nll`) and the four-task suite.
- **Steps and budget.** 300 optimizer steps of four 2,048-token sequences (about 2.5M tokens, about two minutes per run); the opening cell's third number is arm F.
- **Optimizer.** AdamW on latent weights and learned scales, weight decay on weights, the two-point learning-rate grid $\lbrace 2\times10^{-5}, 1\times10^{-4}\rbrace$ chosen on a held-out FineWeb-Edu validation slice, never WikiText-2 test.
- **Data order.** The same seed draws the slices in the same order; seed 1 redraws and retrains the best arm.
- **Starting point.** C–G share GPTQ checkpoint D; E, F and G initialize from D's dequantized weights; embedding and head stay BF16.
- **Label.** Every row is **simulated (fake quantization)**: no speed is claimed.

Arm E adds a rank-32 adapter to every body linear with `d2l.add_lora` on the frozen packed GPTQ base. The base's codes and scales cannot move; adapters compensate the fixed rounding error but cannot reassign a code or move a scale, while full-weight QAT F can do both.

### Quantization-Aware Distillation <a id="qat-distill" name="qat-distill"></a>

Arm G is the same loop with a different loss: the student is the fake-quantized model initialized from D, the teacher the frozen BF16 base A under `torch.no_grad()`. Instead of cross-entropy, G minimizes the token-level forward KL from teacher to student, using `d2l.kd_loss` of Section 26.1 with temperature $\tau = 2$:

$$\mathcal{L}\_{\text{KD}} = \tau^2 \, D\_{\text{KL}}\!\left(\mathrm{softmax}(z\_{\text{teacher}}/\tau) \,\Big\Vert\, \mathrm{softmax}(z\_{\text{student}}/\tau)\right),$$

whose gradient with respect to student logits is the difference of softened distributions scaled by $\tau$. Everything else matches F: tokens, order, optimizer, learning-rate grid, steps, initialization from D, and LSQ group scales. A soft target helps a quantized student because a hard label puts gradient on one logit and zero on the other 151,935, whereas a full distribution puts a small gradient on every logit. The four-bit grid perturbs near-tied continuations most — exactly where the soft distribution carries information the hard label discards — and every token yields a dense gradient for all vocabulary entries. The cost is one teacher forward pass and vocab-sized logits, freed before the student's backward pass. On the notebook's numbers G moves below F by 0.27 perplexity (17.09 against 17.36) in both seeds, more than the paired interval and more than F recovers over D.

**The data-free route.** LLM-QAT removes external text: the BF16 teacher generates its own continuations from a few prompts, and the student is distilled on soft targets over them. **The production route.** The Nemotron 3 report describes a Nano model reaching NVFP4 through quantization-aware distillation at a far larger token budget; the route is named without quoting its numbers.

### Block-Scaled Formats: MXFP4, NVFP4 and MXFP8 <a id="qat-formats" name="qat-formats"></a>

The shipping format is part of the training question: the forward-pass quantizer, the export scale rule and the kernel arithmetic decide what the bits mean. Two block-scaled four-bit formats and their eight-bit sibling share an **element grid**: E2M1 for the four-bit formats, the eight magnitudes $\lbrace 0, 0.5, 1, 1.5, 2, 3, 4, 6\rbrace$ with both signs (sixteen values). They differ in block size and scale format.

- **MXFP4** (microscaling formats, Open Compute Project, Rouhani et al.) stores one shared scale per block of **32** values, in E8M0: eight bits encoding a power of two with no mantissa. The rule is $s = 2^{\lfloor\log\_2\mathrm{amax}\rfloor - 2}$, which puts the block maximum between 4 and 8 on a grid ending at 6, so some blocks clip their largest entry. Effective bits $4 + 8/32 = 4.25$.
- **NVFP4** uses one scale per block of **16** values in E4M3 (three mantissa bits) under one fp32 scale per tensor. The rule is $s = \mathrm{amax}/6$, rounded to the nearest E4M3 value after dividing out the tensor scale; the maximum starts on the top grid point and clips only if the rounded scale is smaller. Cost about 4.5 bits for tensors wider than a few hundred values.
- **MXFP8** uses E4M3 elements (E5M2 as wider-exponent alternative), block 32 and E8M0 power-of-two scale: $8 + 8/32 = 8.25$ bits.

<a id="tab_lm_qat_formats" name="tab_lm_qat_formats"></a>

| format | element grid | block | block scale | scale rule | effective bits | clipping of the block maximum |
|---|---|---|---|---|---|---|
| MXFP4 | E2M1 | 32 | E8M0, a power of two | $s = 2^{\lfloor \log\_2 \mathrm{amax} \rfloor - 2}$ | 4.25 | when $\mathrm{amax}/s \gt 6$; 41.5 percent of log-uniform blocks |
| NVFP4 | E2M1 | 16 | E4M3 + fp32 per tensor | $s = \mathrm{amax}/6$ rounded to E4M3 | 4.5 | only when the E4M3 scale rounds down, by at most one part in sixteen |
| MXFP8 | E4M3 | 32 | E8M0, a power of two | power-of-two rule for E4M3 | 8.25 | none in the normal range |
| INT4, group 64 | 15-level uniform, $\pm 7$ | 64 | fp16 | $s = \mathrm{amax}/7$ | 4.25 | none (absmax range) |
| INT4, group 32 | 15-level uniform, $\pm 7$ | 32 | fp16 | $s = \mathrm{amax}/7$ | 4.5 | none (absmax range) |

Three contrasts matter. The power-of-two scale is cheapest to apply but coarsest: the block maximum lands in $[4,8)$ grid units and clips in two blocks of five. Both four-bit formats use E2M1, so MXFP4 versus NVFP4 differs **only** in block size and scale format. Section 21.3 measured scale formats on Gaussian blocks of 16: an E4M3 block scale costs about 2 percent NMSE against exact fp32 (0.0091 against 0.0089), the power-of-two scale is 1.5 times worse, and MXFP4's larger block compounds it; in NVFP4 pretraining MXFP4 needed about a third more tokens (Abecassis et al.).

Rounding is nearest, ties to even (simulators also offer stochastic rounding); the main arms use ties-to-even. The scale rule affects gradients too: a clipped MXFP4 maximum gets no weight gradient, and the power-of-two scale moves only in exponent jumps, not as a smooth LSQ residual. The QAT arms use the integer grid; MX formats appear as post-training targets and released-file inspection.

### The MX Scale Rule and Its Clipping <a id="qat-mx-rule" name="qat-mx-rule"></a>

Let $f = \lfloor\log\_2\mathrm{amax}\rfloor$, so $\mathrm{amax} = 2^f \cdot 2^\alpha$ with $\alpha \in [0,1)$. The rule sets $s = 2^{f-2}$, so the block maximum in grid units is

$$r = \frac{\mathrm{amax}}{s} = 2^{\alpha+2} \in [4, 8).$$

Define **coverage** $\kappa = 6/r$. The grid represents the maximum when $\kappa \ge 1$, i.e. $r \le 6$; when $r \gt 6$ the maximum clips to $6s$ with relative error $(r-6)/r$, up to $(8-6)/8 = 1/4$. One exponent larger would put $r \in [8,16)$ and clip every block; one smaller would put $r \in [2,4)$ and waste the top of the grid.

**The log-uniform case.** If $\alpha$ is uniform on $[0,1)$ (natural when the maximum is the largest of many similarly distributed weights), $r$ is log-uniform on $[4,8)$ with density $1/(r\log 2)$. Then

$$P(r \gt 6) = \int\_{6}^{8} \frac{dr}{r \log 2} = \frac{\log(4/3)}{\log 2} \approx 0.415,$$

so 41.5 percent of blocks lose their largest entry, and the average squared relative error of the clipped maximum is

$$\mathbb{E}\!\left[\left(\frac{r - 6}{r}\right)^2 \mathbf{1}\_{r \gt 6}\right] = \frac{1}{\log 2}\int\_{6}^{8}\frac{(r-6)^2}{r^3}\,dr \approx 0.0093,$$

about 0.0224 conditional on clipping (RMS roughly 15 percent on the largest entry). Only the maximum can clip, so the fraction of *entries* clipped is $0.415/32 \approx 1.3$ percent in MXFP4; NVFP4 clips only when the E4M3 scale rounds down, by at most one part in sixteen. The derivation's numbers are compared with the gpt-oss histogram below.

### What a Released Model Stores <a id="qat-shipped" name="qat-shipped"></a>

gpt-oss-20b (OpenAI) ships its mixture-of-experts matrices in MXFP4. Two facts correct the phrase "a four-bit model". First, **only the experts are MXFP4**: attention, router, embedding and output head stay in BF16. For 24 layers with 32 experts, hidden width 2,880 and expert intermediate width 2,880, the gate, up and down expert matrices hold $24 \times 32 \times 3 \times 2880^2 = 19.11$ billion parameters; attention holds 0.64B, router 0.002B, embedding and head 1.16B, about 20.91B total. At 4.25 bits for experts and 16 for the rest, the file averages

$$\frac{19.11 \times 4.25 + (20.91 - 19.11) \times 16}{20.91} \approx 5.26 \text{ bits per parameter},$$

about 13.7 GB, not the $20.9 \times 4.25/8 = 11.1$ GB the label suggests:

<a id="tab_lm_qat_gptoss" name="tab_lm_qat_gptoss"></a>

| tensor group in gpt-oss-20b | parameters | storage | effective bits |
|---|---|---|---|
| experts (gate, up, down), 32 per layer, 24 layers | 19.11B | MXFP4 | 4.25 |
| attention (query, key, value, output) | 0.64B | BF16 | 16 |
| router | 0.002B | BF16 | 16 |
| embedding and output head | 1.16B | BF16 | 16 |
| whole checkpoint | 20.91B | mixed | 5.26 |

Second, **nothing is downloaded to check it**: `d2l.read_safetensors` parses the safetensors header and fetches only the layer-0 expert tensors by HTTP range requests, about 0.45 GB rather than 13.7 GB. `d2l.decode_mxfp4` unpacks nibbles and applies scales; the committed `lm-c11-gptoss-l0-mxfp4-stats` holds the histograms. Codes are symmetric and concentrated mid-range: about 26 percent at $\pm1$, 18 percent at $\pm2$, 16 percent at $\pm0.5$, 16 percent at $\pm1.5$, 11 percent at $\pm3$, 6.4 percent at $\pm4$, 4 percent zero, 2.6 percent at $\pm6$ (including clipped maxima). The measured fraction of blocks with maximum above $6s$ is 38.7 percent, close to the 41.5 percent predicted; block-scale exponents concentrate at $e=-6$ and $e=-5$ (63 percent of blocks), with the rest at $-7$ and $-4$.

Cautions: gpt-oss's experts have no BF16 twin, so nothing is re-quantized and histograms are reported as read; reading is not running — a full run needs 13–14 GiB plus KV cache and Triton 3.4+, and is optional. If range requests are refused, the fallback downloads shard 0 (about 5 GB). **Where the arithmetic is native:** Blackwell has native four-bit tensor-core paths (written, not run); Ada and Hopper run FP8 natively but emulate MXFP4/NVFP4, and Ampere emulates both. Emulation means dequantize and multiply wider; no result here is called "native FP4" on Ada or A100.

### Ternary Weights: BitNet b1.58 <a id="qat-ternary" name="qat-ternary"></a>

**BitNet b1.58** replaces every weight by $\lbrace -1,0,+1\rbrace$ times a single scale per matrix, the **absmean** quantizer:

$$\hat W = \gamma \, \mathrm{clip}\!\left(\mathrm{round}\!\left(\frac{W}{\gamma}\right),\, -1,\, 1\right), \qquad \gamma = \frac{1}{nm}\sum\_{i,j} \lvert W\_{ij} \rvert,$$

with eight-bit per-token absmax activations. "1.58" is $\log\_2 3$, the maximum entropy per ternary symbol; naive packed storage is 2 bits, and reported "1.58-bit" models are ternary weights, not 1.58-bit storage. The essential fact: the ternary model is **trained with the quantizer in the forward pass from the start of pretraining** (clipped STE with clipping at $\pm\gamma$); post-training a 16-bit model onto the ternary grid is not BitNet and is not expected to work.

### Conversion and the Exactness Check <a id="qat-convert" name="qat-convert"></a>

At the end of training the model is tensors of latent float32 weights and (in F and G) learned scales. `d2l.qat_export` recomputes each group's scale and zero from the learned values, rounds latent weights to codes with the same tie-to-even rule, clamps to range, packs two codes per byte along the input dimension in the Section 28.1 layout, and writes a `d2l.QTensor` per linear. The check is exact, not statistical: dequantized packed weights must equal the fake-quantized weights of the last forward pass element for element, codes must lie in range, and packed BF16 logits on a fixed batch must equal fake-quantized logits to BF16 rounding.

Three mismatches are common: a **storage cast** (the scale is float32 in training and BF16 or E4M3 in the file; cast before the final forward or keep it in storage dtype for the last steps); a **rounding tie** (PyTorch rounds ties-to-even; an E2M1 packer rounding ties to larger magnitude disagrees on exact half-way weights); and a **zero-point convention** (the asymmetric zero is rounded in code units before codes are computed, not added in weight units after rounding). On failure the check prints the first mismatching layer and tensor name; no timing runs until it passes. After conversion one row is timed with the int4 kernel of Section 28.1 — **real kernel, emulated format**, since arithmetic is BF16 and the format is stored, not multiplied, natively. A fake-quantized perplexity is an accuracy statement about the packed checkpoint; it is not a deployed result until the packed file is checked and timed.

### Worked Cases <a id="qat-worked" name="qat-worked"></a>

**The staircase at four points.** The STE table is the estimator in numbers: a three-bit grid over $[-6,6]$ with step 2. At $w = 2.7$, code 1 and $\hat w = 2$: true derivative 0, clipped STE 1, LSQ scale derivative $1 - 1.35 = -0.35$. At $w = 7.4$, clipped to $6 = 3\cdot2$: true and STE derivatives 0, scale derivative $+3$, pulling the scale outward. Interior weights pass gradient and nudge the scale by their residual; clipped weights do not move and push the scale with constant force.

**An MXFP4 block maximum.** Maximum 7.0: $\lfloor\log\_2 7\rfloor = 2$, $s = 1$, $r = 7$, clipped to 6 (loss $1/7 = 14.3$ percent). Maximum 7.9: $r = 7.9$, 24.1 percent loss, near the 25 percent worst case at $r = 8$. Maximum 8.0 jumps the floor to 3, $s = 2$, $r = 4$: no clip, top value half unused. Maximum 5.5: $s = 1$, $r = 5.5$, no clip. Under NVFP4 ($s = \mathrm{amax}/6$), 7.9 gives $s = 1.3167$, rounding on E4M3 (spacing 0.125) to 1.375, $r = 5.75$, no clip; rounding down to 1.25 would give $r = 6.32$, a 5.1 percent loss.

**The QAT gain against the control.** Qwen3-0.6B INT4 group 128: base A 16.21; GPTQ D 17.62 (loss 1.41); BF16 control B 15.73, so 0.48 points are domain adaptation. F at 17.36 recovers 0.26 of D's loss (18 percent); G at 17.09 recovers 0.53 (38 percent); against B the quantized models still sit 1.63 and 1.36 above.

**The ternary threshold.** For a standard Gaussian, the MSE-optimal three-level quantizer with levels $\lbrace -\alpha,0,\alpha\rbrace$ has threshold $t = \alpha/2$ and level $\alpha = \varphi(t)/(1-\Phi(t))$, giving $t = 0.612$, $\alpha = 1.224$, MSE 0.190<span></span>$\sigma^2$. Absmean uses $\gamma = \sqrt{2/\pi} = 0.798$ with boundary 0.399, MSE 0.264<span></span>$\sigma^2$, about 39 percent above optimum; BitNet's quality comes from training with the rule, not its optimality.

**The memory ledger.** Qwen3-0.6B has 0.596B parameters (0.441B in 196 body linears, 0.156B tied embedding/head). Full-weight training holds $0.596 \times 10^9 \times 16 = 9.54$ GB; freezing the BF16 pair (0.31 GB) leaves about 7.1 GB for the body. An 8-bit optimizer uses 10 bytes per parameter, cutting the body to 4.41 GB and total to about 6.0 GB.

### The Notebook and Its Claims <a id="qat-notebook" name="qat-notebook"></a>

The notebook asks whether training through the quantizer beats post-training quantization at INT4 within a matched two-minute budget, by how much, and how the answer changes at three bits. Model Qwen3-0.6B through `d2l.GPT`, float32 masters, BF16 autocast, activation checkpointing, peak within 14 GiB; training slices from FineWeb-Edu disjoint from calibration and held-out slice; evaluation WikiText-2 test windows and the four-task suite.

Steps: (1) question cell prints round-to-nearest 19.84, GPTQ 17.62, arm F 17.36; (2) draw data, measure the 9.6 GB state, fix 300 steps of four 2,048-token sequences (about 2.5M tokens), same slices/order, learning rates on validation; (3) the arms at INT4 group 128 (A–G: base, control, round-to-nearest, GPTQ, +LoRA rank 32, full-weight QAT with clipped STE and LSQ scales, distillation with `d2l.kd_loss` at $\tau = 2$; E/F/G from D; seed-1 repeat retrains the best); (4) diagnostics: weight displacement, changed-code fraction, scale drift; (5) export F with `d2l.qat_export`, verify equality, time one $1{,}024 \times 3{,}072$ `down_proj` as **real kernel, emulated format**; (6) simulate `d2l.quant_mx` for MXFP4/MXFP8/NVFP4 against INT4 groups 64 and 32, and read gpt-oss-20b layer-0 experts by range requests; (7) under `FULL=True`, repeat C–G at INT3.

Claims (paired bootstrap over the same windows; orderings require both seeds and an interval excluding zero): in both seeds G<F<E<D with margins 0.27, 0.11, 0.15 perplexity (seed 0) against half-widths about 0.05; the trained arms beat GPTQ while control B at 15.73 remains 1.36 below the best. At INT3 the margins over D widen to 3.7 (F) and 5.3 (G). MXFP4 sits above INT4 group 64 at 4.25 bits on both models, NVFP4 below INT4 group 32 at 4.5 bits, and MXFP8 within hundredths of INT8 per-channel.

Checks: `d2l.FakeQuantSTE` equals `d2l.fake_quant` forward and matches the clipped/LSQ backward rules; `d2l.FakeQuantLinear` matches detached and learned paths; `d2l.kd_loss` agrees with `F.kl_div`; `d2l.ternary_absmean` returns values in $\lbrace -\gamma,0,\gamma\rbrace$; `d2l.quant_mx` is exact on grid values, idempotent and reproduces Section 21.3's NMSE ratios; `d2l.decode_mxfp4` inverts a synthetic pack; the range reader returns promised bytes; `d2l.qat_export` passes the exactness check. Additions are `d2l.FakeQuantSTE`, `d2l.FakeQuantLinear`, `d2l.quant_mx`, `d2l.decode_mxfp4`, `d2l.read_safetensors`, `d2l.qat_export`, `d2l.ternary_absmean`; artifacts are `lm-c11-qat-log-qwen3-0p6b`, `lm-c11-gptoss-l0-mxfp4-stats`, the exported checkpoint when under 100 MB, and `data/compression_report.jsonl` rows.

### The Arms and the Protocol <a id="qat-arms" name="qat-arms"></a>

The table varies what is trained, holding model, data, budget and grid fixed. INT4 arms use the Section 28.3 asymmetric group-128 layout (4.25 bits), BF16 activations and embedding/head; INT3 repeats with INT4 learning rates. Seed 0 is the main draw; seed 1 retrains the best of E, F, G and reruns the GPTQ comparator.

<a id="tab_lm_qat_arms" name="tab_lm_qat_arms"></a>

| arm | recipe | INT4 ppl, seed 0 | INT4 ppl, seed 1 | INT3 ppl (`FULL`, seed 0) |
|---|---|---|---|---|
| A | BF16 base | 16.21 | — | — |
| B | BF16 control, same loop and tokens | 15.73 | — | — |
| C | round-to-nearest | 19.84 | — | 68.4 |
| D | GPTQ ([Section 28.3](12_compression-01-quantization-for-inference.md#sec_lm_gptq)) | 17.62 | 17.58 | 27.1 |
| E | D + LoRA rank 32, base codes frozen | 17.47 | 17.50 | 25.6 |
| F | D + full-weight QAT: clipped STE, LSQ per-group scales | 17.36 | 17.39 | 23.4 |
| G | D + QAT distillation: `d2l.kd_loss` vs BF16 teacher, $\tau = 2$ | 17.09 | 17.13 | 21.8 |

Protocol: 300 steps of four 2,048-token sequences (about 2.5M tokens, about two minutes per run), AdamW, validation-chosen learning rates (selected: $10^{-4}$ for E, $2\times10^{-5}$ for F, G and B), same slices/order, E/F/G from D. Perplexities are paired with `d2l.paired_bootstrap`; INT4 half-widths are about 0.05, and G<F<E<D holds in both seeds (margins 0.27, 0.11, 0.15 seed 0; 0.26, 0.11, 0.08 seed 1, all above the half-width). Control B at 15.73 sits 1.36 below the best trained arm and 0.48 below A.

Diagnostics: median displacement $\lVert W-W\_0\rVert\_F/\lVert W\_0\rVert\_F$ is 0.4 percent (F) and 0.5 percent (G); changed-code fraction reaches 5.1 percent (F) and 6.4 percent (G), rising over the first 50 steps and flattening after about 150; learned scales move 0.7 percent (F) and 0.9 percent (G). Training crosses rounding boundaries near code midpoints and slides the grid a little rather than rewriting the model; adapter E has no code change. At INT3 the margins widen from 0.26 to 3.7 (F) and 0.53 to 5.3 (G) over D.

The block-format arms are weights-only post-training round-to-nearest on Qwen3-0.6B and 1.7B with BF16 activations and embedding/head; the INT4 rows use one fp16 symmetric scale per group:

<a id="tab_lm_qat_block" name="tab_lm_qat_block"></a>

| weight format (effective bits) | Qwen3-0.6B | Qwen3-1.7B |
|---|---|---|
| BF16 | 16.21 | 11.42 |
| INT8 per-channel (about 8.0) | 16.26 | 11.46 |
| MXFP8 (8.25) | 16.29 | 11.48 |
| INT4 group 64, fp16 scale (4.25) | 18.12 | 12.71 |
| MXFP4 (4.25) | 18.47 | 12.96 |
| INT4 group 32, fp16 scale (4.5) | 18.20 | 12.74 |
| NVFP4 (4.5) | 17.92 | 12.62 |

At matched bits MXFP4 is above INT4 group 64 on both models (by 0.35 and 0.25, intervals excluding zero), NVFP4 below INT4 group 32 (by 0.28 and 0.12), and MXFP8 within 0.03 and 0.02 of INT8 per-channel. The table is simulated, weight-only, and claims no speed.

### Production Settings and Libraries <a id="qat-defaults" name="qat-defaults"></a>

**torchao** carries a prepare/convert QAT flow (fake-quantized linears running clipped STE with per-group scales, training on latent weights, conversion to the quantized tensor subclass), pinned by version and try/except-gated. **NVIDIA Model Optimizer** provides FP8/NVFP4 quantization and quantization-aware distillation (the production home of NVFP4); **llm-compressor** carries calibration-and-deployment workflows; **LLM-QAT** is the data-free recipe; **ParetoQ** the source of training-aware comparisons across one to four bits; **BitNet** the reference for the ternary exercise.

Differences from this section's arms: vendor recipes usually quantize weights and activations and sweep or learn activation quantizers, so weight-only INT4 gains are a lower bound; released four-bit models are much larger; and the arms train through the integer grid while deployment formats are MXFP4/NVFP4, whose clipping and scale rule make MX training a different optimization.

### Related Methods and Contrasts <a id="qat-relations" name="qat-relations"></a>

The method sits beside post-training quantization (Sections 28.1–28.4), which fixes weights and chooses codes, scales or a basis while QAT moves the weights; the two compose (rotation then QAT is a natural pairing, not measured here). At INT4, 300 steps close part of GPTQ's 1.41 gap (0.26 F, 0.53 G); at INT3 they close 3.7 and 5.3, where training-aware methods are usually reported. Adapters on frozen weights (E) cannot reassign codes; knowledge distillation is G with a quantizer in the student; low-precision pretraining (Section 21.3) applies the same estimator family from scratch, with Nemotron 3 the middle route; ternary quantization (BitNet) trains through absmean from the start; pruning (Section 28.6) is the other training-aware axis, with masks fixed and remaining weights trained.

### Limits of the Evidence <a id="qat-limits" name="qat-limits"></a>

Evidence is one small model (Qwen3-0.6B), one 300-step budget (about 2.5M tokens, learning rates on one validation slice), and one weight-only INT4 group-128 grid with BF16 activations and embedding/head. The INT4 margins over GPTQ (0.26, 0.53) are small against the 1.36 separating the best arm from control B; INT3 rows are seed 0 only and seed 1 does not cover B or C. Training is simulated with one timed real-kernel (emulated-format) layer, so no speed is claimed for the trained model. The block-format table is weights-only round-to-nearest without GPTQ or MX training; gpt-oss has no BF16 twin; Blackwell's native path is unrun. Transferable claims are qualitative: the control matters, the fixed-code adapter has a ceiling, coarser grids leave more for training, the power-of-two scale costs more at matched bits.

### Open Questions <a id="qat-open" name="qat-open"></a>

**Training through block-scaled formats** (MXFP4 clipping and exponent jumps; whether it recovers the 0.25–0.35 perplexity MXFP4 loses to INT4 group 64). **QAT after a rotation.** **Larger models and longer budgets** (the table on Qwen3-8B with a scale-appropriate token budget). **Data-free distillation at three bits** versus G. **Training through pruning and quantization together.** **Mixture-of-experts training** (per-expert LSQ normalization and distillation under differing routing).

### A Checklist for a QAT Run <a id="qat-checklist" name="qat-checklist"></a>

1. **Fix format and layout** (bits, group, symmetric/asymmetric, storage dtypes, 16-bit tensors); print `d2l.effective_bits`; name block size and scale format.
2. **Label the estimator**: detached absmax STE, learned scales with LSQ, or learned zero point; print the scale learning-rate factor.
3. **State the starting point** (latent weights/scales from GPTQ's dequantized weights or BF16 base; embedding and head BF16).
4. **Match the comparison**: same tokens/order, steps, optimizer, validation-chosen learning rates, and the **BF16 control**.
5. **Budget memory**: 16 bytes per latent parameter (9.6 GB for 0.6B), autocast and checkpointing; over the slot, use an 8-bit optimizer or accumulation for the control too.
6. **Log diagnostics**: displacement, changed-code fraction, scale drift.
7. **Convert and check before timing**: `d2l.qat_export` exact equality, codes in range, BF16 logits; then time one layer as **real kernel, emulated format**.
8. **Keep hardware honest**: MXFP4/NVFP4 arithmetic is native only on Blackwell; never claim speed from fake quantization.
9. **For released block-scaled files**, compute whole-checkpoint effective bits from the header, inspect a layer by range request.
10. **Report fairly**: paired intervals, both seeds for orderings, across-seed range, one `d2l.compression_row` per configuration.

### What the Section Establishes <a id="qat-closing" name="qat-closing"></a>

Training through a quantizer needs a gradient for a staircase with zero true derivative: the clipped STE gives weight gradient one inside the range and zero outside, and with absmax scaling and clip ratio one it is the identity everywhere; LSQ adds scale gradient $k-(w-z)/s$ inside and $-n$ or $p$ outside. The estimator is a biased surrogate, and a fair comparison matches tokens, steps, order and validation-chosen learning rates with a BF16 control; adapters on frozen codes have a structural ceiling. Quantization-aware distillation replaces the hard label with forward KL against the BF16 teacher (the Nemotron 3 route to NVFP4).

MXFP4 stores E2M1 with an E8M0 scale per 32 (4.25 bits), clipping if $r = \mathrm{amax}/s \gt 6$ — 41.5 percent of log-uniform blocks, RMS clip error about 15 percent; NVFP4 uses E4M3 per 16 under one fp32 tensor scale (4.5 bits); MXFP8 uses E4M3 per 32 (8.25 bits). gpt-oss-20b stores only its experts in MXFP4: 5.26 effective bits, 13.7 GB rather than 11.1 GB. Ternary weights (BitNet b1.58) train with the absmean quantizer from the start. The integer-grid arms move Qwen3-0.6B from 17.62 to 17.36 (F) and 17.09 (G), with INT3 margins 3.7 and 5.3; MXFP4 sits above INT4 group 64 and NVFP4 below INT4 group 32; all simulated, deployed only after conversion, exactness check and kernel timing.

### Notation for This Section <a id="qat-notation" name="qat-notation"></a>

| symbol | meaning |
|---|---|
| $W$, $\hat W = Q(W)$ | latent full-precision weight and its fake-quantized image |
| $s$, $z$ | group scale and zero point |
| $-n$, $p$ | lower and upper clipping bounds in code units; $n = p = 2^{b-1}-1$ symmetric |
| $u = (w-z)/s$, $k$ | weight in grid units and its clipped integer code |
| $\partial \hat w/\partial w$ | clipped straight-through derivative: 1 inside, 0 outside |
| $\partial \hat w/\partial s$ | LSQ scale derivative: $k-u$ inside, $-n$ or $p$ outside |
| $\kappa = 6/r$ | MXFP4 coverage of the block maximum in grid units |
| $r = \mathrm{amax}/s$ | block maximum in scale units |
| $\gamma$ | absmean ternary scale |
| $\tau$ | distillation temperature |
| A–G | the arms of the QAT table |

### Reading the Section's Claims <a id="qat-reading" name="qat-reading"></a>

**Identities** are derivations checked in Worked Cases; **implementation checks** are exact to float tolerance; **model claims** are fake-quantization measurements with paired intervals, two seeds for orderings and the BF16 control, with one timed row labelled **real kernel, emulated format**; **literature directions** are stated where the measurement agrees. The Nemotron 3 route is quoted, not reproduced.

### Summary <a id="summary-5" name="summary-5"></a>

- QAT keeps a full-precision latent weight $W$, computes $\hat W = Q(W)$ in the forward pass, and trains $W$ through a straight-through estimator; clipped STE gives weight gradient 1 inside $[-ns,ps]$ and 0 outside (identity everywhere under absmax with clip ratio one), and LSQ gives scale gradient $k-u$ inside, $-n$ or $p$ outside.
- A fair comparison matches tokens, steps, optimizer and order, chooses learning rates on validation, and trains a **BF16 control**: it moves the base from 16.21 to 15.73, so 0.48 points are domain adaptation. Adapters on frozen codes (E) sit above full-weight QAT (F), 17.47 against 17.36; distillation (G) with `d2l.kd_loss` at $\tau = 2$ reaches 17.09. The INT4 ordering is G<F<E<D (17.62) in both seeds; INT3 margins widen to 3.7 and 5.3; all simulated.
- Block formats share E2M1: **MXFP4** E8M0 per 32 (4.25 bits, clipping when $r \gt 6$: 41.5 percent of log-uniform blocks); **NVFP4** E4M3 per 16 under one fp32 tensor scale (4.5); **MXFP8** E4M3 per 32 (8.25). At matched bits MXFP4 is above INT4 group 64, NVFP4 below INT4 group 32, MXFP8 within hundredths of INT8.
- gpt-oss-20b keeps only expert matrices in MXFP4, the rest BF16: 20.9B parameters average 5.26 bits, about 13.7 GB, verified by range-request histograms. Four-bit arithmetic is native only on Blackwell; deploy only after `d2l.qat_export` exactness and a timed layer. Ternary weights (BitNet b1.58) train with the absmean quantizer from the start; full-weight QAT memory is 16 bytes per latent parameter (9.6 GB for 0.6B).

### Exercises <a id="exercises-5" name="exercises-5"></a>

1. **(check) Identity gradient and learned scale.** Show the clipped STE weight gradient is the identity under absmax clip ratio one. With a learnable scale, compute weight and scale gradients inside and above the range.
1. **(check) What "released in MXFP4" stores.** From gpt-oss-20b shapes compute effective bits and file size; why not $20.9 \times 4.25/8$ GB? Why can casting the learned scale to BF16 after the final forward break the export exactness check, and what are the two repairs?
1. **(derive) The MX scale rule.** Express $\kappa = 6/r$ via the mantissa; derive the clipping condition and relative error; show clip probability $\log(4/3)/\log 2 \approx 0.415$ for log-uniform maxima; evaluate expected squared clip error overall and conditional.
1. **(derive) The optimal ternary quantizer.** For a standard Gaussian and levels $\lbrace -\alpha,0,\alpha\rbrace$, derive $t = \alpha/2$, $\alpha = \varphi(t)/(1-\Phi(t))$, solve ($t \approx 0.612$, $\alpha \approx 1.224$, MSE about 0.190<span></span>$\sigma^2$), and compare with absmean (MSE about 0.264<span></span>$\sigma^2$).
1. **(measure) Flipped codes and MX recovery.** From arm F plot changed-code fraction against step for both learning rates and repeat for G; then quantize Qwen3-0.6B to MXFP4 and compare 100 steps through the MX quantizer with 100 steps through INT4 group 64 at 4.25 bits.
1. **(open) Data-free QAT distillation.** Implement LLM-QAT's recipe (teacher-generated continuations, soft targets) and compare with G at INT3 under a matched budget.

## Pruning and Sparsity <a id="sec_lm_pruning" name="sec_lm_pruning"></a>

In [Reconstruction-Based Quantization](12_compression-01-quantization-for-inference.md#sec_lm_gptq) the column sweep fixed one weight at a time while the rest compensated, showing that most weights are small and a few columns carry much of the output. The opening cell takes that literally: it loads Qwen3-1.7B in BF16, sets half the body weights to zero by magnitude, and prints WikiText-2 perplexity 318.4 against the dense model's 11.42, while decode is 148.1 against 148.0 tokens per second — a zero in a dense BF16 matrix is still a BF16 number the kernel reads and multiplies. Removing weights changes quality; it changes speed only if the pattern of removal is one the kernel can skip.

This section asks which weights can go, which zero patterns a kernel can skip, and how the pattern trades quality for speed. Four granularities answer the first two: unstructured, 2:4 semi-structured (two nonzeros per four consecutive inputs), channel or neuron, and whole-block depth pruning. Saliency — magnitude, Wanda, and SparseGPT's reconstruction sweep with a zero grid — decides which weights go. The closing question is what recovers a model that has lost whole layers: distillation from the original model, limited by recovery capacity.

### Four Granularities of Removal <a id="prune-granularities" name="prune-granularities"></a>

A pruning method is a **mask** (which weights become zero) and a **pattern** (what storage and kernel agree on). The mask decides quality; the pattern decides whether quality is bought with any speed:

<a id="tab_lm_prune_patterns" name="tab_lm_prune_patterns"></a>

| granularity | pattern | what changes in bytes | what changes in arithmetic | kernel |
|---|---|---|---|---|
| unstructured | any selected weights per row | nothing in a dense layout; compressed indices save bytes but a dense GEMM cannot skip them | nothing on a dense kernel | sparse formats rarely beat dense for LLM shapes |
| 2:4 semi-structured | exactly two nonzeros in each group of four consecutive inputs | 36 bits per group of four BF16 weights: 9 bits per weight, ratio 0.5625 | sparse tensor cores run at twice the dense rate on the structured groups | cuSPARSELt or CUTLASS; compute capability 8.0 or higher |
| channel or neuron (structured width) | whole columns or rows of a matrix; whole MLP neurons | bytes fall in proportion to the parameters removed | smaller dense matrices, faster on every GEMM | any dense kernel |
| whole block (depth) | entire transformer blocks | bytes fall in proportion to the blocks removed | fewer layers, faster on every kernel | any dense kernel |

Setting weights to zero in a dense tensor changes values, not shape: a $d \times d$ matrix with half its entries zero is still $d^2$ numbers read at the dense rate. Unstructured sparsity changes neither bytes nor arithmetic on dense kernels. The 2:4 pattern was defined for a kernel: NVIDIA sparse tensor cores since Ampere accept two nonzeros per four consecutive inputs with a 2-bit index each; arithmetic doubles and bytes fall to 0.5625 of dense BF16. Channel and depth pruning produce smaller dense GEMMs. Patterns change **bytes** when storage represents zeros implicitly and **arithmetic** when the kernel multiplies fewer values or faster; confusing the two explains most claims in the literature.

### Saliency: Magnitude, Wanda and SparseGPT <a id="prune-saliency" name="prune-saliency"></a>

**Magnitude** scores a weight by $\lvert W\_{ij}\rvert$ and removes the smallest; it needs only the weight and is the baseline. It is not comparable across rows — one row's weights can be an order of magnitude larger — so a global threshold ruins small-scale rows (the opening cell). The correction is structural: prune **per output row**, each row keeping its own top fraction, because rows contribute independently and have their own scales.

**Wanda** (Sun et al.) adds the input scale. For weight $w\_{ij}$ connecting input $j$ to output row $i$,

$$S\_{ij} = \lvert w\_{ij} \rvert \cdot \lVert x\_j \rVert\_2, \qquad \lVert x\_j \rVert\_2 = \sqrt{\sum\_t x\_{tj}^2},$$

compared within row $i$ only. Since $\lVert x\_j \rVert\_2^2 = H\_{jj}$ in the notation of Section 28.3, Wanda is the square root of $w\_{ij}^2 H\_{jj}$: the loss increase of zeroing weight $ij$ when only the diagonal of $H$ is kept. It needs one pass for per-channel activation norms (`d2l.collect_input_stats` of Section 28.2 or the diagonal of `d2l.accumulate_hessian`) and a sort per row; it does **no update** — after masking, no remaining weight moves and no compensation is computed.

**SparseGPT** (Frantar and Alistarh) is GPTQ's reconstruction method with a **zero grid**: a weight is kept or set to zero, and the Optimal Brain Surgeon sweep chooses columns, quantizes each to its nearest grid point (zero when the mask requires it), and lets unfixed columns compensate. The sweep is the same Cholesky sweep with the same Hessian and damping; the block version fixes a fraction of columns per output row in a block of 128, chooses the mask inside the block by OBS cost while sweeping, updates remaining columns, and proceeds block by block. The "true-sequential" option updates the trailing block after every column; the notebook runs the 28-block true-sequential sweep. Consequences: zeroing weight $j$ with no compensation costs $w\_j^2 H\_{jj}$ (the square of Wanda's score), and with optimal compensation $w\_j^2/[H^{-1}]\_{jj}$, never larger. Magnitude drops the $H\_{jj}$ factor; Wanda keeps the diagonal and drops compensation; SparseGPT keeps both and pays with the Hessian accumulation and sweep.

### What Zeroing Costs: Diagonal against Compensated <a id="prune-cost" name="prune-cost"></a>

Fix one output row, error $\delta = \hat w - w$, loss $\delta^\top H\delta$ of Section 28.3. Zeroing weight $j$ commits $\Delta = -w\_j$ at coordinate $j$.

**The uncompensated cost.** Setting $\delta\_j = -w\_j$ and keeping the rest gives

$$L\_{\text{no update}} = w\_j^2 H\_{jj},$$

the squared Wanda score; magnitude keeps only $w\_j^2$.

**The compensated cost.** The OBS step moves every free weight by $\delta = (\Delta/G\_{jj})Ge\_j$ with $G = H^{-1}$ and costs $\Delta^2/G\_{jj}$; with $\Delta = -w\_j$,

$$L\_{\text{comp}} = \frac{w\_j^2}{[H^{-1}]\_{jj}}, \qquad \delta\_k = -w\_j\frac{[H^{-1}]\_{kj}}{[H^{-1}]\_{jj}} \quad (k \neq j).$$

**The inequality.** For every $j$, $[H^{-1}]\_{jj} \ge 1/H\_{jj}$, with equality iff $e\_j$ is an eigenvector of $H$. Proof by Cauchy–Schwarz on $H^{1/2}e\_j$ and $H^{-1/2}e\_j$: $1 = (e\_j^\top e\_j)^2 \le (e\_j^\top H e\_j)(e\_j^\top H^{-1}e\_j) = H\_{jj}[H^{-1}]\_{jj}$. Equality means $He\_j \propto e\_j$, i.e. channel $j$ is uncorrelated with the rest. Hence $L\_{\text{comp}} \le L\_{\text{no update}}$, and compensation saves the factor

$$\frac{H\_{jj}}{1/[H^{-1}]\_{jj}} = H\_{jj}\,[H^{-1}]\_{jj} \ge 1,$$

which can be several times one when channel $j$ is strongly correlated with others (its conditional curvature is small). Wanda cannot see this correlation: it ranks as if cancellation were impossible, while SparseGPT performs it.

**The smallest case.** Two coordinates with $H = \begin{pmatrix} 1 & 0.9 \\\\ 0.9 & 1 \end{pmatrix}$: $G = \frac{1}{0.19}\begin{pmatrix} 1 & -0.9 \\\\ -0.9 & 1 \end{pmatrix} \approx \begin{pmatrix} 5.263 & -4.737 \\\\ -4.737 & 5.263 \end{pmatrix}$, so $H\_{11}[H^{-1}]\_{11} = 5.263$. Zeroing coordinate 1 costs $w\_1^2$ with no update and $w\_1^2/5.263 = 0.19\,w\_1^2$ with compensation, moving coordinate 2 by $\delta\_2 = +0.9\,w\_1$; directly, $\delta = (-w\_1, 0.9w\_1)$ gives $\delta^\top H\delta = 0.19\,w\_1^2$. The neighbour moves up while the zeroed weight goes to zero because the channels move together.

**What the scores are.** Magnitude uses $w\_j^2$; Wanda $w\_j^2 H\_{jj}$; SparseGPT computes the compensated column sequentially and updates remaining weights. Since $H\_{jj}$ and $G\_{jj}$ depend only on the input channel, per-row comparison respects the shared Hessian.

### The 2:4 Pattern and Its Bytes <a id="prune-24" name="prune-24"></a>

The **2:4 semi-structured** pattern keeps exactly two nonzeros in every group of four consecutive weights along the input dimension of each output row — the shape sparse tensor cores since Ampere multiply at twice the dense rate. The compressed matrix stores, per group of four, two surviving 16-bit values and a 2-bit index for each saying which position it occupies.

**The byte ratio.** Dense four BF16 weights are $4 \times 16 = 64$ bits; 2:4 stores two BF16 values (32 bits) and two 2-bit indices (4 bits), 36 bits:

$$\text{bits per weight} = \frac{32 + 4}{4} = 9, \qquad \text{byte ratio} = \frac{9}{16} = 0.5625,$$

so compressed weights are 56.25 percent of dense BF16 bytes, not 50; metadata adds half a bit per weight. The realized ratio is higher if some tensors stay dense (embedding and head are not pruned), so model storage is counted tensor by tensor.

**What the ratio bounds.** At batch one decode is bound by weight bytes, $t \ge W/\beta$ (Section 13.2): if the kernel reads only compressed bytes, decode time can fall to 0.5625 of dense, bounded by

$$\frac{1}{0.5625} = \frac{16}{9} \approx 1.78.$$

The whole-model speedup is smaller by the share of bytes left dense. At prefill and large batches, the sparse tensor cores' twice-dense rate bounds speedup at

$$\frac{\pi\_{\text{sparse}}}{\pi\_{\text{dense}}} = 2$$

on pruned linears, again smaller whole-model because attention and dense layers do not double. These are datasheet bounds; the host reports whether the sparse path runs and the measurements check. A crossover model: $t\_{\text{dense}}(B) = \max(w/\beta, 2Bmn/\pi)$ and $t\_{\text{2:4}}(B) = \max(0.5625\,w/\beta, 2Bmn/(2\pi)) + \tau\_0$, with $\tau\_0$ the sparse kernel's fixed launch and metadata overhead; the sparse time wins in both regimes once $\tau\_0$ is covered, and the overhead keeps it at or behind dense for the smallest batches.

**Conversion and its checks.** The mask must be **conformant** (exactly two nonzeros per group of four along the input dimension); unstructured magnitude, Wanda or SparseGPT masks generally are not, and `d2l.to_semi_structured` raises on a nonconformant group or chooses the two smallest-cost weights within each group when asked to conform. The compressed matrix must **compute what the dense masked one computed**: `d2l.to_semi_structured` converts to PyTorch's semi-structured layout (`torch.sparse.to_sparse_semi_structured`), and the check asserts the sparse multiply reproduces the dense masked output to BF16 rounding before timing. The backend is printed; PyTorch documents the kernels for compute capability 8.0 or higher (including Ada), but which backend wins is measured. If the backend is unavailable or reports no benefit, the row says so.

### Arithmetic Intensity and the 2:4 Roofline <a id="prune-roofline" name="prune-roofline"></a>

A layer's time is at least $t(B) \ge \max(\text{bytes}/\beta, \text{flops}/\pi)$; arithmetic intensity (flops/bytes) says which term binds. For the $m \times n$ `down_proj` at batch $B$, flops are $2Bmn$, dense BF16 bytes are $2mn + 2B(m+n)$, and

$$I\_{\text{dense}}(B) = \frac{2Bmn}{2mn + 2B(m+n)} = \frac{Bmn}{mn + B(m+n)},$$

about 1 flop per byte at batch 1, 16 at batch 16, 219 at batch 256 and 872 at batch 2,048 for $2048 \times 6144$. The host ridge is $\pi/\beta = 165\ \text{TFLOP/s}/0.62\ \text{TB/s} \approx 266$ flops per byte: batches below are memory-bound, above compute-bound. For 2:4, weight bytes fall to $0.5625 \cdot 2mn$ while flops stay, so

$$I\_{2:4}(B) = \frac{Bmn}{0.5625\,mn + B(m+n)},$$

about 350 at batch 256, 571 at 512 and 1,080 at 2,048; but sparse rate $2\pi = 330$ TFLOP/s raises the ridge to about 532 flops per byte, and the 2:4 layer leaves the memory-bound regime only near batch 460 once activation bytes count (about 300 weight-only). At batch 2,048 dense's bound is 312 µs and 2:4's 156 µs; measured 360 and 198 µs are 87 and 79 percent. At batch 1 dense is memory-bound with a 40.6 µs bound and runs in 46 µs (88 percent), while 2:4 has a 22.8 µs bound and runs in 52 µs (44 percent) — overhead and lower efficiency. A format speeds up a layer only where its bound binds and the kernel reaches it.

### Structured Pruning: Width and Depth <a id="prune-structured" name="prune-structured"></a>

Structured pruning produces a smaller dense model that every kernel and batch benefits from. **Width pruning** removes whole MLP neurons or output channels. The unit is a SwiGLU neuron: its gate row, up row and matching column of `down_proj` go together, since the three meet through $h\_j = \mathrm{silu}(u\_j)\odot v\_j$ and column $W\_{2,:,j}$. Its importance over calibration tokens is the squared norm of its output contribution:

$$I\_j = \left\lVert W\_{2,:,j} \right\rVert\_2^2 \cdot \mathbb{E}\_t\left[h\_{tj}^2\right],$$

the down-projection column norm times mean squared activation, measured on the calibration slice with Section 28.2's machinery. Smallest-<span></span>$I\_j$ neurons are removed across blocks; the notebook ranks within each layer, so every block loses the same fraction, and the model stays dense (gate/up shrink to $4608 \times 2048$, down to $2048 \times 4608$).

**Depth pruning** removes whole blocks. **Block influence** is one minus the average cosine similarity between residual stream entering and leaving:

$$\mathrm{BI}\_l = 1 - \frac{1}{N}\sum\_{t=1}^{N} \frac{\langle h\_{l,t}^{\text{in}},\, h\_{l,t}^{\text{out}} \rangle}{\lVert h\_{l,t}^{\text{in}} \rVert\_2\,\lVert h\_{l,t}^{\text{out}} \rVert\_2},$$

with $h^{\text{out}} = h^{\text{in}} + \mathrm{attn}(\cdot) + \mathrm{mlp}(\cdot)$. A block whose output is close in direction to its input contributes little rotation; *The Unreasonable Ineffectiveness of the Deeper Layers* finds the last layers of many models are like this and that removing a few least-influential middle-to-late blocks costs less. The notebook computes $\mathrm{BI}\_l$ from hooks and drops the five blocks with smallest influence, copying the remaining 23 with `d2l.prune_depth`. Removing middle blocks works because blocks share one residual space.

**What each costs and buys.** Width pruning of 25 percent of the MLP removes $0.25 \times 28 \times 3 \times 2048 \times 6144 = 264.2$ million of 1.720 billion parameters, leaving 1.456 billion and 2.91 GB BF16; depth pruning of five blocks removes $5 \times 50.33 = 251.6$ million, leaving 1.469 billion and 2.94 GB. Nearly equal parameter removals make the comparison fair. Both speed up every batch in proportion to smaller matrices, and both lose more quality without recovery than unstructured pruning at the same parameter count, because a removed unit takes a whole direction with it. The low-rank baseline of Section 33.5 (top-<span></span>$r$ singular directions, Eckart–Young) is measured in one cell: it changes a layer to two thin factors needing two GEMMs; on validation perplexity it ranks layers more finely than the neuron norm and is reported without becoming an arm; LoRA recovery is a low-rank addition in the same family.

### Recovery by Distillation <a id="prune-recovery" name="prune-recovery"></a>

A structured-pruned model has lost whole neurons or blocks; the repair is training again. Training against the next token alone discards what the original knew beyond the hard label; **distillation from the original model** uses the soft targets of Section 26.1: the original BF16 model is the frozen teacher, the pruned model the student, and the loss on a FineWeb-Edu slice is forward KL plus a small next-token term:

$$\mathcal{L}\_{\text{rec}} = D\_{\text{KL}}\!\left(p\_{\text{teacher}}\,\Big\Vert\, p\_{\text{student}}\right) + 0.1\,\mathcal{L}\_{\text{next-token}},$$

computed with `d2l.kd_loss(..., kind='fkl')` plus 0.1 times cross-entropy against the true token; the 0.1 is a stated choice, with the KL supplying dense gradients from near-ties and the small term anchoring to text. Training is 300 steps on the same two-minute budget, learning rate chosen on a held-out FineWeb-Edu validation slice, never WikiText-2.

Recovery is capacity-limited on purpose: **LoRA adapters of rank 64** on the pruned model with `d2l.add_lora`, frozen pruned weights, adapters merged before timing so the deployed model is dense and has the pruned model's speed. Minitron's full-weight distillation with an 8-bit optimizer is the T2 extension; the two-minute LoRA recovery is the T1 version. The unstructured arms get **no** recovery, so recovered structured models are compared only with their own unrecovered baseline and with a parameter-matched reference with that caveat. Results: width-pruned goes from 17.5 to 13.32 perplexity after 300 steps, depth-pruned from 17.4 to 13.28; the two recovered configurations are tied within the paired interval, and dense BF16 at 11.42 remains 1.9 points below.

### Which Blocks Go: The Influence Profiles <a id="prune-influence" name="prune-influence"></a>

Averaged over 16 calibration sequences of 2,048 tokens, one minus the residual cosine of a block has median 0.14 across Qwen3-1.7B's 28 blocks; the five smallest are blocks 19 (0.041), 20 (0.044), 18 (0.049), 21 (0.052) and 22 (0.061) — a consecutive middle-to-late cluster whose streams barely turn — while the first three blocks exceed 0.25 and the last block, facing the final norm and head, keeps more influence. Dropping that cluster is the depth arm (23 blocks remain, 251.6M parameters removed, 17.4 perplexity). Ranking matters more than count: removing the first five blocks instead gives perplexity above 80, and a random five lands in the twenties, far outside the interval of 17.4. The profile is computed once from forward hooks (`d2l.block_influence`) and committed beside the layer timings.

The width arm rests on the neuron-importance profile similarly. In each block's MLP, the 25 percent of neurons with smallest importance carry about 7 percent of the summed squared output contribution $\sum\_j I\_j$, so the kept 4,608 neurons preserve about 93 percent on the calibration slice. Ranking by column norm $\lVert W\_{2,:,j}\rVert\_2$ alone — $I\_j$ without the activation term — agrees on most neurons but disagrees on a few percent, exactly those with small columns and large activations; the contraction is what the full importance catches. Before trusting a structured pruning number, check the profile: a flat influence curve means an expensive drop; a few dominant neurons or blocks permit deeper cuts than parameter counts suggest.

### The Notebook and Its Claims <a id="prune-notebook" name="prune-notebook"></a>

The notebook asks which pattern keeps quality at half sparsity and which buys measured speed on Qwen3-1.7B BF16 through `d2l.GPT`; activation norms come from `d2l.collect_input_stats`, Hessians from `d2l.accumulate_hessian`, evaluation from WikiText-2 test windows and the four-task suite. **Part A, quality:** with the 128-sequence calibration array (seed 0, repeated seed 1), prune magnitude and Wanda at 30–70 percent unstructured and magnitude, Wanda and SparseGPT at 50 percent and 2:4; SparseGPT uses the true-sequential 128-column sweep, with masked weights exactly zero and per-row loss at most Wanda's. **Part B, speed:** convert MLP linears to 2:4 with `d2l.to_semi_structured`, assert the sparse output matches dense masked output within BF16 rounding, time one $2048 \times 6144$ `down_proj` at batches 1, 16, 256, 2,048 for dense, dense-with-zeros and 2:4, then whole-model prefill and decode (embedding/head dense). **Part C, structure:** width keeps 4,608 of 6,144 MLP neurons; depth drops the five lowest-influence blocks; both without recovery and after 300 steps of LoRA rank-64 distillation. **Chapter table/frontier:** `tab_lm_comp_all` is built from `data/compression_report.jsonl`; `fig_lm_comp_frontier` plots quality against bytes and measured decode speed, simulated rows hollow.

Six claims survive: **Wanda far below magnitude at 50 percent** in both draws (11.93 against 12.74); **SparseGPT at least as good as Wanda on average**, below at 50, 60, 70 percent and 2:4 (12.05 against 12.31), tied at 30 and 40 percent; **2:4 costs more than unstructured 50 percent** (SparseGPT 12.05 against 11.84, Wanda 12.31 against 11.93, magnitude 13.94 against 12.74); **unstructured 50 percent gives no speedup on dense kernels** (148.1 against 148.0 tokens per second); **2:4 speeds up prefill and large batches, little at batch 1 on this stack** (prefill 9,800 to 13,900, layer at batch 2,048 360 to 198 µs, batch-1 decode 143 against 148); **structured without recovery is worse than unstructured at matched parameters, and distillation closes much of the gap** (17.5 against about 11.5, 13.32 after recovery, one run; pruned dense decode 174/172 from 2.91/2.94 GB against 3.44 GB).

Checks: masked weights exactly zero; SparseGPT per-row loss at most Wanda's; `d2l.to_semi_structured` reproduces dense masked output and raises on nonconformant groups; metadata count $9/16$; structured parameter counts (1.456 and 1.469 billion) asserted; merged adapters equal base plus adapter. Additions are `d2l.prune_masks`, `d2l.wanda_prune`, `d2l.sparsegpt_prune`, `d2l.to_semi_structured`, `d2l.block_influence`, `d2l.prune_mlp_width`, `d2l.prune_depth`; artifacts include the Wanda masks when kept (about 0.2 GB), `lm-c11-prune-speed-qwen3-1p7b`, `tab_lm_comp_all`, and the frontier figure.

### The Arms and the Protocol <a id="prune-arms" name="prune-arms"></a>

Quality numbers are paired over the same non-overlapping 2,048-token WikiText-2 windows with `d2l.paired_bootstrap`; timings are medians of seven interleaved repetitions after warm-up, with CUDA graphs for decode and the backend string printed for semi-structured kernels. Calibration is `lm-c11-calib-fineweb-128x2048` (seed 0 main rows, seed 1 draw check). **Part A, quality**, seed-0 draw (paired half-width about 0.05):

<a id="tab_lm_prune_quality" name="tab_lm_prune_quality"></a>

| sparsity (unstructured unless marked) | magnitude | Wanda | SparseGPT |
|---|---|---|---|
| 30 percent | 11.62 | 11.49 | 11.47 |
| 40 percent | 11.95 | 11.62 | 11.58 |
| 50 percent | 12.74 | 11.93 | 11.84 |
| 60 percent | 14.90 | 12.72 | 12.44 |
| 70 percent | 21.30 | 14.80 | 13.60 |
| 2:4, 50 percent nonzeros | 13.94 | 12.31 | 12.05 |

For 2:4 rows, Wanda and magnitude keep the two highest-scoring weights per group of four inputs; SparseGPT fixes two per group by OBS cost while the rest compensate. Masked entries are set to exactly zero after the sweep (a masked entry updated as a free coordinate later is zeroed again), asserted by the property test. The seed-1 draw moves each entry by at most 0.06 and keeps every ordering; 30 and 40 percent SparseGPT/Wanda differences (0.02, 0.04) are inside the interval and reported tied. The task suite follows perplexity: dense 0.612, Wanda 50 percent 0.585, SparseGPT 50 percent 0.588, SparseGPT 2:4 0.574, magnitude 50 percent 0.548.

**Part B, speed.** Layer `down_proj`, dense BF16 25.17 MB, 2:4 14.16 MB; bounds use host copy bandwidth 0.62 TB/s and dense rate 165 TFLOP/s:

<a id="tab_lm_prune_speed" name="tab_lm_prune_speed"></a>

| batch | dense (µs) | dense with zeros (µs) | 2:4 (µs) | dense bound (µs) | 2:4 bound (µs) |
|---|---|---|---|---|---|
| 1 | 46 | 46 | 52 | 40.6 (memory) | 22.8 (memory) |
| 16 | 49 | 49 | 38 | 41.0 (memory) | 23.2 (memory) |
| 256 | 68 | 69 | 41 | 47.4 (memory) | 29.6 (memory) |
| 2,048 | 360 | 362 | 198 | 312 (compute) | 156 (compute) |

Whole model, Qwen3-1.7B BF16 with body linears in 2:4 and embedding/head dense:

| model | prefill, n = 2,048 (tok/s) | decode, batch 1 (tok/s) | prefill / dense | decode / dense |
|---|---|---|---|---|
| dense | 9,800 | 148.0 | 1.00 | 1.00 |
| dense with 50 percent zeros | 9,780 | 148.1 | 1.00 | 1.00 |
| 2:4 body | 13,900 | 143.0 | 1.42 | 0.97 |

The backend on this Ada host is CUTLASS semi-structured; PyTorch documents capability 8.0+. Dense-with-zeros changes no time. 2:4 shows two regimes: at batch 2,048 sparse tensor cores nearly double the layer (1.8×) and whole-model prefill rises 1.42× (short of 2× because attention, norms, embedding and head stay dense); at batch 1 kernel overhead exceeds the byte saving, whole-model decode is 0.97× — "little or nothing at batch 1 on this stack", reported rather than the datasheet doubling. The layer crosses over between batches 1 and 16; the bounds cross at about 266 for dense and near 300 for 2:4, while overhead moves the measured crossing earlier.

**Part C, structure.** Width keeps 4,608 of 6,144 MLP neurons per block (264.2M parameters removed); depth drops the five lowest-influence blocks (251.6M removed); recovery is 300 steps of LoRA rank-64 distillation against the original BF16 model, learning rate from validation; width runs on the default path, both under `FULL=True`.

<a id="tab_lm_prune_struct" name="tab_lm_prune_struct"></a>

| model | parameters | BF16 bytes | ppl, no recovery | ppl, after recovery | decode, batch 1 (tok/s) | prefill, n = 2,048 (tok/s) |
|---|---|---|---|---|---|---|
| dense BF16, for reference | 1.720B | 3.44 GB | 11.42 | — | 148.0 | 9,800 |
| unstructured Wanda, 20 percent | 1.438B | 3.44 GB (zeros stored dense) | 11.45 | not given | — | — |
| width: 4,608 of 6,144 MLP neurons | 1.456B | 2.91 GB | 17.5 | 13.32 | 174 | 11,600 |
| depth: 5 of 28 blocks dropped | 1.469B | 2.94 GB | 17.4 | 13.28 | 172 | 11,500 |

Width and depth are tied within the half-width both before and after recovery (0.12 and 0.08). The unstructured reference at 20 percent sparsity (matched parameters) costs 0.03 over dense; the unrecovered structured model removing the same 0.26–0.28B costs 17.5. Recovery closes about 69 percent of the gap, still 1.9 above dense. Timings rise with bytes removed: 174/172 against 148 at 2.91/2.94 GB against 3.44 GB, each about 82 percent of the byte bound, the same efficiency as dense.

### The Chapter's Closing Table <a id="prune-chapter-table" name="prune-chapter-table"></a>

Every configuration of every section appends one row through `d2l.compression_row` to `data/compression_report.jsonl`, with model, method, format, effective bits, quality, bytes, measured speeds where a real kernel ran, and label — **native**, **real kernel, emulated format**, or **simulated (fake quantization)**. `tab_lm_comp_all` selects one row per configuration family; effective bits are per file, while **body bits** is the quantizer's rate on linears.

<a id="tab_lm_comp_all" name="tab_lm_comp_all"></a>

| checkpoint (model, method) | body format | body bits | file effective bits | WikiText-2 ppl | bytes | decode, batch 1 (tok/s) | prefill, n = 2,048 (tok/s) | label |
|---|---|---|---|---|---|---|---|---|
| Qwen3-1.7B, BF16 | BF16 | 16 | 16.0 | 11.42 | 3.44 GB | 148 | 9,800 | native |
| Qwen3-1.7B, INT8 weight-only | INT8 per-channel | 8 | 9.45 | 11.46 | 2.03 GB | 252 | 9,850 | real kernel, emulated format |
| Qwen3-1.7B, AWQ | INT4, group 128 | 4.25 | 6.38 | 12.79 | 1.37 GB | 360 | 10,100 | real kernel, emulated format |
| Qwen3-1.7B, GPTQ | INT4, group 128 | 4.25 | 6.38 | 12.55 | 1.37 GB | 360 | 10,100 | real kernel, emulated format |
| Qwen3-1.7B, rotation + GPTQ | INT4 weights, 4-bit activations | 4.25 | 6.38 | 14.3 | 1.37 GB | — | — | simulated |
| Qwen3-1.7B, rotation W4A8 | INT4 weights, 8-bit activations | 4.25 | 6.38 | 12.71 | 1.37 GB | — | — | simulated |
| Qwen3-1.7B, rotation W6A6 | INT6 weights, 6-bit activations | 6.25 | 8.01 | 12.31 | 1.72 GB | — | — | simulated |
| Qwen3-1.7B, MXFP4 | E2M1, scale per 32 | 4.25 | 6.38 | 12.96 | 1.37 GB | — | — | simulated |
| Qwen3-1.7B, NVFP4 | E2M1, scale per 16 | 4.5 | 6.58 | 12.62 | 1.42 GB | — | — | simulated |
| Qwen3-1.7B, MXFP8 | E4M3, scale per 32 | 8.25 | 9.65 | 11.48 | 2.08 GB | — | — | simulated |
| Qwen3-1.7B, SparseGPT 2:4 | 2:4 sparse BF16 | 9 | 10.27 | 12.05 | 2.21 GB | 143 | 13,900 | real kernel (2:4) |
| Qwen3-1.7B, width-pruned + distilled | dense BF16 | 16 | 16.0 | 13.32 | 2.91 GB | 174 | 11,600 | native |
| Qwen3-1.7B, depth-pruned + distilled | dense BF16 | 16 | 16.0 | 13.28 | 2.94 GB | 172 | 11,500 | native |
| Qwen3-0.6B, GPTQ | INT4, group 128 | 4.25 | 7.33 | 17.62 | 0.55 GB | — | — | simulated |
| Qwen3-0.6B, QAT full weights | INT4, group 128 | 4.25 | 7.33 | 17.36 | 0.55 GB | — | — | simulated |
| Qwen3-0.6B, QAT distillation | INT4, group 128 | 4.25 | 7.33 | 17.09 | 0.55 GB | — | — | simulated |

Three readings. **Against bytes**, for Qwen3-1.7B the frontier runs through GPTQ (1.37 GB, 12.55), NVFP4 (1.42 GB, 12.62) and W4A8 rotation (1.37 GB, 12.71), with MXFP4 above at 12.96; INT8/MXFP8 at 2.0 GB buy a tenth of a point; 2:4 at 2.2 GB is below them without being smaller — sparsity is not a compression format; structured rows at 2.9 GB and 13.3 are frontier only where no four-bit kernel exists. Qwen3-0.6B reaches 17.09 at 0.55 GB, the best quality per byte in the chapter. **Against decode speed**, dense and packed rows follow bytes within 80–85 percent of the bound (148 at 3.44 GB is 82 percent of 180; 360 at 1.37 GB 80 percent of 452; 174 at 2.91 GB 82 percent of 213); 2:4 is slower at batch 1 (143), its frontier point being prefill at 13,900. **Against the label**, only measured-kernel rows carry speed; rotation and block-format rows are simulated with dashes.

The decision table reads the closing table by the binding constraint:

<a id="tab_lm_comp_decide" name="tab_lm_comp_decide"></a>

| deployment target | recommended row | why |
|---|---|---|
| single-stream decode on Ada or A100 | GPTQ or AWQ, INT4 group 128 (360 tok/s at 1.37 GB) | memory-bound at batch 1; smallest bytes win; 2:4 and 4-bit-activation rows do not help |
| large-batch prefill or throughput | SparseGPT 2:4 when the sparse backend beats dense (13,900 tok/s), otherwise dense or INT8 weight-only | compute-bound; sparse tensor cores are the only doubling lever |
| a 2-4 GB slot with dense kernels only | width- or depth-pruned model with distillation (13.3 at 2.9 GB) | parameter loss with dense GEMMs; needs recovery training |
| best quality under about 1.5 GB | GPTQ W4A16 (12.55) or NVFP4 (12.62); W4A8 rotation (12.71) if activations are quantized | 4.25-bit weights are the knee of the quality-bytes curve for 1.7B |
| native four-bit arithmetic on Blackwell | rotation + GPTQ W4A4 (14.3) | the only W4A4 row with activations inside the grid; no speed claimed until a Blackwell run exists |

### Worked Cases <a id="prune-worked" name="prune-worked"></a>

**Compensation at two correlations.** For $H = \begin{pmatrix} 1 & \rho \\\\ \rho & 1 \end{pmatrix}$, $G = \frac{1}{1-\rho^2}\begin{pmatrix} 1 & -\rho \\\\ -\rho & 1 \end{pmatrix}$ and $H\_{11}[H^{-1}]\_{11} = 1/(1-\rho^2)$: 1 for $\rho = 0$, 1.333 for 0.5, 5.263 for 0.9. Zeroing coordinate 1 costs $w\_1^2$ without update and $w\_1^2(1-\rho^2)$ with compensation (1.0, 0.75 and 0.19 times $w\_1^2$), moving coordinate 2 by $+\rho w\_1$.

**The 2:4 layer arithmetic.** Dense BF16 `down_proj` is 25.17 MB; at 9 bits per weight the 2:4 form is 14.16 MB (ratio 0.5625). At 0.62 TB/s, memory bounds are 40.6 µs dense and 22.8 µs sparse; at 165 TFLOP/s, 51.5 GFLOP take 312 µs at batch 2,048 (156 µs sparse); measured 360 and 198 µs are 87 and 79 percent. Dense leaves the memory-bound regime at $B = \pi w/(2\beta mn) \approx 266$; sparse near 460 with activations (about 300 weight-only). With $\tau\_0 \approx 13$ µs, sparse is behind at batch 1 (52 against 46 µs) and ahead from batch 16 (38 against 49); a compute-bound estimate crosses near $B = 170$, but batch 16 shows the memory-bound smaller byte term sets the crossing once the kernel is warm.

**Structured counts, bits and recovery.** One MLP has 37.75M parameters; keeping 4,608 neurons keeps 28.31M and removes 264.2M over 28 blocks, leaving 1.456B and 2.91 GB. Depth removes $5 \times 50.33 = 251.6$<span></span>M, leaving 1.469B and 2.94 GB; the byte bound rises from 180 to 213 tokens per second, measured 174 is 82 percent as is dense. Effective bits: Qwen3-1.7B GPTQ = 1.409B at 4.25 bits (0.749 GB) + 0.311B at 16 bits (0.622 GB) = 1.371 GB, 6.38 bits/parameter; Qwen3-0.6B = 0.234 + 0.312 = 0.546 GB, 7.33 bits/parameter; 2:4 = 1.409B at 9 bits (1.585 GB) + 0.622 GB = 2.207 GB, 10.27 bits/parameter. Hence "body bits" versus "file effective bits": a "four-bit" file is 6.4- to 7.3-bit in whole-file terms. Width's gap is 6.08 points; distillation closes 4.18 (69 percent); depth closes 4.12 of 5.98 (also 69), the numerical tie.

### Production Settings and Libraries <a id="prune-defaults" name="prune-defaults"></a>

**PyTorch** exposes 2:4 through `torch.sparse.to_sparse_semi_structured` and `SparseSemiStructuredTensor`: conversion takes a conformant dense weight and returns values plus metadata; the multiply dispatches to CUTLASS or cuSPARSELt and requires capability 8.0+. The API does not choose the mask, and a nonconformant mask is refused. The notebook pins the release, prints the backend string, and try/except-gates sparse rows. **Wanda**'s reference supplies the scoring rule (cross-checked behind try/except); **SparseGPT**'s reference is the source of the true-sequential sweep and 2:4 variant, while the book's function reuses the chapter's Hessian machinery. **Minitron** (NVIDIA Labs) is the scale reference — width and depth pruning followed by full-weight distillation from the parent — named as the T2 extension. **NVIDIA Model Optimizer** and **llm-compressor** carry 2:4 and sparsity-plus-quantization workflows, read for defaults, not run at T1; **MIT 6.5940**'s lab is the teaching sequence.

Differences from the notebook's arms: vendor recipes prune every linear including attention, while Part B converts only MLP linears; reference calibrations use larger corpora; and reference structured recipes distil with full weights for many tokens, whereas 300-step LoRA recovery is the two-minute T1 budget.

### Related Methods and Contrasts <a id="prune-relations" name="prune-relations"></a>

**Quantization** (Sections 28.1–28.5) and **pruning** are the two lossy-compression axes: quantization reduces bits per weight, pruning removes weights and changes the pattern. They share reconstruction machinery (SparseGPT is GPTQ's sweep with a one-point grid; Wanda its diagonal without update; magnitude Wanda without the Hessian diagonal). They compose but speedups do not multiply: a stored 2:4 INT4 weight carries two 4-bit codes per group (8 bits), 4 index bits and scales — about 3 bits per weight — and needs a kernel decoding both; overheads add and bottlenecks differ. **Rotation** changes the basis; whether a rotated model prunes better is unmeasured. **Low-rank factorization** and **LoRA adapters** keep layer width; **distillation** is recovery, with soft targets mattering more for structured students that lost whole directions than for quantized students that kept them at lower precision. **QAT** moves existing weights; the mask fixes which exist; **KV-cache eviction** (Section 29.7) prunes tokens, not weights.

### Limits of the Evidence <a id="prune-limits" name="prune-limits"></a>

Evidence is one model (Qwen3-1.7B BF16), one host (Ada), and two structured cuts. Quality is WikiText-2 perplexity with the task suite as check, calibrated on one FineWeb-Edu array with two draws for Part A and one training run for Part C. Speed comes from one Ada host on `down_proj` and the whole model; an A100 runner would rerun on native sparse tensor cores, and the A100 doubling is cited, not reproduced. The slightly slower batch-1 2:4 decode is a measurement of this kernel and shape; "on this stack" marks results that may not transfer. Recoveries are one run of capacity-limited LoRA distillation; Minitron is a T2 extension; width and depth are one cut each; unstructured arms had no recovery; perplexity hides long-tail knowledge; no pruned model was combined with quantization here.

### Open Questions <a id="prune-open" name="prune-open"></a>

**Combining 2:4 with four-bit weights** (bytes, perplexity, speed under a stated byte budget, and why speedups do not multiply). **Width pruning with AWQ or GPTQ.** **Full-weight distillation for recovery** (Minitron-scale). **Sparse timing on A100 and Blackwell.** **Rotation before pruning.** **Pruning sparse mixture-of-experts models.** **Learned masks** trained jointly with weights and scales.

### A Checklist for a Pruning Run <a id="prune-checklist" name="prune-checklist"></a>

1. **Choose the pattern first** and state what it changes: unstructured (values only), 2:4 (semi-structured format and metadata), width/depth (smaller dense models).
2. **Prune per output row**: rows have their own scales and independent losses; compare scores only within a row.
3. **Collect calibration statistics** on tokens disjoint from evaluation (activation norms for Wanda, Hessians for SparseGPT); repeat the draw for claims.
4. **Run reconstruction checks**: masked weights exactly zero, SparseGPT per-row loss at most Wanda's on the same Hessian.
5. **For 2:4, check mask conformity**, convert with `d2l.to_semi_structured`, assert the sparse product matches dense masked output within BF16 rounding; metadata is 9 bits per BF16 weight, ratio 0.5625, not 0.5.
6. **Time layer and model** at batches 1, 16, 256, 2,048 with a dense-with-zeros control, CUDA graphs, backend string and host bounds; cite the A100 doubling only as a datasheet fact.
7. **For structured pruning**, state unit and importance (SwiGLU neuron importance; residual-cosine block influence), parameters removed, and a parameter-matched unstructured reference; report ties when the interval says so.
8. **Recover with a stated loss and budget** (forward KL plus 0.1 next-token, validation-chosen rate, LoRA or full-weight, merge before timing), comparing only against baselines with the same recovery.
9. **Report quality fairly**: paired intervals, task suite beside perplexity, both draws, one-run labels, a kernel label on every speed row; simulated rows carry no speed.
10. **Write the artifacts**: one `d2l.compression_row` per configuration, the speed CSV, `tab_lm_comp_all` and the frontier figure; state whether masks were kept.

### What the Section Establishes <a id="prune-closing" name="prune-closing"></a>

Removing a weight changes quality; speed changes only when the pattern lets storage and kernel skip. Unstructured zeros cost the same bytes and time; four granularities answer storage and arithmetic, only width and depth need no special kernel, and only 2:4 has a hardware unit.

Saliency approximates one cost: zeroing weight $j$ without update costs $w\_j^2 H\_{jj}$ (magnitude keeps $w\_j^2$, Wanda the diagonal); with optimal compensation it costs $w\_j^2/[H^{-1}]\_{jj}$, never more since $[H^{-1}]\_{jj} \ge 1/H\_{jj}$, saving $H\_{jj}[H^{-1}]\_{jj}$ when channels correlate — 5.26 at $\rho = 0.9$, 1.33 at 0.5. SparseGPT is the OBS sweep with a zero grid. Measured: Wanda far below magnitude at 50 percent (11.93 against 12.74), SparseGPT at or below Wanda at 50–70 percent and 2:4 (12.05 against 12.31), 2:4 above unstructured 50 percent (12.05 against 11.84).

2:4 stores two BF16 values and two 2-bit indices per four weights: 36 bits, 9 bits per weight, ratio 0.5625, bounding batch-1 decode at $16/9 = 1.78\times$ and compute-bound prefill at $2\times$. On Ada the 2:4 layer slows at batch 1 (52 against 46 µs), wins from batch 16, reaches 198 against 360 µs at batch 2,048; prefill rises 1.42×, batch-1 decode 0.97×. Structured pruning removes 264.2M (width) or 251.6M (depth) parameters, leaves dense 2.9 GB models decoding at 174/172 tokens per second (82 percent of bound), costs 17.5/17.4 perplexity without recovery against about 11.5 unrestricted, and recovers to 13.32/13.28 after LoRA rank-64 distillation, closing 69 percent with the two tied. `tab_lm_comp_all` lists every compressed checkpoint, and the decision table reads it by binding constraint.

### Notation for This Section <a id="prune-notation" name="prune-notation"></a>

| symbol | meaning |
|---|---|
| $W\_{ij}$, $w\_{ij}$ | weight connecting input channel $j$ to output row $i$, and its value |
| $H = X^\top X$, $G = H^{-1}$ | the layer's Hessian and its inverse, or damped inverse |
| $s\_{ij} = \lvert w\_{ij} \rvert \cdot \lVert x\_{j} \rVert\_{2}$ | Wanda score of weight $ij$ |
| $I\_{j}$ | importance of MLP neuron $j$, the squared column-norm-times-activation average |
| $\mathrm{BI}\_{l}$ | block influence of block $l$, one minus the mean residual cosine |
| $B$, $m$, $n$ | tokens in the batch, output dimension, input dimension |
| $w$, $\beta$, $\pi$ | dense BF16 weight bytes of a layer, host bandwidth, dense arithmetic rate |
| $\tau\_{0}$ | fixed overhead of the sparse 2:4 kernel |
| $r = 9/16 = 0.5625$ | realized byte ratio of a 2:4 BF16 weight tensor |

### Reading the Section's Claims <a id="prune-reading" name="prune-reading"></a>

**Identities** are derivations checked in Worked Cases; **implementation checks** are exact to float tolerance; **model claims** are paired-interval perplexities with draw/run qualifications and Ada-host timings with backend printed and dense-with-zeros control; the A100 doubling is cited, not reproduced, and simulated rows carry no speed; **literature directions** are stated where the measurement agrees.

### Summary <a id="summary-6" name="summary-6"></a>

- Removing a weight changes quality; speed changes only when the pattern lets storage and kernel skip it. Granularities: unstructured (nothing on dense kernels), 2:4 (sparse tensor cores), width/neuron (smaller dense matrices), depth (fewer blocks).
- Saliency approximates one cost: magnitude $w\_{ij}^2$; Wanda $w\_{ij}^2 H\_{jj}$ (per row, no update); SparseGPT's OBS sweep with a zero grid, costing $w\_j^2/[H^{-1}]\_{jj}$. Since $[H^{-1}]\_{jj} \ge 1/H\_{jj}$, compensation never costs more and saves $H\_{jj}[H^{-1}]\_{jj}$ — 5.26 at correlation 0.9, 1.33 at 0.5.
- 2:4 keeps two nonzeros per four inputs, storing two BF16 values and two 2-bit indices per group — 36 bits, 9 bits per weight, ratio 0.5625 — bounding batch-1 decode at $16/9 = 1.78\times$ and compute-bound prefill at $2\times$; it needs a conformant mask and a semi-structured kernel (capability 8.0+).
- Measured on Qwen3-1.7B: at 50 percent unstructured, magnitude 12.74, Wanda 11.93, SparseGPT 11.84; 2:4 above unstructured at equal sparsity (12.05, 12.31, 13.94); dense-with-zeros speed unchanged (148.1 against 148.0); 2:4 prefill 1.42×, layer at batch 2,048 360 to 198 µs, batch-1 decode 0.97× on Ada.
- Structured pruning keeps 4,608 of 6,144 MLP neurons (264.2M removed; 1.456B; 2.91 GB) or drops five of 28 blocks (251.6M; 1.469B; 2.94 GB); without recovery 17.5/17.4 against about 11.5 unstructured; 300 steps of LoRA rank-64 distillation give 13.32/13.28, tied, closing 69 percent of the gap; decode 174/172 tokens per second (82 percent of bound).
- `tab_lm_comp_all` lists every compressed checkpoint with body/file bits, quality, bytes, measured speed and label; the decision table reads it by binding constraint — bytes for batch-1 decode (GPTQ/AWQ INT4), sparse rate for prefill (2:4 when the backend wins), dense kernels (structured + distillation), native arithmetic before W4A4. Speedups of combined formats do not multiply; metadata, scales and kernel overheads add.

### Exercises <a id="exercises-6" name="exercises-6"></a>

1. **(check) Dense with zeros against the sparse format.** A 2:4-pruned weight stored dense has 3.44 GB and decode 148 tokens per second; converted it has 2.21 GB, decode 143, prefill 13,900. Compute byte ratio and decode/prefill bounds; why is each speedup below its bound?
1. **(check) Why Wanda compares within a row.** Show a global threshold on $\lvert w\_{ij}\rvert$ removes a different fraction of each row, relate the opening cell's 318.4 to it, and say why per-row comparison is what the shared Hessian licenses.
1. **(derive) The inequality and a ranking reversal.** Prove $[H^{-1}]\_{jj} \ge 1/H\_{jj}$ with equality iff $e\_j$ is an eigenvector. For $H = \mathrm{diag}(1)\oplus\begin{pmatrix}1&0.9\\\\0.9&1\end{pmatrix}$ and $w=(0.8,1.0,1.0)$, compute uncompensated and compensated costs of zeroing each coordinate; show Wanda's first choice differs from the compensated one.
1. **(derive) The 2:4 crossover.** From $t\_{\text{dense}}$ and $t\_{2:4}$, derive where each kernel leaves the memory-bound regime (about 266 dense, 460 for 2:4 with activations for $2048\times6144$ at 0.62 TB/s and 165 TFLOP/s), the condition on $\tau\_0$ to win compute-bound, and the compute-bound crossing (about 170 for $\tau\_0 = 13$ µs); compare with the measured crossing between batches 1 and 16.
1. **(measure) Wanda by layer type and crossover batch.** Prune at 50 percent separately for `q/k/v`, `o`, `gate/up` and `down`; predict the most sensitive site from Section 28.2 and report per-type perplexities. Sweep batch 1 to 64 for dense and 2:4 `down_proj`, find the first winning batch, and print the backend.
1. **(open) A combined format under a byte budget.** Combine 2:4 pruning with 4-bit GPTQ (or width pruning with AWQ) for Qwen3-1.7B: report packed bytes, paired-interval quality, measured decode/prefill, and why multiplying speedups is wrong.
1. **(derive) Neuron importance as squared-output cost.** With MLP output $\sum\_j h\_j W\_{2,:,j}$, show removing neuron $j$ adds $\lVert W\_{2,:,j}\rVert\_2^2 \mathbb{E}[h\_j^2]$ when contributions are uncorrelated; compare with column-norm ranking and say where they disagree.

