# Serving Systems — Part 1 of 3

Part 1 of 3 of [Serving Systems](14_serving.md).

## Workloads and Service Objectives <a id="sec_lm_serving_workloads" name="sec_lm_serving_workloads"></a>

The reader sends two requests to the decoder of
[A Fast Decoder on One GPU](13_inference-01-a-fast-decoder-on-one-gpu.md#sec_lm_fast_decoder)
and the second waits; with ten clients the waiting dominates the GPU time. The
opening cell replays 200 requests against the same vLLM server three ways —
sequential, closed loop with 32 clients, open loop at the trace's arrival rate
— and gets three different numbers: a single-stream latency and token rate, a
high throughput with queue-inflated latency, and a tail the closed loop hid
because it slowed its own arrivals during stalls. A serving system is judged by
how many requests per second it serves within a latency contract and by the
curve as offered load rises. This section asks which number a service should
promise and where the knee comes from; the rest of the chapter asks how to keep
the knee away.

### What a Request Experiences <a id="serve-request" name="serve-request"></a>

A request arrives, waits, runs prefill, receives its first token, then decodes
one token per step. Time to first token (TTFT) covers arrival through prefill;
time per output token (TPOT), or inter-token latency, covers decode steps;
end-to-end latency is queueing plus prefill plus all decode steps; throughput
is completed requests per second. Client-observed timestamps include network
and client overhead, server-measured ones do not, and the difference is
reported. The definitions are those of
[Model Serving](08_appendix-tools-for-deep-learning.md#sec_model_serving).

| metric | starts | ends | what it includes |
|---|---|---|---|
| queueing time | intended send time | request admitted to a step | client and network delay, waiting for a slot and for cache room |
| time to first token | intended send time | first streamed token | queueing, prompt transfer, prefill, the first sampling step |
| time per output token | first token | next token, averaged over outputs | one decode step per token, plus any stall between them |
| end-to-end latency | intended send time | last token | queueing, prefill and every decode step |
| throughput | first request sent | last token of the run | completed requests per second, and tokens per second |
| goodput | intended send time | last token | the rate of requests that met both objectives |

A service objective is a pair of limits on TTFT and TPOT, and **goodput** is the
rate at which requests meet both; the headline objective requires at least 90%
of requests to do so. Percentiles carry intervals over seeds and trace windows,
never bare means, and every latency is measured from the intended send time so
a stalled server cannot look fast by never seeing the requests it fell behind
on. The two limits separate the phases: a long prompt shows up in TTFT, a long
output in TPOT; a single end-to-end limit lets a server trade one for the other,
and throughput alone says nothing about either. The notebook separates
client-observed from server-measured latency on every row and reports the curve
at half, one and twice the objective scale because the knee moves with it.

### Workloads and Arrival Processes <a id="serve-workloads" name="serve-workloads"></a>

Arrivals are modelled as Poisson processes, whose count variance equals its
mean, or as Gamma renewal processes, whose interarrival coefficient of
variation $c\_a = 1/\sqrt{k}$ sets burstiness ($k = 1$ is Poisson); a rescaled
trace keeps its own burstiness. The **index of dispersion** (variance over
mean of counts in a window) is one for Poisson, above one for bursty traffic;
the Azure trace's ten-second counts are overdispersed beside Poisson at the
same rate. Long-range correlation over minutes is outside the Gamma model and
is named under limits.

Prompt and output lengths come from real traces and decide which mechanism
matters: the notebook's ratio is mean prompt tokens over mean output tokens.
The Azure 2023 conversation trace, clipped to prompts of at most 2,048 tokens
and outputs of at most 128, is prefill-heavy (mean prompt several hundred
tokens against a mean output of a few dozen), so queueing and TTFT dominate.
Code traffic has longer prompts and shorter outputs still; agent traffic
re-sends a growing context, making repeated prefixes matter; chat with long
outputs is decode-heavy, where batching and cache capacity dominate.

Open-loop clients send each request at its intended time regardless of earlier
completions, so a slow server creates queueing delay; closed-loop clients with
$N$ clients send the next request only after the previous completes, so a slow
server reduces its own arrival rate and hides overload. Coordinated omission is
the resulting lie: a naive closed loop sends nothing during a stall and its
percentiles never see the requests that would have waited.

### A Load Generator <a id="serve-client" name="serve-client"></a>

The book's generator is an open-loop asynchronous client. Requests are
scheduled at intended send times, streamed token by token with client
timestamps, and reported by `d2l.latency_report`. A null server returning
immediately bounds the client-plus-network floor, reported beside every sweep
row; when that floor is a noticeable fraction of the objective the notebook
pins client and server to different cores, rather than subtracting a constant
from a tail. A closed-loop comparison uses Little's law in the form

$$N = X(R + Z)$$

for $N$ clients, throughput $X$, response time $R$ and think time $Z$. The
stream interval is one token, `ignore_eos` and a minimum length force outputs to
match the trace, warm-up requests are discarded and counted, and prefix caching
stays off while synthetic prompts would otherwise repeat. `d2l.ServeRequest`
carries the prompt id, prompt and output lengths and intended send time;
`d2l.load_trace` reads or synthesizes a trace, `d2l.replay` walks requests in
send-time order, and `d2l.serve_http` issues asynchronous requests. In-flight
requests at steady load equal $\lambda$ times latency, so the connection limit
must exceed that product or the client becomes the bottleneck. The generator is
cross-checked against `vllm bench serve`; the two agree within seed intervals.

### Queueing Models and the Knee <a id="serve-queue" name="serve-queue"></a>

Little's law, $L = \lambda W$, is exact and assumption-free: the mean number in
the system equals arrival rate times mean time in system. It holds for any
distributions and discipline and is the first check on every measurement. For a
single server with arrival rate $\lambda$, mean service time
$\mathbb{E}[S]$ and utilization $\rho = \lambda \mathbb{E}[S] \lt 1$, the
Pollaczek-Khinchine formula gives the mean wait from residual life,

$$W\_q = \frac{\lambda \mathbb{E}[S^2]}{2(1 - \rho)}.$$

With exponential service of mean one second and $\rho = 0.8$, the wait is
$0.8/(2 \cdot 0.2) = 4$ seconds; deterministic service halves it to 2 seconds
because $\mathbb{E}[S^2]$ falls from 2 to 1. The wait diverges as
$1/(1 - \rho)$: the knee is where the queue's utilization approaches one, not
where the GPU is busy. The formula follows from residual life (next derivation)
and Little's law. Kingman's approximation extends the shape to non-Poisson
arrivals: for a $G/G/1$ queue with arrival and service coefficients of
variation $c\_a$ and $c\_s$,

$$W\_q \approx \frac{\rho}{1 - \rho}\\,\frac{c\_a^2 + c\_s^2}{2}\\,\mathbb{E}[S],$$

which reduces to Pollaczek-Khinchine when $c\_a = 1$; a Gamma stream of shape
$k$ has $c\_a^2 = 1/k$.

A static batch of $B$ requests waits to form, serves together, and completes at
a barrier: service time is the maximum of $B$ lengths, about
$H\_B \mathbb{E}[S]$ for exponential lengths, maximum throughput is
$B/\mathbb{E}[S\_B]$, and the average request pays formation wait
$(B - 1)/(2\lambda)$ even at low load. Static batching therefore has worse
median TTFT at low load and saturates earlier than an iteration-level engine by
about $\mathbb{E}[\max\_B n]/\mathbb{E}[n]$. At low offered load latency is
flat at the service time; as $\rho$ rises the wait grows, first gently then
sharply; past capacity throughput is flat while the queue and latency grow with
the run's length. That change of regime is the knee; batch limits and token
budgets move it by adding a second resource to exhaust.

### Energy and Cost per Token <a id="serve-energy" name="serve-energy"></a>

GPU power is sampled every 100 ms during a load sweep when the card is alone,
and energy per output token is power divided by token rate. It falls with load
until the knee, because idle and leakage power is amortized over more tokens,
and rises little after. Cost per million tokens combines this energy with the
hardware chapter's prices ([Cost per Token](06_hardware.md#subsec_lm_hw_cost),
[Cloud Computing](08_appendix-tools-for-deep-learning.md#sec_cloud_instances));
host, CPU, memory and network power are excluded and the table says so. A
co-tenant process changes draw and token rate at once, so a sample is kept only
when `nvidia-smi` shows the card alone; otherwise the committed artifact row is
used and labelled. The step graph is captured once, so capture cost belongs to
warm-up and replay cost to every steady-state step; a server that reports
throughput without discarding capture charges the first request for the run.

### What the Notebook Measures <a id="serve-notebook" name="serve-notebook"></a>

The notebook asks at what load the 99th-percentile TTFT crosses the objective
for static batching and vLLM, and whether the knee sits where the model puts
it. The model is Qwen3-0.6B; the trace is the Azure 2023 conversation trace
clipped to prompts of at most 2,048 tokens and outputs of at most 128. It
compares `d2l.StaticBatchServer(batch_size=8)` over `FastGenerator` behind
`d2l.serve_http` with vLLM, prefix caching off and memory capped below 14 GiB;
`StaticBatchServer`'s per-step timestamping overhead is measured and stated.
Workload cells print length histograms and dispersion indices; closed-loop and
`queue_sim` cells check $N = X(R + Z)$ and show coordinated omission; queueing
cells overlay simulated waits on $W\_q$ for exponential, deterministic and
lognormal service and the birth-death model on a simulation.

The sweep finds saturation with a closed-loop probe, then offers open-loop loads
from 0.2 to 1.3 times vLLM's saturation for 30 seconds plus a drain, with three
seeds from three trace windows. Objectives scale from idle measurements of the
system under test: `slo_ttft = max(0.25 s, 5 × idle)` and `slo_tpot = 3 × idle`,
also at half and double. The claims that survive are five: both systems have a
flat region and a knee near predicted capacity (static at
$B/\mathbb{E}[S\_B]$, vLLM at measured maximum); static has worse median TTFT
at low load and saturates earlier by about
$\mathbb{E}[\max\_B n]/\mathbb{E}[n]$; past the knee throughput stays high
while goodput collapses; joules per output token fall until the knee and rise
little after; and paired differences are stated only when the interval excludes
zero and exceeds seed spread.

### The Three Numbers and the Contract <a id="serve-contract" name="serve-contract"></a>

The three replays hold different things fixed. The sequential replay fixes
concurrency at one and measures single-stream service time and token rate; the
closed-loop replay fixes 32 clients with zero think time and measures achievable
throughput with $X = N/(R + Z)$, so a slow server cuts its own arrival rate;
the open-loop replay fixes the trace's arrivals, so a slow server becomes
queueing delay and the upper loads sit past saturation.

| replay | held fixed | reports | hides |
|---|---|---|---|
| sequential | concurrency one | single-stream service time and token rate | any batching or queueing |
| closed loop, 32 clients | 32 clients with zero think time | achievable throughput and per-client latency under it | stalls and overload, because arrivals pause during them |
| open loop at the trace rate | arrival times and lengths | queueing delay and tail at a stated offered load | little; needs enough in-flight connections and a client below the latency measured |

A service contract is a promise on the open-loop curve: the pair of TTFT and
TPOT limits, goodput inside both, the headline 90% criterion, and objectives
scaled from idle measurements so a slower host is not judged against a bound it
cannot meet. The pair distinguishes a request that missed TTFT by queueing from
one that missed TPOT because decode steps were slowed by a long prefill chunk.
A release note quoting one number must say which replay produced it: a
closed-loop throughput is one the server chose by slowing clients, and its
open-loop tail can be an order of magnitude higher.

### The Traces and Their Length Distributions <a id="serve-traces" name="serve-traces"></a>

The notebook uses five trace families, each for a different shape.

| trace | what it supplies | clipping | shape |
|---|---|---|---|
| Azure 2023 conversation | prompts and output lengths, arrival times | prompts at most 2,048 tokens, outputs at most 128 | prefill-heavy conversation; mean prompt several hundred tokens against a mean output of a few dozen |
| Azure 2024 conversation | same fields, a newer period | same clipping | conversation with a longer prompt tail |
| BurstGPT | chat prompts and outputs, arrival times | prompts at most 2,048 tokens, outputs at most 128 | bursty arrivals at a similar length mix |
| Mooncake conversation, tool-and-agent, synthetic | prompts, outputs and block hash ids | window as in the excerpt | long prompts and short outputs; agent contexts repeat |
| ShareGPT | token lengths only | prompts at most 2,048 tokens, outputs at most 128 | decode-heavy chat lengths |

The workload cell prints mean and variance of prompt and output lengths,
their ratio, and arrival dispersion for each clipped trace. The ratio decides
which mechanism matters: prefill-heavy traces want chunked prefill or
disaggregation; decode-heavy traces want continuous batching and cache
capacity. Variances enter the queueing approximations through $c\_s$ and the
static-batch formula through $\mathbb{E}[\max\_B n]$, so heavy-tailed outputs
worsen formation wait. The 128-token output cap keeps the opening cell short
and comparable; a trace generating to completion would have a longer decode
tail and a different knee. Traces are read with a fixed seed, window and Qwen3
tokenizer, all recorded in the artifact; licensing is checked before an
excerpt is committed.

### Open Loop against Closed Loop <a id="serve-loops" name="serve-loops"></a>

In a closed loop with $N$ clients and think time $Z$, Little's law gives
$N = X(R + Z)$, or $R = N/X - Z$; with $Z = 0$, $R = N/X$. Raising $N$ raises
throughput only until capacity, after which extra clients add waiting. That
makes a closed-loop probe right for finding saturation and wrong for measuring
a tail: the loop never offers more than the server can serve.

An open-loop client sends at intended times regardless of earlier fates; the
arrival rate is the operator's choice, in-flight requests equal $\lambda$ times
latency, and above capacity the queue grows at the arrival-service difference,
so a 30-second run at overload ends with a tail that depends on the run's
length. Loads therefore bracket saturation — 0.2 to 1.3 times vLLM's saturation
— and overload points are read as statements about the run. Coordinated
omission is a client that hides the queue: a two-second stall pauses a closed
loop's arrivals for two seconds, so requests that would have waited never
enter the percentiles; an open loop queues them and records their tail.

A worked demonstration: 64 closed-loop clients, zero think time, 2,000 output
tokens per second on 200-token outputs give $X = 10$ requests per second and
$R = 64/10 = 6.4$ seconds; halving clients leaves $X$ and gives $R = 3.2$ s. An
open-loop client at 12 requests per second to the same 10-request-per-second
server queues 2 per second, so after 30 seconds 60 wait, 6 seconds of mean wait.
The main sweep uses a closed-loop probe for saturation and open-loop loads for
the contract curve, reporting percentiles per load.

### Deriving the Residual Life <a id="serve-pk-detail" name="serve-pk-detail"></a>

The residual life is the expected time from a random arrival to the next
completion, given a busy server. An arrival is more likely to land in a long
service, so the size-biased interval has mean $\mathbb{E}[S^2]/\mathbb{E}[S]$
and the arrival lands at its midpoint on average:

$$\mathbb{E}[R\_e] = \frac{\mathbb{E}[S^2]}{2\\,\mathbb{E}[S]}.$$

The renewal-reward proof integrates $S^2/2$ over one service interval and
divides by $\mathbb{E}[S]$; it is exact for any service distribution.
Exponential service of mean $m$ has $\mathbb{E}[S^2] = 2m^2$ and
$R\_e = m$; deterministic service has $\mathbb{E}[S^2] = m^2$ and
$R\_e = m/2$. With Little's law, the number waiting has mean $\rho/(1 - \rho)$,
so $W\_q = \rho R\_e/(1 - \rho) = \lambda \mathbb{E}[S^2]/(2(1 - \rho))$: at
$\rho = 0.8$, exponential service gives 4 seconds and deterministic 2. Kingman's
formula replaces $R\_e$ by $(c\_a^2 + c\_s^2)\mathbb{E}[S]/2$; it agrees with the
exact formula for exponential arrivals and service and gives the $M/D/1$ leading
order for deterministic service.

### The Flat Region and the Batch Limit <a id="serve-flat" name="serve-flat"></a>

Let $n$ be active requests, $\lambda$ the arrival rate, and $t(n)$ the mean time
a request spends on the engine when $n$ share it. With death rate
$\mu\_n = n/t(n)$, the birth-death chain has stationary distribution

$$\pi\_n \propto \prod\_{j=1}^{n} \frac{\lambda}{\mu\_j}.$$

If $t(n) = t\_0$ is constant — the weight-read term dominating, which is what
the flat region means — then $\mu\_n = n/t\_0$ and the distribution is Poisson
with mean $\lambda t\_0$: mean latency is flat at $t\_0$ below saturation and
the mean batch rises with load. The hardware chapter's
[The Decode Step](06_hardware.md#subsec_lm_hw_decode_step) writes

$$t(n) = \max\left(\frac{W + n L k\_{\text{KV}}}{\beta},\\; \frac{2 N n}{\pi}\right) + t\_{\text{ovh}}(n),$$

so once the cache and arithmetic terms grow, the death rate per request falls
and throughput bends toward the denominator's limit. The scheduler also caps
the batch at $B\_{\max}$ active sequences, giving a reflecting boundary; the
load at which the limit binds 1% of the time is the $\lambda$ for which the
uncapped chain has $P(n \ge B\_{\max}) = 0.01$. In the flat region the chain is
Poisson with mean $m = \lambda t\_0$; solving the tail gives $m = 20.3$ for
$B\_{\max} = 32$ and $m = 46.9$ for $B\_{\max} = 64$ (the normal approximation
$B\_{\max} - 2.326\sqrt{B\_{\max}}$ underestimates slightly because of right
skew). Since $\lambda = m/t\_0$, doubling the limit moves the one-percent load
by about 2.3, so the batch limit is a capacity knob as well as a memory knob.
The notebook checks the model against a discrete-event simulation over batch
limits 8, 32 and 128; the live curves bend at the predicted load, with the
residual attributed to the step's composition dependence.

### Worked Cases: The Three Replays, the Residual Life and the Batch Limit <a id="serve-worked" name="serve-worked"></a>

**The closed loop and the queue.** With 64 clients, zero think time and 2,000
output tokens per second on 200-token outputs, $X = 10$ requests per second and
$R = 64/10 = 6.4$ seconds, about 32 ms per output token. Halving clients gives
$R = 3.2$ seconds at the same $X = 10$. An open-loop client at 12 requests per
second against the 10-request-per-second server queues 2 per second; after 30
seconds 60 wait, 6 seconds of mean wait, and the tail grows with the run.

**Residual life and the two means.** Exponential service of mean one second has
$\mathbb{E}[S^2] = 2$, so $\mathbb{E}[R\_e] = 1$ and at $\rho = 0.8$
$W\_q = 0.8 \cdot 1/0.2 = 4$ seconds. Deterministic service has
$\mathbb{E}[S^2] = 1$, $\mathbb{E}[R\_e] = 0.5$ and $W\_q = 2$ seconds. Kingman
with $c\_a^2 = 1$, $c\_s = 0$ gives 2 seconds, matching the $M/D/1$ wait. A Gamma
shape-2 stream ($c\_a^2 = 0.5$) with deterministic service gives 1 second; a
burstier $c\_a = 2$ stream gives 8 seconds. Wait grows with arrival variability
at fixed rate and utilization.

**A static batch of eight.** Eight exponential services of mean one second have
batch service time $H\_8 = 2.718$ seconds and maximum throughput
$8/2.718 = 2.94$ requests per second. Under Poisson arrivals the average
formation wait is $(B - 1)/(2\lambda) = 3.5/\lambda$ — 3.5 s at $\lambda = 1$,
35 s at $\lambda = 0.1$ — and saturation is earlier by $H\_8 = 2.718$.
Iteration-level scheduling removes both the formation wait and the barrier.

**The batch limit at one percent.** A batch limit of 32 has Poisson mean
$m = 20.3$ at $P(n \ge 32) = 0.01$; with mean residency $t\_0 = 128$ ms that is
$\lambda \approx 159$ requests per second. A limit of 64 gives $m = 46.9$ and
$\lambda \approx 366$ per second, a factor of about 2.3 for doubling the limit
because the tail's width grows only as the square root of the mean.

### The Evaluation Protocol and Artifacts <a id="serve-protocol" name="serve-protocol"></a>

The host, GPU, driver, pinned vLLM release, launch flags (prefix caching off,
memory capped below 14 GiB), core pinning, trace window, seed and objective
scale are printed at the top and recorded in the artifact. The client's
null-server floor is measured and reported beside every row. A closed-loop
probe with increasing clients finds saturation; the open-loop sweep offers 0.2
to 1.3 times vLLM's saturation for 30 seconds plus a drain, with three seeds
from three trace windows and objectives `slo_ttft = max(0.25 s, 5 × idle)` and
`slo_tpot = 3 × idle` at three scales. Warm-up, graph capture and autotuning
are discarded and counted. A request never admitted before the drain cap is a
failed request at its intended send time, not dropped. Artifacts are the sweep
rows (`lm-serving-curves-t1`), trace histograms and dispersion indices, the
saturation curve, queueing checks and energy samples with the co-tenant flag.

### Related Methods and Contrasts <a id="serve-relations" name="serve-relations"></a>

The queueing tools are classical: Harchol-Balter gives Little's law,
Pollaczek-Khinchine, the residual-life proof and open against closed systems.
Serving departs in its service distribution — a decode step's time depends on
batch composition, so service times are not i.i.d. draws and state $n$ is a
simplification. The hardware chapter's
[The Throughput-Interactivity Frontier](06_hardware.md#subsec_lm_hw_frontier)
is the same trade before a queue and objective, and
[The Decode Step](06_hardware.md#subsec_lm_hw_decode_step) gives the step
formula used above. The traces are Azure's, BurstGPT, Mooncake and ShareGPT;
`vllm bench serve` is the reference client; the appendix's
[Model Serving](08_appendix-tools-for-deep-learning.md#sec_model_serving) holds
the client contract. Later sections remove formation wait and chunk stalls
(continuous batching), raise capacity (paging, prefix caching), choose whom to
serve past the knee (overload scheduling), and move the knee across tiers and
GPUs (stores, layouts, disaggregation).

### Limits of the Evidence <a id="serve-limits" name="serve-limits"></a>

One model (Qwen3-0.6B), one host (an RTX 4090), one pinned vLLM release and
clipped traces: absolute knees and goodput do not transfer, while curve shape
and queueing identities do. Clipping to 2,048/128 makes traces shorter and
more prefill-heavy than the originals. Poisson and Gamma arrivals omit
long-range dependence. The queueing checks validate implementations on
assumed service distributions, not the assumption that a real engine's service
time is independent of its batch; the live residual is attributed to
composition dependence. The static baseline's timestamping overhead is measured
and stated. Energy counts the GPU draw only, a lower bound on energy per token.

### Open Questions <a id="serve-open" name="serve-open"></a>

Burstier-than-Gamma arrivals with long-range correlation; what a contract
should contain beyond a TTFT/TPOT pair and at which percentiles; queueing
models whose state includes chunk mix and context lengths rather than $n$
alone; host-side power and utilization in cost per token; and a router's view
of the contract, where the knee of one replica is not the knee of a fleet
([Scheduling under Overload](14_serving-02-scheduling-under-overload.md#sec_lm_overload_scheduling),
[KV-Cache Offload, Stores and Prefix-Aware Routing](14_serving-02-scheduling-under-overload.md#sec_lm_kv_stores)).

### A Checklist for a Service Objective <a id="serve-checklist" name="serve-checklist"></a>

1. **Write the contract first**: TTFT and TPOT limits, percentile, goodput
   definition and objective scale.
2. **Measure the client floor** with a null server, report it beside every row,
   pin to separate cores when needed, and never subtract a constant from a tail.
3. **Drive the sweep open loop** with per-token timestamps, enough in-flight
   connections for $\lambda W$, and a drain; use a closed loop only to probe
   saturation.
4. **Force the workload to the trace**: `ignore_eos`, minimum length,
   one-token stream interval, prefix caching off while prompts repeat, warm-up
   discarded.
5. **State the trace shape**: length means and variances, prefill-to-decode
   ratio, clipping, seed, window and dispersion index.
6. **Run queueing checks first**: Little's law on totals, simulated wait
   against $W\_q$, and birth-death against a discrete-event simulation.
7. **Find saturation the right way**: closed-loop probe, then open-loop loads
   bracketing it, reading overload points as runs of stated length.
8. **Report distributions with intervals**: percentiles over seeds and windows,
   goodput, and paired differences only where intervals exclude zero.
9. **Sample power only on an idle card**, otherwise use the committed row and
   say so.
10. **Record artifacts and versions** so figures and table rows trace to the
    same entry.

### What the Section Establishes <a id="serve-closing" name="serve-closing"></a>

A request has two clocks, the promise is a pair of limits whose goodput counts
requests meeting both from the intended send time, and only the open-loop curve
states the contract. The knee comes from the queue: Little's law,
$W\_q = \lambda \mathbb{E}[S^2]/(2(1 - \rho))$, static batching's formation
wait and earlier saturation, and the birth-death explanation of the flat
region and batch-limit load. The sweep compares static batching with vLLM on
the clipped Azure trace, finds the predicted knee, sees goodput collapse past
it, and measures energy per token falling until the knee. Keeping the knee away
is the rest of the chapter.

### Notation for This Section <a id="serve-notation" name="serve-notation"></a>

| symbol | meaning |
|---|---|
| $\lambda$ | arrival rate (requests per second) |
| $\mathbb{E}[S]$, $\mathbb{E}[S^2]$ | mean service time and second moment |
| $\rho$ | utilization, $\lambda \mathbb{E}[S]$ |
| $W\_q$, $W$ | mean wait in queue; mean time in system |
| $L$ | mean number of requests in the system |
| $R\_e$ | residual life, $\mathbb{E}[S^2]/(2 \mathbb{E}[S])$ |
| $N$, $X$, $R$, $Z$ | clients, throughput, response time, think time; $N = X(R + Z)$ |
| $c\_a$, $c\_s$ | coefficients of variation of arrivals and service |
| $B$, $H\_B$ | static batch size; $B$-th harmonic number |
| $t(n)$, $B\_{\max}$ | mean service time at $n$ active requests; batch limit |
| TTFT, TPOT | time to first token; time per output token |
| goodput | requests per second meeting both objective limits |

### Reading the Section's Claims <a id="serve-reading" name="serve-reading"></a>

Four kinds of statements: **identities** (Little's law, residual life,
Pollaczek-Khinchine, Kingman, $H\_B$ and formation wait, birth-death flat
region), checked by worked cases; **implementation checks** (null-server floor,
`queue_sim` stall, simulated waits against $W\_q$, birth-death against
simulation, closed-loop law), exact where possible; **model claims** (three
replays, flat region and knee, static's worse median TTFT and early
saturation, goodput collapse, energy falling until the knee) measured on
Qwen3-0.6B with intervals; and **directions from the literature** (open loops
expose overload, coordinated omission, pair-of-limits contract, formation
wait), with magnitudes the notebook's and host's.

### Summary <a id="summary" name="summary"></a>

- Requests have TTFT, TPOT, end-to-end latency and throughput phases; service
  objectives are a pair of limits whose goodput counts requests meeting both.
- Workloads are Poisson or Gamma arrivals and trace length distributions; the
  prefill-to-decode ratio decides which mechanism matters, and open loops
  expose overload a closed loop hides.
- The load generator replays at intended send times with per-token timestamps,
  bounds its own cost with a null server, and is checked against the engine's
  benchmark tool.
- Little's law is $L = \lambda W$; $W\_q = \lambda \mathbb{E}[S^2]/(2(1 - \rho))$
  gives 4 seconds at $\rho = 0.8$ for exponential service and 2 for
  deterministic; Kingman replaces the residual-life term by
  $(c\_a^2 + c\_s^2)\mathbb{E}[S]/2$.
- Static batching pays formation wait $(B - 1)/(2\lambda)$ and saturates at
  $B/\mathbb{E}[S\_B]$; the birth-death model explains the flat region and the
  batch limit's 1% load at Poisson mean 20.3 for a limit of 32 (46.9 for 64).
- Energy per output token falls until the knee and rises little after; cost
  combines it with the hardware chapter's prices.
- The sweep compares static batching and vLLM open loop with intervals and
  goodput against load; one number from one replay is not a contract.

### Exercises <a id="exercises" name="exercises"></a>

1. **(check) Two mechanisms, one release note.** A release doubles throughput
   and doubles tail latency at the same load. Give two mechanisms and the
   measurement that separates them.
1. **(check) Closed against open loop.** With 64 clients, zero think time,
   2,000 output tokens per second and 200-token outputs, compute mean latency;
   repeat at 32 clients; say what an open-loop client at 12 requests per second
   sees.
1. **(derive) Residual life.** Derive
   $\mathbb{E}[S^2]/(2\mathbb{E}[S])$ by renewal reward and show why
   deterministic service halves the exponential wait.
1. **(derive) The flat region.** Derive the flat region of the birth-death
   model and the load at which the batch limit binds 1% of the time.
1. **(measure) Bursty arrivals.** Run Gamma arrivals with $c\_a$ from 0.5 to 4,
   predict the tail ordering from Kingman, and compare with measured
   percentiles.
1. **(measure) Stall the server.** Stall two seconds mid-run and compare the
   open-loop tail with a naive closed loop's.
1. **(open) Batch limit and token budget.** Search both for best goodput at a
   fixed objective on code and conversation traces; say whether the setting
   transfers.
1. **(check) The batch limit at one percent.** Compute the mean active
   requests and load at 1% for limits 32 and 64 at 128 ms residency; explain
   the factor of about 2.3.

## Continuous Batching and Chunked Prefill <a id="sec_lm_continuous_batching" name="sec_lm_continuous_batching"></a>

The opening cell runs a static batch of eight on mixed-length requests: slot
utilization sits near two fifths because more than half the slot-steps hold
nothing while the batch waits for its longest member. Inserting a 1,500-token
prompt mid-run creates a gap of about 11 ms in the other seven requests'
token streams against a 1.6 ms decode step, because the whole batch stopped
while the prompt was prefilled. Can slots be filled as they free, and can a
long prompt be taken without stalling the batch? The first two are answered by
iteration-level scheduling and chunked prefill under a token budget; the third
leads to the CPU work between two GPU steps.

### Iteration-Level Scheduling <a id="cb-iteration" name="cb-iteration"></a>

A static batch admits $B$ requests, decodes all until every row finishes, and
only then forms the next batch. It pays formation wait and a completion
barrier: a slot finishing after ten tokens idles until an eighty-token row
retires. With output lengths $n\_1, \dots, n\_B$ over $\max\_i n\_i$ steps,
useful token-steps are $\sum\_i n\_i$ against $B \max\_i n\_i$ paid, so

$$U\_{\text{static}} = \frac{\sum\_i n\_i}{B \max\_i n\_i},$$

averaging $\mathbb{E}[n]/\mathbb{E}[\max\_B n] = 1/H\_B$ for exponential
lengths: 0.62 at $B = 2$, 0.37 at $B = 8$, falling like $1/\ln B$. Four
requests of 10, 20, 40 and 80 tokens use 150 of 320 slot-steps, 46.9%
utilization and 53.1% idle slot-steps that still read weights and bandwidth.

Iteration-level scheduling makes the **step** the unit. An **iteration** is one
engine step: a forward pass over active rows plus sampling and bookkeeping.
Between steps the scheduler retires finished requests and admits waiting ones
into freed slots. A slot holds one request's state, cache slice and position
counter and is reused the step it frees. Continuous batching is therefore a
utilization property of the workload, not a larger batch; equal-length outputs
gain nothing, while outputs of 10 to 80 tokens recover 53%.

In the model, every operator before attention acts per token independently, so
all $T$ tokens of a step form one flat matrix $[T, d]$ for embeddings, norms,
projections, rotary, feed-forward and output head. Only the cache write and
attention care which sequence a token belongs to. This is the **ragged
forward**: one call through the weights for flattened tokens, then
per-sequence attention grouped by sequence. Orca called it **selective
batching**; it lets decode rows and prefill chunks share a step without padding
one to the other's length.

### The Ragged Forward <a id="cb-ragged" name="cb-ragged"></a>

`d2l.StepBatch` describes a step: flat token ids of length $T$, absolute
positions, slot ids, sequence ids for attention, and segment boundaries marking
decode rows (one token at `kv_len`) and prefill chunks (positions `n_computed`
through `n_computed + c - 1`). The scheduler builds one `StepBatch` per
iteration; `d2l.RaggedLM.forward(step)` returns one logit row per token, and
cache writes place token $t$ in column `positions[t]` of slot `slot_ids[t]`.
A decode row sees every key the slot holds (`key_idx <= q_pos` with
$q\_\text{pos} = \text{kv\\_len}$); a chunk of $c$ tokens after $n\_\text{computed}$
cached tokens has query $t$ at $n\_\text{computed} + t$ and sees the cached
prefix plus its own chunk columns up to that position. One rule,
`key_idx <= q_pos` with slots checked, covers both.

Attention is two calls per layer: decode rows have one query each over a
`kv_len` cache; chunks have $c$ queries over the cached prefix plus the chunk.
Attention reads no weights (the projections already ran once over the flat
tokens), so splitting attention does not reread weights. A padded single call
was kept as a comparison arm and multiplies cache reads and query rows by the
longest shape. Exactness is the online-softmax identity of
[Section 10.5](02_attention-02-positional-information.md#eq_online-softmax):
a chunk's attention over cached prefix plus its own columns equals the
corresponding rows of full causal attention. The notebook checks this in
float32 with TF32 off at chunk sizes 1, 7, 64 and 512 and on a mixed step of
two decode rows and one chunk against the full-sequence forward at every
position (`atol = rtol = 1e-4`); BF16 differences and top-1 agreement are
reported without a threshold.

`d2l.KVManager` is the cache contract, and `d2l.SlotKV` its first
implementation: 32 slots of 2,560 tokens each, exposing `kv_len`, `pos`, cache
reads, appends at token positions, and slot reset/free. Paged memory and
prefix caching replace the storage without changing the ragged forward's
interface.

### The Scheduler's Step <a id="cb-scheduler" name="cb-scheduler"></a>

The engine keeps **running** requests (slot, position, unfinished prefill or
decode row) and a **waiting** queue. `d2l.ContinuousScheduler.step()` runs four
moves:

1. **Decodes first.** Finished-prefill running requests contribute one decode
   token each if a slot and the budget allow; the budget counts them first.
2. **Continue running prefills.** An unfinished prefill receives the next chunk
   up to remaining budget; a chunk that does not fit is deferred whole.
3. **Admit while budget and cache room remain.** Head-of-queue requests enter
   free slots while running stays within `max_num_seqs`, the budget has at
   least one token, and the cache has room for the admission. An admitted
   prompt is prefilled up to the remaining budget, else chunked later.
4. **Otherwise defer.** Exhausted budget, slots or cache leave the rest queued.
   A step with unused budget and a non-empty queue is a bug.

Invariants are asserted every step: scheduled tokens are decode rows plus
chunk tokens and do not exceed the budget; decode rows are at most
`max_num_seqs`; no slot appears twice and every scheduled token belongs to a
running request; no token passes its length limit; every request is waiting,
running or finished; a finished-prefill request contributes one decode token,
an unfinished one a chunk, never both. The engine enforces
`max_num_seqs < token_budget`; otherwise decode rows consume the whole budget
and prefill starves. The bound follows: a prompt of $n$ tokens finishes within
$\lceil n/(B\_{\text{tok}} - S\_{\max}) \rceil$ steps.

Three policies share the loop, differing only in admission and chunk size. The
**static** policy admits only when $B = 8$ are waiting, prefills whole, and
decodes to completion. **Prefill-first** admits as soon as a slot is free and
prefills up to 2,048 tokens in one step. **Chunked** admits similarly with
chunks of at most the remaining budget (64, 256, 1,024 in the sweep). All
share collections, batch builder and assertions. Two hooks become tests:
`add(req, prefilled=True)` skips prefill and schedules the first decode at the
request's `pos` (used by disaggregation and the overload simulator), and
sampling randomness is tied to `(request, position)` with a per-request
generator so preemption and recompute change timing but not outputs.

### The Token Budget and the Free Chunk <a id="cb-budget" name="cb-budget"></a>

The token budget caps total tokens in a step — decode rows plus prefill chunks
— and matches vLLM's `--max-num-batched-tokens` and SGLang's chunked-prefill
budget. A decode step with $n\_\text{dec}$ rows is memory-bound:

$$t\_\text{dec} \approx \frac{W + n\_\text{dec} L k\_{\text{KV}}}{\beta} + t\_{\text{ovh}},$$

while its arithmetic is $2 N n\_\text{dec}$ operations against a ridge point
$P/\beta \approx 165$ operations per byte for BF16 on the chapter's RTX 4090.
Adding $c$ prefill tokens adds $2 N c$ operations and almost no extra weight
reads. The step stays as long as a decode-only step while

$$\frac{2 N (n\_\text{dec} + c)}{P} \le \frac{W + n\_\text{dec} L k\_{\text{KV}}}{\beta}.$$

With $W = 2N$ bytes for BF16 weights and the cache term set aside,
$n\_\text{dec} + c \le P/\beta$, so

$$c \le c\_\text{free} = \frac{P}{\beta} - n\_\text{dec}.$$

On the RTX 4090 (165 TFLOP/s, 1 TB/s), $P/\beta = 165$ tokens and
$n\_\text{dec} = 16$ absorbs $c\_\text{free} \approx 149 \approx 150$ prefill
tokens for free. With the cache term, the bound is
$(P/\beta)(W + n\_\text{dec} L k\_{\text{KV}})/(2N) - n\_\text{dec}$, and the
context term dominates above about 650 tokens for 16 rows. Past the free chunk
the step grows at $2N/P$ per token — about 0.007 ms per token for Qwen3-0.6B.
A budget holding a stall-free inter-token limit $T\_\text{slo}$ satisfies

$$c \le \frac{P}{2 N}\left(T\_\text{slo} - t\_{\text{ovh}}\right) - n\_\text{dec},$$

which chooses a budget from the objective. The sweep uses fixed budgets 64,
256 and 1,024 around the free chunk's order of magnitude.

Unchunked, a prompt of $n$ tokens prefills in one step of
$t\_p(n) \approx 2 N n / P$, stalling every decode row. At arrival rate
$\lambda$, the stall fraction is $\lambda t\_p(n)$; the notch's 1% threshold
is reached at $\lambda = 0.01/t\_p(n)$. For 1,500 tokens,
$t\_p \approx 10.8$ ms and the threshold is about 0.93 prompts per second.
Chunking at $c \le c\_\text{free}$ replaces the stall with a chunk the decode
step already had room for, moving tail inter-token latency toward the step's
own time.

### Between Two GPU Steps <a id="cb-between" name="cb-between"></a>

Between forward passes the engine samples, detokenizes, computes
structured-output grammar masks, retires and admits requests, builds the next
`StepBatch`, and writes cache. On Qwen3-0.6B a ragged decode step is a couple
of milliseconds on GPU; a Python loop with a host read, detokenization,
scheduling and a grammar mask can take as long or longer, leaving the GPU
idle. The notebook profiles the GPU-busy fraction and five largest kernels;
the gap from one is this CPU work.

A grammar (JSON schema, regex, tool-call envelope) defines an automaton whose
state advances with each emitted token; a mask marks allowed next tokens
([Structured Outputs and Constrained Decoding](11_agents.md#sec_lm_structured_outputs)).
Mask construction and transfer are on the critical path; engines overlap them
by computing next-step masks on a second thread once the sampled token is
known. **Asynchronous scheduling** in vLLM V1 similarly prepares the next
step's batch while the GPU runs the current one, so Python scheduling is not
serialized with replay.

Deterministic mode applies
[Deterministic and Batch-Invariant Inference](13_inference-01-a-fast-decoder-on-one-gpu.md#sec_lm_deterministic_inference)'s
`d2l.det_mode` to the ragged step: under varying decode rows, chunk sizes and
co-batched neighbors, logits at every generated position must equal the
engine's own batch-one run bitwise across policies, or the first differing
operation is named and the fallback recorded. Tokens per second in both modes
are reported. The ragged step is not CUDA-graph captured because shapes change
each iteration; pure-decode graphs remain the graph relative for a fixed batch.

### What the Notebook Measures <a id="cb-notebook" name="cb-notebook"></a>

The notebook asks what continuous batching and chunked prefill do to
throughput, tail TTFT and tail inter-token latency, and whether a fitted step
model predicts it. The model is Qwen3-0.6B; the engine is `d2l.RaggedLM` over
32 slots of 2,560 tokens, `max_num_seqs = 32`, on the clipped Azure
conversation trace. The opening cell prints static slot utilization against
$\sum\_i n\_i/(B \max\_i n\_i)$ and $1/H\_B$, and the largest inter-token gap
after inserting the long prompt.

Correctness runs before timing: `RaggedLM` logits against the full-sequence
forward at chunk sizes 1, 7, 64, 512 and a mixed step, float32 with TF32 off
at `atol = rtol = 1e-4`; BF16 gap reported; chunk cache positions starting at
`n_computed` checked (starting at zero fails loudly). The step-time sweep
measures $n\_\text{dec}$ in $\lbrace 1, 8, 32 \rbrace$ by chunk size 0 to 1,024
and fits

$$t\_\text{step}(n\_\text{dec}, c) = t\_{\text{ovh}} + \max\left(\frac{W + n\_\text{dec} L k\_{\text{KV}}}{\beta\_\text{eff}},\\; \frac{2 N (n\_\text{dec} + c)}{P\_\text{eff}}\right)$$
<a id="eq_lm_cb_step_time" name="eq_lm_cb_step_time"></a>

by non-negative least squares on about 280 steps with 20% held out; `P_eff`,
`β_eff`, `t_ovh`, median and 90th-percentile relative error and the
padded-attention arm are recorded. The fitted constants belong to `RaggedLM`,
whose cache read includes a `view` and row copy per layer. A golden-schedule
test runs a 60-request trace through the live executor with a virtual clock
and through `d2l.SimExecutor`; batch compositions, admit/retire decisions and
token counts must match. The main sweep compares static ($B = 8$),
prefill-first (2,048) and chunked (64, 256, 1,024): simulator loads from 0.2 to
1.4 times each policy's saturation with five seeds, three live loads with three
seeds, and vLLM at matching budgets. Rows report tail TTFT, tail inter-token
latency, tokens per second and goodput with intervals; one profiled window per
policy gives GPU-busy fraction and largest kernels. The deterministic-mode cell
compares bitwise logits across policies, chunk sizes and neighbors.

The surviving claims are six: above the stall rate, prefill-first has higher
tail inter-token latency than chunked near $c\_\text{free}$ by about a typical
prompt's stall time; chunked's tail TTFT is within seed spread of
prefill-first except for the longest prompts; step time is flat up to
$c\_\text{free}$ and grows beyond; static saturates earlier by about
$\mathbb{E}[\max\_B n]/\mathbb{E}[n]$; the from-scratch engine trails vLLM
mostly through GPU idle time between kernels; and simulator error is reported
per load with points outside a 15%-widened seed band flagged. A chunked speedup
is never quoted without both tail latencies.

### Deriving the Free Chunk and the Stall Rate <a id="cb-derivation" name="cb-derivation"></a>

A decode step of $n\_\text{dec}$ rows has memory time
$(W + n\_\text{dec} L k\_{\text{KV}})/\beta$ and arithmetic $2 N n\_\text{dec}$.
Adding $c$ prefill tokens adds $2 N c$ operations and few bytes, because the
weights are already read. The step time is unchanged when the combined compute
term does not exceed the decode-only memory term:

$$\frac{2 N (n\_\text{dec} + c)}{P} \le \frac{W + n\_\text{dec} L k\_{\text{KV}}}{\beta}
\quad\Longrightarrow\quad
c \le c\_\text{free} = \frac{P}{\beta}\\,\frac{W + n\_\text{dec} L k\_{\text{KV}}}{2 N} - n\_\text{dec}.$$

For Qwen3-0.6B in BF16, $W = 2N$, so the weight-only bound is
$c\_\text{free} \le P/\beta - n\_\text{dec}$; with $P = 165$ TFLOP/s,
$\beta = 1$ TB/s and $n\_\text{dec} = 16$, that is $165 - 16 = 149$. With the
cache term at a 1,024-token context, $n\_\text{dec} L k\_{\text{KV}} = 16 \times 1{,}024 \times 114{,}688 \approx 1.88$ GB against 1.19 GB of weights, giving
$(W + \cdot)/(2N) \approx 2.58$ bytes per operation and
$c\_\text{free} \approx 165 \times 2.58 - 16 \approx 410$ tokens. The cache
term dominates when $n\_\text{dec} L k\_{\text{KV}} \gt W$: above
$L \approx 648$ for 16 rows and about 324 for 32. Attention adds $O(cL)$
operations; the fitted $P\_\text{eff}$ is below peak, so the notebook reports
the fitted knee beside the hardware bound.

Without chunking, a prompt of $n$ tokens takes $t\_p(n) \approx 2 N n / P$ plus
attention over itself, pausing every running decode row. With prompts at rate
$\lambda$ served one at a time, the prefill (and stall) fraction is
$\lambda t\_p$, so the tail inter-token latency gains $t\_p$ with probability
about $\lambda t\_p$ per step and exceeds 1% when $\lambda \gt 0.01/t\_p$. For
1,500 tokens, $t\_p \approx 2 \times 0.596 \times 10^9 \times 1{,}500/(165 \times 10^{12}) = 10.8$ ms and the threshold is $0.01/0.0108 \approx 0.93$ prompts per
second. Chunking replaces $t\_p(n)$ with the per-step pause $t\_p(c)$, nearly
zero at or below $c\_\text{free}$.

### The Ragged Mask and Rotary Positions <a id="cb-mask" name="cb-mask"></a>

The mask is built from absolute query and key positions. A decode row in slot
$s$ at $p = \text{kv\\_len}$ sees cached columns $0, \dots, p - 1$ and its own
key at $p$: $j \le p$. A chunk of $c$ tokens starting at $n\_\text{computed}$
has query $t$ at $q\_\text{pos} = n\_\text{computed} + t$ and sees cached
columns $0, \dots, n\_\text{computed} - 1$ plus chunk columns through
$n\_\text{computed} + t$: the single rule `j <= q_pos` with slot matching.

A square causal mask (`is_causal=True`) is wrong for a chunk appended to a
cache: it builds a mask within the same tile, hiding the cache from early
chunk queries, and aligns the causal corner top-left so query $t$ sees
$0, \dots, t$ instead of $0, \dots, n\_\text{computed} + t$. The correct mask
is the **bottom-right-aligned causal mask**
(`torch.nn.attention.bias.causal_lower_right` or the hand-built rule). The
exactness cell catches a top-left mask at chunk sizes 7 and 64.

Rotary positions are absolute: a chunk's first token has position
`n_computed`, not zero, and decode rows have position `kv_len`; cache writes
use the same positions. A zero-based chunk rotates to wrong angles and yields
plausible but wrong logits. Padding rows are slots beyond `n_active` with
`pos = 0`; pointing padding at slot 0 corrupts a live request when the batch
is not full, so tests include padding beside live rows and verify live cache
columns are unchanged.

### Reading the Opening Cell <a id="cb-opening" name="cb-opening"></a>

The opening cell prints two numbers. The slot utilization is the average of
$\sum\_i n\_i/(B \max\_i n\_i)$ over static batches; on the clipped Azure
conversation trace it sits below the $1/H\_B = 0.37$ exponential benchmark
because outputs are capped at 128 and many are short. The gap after the long
prompt is $t\_p(1{,}500) \approx 11$ ms in a stream stepping every 1.5 ms;
as a tail it is one outlier, as a rate it is the stall fraction $\lambda t\_p$.
The two mechanisms are filling slots as they free and chunking the prompt; at a
budget near $c\_\text{free}$, the gap shrinks toward the step time and
utilization rises toward one.

### Worked Cases: A 1,500-Token Prompt under Two Budgets <a id="cb-worked" name="cb-worked"></a>

**Two budgets for one prompt.** With 40 decoding requests and a 1,500-token
prompt, a budget of 512 leaves $512 - 40 = 472$ chunk tokens, so the prompt
needs $\lceil 1{,}500/472 \rceil = 4$ steps. At an average context of 512, the
memory term is $(1.19\\,\text{GB} + 40 \times 512 \times 114{,}688\\,\text{bytes})/1\\,\text{TB/s} \approx 3.54$ ms per step, and the chunk compute is
$2N(40 + 472)/P \approx 3.7$ ms — at the $c\_\text{free}$ knee. Four steps give
a TTFT lower bound of about 14 ms. A budget of 64 leaves 24 chunk tokens, so
the prompt needs $\lceil 1{,}500/24 \rceil = 63$ steps at the memory-bound
3.54 ms each (24 tokens add 0.17 ms compute), giving about 223 ms TTFT. Budget
512 buys the prompt's first token in about 14 ms but stretches decode steps to
the knee; budget 64 keeps decode steps memory-bound but makes the prompt wait
63 steps. Both bounds ignore queueing and post-prefill slack.

**The four-row static batch.** Four requests of 10, 20, 40 and 80 output tokens
run for $\max\_i n\_i = 80$ steps: 150 useful of 320 slot-steps, utilization
0.469, 53.1% idle. With $B = 4$ and exponential ideal, $H\_4 = 2.083$ and
$1/H\_4 = 0.48$; for $B = 8$, $1/H\_8 = 0.368$. Iteration-level scheduling
refills each slot the step its request retires, so useful token-steps per
slot-step approach one without enlarging the batch.

**The stall fraction at one prompt per second.** A 1,500-token unchunked
prefill takes $t\_p \approx 10.8$ ms at peak; at one prompt per second the
fraction is $\lambda t\_p = 0.0108$, just above 1%, and every decode row gains
about 10.8 ms on those steps. The threshold is about 0.93 prompts per second;
at two per second the fraction is 2.2%. Chunking at $c = 150$ splits the prompt
into ten chunks absorbed by memory-bound decode steps, moving the 10.8 ms
pause out of decode rows' tail and into the prompt's own TTFT (ten steps,
about 15–18 ms). Both tail latencies must be quoted together.

### The Evaluation Protocol and Artifacts <a id="cb-protocol" name="cb-protocol"></a>

Host, GPU, driver, library versions, Qwen3-0.6B, the 32-slot store of 2,560
tokens, `max_num_seqs = 32`, trace window, seeds and budgets are recorded.
Exactness cells run before timing in float32 with TF32 off, and a failure stops
the notebook. The step-time sweep holds out 20% of about 280 measured steps for
the NNLS fit error; the two-call arm runs interleaved. The golden-schedule
test (live virtual-clock executor against `SimExecutor`) must match per step
before the sweep is read. Live loads are three per policy with three seeds;
simulator loads have five seeds; live points outside a 15%-widened band are
flagged. The profiled window reports GPU-busy fraction and five largest
kernels. Deterministic mode compares bitwise against batch-one across policies,
chunk sizes and neighbors and records tokens per second in both modes.
Artifacts include `lm-serving-step-model-r1`, the 30.2 rows of
`lm-serving-curves-t1`, profiler summary, golden-schedule log and
deterministic-mode comparison.

### Related Methods and Contrasts <a id="cb-relations" name="cb-relations"></a>

The mechanisms are the serving side of the cached forward and batching of the
transformer chapters; the single-token step, decode kernel and batch-invariance
contract are
[A Fast Decoder on One GPU](13_inference-01-a-fast-decoder-on-one-gpu.md#sec_lm_fast_decoder)'s.
**Orca** introduced iteration-level scheduling and selective batching;
**SARATHI** introduced chunked prefill; **Sarathi-Serve** the stall-free
budget. Production loops to read are the vLLM V1 and SGLang schedulers, with
nano-vllm as a short relative; **Vidur** is the simulator relative, whose
lesson — fitted simulators predict ranking and trends better than absolute
timings — motivates per-load error reporting. Paged memory replaces the static
slab, prefix caching skips matched chunks, overload scheduling adds shedding
and preemption, disaggregation uses `add(req, prefilled=True)`, speculative
decoding adds multi-token rows, and structured-output masks are the other CPU
work. The hardware chapter supplies the step-time formula and ridge.

### Limits of the Evidence <a id="cb-limits" name="cb-limits"></a>

One model (Qwen3-0.6B, 28 layers, eight KV heads), one host (measured 1 TB/s,
165 TFLOP/s), one trace and one engine. Larger models move $c\_\text{free}$ and
the stall threshold; fitted `P_eff` and `β_eff` belong to `RaggedLM`, whose
cache read includes a `view` plus row copy, and say nothing about vLLM's
kernels. The clipped conversation trace is prefill-heavy; decode-heavy traces
shift the balance. The slot store is static; paged blocks and prefix hits
change cache room and admission. The simulator is calibrated on three live
loads per policy, and its bands are only as good as the fitted model and
golden-schedule test. The ragged step is not graph-captured, so it includes
host launch cost. Deterministic-mode cost and structured-output masks are not
measured live in every arm; budgets 64, 256 and 1,024 are three points, not an
optimum search.

### Open Questions <a id="cb-open" name="cb-open"></a>

How much of the gap to vLLM a graph strategy for ragged steps — padded
buckets, per-shape captures, or pure-decode graphs — would close without
padding away the advantage; how to choose per-step budgets or per-request
chunk shares when objectives and decode counts differ each step;
composition-aware step models including context lengths, chunk attention and
multiple chunks; whether speculative rows ride in the free chunk or as chunks;
and overlapping the remaining CPU work (sampling ahead, detokenization, batch
building) in the book's engine.

### A Checklist for a Continuous-Batching Engine <a id="cb-checklist" name="cb-checklist"></a>

1. **Make the step batch explicit**: flat tokens, absolute positions, slot
   ids, sequence ids and segment boundaries; non-attention operators once on
   flattened tokens, attention split by sequence.
2. **Get mask and rotary positions right first**: bottom-right-aligned causal
   mask, chunk's first rotary position `n_computed`, exactness at chunk sizes
   1, 7, 64, 512 and a mixed step.
3. **Assert scheduler invariants every step** — budget not exceeded, decode
   rows at most `max_num_seqs`, no duplicate or padding slot, one state per
   request — and enforce `max_num_seqs < token_budget`.
4. **Schedule decodes first, then running prefills, admissions, defer**; keep
   policies in one loop differing only in admission and chunk size; empty budget
   with a non-empty queue is a bug.
5. **Choose the budget from the free chunk** $c\_\text{free}$ and stall rate
   $\lambda t\_p$; quote TTFT and inter-token latency together.
6. **Keep padding harmless**: padding rows are slots beyond `n_active` with
   `pos = 0`; never point them at a live slot and test beside live rows.
7. **Tie randomness to `(request, position)`** so preemption changes timing
   but not outputs.
8. **Check the schedule before the GPU**: golden-schedule equality between
   virtual-clock live executor and simulator; flag points outside a 15%-widened
   band.
9. **Find the CPU critical path**: profile GPU-busy fraction and top kernels;
   mask ahead and schedule asynchronously; no graph on changing ragged shapes.
10. **Test deterministic mode on the ragged step** bitwise across policies,
    chunk sizes and neighbors; name the first differing operation on failure.

### What the Section Establishes <a id="cb-closing" name="cb-closing"></a>

A static batch wastes slot-steps: $U\_\text{static} = \sum\_i n\_i/(B \max\_i n\_i)$,
averaging $1/H\_B$ and 46.9% for the four-row example. Iteration-level
scheduling makes the step the unit, retires and admits between steps, runs
non-attention operators once on flattened tokens and splits attention per
sequence, using the bottom-right-aligned rule `key_idx <= q_pos` and absolute
rotary positions. The scheduler's four moves assert invariants and enforce
`max_num_seqs < token_budget`. Prefill chunks ride memory-bound decode steps
while $c \le c\_\text{free} = P/\beta - n\_\text{dec}$ (about 150 tokens on the
RTX 4090 with 16 rows, more with the cache term), and chunking removes the
stall fraction $\lambda t\_p$ that exceeds 1% at $\lambda = 0.01/t\_p$ (about
0.93 prompts per second for 1,500 tokens). `ServeStepModel` fits
[eq_lm_cb_step_time](#eq_lm_cb_step_time), the golden-schedule test ties
simulator to executor, and the sweep compares policies and vLLM in tail TTFT,
tail inter-token latency, throughput and goodput, attributing the gap to GPU
idle time between kernels. Between steps, sampling, detokenization, masks and
scheduling form the CPU critical path; deterministic mode makes the ragged step
batch-invariant at measured cost.

### Notation for This Section <a id="cb-notation" name="cb-notation"></a>

| symbol | meaning |
|---|---|
| $n\_\text{dec}$ | decode rows in a step |
| $c$ | prefill tokens (chunk size) in a step |
| $c\_\text{free}$ | free chunk absorbed by a decode step, $P/\beta - n\_\text{dec}$ (weight-only bound) |
| $T$, $t\_\text{step}$ | tokens in a ragged step; step time, [eq_lm_cb_step_time](#eq_lm_cb_step_time) |
| $W$, $N$ | weight bytes; active parameters in the arithmetic |
| $L$, $k\_{\text{KV}}$ | context length; cache bytes per token |
| $\beta$, $P$, $\beta\_\text{eff}$, $P\_\text{eff}$ | memory bandwidth and arithmetic rate; fitted effective values |
| $t\_\text{ovh}$ | per-step host and launch overhead |
| $B\_{\text{tok}}$, $S\_{\max}$ | token budget per step; `max_num_seqs` |
| $n\_\text{computed}$ | tokens already cached for a prompt when a chunk starts |
| $q\_\text{pos}$ | absolute position of a query token |
| $t\_p(n)$, $\lambda$ | prefill time of $n$ tokens; prompt arrival rate |
| $U\_\text{static}$, $H\_B$ | slot utilization of a static batch; $B$-th harmonic number |

### Reading the Section's Claims <a id="cb-reading" name="cb-reading"></a>

**Identities and derivations** — slot utilization and $1/H\_B$, the mask rule
`key_idx <= q_pos` and rotary position `n_computed`, $c\_\text{free}$ with its
cache correction, stall fraction $\lambda t\_p$ and its 1% threshold, and the
step-time model — are checked in worked cases. **Implementation checks** —
logits against the full forward at chunk sizes 1, 7, 64, 512 and mixed steps at
`atol = rtol = 1e-4`, BF16 gap, cache positions, padding test, scheduler
invariants and golden-schedule equality — fail loudly. **Model claims** — flat
step time to $c\_\text{free}$, prefill-first's higher tail inter-token latency
above the stall rate, chunked's TTFT within seed spread except longest
prompts, static's earlier saturation, the from-scratch engine trailing vLLM
through idle time, simulator error with 15% flag, deterministic-mode cost — are
measured on Qwen3-0.6B. **Directions from the literature** — Orca, SARATHI,
Sarathi-Serve, Vidur, vLLM V1 async scheduling, XGrammar mask overlap — are
stated where measurement agrees.

### Summary <a id="summary-2" name="summary-2"></a>

- Static slot utilization is $\sum\_i n\_i/(B \max\_i n\_i)$, averaging 0.37
  at $B = 8$; four rows of 10, 20, 40 and 80 leave 53.1% idle. Continuous
  batching recovers those steps by retiring and admitting between steps, not
  by enlarging the batch.
- The ragged forward runs non-attention operators once on flattened tokens
  with positions, slot ids and sequence ids; attention is two calls per layer
  with mask `key_idx <= q_pos` (bottom-right-aligned). A chunk's output equals
  full causal attention; its first rotary position is `n_computed`; padding
  never points at a live slot.
- The scheduler's four moves assert invariants and enforce
  `max_num_seqs < token_budget`. Static, prefill-first and chunked share one
  loop; `add(req, prefilled=True)` is the hand-off hook.
- $c\_\text{free} = P/\beta - n\_\text{dec}$ (about 150 tokens at
  $n\_\text{dec} = 16$, more with the cache term); past it step time grows at
  about 0.007 ms per token. Unchunked prompts stall decode rows for
  $t\_p(n) \approx 2Nn/P$ with fraction $\lambda t\_p(n)$, crossing 1% at about
  0.93 prompts per second for 1,500 tokens.
- `ServeStepModel` fits the step time on held-out steps; fitted constants
  belong to `RaggedLM`.
- Between steps, sampling, detokenization, grammar masks and scheduling form
  the CPU critical path; async scheduling and mask-ahead overlap it.
  Deterministic mode makes the ragged step batch-invariant at measured cost.
- The sweep compares static, prefill-first, chunked budgets and vLLM; the
  from-scratch engine trails vLLM mainly through GPU idle time between
  kernels. A chunked speedup is never quoted without both tail latencies.

### Exercises <a id="exercises-2" name="exercises-2"></a>

1. **(check) Two budgets for a long prompt.** With budget 512 and 40 decoding
   requests, compute the steps and TTFT lower bound for a 1,500-token prompt;
   repeat at 64 and state the effect on decode-row tail latency.
1. **(check) Why `is_causal=True` is wrong.** Explain the misalignment for a
   chunk appended to a cache and write the correct bottom-right-aligned mask:
   which keys may query $t$ see?
1. **(derive) The free chunk with the cache term.** Derive $c\_\text{free}$
   with cache-read and attention terms at $n\_\text{dec} = 16$, $L = 1{,}024$;
   state where the cache term dominates.
1. **(derive) Progress under the budget.** Show every prompt finishes prefill
   within $\lceil n/(\text{token\\_budget} - \text{max\\_num\\_seqs}) \rceil$ steps
   and no decode starves; say what breaks when `max_num_seqs` equals the budget.
1. **(measure) The budget sweep at 0.9 saturation.** Predict the inter-token
   knee from fitted $c\_\text{free}$, then compare with the curve.
1. **(measure) Graphs on the pure-decode steps.** Capture pure decode through
   `decode_step`, predict and measure how much of the vLLM gap closes.
1. **(open) Structured output ahead of the step.** Build a structured-output
   arm with grammar masks on the critical path and one step ahead on a second
   thread; report tail inter-token latency at three loads.
1. **(check) Static utilization.** For 10, 20, 40 and 80 output tokens compute
   utilization and idle fraction; compare with $1/H\_4$ and say which policy
   moves utilization toward one.

## Paged KV Memory <a id="sec_lm_paged_kv" name="sec_lm_paged_kv"></a>

With a fixed 8 GiB pool, the slot store reserves 2,560 tokens per slot, so
114,688 bytes per token holds 29 slots. The opening cell prints 29 slots, the
mean live length, the fraction of reserved cache holding tokens, and
throughput; the fraction is about a fifth because the mean live length is near
500 tokens, and the batch is capped by slots rather than tokens. How can a
sequence reserve only what it holds? Replace slots and fixed slabs with
fixed-size blocks located through a per-sequence table. What two sequences
starting the same way should share is left to
[Prefix Caching and Shared-Prefix Workloads](#sec_lm_prefix_caching); this
section builds the allocation sharing stands on.

### Three Kinds of Waste <a id="paged-waste" name="paged-waste"></a>

A slot's contiguous slab of $L\_\text{max}$ tokens wastes three ways.
**Internal waste** is the unused tail inside a reservation: $L\_\text{max} - \ell$
tokens for a request of length $\ell$. **External waste** is free space that
cannot be used because a new request needs a contiguous reservation and the
gaps are too small or scattered. **Duplication waste** is the same tokens
stored more than once — two requests with the same system prompt keep two
copies — removed by sharing blocks.

`d2l.fragmentation_sim` compares reservation, an exact-length **oracle** placed
in the largest gap, and **paging** on the clipped Azure trace. Reservation and
oracle differ only in internal waste, and the oracle still fragments: a
51-token request arriving to two 30-token gaps must wait. Paging removes
internal waste (at most $B - 1$ tail tokens, not $L\_\text{max}$) and external
waste (every free block serves any request), leaving duplication for the prefix
cache.

| allocation | internal waste per request | external waste | duplication |
|---|---|---|---|
| slot store (reservation, $L\_\text{max}$) | $L\_\text{max} - \ell$ | none while a free slot exists | yes: repeated prompts stored twice |
| exact-length slabs with an oracle | none | yes: free gaps too small or scattered | yes |
| paged blocks of $B$ | at most $B - 1$ (mean $(B - 1)/2$ for uniform residue) | none: every free block is usable | yes; removed by sharing in 30.4 |

Paging does not shrink the cache; it removes waste around it. Bytes per token
are unchanged, and shrinking those is another axis: KV-cache quantization
reduces bits per entry, latent attention changes cache shape, and grouped-query
attention shrinks stored values before paging. Paging lets the pool hold the
tokens requests actually hold; on the notebook's trace that turns 29 slots into
about five times as many concurrent sequences at 8 GiB.

### Blocks and Block Tables <a id="paged-tables" name="paged-tables"></a>

A **block** is a run of $B$ token positions. The pool is one key tensor and one
value tensor per layer, shape $[\text{num\\_blocks}, B, H\_{kv}, d\_h]$; block
$b$'s key for token offset $o$ is `pool[b, o]`, and adjacent blocks need not
belong to the same sequence. Each sequence's **block table** maps logical
blocks to physical blocks:

$$\text{physical} = \text{table}[\lfloor t / B \rfloor], \qquad
\text{offset} = t \bmod B,$$

and the key occupies `pool[physical, offset]`. A sequence of $\ell$ tokens has
$\lceil \ell / B \rceil$ table entries, the last pointing at a partial block;
logical order is recovered on read, and online softmax makes physical order
irrelevant.

Cache bytes are unchanged. For Qwen3-0.6B, $k\_{\text{KV}} = 2 L H\_{kv} d\_h e = 2 \times 28 \times 8 \times 128 \times 2 = 114{,}688$ bytes (112 KiB), so a
$B = 16$ block is 1,835,008 bytes (1.75 MiB across 28 layers, 64 KiB per
layer). Qwen3-30B-A3B (48 layers, four KV heads) has
$k\_{\text{KV}} = 2 \times 48 \times 4 \times 128 \times 2 = 98{,}304$ bytes
(96 KiB) per token and a 1.5 MiB block. A block-table entry is four bytes, tiny
beside the cache.

Allocation is **on demand**, one block at a time: a block is allocated when
$\ell \bmod B = 0$ on an append. The allocator has a **free list** of block ids
and a **reference count** per block; there is no compaction or reservation of
unproduced tokens. `d2l.BlockAllocator` holds free list and counts; `d2l.PagedKV`
is the store built on it, implementing the `KVCache` protocol
(`append`, `view`, `copy_slot`, `copy_cols`, `reset`, `nbytes`) and the
`KVManager` methods, plus `fork`, `truncate`, `blocks_of`, `adopt_prefix` and
`copy_block`. `copy_slot` swaps block tables without moving bytes; `nbytes`
counts pool blocks in use plus four-byte entries; `adopt_prefix` installs blocks
already holding a prefix.

### The Allocator and Its Invariants <a id="paged-allocator" name="paged-allocator"></a>

Every operation is checked against five invariants: **I1**, a block is free or
referenced, never both (count zero exactly when on the free list); **I2**, a
block's reference count equals the number of table entries pointing at it;
**I3**, each table has length $\lceil \ell / B \rceil$ and every logical block
except the last is full; **I4**, a shared block (count at least two) is never
written in place — a write copies it, updates the writer's table and decrements
the old count; **I5**, freeing everything returns every block exactly once.

`allocate` pops a free block and sets count one; `free` decrements and returns
it at zero; `inc_ref` and `dec_ref` serve `fork` and `adopt_prefix`; `append`
writes the next token, allocating a block at a multiple of $B$ and performing
I4 copy-on-write inside a shared block; `truncate` drops entries past a new
length and decrements their blocks; `fork` copies the table and increments
every count, so two sequences share all blocks until the first divergent write.
`check_invariants` walks tables, free list and counts and returns violations
per invariant. A property test runs 20,000 random allocate, append, fork, free
and evict operations at two seeds, checking after every operation, including
the common bug: two sequences forked from a shared partial last block with one
appending into it. `evict` frees a block only when its count reaches zero.

### The Paged Read <a id="paged-kernel" name="paged-kernel"></a>

The paged read is the decode kernel of
[Decode Attention Kernels](13_inference-01-a-fast-decoder-on-one-gpu.md#sec_lm_decode_kernels)
with one indirection. The kernel walks logical positions $t = 0, \dots, \text{kv\\_len} - 1$, computes `physical = table[row, t // B]` and
`offset = t % B`, and loads `pool[physical, offset]`, one block of $B$ tokens
at a time. `d2l.paged_decode_attention` implements it with block size a
parameter (default 16) and is the kernel behind `PagedKV`'s `view`;
`d2l.paged_attention_ref` is the reference gather oracle. Online softmax makes
physical order irrelevant, so a chunk's attention over cached prefix plus chunk
is the same computation and exactness argument as the ragged forward.

The reference gather copies each block into a contiguous buffer and runs
explicit attention. It is exact to a tolerance and deliberately slow, reading
and writing the whole cache per layer per call; the notebook reports gather
time separately and uses the paged kernel as the fast path. Exactness cells
compare reference, paged kernel and contiguous attention at $B$ in
$\lbrace 1, 4, 16 \rbrace$ (float32, `atol = 1e-5`), and `RaggedLM` end-to-end
logits on `PagedKV` against the full-sequence forward at `atol = rtol = 1e-4`.

The indirection costs a few percent: at 32,768 tokens the paged read is 3.2%
slower than contiguous at $B = 16$, 19% at $B = 1$ (one lookup per key) and
about 1.5% at $B = 256$. The cost is lost coalescing when consecutive logical
blocks are nonadjacent; the four-byte table stays in cache. **vAttention** is
the one-difference relative: a virtual-memory allocator maps physical pages
behind a contiguous virtual range, so ordinary kernels work unchanged; page
granularity is kilobytes, making last-page waste and sharing coarser than
paging's $(B - 1)/2$ tokens, in exchange for the contiguous fast path.

### Copy-on-Write and Forking <a id="paged-fork" name="paged-fork"></a>

Parallel sampling of $n$ outputs and beam search both fork a table.
`PagedKV.fork` copies the table and increments every block's count; no bytes
move. All prompt blocks, including a partial last block of $r = P \bmod B$
tokens, are shared; the first divergent write copies the partial block under
I4, after which only full prompt blocks remain shared.

A prompt of $P = qB + r$ tokens uses $q = \lfloor P/B \rfloor$ full blocks and
a partial block. For $n$ samples each generating $T$ tokens, the first write
keeps the original partial block and the other $n - 1$ each copy it once, so
the samples hold

$$\lfloor P/B \rfloor + n \lceil (T + r)/B \rceil$$

blocks with $n - 1$ partial copies, against $n \lceil (P + T)/B \rceil$ without
sharing. For $P = 70$, $B = 16$, $r = 6$, $T = 20$, $n = 3$: the formula gives
$4 + 3 \times 2 = 10$ blocks with two partial copies against
$3 \times 6 = 18$ without; at 1.75 MiB a block, 17.5 MiB against 31.5 MiB.

Beam search repeats the fork per step: a width-<span></span>$w$ beam expanding $p$ parents
needs at most $w - p$ partial copies, since each parent continues in place once.
`truncate` serves rollback for a speculative verifier; abandoned fork branches
free through the same path, and `adopt_prefix` installs shared blocks.

### What the Notebook Measures <a id="paged-notebook" name="paged-notebook"></a>

The notebook asks how much concurrency paging buys for the same pool and what
the block size costs. The model is Qwen3-0.6B; the engine is `RaggedLM` with the
chunked scheduler at budget 256 and `max_num_seqs = 128`; both stores get an
8 GiB pool, equal bytes after tables and scratch asserted within 1%. The
opening cell runs the slot store above saturation and prints its 29 slots, mean
live length, useful fraction and throughput on the clipped Azure conversation
trace.

Property tests run first: five invariants after each of 20,000 random
operations at two seeds, including divergence inside shared partial blocks,
with `check_invariants` checking leaks and double-listing. Exactness follows:
reference gather against contiguous attention at `atol = 1e-5` for $B$ in
$\lbrace 1, 4, 16 \rbrace$, paged kernel against reference, `RaggedLM` logits
against full forward at `1e-4`, and `FastGenerator.generate` with `PagedKV`
against the slot store in float32 with equal token ids. Gather time is
reported separately from kernel time.

The sweep gives `SlotKV` at 2,560 tokens/slot and `PagedKV` at $B = 16$ the
same 8 GiB at six loads, three live seeds and five simulated seeds, recording
concurrency over time, useful fraction, throughput, goodput and tail latencies;
vLLM's curve is read from the committed artifact. The slot store's concurrency
is flat at 29 while paged concurrency rises until the token pool, decode step
or batch limit binds. The block-size sweep runs $B$ in
$\lbrace 1, 4, 8, 16, 32, 64, 128 \rbrace$ and records waste against
$(B - 1)/2$, gather time per layer for a 32-sequence batch, and a preview of
prefix hit rate on the downscaled Mooncake excerpt (one 512-token block id to
one 32-token page). The fork cell runs $n$ in $\lbrace 1, 2, 4, 8 \rbrace$ and
checks blocks against the formula and no-sharing count. Surviving claims: equal
bytes raise concurrent sequences by the predicted factor and saturation
throughput with it until decode turns compute- or cache-read-bound; latencies
are unchanged below saturation within noise; waste matches $(B - 1)/2$ with its
band; and fork block counts equal the formula exactly.

### Expected Waste and the Concurrency Gain <a id="paged-derivation" name="paged-derivation"></a>

A sequence of $\ell$ tokens in $\lceil \ell/B \rceil$ blocks wastes
$\lceil \ell/B \rceil B - \ell$ positions, in $\lbrace 0, \dots, B - 1 \rbrace$.
If residues modulo $B$ are uniform, waste is uniform with mean $(B - 1)/2$ and
variance $(B^2 - 1)/12$: 7.5 tokens at $B = 16$ (standard deviation about 4.6)
and zero at $B = 1$. The uniform-residue assumption breaks for equal-length
requests: lengths divisible by $B$ waste zero; lengths $1 \bmod B$ waste
$B - 1$. The notebook draws its band from the trace's actual residues and
prints the counterexample.

With a pool of $C$ token positions and mean live length $\bar\ell$, a
reservation store holds $\lfloor C/L\_\text{max} \rfloor$ slots, while a paged
store holds about $C/(\bar\ell + (B - 1)/2)$ sequences. The concurrency factor
is

$$G(B) = \frac{L\_\text{max}}{\bar\ell + (B - 1)/2}.$$

For 64 requests with $L\_\text{max} = 4{,}096$, $\bar\ell = 500$, $B = 16$,
$G(16) = 4{,}096/507.5 = 8.07 \approx 8.1$; for the 8 GiB pool with
$L\_\text{max} = 2{,}560$, $G = 5.04$ times the 29 slots. The predicted ratio is
measured from the concurrency-over-time curve and falls inside the seed band;
saturation throughput rises by the same factor until decode becomes
compute- or cache-read-bound. Block-table overhead is
$4 \lceil \ell/B \rceil \approx 4\ell/B$ bytes per sequence — about 128 bytes
against 57 MB of cache tokens at $\ell = 500$, $B = 16$ — and free-list and
reference metadata are a few bytes per block. Both stores are given equal bytes
within 1%, and $G$ is reported against usable tokens.

### Choosing the Block Size <a id="paged-blocksize" name="paged-blocksize"></a>

Three terms oppose each other. **Waste** grows with $B$:
$(B - 1) k\_{\text{KV}}/2$ bytes per sequence. **Bookkeeping** shrinks with
$B$: $4\lceil \ell/B \rceil$ table bytes plus per-block metadata. **Kernel
overhead** shrinks with $B$: one table lookup, multiply and block load per $B$
tokens, and lost coalescing falls as $B$ grows. With $g$ the per-block kernel
and gather cost in bytes,

$$\text{cost}(B) \approx \frac{B - 1}{2} k\_{\text{KV}} + \frac{(4 + g)\\,\ell}{B},$$

with optimum $B^\ast = \sqrt{2(4 + g)\ell / k\_{\text{KV}}}$, growing as the
square root of mean length. Pure byte terms would pick $B = 1$ because waste
already costs more than 57 kB per token of block size while a table entry is
four bytes; kernel cost $g$ and block-loading preference push $B$ up. A fourth
term caps $B$: **prefix-cache granularity**. A prefix cache matches whole
blocks, so a coarse block rounds partial agreement down and loses hits inside
it; hit rate falls as $B$ grows on the Mooncake excerpt. Production engines
settle near $B = 16$ on NVIDIA hardware, with larger blocks on some
accelerators.

**Hybrid and recurrent layers.** Not every layer grows a cache. Full attention
keeps $k\_{\text{KV}}$ bytes per token; a sliding-window layer frees blocks
outside its window; a recurrent or state-space layer keeps a fixed state per
sequence (about 18 MiB for Qwen3.5-2B from config, not measured) and is
cacheable only at saved snapshot boundaries. `d2l.config_memory` computes
per-sequence bytes; vLLM's hybrid KV cache manager puts all three types in one
pool.

| layer type | state per sequence | grows with length? | freeable / cacheable unit |
|---|---|---|---|
| full attention | $2 L H\_{kv} d\_h e$ bytes per token | yes | block of $B$ tokens |
| sliding window | at most the window's tokens | up to the window | blocks outside the window are freed |
| recurrent / SSM | fixed state per layer (about 18 MiB per sequence for Qwen3.5-2B, from config) | no | snapshot at saved prefix boundaries only |

### Worked Cases: A 10 GiB Pool, a Fork and the Concurrency Factor <a id="paged-worked" name="paged-worked"></a>

**A 10 GiB pool of Qwen3-30B-A3B.** With $k\_{\text{KV}} = 98{,}304$ bytes and
$B = 16$, a block is 1,572,864 bytes (1.5 MiB). A 10 GiB pool has
10,737,418,240 bytes, or 6,826 blocks and 109,216 token positions. At mean
length 500 and 7.5 tokens waste, it holds about $109{,}216/507.5 = 215$
concurrent sequences. A reservation store with $L\_\text{max} = 4{,}096$ holds
26 slots; the factor is $215/26 \approx 8.1$, matching
$G(16) = 4{,}096/507.5$. Table overhead is 32 entries = 128 bytes against
49.2 MB of cache per sequence.

**A 70-token prompt forked three ways.** At $B = 16$, $q = 4$, $r = 6$, $T = 20$
and $n = 3$: $4 + 3 \times \lceil 26/16 \rceil = 10$ blocks with two partial
copies, against $3 \times \lceil 90/16 \rceil = 18$ without sharing. At 1.75
MiB a block that is 17.5 MiB against 31.5 MiB.

**The concurrency factor for 64 requests.** With maximum 4,096 and mean 500,
the reservation store has 64 slots and the paged store carries $G = 8.1$ times
as many. The opening cell's 2,560-token slots give 29 slots and
$G = 2{,}560/507.5 = 5.04$. If the mean length were 250, $G = 2{,}560/257.5 = 9.94$: the gain is largest at short mean lengths. Equal lengths of 500
($500 \bmod 16 = 4$) waste 12 tokens, above the 7.5 band, explained by the
residue distribution.

### The Paged Kernel in Detail <a id="paged-kernel-detail" name="paged-kernel-detail"></a>

The paged kernel adds, per logical block of $B$ tokens, a block-table load and
multiply-add to form the physical address, then a block load. The table read is
one cached 4-byte access per block; the real cost is lost coalescing across
nonadjacent blocks. Measured slowdowns at 32,768 tokens are 19% at $B = 1$,
3.2% at $B = 16$ and about 1.5% at $B = 256$: the kernel half of the block-size
choice. The reference gather's cost is reported separately: for 32 sequences
at 32,768 tokens, one layer's contiguous buffer is
$32 \times 32{,}768 \times 4{,}096 = 4.29$ GB for keys and values, read and
written before attention, so its time grows with batch times context and can
dominate a layer at long contexts. `d2l.paged_attention_online` is the
online-softmax check iterating blocks in table order; split-KV walks logical
blocks and follows `kv_len` as in 29.3's deterministic mode.

### The Evaluation Protocol and Artifacts <a id="paged-protocol" name="paged-protocol"></a>

The protocol fixes host, GPU, driver, versions, Qwen3-0.6B, trace window, the
budget-256 scheduler with `max_num_seqs = 128`, and seeds, all recorded. The
allocator property test (two seeds, 20,000 operations each) stops the notebook
on a violation, and exactness cells run before timing. The stores get equal
bytes after tables and scratch within 1%. The sweep runs six loads for each
store with three live and five simulated seeds, reporting concurrency over
time, useful fraction, throughput, goodput and tail latencies with intervals;
vLLM rows come from the committed artifact. The block-size sweep records waste
with its band, gather time for a 32-sequence batch and the Mooncake preview
with downscaling stated. Fork block counts are exact against the formula.
Artifacts are `lm-paged-block-sweep`, the 30.3 rows of the curves file,
property-test and exactness logs.

### Related Methods and Contrasts <a id="paged-relations" name="paged-relations"></a>

The allocation model is **PagedAttention**: waste breakdown, block pool with
per-sequence tables, reference-counted sharing and copy-on-write fork. The
one-difference relative is **vAttention** (virtual-memory page tables versus
kernel-read block tables). FlashInfer and production kernels carry paged
layouts; vLLM's paged attention and KV cache manager, its hybrid KV cache
manager, nano-vllm and the Inside vLLM anatomy are the production references.
The ragged forward and scheduler supply the `KVManager` interface and admission
test; prefix caching extends reference counting across requests; overload
scheduling frees preempted blocks; stores move blocks between tiers;
disaggregation adopts transferred blocks. Architectural relatives shrink the
values rather than waste: grouped-query attention, cache quantization and
latent attention.

### Limits of the Evidence <a id="paged-limits" name="paged-limits"></a>

One model, one host, one trace and one reference store. Larger models change
block counts and concurrency factor, while allocator identities and waste
formulas carry. The slow-down percentages belong to this host and kernel; the
gather's copy cost depends on memory bandwidth. The clipped conversation trace
fixes the length mix; the equal-length counterexample is outside the
uniform-residue band. The slot baseline is the fixed 2,560-token slab and vLLM
rows come from the committed artifact, not a live head-to-head. The block-size
hit-rate column is a downscaled preview, not a prefix-cache measurement. The
recurrent-state figure is configuration arithmetic; the hybrid allocator is a
production relative, not implemented. The sweep's six loads bound the
intervals; concurrency over time has the clearest signal.

### Open Questions <a id="paged-open" name="paged-open"></a>

The block size on a real length distribution, kernel and GPU; sharing at the
granularity requests actually share (fine hashes or partial-block structures
against coarse blocks); charging full-attention blocks, sliding windows and
recurrent snapshots against one budget, including the snapshot interval $K$;
virtual memory against block tables at production page sizes; and allocation
under overload and priority, where eviction and recompute use reference count,
tier and tenant objective.

### A Checklist for a Paged Allocator <a id="paged-checklist" name="paged-checklist"></a>

1. **Write the five invariants and test them by property**: free or
   referenced never both; references equal table entries; table length
   $\lceil \ell/B \rceil$; shared blocks never written in place; freeing all
   returns every block once. 20,000 random operations at two seeds.
2. **Test divergence in a shared partial block**: fork non-multiple-of-<span></span>$B$
   prompts, append from each child, check others' tokens unchanged.
3. **Separate table and pool from the kernel**: `view` returns table and pool;
   check blocks in table order against gather-then-attention in float32
   (`atol = 1e-5`) at $B$ in $\lbrace 1, 4, 16 \rbrace$ before timing.
4. **Report gather and kernel time separately**: the gather copies the cache
   per layer; the paged-kernel row measures the indirection.
5. **Give both stores equal bytes** after tables and scratch (within 1%) and
   report concurrency against usable tokens.
6. **Compute waste and concurrency factor before the run**: $(B - 1)/2$,
   $G(B)$, block-table bytes; print residues and the equal-length
   counterexample.
7. **Choose block size from all four terms**, with
   $B^\ast = \sqrt{2(4 + g)\ell/k\_{\text{KV}}}$, predicting the hit-rate turn
   before reading it.
8. **Use the block size the kernel expects** (16 default) and state it on every
   row.
9. **Keep rollback and fork cheap**: `truncate` drops suffix entries and
   decrements; `fork` copies table and increments; `copy_slot` swaps tables.
10. **Handle hybrid layers explicitly**: sliding windows free old blocks;
    recurrent layers snapshot at named boundaries, not page token sequences.

### What the Section Establishes <a id="paged-closing" name="paged-closing"></a>

Fixed slabs waste internally, externally and through duplicated prefixes;
paging removes the first two with blocks addressed through a per-sequence table
($\text{physical} = \text{table}[\lfloor t/B \rfloor]$, offset $t \bmod B$),
allocated on demand with at most $B - 1$ tokens tail waste. The allocator is a
free list and reference count governed by five invariants checked under 20,000
random operations. The paged read is the decode kernel with table lookup inside
the key loop, 3.2% slower at $B = 16$ and 19% at $B = 1$, with gather-then-
attention kept as oracle; vAttention is the virtual-memory alternative.
Copy-on-write forks use $\lfloor P/B \rfloor + n\lceil (T + r)/B \rceil$ blocks
with $n - 1$ partial copies (10 against 18 in the 70-token case); width-<span></span>$w$
beam uses at most $w - p$ copies per step. Uniform residues give waste
$(B - 1)/2$ and concurrency factor
$G(B) = L\_\text{max}/(\bar\ell + (B - 1)/2)$ — 8.1 for the 64-request example,
5.04 for the 8 GiB pool — and block size balances waste, metadata, kernel cost
and prefix granularity. The notebook lifts 29 slots to about five times the
concurrency at equal bytes, matching predicted waste and exact fork counts.

### Notation for This Section <a id="paged-notation" name="paged-notation"></a>

| symbol | meaning |
|---|---|
| $\ell$, $L\_\text{max}$ | live sequence length; slot-store reservation length |
| $B$, $q$, $r$ | block size; $\lfloor P/B \rfloor$ full prompt blocks; $P \bmod B$ partial-block tokens |
| $k\_{\text{KV}}$ | cache bytes per token (112 KiB for Qwen3-0.6B; 96 KiB for Qwen3-30B-A3B) |
| $\text{table}[\cdot]$ | per-sequence block table: logical block to physical block |
| $C$ | pool token capacity |
| $\bar\ell$ | mean live length of the trace |
| $G(B)$ | concurrency factor $L\_\text{max}/(\bar\ell + (B - 1)/2)$ |
| $g$ | per-block kernel and gather cost in bytes |
| $n$, $T$, $P$ | forked samples; generated tokens per sample; prompt length |
| $w$, $p$ | beam width; distinct parent beams in a step |
| $I1$–<span></span>$I5$ | the allocator's five invariants |

### Reading the Section's Claims <a id="paged-reading" name="paged-reading"></a>

**Identities and derivations** — block address and offset, waste mean and
variance, concurrency factor, block-table overhead, fork count with
$n - 1$ partial copies, $B^\ast$ and beam bound $w - p$ — are checked in worked
cases. **Implementation checks** — five invariants under 20,000 operations,
partial-block divergence, gather/kernel against contiguous attention at
`atol = 1e-5`, `RaggedLM` logits at `1e-4`, equal token ids on the generator —
fail loudly. **Model claims** — equal bytes raise concurrency by the predicted
factor and saturation throughput with it, latencies unchanged below
saturation, waste matches $(B - 1)/2$ with the equal-length counterexample,
fork counts exact — are measured on Qwen3-0.6B, with vLLM from the committed
artifact. **Literature directions** — PagedAttention, vAttention, FlashInfer,
vLLM's block and hybrid managers, the 16-token block practice — are stated
where measurement agrees.

### Summary <a id="summary-3" name="summary-3"></a>

- A slot store wastes internal space ($L\_\text{max} - \ell$), external gaps,
  and duplicated prefixes. Paging removes the first two: fixed blocks of $B$
  tokens mapped by a block table, allocated on demand, waste at most $B - 1$.
- The allocator is a free list and reference count with five invariants,
  checked under 20,000 random operations including divergence in shared
  partial blocks.
- The paged read is the decode kernel with block-table indirection: 3.2% slower
  at $B = 16$, 19% at $B = 1$, about 1.5% at $B = 256$ at 32,768 tokens. The
  gather is reported separately; vAttention uses hardware page tables.
- Copy-on-write forks from $P = qB + r$ into $n$ samples of $T$ tokens use
  $\lfloor P/B \rfloor + n\lceil (T + r)/B \rceil$ blocks with $n - 1$ partial
  copies (10 against 18 for the worked case); width-<span></span>$w$ beam uses at most
  $w - p$ copies per step; `truncate` rolls back and `copy_slot` swaps tables.
- Uniform residues give waste $(B - 1)/2$ (variance $(B^2 - 1)/12$; 7.5 at
  $B = 16$) and $G(B)$: 8.1 for the 64-request example, 5.04 for the 8 GiB
  pool; table overhead is four bytes per block.
- Block size balances waste, metadata and kernel cost
  ($B^\ast = \sqrt{2(4 + g)\ell/k\_{\text{KV}}}$) against prefix granularity;
  16 tokens is the production compromise.
- Qwen3-30B-A3B: 98,304 bytes per token, 1.5 MiB per 16-token block, 6,826
  blocks (109,216 tokens) in 10 GiB, 215 sequences at mean 500 against 26
  reservation slots. Sliding windows free old blocks; recurrent states are
  fixed per sequence and cached only at snapshot boundaries.

### Exercises <a id="exercises-3" name="exercises-3"></a>

1. **(check) Bytes and blocks of Qwen3-30B-A3B.** Compute bytes per token,
   bytes per 16-token block, blocks in 10 GiB, expected waste, concurrent
   sequences at mean 500 and the concurrency factor against 4,096-token slots.
1. **(check) A three-sample fork.** From a 70-token prompt at $B = 16$, three
   samples generating 20 tokens, compute blocks used and partial copies;
   compare with no sharing and in Qwen3-0.6B bytes.
1. **(derive) The optimal block size.** Derive
   $B^\ast = \sqrt{2(4 + g)\ell/k\_{\text{KV}}}$, explain its movement with
   mean length and why pure byte terms pick $B = 1$.
1. **(derive) Beam search copies.** Show width $w$ over $p$ parents needs at
   most $w - p$ copies per step and give a tight step.
1. **(measure) The block-size sweep.** Run $B$ from 1 to 128, predict the byte
   optimum before reading hit-rate loss, and report where the combined curve
   turns.
1. **(measure) Paged kernel against the gather.** Time at $B$ in
   $\lbrace 1, 16, 256 \rbrace$ and three contexts; attribute the difference to
   indirection and copy.
1. **(open) A two-layer-type allocator.** Add sliding-window and recurrent
   layers with snapshots every $K$ tokens; find $K$ equalizing state and cache
   bytes on the Mooncake excerpt.
1. **(check) The concurrency factor.** For 64 requests (max 4,096, mean 500)
   compute $G(16)$ and the opening cell's $G(16)$; say what happens if mean
   length halves.

<a id="sec_lm_a10" name="sec_lm_a10"></a>The chapter's assignment A10 lives at
the end of this section: starting from the given `a10_engine/` files
(`requests.py`, `ragged_lm.py`, `kv_manager.py`, `harness.py`), write
`scheduler.py` for Part A (the three policies, token budget, admission and
preemption by recomputation), `block_alloc.py` and `paged_kv.py` for Part B
(this section's allocator and store with invariants I1 to I5), `radix.py` for
Part C (the prefix cache), and optionally the Part D speculator with
`PagedKV.truncate` as rollback. Checks are the allocator invariants under
20,000 random operations at two seeds, paged attention against contiguous
attention at `atol = rtol = 1e-5`, engine logits against the full forward at
chunk sizes 1, 7, 64 and 512 at `1e-4`, batch invariance under `det_mode`,
prefix hits equal to `d2l.oracle_hit_rate` at unbounded capacity, and
throughput and tail latencies within the committed reference's bands, with an
optional speculation arm (greedy equality and a chi-square test of the first
sampled token); references are committed as `lm-a10-trace` and
`lm-a10-reference`. The written analysis answers five questions — fit the step
model, locate each policy's knee, choose the block size with the formula,
attribute the gap to vLLM from a profile, and measure deterministic-mode cost
and the first operation breaking invariance — each at most 250 words with a
plot.

## Prefix Caching and Shared-Prefix Workloads <a id="sec_lm_prefix_caching" name="sec_lm_prefix_caching"></a>

The reader runs the paged engine on a trace where every request starts with the
same 512-token system prompt. The opening cell counts recomputed prefill
tokens: every request pays for the prompt again. The question is which requests
may share a prefix and how shared blocks are found quickly; the answer is a
radix tree over page-aligned token runs whose hits are a property of the
workload, stored as blocks by the allocator of
[Paged KV Memory](#sec_lm_paged_kv). What happens when shared blocks do not fit
on the GPU is the store and routing problem of
[KV-Cache Offload, Stores and Prefix-Aware Routing](14_serving-02-scheduling-under-overload.md#sec_lm_kv_stores).

### When Two Requests May Share <a id="prefix-when" name="prefix-when"></a>

Two requests may share blocks only when the blocks hold the same keys and
values a shared computation would produce. Five conditions must hold in the
cache key, or a hit returns another request's state. **Same weights**: model
identity and version. **Same adapter**: an adapter changes every layer's keys
and values, so the adapter id is part of the key. **Same tokens at the same
absolute positions**: rotary keys depend on absolute position, so the same
tokens at position 3 and 515 differ; only a prefix from position zero keeps
positions identical. **Same execution configuration**: cache dtype,
quantization, attention scheme and prompt-side modifier (chat template,
reasoning prefix). **Page alignment**: sharing happens in whole pages, so the
shared prefix is a whole number of pages.

| key field | why it must match | where it comes from |
|---|---|---|
| model and version | different weights produce different keys and values | the served checkpoint |
| adapter id | LoRA changes keys and values in every layer | the request's adapter (30.9) |
| token ids of the prefix | the prefix is the content being shared | tokenizer and chat template |
| absolute positions from zero | rotary keys depend on absolute position | the prompt's positions |
| cache dtype and quantization | different storage formats hold different bits | the cache configuration (29.6) |
| attention scheme and prompt modifier | sliding window or prefix text changes the keys | the model configuration and system prompt |
| cache salt | namespaces tenants and separates otherwise identical prompts | the server's per-tenant salt |

A request that prepends a 128-token instruction before a cached 512-token
system prompt moves those tokens to positions 128–639 and matches nothing at
position 0; the same rejects shared substrings or suffixes. The key is also a
privacy boundary: two tenants with the same system prompt would share blocks
and leak timing information through hits, so vLLM's `cache_salt` adds a tenant
string to the block hash. A page's hash is chained from its parent's hash, so
it covers the whole prefix and identical tokens at different points never
collide.

### The Radix Tree over Page-Aligned Runs <a id="prefix-radix" name="prefix-radix"></a>

The prefix cache is a **radix tree** whose nodes are page-aligned token runs.
The root is the empty prefix; a node's key is a sequence of page hashes ($B$
tokens per page, 16 here) and it stands for the prefix from the root through
its key, with blocks holding that prefix's last page. A **match** walks from
the root comparing the request's next page hash with children and returns the
deepest matched node and matched token count, always a multiple of the page
size. An **insert** adds remaining pages, splitting a node at a page boundary
on partial match. A **lock** marks a running sequence's path so eviction cannot
take its blocks; **unlock** releases it on retirement. **Eviction** removes
unlocked leaves in LRU order, and only leaves, so a node outlives its
descendants.

Three rules the tests encode: a **full-prompt hit is capped at `len - 1`** —
the last prompt token's logits are needed to sample the first output token —
so a fully cached 512-token prompt at $B = 16$ matches 496 tokens (31 pages)
and recomputes one page; **only full pages are cached**, because a partial
tail page's hash is not reproducible; and **insertion happens after the step
that computed the tokens**, so two identical prompts in one step both miss and
the second insert takes a reference rather than duplicating. Ownership has two
reference kinds: the tree holds one per block on a live node's path, and each
running sequence holds one per block of its matched prefix and own pages; a
block lives while either remains. `d2l.RadixCache` builds on
`d2l.BlockAllocator` and `PagedKV`'s `fork`/`adopt_prefix` and exposes `match`,
`lock`, `unlock`, `insert`, `evict` and `stats`.

For six prompts sharing a 512-token system prompt, the first inserts a chain
of 32 pages; the second matches the chain and its continuation page; the third
matches the 32 pages and splits at page 32 for a differing continuation; a
prompt of exactly 512 tokens matches 496 and recomputes its last page. Page
hashes chain the parent hash, token ids and extra key fields, so a match never
reuses the same tokens under a different prefix. vLLM's **hash-chained blocks**
are a hash table keyed by chained page hashes (page 16, extra keys folded in);
SGLang's **Radix Attention** is a token-level radix tree (page size 1) that
catches partial-page agreement at the cost of per-token metadata. Both must
include the extra keys; hit rates are compared only at equal page size.

The tree also supplies **cache-aware admission**: longest-prefix-match (`'lpm'`)
ordering serves waiting requests by matched prefix length, with an **aging
term** so short-prefix requests do not starve. The trade is a higher hit rate
and less prefill work against a longer maximum wait, so the notebook reports
the maximum wait next to the hit rate.

### The Workloads That Share Most <a id="prefix-workloads" name="prefix-workloads"></a>

The gain is a property of the workload: how much of a prompt is shared at the
same positions and whether the blocks are still resident. **Multi-turn chat**
grows its prefix by one turn, so a stable template shares all previous turns;
a template or system-prompt change breaks the hit. **Agents** re-send the whole
context at each tool call, so the hit approaches the whole previous prompt, but
the cache must survive the tool's latency while other requests may evict.
**Parallel samples** draw $n$ outputs from one prompt: the prompt is computed
once, forked with copy-on-write, and read once for all $n$ rows by the
shared-prefix kernel. A fixed **shared system prompt** is the opening cell's
controlled extreme.

| workload | shared part of a request | what breaks the hit | dominant risk |
|---|---|---|---|
| multi-turn chat | all previous turns | template or system-prompt change | turns' growth outgrowing the cache |
| agent loop | the whole context before the tool call | eviction during the tool's latency | tool latency longer than the block's residency |
| parallel samples | the prompt, forked to $n$ outputs | copy-on-write on the first divergent token | prefix read repeated per row without a shared kernel |
| shared system prompt | the fixed prompt (the opening cell's 512 tokens) | a per-request prefix before the prompt | capacity pressure on the shared blocks |

On the clipped Azure conversation trace consecutive prompts share little beyond
the template; on the Mooncake tool-and-agent excerpt almost every request
repeats the previous context plus a tool result, and its hit rate is far above
the conversation trace's. The opening cell's trace starts every request with
the same 512-token prompt: with the cache off every request pays 512 tokens;
with it on, later requests match 496 and recompute one page, so the recomputed
fraction falls from one to about 3% — until capacity pressure evicts the shared
pages and the next request pays 512 again.

### Predicting the Hit Rate <a id="prefix-hitrate" name="prefix-hitrate"></a>

Two predictions bracket the hit rate. The **oracle**, `d2l.oracle_hit_rate`,
walks the stream in arrival order, inserts every request's full pages, and
scores each match capped at `len - 1` and rounded to pages; it is exact for an
unbounded cache and is both the correctness check and the upper bound. Any
mismatch at unbounded capacity means a tree bug: a missplit node, failed lock,
partial page inserted or insertion before the step.

Under LRU with capacity $C$ pages, the **Che approximation** models items
$i = 1, \dots, K$ (pages or whole prompts) as independent streams with rates
$\lambda\_i$; item $i$ is present with probability $1 - e^{-\lambda\_i T\_C}$,
where the **characteristic time** $T\_C$ solves

$$\sum\_i \left(1 - e^{-\lambda\_i T\_C}\right) = C.$$

The request-weighted hit probability is $\sum\_i p\_i(1 - e^{-\lambda\_i T\_C})$
with $p\_i = \lambda\_i/\sum\_j \lambda\_j$. The expected prefill saving per
request is the hit length's prefill cost, and the first-order TTFT falls by

$$t\_p(n) - t\_p(n - \text{hit}),$$

where the matched prefix's keys are still read by attention. The saving is on
compute, not on cache reads: at long prompts with long matched prefixes it
dominates, while at short prompts fixed step overhead caps the benefit. Che's
approximation models LRU and tracks the simulated curve within its band rather
than equalling it; the oracle overestimates real caches because it never
evicts, with the gap being eviction loss. What matters for serving is hit
length weighted by prefill saving, not hit rate alone, so TTFT is reported
beside hit rate.

### Shared-Prefix Attention <a id="prefix-kernel" name="prefix-kernel"></a>

When $n$ rows share a prefix, running the decode kernel per row reads the
prefix's blocks $n$ times. The **shared-prefix kernel** tiles the $n$ queries of
each head into one query block, walks the prefix's key blocks once accumulating
a partial softmax triple per row, then walks each row's suffix and merges the
triples by online softmax. `d2l.shared_prefix_decode` builds this on the decode
kernel; Hydragen and FlashInfer's cascade inference are the production forms.

With $n$ samples of prompt length $P$ and suffix length $T$, independent rows
read $n(P + T)k\_{\text{KV}}$ bytes per step, while the shared kernel reads
$P k\_{\text{KV}} + n T k\_{\text{KV}}$: a saving of $(n - 1)P k\_{\text{KV}}$
per step. In blocks, $\lfloor P/B \rfloor + n \lceil T/B \rceil$ rather than
$n \lceil (P + T)/B \rceil$, the same count as the fork. At $n = 8$, $P = 512$,
$T = 128$ and $k\_{\text{KV}} = 114{,}688$ bytes, independent rows read
$8 \times 640 \times 114{,}688 = 587$ MB per step against
$(512 + 8 \times 128) \times 114{,}688 = 176$ MB, a 70% reduction. A fully
cached prompt still recomputes its last token, so the shared kernel batches
that token's query against the prefix's blocks once for all $n$ rows before
the suffixes start. The notebook measures step time and bytes at $n$ in
$\lbrace 1, 8, 32 \rbrace$ against the ledger.

### What the Notebook Measures <a id="prefix-notebook" name="prefix-notebook"></a>

The notebook asks how much prefill a prefix cache saves on three workloads and
whether measured hits equal the oracle. The model is Qwen3-0.6B; the engine is
`RaggedLM` over `PagedKV` at $B = 16$ with the chunked scheduler. Workloads
are the 16-times-downscaled Mooncake conversation excerpt (one 512-token block
id mapped to one 32-token page, preserving reuse structure), the Mooncake
tool-and-agent excerpt, and a synthetic Zipf set with $K$ in $\lbrace 1, 8, 64 \rbrace$ system prompts of 512 tokens with unique suffixes.

The opening cell runs the shared-system-prompt trace cache off and on and
counts recomputed tokens: 512 per request off; 496-token hits and one
recomputed page on. Workload cells compute `d2l.oracle_hit_rate` and check
that hits at unbounded capacity equal it exactly. Arms are cache off, cache on
with first-come-first-served admission, and cache on with longest-prefix-match
admission. Each runs a capacity sweep from 10% to 100% of the pool in the
simulator (five seeds) and three live capacity points (three seeds), with
points outside a 15%-widened band flagged. Hit rate is plotted against capacity
with Che's approximation overlaid for the Zipf set, and tail TTFT against load
for the three arms; longest-prefix-match reports maximum wait beside hit rate.
The fork cell ($n$ in $\lbrace 2, 4, 8 \rbrace$) checks blocks and prefill
against the formula and no-sharing arm, and the shared-prefix cell compares
29.2's kernel reading the prefix once against $n$ independent reads at $n$ in
$\lbrace 1, 8, 32 \rbrace$.

The surviving claims are six: hits equal `oracle_hit_rate` exactly at unbounded
capacity; agent-trace hit rate is far above conversation's; TTFT falls by about
the first-order model where hits occur; longest-prefix-match raises hit rate
over first come first served at a measured maximum-wait cost; Che tracks the
simulated hit rate for the Zipf set; and the shared-prefix read scales as one
prefix plus $n$ suffixes.

### Che's Approximation Derived <a id="prefix-che" name="prefix-che"></a>

Take $K$ items requested as independent Poisson streams of rate $\lambda\_i$,
sharing an LRU cache of $C$ items. With characteristic time $T\_C$, item $i$ is
present if it was requested within $T\_C$, probability
$h\_i = 1 - e^{-\lambda\_i T\_C}$. Setting expected occupancy equal to capacity
gives $\sum\_i (1 - e^{-\lambda\_i T\_C}) = C$; the left side rises from zero
to $K$, so a unique solution exists for $C \lt K$. The approximation ignores
LRU's stack correlations but tracks simulations when rates are not wildly
unequal.

For Zipf(1) popularity $p\_i \propto 1/i$, $\lambda\_i = \lambda p\_i$; writing
$A = \lambda T\_C / H\_K$ with $H\_K = \sum\_{i=1}^K 1/i$ gives
$\sum\_{i=1}^K (1 - e^{-A/i}) = C$ solved once for $A$, and request-weighted
hit probability $\sum\_i p\_i h\_i$. With one item and $C = 1$, $T\_C$ is
infinite and $h = 1$. With $K$ equal-rate items, $T\_C = -(K/\lambda)\ln(1 - C/K)$ and $h = C/K$; for $K = 64$, $C = 8$, $T\_C = 8.54/\lambda$ and
$h = 0.125$. For Zipf(1) at $C = 8$, $T\_C = 10.61/\lambda$; hot items sit far
above $C/K$ and cold items far below.

The serving effect follows from hit length: a prompt of $n$ tokens matching $h$
computes $n - h$ tokens and saves $t\_p(n) - t\_p(n - h)$. Two prompts sharing
512 of 1,024 tokens: the second matches 512 and computes 512, saving the first
512 tokens' prefill compute while still paying the attention read of the 512
matched keys. The first-order model is overlaid on TTFT measurements, with the
residual attributed to cache read and step overhead.

### Reading the Opening Cell <a id="prefix-opening" name="prefix-opening"></a>

The opening cell states a miss's cost in tokens. With the cache off, every
request recomputes 512 tokens; with it on, the first inserts the pages and
later requests match 496 (rounded to pages and capped at `len - 1`), dropping
recomputed prompt tokens to 16, a fraction of about 3%. The gap is the saving
the section is about; later requests recompute all 512 only when capacity
pressure evicts the shared pages between arrivals. Read the cell as reuse
(shared tokens) times residency (whether pages survive), the product the
oracle gives exactly and Che predicts for finite capacity.

### Worked Cases: Two Prompts, a Zipf Set, Forked Samples and the Shared-Prefix Kernel <a id="prefix-worked" name="prefix-worked"></a>

**Two prompts sharing 512 of 1,024 tokens.** The first inserts 64 pages at
$B = 16$; the second shares 32 pages and matches 512 tokens (the `len - 1` cap
does not bind), computing its remaining 512. Prefill compute saved is
$2 N \times 512 / P \approx 3.7$ ms for Qwen3-0.6B at 165 TFLOP/s. The matched
keys are still read by attention.

**A Zipf(1) set of 64 prompts at capacity 8.** With
$\lambda\_i = \lambda/(i H\_{64})$, $H\_{64} = 4.744$, the equation
$\sum\_{i=1}^{64}(1 - e^{-A/i}) = 8$ has solution $A = 2.237$, so
$T\_C = 2.237 H\_{64}/\lambda = 10.61/\lambda$ and the request-weighted hit
probability is 0.404 — against 57% of request mass in the top eight prompts,
the difference being cache turnover that Che captures and the top-eight share
does not. The capacity sweep checks the curve.

**The opening cell's 512-token system prompt.** A 512-token prompt is 32 pages;
at 1.75 MiB a page its blocks hold 58.7 MB. Request 2 matches 31 pages (496
tokens), recomputes 16, and saves about 3.6 ms of prefill compute, while
attention reads 56.9 MB of matched keys per step. The 3.1% recomputed share is
the cap and page rounding; full re-prefill returns when eviction removes the
pages.

**Forked samples and the shared-prefix kernel.** Eight samples of a 512-token
prompt generating 128 tokens use $32 + 8 \times 8 = 96$ blocks against
$8 \times 40 = 320$ without sharing. The kernel reads the 32 prefix blocks once
and 64 suffix blocks: $96 \times 16 \times 114{,}688 = 176$ MB per step against
587 MB, a 70% saving; the measured step-time ratio is slightly better than the
byte ratio.

### The Evaluation Protocol and Artifacts <a id="prefix-protocol" name="prefix-protocol"></a>

The protocol fixes Qwen3-0.6B, `RaggedLM` over `PagedKV` at $B = 16$, the
chunked scheduler, page size 16 unless comparing page sizes, and hit rates
compared only at equal page size. The three workloads — downscaled Mooncake
conversation (one 512-token id to one 32-token page), Mooncake tool-and-agent,
and the Zipf set — are recorded with windows, seeds and downscaling; Mooncake
licensing is checked and the hash ids are `lm-mooncake-down16-blocks`.
Correctness runs before the sweep: hits at unbounded capacity must equal
`d2l.oracle_hit_rate` exactly, and allocator invariants are inherited from
30.3. The three arms run a simulator capacity sweep from 10% to 100% (five
seeds) and three live capacity points (three seeds), with points outside a
15%-widened band flagged. Longest-prefix-match reports maximum wait beside hit
rate; the aging parameter is an exercise. Fork block counts are exact against
the formula; shared-prefix attention reports step time and bytes at $n$ in
$\lbrace 1, 8, 32 \rbrace$ against the one-prefix-plus-<span></span>$n$-suffix ledger.
Artifacts are `lm-prefix-cache-t1`, `lm-mooncake-down16-blocks` and vLLM
prefix-cache counters; cache keys include model, adapter, dtype and salt.

### Related Methods and Contrasts <a id="prefix-relations" name="prefix-relations"></a>

The tree is **RadixAttention**'s radix tree (SGLang's token-level radix cache)
and vLLM's **Automatic Prefix Caching** hash-chained pages, both on
PagedAttention's reference-counted blocks and copy-on-write forks. **Hydragen**
and FlashInfer cascade inference are the shared-prefix attention relatives;
Mooncake gives the hash-id workload; Large Language Monkeys gives repeated
sampling. The chunked scheduler supplies the waiting queue that `'lpm'`
replaces; adapter keys are the serving half of multi-adapter serving; stores
and prefix-aware routing take over when blocks exceed one GPU; disaggregation
uses `adopt_prefix`. The appendix's toy prefix cache is superseded by this
section; Inside vLLM describes production prefix caching; group sampling is
the parallel-sample relative.

### Limits of the Evidence <a id="prefix-limits" name="prefix-limits"></a>

One model, one host, three traces and page-level caching. The shared-prefix
kernel is the decode kernel through `shared_prefix_decode`, not Hydragen or
FlashInfer. Mooncake excerpts are downscaled 16 times, so absolute hit rates
are downscaled and compute ratios differ; the Zipf set is synthetic with
stationary popularity. Hit rates are compared only at equal page size because
SGLang's page size 1 reports higher hits than page size 16. The oracle
comparison is exact; Che is a model checked by the sweep. Longest-prefix-match
maximum wait is measured on the clipped traces; a production mix may value
fairness more. Tool-call gaps come from Mooncake timestamps; the notebook does
not vary them. Side channels of the salt are not measured. The capacity sweep
stops at one GPU's pool, and the first-order TTFT model is a prediction
overlay, with residual cache read and step overhead.

### Open Questions <a id="prefix-open" name="prefix-open"></a>

Keeping or evicting blocks through a tool call's random delay; cache-aware
admission and fairness across tenants and objectives; keys, salts and timing
side channels; granularity between token-level and page-level (or hierarchical
trees); and moving eviction, promotion and placement from one GPU's capacity to
a fleet's tiers and replicas.

### A Checklist for a Prefix Cache <a id="prefix-checklist" name="prefix-checklist"></a>

1. **Write the key down** with model/version, adapter id, tokenizer and
   template version, prompt modifier, cache dtype and quantization, attention
   scheme and tenant salt; a missing field is a correctness and privacy bug.
2. **Share only prefixes**: same tokens at the same absolute positions from
   zero, aligned to whole pages.
3. **Keep the tree page-aligned**: split on page boundaries, match page
   hashes, insert only full pages, and insert after the computing step.
4. **Cap a full-prompt hit at `len - 1`** rounded to pages; a fully cached
   512-token prompt at $B = 16$ matches 496 and recomputes one page.
5. **Count references on both sides**: tree and each running sequence; lock
   paths, evict only unlocked LRU leaves; check oracle equality exactly.
6. **Predict before measuring**: oracle, Che's characteristic time, and the
   first-order saving $t\_p(n) - t\_p(n - \text{hit})$.
7. **Compare hit rates only at equal page size** and state downscaling; treat
   token-level and page-level as different granularities.
8. **Report maximum wait next to hit rate** for longest-prefix-match, state
   the aging parameter, and show first-come-first-served and cache-off arms.
9. **Measure the shared-prefix kernel against the ledger**: one prefix read
   plus $n$ suffix reads, blocks against the fork formula, bytes
   $P k\_{\text{KV}} + n T k\_{\text{KV}}$ at $n$ in $\lbrace 1, 8, 32 \rbrace$.
10. **Keep the cache off where prompts are not meant to repeat**, and state
    each arm's cache state.

### What the Section Establishes <a id="prefix-closing" name="sec_lm_prefix_caching"></a>

Two requests share blocks only when weights, adapter, tokens at the same
absolute positions, execution configuration and page alignment agree; the key
carries every field and a tenant salt, which is also a privacy boundary. The
radix tree matches page hashes from the root, splits at page boundaries, locks
running paths, inserts full pages after the computing step, caps a full-prompt
hit at `len - 1`, and evicts unlocked leaves in LRU order; tree and sequences
each hold references. vLLM's hash-chained pages and SGLang's token-level radix
tree are the same trie at two granularities; longest-prefix-match admission
raises hit rate over first come first served at a measured maximum-wait cost.
Multi-turn chat, agent loops and parallel samples share most; the shared-prefix
kernel reads the prefix once for $n$ rows (176 MB against 587 MB at $n = 8$,
$P = 512$, $T = 128$). The oracle is exact at unbounded capacity; Che gives
$h\_i = 1 - e^{-\lambda\_i T\_C}$ with $\sum\_i(1 - e^{-\lambda\_i T\_C}) = C$
(0.404 request-weighted hit probability for the 64-prompt Zipf set at capacity
8), and the first-order saving is $t\_p(n) - t\_p(n - \text{hit})$. The opening
cell's 512-token prompt falls from 512 recomputed tokens per request to 16 when
the cache holds it; under capacity pressure the miss returns, which is the
next section's store and routing problem.

### Notation for This Section <a id="prefix-notation" name="prefix-notation"></a>

| symbol | meaning |
|---|---|
| $B$ | page or block size in tokens (16 default) |
| $n$, $P$, $T$, $r$, $q$ | prompt length; shared prefix length; suffix length; $P \bmod B$; $\lfloor P/B \rfloor$ |
| $h$, $\text{hit}$ | matched prefix tokens |
| $K$, $C$ | number of cached items/prompts; cache capacity in items |
| $\lambda\_i$, $p\_i$ | request rate of item $i$; request probability $p\_i = \lambda\_i/\sum\_j \lambda\_j$ |
| $T\_C$ | Che's characteristic time solving $\sum\_i(1 - e^{-\lambda\_i T\_C}) = C$ |
| $h\_i$ | hit probability of item $i$, $1 - e^{-\lambda\_i T\_C}$ |
| $t\_p(n)$ | prefill time of an $n$-token prompt in the ragged step |
| $k\_{\text{KV}}$ | cache bytes per token (112 KiB for Qwen3-0.6B) |
| $H\_K$ | $K$-th harmonic number, $\sum\_{i=1}^{K} 1/i$ |

### Reading the Section's Claims <a id="prefix-reading" name="prefix-reading"></a>

**Identities and derivations** — the five sharing conditions and key fields,
tree rules, the `len - 1` cap (496 of 512 at $B = 16$), Che's equation with
Zipf solution $A = 2.237$ and hit probability 0.404, the first-order saving,
and shared-prefix blocks and bytes — are checked in worked cases.
**Implementation checks** — oracle equality at unbounded capacity, inherited
allocator invariants, fork block counts, shared-prefix step time and bytes
against the ledger — fail loudly. **Model claims** — agent hit rate above
conversation's, TTFT falling by the first-order model, longest-prefix-match
raising hit rate at a maximum-wait cost, Che tracking the simulated curve, and
shared-prefix scaling as one prefix plus $n$ suffixes — are measured on
Qwen3-0.6B with downscaled Mooncake excerpts. **Literature directions** —
RadixAttention, vLLM hash-chained blocks and cache salt, Hydragen and cascade
inference, Mooncake traces, repeated sampling — are stated with the
measurement.

### Summary <a id="summary-4" name="summary-4"></a>

- Requests share blocks only with the same weights, adapter, tokens at the
  same absolute positions, execution configuration and page alignment; the key
  includes a tenant cache salt for correctness and privacy.
- The radix tree matches page hashes from the root, splits at page boundaries,
  locks running paths, inserts full pages after the computing step, caps a
  full-prompt hit at `len - 1` (496 of 512 at $B = 16$) and evicts unlocked
  leaves in LRU order; tree and running sequences each hold references.
- vLLM's hash-chained blocks (page-level) and SGLang's RadixAttention
  (token-level) are the same trie at different granularity; longest-prefix-match
  admission with aging raises hit rate at a measured maximum-wait cost.
- Multi-turn chat, agent loops and parallel samples share the most; the
  shared-prefix kernel reads the prefix once for $n$ rows
  ($P k\_{\text{KV}} + n T k\_{\text{KV}}$ against $n(P + T)k\_{\text{KV}}$:
  176 MB against 587 MB at $n = 8$, $P = 512$, $T = 128$).
- The oracle is exact at unbounded capacity; Che gives
  $h\_i = 1 - e^{-\lambda\_i T\_C}$ with
  $\sum\_i(1 - e^{-\lambda\_i T\_C}) = C$; the Zipf(1) 64-prompt capacity-8
  case has $A = 2.237$ and hit probability 0.404; the first-order TTFT saving
  is $t\_p(n) - t\_p(n - \text{hit})$.
- The opening cell's 512-token prompt falls from 512 recomputed tokens per
  request to 16 when cached; under capacity pressure the miss returns.
- The notebook compares cache-off, first-come-first-served and
  longest-prefix-match arms over a 10%–100% capacity sweep and three live
  points, the fork cell and the shared-prefix attention cell.

### Exercises <a id="exercises-4" name="exercises-4"></a>

1. **(check) Which requests may share?** Three requests arrive with the same
   first 64 tokens but different adapters, cache dtypes and first pages. Say
   which pairs may share and which key field separates each other pair.
1. **(check) The cap and the partial page.** Explain why the last prompt token
   must be recomputed on a full hit, what storing partial pages would
   miscompute, and the matched length for a fully cached 512-token prompt at
   $B = 16$.
1. **(derive) Che's approximation and the Zipf set.** Derive Che's
   approximation, compute its request-weighted hit probability for the 64-prompt
   Zipf(1) set at capacity 8, and compare with the top-eight request mass.
1. **(derive) Shared-prefix blocks and reads.** Derive blocks and bytes for $n$
   samples with a shared prefix against $n$ independent rows, and evaluate at
   $n = 8$, $P = 512$, $T = 128$, $B = 16$.
1. **(measure) Page sizes on the Mooncake excerpt.** Measure hit rate at page
   sizes 1, 16 and 64 and explain why page size 1 reports higher hits.
1. **(measure) Maximum wait under longest-prefix-match.** Measure maximum wait
   against the aging parameter with hit rate on the same axes; find where
   maximum wait approaches the first-come-first-served arm's.
1. **(open) Through a tool call.** Build a multi-turn agent arm with random
   tool-call delays and find the delay at which keeping the cache stops paying.
1. **(check) Forked samples.** For $n = 2$, $P = 512$, $T = 128$, $B = 16$,
   compute blocks with and without copy-on-write and prefill tokens saved.
