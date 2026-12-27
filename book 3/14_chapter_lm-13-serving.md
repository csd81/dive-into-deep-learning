# Serving Systems <a id="chap_lm_serving" name="chap_lm_serving"></a>

## Table of Contents

- [Resources and Further Reading](#resources-and-further-reading)
- [Workloads and Service Objectives](#sec_lm_serving_workloads)
- [Continuous Batching and Chunked Prefill](#sec_lm_continuous_batching)
- [Paged KV Memory](#sec_lm_paged_kv)
- [Prefix Caching and Shared-Prefix Workloads](#sec_lm_prefix_caching)
- [Scheduling under Overload](#sec_lm_overload_scheduling)
- [KV-Cache Offload, Stores and Prefix-Aware Routing](#sec_lm_kv_stores)
- [Tensor and Expert Parallelism for Serving](#sec_lm_distributed_serving)
- [Prefill and Decode Disaggregation](#sec_lm_disaggregation)
- [Serving Many Adapters](#sec_lm_multi_model_serving)

The reader has [A Fast Decoder on One GPU](13_chapter_lm-12-inference.md#sec_lm_fast_decoder)'s decoder, which answers one request near the bandwidth bound. A service never sees one request: it sees an arrival process, a mix of prompt and output lengths, a latency contract, and a hundred users who are each waiting. This chapter builds the mechanisms inside a serving engine, each with an invariant a test can check and a measurement against a reference server, from the contract a service makes to the layouts that spread one model over a node.

## Resources and Further Reading <a id="resources-and-further-reading" name="resources-and-further-reading"></a>

The resources below accompany the sections of this chapter, and each names
the section it goes with. All are freely accessible online. If you read only
three, read *Inside vLLM: Anatomy of a High-Throughput LLM Inference System*,
Harchol-Balter's *Performance Modeling and Design of Computer Systems* and the
vLLM documentation. Between them they cover the engine loop, the queueing
models behind service objectives, and the design pages of a production engine.
The chapter has no notebook of further reading.

**Courses**

- [CMU 11-868 LLM Systems](https://llmsystem.github.io/llmsystem2026spring/) covers Orca and SGLang, PagedAttention and vLLM, disaggregated prefill and decode, and KV-cache stores; the [CMU 11-968 LLM Systems syllabus](https://www.cmu.edu/online/welcome/pdfs/11968-llm-systems-syllabus-f25.pdf) gives the serving checklist, and [UC Berkeley, Scalable AI](https://scalable-ai.eecs.berkeley.edu/) covers engines, KV-cache management and scheduling at lecture depth.
- The [ICML 2024 tutorial](https://icml.cc/virtual/2024/tutorial/35229) and the [EMNLP 2025 efficient inference tutorial](https://aclanthology.org/2025.emnlp-tutorials.1/) give the algorithm-to-system map and a second taxonomy that checks the chapter's coverage.

**Engines and production systems**

- [Inside vLLM: Anatomy of a High-Throughput LLM Inference System](https://blog.vllm.ai/2025/09/05/anatomy-of-vllm.html) describes the engine loop, scheduler, KV-cache manager and block pool of the V1 architecture, the design that [Continuous Batching and Chunked Prefill](#sec_lm_continuous_batching) mirrors, and [vLLM V1](https://vllm.ai/blog/2025-01-27-v1-alpha-release) describes the asynchronous scheduling.
- The [vLLM documentation](https://docs.vllm.ai/) and [SGLang documentation](https://docs.sglang.io/) hold the design pages cited per section: paged attention, automatic prefix caching, hybrid KV cache manager, batch invariance, expert-parallel deployment, disaggregated prefilling, HiCache and PD disaggregation.
- LMSYS, [Deploying DeepSeek with PD Disaggregation and Large-Scale Expert Parallelism](https://lmsys.org/blog/2025-05-05-large-scale-ep/), and DeepSeek's [DeepSeek-V3/R1 Inference System Overview](https://github.com/deepseek-ai/open-infra-index/blob/main/202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md) are the production argument for wide expert parallelism and disaggregation in [Tensor and Expert Parallelism for Serving](#sec_lm_distributed_serving) and [Prefill and Decode Disaggregation](#sec_lm_disaggregation).

**Performance modelling and arithmetic**

- Harchol-Balter's [Performance Modeling and Design of Computer Systems](https://www.cs.cmu.edu/~harchol/PerformanceModeling/book.html) gives Little's law, the Pollaczek-Khinchine formula and open against closed systems for [Workloads and Service Objectives](#sec_lm_serving_workloads) and [Scheduling under Overload](#sec_lm_overload_scheduling).
- Alex Smola's [Efficiency in LLMs](https://alex.smola.org/posts/45-mlss-efficiency/) gives the compute, bandwidth and capacity bounds and the copy-against-recompute argument of [Scheduling under Overload](#sec_lm_overload_scheduling) and [KV-Cache Offload, Stores and Prefix-Aware Routing](#sec_lm_kv_stores).
- [How To Scale Your Model, All About Transformer Inference](https://jax-ml.github.io/scaling-book/inference/) gives the step-time algebra of [Tensor and Expert Parallelism for Serving](#sec_lm_distributed_serving); borrow its derivations, not its JAX code.

## Workloads and Service Objectives <a id="sec_lm_serving_workloads" name="sec_lm_serving_workloads"></a>

The reader sends two requests to the decoder of
[A Fast Decoder on One GPU](13_chapter_lm-12-inference.md#sec_lm_fast_decoder)
and the second waits; with ten clients the waiting dominates the time the GPU
spends computing. The opening cell replays the same 200 requests against the
same vLLM server three ways — one at a time, closed loop with 32 clients, and
open loop at the trace's arrival rate — and prints three different "performance
numbers" for one server. One at a time reports a latency and a token rate for a
single stream; the 32 closed-loop clients report the highest throughput and a
latency that is mostly each client's share of the queue; the open-loop replay
reports a tail that neither of the other two saw, because the closed loop
slowed its own arrivals during the stalls it could not see. A serving system is
judged not by a single number but by how many requests per second it serves
within a latency contract, and by the shape of the curve as the offered load
rises. The questions of this section are which number a service should promise
and where the knee of the latency curve comes from; the closing question is how
to keep the knee away.

### What a Request Experiences <a id="serve-request" name="serve-request"></a>

A request arrives, waits in a queue, runs its prefill, receives its first
token, then decodes one token per step until the last token. Time to first
token (TTFT) covers arrival through prefill; time per output token (TPOT), or
inter-token latency, covers the decode steps; end-to-end latency is the sum of
queueing, prefill and all the decode steps; throughput is completed requests
per second. Client-observed timestamps include network and client overhead;
server-measured timestamps do not, so the two differ and the difference is
itself measured. The metric definitions are those of
[Model Serving](37_chapter_appendix-tools-for-deep-learning.md#sec_model_serving)
and are restated here in one paragraph.

| metric | starts | ends | what it includes |
|---|---|---|---|
| queueing time | intended send time | request admitted to a step | client and network delay, waiting for a slot and for cache room |
| time to first token | intended send time | first streamed token | queueing, prompt transfer, prefill, the first sampling step |
| time per output token | first token | next token, averaged over outputs | one decode step per token, plus any stall between them |
| end-to-end latency | intended send time | last token | queueing, prefill and every decode step |
| throughput | first request sent | last token of the run | completed requests per second, and tokens per second |
| goodput | intended send time | last token | the rate of requests that met both objectives |

A service objective is a pair of limits, one on time to first token and one on
time per output token, and **goodput** is the rate at which requests meet both.
The chapter's goodput counts a request as good when it meets both limits; the
headline objective requires at least 90% of requests to do so. Percentiles are
reported with intervals over seeds and trace windows, never as bare means, and
every latency is measured from the request's intended send time rather than
from when the server happened to accept it — otherwise a stalled server looks
fast because it never saw the requests it fell behind on. A request's phases
are the records `d2l.ServeRequest` carries: the intended send time, the time
the server accepted it, the time the first token streamed, the timestamp of
each later token and the end. The notebook's report separates client-observed
from server-measured latency on every row, so the network's share of a small
objective is visible rather than folded into the server's number.

The pair of limits is not an arbitrary choice: a long prompt spends its time
in queueing and prefill and shows up in time to first token, a long output in
decode steps and shows up in time per output token. A single limit on
end-to-end latency lets a server trade one for the other, and a single limit
on throughput says nothing about either. The two limits define goodput as an
intersection, and the headline objective counts a request as good only when
both clocks are inside the limits for at least 90% of requests. The section
reports the curve at half, one and twice the scale because the knee moves with
the objective.

### Workloads and Arrival Processes <a id="serve-workloads" name="serve-workloads"></a>

A server's curve depends on what arrives and in what shape. Arrivals are
modelled as Poisson processes, where the count in a fixed window has variance
equal to its mean, or as Gamma renewal processes, whose coefficient of
variation between 0 and 1 sets the burstiness; a trace-driven stream rescaled
to a different rate keeps the burstiness of the original. The length
distributions of prompts and outputs come from real traces: conversation
traffic has many short prompts and short outputs, code traffic has long prompts
and short outputs, and agent traffic combines long prompts with repeated
context. The ratio of prefill tokens to decode tokens is the number that
decides which mechanism matters: a trace that is mostly prefill is a
compute-bound problem, one that is mostly decode is bandwidth- and
capacity-bound. The tables of the notebook carry the sources, sizes and mean
lengths of the traces, and the Azure 2023 conversation trace is clipped to
prompts of at most 2,048 tokens and outputs of at most 128.

A Poisson process is the memoryless benchmark, not a description of a real
server's traffic. Its count in a window of length $t$ has mean and variance
both equal to $\lambda t$, so the ratio of variance to mean — the **index of
dispersion** — is one; a bursty stream has an index above one because arrivals
cluster, and a regular stream has one below. A Gamma renewal process with
interarrival shape $k$ has coefficient of variation $c_a = 1/\sqrt{k}$, so
$k = 1$ is Poisson, larger $k$ is more regular, and the coefficient of
variation of the arrival process enters every queueing approximation below. A
real trace rescaled to a new mean rate preserves its own index of dispersion:
the notebook prints the counts per ten-second bin for the Azure trace and for a
Poisson process at the same mean rate beside each other, and the Azure trace's
counts are overdispersed. The other shape that matters is the long-range
correlation of bursts — arrivals cluster over minutes as well as seconds — and
the section's Gamma model does not carry it; that gap is named again under
limits.

The length distribution matters as much as the arrival times. A prompt and an
output have different costs: prompt tokens are processed in parallel in a
prefill pass whose arithmetic is compute-bound, while output tokens are
decoded one step at a time and read the weights and cache at every token. The
ratio that the notebook reports for each trace is the mean prompt tokens over
the mean output tokens per request, and it sets which parts of the engine a
workload stresses. A conversation trace clipped to prompts of at most 2,048
tokens and outputs of at most 128 is a prefill-heavy stream: its mean prompt is
several hundred tokens against a mean output of a few dozen, so queueing and
time to first token dominate the contract and the decode steps are short. A
code trace has longer prompts and shorter outputs still, and is the workload of
[Prefill and Decode Disaggregation](#sec_lm_disaggregation).
An agent trace re-sends a context that grows by each tool call, so its prompts
are long, its output is short and its repeats make the prefix cache of
[Prefix Caching and Shared-Prefix Workloads](#sec_lm_prefix_caching)
matter. A chat trace with long outputs is the decode-heavy relative, and the
batch-size and capacity questions of
[Continuous Batching and Chunked Prefill](#sec_lm_continuous_batching)
dominate it. The traces are described with their sizes and means in
[The Traces and Their Length Distributions](#serve-traces).

The difference between an open and a closed loop is the first trap of every
serving measurement. An open-loop client sends each request at its intended
time whether or not earlier requests have finished, so a slow server produces
queueing delay; a closed-loop client has $N$ clients each sending its next
request only after its previous one completes, so a slow server simply reduces
the arrival rate and hides its own overload. Coordinated omission is the
resulting lie: a naive closed loop sends nothing during a stall and computes
percentiles only from the requests that got through, which
[Open Loop against Closed Loop](#serve-loops) derives and demos.

### A Load Generator <a id="serve-client" name="serve-client"></a>

The book's load generator is an open-loop asynchronous client. Requests are
scheduled at their intended send times, streamed back one token at a time so
each token's timestamp is recorded, and reported by `d2l.latency_report` per
row of the sweep. A null server that returns immediately bounds what the client
itself costs; if the client's overhead approaches the latencies being measured,
the answer is to pin client and server to different cores, not to subtract a
constant. The generator is cross-checked against vLLM's own `vllm bench serve`
so that the numbers are not an artifact of one client. For a closed-loop
comparison, Little's law in the form

$$N = X(R + Z)$$

relates the $N$ clients to throughput $X$, response time $R$ and think time $Z$.
The engines' stream interval is set to one token, `ignore_eos` and a minimum
length force outputs to match the trace, warm-up requests are discarded and
counted, and prefix caching stays off while synthetic prompts would otherwise
repeat.

The generator's data path is deliberately thin. A trace is a list of
`d2l.ServeRequest` records with a prompt id, a prompt length, an output length
and an intended send time; `d2l.load_trace` reads a committed trace file or
synthesizes a stream from its length histogram, and `d2l.replay` walks the list
in send-time order. At each intended send time the client starts an
asynchronous HTTP request through `d2l.serve_http` and moves on without waiting
for the response; each streamed token carries a client timestamp taken when it
arrives, and `d2l.latency_report` joins those timestamps to the request's
intended send time to produce time to first token, per-token gaps and the
end-to-end time. Because no request blocks the generator, the number of
in-flight requests at a steady load equals the arrival rate times the latency
by Little's law, and the generator's connection limit must exceed that product
or the client becomes the bottleneck it is trying to measure.

The client's own cost is the first calibration. A null server answers every
request with a fixed short reply; the difference between the intended send time
and the first byte is the client-plus-network floor, and it is reported beside
every sweep row. When that floor is a noticeable fraction of the objective —
which happens when the objective is scaled from an idle measurement that itself
includes the floor — the notebook pins client and server to different cores and
repeats the null-server measurement, rather than subtracting a constant from
each latency, because subtracting a constant would hide the tail's queueing.
The cross-check against `vllm bench serve` runs the same trace and the same
arrival rate through the reference tool and compares the reported percentiles;
the two clients agree within their seed intervals, and the residual difference
is attributed to the reference tool's own streaming granularity rather than to
the server.

Two settings are part of the measurement rather than of the server. Engines
may stream at intervals longer than one token, which coarsens time per output
token and makes the observed first token later; the notebook sets the stream
interval to one token for both the book's server and vLLM. The engines also
stop at their end-of-sequence token, while a trace's output lengths are
intended counts; `ignore_eos` and a minimum length force both systems to emit
the trace's number of tokens, and the settings are reported because a server
without them would finish shorter outputs earlier and look faster. Warm-up
requests are sent before the measured window, discarded from the curve and
counted in the report, since the first requests pay graph capture and
autotuning. Prefix caching is switched off in this chapter's first sweep
because synthetic prompts drawn from the same corpus would otherwise repeat,
and turning it on is the subject of
[Prefix Caching and Shared-Prefix Workloads](#sec_lm_prefix_caching).

### Queueing Models and the Knee <a id="serve-queue" name="serve-queue"></a>

Little's law, $L = \lambda W$, is exact and assumption-free: the mean number of
requests in the system equals the arrival rate times the mean time in the
system. It says where the queue is but not how it grows, which needs a service
distribution. For a single server with arrival rate $\lambda$, mean service
time $\mathbb{E}[S]$ and utilization $\rho = \lambda \mathbb{E}[S] \lt 1$, the
Pollaczek-Khinchine formula gives the mean wait from residual life,

$$W\_q = \frac{\lambda \mathbb{E}[S^2]}{2(1 - \rho)}.$$

With exponential service of mean one second and $\rho = 0.8$, the mean wait is
$0.8 / (2 \cdot 0.2) = 4$ seconds; deterministic service halves it to 2 seconds,
because $\mathbb{E}[S^2]$ falls from $2$ to $1$ at the same mean. The wait
diverges as $1/(1 - \rho)$: the knee is not where the GPU is busy, it is where
the queue's utilization approaches one.

Little's law is proved by counting: between time zero and a long horizon $T$,
the number of requests that have arrived is $\lambda T$ and each spends time
$W$ in the system, so the area under the number-in-system curve is both
$\lambda T W$ and $L T$, and dividing by $T$ gives the identity. It holds for
any arrival and service distributions and for any discipline, which is why it
is the first check on every measurement: the mean batch measured from the
server's scheduler and the ratio of throughput to mean latency must agree. The
Pollaczek-Khinchine formula is the same law applied to the waiting line of an
$M/G/1$ queue: a waiting request sees the residual service of the request in
front of it, whose mean is $\mathbb{E}[S^2]/(2\mathbb{E}[S])$, and the number
of requests it must wait behind has mean $\rho/(1 - \rho)$; multiplying the
two gives the formula above, and
[Deriving the Residual Life](#serve-pk-detail) writes the renewal argument out.
Kingman's approximation extends the same shape to arrivals that are not
Poisson: for a $G/G/1$ queue with arrival coefficient of variation $c_a$ and
service coefficient of variation $c_s$,

$$W\_q \approx \frac{\rho}{1 - \rho}\\,\frac{c_a^2 + c_s^2}{2}\\,\mathbb{E}[S],$$

which reduces to the Pollaczek-Khinchine form when $c_a = 1$ (exponential
interarrivals). A Gamma arrival stream with shape $k$ has $c_a^2 = 1/k$, so the
approximation predicts how much the wait grows as the same mean arrival rate
becomes burstier — and the exercise sweeps the coefficient of variation and
compares the ordering with the measured percentiles.

A batch server adds formation wait and a completion barrier. Static batching
waits until $B$ requests have arrived, then serves them together; the service
time of a batch is the maximum of $B$ service times, about $H\_B \mathbb{E}[S]$
for exponential lengths, where $H\_B$ is the $B$-th harmonic number. Its
maximum throughput is $B / \mathbb{E}[S\_B]$, and the average request pays the
formation wait even when the server is lightly loaded, which is why static
batching has the worse median time to first token at low load and saturates
earlier than a good engine by about $\mathbb{E}[\max\_B n]/\mathbb{E}[n]$. An
iteration-level engine's capacity instead grows with the batch until the
roofline's arithmetic term takes over; the load-dependent birth-death model of
the notebook captures that growth, the flat region before the ridge, and the
offered load at which the batch limit is hit 1% of the time. A discrete-event
simulation of the same batching checks the model against simulated waits.

The partition of latency between the wait and the service is what the curve of
a sweep shows. At low offered load a request arrives to an idle server and its
latency is its service time, so the latency curve is flat; as the load rises
the queue's utilization $\rho$ rises and the wait term of the formula grows,
first gently and then sharply as $\rho$ approaches one. Past the point where
the arrival rate equals the server's capacity the throughput curve is flat —
the server is working as fast as it can — while the waiting line grows without
bound and the latency curve rises with the length of the run. That is the shape
of the knee: not a point of failure but a change of regime, from a system whose
latency is set by service to a system whose latency is set by the backlog. The
batch limit and the token budget of an iteration-level engine move the knee by
giving the scheduler a second resource to exhaust — the number of active
sequences, or the prefill tokens a step can absorb — and the birth-death model
adds that second state so that the simulated curve bends where the measured one
does.

### Energy and Cost per Token <a id="serve-energy" name="serve-energy"></a>

The GPU's power is sampled every 100 ms during a load sweep when no other
process shares the card, and energy per output token is power divided by token
rate. It falls with load until the knee, because a busy GPU amortizes its own
leakage and idle power over more tokens, and rises little after the knee; the
sweep measures that shape rather than assuming it. The cost per million tokens
is the hardware chapter's arithmetic with this energy and the rental or
amortized price, linked to
[Cloud Computing](37_chapter_appendix-tools-for-deep-learning.md#sec_cloud_instances);
the host's power is not counted, and `nvidia-smi --query-gpu=power.draw` reports
per GPU, so a co-tenant notebook contaminates the sample and the energy column
falls back to a committed run when the slot is not alone.

The power figure is a measured draw, not the card's rated power. The hardware
chapter's treatment of [Energy per Token](06_chapter_lm-05-hardware.md#subsec_lm_hw_energy_token)
gives the decomposition into leakage, static clock power and dynamic power and
the arithmetic that turns a draw into joules per token; this section's sweep
takes a draw every 100 ms and is the serving-side measurement of the same
quantity. At low load the card is mostly idle and each token is charged the
idle power that the step's duration spans; as the batch fills, the same idle
power is divided over more tokens and joules per output token falls. Past the
knee the token rate stops rising while the draw stays near the card's power
limit, so the energy per token is flat or rises slightly. The cost per million
tokens then combines the energy with a price from
[Cost per Token](06_chapter_lm-05-hardware.md#subsec_lm_hw_cost) and the rental
or amortized price of
[Cloud Computing](37_chapter_appendix-tools-for-deep-learning.md#sec_cloud_instances);
the host's memory, CPU and network power are outside the column, and the
notebook says so beside the table rather than quoting a total cost per million
tokens as if it were a total cost. A co-tenant process on the card raises the
draw and lowers the token rate at once, so the sample is kept only when
`nvidia-smi` shows the card to the notebook alone; otherwise the row is filled
from the committed artifact and labelled as that artifact's host.

One paragraph on exported graphs belongs here because an engine's step is what
it replays: a compiled graph exported through `torch.export`, ONNX or
TensorRT-LLM is the artifact that the production engine runs, and it is the
serving form of the graphs of 12.1. The usage of these tools is left to
[Model Serving](37_chapter_appendix-tools-for-deep-learning.md#sec_model_serving).
The distinction that matters for the curves of this section is that the graph
is captured once and replayed for every step, so its capture cost is paid by
the warm-up requests and its replay cost is in every steady-state step; a
server that reports its throughput without discarding the capture time would
charge the first request for the whole run.

### What the Notebook Measures <a id="serve-notebook" name="serve-notebook"></a>

The notebook asks at what offered load the 99th-percentile time to first token
crosses the objective for static batching and for a reference server, and
whether the knee sits where the queueing model puts it. The model is
Qwen3-0.6B; the trace is the Azure 2023 conversation trace clipped to prompts
of at most 2,048 tokens and outputs of at most 128. It compares
`d2l.StaticBatchServer(batch_size=8)` over `FastGenerator` behind
`d2l.serve_http` with vLLM, prefix caching off and memory capped below 14 GiB.
`StaticBatchServer` drives prefill and `decode_step` once per token to
timestamp each token, so its per-step overhead is higher than `generate`'s, and
the notebook measures and states that overhead rather than letting it pass as a
property of static batching.

The workload cells print the length histograms of the traces and the counts per
ten-second bin for a Poisson process against the Azure trace at the same mean
rate, with the index of dispersion measuring the burstiness. The closed-loop
law $N = X(R + Z)$ is checked on the same generator, and a `queue_sim`
demonstration shows coordinated omission by stalling a closed loop. The
queueing checks compare simulated mean wait against the predicted $W\_q$ over
$\rho$ for exponential, deterministic and lognormal service, and check the
birth-death model against a discrete-event simulation of iteration-level
batching.

The sweep finds each system's saturation rate with a closed-loop probe, then
offers open-loop loads from 0.2 to 1.3 times vLLM's saturation for 30 seconds
of arrivals plus a drain, with three seeds from three trace windows. The
objectives are scaled from idle measurements on the system under test at zero
load: `slo_ttft = max(0.25 s, 5 × idle)` and `slo_tpot = 3 × idle`, also
reported at half and double that scale. GPU power is sampled during each load
only when `nvidia-smi` shows no other process, otherwise the energy column
comes from the committed artifact.

The notebook's cells are ordered so that each one is a prerequisite of the next.
The opening cell runs the 200-request replay three ways against the running
server and prints the three numbers with the request table behind them. The
workload cell prints each trace's length histogram and the dispersion index of
its arrival counts against a Poisson stream at the same mean rate. The
closed-loop cell checks $N = X(R + Z)$ on the generator and runs the
`queue_sim` stall that shows coordinated omission. The queueing cell overlays
simulated mean waits on the Pollaczek-Khinchine prediction over $\rho$ for
exponential, deterministic and lognormal service, and overlays the birth-death
model on a discrete-event simulation of iteration-level batching at each batch
limit. The sweep cell is the main measurement: six to eleven offered loads per
system at three seeds, with time to first token, time per output token,
throughput, goodput and the fraction of requests meeting both objectives
reported as percentiles with intervals. The energy cell samples power during
the sweep when the card is alone and joins the draw to the token rate; the
figure slots print the curve of joules per output token against offered load.
Each cell returns a table or a frame that the artifact records, so a claim
below is attached to the row that produced it.

The claims that survive the noise are five: both systems have a flat region and
a knee near their predicted capacity, static at $B/\mathbb{E}[S\_B]$ and vLLM at
its measured maximum; static batching has the worse median time to first token
at low load from its formation wait and saturates earlier by about
$\mathbb{E}[\max\_B n]/\mathbb{E}[n]$; past the knee throughput stays high
while goodput collapses; joules per output token fall with load until the knee
and rise little after, as measured; and per-request paired differences between
the two systems at equal seed and load are stated only when the interval
excludes zero and exceeds the seed spread.

### The Three Numbers and the Contract <a id="serve-contract" name="serve-contract"></a>

The opening cell's three replays differ in what they hold fixed. The sequential
replay holds concurrency fixed at one request, so it measures the service time
of a single stream and reports the token rate that
[A Fast Decoder on One GPU](13_chapter_lm-12-inference.md#sec_lm_fast_decoder)
raises; there is no queue, so every latency it prints is a service time and the
tail is the tail of prefill and decode, not of waiting. The closed-loop replay
holds the number of clients fixed at 32, so it measures how much work the
server can carry when each client immediately sends its next request on
completion; by Little's law the throughput it reports is $N / (R + Z)$ with
zero think time, so a server that slows down cuts its own arrival rate and the
replay sits at the throughput the server is willing to give rather than at the
load an operator offered. The open-loop replay holds the arrival process fixed
at the trace's rate, so the server's slowdown becomes queueing delay; it
reports the tail that the closed loop omitted, and its upper loads sit past
saturation where the closed loop cannot go.

| replay | held fixed | reports | hides |
|---|---|---|---|
| sequential | concurrency one | single-stream service time and token rate | any batching or queueing |
| closed loop, 32 clients | 32 clients with zero think time | achievable throughput and per-client latency under it | stalls and overload, because arrivals pause during them |
| open loop at the trace rate | arrival times and lengths | queueing delay and tail at a stated offered load | little; needs enough in-flight connections and a client below the latency measured |

What a service promises is a contract on the open-loop curve, not a number from
either of the other two replays. The contract this chapter uses is the pair of
limits on time to first token and time per output token defined above, with
goodput as the rate of requests inside both and the headline objective counting
a request as good only if it meets both for at least 90% of the arrival
process. A request that fails its time to first token limit because it waited in
the queue is a different failure from one that fails its time per output token
limit because its decode steps were slowed by a long prefill chunk; the pair
distinguishes the two and the later sections of the chapter attack them
separately. The objectives are scaled from an idle measurement of the system
under test at zero load rather than set as a single table-wide number, so that
a host whose eager loop is slower than another host is not judged against a
bound it cannot meet; the three scales — half, one and two — and the reported
fraction of requests inside them make the headline 90% a readable point on a
curve rather than an isolated pass or fail.

A release note that quotes one of the three numbers is not making a contract
claim unless it says which replay produced it: a throughput quoted from a
closed loop at 32 clients is a throughput at the latency the server chose by
slowing the clients, and the same server's open-loop curve may have a tail an
order of magnitude higher. The notebook prints all three replays beside each
other for exactly this reason.

### The Traces and Their Length Distributions <a id="serve-traces" name="serve-traces"></a>

The notebook uses five trace families, each for a different workload shape.
The Azure LLM inference traces of 2023 and 2024 (CC-BY licence) supply
conversation requests whose prompt and output token counts are tokenized with
the Qwen3 tokenizer so that lengths are exact; the 2023 conversation trace is
the one clipped for this section, to prompts of at most 2,048 tokens and
outputs of at most 128, with 200 requests taken for the opening cell. BurstGPT
supplies chat traffic with burstier arrivals. The Mooncake FAST'25 traces
supply conversation, tool-and-agent and synthetic workloads, including block
hash ids that later sections use for prefix sharing; the agent excerpt is the
one whose requests re-send a growing context. ShareGPT contributes token
lengths only, not prompts, and its length distribution is the decode-heavy end
of the chat family.

| trace | what it supplies | clipping | shape |
|---|---|---|---|
| Azure 2023 conversation | prompts and output lengths, arrival times | prompts at most 2,048 tokens, outputs at most 128 | prefill-heavy conversation; mean prompt several hundred tokens against a mean output of a few dozen |
| Azure 2024 conversation | same fields, a newer period | same clipping | conversation with a longer prompt tail |
| BurstGPT | chat prompts and outputs, arrival times | prompts at most 2,048 tokens, outputs at most 128 | bursty arrivals at a similar length mix |
| Mooncake conversation, tool-and-agent, synthetic | prompts, outputs and block hash ids | window as in the excerpt | long prompts and short outputs; agent contexts repeat |
| ShareGPT | token lengths only | prompts at most 2,048 tokens, outputs at most 128 | decode-heavy chat lengths |

The details that a reader needs before reading a curve are the mean and
variance of the prompt length, the mean and variance of the output length, the
ratio of the two and the dispersion of the arrival count. The notebook prints
all five for each clipped trace in the workload cell. The ratio is the one that
decides which later mechanism matters: a prefill-heavy trace spends its server
time in prompt processing and wants chunked prefill or disaggregation, while a
decode-heavy trace spends its time in decode steps and wants continuous
batching and cache capacity. The variances enter the queueing approximations
through $c_s$ and the static-batch formula through $\mathbb{E}[\max\_B n]$, so a
trace whose output lengths are heavy-tailed has a worse formation wait than its
mean would suggest. The clipped trace's output is capped at 128 tokens, which
keeps the opening cell short and makes the replay comparable across systems;
the cap is part of the workload definition and is stated with every curve,
because a trace that generates to completion would have a much longer decode
tail and a different knee.

The traces are read with a fixed seed and a fixed window. `d2l.load_trace`
selects a window of the trace, scales its arrival times to the requested mean
rate where the sweep needs a rate other than the trace's own, and pairs every
request with a prompt drawn from a seeded window of the book corpus tokenized by
the Qwen3 tokenizer so that the prompt text and token count are reproducible.
The seeds are in the artifact; recomputing a curve requires the same seed, the
same window and the same tokenizer, which is why the artifact records all
three. Trace licensing is checked before an excerpt is committed: the Azure
traces are CC-BY, BurstGPT's licence is read from its repository, and the
ShareGPT lengths are used without committing prompt text.

### Open Loop against Closed Loop <a id="serve-loops" name="serve-loops"></a>

The two loops answer two different questions and a measurement must say which.
In a closed loop with $N$ clients and think time $Z$, each client's next request
waits until its previous one finishes, so Little's law gives $N = X(R + Z)$,
or $X = N/(R + Z)$ and $R = N/X - Z$, with $X$ the rate the server actually
serves. With $Z = 0$, $R = N/X$: the
latency per request is the number of clients divided by the throughput, and
raising $N$ raises throughput only until the server's capacity is reached,
after which every extra client adds waiting time with no extra throughput. That
is why a closed-loop probe is the right way to find a server's saturation rate
— keep adding clients and watch where $X$ stops rising — and why it is the
wrong way to measure a tail: the loop never offers more than the server can
serve.

An open-loop client sends each request at its intended time regardless of the
fate of earlier requests. The arrival rate is the operator's choice, the
number in flight is $\lambda$ times the latency by Little's law, and once
$\lambda$ exceeds the server's capacity the excess queues and the latency grows
with the length of the run: at $\lambda$ above capacity the queue grows at the
difference between arrival and service rates, so a 30-second run at a rate
above capacity ends with a tail that is a property of the run's length as much
as of the server. The open-loop sweep therefore brackets saturation rather than
running far past it — the section's loads run from 0.2 to 1.3 times vLLM's
saturation — and any point past saturation is read as a statement about the
run, not about a steady state. Coordinated omission is the failure of a client
that hides the queue: a stall of two seconds pauses a closed loop's arrivals
for the same two seconds, so the requests that would have waited the stall out
never enter the percentiles; an open-loop client queued requests during the
stall and its tail records them.

The closed-loop law with a stall is easy to compute and the notebook runs it as
the demonstration. Take 64 clients, zero think time, 2,000 output tokens per
second on 200-token outputs: $X = 10$ requests per second and
$R = N/X = 6.4$ seconds. Halving the clients leaves $X$ unchanged and gives
$R = 3.2$ seconds. An open-loop client at 12 requests per second to the same
10-request-per-second server adds 2 requests per second to the queue; after 30
seconds 60 requests wait, 6 seconds of wait by Little's law. A stall of two
seconds makes the closed-loop request in flight pay it while requests arriving
during the stall are never sent; the open-loop client sends them and they pay
it too. The `queue_sim` demonstration prints both tails; the worked case of
[Worked Cases](#serve-worked) gives the numbers.

The notebook's main sweep uses both loops for their proper jobs. A closed-loop
probe with increasing client count finds each system's saturation rate; the
open-loop sweep then runs 0.2 to 1.3 times vLLM's saturation for 30 seconds of
arrivals plus a drain, with three seeds from three trace windows, and reports
percentiles per load. The saturation probe's output is a row in the artifact
beside the sweep, and the sweep's "0.2 to 1.3" is relative to the probe's
measured rate, not to a rating printed on the box.

### Deriving the Residual Life <a id="serve-pk-detail" name="serve-pk-detail"></a>

The residual life is the expected time from a random arrival to the next
completion, given that the server is busy. It is longer than half of a service
time because an arrival is more likely to fall inside a long service than a
short one; the size-biased distribution of the interval it lands in has mean
$\mathbb{E}[S^2]/\mathbb{E}[S]$, and the arrival on average lands at its
midpoint, so the residual life is

$$\mathbb{E}[R\_e] = \frac{\mathbb{E}[S^2]}{2\\,\mathbb{E}[S]}.$$

The renewal-reward proof considers one service interval of length $S$; the area
under the residual-life curve over that interval is $S^2/2$, and dividing the
long-run average area by the long-run average time per renewal,
$\mathbb{E}[S]$, gives the formula. It is exact for any service distribution
and does not require exponential service. An exponential service time of mean
$m$ has $\mathbb{E}[S^2] = 2 m^2$, so $R\_e = 2 m^2 / (2 m) = m$, the
memoryless value; a deterministic service of length $m$ has
$\mathbb{E}[S^2] = m^2$, so $R\_e = m/2$. For exponential service of mean one
second the residual life is one second and for deterministic service it is
half a second, which is why the deterministic queue's mean wait is half the
exponential queue's at the same utilization.

The Pollaczek-Khinchine formula follows from the residual life and Little's
law. A request arrives to a queue with mean utilization $\rho$; the number of
requests it finds in service is one with probability $\rho$ and the wait it
must serve behind each waiting request is a service time plus the work of the
requests ahead of it. The standard derivation writes the mean number waiting as
$\rho/(1 - \rho)$ and multiplies by the mean residual life, giving
$W\_q = \rho R\_e / (1 - \rho) = \lambda \mathbb{E}[S^2]/(2(1 - \rho))$. At
$\rho = 0.8$ the factor $\rho/(1 - \rho)$ is four, so exponential service of
mean one second gives $4 \times 1 = 4$ seconds and deterministic service gives
$4 \times 0.5 = 2$ seconds. The approximation for non-Poisson arrivals,
Kingman's formula, replaces the residual-life factor by
$(c_a^2 + c_s^2)/2 \cdot \mathbb{E}[S]$; for exponential arrivals and
exponential service both coefficients are one and it agrees with the exact
formula, for deterministic arrivals and service it gives
$(\rho/(1-\rho)) \cdot \mathbb{E}[S]$, the $M/D/1$ wait's leading order. The
exercise on bursty arrivals computes the Gamma arrival stream's $c_a^2 = 1/k$
and checks the ordering the approximation predicts against the measured
percentiles.

### The Flat Region and the Batch Limit <a id="serve-flat" name="serve-flat"></a>

The load-dependent birth-death model turns the step-time model of the hardware
chapter into a queueing curve for an iteration-level engine. Let $n$ be the
number of requests active on the engine, $\lambda$ the arrival rate of new
requests, and $t(n)$ the mean time a request spends on the engine when $n$
share it. In the simplest reading each active request leaves at an aggregate
rate $\mu\_n = n / t(n)$ — every request is served in parallel by the same
step — so the birth rate is $\lambda$ and the death rate in state $n$ is
$\mu\_n$. The stationary distribution of this birth-death chain is

$$\pi\_n \propto \prod\_{j=1}^{n} \frac{\lambda}{\mu\_j},$$

and the mean number active and the mean latency follow from it. If $t(n)$ were
a constant $t\_0$ independent of the batch — the memory term's weight read
dominating a decode step, which is what the flat region means — then
$\mu\_n = n / t\_0$ and the distribution is Poisson with mean $\lambda t\_0$.
The mean latency is then $t\_0$ at every offered load below saturation, so the
latency curve is flat and the mean batch rises in proportion to the load; the
component of the step time that does not depend on the batch is what buys the
flat region.

The batch dependence of the step time ends the flat region at two points. The
hardware chapter's [The Decode Step](06_chapter_lm-05-hardware.md#subsec_lm_hw_decode_step)
writes the step time of a batch of $n$ as

$$t(n) = \max\left(\frac{W + n L k\_{\text{KV}}}{\beta},\\; \frac{2 N n}{\pi}\right) + t\_{\text{ovh}}(n),$$

where the cache term and the arithmetic term both grow with $n$ and
$t\_{\text{ovh}}$ is the per-step host and launch overhead. Substituting that
form into $\mu\_n = n/t(n)$ gives a death rate that is $n/t\_0$ only while the
cache and arithmetic terms are small against the weight term; once they grow,
the death rate per request falls and the throughput curve bends toward its
denominator's limit. The engine's scheduler also caps the batch at
$B\_{\max}$ active sequences: a request that arrives when the batch is full
waits for a slot rather than joining the step. The birth-death chain then has
a reflecting boundary at $B\_{\max}$, and the offered load at which the limit
binds 1% of the time is the $\lambda$ for which the uncapped chain's
stationary probability of $n \ge B\_{\max}$ is 0.01. In the flat region the
chain is Poisson with mean $m = \lambda t\_0$, and solving
$P(n \ge B\_{\max}) = 0.01$ for the Poisson mean gives $m = 20.3$ for
$B\_{\max} = 32$ and $m = 46.9$ for $B\_{\max} = 64$; the normal approximation
$B\_{\max} - 2.326\sqrt{B\_{\max}}$ underestimates the mean slightly because of
the Poisson's right skew. The offered load that fills the engine to that mean
is $\lambda = m/t\_0$, so doubling the batch limit moves the one-percent point
from about $20/t\_0$ to about $47/t\_0$, a factor of about 2.3 — the sense in
which the batch limit is a capacity knob in the flat region and not only a
memory knob.

The model is checked against a discrete-event simulation of iteration-level
batching rather than against the live server, because the simulation shares
the step-time formula exactly and isolates the queueing approximation. The
notebook compares simulated mean wait against the birth-death stationary mean
over offered loads for batch limits 8, 32 and 128, and marks the flat region
as the loads where the mean latency stays within a small band of $t\_0$; the
live curves then show the same bend at the load the model predicts and the
differences are attributed to the real step's composition dependence, which is
the subject of
[Continuous Batching and Chunked Prefill](#sec_lm_continuous_batching).

### Worked Cases: The Three Replays, the Residual Life and the Batch Limit <a id="serve-worked" name="serve-worked"></a>

**The closed loop and the queue.** Take 64 closed-loop clients with zero think
time against a server that completes 2,000 output tokens per second on
200-token outputs. Throughput in requests is $X = 2{,}000/200 = 10$ requests per
second, so by $N = X(R + Z)$ with $Z = 0$ the mean response time is
$R = 64/10 = 6.4$ seconds, of which the 200 output tokens take 6.4 seconds of
residence: an average of 32 ms per output token, the inverse of the per-stream
token rate the closed loop is actually receiving once the queue is included.
Halving the clients to 32 gives $R = 32/10 = 3.2$ seconds because the server's
capacity, not the client count, sets $X$; the throughput stays at 10 requests
per second and the latency halves. An open-loop client at 12 requests per second
against the same 10-request-per-second server arrives 2 requests per second
faster than the server completes them: every second adds 2 requests to the
queue, and after 30 seconds 60 requests wait, which is 6 seconds of mean wait
by Little's law; over the 30 seconds the tail time to first token is the
service time plus a wait that keeps growing, so the run's tail is a statement
about its length. Harmless-looking closed-loop runs with 64 clients therefore
report a latency of 6.4 seconds and a throughput of 10 requests per second;
the same server open-loop at 12 requests per second reports no steady
throughput at all.

**Residual life and the two means.** Exponential service with mean one second
has $\mathbb{E}[S^2] = 2$, so $\mathbb{E}[R\_e] = 2/(2 \cdot 1) = 1$ second; at
$\rho = 0.8$ the Pollaczek-Khinchine wait is
$W\_q = \rho R\_e/(1 - \rho) = 0.8 \cdot 1 / 0.2 = 4$ seconds. Deterministic
service of the same mean has $\mathbb{E}[S^2] = 1$, so $\mathbb{E}[R\_e] = 0.5$
seconds and $W\_q = 0.8 \cdot 0.5/0.2 = 2$ seconds: halving the wait while the
mean service is unchanged. Kingman's approximation replaces the residual-life
term of the exact formula by $(c_a^2 + c_s^2)/2 \cdot \mathbb{E}[S]$: for
exponential arrivals and deterministic service ($c_a^2 = 1$, $c_s = 0$), it
gives $4 \times 0.5 = 2$ seconds at $\rho = 0.8$, agreeing with the exact
$M/D/1$ wait $\lambda \mathbb{E}[S^2]/(2(1 - \rho)) = 0.8/(2 \cdot 0.2) = 2$
seconds. A Gamma renewal stream of shape 2 has $c_a^2 = 1/2$, so with
deterministic service the approximation gives
$4 \times (0.5 + 0)/2 = 1$ second; a burstier stream with $c_a = 2$ gives
$4 \times (4 + 0)/2 = 8$ seconds. The approximation thus predicts the ordering
the exercise measures for arrival coefficients from 0.5 to 4: wait grows with
the arrival variability at a fixed mean rate and utilization, and the
deterministic service of the second case halves the exponential-arrival,
exponential-service wait of the first.

**A static batch of eight.** Static batching of $B = 8$ exponential services of
mean one second has a batch service time equal to the maximum of eight
exponentials, whose mean is the eighth harmonic number $H\_8 = 2.718$ seconds.
Its maximum throughput is $B/\mathbb{E}[S\_B] = 8/2.718 = 2.94$ requests per
second, against one request per second for a single server; the price is that
the batch waits to form. Under Poisson arrivals at rate $\lambda$ the average
request waits for the rest of its batch: the first arrival of a batch waits
for seven more arrivals, the second for six, and so on, so the average
formation wait is $(B - 1)/(2\lambda) = 3.5/\lambda$ seconds — 3.5 seconds at
$\lambda = 1$ per second and 35 seconds at $\lambda = 0.1$ per second, even
though the server is idle most of that time in the second case. The formation
wait is why static batching has the worse median time to first token at low
load; the barrier is why it saturates earlier than an iteration-level engine,
by the factor $\mathbb{E}[\max\_B n]/\mathbb{E}[n] = H\_8 = 2.718$ for
exponential lengths. The iteration-level engine of
[Continuous Batching and Chunked Prefill](#sec_lm_continuous_batching)
removes both: a slot is refilled the step it frees and the batch is not held
for its slowest member.

**The batch limit at one percent.** With the flat-region Poisson chain and a
batch limit of 32, the Poisson mean at which $P(n \ge 32) = 0.01$ is
$m = 20.3$ active requests. The offered load that fills the engine to that
mean is $\lambda = m/t\_0$; with a mean residency $t\_0$ of 128 ms for a
64-token output at a 2 ms decode step, that is about 159 requests per second.
The same calculation for a batch limit of 64 gives $m = 46.9$ and
$\lambda \approx 46.9/0.128 = 366$ requests per second: doubling the limit
moves the one-percent point by a factor of about 2.3, not 2, because the
tail's width grows only as the square root of the mean, so the margin the
limit leaves against the mean is not proportional to the limit.

### The Evaluation Protocol and Artifacts <a id="serve-protocol" name="serve-protocol"></a>

Every point on the curves is produced under one protocol. The host, GPU model
and driver, the pinned vLLM release, the vLLM launch flags (prefix caching off,
memory capped below 14 GiB), the clique of client and server processes, the
trace window, the seed and the scaled objectives are printed at the top of the
notebook and recorded in the artifact. The client's null-server floor is
measured at the start of the session and reported beside every sweep row; if
the floor is a noticeable fraction of the idle objective the client and server
are pinned to different cores and the floor is re-measured before the sweep is
accepted.

The sweep protocol has three parts. A closed-loop probe with increasing client
count finds each system's saturation rate, the rate at which throughput stops
rising with client count; the probe's curve is recorded with the sweep. The
open-loop sweep then offers loads from 0.2 to 1.3 times vLLM's saturation for
30 seconds of arrivals plus a drain long enough to finish the requests already
admitted, with three seeds from three trace windows; each load row reports
time to first token, time per output token, end-to-end latency and goodput as
percentiles with intervals over the seeds. The objectives are scaled from idle
measurements on the system under test at zero load: `slo_ttft = max(0.25 s,
5 × idle)` and `slo_tpot = 3 × idle`, reported at half and double the scale.
Warm-up requests, the graph capture and the autotuning run are discarded from
the steady-state numbers and counted in the report. A request that the server
never admits before the drain is capped is counted as a failed request at its
intended send time, not dropped, so a server that stalls does not improve its
goodput by losing requests.

The artifacts are the rows of `lm-serving-curves-t1` for this section — one
row per system, load, seed and objective scale with the five metrics and their
intervals — the trace histograms and dispersion indices, the saturation-probe
curve, the queueing-check tables, and the energy samples with the card's
co-tenant flag. The committed artifact also carries the host and library
versions and the trace window and seed, and a reader recomputing a row needs
those to match. The energy column is filled from the live sample only when
`nvidia-smi` shows the card alone; otherwise the committed row is used and
labelled. The figures are drawn from the artifact rather than from the live
session, so a figure and a table row can be traced to the same entry.

<!-- Figure slot: fig_lm_serve_timeline: one request's phases and a batch of overlapping requests, client against server clocks. -->
<!-- Figure slot: fig_lm_serve_curves: 50th and 99th percentile time to first token against offered load, the throughput against tail-latency curve, and goodput against offered load. -->
<!-- Figure slot: fig_lm_serve_energy: joules per output token against offered load. -->

### Related Methods and Contrasts <a id="serve-relations" name="serve-relations"></a>

The section's queueing tools are the classical performance-evaluation toolkit
and the contrasts are the places where serving language models departs from
its assumptions. Harchol-Balter's *Performance Modeling and Design of Computer
Systems* gives Little's law, the Pollaczek-Khinchine formula, the residual
life's renewal proof and the open-against-closed distinction restated in this
section. The departure is the service distribution: a decode step's time
depends on the batch's composition — how many rows, how long their contexts,
whether a chunked prefill shares the step — so the service time of one request
is not an i.i.d. draw and the birth-death model's state $n$ is a
simplification. The hardware chapter's
[The Throughput-Interactivity Frontier](06_chapter_lm-05-hardware.md#subsec_lm_hw_frontier)
draws the same trade in the language of cost per token and latency: its frontier
is the roofline of a batched step, while this section's goodput curve is that
frontier after a queue and an objective are placed on it. Its
[Workloads on the Roofline](19_chapter_computational-performance.md#subsec_hw-two-workloads)
and the language-model hardware chapter's
[The Decode Step](06_chapter_lm-05-hardware.md#subsec_lm_hw_decode_step) give the
step-time formula that the flat-region model substitutes into the birth-death
chain.

The serving relatives are the benchmarks and traces from which the workloads
come: Azure's LLM inference traces and the Splitwise analysis of them, BurstGPT
and Mooncake, and `vllm bench serve` as the reference client. The chapter's
reference server is vLLM; SGLang and the other engines are named in later
sections where they have a mechanism the section needs, and the appendix's
[Model Serving](37_chapter_appendix-tools-for-deep-learning.md#sec_model_serving)
is where running an engine as a user and its client contract belong. The
definitions of TTFT, TPOT and throughput are that section's; this section adds
the pair-of-limits contract and the goodput curve. The later sections of the
chapter are the mechanisms that move the curve: continuous batching and
chunked prefill remove the formation wait and the chunk stall, paged memory
and prefix caching raise capacity at fixed memory, overload scheduling chooses
whom the server serves past the knee, and the stores, layouts and
disaggregation move the knee across tiers and GPUs. The single-stream bound of
[A Fast Decoder on One GPU](13_chapter_lm-12-inference.md#sec_lm_fast_decoder)
is the sequential replay's asymptote and the service time of a batch of one.

### Limits of the Evidence <a id="serve-limits" name="serve-limits"></a>

The evidence is one model, one host, one serving stack and a small set of
clipped traces. The model is Qwen3-0.6B; a larger model has a different
service-time distribution, a different decode step and a different ratio of
prefill to decode cost, so the knee's absolute position and the goodput
numbers do not transfer, while the curve's shape and the queueing identities
do. The host is one RTX 4090 of the build box and the vLLM reference is one
pinned release whose kernels and scheduler change the measured curve; another
GPU, another engine version or a shared card changes the numbers, and the
co-tenant rule is part of the protocol. The traces are clipped to prompts of at
most 2,048 tokens and outputs of at most 128 for the sweep, which makes them
shorter and more prefill-heavy than their unclipped originals; the clipping is
part of the workload definition. The arrival models are Poisson and Gamma,
which do not carry long-range dependence, and the trace-driven stream is a
rescaled excerpt rather than a production load generator's full mix.

The queueing checks are simulation checks. The Pollaczek-Khinchine overlays and
the birth-death comparison validate the implementations against an exact or
simulated model on the same service-time assumption; they do not validate the
assumption that a real engine's service time is independent of the rest of the
batch. The live curves then agree with the model's knee to within the seed
interval, and the residual is attributed to the composition dependence rather
than claimed away. The static-batching baseline is the book's `StaticBatchServer`
over `FastGenerator`, whose per-step timestamping overhead is measured and
stated; static batching in a production engine would have a different
overhead, and the comparison with vLLM is a comparison of one reference server
with one textbook baseline. The energy column counts the GPU's draw and not
the host's, the network's or the infrastructure's; it is a lower bound on the
energy per output token, and the cost conversion is the hardware chapter's
arithmetic rather than a total cost of service.

### Open Questions <a id="serve-open" name="serve-open"></a>

**Burstier arrivals than Gamma.** A Gamma stream sets a single coefficient of
variation and no long-range correlation; a production trace has clusters over
seconds and over minutes, and the index of dispersion of its counts grows with
the window length. How much of the gap between the Poisson/Gamma curves and a
real server's tail is the correlation, and which queueing model — a
Markov-modulated arrival process, a self-similar stream, a trace-driven
simulation — predicts the knee of a real trace without being the trace itself,
is not settled by this section's replay.

**What a contract should contain.** The pair of limits on time to first token
and time per output token is the simplest contract that separates the two
phases; a production contract may also bound end-to-end latency, count a
request as good only when both clocks are met at several percentiles, or
weight tenants differently. Which pair (or triple) of limits predicts user
satisfaction, and how goodput at a fixed tail should be compared across
workloads with different length mixes, is an open measurement question; the
chapter's goodput uses one pair and one scale and says so.

**Composition-dependent service times.** The birth-death model treats the
service rate as a function of the active count $n$; a real engine's step time
also depends on how many prefill chunks share the step, how long each active
context is, and whether speculative rows are in the batch. A queueing model
whose state includes those dimensions would predict the knee of a mixed
workload better than $n$ alone, and the step model of
[Continuous Batching and Chunked Prefill](#sec_lm_continuous_batching)
is the input such a model would need.

**Power and cost beyond the card.** The energy sweep measures the card's draw
and leaves the host's memory, CPU and network outside the column. At low batch
the host's share is not negligible, and at high batch the card's power limit
sets a ceiling the token rate cannot pass; where the host-cost share crosses
the card's and how a service's cost per token should account for idle
capacity and for utilization is the hardware chapter's cost per token asked
at the granularity of a served request.

**A router's view of the contract.** A server that cannot meet the contract
for a request can refuse it, queue it past its objective or route it to
another replica; the knee of one replica is not the knee of a fleet. The
section measures one server's curve; the overload policies of
[Scheduling under Overload](#sec_lm_overload_scheduling)
and the prefix-aware routing of
[KV-Cache Offload, Stores and Prefix-Aware Routing](#sec_lm_kv_stores)
take up the fleet's side.

### A Checklist for a Service Objective <a id="serve-checklist" name="serve-checklist"></a>

1. **Write the contract first**: the pair of limits on time to first token and
   time per output token, the percentile at which they must hold, the goodput
   definition and the objective scale. A number reported without the contract
   is not a result.
2. **Measure the client's floor** with a null server and report it beside every
   row; pin client and server to different cores when the floor is a noticeable
   fraction of the idle objective, and never subtract a constant from a tail.
3. **Drive the sweep open loop**: requests at intended send times, per-token
   streaming timestamps, enough in-flight connections for $\\lambda W$, and a
   drain long enough to finish admitted requests. Use a closed loop only to
   probe saturation.
4. **Force the workload to match the trace**: `ignore_eos`, a minimum output
   length, a one-token stream interval, prefix caching off while prompts would
   repeat, and warm-up requests discarded from the steady state and counted.
5. **State the trace's shape**: prompt and output length means and variances,
   the prefill-to-decode ratio, the clipping, the seed and window, and the
   index of dispersion of the arrival counts against Poisson.
6. **Run the queueing checks before the sweep**: Little's law on the measured
   totals, simulated mean wait against $W\_q = \\lambda \mathbb{E}[S^2]/(2(1
   - \rho))$ for exponential and deterministic service, and the birth-death
   model against a discrete-event simulation at each batch limit.
7. **Find saturation the right way**: a closed-loop probe with increasing
   clients to find where throughput stops rising, then open-loop loads bracketing
   the saturation and read the points past it as runs of stated length.
8. **Report distributions with intervals**: percentiles over seeds and trace
   windows, the fraction of requests meeting each limit, goodput, and paired
   differences only where the interval excludes zero and exceeds the seed
   spread.
9. **Sample power only on an idle card**: `nvidia-smi --query-gpu=power.draw`
   every 100 ms when the card is alone; otherwise use the committed row and
   say so, and keep the host outside the column.
10. **Record the artifacts and versions**: host, GPU, driver, pinned engine
    release and flags, objectives and their scale, trace, seed and window; a
    figure and a table row must trace to the same recorded entry.

### What the Section Establishes <a id="serve-closing" name="serve-closing"></a>

A request experiences arrival, queueing, prefill, first token, decode and last
token; its two clocks are the ones a service promises, and the promise is a
pair of limits whose goodput counts requests meeting both, measured from the
intended send time and reported as percentiles with intervals. One number from
one replay does not state the contract: the sequential replay measures a
service time, the closed loop an achievable throughput, and only the open-loop
curve is the contract. Arrivals are Poisson, Gamma or a rescaled trace; the
knee of the latency and goodput curves comes from the queue, not from the GPU
being busy: Little's law gives the mean, the residual-life derivation gives
$W\_q = \\lambda \mathbb{E}[S^2]/(2(1 - \\rho))$, static batching pays a
formation wait and saturates earlier by
$\\mathbb{E}[\\max\\_B n]/\\mathbb{E}[n]$, and the load-dependent birth-death
model explains the flat region and the batch limit's one-percent load. The
notebook's sweep compares `StaticBatchServer` with vLLM on the clipped Azure
conversation trace, finds the knee at the predicted capacities, sees goodput
collapse past the knee, and measures joules per output token falling with load
until the knee. The closing question — how to keep the knee away — is the rest
of the chapter.

### Notation for This Section <a id="serve-notation" name="serve-notation"></a>

| symbol | meaning |
|---|---|
| $\\lambda$ | arrival rate (requests per second) |
| $\\mathbb{E}[S]$, $\\mathbb{E}[S^2]$ | mean service time and second moment |
| $\\rho$ | utilization, $\\lambda \\mathbb{E}[S]$ |
| $W\_q$, $W$ | mean wait in queue; mean time in system |
| $L$ | mean number of requests in the system |
| $R\_e$ | residual life, $\\mathbb{E}[S^2]/(2 \\mathbb{E}[S])$ |
| $N$, $X$, $R$, $Z$ | clients, throughput, response time, think time; $N = X(R + Z)$ |
| $c_a$, $c_s$ | coefficients of variation of arrivals and service |
| $B$, $H\_B$ | static batch size; $B$-th harmonic number |
| $t(n)$, $B\_{\\max}$ | mean service time at $n$ active requests; batch limit |
| TTFT, TPOT | time to first token; time per output token |
| goodput | requests per second meeting both objective limits |

### Reading the Section's Claims <a id="serve-reading" name="serve-reading"></a>

The section makes four kinds of statements. The **identities and definitions**
— Little's law $L = \\lambda W$ and its closed-loop form $N = X(R + Z)$, the
residual life $\\mathbb{E}[S^2]/(2\\mathbb{E}[S])$ and the
Pollaczek-Khinchine wait, Kingman's approximation, the static-batch harmonic
number $H\_B$ and formation wait $(B - 1)/(2\\lambda)$, and the birth-death
stationary distribution and its Poisson flat region — are derivations, and the
worked cases check them on numbers small enough to recompute. The
**implementation checks** — the null-server floor, the `queue_sim` stall,
simulated waits against $W\_q$ for exponential, deterministic and lognormal
service, the birth-death model against the discrete-event simulation, and the
closed-loop law on the generator — are exact where they can be and fail loudly.
The **model claims** — the three replays, the flat region and the knee of both
systems near their predicted capacities, static batching's worse median time
to first token and earlier saturation by about $\\mathbb{E}[\\max\\_B
n]/\\mathbb{E}[n]$, goodput collapsing past the knee while throughput stays
high, and joules per output token falling with load until the knee — are
measured on Qwen3-0.6B on this host against vLLM under the stated protocol,
with intervals over seeds and trace windows and paired differences only where
the interval excludes zero. The **directions from the literature** — that open
loops expose overload a closed loop hides, that coordinated omission makes a
stall vanish from closed-loop percentiles, that a service contract is a pair
of limits rather than one number, and that a static batch pays formation wait
— are stated with the measurement that agrees, and the magnitudes are the
notebook's and the host's.

### Summary <a id="summary" name="summary"></a>

- A request experiences arrival, queue, prefill, first token, decode and last
  token; TTFT, TPOT, end-to-end latency and throughput are measured with
  client-observed and server-measured timestamps, and service objectives are a
  pair of limits whose goodput counts requests meeting both.
- Workloads are modelled by Poisson or Gamma arrivals and by prompt and output
  length distributions from real traces; the prefill-to-decode ratio decides
  which mechanism matters, and an open loop exposes overload that a closed loop
  hides.
- The load generator replays requests at intended send times with per-token
  streaming timestamps, bounds its own overhead with a null server and is
  cross-checked against the engine's benchmark tool.
- Little's law is $L = \\lambda W$ and the Pollaczek-Khinchine mean wait is
  $W\_q = \\lambda \\mathbb{E}[S^2]/(2(1 - \\rho))$: 4 seconds at $\\rho = 0.8$
  with exponential service of mean one second, 2 seconds with deterministic
  service; Kingman's approximation replaces the residual-life term by
  $(c_a^2 + c_s^2)/2 \\cdot \\mathbb{E}[S]$.
- A static batch's service time is the maximum of $B$ service times (about
  $H\_B \\mathbb{E}[S]$), giving formation wait $(B - 1)/(2\\lambda)$ at low
  load and saturation at $B/\\mathbb{E}[S\_B]$; an iteration-level engine's
  capacity grows until the roofline's arithmetic term, following the
  load-dependent birth-death model, and the batch limit binds 1% of the time at
  a Poisson mean of 20.3 for a limit of 32 (46.9 for a limit of 64).
- Energy per output token falls with load until the knee and rises little
  after; cost per million tokens uses that energy with the hardware chapter's
  prices.
- The notebook sweeps both systems in open loop, reports percentiles with
  intervals and goodput against load, and checks the knee against the queueing
  model.
- The three replays of the same server measure a service time, an achievable
  throughput and a contract curve; only the open-loop curve is the contract,
  and every point carries its objective scale, seed, trace window and client
  floor.

### Exercises <a id="exercises" name="exercises"></a>

1. **(check) Two mechanisms, one release note.** A release doubles throughput
   and doubles tail latency at the same load. Give two mechanisms consistent
   with both numbers and the measurement that separates them.
1. **(check) Closed against open loop.** With 64 closed-loop clients, zero
   think time, 2,000 output tokens per second and 200-token outputs, compute
   the mean latency; repeat at 32 clients; then say what an open-loop client at
   12 requests per second sees.
1. **(derive) Residual life.** Derive the residual life
   $\\mathbb{E}[S^2]/(2\\mathbb{E}[S])$ by renewal reward, and show that
   deterministic service halves the exponential wait.
1. **(derive) The flat region.** Derive the flat region of the load-dependent
   birth-death model and the load at which the batch limit is hit 1% of the
   time.
1. **(measure) Bursty arrivals.** Run Gamma arrivals with coefficients of
   variation 0.5 to 4 at the same mean rate, predict the tail ordering from
   Kingman's approximation, and compare it with the measured percentiles.
1. **(measure) Stall the server.** Stall the server for two seconds mid-run
   and compare the open-loop tail latency with a naive closed loop's.
1. **(open) Batch limit and token budget.** For the code and conversation
   traces, search the engine's batch limit and token budget for the best
   goodput at a fixed objective, and say whether the setting transfers between
   the two traces.
1. **(check) The batch limit at one percent.** Using the flat-region Poisson
   chain, compute the mean active requests and the offered load at which a
   batch limit of 32 binds 1% of the time for a mean residency of 128 ms, and
   the same for a limit of 64; explain why the load grows by a factor of about
   2.3 rather than 2.

## Continuous Batching and Chunked Prefill <a id="sec_lm_continuous_batching" name="sec_lm_continuous_batching"></a>

The reader runs 13.1's static batch of eight on mixed-length requests. The
opening cell prints the slot utilization — useful token-steps over $B$ times
steps — and the result sits near two fifths: for a batch whose lengths differ
by a factor of four, more than half of the slot-steps hold nothing while the
batch waits for its longest member. The cell then adds one long prompt,
1,500 tokens, in the middle of the run and prints the largest gap between
consecutive tokens that the other seven requests saw: a gap of about eleven
milliseconds against a decode step of about one and a half, because the whole
batch stopped decoding while the prompt was prefilled. How can slots be filled
as they free, and how can a long prompt be taken without stalling the batch?
What does the engine do between two GPU steps? The first two questions are
answered by scheduling per iteration and chunking prefill under a token budget;
the third leads to the CPU work that decides whether the GPU ever sees the
next step on time.

### Iteration-Level Scheduling <a id="cb-iteration" name="cb-iteration"></a>

The static batch of [Workloads and Service Objectives](#sec_lm_serving_workloads)
admits $B$ requests, prefills them together, and decodes all $B$ rows until
every row has finished; only then does the next batch form. Its cost is a
formation wait before the batch starts and a barrier at the end: the slot of a
request that finishes after ten tokens sits idle until the request that
finishes after eighty tokens retires. Let the requests of a batch have output
lengths $n\_1, \dots, n\_B$ and let the batch run for $\max\_i n\_i$ decode
steps. The useful token-steps are $\sum\_i n\_i$ and the slot-steps paid are
$B \max\_i n\_i$, so the slot utilization of a batch is

$$U\_{\text{static}} = \frac{\sum\_i n\_i}{B \max\_i n\_i},$$

whose average over batches of independent lengths is
$\mathbb{E}[n]/\mathbb{E}[\max\_B n]$. For exponential lengths
$\mathbb{E}[\max\_B n] = H\_B \mathbb{E}[n]$ with $H\_B$ the $B$-th harmonic
number, so the average utilization is $1/H\_B$: 0.62 at $B = 2$, 0.37 at
$B = 8$, and falling like $1/\ln B$ as the batch grows. The smallest case is
four requests of 10, 20, 40 and 80 output tokens in a static batch of four:
the useful token-steps are $10 + 20 + 40 + 80 = 150$ against
$4 \times 80 = 320$ paid, a utilization of 46.9% and 53.1% of the slot-steps
idle. The idle slot-steps are not free: they are memory bandwidth and weights
read for rows that are padding.

Iteration-level scheduling removes both waits by making the unit of scheduling
the step rather than the request. An **iteration** is one engine step: a
forward pass over the rows that are active at this step, followed by the
sampling and bookkeeping that choose each row's next token and decide which
requests leave. Between two steps the scheduler may retire any number of
requests — the ones whose output reached its end-of-sequence token or its
length limit — and admit any number of waiting requests into the slots they
free. A slot is a place for one request's state, one slice of the cache and
one position counter; it is reused by the next request the step it is freed,
not when the slowest request of its batch finishes. The resulting engine looks
like a constant-size batch only when every request is long, which is why the
name **continuous batching** describes a utilization property of the workload
and not a bigger batch. A trace with equal-length outputs has nothing to gain
from continuous batching; the trace with outputs of 10 to 80 tokens has 53%
of its static slot-steps to recover.

There is a second half to the change, and it is what makes one forward pass
serve a mixed batch. In the model, every operator before attention —
embeddings, the layer norms, the query/key/value and output projections, the
rotary rotation, the gated feed-forward block, the final norm and the output
head — acts on each token independently: token $t$ of row $r$ has no
interaction with token $t'$ of row $r'$, so all $T$ tokens of a step can be
laid out as one flat matrix of shape $[T, d]$ and passed through those
operators in one call. Only two operators care which sequence a token belongs
to: the cache write knows each token's slot and absolute position, and
attention knows which keys each query may see. This is the **ragged forward**:
one call through the weights for the flattened tokens, and then per-sequence
attention whose rows are grouped by the sequence they belong to. Orca called
the same idea **selective batching** — batch the non-attention operators, run
attention per request — and it is the separation of concerns that lets decode
rows and prefill chunks share a step without padding one to the length of the
other.

### The Ragged Forward <a id="cb-ragged" name="cb-ragged"></a>

The primitive a ragged step needs is a token layout and a small set of index
arrays. `d2l.StepBatch` is the step's description: the flat token ids of length
$T$; the absolute position of every token, which the rotary embedding reads;
the slot id of every token; the sequence id, used by attention to separate the
rows; and the segment boundaries that say which tokens are a decode row (one
token at position `kv_len`) and which are a prefill chunk (tokens at positions
`n_computed` to `n_computed + c - 1`). The scheduler builds one `StepBatch` per
iteration from its running and admitted requests, `d2l.RaggedLM.forward(step)`
runs it, and the model returns one logit row per token. Every decode row's
token is its next input token; every chunk's logits are the chunk's
predictions, all of them computed in this forward pass even though only the
last chunk token will feed the next decode row. The cache writes use the same
arrays: token $t$ with slot `slot_ids[t]` and position `positions[t]` writes its
key and value into column `positions[t]` of that slot's slab.

The cached forward of [The KV Cache and Cache Reduction](17_chapter_transformers-01-the-transformer-block.md#subsec_kv-cache-cached-forward)
is the special case of one row and one token; the ragged forward removes its
one-token restriction. For a query at absolute position $q\_\text{pos}$ in slot
$s$, the keys it may see are those in slot $s$ at absolute columns
$j \le q\_\text{pos}$ — the already-cached prefix, from column 0 through
`kv_len - 1` of the slot, plus the chunk's own positions up to and including
the query's own offset. A decode row has $q\_\text{pos} = \text{kv\_len}$ and
sees every key the slot holds: the cached prefix and its own new key. A chunk of
$c$ tokens starting after $n\_\text{computed}$ cached tokens has query $t$ at
$q\_\text{pos} = n\_\text{computed} + t$ and sees the cached prefix and its
own chunk columns up to $n\_\text{computed} + t$. The mask for the two cases is
one rule, `key_idx <= q_pos`, with the key's slot checked against the query's
slot; [The Ragged Mask and Rotary Positions](#cb-mask) writes the two mask
shapes out and explains why the usual square causal mask is wrong for a chunk
appended to a cache.

The attention implementation is two calls per layer. The decode rows have one
query each against a cache of length `kv_len`, so their attention is a
single-query pass over the slab; the chunk rows have $c$ queries each against
the cached prefix plus the chunk, padded to the longest chunk, so theirs is a
short multi-query pass. The two calls are cheap to separate because attention
reads no weights (the projections already ran once over the flat tokens), so
splitting attention does not read the weights twice. The alternative, one
padded call that gives every decode row the chunk's query length and pads the
chunk to the longest decode row's cache, was kept as the two-call comparison
arm of the notebook's step-time sweep: it reads the same weights, but the
padding multiplies the decode rows' cache reads and the chunk's query rows by
the longest shape. The exactness claim is the one the online softmax of
[Section 10.5](16_chapter_attention-02-positional-information.md#eq_online-softmax)
makes: a chunk's attention over the cached prefix plus its own columns equals
the corresponding rows of a full causal attention over the sequence. The
notebook checks it before any timing, in float32 with TF32 off, at chunk sizes
1, 7, 64 and 512 and on a mixed step of two decode rows and one chunk, against
the full-sequence forward at every position, with `atol = rtol = 1e-4`. In
BF16 the maximum logit difference and the top-1 agreement are reported without
a threshold, because the exactness claim belongs to the float path and the
BF16 gap is the subject of the deterministic-mode cell.

The ragged forward's cache contract is a small protocol, `d2l.KVManager`, and
the slot store `d2l.SlotKV` is its first implementation. `SlotKV` owns the
$32$ slots of $2{,}560$ tokens the notebook uses, a static slab per slot like
`d2l.StaticKVCache` of [A Fast Decoder on One GPU](13_chapter_lm-12-inference.md#fast-cache),
and exposes each slot's valid length `kv_len`, its current `pos` and the
operations a step needs: read a slot's cache for attention, append the new
keys and values at the tokens' positions, and reset or free a slot when a
request retires. Paged memory replaces the static slab with blocks in
[Paged KV Memory](#sec_lm_paged_kv)
without changing the ragged forward's interface; prefix caching adds shared
blocks in
[Prefix Caching and Shared-Prefix Workloads](#sec_lm_prefix_caching)
under the same protocol. The protocol is what keeps the model code untouched as
the cache's storage changes.

### The Scheduler's Step <a id="cb-scheduler" name="cb-scheduler"></a>

The scheduler is a loop that runs once per iteration, and its work fits in
four moves. The engine keeps two collections: the **running** requests, each
with a slot, a position and either an unfinished prefill or a decode row; and
the **waiting** queue of admitted requests that have not started. One iteration
of `d2l.ContinuousScheduler.step()` does the following.

1. **Decodes first.** Every running request whose prefill is finished
   contributes one decode token at its current position, provided a slot and
   the token budget can hold it. These rows are the ones with a latency
   contract; the token budget counts them before anything else is scheduled.
2. **Continue running prefills.** A running request whose prompt is not yet
   fully prefilled receives the next chunk of its prompt, up to the remaining
   token budget. A prefill chunk that does not fit in what remains is deferred
   whole rather than split further; the step schedules only whole chunks of a
   request that has already started.
3. **Admit while budget and cache room remain.** Requests at the head of the
   waiting queue are admitted into free slots as long as the number of running
   requests stays within `max_num_seqs`, the token budget has room for at least
   one token, and the cache has room for the tokens the admission would hold.
   An admitted request's prompt is prefilled in this step up to the remaining
   budget, or in chunks over later steps if the prompt is longer than what
   remains.
4. **Otherwise defer.** When the budget or the slot count or the cache room is
   exhausted, the remaining waiting requests stay queued for the next step. A
   step with unused budget and a non-empty queue is a scheduler bug, not a
   policy choice.

The scheduler asserts its invariants every step, and the assertions are the
part of the engine the tests check first. The tokens scheduled are the decode
rows plus the prefill chunks and their sum does not exceed the token budget;
the number of decode rows does not exceed `max_num_seqs`; no slot appears
twice in a step and every scheduled token's slot is a running request's slot;
no token is scheduled past its request's length limit; every request is in
exactly one of waiting, running or finished; a request that has finished
prefill contributes exactly one decode token, a request that has not finished
prefill contributes a chunk and not a decode token, and no request contributes
both in the same step. The engine enforces `max_num_seqs < token_budget`: if
the batch limit equaled or exceeded the token budget, decode rows would consume
the whole budget every step and a prefilled request could never receive a
token — prefill would starve while every decode runs. With the inequality
enforced, at least `token_budget - max_num_seqs` tokens are available to
prefill every step, and the exercise derives the bound: a prompt of $n$ tokens
finishes its prefill within $\lceil n / (B\_{\text{tok}} - S\_{\max}) \rceil$
steps and no decode starves.

The three policies of the notebook are a handful of lines in the same loop,
because they differ only in what the four moves admit. The **static** policy is
13.1's batch server: admit only when $B = 8$ requests are waiting, prefill
them whole, and decode all of them until every one finishes before admitting
again; it has no chunking and no per-step admission. The **prefill-first**
policy admits a new request as soon as a slot is free and prefills its whole
prompt up to a budget of 2,048 tokens in one step, then decodes it; a long
prompt may take several steps if it exceeds the budget, but no prompt is split
finer than that. The **chunked** policy admits under the same conditions but
gives every prompt a chunk of at most the remaining budget — budgets 64, 256
and 1,024 in the sweep — and spreads a long prompt over the decode steps its
chunks ride on. The policies share the running and waiting collections, the
step-batch builder and the assertions; the diff between them is the admission
condition and the chunk size, which is what lets the sweep compare them without
confounding the engine with the policy.

Two bookkeeping details in the loop become tests later. A request admitted
with `add(req, prefilled=True)` is the hook for a request whose prefix has
already been computed elsewhere: the scheduler skips its prefill and schedules
its first decode row at the request's `pos`, which is what the disaggregation
hand-off of
[Prefill and Decode Disaggregation](#sec_lm_disaggregation)
and the simulator of [Scheduling under Overload](#sec_lm_overload_scheduling)
use. Sampling randomness is tied to `(request, position)` with a per-request
generator rather than to a single global stream, so that preemption and
recompute in 13.5, which change the order and the steps in which a request is
served, change timing but not outputs; with a global stream, two runs of the
same request would draw different tokens whenever the schedule differed.

### The Token Budget and the Free Chunk <a id="cb-budget" name="cb-budget"></a>

The token budget is the scheduler's second resource after the slot count. It
caps the total tokens a single step may contain — decode rows plus prefill
chunk tokens — and it is the same quantity as vLLM's `--max-num-batched-tokens`
and SGLang's chunked-prefill budget. Why a budget helps follows from the two
roofs of the hardware chapter's [The Decode Step](06_chapter_lm-05-hardware.md#subsec_lm_hw_decode_step):
a decode step with $n\_\text{dec}$ rows is memory-bound, reading the weights
once and each row's cache once, so its time is

$$t\_\text{dec} \approx \frac{W + n\_\text{dec} L k\_{\text{KV}}}{\beta} + t\_{\text{ovh}},$$

while the arithmetic it does is $2 N n\_\text{dec}$ operations against a card
whose ridge point $P/\beta$ is about 165 operations per byte for BF16 on the
RTX 4090 of this chapter, far above the one operation per byte a decode step
offers. Adding $c$ prefill tokens to the same step adds $2 N c$ operations and
almost no extra weight reads, because the weights are already read for the
decode rows. The step stays as long as the decode-only step while the arithmetic
term stays below the memory term:

$$\frac{2 N (n\_\text{dec} + c)}{P} \le \frac{W + n\_\text{dec} L k\_{\text{KV}}}{\beta}.$$

With weights counted in BF16 so $W = 2N$ bytes and the cache term set aside for
a moment, this reduces to $n\_\text{dec} + c \le P/\beta$, or

$$c \le c\_\text{free} = \frac{P}{\beta} - n\_\text{dec}.$$

For the RTX 4090's 165 TFLOP/s and 1 TB/s, $P/\beta = 165$ tokens and a decode
step of $n\_\text{dec} = 16$ rows absorbs about $c\_\text{free} = 149 \approx
150$ prefill tokens at no measureable cost. That is the **free chunk**: a
long prompt's chunk riding on the memory-bound decode step, turning decode's
idle arithmetic into prefill work. With the cache read counted in, the
condition is $n\_\text{dec} + c \le (P/\beta)(W + n\_\text{dec} L
k\_{\text{KV}})/(2N)$ and the free chunk grows with the context; the exercise
computes it at $L = 1{,}024$ and finds the context term dominates above about
650 tokens for 16 decode rows. The derivation's simple form is what the text
quotes, and [Deriving the Free Chunk and the Stall Rate](#cb-derivation)
writes both forms out.

Past the free chunk the step time grows with the compute term,
$2N(n\_\text{dec} + c)/P$, at about 0.007 ms per token for Qwen3-0.6B on this
card — the time to run one token through the weights at the card's arithmetic
rate. A budget chosen far above the free chunk therefore lengthens every decode
step by the arithmetic of the extra prefill tokens; a budget far below it
leaves free arithmetic unused and stretches the long prompts' prefill over many
more steps. The budget that holds a stalled-free inter-token latency under a
limit $T\_\text{slo}$ is obtained by setting the compute-bound step time equal
to the limit and solving for the chunk tokens:

$$c \le \frac{P}{2 N}\left(T\_\text{slo} - t\_{\text{ovh}}\right) - n\_\text{dec},$$

which is the scheduler's rule for choosing a budget from the objective and the
measured step, not from a fixed table. The notebook's sweep uses the fixed
budgets 64, 256 and 1,024 around the free chunk's order of magnitude and
reports the tail inter-token latency each one buys.

Unchunked, there is no free chunk and a prompt becomes a stall. If a prompt of
$n$ tokens is prefilled in one step, every running decode row waits for that
step's prefill time $t\_p(n) \approx 2 N n / P$ before its next token appears.
Arrivals at rate $\lambda$ make the fraction of time the server spends in such
stalls $\lambda t\_p(n)$ when prefills are served one at a time; a stall
fraction above 1% — the threshold the notebook uses — is reached at
$\lambda = 0.01 / t\_p(n)$. For the 1,500-token prompt at the card's rate
$t\_p \approx 10.8$ ms and the threshold is about 0.93 prompts per second:
above roughly one long prompt a second, an unchunked engine spends more than a
percent of its time stalling every decode row. A budget near the free chunk
replaces the whole-prompt stall with a chunk per step that the decode step
already had room for; the tail inter-token latency then moves from the stall
time of a typical prompt toward the decode step's own time.

### Between Two GPU Steps <a id="cb-between" name="cb-between"></a>

The GPU step is not the engine's only work. Between two forward passes the
engine must sample each decode row's next token from its logits, detokenize
the emitted tokens into text for the stream, compute the mask that a
structured-output constraint imposes on the next token, decide which requests
finished and which waiting requests to admit, build the next `StepBatch`, and
write the new tokens and positions into the cache. On a small model such as
Qwen3-0.6B a decode step of the ragged forward is a couple of milliseconds on
the GPU, and a Python loop that samples with a host read, detokenizes, walks
the scheduler and computes a grammar mask can take as long or longer on the
CPU; the GPU then finishes its step and sits idle until the host enqueues the
next one. The `What the Notebook Measures` cell of this section profiles the
steady-state window for the GPU-busy fraction and the five largest kernels,
and the gap between the busy fraction and one is the size of this CPU work.

The structured-output mask is the item worth a sentence because it looks
optional and is not. A grammar — a JSON schema, a regular expression, a
tool-call envelope — defines an automaton whose state advances with each
emitted token; at each step a mask over the vocabulary marks the tokens the
automaton allows next, and sampling is restricted to the marked tokens. That
is the constrained decoding of
[Structured Outputs and Constrained Decoding](11_chapter_lm-10-agents.md#sec_lm_structured_outputs)
restated in one sentence: a mask per step from the grammar state, and the
grammar automaton itself is that section's. Computed on the critical path, the
mask's construction and its transfer to the GPU are part of every step's
latency; engines overlap that work by computing the masks one step ahead on a
second thread — the state after the token sampled this step is known as soon
as the token is chosen, so next step's mask can be built while the GPU runs the
current step — and the same overlap removes the scheduler's own CPU time by
scheduling the next step asynchronously.

Two production patterns are named for the reader to look for when reading an
engine's code. **Asynchronous scheduling** in vLLM V1 overlaps the next
iteration's scheduler work with the current iteration's GPU step: the
scheduler prepares the next step's batch while the GPU executes the current
one, and the update from the output that decides admissions and retirements
happens as soon as the sampled tokens are available, so the Python schedule is
not serialized with the replay. **Mask overlap** in XGrammar and its relatives
computes the structured-output masks off the critical path on a second thread
or ahead of the step. Both are CPU-side overlaps that leave the forward pass
unchanged; they buy the engine back the GPU-busy fraction the profile loses
between kernels.

The engine's deterministic mode is [Deterministic and Batch-Invariant Inference](13_chapter_lm-12-inference.md#sec_lm_deterministic_inference)'s
`d2l.det_mode` applied to the ragged step. A ragged step's shapes — the number
of decode rows, the chunk sizes, the co-batched requests — vary from step to
step, so the batch-invariance question is sharper here than in 12.3's
single-stream test: under `det_mode` the engine's logits at every generated
position must be bitwise equal to its own batch-one run of the same request
across policies, chunk sizes and co-batched neighbors, or the first operation
that diverges is named and the fallback recorded. The notebook's deterministic
cell makes that comparison and reports tokens per second in both modes, so the
cost of invariance on the ragged step is a measured number rather than an
assumption. The ragged step is not captured in a CUDA graph — its shapes
change every iteration — and the graphs of 12.1's pure-decode step remain the
graph relative for a fixed batch; the exercise asks how much of the gap to
vLLM the graphs would close on the pure-decode steps.

### What the Notebook Measures <a id="cb-notebook" name="cb-notebook"></a>

The notebook asks what continuous batching and chunked prefill do to
throughput, tail time to first token and tail inter-token latency on one
trace, and whether a fitted step model predicts it. The model is Qwen3-0.6B;
the engine is `d2l.RaggedLM` over 12.1's slots, the clipped Azure conversation
trace of [Workloads and Service Objectives](#sec_lm_serving_workloads),
`max_num_seqs = 32` and a slot store of 32 slots of 2,560 tokens each. The
opening cell runs the static batch of eight twice, once on the trace and once
with a 1,500-token prompt inserted mid-run, and prints the slot utilization
and the largest gap between consecutive tokens that the other seven requests
saw. The trace's utilizations are printed beside the formula
$U\_\text{static} = \sum\_i n\_i/(B \max\_i n\_i)$ and the $1/H\_B$ expectation.

Correctness comes before timing. The exactness cell compares `RaggedLM`'s
logits against the full-sequence forward at every position for chunk sizes 1,
7, 64 and 512 and for a mixed step of two decode rows and one chunk, in
float32 with TF32 off at `atol = rtol = 1e-4`; a chunk's logits must match the
rows of full causal attention over the cached prefix and the chunk, and the
decode rows' logits must match the single-token forward at their positions. In
BF16 the maximum logit difference and the top-1 agreement are reported without
a threshold, which sets up the deterministic-mode cell below. The cache
positions of a chunk's first token — `n_computed`, not zero — are checked by
the same cell: a chunk whose rotary positions started at zero fails the
long-chunk comparison loudly.

The step-time sweep measures forward-pass time for $n\_\text{dec}$ in
$\lbrace 1, 8, 32 \rbrace$ by chunk size 0 to 1,024 on the same slots. The
step time is plotted against chunk size with the fitted model overlaid, and
the knee is marked where it crosses the predicted $c\_\text{free}$: flat up to
the knee, rising with the compute slope past it. `d2l.ServeStepModel` fits

$$t\_\text{step}(n\_\text{dec}, c) = t\_{\text{ovh}} + \max\left(\frac{W + n\_\text{dec} L k\_{\text{KV}}}{\beta\_\text{eff}},\\; \frac{2 N (n\_\text{dec} + c)}{P\_\text{eff}}\right)$$

<a id="eq_lm_cb_step_time" name="eq_lm_cb_step_time"></a>

by non-negative least squares on about 280 measured steps, holding out 20% for
the error report: the fitted `P_eff`, `β_eff` and `t_ovh`, the median and
90th-percentile relative error on the held-out steps, and the two-call
comparison arm — the padded single attention call — all appear in the artifact.
The fitted effective constants are this reference implementation's: `RaggedLM`
reads the cache through a `view` plus a row copy per layer, so `β_eff`
includes that copy and the fit says nothing about vLLM's kernels.

The golden-schedule test runs the same 60-request trace through the live
executor with a virtual clock — the same scheduler, the same `StepBatch`
builder and a clock that advances only when the engine would wait — and through
`d2l.SimExecutor` with the fitted step model. The two runs must produce the
same batch composition per step, the same admit and retire decisions and the
same token counts; a mismatch points at the scheduler or the simulator, not at
the GPU. The live-against-simulated error is stated per load once the sweep is
run: the simulator's curves carry bands from five seeds, the three live loads
per policy come from three seeds each, and any live point outside the seed
band widened by 15% is flagged rather than attributed to the model.

The main sweep compares static ($B = 8$), prefill-first (budget 2,048) and
chunked at budgets 64, 256 and 1,024. Each policy is first given twelve loads
from 0.2 to 1.4 times its own simulated saturation rate, five seeds per load,
in the simulator; then three live loads per policy, three seeds per load, are
measured on the server for calibration, and vLLM at matching
`--max-num-batched-tokens` is measured from the committed artifact or live.
Each load row reports tail time to first token, tail inter-token latency,
tokens per second and goodput as percentiles with intervals, and one profiled
steady-state window per policy gives the GPU-busy fraction and the five largest
kernels. The profile is what attributes the gap between the from-scratch
engine and vLLM: the kernel times are close, and the idle time between kernels
is the difference.

The deterministic-mode cell runs the engine under `d2l.det_mode` (12.3) and
compares its logits at every generated position with its own batch-one run of
the same requests, across the three policies, the chunk sizes and several
co-batched neighbors; the comparison is bitwise, and a mismatch either names
the first differing operation or records the fallback. Tokens per second are
reported with the mode on and off. The claims that survive the noise are six:
above the stall rate, prefill-first has a higher tail inter-token latency than
chunked at a budget near $c\_\text{free}$, by about the stall time of a typical
prompt; chunked's tail time to first token is within the seed spread of
prefill-first except for the longest prompts; step time is flat in the budget
up to about $c\_\text{free}$ and grows beyond it; static saturates earlier by
about $\mathbb{E}[\max\_B n]/\mathbb{E}[n]$; the from-scratch engine trails
vLLM, and the profile attributes the gap mostly to GPU idle time between
kernels, not kernel time; and the simulator's live-against-simulated error is
stated per load, with any live point outside the seed band widened by 15%
flagged. A chunked-prefill speedup is never quoted without the two tail
latencies it came with — time to first token and inter-token latency — because
a budget can improve one and worsen the other, and the trace's mix of prompts
and outputs moves both.


### Deriving the Free Chunk and the Stall Rate <a id="cb-derivation" name="cb-derivation"></a>

The free-chunk bound is a comparison of the two roofs of a ragged step. A
decode step with $n\_\text{dec}$ rows reads the weights once and each row's
cache once, so its memory time is $(W + n\_\text{dec} L k\_{\text{KV}})/\beta$;
its arithmetic is $2 N n\_\text{dec}$ operations, which for a batch far below
the ridge $P/\beta$ is less than the memory time. Adding $c$ prefill tokens
adds $2 N c$ operations, because the prefill tokens run through the same
weights the decode rows are already reading, and few additional bytes, because
the weights stay read once. The step's time is approximately the larger of the
two terms of [The Decode Step](06_chapter_lm-05-hardware.md#subsec_lm_hw_decode_step),
and it is unchanged when the compute term of the combined step does not exceed
the memory term of the decode-only step:

$$\frac{2 N (n\_\text{dec} + c)}{P} \le \frac{W + n\_\text{dec} L k\_{\text{KV}}}{\beta}
\quad\Longrightarrow\quad
c \le c\_\text{free} = \frac{P}{\beta}\\,\frac{W + n\_\text{dec} L k\_{\text{KV}}}{2 N} - n\_\text{dec}.$$

For Qwen3-0.6B in BF16, $W = 2N$ bytes, so the factor $W/(2N)$ is one byte per
operation and the weight-only bound is $c\_\text{free} \le P/\beta - n\_\text{dec}$;
with $P = 165$ TFLOP/s, $\beta = 1$ TB/s and $n\_\text{dec} = 16$, that is
$165 - 16 = 149$, the "about 150 tokens" of the text. Including the cache term
and a 1,024-token context: $n\_\text{dec} L k\_{\text{KV}} = 16 \times 1{,}024
\times 114{,}688 \approx 1.88$ GB against the 1.19 GB of weights, so
$(W + n\_\text{dec} L k\_{\text{KV}})/(2N) \approx 2.58$ bytes per operation
and $c\_\text{free} \approx 165 \times 2.58 - 16 \approx 410$ tokens. The cache
term dominates when $n\_\text{dec} L k\_{\text{KV}} \gt W$, i.e. for
$n\_\text{dec} = 16$ above $L \approx 648$ tokens and for $n\_\text{dec} = 32$
above about 324. The attention itself adds $O(c L)$ operations for the chunk's
queries over the cached keys, which is the second correction the exercise
asks the reader to include; the two corrections move the knee together, and
the notebook's fitted knee is the measured form of the same comparison with
the reference implementation's effective constants. Note also that the fitted
$P\_\text{eff}$ of the reference engine is lower than the card's peak — a
measured efficiency near half the peak would put the weight-only free chunk
near 65 tokens rather than 150 — which is why the text quotes the hardware
bound and the notebook reports the fitted knee beside it.

The stall rate is the other side of the same accounting. Without chunking, a
prompt of $n$ tokens is prefilled in one step whose compute time is
$t\_p(n) \approx 2 N n / P$ for the weight-bound part, plus the attention of
the prompt over itself. Every decode row that is running when the prompt is
prefilled waits for that step, so each arrival of a prompt inserts a pause of
$t\_p(n)$ into the inter-token stream of every running request. With prompts
arriving at rate $\lambda$ and served one at a time, the fraction of time the
engine spends in prefill is $\lambda t\_p$ if the prefill steps do not overlap
each other; the stall fraction is the same number, and the tail inter-token
latency of a decode row is its ordinary step time plus $t\_p$ with probability
about $\lambda t\_p$ per step. The stall fraction exceeds 1% when
$\lambda \gt 0.01/t\_p$. For the 1,500-token prompt, $t\_p \approx 2 \times
0.596 \times 10^9 \times 1{,}500 / 165 \times 10^{12} = 10.8$ ms, and the
threshold is $0.01/0.0108 \approx 0.93$ prompts per second. Chunking replaces
the whole-prompt pause $t\_p(n)$ with the per-step pause $t\_p(c)$ of a chunk;
choosing $c$ at or below $c\_\text{free}$ makes that pause nearly zero in the
memory-bound step, and the tail inter-token latency then loses the stall term
entirely. The two bounds — the free chunk from the roofline and the stall rate
from the arrival rate — are the section's two quantitative statements, and
both are checked against the fitted step model and the measured sweep.

### The Ragged Mask and Rotary Positions <a id="cb-mask" name="cb-mask"></a>

The mask of a ragged step is built from each query's absolute position and
each key's absolute position, and the difference between a decode row and a
chunk row is only which positions exist. For a decode row in slot $s$ at
position $p = \text{kv\_len}$, the slot's cache holds keys at absolute columns
$0, \dots, p - 1$ and the row's own key is at column $p$; the query sees the
cached keys and its own new key, every column $j \le p$ — the rule
`key_idx <= q_pos` with $q\_\text{pos} = p$. For a chunk of $c$ tokens in slot $s$ whose first token is at
$n\_\text{computed}$, query $t$ ($0 \le t \lt c$) is at absolute position
$q\_\text{pos} = n\_\text{computed} + t$ and sees the cached columns
$0, \dots, n\_\text{computed} - 1$ and the chunk's columns $n\_\text{computed},
\dots, n\_\text{computed} + t$: the cached prefix is visible to every chunk
query, and the chunk's own tokens see each other causally. Written as an array
of booleans over query rows and key columns, the chunk mask is
`j <= n_computed + t` with the cached prefix $j \lt n\_\text{computed}$
included for every $t$; the decode mask is `j <= kv_len` for its single row.

The square causal mask that the cached forward of
[The KV Cache and Cache Reduction](17_chapter_transformers-01-the-transformer-block.md#subsec_kv-cache-cached-forward)
uses — and PyTorch's `is_causal=True` — is wrong for a chunk appended to a
cache for two reasons. It builds a mask between the queries and the keys of
the *same* tile, so a $c$-token chunk attending to a cached prefix of
$n\_\text{computed}$ keys would treat the prefix as a square tile whose first
row excludes all but the first key, hiding the cache from the early chunk
queries; and it aligns the causal corner at the top left of the combined
matrix rather than the bottom right, so query $t$ is allowed keys
$0, \dots, t$ instead of $0, \dots, n\_\text{computed} + t$. The correct mask
of a chunk appended to a cache is the **bottom-right-aligned causal mask** of
`torch.nn.attention.bias.causal_lower_right` (or a hand-built boolean mask
with the rule above): shift the square causal mask to the bottom-right corner
of the query-by-key rectangle so that the last query sees all keys and the
first query sees the cached prefix plus its own token. The exactness cell
catches the error at chunk size 7 and 64: a top-left mask gives a chunk's
first tokens logits that differ from the full causal forward at every position
where the cache should have been visible.

The rotary embedding has the same distinction and a single rule: the rotary
position of every token is its absolute position, and the rotary position of a
chunk's first token is `n_computed`, not zero. The positions array of the
`StepBatch` carries them; a chunk whose positions started at zero would rotate
its keys and queries to the wrong angle, and the resulting logits would still
be finite and plausible and fail the exactness comparison loudly rather than
crash. The decode row's position is its `kv_len`, the chunk's row positions
are `n_computed + t`, and the cache writes at those same positions so the keys
stored for the chunk are the keys the next decode row will read. The padding
rows of a graph bucket or a padded step are a separate hazard: a padding row
is a slot beyond `n_active` with `pos = 0`, and a hand-built step that points
its padding at slot 0 corrupts a live request's cache — a bug that appears
only when the batch is not full and the padding writes land on the first
request's first column. The notebook's tests include a step with padding
beside live rows and verify that the live cache columns are unchanged.

### Reading the Opening Cell <a id="cb-opening" name="cb-opening"></a>

The opening cell's two numbers are the section in miniature. The slot
utilization $U\_\text{static}$ is the average of $\sum\_i n\_i/(B
\max\_i n\_i)$ over the trace's static batches; for a mixed-length batch it is
a direct measure of the slot-steps the barrier wastes, and on the clipped
Azure conversation trace it sits well below the $1/H\_B = 0.37$ that
exponential lengths would give, because the trace's output lengths are capped
at 128 and many are much shorter. The gap after the long prompt is the second
number: when the 1,500-token prompt arrives mid-run and the engine prefills it
unchunked, every running decode row sees a pause of about $t\_p(1{,}500)
\approx 11$ ms in an inter-token stream that was stepping every 1.5 ms. Read
as a tail, that pause is a single outlier one arrival long; read as a rate, it
is the stall fraction $\lambda t\_p$ that the notebook's load sweep measures.
The two numbers point at the two mechanisms of the section: fill the slots as
they free to recover $U\_\text{static}$, and chunk the prompt to remove the
gap. After chunked prefill at a budget near $c\_\text{free}$, the same trace's
largest gap shrinks toward the ragged step's own time, and the utilization
rises toward one because the batch is no longer held for its longest member.

### Worked Cases: A 1,500-Token Prompt under Two Budgets <a id="cb-worked" name="cb-worked"></a>

**Two budgets for one prompt.** Take the exercise's numbers: 40 decoding
requests are running and a 1,500-token prompt arrives. At a token budget of
512, the 40 decode rows take 40 tokens and leave $512 - 40 = 472$ tokens for
the prompt in the first step; the prompt's chunks are 472 tokens, then 472,
then 472, then the remaining 84, so it needs
$\lceil 1{,}500/472 \rceil = 4$ steps to finish its prefill and produce its
first token. The lower bound on its time to first token is one step's time
per chunk step, four times over: with the 40 decode rows at an average context
of 512 tokens the memory term is
$(1.19\\,\text{GB} + 40 \times 512 \times 114{,}688\\,\text{bytes})/1\\,\text{TB/s}
\approx (1.19 + 2.35)/1{,}000 = 3.54$ ms per step, and the chunk's compute is
$2N(40 + 472)/P \approx 1.19 \times 10^9 \times 512 / 165 \times 10^{12} =
3.7$ ms — right at the memory term, the knee of $c\_\text{free}$ for this
many decode rows. Four steps give a lower bound of about 14 ms. At a budget of
64, the decode rows leave $64 - 40 = 24$ tokens for the prompt, so it needs
$\lceil 1{,}500/24 \rceil = 63$ steps; the step is memory-bound at 3.54 ms
because 24 prefill tokens add only 0.17 ms of compute, and the lower bound on
time to first token is $63 \times 3.54\\,\text{ms} \approx 223$ ms. The two
budgets thus buy the prompt's first token by spending decode steps: budget 512
gives the prompt about 14 ms but stretches every decode row's step to the knee;
budget 64 keeps each decode step at its memory-bound time but makes the prompt
wait 63 steps. The lower bounds ignore queueing and the slack after prefill
finishes, and the exercise asks the reader to state both and the tail each
budget produces.

**The four-row static batch.** Four requests of 10, 20, 40 and 80 output
tokens in a static batch of four run for $\max\_i n\_i = 80$ steps. The
useful token-steps are $10 + 20 + 40 + 80 = 150$; the slot-steps paid are
$4 \times 80 = 320$; utilization is $150/320 = 0.469$, so $170/320 = 53.1\\%$
of slot-steps are idle, the number the opening cell quotes. In
the exponential-length ideal with $B = 4$, $H\_4 = 2.083$ and the expected
utilization is $1/2.083 = 0.48$, close to the four-row case because small
samples of the exponential tail are uneven; for $B = 8$, $1/H\_8 = 0.368$.
Iteration-level scheduling recovers the 53.1%: each slot is refilled the step
its request retires, so the four slots carry new 10-token requests while the
80-token request is still decoding. The batch is not larger — its slot count
is still four — but its useful token-steps per slot-step approach one.

**The stall fraction at one prompt per second.** A 1,500-token prompt
prefilled unchunked takes $t\_p \approx 2 N \cdot 1{,}500 / P = 10.8$ ms at
the card's BF16 peak. At an arrival rate of one prompt per second the fraction
of time the engine is in such a prefill is $\lambda t\_p = 0.0108$, just above
the notebook's 1% threshold; every running decode row's tail inter-token
latency gains about 10.8 ms on those steps against a 1.5 ms baseline. At
$\lambda = 0.01/t\_p \approx 0.93$ prompts per second the stall fraction crosses
1%; at two prompts per second it is 2.2% and the tail doubles again. With
chunked prefill at $c = 150 \approx c\_\text{free}$ and $n\_\text{dec} = 16$,
the prompt is split into ten chunks, each absorbed by a decode step whose time
stays at its memory bound; the tail inter-token latency falls from the 10.8 ms
pause to the step time, and the prompt's time to first token grows to ten
steps (about 15–18 ms on the 1.5 ms step) instead of one 10.8 ms stall. This
is the trade the claims describe: chunking moves latency from every decode
row's tail into the arriving prompt's own time to first token, and the two
tail latencies must be quoted together.

### The Evaluation Protocol and Artifacts <a id="cb-protocol" name="cb-protocol"></a>

Every number in the sweep is produced under one protocol. The host, GPU model
and driver, the pinned library versions, the model Qwen3-0.6B, the slot store
of 32 slots of 2,560 tokens, `max_num_seqs = 32`, the clipped Azure
conversation trace and its window, the seeds and the budgets are printed at
the top of the notebook and recorded in the artifact. The exactness cells run
before the timing cells and on the same model, in float32 with TF32 off for
the tolerance checks and in BF16 for the reported gap; a failure stops the
notebook before any step-time row is measured. The step-time sweep holds out
20% of its about 280 measured steps for the `ServeStepModel` error report, and
the NNLS fit is deterministic given the steps and the feature columns; the
two-call variant is run in the same interleaved order as the two-call arm
beside the main model.

The golden-schedule test is a prerequisite for reading the live sweep: the same
60-request trace through the live executor with a virtual clock and through
`d2l.SimExecutor` must produce identical batch compositions per step, and a
mismatch stops the sweep. The live sweep then runs the three live loads per
policy with three seeds each after a warm-up that includes graph capture and
autotuning discarded from the steady state and counted in the report. The
simulator's twelve loads come from five seeds, and each live point is compared
with the simulator's band at the same load; a live point outside the seed band
widened by 15% is flagged in the table rather than dropped. The profiled
steady-state window runs long enough to contain several hundred stable steps
and reports the GPU-busy fraction and the five largest kernels; the window's
trace and seed are the load row's.

The deterministic-mode cell runs under `d2l.det_mode` with the same trace and
seed as the timing cell; the comparison is bitwise against the engine's own
batch-one run of the same requests, and a mismatch either names the first
differing operation or records the fallback. Tokens per second in both modes
are recorded. The artifacts are `lm-serving-step-model-r1` (the fitted
`P_eff`, `β_eff`, `t_ovh`, the held-out errors and the two-call arm), the
13.2 rows of `lm-serving-curves-t1` (one row per policy, budget, load, seed,
with tail time to first token, tail inter-token latency, tokens per second and
goodput and their intervals), the profiler summary with the GPU-busy fraction
and kernels, the golden-schedule log, and the deterministic-mode comparison.
The figure slots draw the timeline, the step-time knee and the policy curves
from the artifact, so a row and a figure trace to the same recorded entry.

<!-- Figure slot: fig_lm_cb_timeline: a slot-against-time diagram for static, prefill-first and chunked on the same eight requests, drawn from a scheduler log. -->
<!-- Figure slot: fig_lm_cb_step: step time against chunk size with the fitted model and the predicted knee. -->
<!-- Figure slot: fig_lm_cb_curves: tail time to first token, tail inter-token latency, tokens per second and goodput against offered load for the policies and vLLM, simulator bands with live markers. -->

### Related Methods and Contrasts <a id="cb-relations" name="cb-relations"></a>

The section's mechanisms are the serving side of the cached forward and the
batching the earlier chapters introduce. [The Cached Forward Pass](17_chapter_transformers-01-the-transformer-block.md#subsec_kv-cache-cached-forward)
and [Batched Decoding](17_chapter_transformers-01-the-transformer-block.md#subsec_kv-cache-batching)
give the cached step and its per-token mask; this section removes the one-token
restriction with an explicit offset mask and a ragged step. The single-token
step and its static cache are
[A Fast Decoder on One GPU](13_chapter_lm-12-inference.md#sec_lm_fast_decoder)'s;
the decode attention kernel that the chunked step calls for long caches is
[Decode Attention Kernels](13_chapter_lm-12-inference.md#sec_lm_decode_kernels)'s;
the batch-invariance contract applied to the ragged step is
[Deterministic and Batch-Invariant Inference](13_chapter_lm-12-inference.md#sec_lm_deterministic_inference)'s.
The iteration-level scheduler is **Orca**'s, whose iteration-level scheduling
and selective batching are the originals this section restates in the book's
own code; **SARATHI** introduced the chunked prefill that lets prefills ride
on decode steps, and **Sarathi-Serve** the stall-free token budget and the
stall-rate argument. Production loops to read after the notebook are the
[vLLM V1 scheduler](https://github.com/vllm-project/vllm/blob/main/vllm/v1/core/sched/scheduler.py)
and the [SGLang scheduler](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/managers/scheduler.py),
with the compact [nano-vllm](https://github.com/GeeeekExplorer/nano-vllm) as a
short relative; the **Vidur** simulator is the relative of `SimExecutor`, and
its lesson — that a fitted simulator predicts ranking and trends better than
absolute timings — is why the sweep reports the live-against-simulated error
per load.

The serving relatives that move past this section are the rest of the chapter.
13.1's static batch and queueing curve are the policy this section replaces;
[Paged KV Memory](#sec_lm_paged_kv)
replaces the slot store's fixed slab with blocks so the cache room in the
scheduler's admission test stops being a slot count;
[Prefix Caching and Shared-Prefix Workloads](#sec_lm_prefix_caching)
lets two requests share prefill blocks, so a chunk that would be prefilled is
skipped on a hit;
[Scheduling under Overload](#sec_lm_overload_scheduling)
adds shedding and preemption to the scheduler's four moves;
[Prefill and Decode Disaggregation](#sec_lm_disaggregation)
uses the `add(req, prefilled=True)` hook to hand a computed prefix into another
pool. The speculative decoding and multi-token prediction of
[Speculative Decoding](13_chapter_lm-12-inference.md#sec_lm_speculative)
and [Drafters and Multi-Token Prediction](13_chapter_lm-12-inference.md#sec_lm_drafters)
add rows with $T = \gamma + 1$ or a tree's tokens to the same ragged step, and
the structured-output masks of
[Structured Outputs and Constrained Decoding](11_chapter_lm-10-agents.md#sec_lm_structured_outputs)
are the other CPU work between steps. The hardware chapter's
[The Decode Step](06_chapter_lm-05-hardware.md#subsec_lm_hw_decode_step) and
[The Throughput-Interactivity Frontier](06_chapter_lm-05-hardware.md#subsec_lm_hw_frontier)
supply the step-time formula and the ridge that set the token budget; the
roofline's optimum batch is the same $P/\beta$ comparison asked at the level
of a batch rather than a chunk.

### Limits of the Evidence <a id="cb-limits" name="cb-limits"></a>

The evidence is one model, one host, one trace and one reference engine. The
model is Qwen3-0.6B with 28 layers, eight key-value heads and the tied head of
12.1; a larger model has a different balance of weight bytes and cache bytes,
moves $c\_\text{free}$ and the stall threshold, and changes the step model's
constants. The host is one RTX 4090 of the build box at its measured 1 TB/s and
165 TFLOP/s; the fitted `P_eff` and `β_eff` are lower than those peaks and
belong to the reference implementation, whose cache read goes through a `view`
plus a row copy per layer, so the fitted efficiency says nothing about vLLM's
kernels. The trace is the clipped Azure conversation trace with outputs capped
at 128; its length mix is prefill-heavy, and a decode-heavy chat or agent trace
would move the balance between chunked prefill and decode batching. The slot
store is the static 32-slot store of 2,560 tokens; paged blocks and prefix
hits change the cache room and therefore which admission the scheduler can
make, and those are 13.3 and 13.4.

The simulator is calibrated on the same host and model and compared with three
live loads per policy; its bands are only as good as the fitted step model and
the golden-schedule test, which checks order but not GPU time. The from-scratch
`RaggedLM` trails vLLM, and the notebook's profile attributes the gap to idle
time between kernels rather than kernel time; closing that gap needs graphs on
the pure-decode steps and the kernels of 12.2, neither of which the ragged step
uses. The ragged step is not captured in a graph, so its step time includes
the host launch cost of every kernel; the step-time sweep measures the launch
overhead in `t_ovh` and the limits section of 12.1's graph analysis applies to
it. The deterministic mode's cost is measured only on this engine and model,
and the structured-output masks are named as the next CPU cost but not measured
in a live structured-output arm; the exercise asks for that arm. The sweep's
budgets 64, 256 and 1,024 are three points around the free chunk, not a search
for the optimum, and the queueing and overload behavior past saturation is
[Scheduling under Overload](#sec_lm_overload_scheduling)'s.

### Open Questions <a id="cb-open" name="cb-open"></a>

**What the production gap costs.** The profile attributes the from-scratch
engine's distance from vLLM mostly to GPU idle time between kernels; the
ragged step is not graph-captured and its launch count grows with the number
of slots. A graph strategy for the ragged step — padded buckets, per-shape
captures, or a graph over the pure-decode rows only — and the amount of the gap
it closes without padding away the ragged step's advantage is open, and the
pure-decode exercise is one measurement of it.

**Choosing the budget from the objective.** The section's budget rule solves
for the chunk that holds a single inter-token limit at a known decode-row
count. A serving engine serves requests with different objectives and a mix of
prompt lengths; how to choose a per-step budget, or per-request chunk shares,
when the tokens have different deadlines and the decode count changes every
step is not settled. The weighted fairness and classes of 13.5 are the next
layer, and the budget is their token-denominated sibling.

**Composition-aware step models.** The fitted model's inputs are the decode
row count and the chunk size; a real step's time also depends on the decode
context lengths, the chunk's attention over its cached prefix, the number of
chunks in the step and whether speculative rows share it. A step model whose
features are the batch's composition would tighten the simulator's live
agreement above the 15% flag and let the scheduler choose budgets from a
prediction instead of a measurement; the features exist in `StepBatch`, but
the fitted form and its extrapolation to unseen mixes are open.

**Speculative rows in the ragged step.** The verification pass of
[Speculative Decoding](13_chapter_lm-12-inference.md#sec_lm_speculative)
runs $T = \gamma + 1$ queries per speculative row and a draft tree runs more;
their shapes are prefill-like passes against the full cache, and the budget and
mask of a ragged step that mixes them with decode rows and chunks are not
covered here. Whether speculative rows should ride in the free chunk or be
scheduled as chunks is a policy question the scheduler's four moves do not yet
have.

**Overlapping the CPU work in the book's own engine.** Asynchronous scheduling
and mask-ahead computation are named from vLLM V1 and XGrammar and left
outside the reference engine; the structured-output exercise asks for a
two-thread mask cell, but the general overlap — sampling ahead, detokenizing
off the critical path, building the next `StepBatch` while the GPU runs — is
the largest identified remaining component of the gap to a production server
and is not implemented in the notebook.

### A Checklist for a Continuous-Batching Engine <a id="cb-checklist" name="cb-checklist"></a>

1. **Make the step batch explicit.** Build a `StepBatch` with flat tokens,
   absolute positions, slot ids, sequence ids and segment boundaries; run all
   non-attention operators once on the flattened tokens and split only
   attention by sequence.
2. **Get the mask and the rotary positions right first.** Use the
   bottom-right-aligned causal mask for a chunk appended to a cache; the
   chunk's first rotary position is `n_computed`, not zero; check the exactness
   cell at chunk sizes 1, 7, 64 and 512 and on a mixed step of decode rows and a
   chunk.
3. **Assert the scheduler's invariants every step** — the budget is not
   exceeded, decode rows are at most `max_num_seqs`, no slot appears twice,
   no row writes a padding slot, every request is in exactly one state — and
   enforce `max_num_seqs < token_budget` so prefill cannot starve.
4. **Schedule decodes first, then running prefills, then admissions, then
   defer.** Keep the three policies in one loop with the admission condition
   and the chunk size as the only differences; a step with unused budget and a
   non-empty queue is a bug.
5. **Choose the budget from the free chunk.** Compute $c\_\text{free}$ from
   the roofline — $P/\beta - n\_\text{dec}$ for the weight term, more with the
   cache term — and the stall rate $\lambda t\_p$; hold the inter-token limit
   by solving for the chunk; quote the time to first token and the inter-token
   latency together for every chunked speedup.
6. **Keep padding harmless.** Padding rows are slots beyond `n_active` with
   `pos = 0`; never point them at a live slot, and test a step with padding
   beside a live row.
7. **Tie randomness to the request and position.** Use a per-request generator
   keyed by `(request, position)` so preemption and recompute change timing
   but not outputs; never use one global sampling stream.
8. **Check the schedule before the GPU.** Run the golden-schedule test
   between the live executor with a virtual clock and the simulator; compare
   batch compositions, admissions and retirements step by step, and flag any
   live point outside the simulator's seed band widened by 15%.
9. **Find the CPU critical path.** Profile the steady-state window for the
   GPU-busy fraction and the five largest kernels; compute structured-output
   masks one step ahead and schedule asynchronously where the engine allows;
   do not add a graph to a ragged step whose shapes change.
10. **Test the deterministic mode on the ragged step.** Under the engine's
    deterministic mode compare generated logits bitwise with the batch-one
    run across policies, chunk sizes and co-batched requests; name the first
    differing operation on failure and report tokens per second in both modes.

### What the Section Establishes <a id="cb-closing" name="cb-closing"></a>

A static batch wastes slot-steps whenever output lengths differ:
$U\_\text{static} = \sum\_i n\_i/(B \max\_i n\_i)$, averaging $1/H\_B$ for
exponential lengths and 46.9% for the four-row example of 10, 20, 40 and 80
tokens. Iteration-level scheduling makes the step the unit: it retires and
admits requests between steps, runs all non-attention operators on flattened
tokens once, and splits only attention per sequence — the ragged forward whose
mask is bottom-right-aligned (`key_idx <= q_pos`) and whose rotary positions
are the absolute positions, with `n_computed` for a chunk's first token. The
scheduler's four moves — decodes first, continue running prefills, admit while
budget and cache room remain, otherwise defer — assert their invariants every
step and enforce `max_num_seqs < token_budget`. The token budget rides prefill
chunks on memory-bound decode steps while $c \le c\_\text{free} = P/\beta -
n\_\text{dec}$ (about 150 tokens on the RTX 4090 with 16 decode rows, more
with the cache term), and chunking removes the stall fraction
$\lambda t\_p$ of unchunked prompts, which exceeds 1% at $\lambda =
0.01/t\_p$ (about 0.93 prompts per second for a 1,500-token prompt).
`d2l.ServeStepModel` fits the step time of [eq_lm_cb_step_time](#eq_lm_cb_step_time)
on held-out steps, the golden-schedule test ties the simulator to the live
executor, and the notebook's sweep compares static, prefill-first and chunked
policies and vLLM in tail time to first token, tail inter-token latency,
throughput and goodput, attributing the remaining gap to GPU idle time between
kernels. Between steps the engine samples, detokenizes, builds grammar masks
and schedules — the CPU critical path that asynchronous scheduling and
mask-ahead computation overlap — and its deterministic mode makes the ragged
step batch-invariant at a measured cost. The cache's static slots are the next
thing to replace, with blocks in 13.3.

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

The section makes four kinds of statements. The **identities and derivations**
— the slot utilization $\sum\_i n\_i/(B \max\_i n\_i)$ and its $1/H\_B$
expectation, the ragged mask rule `key_idx <= q_pos` and the rotary position
`n_computed`, the free chunk $c\_\text{free} = P/\beta - n\_\text{dec}$ with
its cache correction, the stall fraction $\lambda t\_p$ and its 1% threshold,
and the step-time model of [eq_lm_cb_step_time](#eq_lm_cb_step_time) — are
checked in the worked cases on numbers small enough to recompute. The
**implementation checks** — logits against the full forward at chunk sizes 1,
7, 64, 512 and on a mixed step at `atol = rtol = 1e-4` in float32, the BF16
gap reported without a threshold, the cache positions, the padding test, the
scheduler invariants and the golden-schedule equality between the live executor
and `SimExecutor` — are exact to tolerance and fail loudly. The **model
claims** — flat step time up to $c\_\text{free}$ and growth beyond, prefill-
first's higher tail inter-token latency above the stall rate against chunked
at a budget near $c\_\text{free}$, chunked's tail time to first token within
the seed spread of prefill-first except for the longest prompts, static's
earlier saturation by about $\mathbb{E}[\max\_B n]/\mathbb{E}[n]$, the
from-scratch engine trailing vLLM with the gap attributed to GPU idle time,
the simulator's per-load error with the 15% flag, and the deterministic-mode
cost — are measured on Qwen3-0.6B on this host against the notebook's policies
and vLLM under the stated protocol. The **directions from the literature** —
Orca's iteration-level scheduling and selective batching, SARATHI's chunked
prefill, Sarathi-Serve's stall-free budget, Vidur's simulator lessons, vLLM
V1's asynchronous scheduling and XGrammar's mask overlap — are stated where
the measurement agrees; the derivations carry, the measured magnitudes are the
notebook's and the host's.

### Summary <a id="summary-2" name="summary-2"></a>

- A static batch's slot utilization is $\sum\_i n\_i/(B \max\_i n\_i)$,
  averaging $1/H\_B$ for exponential lengths (0.37 at $B = 8$); four rows of
  10, 20, 40 and 80 tokens leave 53.1% of slot-steps idle. Continuous batching
  recovers those steps by retiring and admitting requests between steps, not by
  making the batch bigger.
- The ragged forward runs all non-attention operators once on flattened
  tokens, with positions, slot ids and sequence ids; attention is two calls per
  layer (decode rows at `q_len = 1`, chunks padded to the longest) with the
  mask `key_idx <= q_pos`, which is the bottom-right-aligned causal mask of a
  chunk appended to a cache. A chunk's output equals the rows of full causal
  attention; the rotary position of a chunk's first token is `n_computed`, not
  zero; padding rows never point at a live slot.
- The scheduler's step is four moves — decodes first, continue running
  prefills, admit while budget and cache room remain, otherwise defer — with
  invariants asserted every step and `max_num_seqs < token_budget` enforced so
  prefill cannot starve. Static, prefill-first and chunked are one loop with
  different admission conditions and chunk sizes; `add(req, prefilled=True)`
  is the hand-off hook for 13.8.
- The free chunk is $c\_\text{free} = P/\beta - n\_\text{dec}$ (about 150
  tokens on the RTX 4090 at $n\_\text{dec} = 16$, more with the cache term);
  past it a step grows at $2N/P$ per token — about 0.007 ms per token for
  Qwen3-0.6B. Unchunked, a prompt of $n$ tokens stalls every decode row for
  $t\_p(n) \approx 2Nn/P$ and occupies a fraction $\lambda t\_p(n)$ of the
  time, crossing 1% at $\lambda = 0.01/t\_p(n)$ (about 0.93 prompts per second
  for 1,500 tokens at peak).
- The step model $t\_\text{step} = t\_\text{ovh} + \max((W + n\_\text{dec} L
  k\_{\text{KV}})/\beta\_\text{eff}, 2N(n\_\text{dec} + c)/P\_\text{eff})$ is
  fitted by non-negative least squares on about 280 measured steps with 20%
  held out, and its fitted constants belong to the reference `RaggedLM`, whose
  cache read includes a `view` plus row copy per layer.
- Between two GPU steps the CPU samples, detokenizes, builds structured-output
  grammar masks and schedules; asynchronous scheduling and mask-ahead
  computation overlap that work. The engine's deterministic mode is 12.3's
  `d2l.det_mode` applied to the ragged step, bitwise across policies, chunk
  sizes and co-batched requests, with the cost in tokens per second reported.
- The sweep compares static, prefill-first (budget 2,048), chunked (64, 256,
  1,024) and vLLM at matching budgets in tail time to first token, tail
  inter-token latency, tokens per second and goodput; the from-scratch engine
  trails vLLM and the profile attributes the gap mostly to GPU idle time
  between kernels. A chunked speedup is never quoted without both tail
  latencies.

### Exercises <a id="exercises-2" name="exercises-2"></a>

1. **(check) Two budgets for a long prompt.** With a budget of 512 and 40
   decoding requests, compute the steps a 1,500-token prompt needs and the
   lower bound on its time to first token at the memory-bound step of the
   worked case; repeat at a budget of 64. State what each budget does to the
   tail inter-token latency of the 40 decode rows.
1. **(check) Why `is_causal=True` is wrong.** Explain why a square causal
   mask misaligns a chunk appended to a cached prefix, and write the correct
   bottom-right-aligned mask for a chunk of $c$ tokens starting after
   `n_computed` cached tokens: which keys may query $t$ see?
1. **(derive) The free chunk with the cache term.** Derive $c\_\text{free}$
   with the cache-read and attention terms for Qwen3-0.6B at $n\_\text{dec} =
   16$ and $L = 1{,}024$, and state the context above which the cache term
   dominates the weight term.
1. **(derive) Progress under the budget.** Show that with
   `max_num_seqs <= token_budget - 1` every prompt finishes its prefill within
   $\lceil n/(\text{token\_budget} - \text{max\_num\_seqs}) \rceil$ steps and
   no decode starves; say what breaks when `max_num_seqs` equals the budget.
1. **(measure) The budget sweep at 0.9 saturation.** Run the budget sweep at
   0.9 of each policy's saturation, predict the inter-token knee from the
   fitted $c\_\text{free}$ before looking at the curve, and compare the
   measured knee with the prediction.
1. **(measure) Graphs on the pure-decode steps.** After warm-up, capture the
   pure-decode steps through 12.1's `decode_step`, predict from the profile
   how much of the gap to vLLM they close and which cause remains, and measure
   the gap closed.
1. **(open) Structured output ahead of the step.** Build a structured-output
   arm with the grammar masks of
   [Structured Outputs and Constrained Decoding](11_chapter_lm-10-agents.md#sec_lm_structured_outputs)
   computed on the critical path and one step ahead on a second thread, and
   report the tail inter-token latency of both at three offered loads.
1. **(check) Static utilization.** For the four requests of 10, 20, 40 and 80
   output tokens, compute the slot utilization and the idle fraction; compare
   with $1/H\_4$ for exponential lengths and say which policy moves the
   utilization toward one.

## Paged KV Memory <a id="sec_lm_paged_kv" name="sec_lm_paged_kv"></a>

The reader runs 13.2's engine with a fixed 8 GiB pool at a load above the slot
store's saturation. The slot store reserves 2,560 tokens per slot, so an 8 GiB
pool of $114{,}688$ bytes per token holds 29 slots; the opening cell prints
those 29 slots, the mean live length, the fraction of reserved cache that holds
tokens, and the throughput. The fraction is about a fifth: the mean live
length is near 500 tokens, most of every 2,560-token slab is empty, and the
batch is capped by slots rather than by tokens. How can a sequence reserve only
what it holds? The answer replaces slots and fixed slabs by fixed-size blocks
located through a per-sequence table. What should two sequences that start the
same way share? That question is left to
[Prefix Caching and Shared-Prefix Workloads](#sec_lm_prefix_caching);
this section builds the allocation the sharing will stand on.

### Three Kinds of Waste <a id="paged-waste" name="paged-waste"></a>

The slot store's slab is the simplest allocation a serving engine can make: one
contiguous slab of $L\_\text{max}$ tokens per slot, allocated once, used from
the front by the request that owns the slot, freed when the request retires.
Its waste has three names, and only one of them is the slab's emptiness.
**Internal waste** is the unused tail inside a reservation — for a request of
$\ell$ tokens in a slab of $L\_\text{max}$, $L\_\text{max} - \ell$ tokens that
can hold nothing else while the request is alive. **External waste** is free
space outside the reservations that cannot be used although the pool has room:
a new request needs a contiguous reservation and the free gaps are each too
small or in the wrong place. **Duplication waste** is the same tokens stored
more than once — two requests that begin with the same system prompt keep two
copies of it — and it is the waste that sharing removes when the allocator can
share blocks.

`d2l.fragmentation_sim` shows the three on the clipped Azure trace than the
notebook uses. Three allocation policies run on the same arrivals and lengths:
a **reservation** policy that takes one $L\_\text{max}$ slab per request and
frees it on retirement (the slot store); an **oracle** policy that knows each
request's final length and reserves exactly $\ell$ tokens, placed to leave the
largest free gap; and **paging**, which hands out fixed blocks of $B$ tokens on
demand. The reservation and oracle policies differ only in internal waste, and
the oracle still fragments: even with perfect knowledge of every length, a
51-token request arriving to a pool whose free space is two 30-token gaps must
wait, and the simulator's occupancy curve shows the oracle's free fraction
rising while requests wait for a large enough gap. Paging removes both
internal (at most $B - 1$ tokens of tail per sequence, not $L\_\text{max}$
tokens) and external waste (every free block is the same size and serves any
request) and leaves duplication for the prefix cache. The opening cell's
occupancy curve is the reservation arm; the figure `fig_lm_paged_frag` overlays
reservation, oracle and paging on the same trace.

| allocation | internal waste per request | external waste | duplication |
|---|---|---|---|
| slot store (reservation, $L\_\text{max}$) | $L\_\text{max} - \ell$ | none while a free slot exists | yes: repeated prompts stored twice |
| exact-length slabs with an oracle | none | yes: free gaps too small or scattered | yes |
| paged blocks of $B$ | at most $B - 1$ (mean $(B - 1)/2$ for uniform residue) | none: every free block is usable | yes; removed by sharing in 13.4 |

The distinction matters because the fixes are different. Paging does not shrink
the cache; it removes the waste around the cache. The bytes per token of a real
key and value are unchanged by paging, and shrinking those bytes is a different
axis — [KV-Cache Quantization](13_chapter_lm-12-inference.md#sec_lm_kv_quantization)
reduces the bits stored per entry and
[Latent Attention and Cross-Layer KV Sharing](15_chapter_lm-14-architectures.md#sec_lm_mla)
changes the cache's shape; grouped-query attention and the other architectural
reductions of
[The KV Cache and Cache Reduction](17_chapter_transformers-01-the-transformer-block.md#sec_kv-cache)
shrink the values stored before paging gets to them. What paging does is let
the pool hold the tokens requests actually hold rather than the tokens they
might have grown to. On the notebook's trace that turns 29 slots into enough
blocks for about five times as many concurrent sequences at the same 8 GiB, and
the concurrency gain is the section's first quantitative claim.

### Blocks and Block Tables <a id="paged-tables" name="paged-tables"></a>

A **block** is a fixed-size run of $B$ token positions. The pool is one tensor
per layer for keys and one for values, with shape $[\text{num\_blocks}, B,
H\_{kv}, d\_h]$: block $b$'s key for token offset $o$ is the slice
`pool[b, o]`, and there is no requirement that block $b$ and block $b + 1$
belong to the same sequence. A sequence's tokens are placed in any physical
blocks, tracked by its **block table** — one integer per logical block of the
sequence. Logical position $t$ of a sequence is stored at physical block

$$\text{physical} = \text{table}[\lfloor t / B \rfloor], \qquad
\text{offset} = t \bmod B,$$

and the key written there occupies `pool[physical, offset]`. The table has
$\lceil \ell / B \rceil$ entries for a sequence of $\ell$ tokens, the last
entry pointing at the partial block that holds the tail; the logical order is
recovered on read by the table, so attention over a set of blocks in any
physical order gives the same softmax over the same keys. That is the
online-softmax identity of [Section 10.5](16_chapter_attention-02-positional-information.md#eq_online-softmax)
restated for blocks: a block is one tile of keys, and the attention accumulates
their partial softmaxes in table order rather than physical order.

The cache's bytes are unchanged by the layout. For Qwen3-0.6B the key–value
bytes per token are $k\_{\text{KV}} = 2 L H\_{kv} d\_h e = 2 \times 28 \times 8
\times 128 \times 2 = 114{,}688$ bytes (112 KiB), from
[eq_kv-cache-bytes](17_chapter_transformers-01-the-transformer-block.md#eq_kv-cache-bytes);
a block of $B = 16$ tokens is therefore $16 \times 114{,}688 = 1{,}835{,}008$
bytes, 1.75 MiB across all 28 layers, or 64 KiB per layer (keys and values
together, $2 \times 16 \times 8 \times 128 \times 2 = 65{,}536$ bytes). For
Qwen3-30B-A3B, whose 48 layers have four key–value heads of width 128 in
BF16, $k\_{\text{KV}} = 2 \times 48 \times 4 \times 128 \times 2 = 98{,}304$
bytes (96 KiB) per token and a $B = 16$ block is 1.5 MiB. The pool is the only
place cache bytes live; the block table's four bytes per block per sequence are
the metadata that the allocator adds, and they are tiny beside 1.5 MiB a block
([Expected Waste and the Concurrency Gain](#paged-derivation) carries the
accounting).

Allocation is **on demand**, one block at a time as tokens arrive. A request
admitted with an empty table asks the allocator for block 0 when its first
token is written, block 1 when position $B$ arrives, and so on; a block is
allocated when $\ell \bmod B = 0$ on an append, and a sequence's table grows by
one entry at a time. The allocator's state is therefore a **free list** of
block ids and a **reference count** per block, and nothing else: there is no
compaction, no moving of blocks, and no reservation of tokens a sequence has
not produced. `d2l.BlockAllocator` holds the free list and the counts;
`d2l.PagedKV` is the store built on it. `PagedKV` implements the `KVCache`
protocol of [A Fast Decoder on One GPU](13_chapter_lm-12-inference.md#fast-invariants)
(`append`, `view`, `copy_slot`, `copy_cols`, `reset`, `nbytes`) and the
`KVManager` methods that 13.2's scheduler and ragged forward need, plus the
operations of this section: `fork`, `truncate`, `blocks_of`, `adopt_prefix`
and `copy_block`. `copy_slot` on a paged store swaps two block tables and moves
no cache bytes, which is what `d2l.FastGenerator.free`'s compaction would cost
here; `nbytes` counts the pool's blocks in use times $B k\_{\text{KV}}$ plus
the four-byte table entries; and `adopt_prefix` installs blocks already holding
a prefix into a sequence's table, the hook the prefix cache and the
disaggregation hand-off use.

### The Allocator and Its Invariants <a id="paged-allocator" name="paged-allocator"></a>

The allocator is a free list and a reference-count array, and every operation
is checked against five invariants. Call them **I1** to **I5**. **I1:** a
block is either free or referenced, never both — its reference count is zero
exactly when it is in the free list, and positive exactly when it is not.
**I2:** a block's reference count equals the number of table entries that point
at it — every sequence's table that maps a logical block to physical block $b$
contributes one, and no other reference exists. **I3:** every sequence's table
has length $\lceil \ell / B \rceil$ for its current length $\ell$, and every
logical block except the last is full of tokens; the last holds $\ell \bmod B$
tokens, or $B$ if the length is a multiple of $B$. **I4:** a shared block —
one whose reference count is at least two — is never written in place; any
write into a shared block first copies the block with `copy_block`, updates the
writing sequence's table and decrements the old block's reference count, so the
other sharers see their tokens unchanged. **I5:** freeing everything returns
every block to the free list exactly once — the free-list length plus the
number of referenced blocks equals the pool's block count, and no block is
listed twice.

The operations generate the invariants' coverage. `allocate` pops a block from
the free list and sets its reference count to one; `free` decrements a
block's count and pushes it back on the list when the count reaches zero;
`inc_ref` and `dec_ref` are the sharing operations a `fork` or an `adopt_prefix`
performs; `append` writes a token at the sequence's next position, allocating a
new block and adding a table entry when the position is a multiple of $B$, and
performing the copy-on-write of I4 when the position falls inside a block whose
reference count is above one. `truncate` drops table entries past a new length
and decrements their blocks' references (the rollback operation a speculative
decoder needs), and `fork` copies a sequence's table, increments every block's
reference count, and returns the new sequence's table; the two tables now share
all of their blocks until the first write diverges. `d2l.BlockAllocator` exposes
these operations and a `check_invariants` method that walks the tables, the
free list and the reference counts and returns a dict of violations, one entry
per invariant.

The notebook runs the property test before any timing: 20,000 random
operations — allocate, append, fork, free and evict, drawn at two seeds — with
the invariants checked after every operation; a failing invariant stops the
notebook. The generator includes the operation that breaks the most common
implementation: two sequences forked from a shared partial last block, with one
of them appending into that block. If the allocator writes in place, the other
sequence's tail is corrupted, and the failure appears only when the two
sequences diverge inside a shared block and only when the last block is
partial — which is why the property test weights forks of prompts whose length
is not a multiple of $B$ heavily. The API's `blocks_of(seq)` returns a
sequence's table for the kernel and for the fork check; `copy_block(src)` returns
a fresh block with the same content and reference count one, and `evict` (the
prefix cache's operation, previewed here) frees a block only when its count has
fallen to zero. With I1 to I5 holding, the pool is a conservative allocator:
every referenced block belongs to at least one sequence's table, no block is
lost, and no live token is overwritten.

### The Paged Read <a id="paged-kernel" name="paged-kernel"></a>

Reading the cache of a paged sequence is the decode attention kernel of
[Decode Attention Kernels](13_chapter_lm-12-inference.md#sec_lm_decode_kernels)
with one indirection. The contiguous kernel walks a slab from column zero to
`kv_len`; the paged kernel walks logical positions $t = 0, \dots,
\text{kv\_len} - 1$, computes `physical = table[row, t // B]` and `offset = t
% B` inside the key loop, and loads the key and value at `pool[physical,
offset]`. It loads one physical block of $B$ tokens at a time rather than a
contiguous run, and the block table is the only new input. `d2l.paged_decode_attention`
is that variant, with the block size a parameter and 16 as its default, and it
is the kernel behind `PagedKV`'s `view`; the reference gather
`d2l.paged_attention_ref` stays owned by this section as the oracle. The
online-softmax accumulation makes the physical order irrelevant: the kernel
processes blocks in logical order and accumulates their partial triples as the
contiguous kernel accumulates key tiles, so a chunk's attention over the cached
prefix plus the chunk is the same computation and the same exactness argument
as 13.2's ragged forward.

The reference gather is the straightforward version a reader can check by
hand. For each layer it allocates a contiguous buffer of $\ell$ key columns and
$\ell$ value columns, copies each block's tokens from its physical position
into logical positions $jB, \dots$, then runs an explicit attention over the
buffer. It is exact to a float tolerance and deliberately slow: the copy reads
and writes the whole cache once per layer per attention call, so on a long
context the gather can dominate the step time and hide the kernel's cost. The
notebook therefore reports the gather time separately from the kernel time and
uses 12.2's `paged_decode_attention` as the fast path inside `RaggedLM`; the
exactness cells compare the reference gather, the paged kernel and the
contiguous attention against each other at $B$ in $\lbrace 1, 4, 16 \rbrace$
with float32 and `atol = 1e-5`, and the end-to-end logits of `RaggedLM` on
`PagedKV` against the full-sequence forward at `atol = rtol = 1e-4`.

The cost of the indirection is a few percent and depends on the block size.
On the notebook's host and at 32,768 tokens, 12.2's kernel reads a paged cache
3.2% slower than a contiguous one at $B = 16$, 19% slower at $B = 1$ (one table
lookup per key and no coalescing across a block), and about 1.5% slower at
$B = 256$ (a few table lookups against long contiguous runs); the same sweep
appears as the exercise of this section at $B$ in $\lbrace 1, 16, 256 \rbrace$
and three contexts. The table's lookup and the multiply that computes the
physical address happen once per logical block, and the loss is the memory
system's loss of coalescing when consecutive logical blocks sit in
nonadjacent physical pages. The table itself is small — four bytes per block,
a few kilobytes for a sequence at a long context — and stays in cache; on a
batch of sequences the table is indexed by row and logical block, so the
kernel's address arithmetic is a row offset plus a table read.

The one-difference relative is **vAttention**. Instead of an application-level
block table and a kernel that reads it, a virtual-memory allocator reserves a
contiguous virtual address range for the cache and maps physical pages behind
it with the operating system's page tables; the cache appears contiguous to
every kernel, so an ordinary contiguous kernel works unchanged. The difference
is where the indirection lives: a table the kernel reads once per block at
$B = 16$ tokens, or a hardware page table whose entries are at the granularity
of a page — kilobytes, not sixteen tokens — with the translation done by the
memory-management unit on every access. The coarse page granularity makes the
last-page waste larger than paging's $(B - 1)/2$ tokens and makes prefix
sharing coarser; in exchange the kernel keeps its contiguous fast path and any
existing attention implementation can read the cache. The section's paging is
the kernel-side alternative; both remove the reservation waste, and the
comparison is the same design choice at two levels.

### Copy-on-Write and Forking <a id="paged-fork" name="paged-fork"></a>

Two operations ask for two sequences to start from one table: parallel
sampling of $n$ outputs from one prompt and beam search. `PagedKV.fork`
returns a second sequence whose table is a copy of the first's and increments
the reference count of every block in the table; no cache bytes move. The two
sequences share all of their prompt's blocks, including the partial last block
that holds $r = P \bmod B$ tokens, and the sharing is safe only under the
allocator's I4: when either sequence appends a token into the shared partial
block, the allocator copies that block, installs the copy in the appending
sequence's table and decrements the old block's count. The first divergent
write costs one block copy; after it the sequences have separate last blocks
and share only the full prompt blocks, which neither will write again.

The block count after a fork has a closed form. A prompt of $P = qB + r$ tokens
occupies $q = \lfloor P/B \rfloor$ full blocks and the partial block with $r$
tokens; $n$ samples that each generate $T$ tokens first append inside the
partial block and then allocate the blocks their outputs need. Each sample's
numerator after the prompt is $r + T$ tokens inside blocks, $\lceil (T +
r)/B \rceil$ blocks including the shared partial one, so the $n$ samples hold

$$\lfloor P/B \rfloor + n \lceil (T + r)/B \rceil$$

blocks together, with $n - 1$ partial copies — the first sample to write keeps
the original partial block, and the other $n - 1$ each copy it once. Without
sharing, each sample would hold $\lceil (P + T)/B \rceil$ blocks and the total
would be $n \lceil (P + T)/B \rceil$. For the parsed case $P = 70$, $B = 16$,
$r = 6$, $q = 4$, $T = 20$ and $n = 3$: the formula gives $4 + 3 \times
\lceil 26/16 \rceil = 4 + 6 = 10$ blocks with two partial copies, against
$3 \times \lceil 90/16 \rceil = 3 \times 6 = 18$ blocks without sharing; the
notebook's fork cell checks the block count against the formula exactly and
prints the two counts. For Qwen3-0.6B's 1.75 MiB blocks the difference is 17.5
MiB against 31.5 MiB for the three samples.

Beam search is the same fork repeated per step with a different fan-out. A beam
of width $w$ at a step expands $p$ distinct parent sequences into $w$ children
(where $p \le w$ is the number of parents that produced at least one surviving
child); each parent can give one child its partial block in place — the child
keeps the parent's last block and appends into it — and every other child of
that parent needs its own copy of the partial block. At most $w - p$ copies
occur in the step, because each of the $p$ parents saves one copy by the
in-place continuation; the exercise derives the bound and checks it on a
width-4 beam with two parents. The same reference counting serves rollback:
`PagedKV.truncate` drops the table entries past a length and decrements their
blocks, so a speculative verifier that rejects a suffix keeps the accepted
prefix's blocks and returns the rejected blocks to the free list, and a
`fork`ed speculative branch that is abandoned is freed by the same path. The
prefix cache of 13.4 extends the same table with blocks that are shared across
requests rather than within one request's samples; `adopt_prefix` is the
operation that installs such blocks in a new sequence's table.

### What the Notebook Measures <a id="paged-notebook" name="paged-notebook"></a>

The notebook asks how much concurrency paging buys for the same pool and what
the block size costs. The model is Qwen3-0.6B; the engine is `RaggedLM` with
13.2's chunked scheduler at a budget of 256 and `max_num_seqs = 128`; both
stores are given an 8 GiB pool, and the equality is asserted after tables and
scratch to within 1%. The opening cell runs 13.2's engine on the slot store at
a load above its saturation and prints the 29 slots, the mean live length, the
useful fraction of the reserved cache and the throughput. The trace is the
clipped Azure conversation trace of
[Workloads and Service Objectives](#sec_lm_serving_workloads)
with its window and seed recorded.

Property tests come first. The allocator's five invariants are checked after
every one of 20,000 random operations — allocate, append, fork, free and evict
— at two seeds; a failing invariant stops the notebook before any timing cell
runs. The random generator includes forks of prompts with partial last blocks
and appends by one child into the shared block, which is the I4 case, and its
final state is checked with `check_invariants` for leaked and double-listed
blocks. The exactness cell follows allocation: `d2l.paged_attention_ref`
against contiguous attention in float32 at `atol = 1e-5` for $B$ in
$\lbrace 1, 4, 16 \rbrace$; 12.2's paged kernel against the reference at the
same block sizes; the end-to-end logits of `RaggedLM` on `PagedKV` against the
full-sequence forward at `atol = rtol = 1e-4`; and `FastGenerator.generate(...,
sampling=None)` with a `PagedKV` installed against the slot store in float32,
requiring equal token ids. The gather time of the reference is measured and
reported separately from the kernel time, so no timing row mixes the two.

The sweep gives `SlotKV` at 2,560 tokens per slot and `PagedKV` at $B = 16$ the
same 8 GiB and the same trace at six loads, three live seeds and five simulated
seeds; it records concurrency over time, the useful fraction of the pool,
throughput, goodput and the tail latencies, with vLLM's curve read from the
committed artifact. Concurrency over time is the curve the opening cell
promises: the slot store's concurrency is a flat line at 29 slots while the
paged store's concurrency rises with the load until the token pool, the decode
step or the batch limit binds. The block-size sweep runs $B$ in $\lbrace 1, 4,
8, 16, 32, 64, 128 \rbrace$: measured waste per sequence against
$(B - 1)/2$ with its band, gather time per layer for a 32-sequence batch, and
the prefix hit rate on the Mooncake excerpt as a preview of 13.4 (hits only on
full blocks; the excerpt is downscaled, one 512-token block id to one 32-token
page, and the downscaling is stated). The fork cell runs $n$ in $\lbrace 1, 2,
4, 8 \rbrace$ samples from one prompt with copy-on-write and compares the
blocks used with the formula and with no sharing. The claims that survive the
noise are four: with equal pool bytes the paged store raises the
concurrent-sequence count by the factor derived from the clipped length
distribution before the run and then measured, raising saturation throughput up
to where decode turns compute- or cache-read-bound; below saturation the
latencies are unchanged within noise; measured waste matches $(B - 1)/2$ with
its band, and the counterexample of equal-length sequences breaks the
uniform-residue assumption; and block counts after a fork equal the formula
exactly. The reused pieces are `d2l.KVCache` and `KVPolicy.make_cache` of 12.1,
`d2l.paged_decode_attention` of 12.2, `d2l.KVManager`, `d2l.SlotKV`,
`d2l.RaggedLM`, `d2l.ContinuousScheduler`, `d2l.ServeStepModel` and
`d2l.SimExecutor` of 13.2, `d2l.config_memory` for the hybrid-state table, and
`d2l.load_trace`, `d2l.replay` and `d2l.latency_report` of 13.1.

<!-- Figure slot: fig_lm_paged_tables: three sequences, their block tables, one shared block with reference count 2, the free list; drawn from live allocator state. -->
<!-- Figure slot: fig_lm_paged_frag: occupancy over time under reservation, the length oracle, and paging. -->
<!-- Figure slot: fig_lm_paged_curves: tokens per second, goodput, tail time to first token and concurrent sequences against offered load for the two stores and vLLM. -->

### Expected Waste and the Concurrency Gain <a id="paged-derivation" name="paged-derivation"></a>

The waste of a paged sequence is the unused tail of its last block. A sequence
of $\ell$ tokens occupies $\lceil \ell / B \rceil$ blocks and therefore
$\lceil \ell / B \rceil B - \ell$ unused token positions, which lies in
$\lbrace 0, 1, \dots, B - 1 \rbrace$ and equals the complement of the residue
$\ell \bmod B$ in that range. If the residues of the trace's lengths modulo $B$
are uniform on $\lbrace 0, \dots, B - 1 \rbrace$ — the natural model for lengths
on the scale of many blocks — the waste is uniform on the same set, with mean
$(B - 1)/2$ and variance $(B^2 - 1)/12$. For $B = 16$ that is 7.5 tokens of
waste per sequence and a standard deviation of $\sqrt{21.25} \approx 4.6$
tokens; for $B = 1$ the waste is zero. The uniform-residue assumption is the
one the equal-length counterexample breaks: if every request's length is a
multiple of $B$, every residue is zero and the waste is zero (better than the
mean); if every length is $1 \bmod B$, every sequence wastes $B - 1$ tokens
(worse than the mean). The notebook's band around $(B - 1)/2$ is drawn from the
clipped trace's actual residues and the counterexample is printed beside it.

The concurrency gain compares two stores given the same pool. Let the pool
hold $C$ token positions and let the trace's mean live length be $\bar\ell$.
A **reservation** store with maximum length $L\_\text{max}$ holds
$\lfloor C / L\_\text{max} \rfloor$ slots, independent of the lengths it is
actually given: its capacity is set by the longest possible request. The
**paged** store spends, per live sequence, $\bar\ell$ tokens of content plus
$(B - 1)/2$ tokens of expected waste, so it holds about
$C/(\bar\ell + (B - 1)/2)$ sequences. The ratio is the concurrency factor

$$G(B) = \frac{L\_\text{max}}{\bar\ell + (B - 1)/2},$$

the number of concurrent sequences paging carries per sequence the slot store
carries at the same pool bytes. For the notebook's 64-request pool with
$L\_\text{max} = 4{,}096$ tokens, mean length $\bar\ell = 500$ and $B = 16$,
$G(16) = 4{,}096 / (500 + 7.5) = 8.07 \approx 8.1$: one reservation slot buys
the tokens of about eight paged sequences. For the opening cell's 8 GiB pool
with $L\_\text{max} = 2{,}560$ and the same mean, $G = 2{,}560 / 507.5 = 5.04$,
about five times the 29 slots. The ratio is computed from the trace's clipped
length distribution before the run and then measured from the concurrency-over-
time curve; the measured ratio sits inside the seed band around the predicted
one, and the saturation throughput rises by the same factor until the decode
step turns compute- or cache-read-bound.

Two smaller accounting terms enter the equal-bytes comparison. The block
table's four bytes per block per sequence add $4 \lceil \ell/B \rceil
\approx 4\ell/B$ bytes per sequence — for $\ell = 500$ and $B = 16$ about 128
bytes against the 57 MB of cache tokens, a few parts per million — and the
allocator's free list and reference counts are a few bytes per block of the
pool. The notebook asserts that both stores are given equal bytes after tables
and scratch within 1%, and the ratio $G$ is reported against the paged store's
actual usable token count rather than its nominal pool. The block-table
overhead also enters the choice of $B$ below: it is the term that shrinks with
block size, while the waste grows with it.

### Choosing the Block Size <a id="paged-blocksize" name="paged-blocksize"></a>

The block size is a design variable with three opposing terms. **Waste** grows
with $B$: the expected $(B - 1)/2$ tokens of tail per sequence cost
$(B - 1) k\_{\text{KV}}/2$ bytes. **Bookkeeping** shrinks with $B$: a block
table's $4 \lceil \ell/B \rceil$ bytes per sequence, and the allocator's
per-block metadata, cost less as blocks get larger. **Kernel overhead** also
shrinks with $B$: the paged read does one table lookup, one multiply and one
block load per $B$ tokens, so the per-token address cost and the lost
coalescing at block boundaries fall as $B$ grows. Written as an expected cost
per sequence in bytes, with $g$ the per-block kernel and gather cost expressed
in bytes — measured from the gather time per layer for a 32-sequence batch —
the three terms are

$$\text{cost}(B) \approx \frac{B - 1}{2} k\_{\text{KV}} + \frac{(4 + g)\\,\ell}{B},$$

whose derivative gives the optimum $B^\ast = \sqrt{2(4 + g)\ell / k\_{\text{KV}}}$.
The formula shows the movement the exercise asks for: $B^\ast$ grows as the
square root of the mean length, so a longer-length trace prefers larger blocks.
It also shows why the pure byte terms alone cannot set the block size: with
$k\_{\text{KV}} = 114{,}688$ bytes per token, the waste term already costs
more than 57 kB per token of block size while four bytes of table entry is
tiny, and the optimum of the byte terms alone would be $B = 1$; the kernel's
per-block cost $g$ and the memory system's preference for loading a block at a
time are what push $B$ up, and the measured gather-time curve sets $g$. The
notebook's block-size sweep measures each term over $B$ in $\lbrace 1, 4, 8,
16, 32, 64, 128 \rbrace$: measured waste per sequence against $(B - 1)/2$,
gather time per layer for a 32-sequence batch, and the prefix hit rate on the
Mooncake excerpt.

The fourth term is not in the byte formula and is the reason the block size is
capped from above: **prefix-cache granularity**. A prefix cache matches and
stores whole blocks (13.4), so a match can share at most the blocks on which two
requests agree; a coarser block rounds a partial agreement down to the whole
block and loses the hits inside it. The block-size sweep's hit-rate column is
the preview: at $B = 1$ everyone can share every token, at $B = 16$ a match
must agree in 16-token pages, and at $B = 128$ the hit rate falls further on
the Mooncake excerpt's block-hash structure (downscaled to 32-token pages for
the preview, as stated). The exercise asks the reader to predict the fitted
byte optimum before looking at the hit-rate loss and then to see where the
sweep's combined curve turns. Production engines settle at $B = 16$ on NVIDIA
hardware — a compromise among waste, kernel loads and prefix granularity —
with larger blocks on some accelerators. The hybrid models' layer types add a
second granularity (below).

**Hybrid and recurrent layers.** Not every layer's state is a growing cache.
A full-attention layer keeps $k\_{\text{KV}}$ bytes per token for every token it
holds; a sliding-window layer keeps at most the window's tokens and frees the
blocks outside it; a recurrent or state-space layer keeps a fixed state per
sequence, independent of length — for Qwen3.5-2B the configuration's recurrent
state is about 18 MiB per sequence, an arithmetic figure read from the
configuration and not asserted by a run, since no engine is built for it here.
A recurrent layer's state is not a sequence of tokens to page: its whole value
at a prefix boundary is one fixed-size vector per layer, so a prefix is
cacheable only at saved snapshot boundaries, not at every block; a sliding
window's allocator frees a block as soon as the window passes it, which needs a
reference-counted view of positions rather than a linear table. `d2l.config_memory`
computes the per-sequence state bytes from the configuration, and the table
below records the three types' differences; the `Hybrid KV Cache Manager` of
vLLM is the production allocator that keeps full, sliding-window and recurrent
layers in one pool with their different granularities.

| layer type | state per sequence | grows with length? | freeable / cacheable unit |
|---|---|---|---|
| full attention | $2 L H\_{kv} d\_h e$ bytes per token | yes | block of $B$ tokens |
| sliding window | at most the window's tokens | up to the window | blocks outside the window are freed |
| recurrent / SSM | fixed state per layer (about 18 MiB per sequence for Qwen3.5-2B, from config) | no | snapshot at saved prefix boundaries only |

### Worked Cases: A 10 GiB Pool, a Fork and the Concurrency Factor <a id="paged-worked" name="paged-worked"></a>

**A 10 GiB pool of Qwen3-30B-A3B.** Qwen3-30B-A3B has 48 layers, four
key–value heads of width 128 and two-byte BF16 entries, so
$k\_{\text{KV}} = 2 \times 48 \times 4 \times 128 \times 2 = 98{,}304$ bytes
(96 KiB) per token. At $B = 16$ a block holds $16 \times 98{,}304 =
1{,}572{,}864$ bytes, 1.5 MiB. A 10 GiB pool has $10 \times 2^{30} =
10{,}737{,}418{,}240$ bytes, which is
$\lfloor 10{,}737{,}418{,}240 / 1{,}572{,}864 \rfloor = 6{,}826$ blocks, or
$6{,}826 \times 16 = 109{,}216$ token positions. The expected waste is
$(B - 1)/2 = 7.5$ tokens per sequence, so at a mean live length of 500 tokens
the pool holds about $109{,}216 / (500 + 7.5) = 215$ concurrent sequences. The
reservation store at the same 10 GiB with $L\_\text{max} = 4{,}096$ tokens per
slot holds $\lfloor 10{,}737{,}418{,}240 / (4{,}096 \times 98{,}304) \rfloor =
26$ slots, and the concurrency factor is $215/26 \approx 8.1$, matching
$G(16) = 4{,}096 / 507.5 = 8.07$. The block table adds 4 bytes per block per
sequence: 500 tokens need 32 entries, 128 bytes per sequence against the 500
$\times$ 98,304 = 49.2 MB of its cache tokens, five parts per million.

**A 70-token prompt forked three ways.** A prompt of $P = 70$ tokens at
$B = 16$ has $q = \lfloor 70/16 \rfloor = 4$ full blocks and a partial block
with $r = 70 \bmod 16 = 6$ tokens. Three samples each generate $T = 20$ tokens
with copy-on-write: the formula
$\lfloor P/B \rfloor + n \lceil (T + r)/B \rceil = 4 + 3 \times \lceil 26/16
\rceil = 4 + 3 \times 2 = 10$ blocks, with $n - 1 = 2$ partial copies — the
first sample to write keeps the original partial block and the other two copy
it once each. Without sharing the three samples need $3 \times \lceil (70 +
20)/16 \rceil = 3 \times \lceil 90/16 \rceil = 3 \times 6 = 18$ blocks. In
Qwen3-0.6B bytes (1.75 MiB a block) the saving is 17.5 MiB against 31.5 MiB;
the fork cell checks the two block counts against the formula exactly.

**The concurrency factor for 64 requests.** With 64 requests, maximum length
4,096 tokens and mean length 500, the reservation store's slot count is 64 by
construction; the paged store at $B = 16$ holds about
$64 \times 4{,}096/(500 + 7.5) = 8.07$ times as many, $G = 8.1$ per slot. The
opening cell's 8 GiB pool with 2,560-token slots is the same arithmetic with
$L\_\text{max} = 2{,}560$: 29 slots and $G = 2{,}560/507.5 = 5.04$. If the
trace's mean live length were 250 instead of 500, $G$ would be
$2{,}560/(250 + 7.5) = 9.94$ — the gain is largest at short mean lengths
against the maximum, which is exactly the slot store's inefficiency. The
counterexample: lengths all equal to 500 with residues $500 \bmod 16 = 4$ have
waste $16 - 4 = 12$ tokens, not the uniform mean 7.5, so the measured waste on
that trace sits above the band and the text reports the residue distribution
that explains it.

### The Paged Kernel in Detail <a id="paged-kernel-detail" name="paged-kernel-detail"></a>

The paged kernel adds two instructions to the contiguous kernel's inner loop
for every logical block of $B$ tokens: a load of the block-table entry and an
integer multiply and add to form the physical address, then a load of the
block's $B$ keys and values at that address. The table load is one 4-byte read
per block of 16 tokens and is cached after its first use; the coalescing loss
is the real cost, because two consecutive logical blocks need not be adjacent
in physical memory and the kernel must issue a block load and a block address
separately for each. On the notebook's host the measured slowdowns at 32,768
tokens are 19% at $B = 1$ (a table lookup and a multiply for every single key,
with no coalesced run longer than one token), 3.2% at $B = 16$ (one lookup per
16 tokens, a few nonadjacent transitions per 128-token tile), and about 1.5% at
$B = 256$ (long runs and negligible table cost). Those three points are the
exercise's sweep with 12.2's kernel inside the engine, and they are the
kernel-side half of the block-size choice: $B$ large enough that the address
cost is negligible, small enough that waste and prefix granularity stay small.

The reference gather's cost is different and is reported separately. For a
batch of 32 sequences at 32,768 tokens, one layer's contiguous buffer holds
$32 \times 32{,}768 \times 4{,}096$ bytes (keys and values, eight key–value
heads of width 128 at two bytes) = 4.29 GB, copied from the pool and copied
back out by attention; the gather reads and writes the cache at least once
before attention reads it, so its time grows with the batch times the context
and can dominate the layer's decode time at long contexts. The notebook's
step-time sweep reports the gather arm beside the 12.2 kernel arm so the gap
is attributed to the copy rather than to paging; `PagedKV`'s `view` returns the
block table and the pool to the kernel, and the kernel walks them without
materializing a contiguous buffer. The `d2l.paged_attention_online` helper is
the online-softmax check only: it iterates over the blocks in table order,
applies the merge identity of [eq_online-softmax](16_chapter_attention-02-positional-information.md#eq_online-softmax)
block by block, and matches the gather's output, which is the identity the
kernel relies on. The paged kernel is also where the block size meets 12.2's
split-KV: the split over the key axis walks logical blocks rather than the
contiguous columns, and the split count follows `kv_len` as in 12.3's
deterministic mode.

### The Evaluation Protocol and Artifacts <a id="paged-protocol" name="paged-protocol"></a>

The protocol fixes the pool, the trace, the seeds and the equal-bytes
comparison. The host, GPU, driver and library versions, Qwen3-0.6B, the
clipped Azure conversation trace's window, the chunked scheduler's budget 256
and `max_num_seqs = 128`, and the seeds are printed at the top of the notebook
and recorded in the artifact. The allocator property test runs before every
other cell at two seeds with 20,000 operations each and stops the notebook on a
violated invariant; the exactness cells — the reference gather against
contiguous attention at `atol = 1e-5` for $B$ in $\lbrace 1, 4, 16 \rbrace$,
12.2's kernel against the reference, `RaggedLM`'s logits on `PagedKV` against
the full forward at `atol = rtol = 1e-4`, and `FastGenerator.generate` against
the slot store with equal token ids — run before any timing. The two stores are
given equal bytes after tables and scratch, asserted within 1%, and the
assertion is recorded with the sweep.

The sweep runs six loads for each store, with three live seeds and five
simulated seeds at each load, and reports concurrency over time, useful
fraction, throughput, goodput and tail latencies as percentiles with intervals;
vLLM's rows are read from the committed artifact. The block-size sweep runs $B$
in $\lbrace 1, 4, 8, 16, 32, 64, 128 \rbrace$ and records measured waste per
sequence with its band, gather time per layer for a 32-sequence batch, and the
Mooncake excerpt's prefix hit rate with the downscaling stated (one 512-token
block id to one 32-token page). The fork cell's block counts are exact against
the formula and reported with the no-sharing count. The artifacts are
`lm-paged-block-sweep` (the block-size rows, the waste bands, gather times and
hit rates), the 13.3 rows of the curves file with one row per store, load and
seed, and the property-test and exactness-check logs; the figures draw the
tables, occupancy and curves from those rows. The host and the seed are
recorded so a reader can regenerate a row with the same trace window and
tokenizer.

### Related Methods and Contrasts <a id="paged-relations" name="paged-relations"></a>

The section's allocation model is the **PagedAttention** memory-management
model: the waste breakdown of reservation, oracle and paging, the block pool
with per-sequence block tables, the reference-counted sharing and the
copy-on-write fork are restated here in the book's own allocator and store.
The one-difference relative is **vAttention**, whose virtual-memory mapping
keeps the cache contiguous to the kernel and puts the indirection in hardware
page tables; the comparison is stated in [The Paged Read](#paged-kernel) and
the trade is granularity against kernel fast path. **FlashInfer** and the
production kernels carry paged layouts in their APIs; vLLM's
[Paged Attention](https://docs.vllm.ai/en/latest/design/paged_attention.html)
and [KV cache manager](https://github.com/vllm-project/vllm/blob/main/vllm/v1/core/kv_cache_manager.py)
are the block pool and manager to read after the notebook, and the
[Hybrid KV Cache Manager](https://docs.vllm.ai/en/latest/design/hybrid_kv_cache_manager.html)
is the one-allocator relative for full, sliding-window and recurrent layers.
The compact [nano-vllm](https://github.com/GeeeekExplorer/nano-vllm) is a short
block manager, and the [Inside vLLM](https://blog.vllm.ai/2025/09/05/anatomy-of-vllm.html)
anatomy describes the same pool in a production engine.

The rest of the chapter is the path paging opens. The ragged forward and the
scheduler of [Continuous Batching and Chunked Prefill](#sec_lm_continuous_batching)
supply the `KVManager` interface and the admission test that this section's
store implements; the static cache and its protocol are
[A Fast Decoder on One GPU](13_chapter_lm-12-inference.md#sec_lm_fast_decoder)'s;
the decode kernel the paged variant modifies is
[Decode Attention Kernels](13_chapter_lm-12-inference.md#sec_lm_decode_kernels)'s.
[Prefix Caching and Shared-Prefix Workloads](#sec_lm_prefix_caching)
builds the radix tree on the same blocks and extends reference counting across
requests; block-size waste and the allocation's prefix granularity are its
concern as much as this section's.
[Scheduling under Overload](#sec_lm_overload_scheduling)
frees a preempted request's blocks through the allocator and recomputes;
[KV-Cache Offload, Stores and Prefix-Aware Routing](#sec_lm_kv_stores)
moves blocks between tiers and
[Prefill and Decode Disaggregation](#sec_lm_disaggregation)
hands transferred blocks in through `adopt_prefix`. The architectural relatives
shrink the values rather than the waste: grouped-query attention and the
reductions of [The KV Cache and Cache Reduction](17_chapter_transformers-01-the-transformer-block.md#sec_kv-cache),
cache quantization in [KV-Cache Quantization](13_chapter_lm-12-inference.md#sec_lm_kv_quantization),
and latent attention in
[Latent Attention and Cross-Layer KV Sharing](15_chapter_lm-14-architectures.md#sec_lm_mla).
The hardware chapter's [The Memory Hierarchy](19_chapter_computational-performance.md#subsec_hw-bytes)
is the bandwidth ladder behind the gather cost, and the hybrid architectures
of [Hybrid Architectures](18_chapter_recurrent-modern-03-hybrid-architectures.md#sec_hybrids)
are the recurrent-state relative of the hybrid-state table.

### Limits of the Evidence <a id="paged-limits" name="paged-limits"></a>

The evidence is one model, one host, one trace and one reference store. The
model is Qwen3-0.6B and the engine is the book's `RaggedLM` with a reference
`PagedKV`; a larger model's bytes per token move the block counts and the
concurrency factor, while the allocator's identities and the waste formula
carry unchanged. The host is one RTX 4090 of the build box; the paged kernel's
slowdown percentages are the host's and the kernel's, and the gather's copy
cost depends on the host's memory bandwidth. The trace is the clipped Azure
conversation trace with outputs capped at 128 and its window fixed; a different
length mix changes the concurrency factor and the residue distribution, and the
equal-length counterexample is explicitly outside the uniform-residue band.
The slot-store baseline is the fixed 2,560-token slab, not a production
engine's cache manager; vLLM's rows are read from the committed artifact, so
the comparison with vLLM is a comparison of one reference implementation with
the committed production numbers rather than a live head-to-head on this host.

The block-size sweep's hit-rate preview is a preview of 13.4 on a downscaled
Mooncake excerpt and not a prefix-cache measurement; the downscaling (one
512-token block id to one 32-token page) changes the absolute hit rate and is
stated with the rows. The recurrent-state figures for Qwen3.5-2B are arithmetic
from the configuration, not measured by an engine; the hybrid allocator itself
is the production relative named, not implemented in the notebook, and the
sliding-window and recurrent operations of the assignment's Part B are the
toy that tests their invariants. The reference gather's cost is reported
separately and is not a claim about production kernels; 12.2's paged kernel is
the fast path, and its 3.2% slowdown at $B = 16$ is the number the timing rows
use. The assignment's reference numbers are measured once on the build box
with the instructor's solution and committed with the trace; they are grading
references, not general performance claims. Finally, the sweep's six loads and
three live seeds bound the intervals; the concurrency-over-time curve is the
quantity with the clearest signal, and the throughput and latency rows inherit
the seed noise stated in the artifact.

### Open Questions <a id="paged-open" name="paged-open"></a>

**The block size on a real length distribution and a real kernel.** The byte
argument's optimum depends on the per-block kernel cost $g$ and the prefix
granularity's loss, both measured only on one host and one excerpt. A trace
with a different length distribution and residue structure moves the waste
band; a different GPU's memory system moves $g$; and the prefix hit rate's
sensitivity to $B$ on a production trace with block hashes is the measurement
the preview only approximates. A joint fit of waste, gather time and hit-rate
loss over traces and cards would turn the section's design-variable paragraph
into a chosen default per hardware.

**Sharing at the granularity requests actually share.** The prefix cache of
13.4 matches whole blocks; a pair of requests that agree on 20 tokens share
only the first 16-token block and recompute the four beyond it, and the block
size decides how much of that partial agreement is wasted. Whether a hybrid
allocator should keep fine-grained hashes for short shared spans, store
partial blocks in a side structure, or accept the coarse block for the
kernel's sake is open; the prefix cache's two-level relatives and SGLang's
token-level radix are the literature's options, and the block-size sweep's
hit-rate column is the local evidence.

**Recurrent and sliding-window state in one pool.** The hybrid-state table's
recurrent layer keeps a fixed state per sequence and can be cached only at
saved snapshot boundaries; the snapshot interval $K$ trades the recompute cost
of a prefix hit against the state bytes stored. How a single allocator should
charge the full-attention blocks, the sliding window's live blocks and the
recurrent snapshots against one byte budget, and where the snapshot boundaries
should fall for a given trace's shared-prefix reuse, is the open problem the
exercise's toy allocator starts.

**Virtual memory against block tables at production page sizes.** vAttention's
hardware-page indirection removes the kernel's table lookup and keeps
contiguous kernels, at the cost of page-granular waste and coarser sharing.
The crossover between the two designs in waste, sharing and kernel speed on
long contexts is a calculation the section states qualitatively; a measured
comparison of the same pool, trace and model under both allocators, with the
page size varying, is not in the notebook.

**Allocation under overload and priority.** The allocator here frees blocks on
retirement and copies them on a divergent write; a server past saturation
preempts requests, recomputes or swaps them (13.5), and a priority class may
want to evict another class's shared blocks. An allocator that makes eviction
and recompute decisions with the block's reference count, its tier and its
tenant's objective as inputs, and the fragmentation that results under
overload, is the next section's and 13.6's territory.

### A Checklist for a Paged Allocator <a id="paged-checklist" name="paged-checklist"></a>

1. **Write the five invariants down and test them by property**: free or
   referenced but never both; reference count equals table entries; table
   length equals $\lceil \ell/B \rceil$; a shared block is never written in
   place; freeing everything returns every block exactly once. Run 20,000
   random operations at two seeds and stop on a violation.
2. **Test the divergence inside a shared partial block.** Fork sequences
   whose prompt length is not a multiple of $B$, append from each child into
   the shared last block, and check the other children's tokens are unchanged;
   a write in place passes full-block tests and fails this one.
3. **Keep the table and pool separate from the kernel.** Let `view` return the
   block table and the pool, and check attention over blocks in table order
   against a gather-then-attention reference in float32 (`atol = 1e-5`) at
   $B$ in $\lbrace 1, 4, 16 \rbrace$ before any timing.
4. **Report gather and kernel time separately.** The reference gather copies
   the cache per layer and can dominate a long-context step; the timing row
   that uses 12.2's paged kernel is the one that measures the indirection, and
   the gather's time is printed as the oracle's cost.
5. **Give the two stores equal bytes after tables and scratch**, asserted within
   1%, and report concurrency against the paged store's usable tokens, not its
   nominal pool.
6. **Compute the waste and concurrency factor before the run.** Expected waste
   $(B - 1)/2$ tokens under uniform residues, concurrency factor
   $G(B) = L\_\text{max}/(\bar\ell + (B - 1)/2)$, and the block-table bytes
   $4\lceil \ell/B \rceil$; print the residue distribution and the
   equal-length counterexample beside the measured band.
7. **Choose the block size from all four terms** — waste growing with $B$,
   metadata shrinking with $B$, kernel and gather cost per block, and
   prefix-cache granularity — with the byte optimum
   $B^\ast = \sqrt{2(4 + g)\ell/k\_{\text{KV}}}$ moving as the square root of
   the mean length; predict the sweep's turn before reading the hit-rate loss.
8. **Use the block size the kernel expects.** 16 tokens is the default of
   `d2l.paged_decode_attention` and the production compromise on this stack;
   state the block size in every timing row and every table.
9. **Keep rollback and fork cheap.** `truncate` drops suffix entries and
   decrements references; `fork` copies a table and increments references and
   moves no cache bytes; `copy_slot` swaps tables and moves no bytes. Check
   that a rejected speculative suffix returns its blocks to the free list.
10. **Handle hybrid layers explicitly.** A sliding-window layer frees blocks
    outside its window; a recurrent layer snapshots its fixed state at named
    boundaries and is cacheable only there. Do not pretend a recurrent state is
    a token sequence to page, and compute its per-sequence bytes from the
    configuration.

### What the Section Establishes <a id="paged-closing" name="paged-closing"></a>

A fixed slab per slot wastes three ways — internal tail inside the
reservation, external gaps even an exact-length oracle cannot use, and
duplicated prefixes — and paging removes the first two: a pool of fixed-size
blocks addressed through a per-sequence block table
($\text{physical} = \text{table}[\lfloor t/B \rfloor]$, offset $t \bmod B$)
allocates on demand, holds no reservation larger than a request's tokens, and
has no external fragmentation. The allocator is a free list and a reference
count, governed by five invariants (free or referenced never both; references
equal table entries; table length $\lceil \ell/B \rceil$; a shared block is
never written in place; freeing everything returns every block) that 20,000
random operations check before any timing. The paged read is 12.2's decode
kernel with the table lookup inside the key loop, 3.2% slower than a
contiguous read at $B = 16$ and 19% slower at $B = 1$, with the gather-then-
attention reference kept as the oracle and its copy reported separately;
vAttention is the virtual-memory alternative. Copy-on-write forks use
$\lfloor P/B \rfloor + n\lceil (T + r)/B \rceil$ blocks with $n - 1$ partial
copies (10 against 18 for the 70-token three-sample case), and a width-$w$ beam
needs at most $w - p$ copies per step. Uniform residues give expected waste
$(B - 1)/2$ tokens and variance $(B^2 - 1)/12$, the concurrency factor
$G(B) = L\_\text{max}/(\bar\ell + (B - 1)/2)$ is 8.1 for the 64-request example
and 5.04 for the opening cell's 8 GiB pool, and the block size balances waste,
metadata, kernel cost and prefix granularity. On the notebook's 8 GiB pool the
paged store lifts 29 slots to about five times the concurrency at equal bytes,
with waste measured against the predicted band and fork block counts exact; the
slot store's static slabs give way to blocks that
[Prefix Caching and Shared-Prefix Workloads](#sec_lm_prefix_caching)
will share across requests.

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
| $I1$–$I5$ | the allocator's five invariants |

### Reading the Section's Claims <a id="paged-reading" name="paged-reading"></a>

The section makes four kinds of statements. The **identities and derivations**
— the block address $\text{physical} = \text{table}[\lfloor t/B \rfloor]$ with
offset $t \bmod B$, the waste mean $(B - 1)/2$ and variance $(B^2 - 1)/12$,
the concurrency factor $G(B) = L\_\text{max}/(\bar\ell + (B - 1)/2)$, the
block-table overhead $4\lceil \ell/B \rceil$, the fork count
$\lfloor P/B \rfloor + n\lceil (T + r)/B \rceil$ with $n - 1$ partial copies,
the block-size optimum $B^\ast = \sqrt{2(4 + g)\ell/k\_{\text{KV}}}$ and the
beam bound $w - p$ — are derivations, and the worked cases check them on
numbers small enough to recompute. The **implementation checks** — the five
allocator invariants under 20,000 random operations at two seeds, the partial-
block divergence test, the reference gather and paged kernel against contiguous
attention at `atol = 1e-5` for $B$ in $\lbrace 1, 4, 16 \rbrace$, `RaggedLM`
logits on `PagedKV` against the full forward at `atol = rtol = 1e-4`, and
`FastGenerator.generate` equal token ids against the slot store — are exact to
tolerance and fail loudly. The **model claims** — equal pool bytes raising the
concurrent-sequence count by the predicted factor (computed from the clipped
length distribution before the run and then measured) and saturation throughput
with it until decode turns compute- or cache-read-bound, latencies unchanged
below saturation within noise, measured waste matching $(B - 1)/2$ with its
band and the equal-length counterexample breaking the residue assumption, and
fork block counts equal to the formula exactly — are measured on Qwen3-0.6B on
this host under the stated protocol, with vLLM read from the committed
artifact. The **directions from the literature** — PagedAttention's memory
model and copy-on-write, vAttention's virtual-memory alternative, FlashInfer's
paged layouts, vLLM's block manager and its hybrid relative, and the
block-size practice of 16 tokens — are stated where the section's measurement
agrees; the magnitudes are the notebook's and the host's.

### Summary <a id="summary-3" name="summary-3"></a>

- A slot store wastes internal space ($L\_\text{max} - \ell$ per request),
  external gaps even an exact-length oracle cannot avoid, and duplicated
  prefixes. Paging removes the first two: fixed blocks of $B$ tokens in a
  pool, mapped by a per-sequence block table
  ($\text{physical} = \text{table}[t // B]$, offset $t \bmod B$), allocated on
  demand; waste per sequence is at most $B - 1$ tokens.
- The allocator is a free list and reference count with five invariants: a
  block is free or referenced never both; references equal table entries;
  table length $\lceil \ell/B \rceil$; a shared block is never written in
  place; freeing everything returns every block. Property tests under 20,000
  random operations at two seeds, including divergence inside shared partial
  blocks, check them before timing.
- The paged read is 12.2's decode kernel with the block-table indirection
  inside the key loop: 3.2% slower than a contiguous read at $B = 16$, 19% at
  $B = 1$ and about 1.5% at $B = 256$ at 32,768 tokens. The reference gather
  copies the cache per layer and is reported separately; vAttention keeps the
  cache contiguous with hardware page tables instead.
- Copy-on-write forks from a $P = qB + r$ prompt into $n$ samples of $T$
  tokens use $\lfloor P/B \rfloor + n\lceil (T + r)/B \rceil$ blocks with
  $n - 1$ partial copies (10 against 18 for $P = 70$, $T = 20$, $n = 3$,
  $B = 16$); a width-$w$ beam needs at most $w - p$ copies per step; `truncate`
  rolls back a suffix and `copy_slot` swaps tables without moving bytes.
- Uniform residues give expected waste $(B - 1)/2$ tokens (variance
  $(B^2 - 1)/12$; 7.5 tokens at $B = 16$) and concurrency factor
  $G(B) = L\_\text{max}/(\bar\ell + (B - 1)/2)$: 8.1 for the 64-request example
  and 5.04 for the opening cell's 8 GiB pool; block-table overhead is 4 bytes
  per block.
- The block size balances waste growing with $B$, metadata and kernel cost
  shrinking with $B$ ($B^\ast = \sqrt{2(4 + g)\ell/k\_{\text{KV}}}$, moving as
  the square root of the mean length), and prefix-cache granularity coarsening
  with $B$; 16 tokens is the production compromise.
- Qwen3-30B-A3B: 98,304 bytes per token, 1.5 MiB per 16-token block, 6,826
  blocks (109,216 tokens) in 10 GiB, 215 sequences at mean 500 tokens against
  26 reservation slots. Hybrid layers: full-attention blocks grow, sliding
  windows free old blocks, recurrent states are fixed per sequence (about 18
  MiB for Qwen3.5-2B from config) and cacheable only at snapshot boundaries.
- The notebook checks allocator invariants and exactness first, then sweeps
  `SlotKV` against `PagedKV` at equal 8 GiB over six loads and the block size
  over 1 to 128 with waste, gather time and prefix hit rate.

### Exercises <a id="exercises-3" name="exercises-3"></a>

1. **(check) Bytes and blocks of Qwen3-30B-A3B.** Compute its cache bytes per
   token, bytes per block at $B = 16$, the blocks in a 10 GiB pool and the
   expected waste per sequence; then the number of concurrent sequences at a
   mean length of 500 tokens and the concurrency factor against 4,096-token
   slots.
1. **(check) A three-sample fork.** From a 70-token prompt at $B = 16$, three
   samples each generating 20 tokens with copy-on-write, compute the blocks
   used and the partial copies; compare with no sharing and in bytes for
   Qwen3-0.6B.
1. **(derive) The optimal block size.** Derive the block size that minimizes
   waste plus per-block overhead, $B^\ast = \sqrt{2(4 + g)\ell/k\_{\text{KV}}}$,
   and explain how it moves with the mean length; say why pure byte terms
   alone would pick $B = 1$ and what $g$ represents.
1. **(derive) Beam search copies.** Show that a beam search of width $w$ over
   $p$ distinct parents needs at most $w - p$ block copies per step, and give a
   step that attains the bound.
1. **(measure) The block-size sweep.** Run the sweep over $B$ in $\lbrace 1,
   4, 8, 16, 32, 64, 128 \rbrace$, predict the byte optimum from the fitted
   formula before reading the hit-rate loss, and report where the combined
   curve turns on the Mooncake excerpt.
1. **(measure) Paged kernel against the gather.** Time the paged kernel against
   the gather-then-attention reference at $B$ in $\lbrace 1, 16, 256 \rbrace$
   and three contexts with 12.2's kernel inside the engine, and attribute the
   difference to the indirection and the copy.
1. **(open) A two-layer-type allocator.** Extend the allocator to a toy with
   sliding-window layers (blocks freed outside the window) and a recurrent
   layer snapshotted every $K$ tokens, and find the $K$ that equalizes state
   and cache bytes on the Mooncake excerpt.
1. **(check) The concurrency factor.** For 64 requests with maximum length
   4,096 and mean 500 tokens, compute $G(16)$ and the opening cell's
   $G(16)$ for the 8 GiB pool with 2,560-token slots; say what happens to the
   factor if the mean length halves.

<a id="sec_lm_a10" name="sec_lm_a10"></a>The chapter's assignment A10 lives at
the end of this section: starting from the given `a10_engine/` files
(`requests.py`, `ragged_lm.py`, `kv_manager.py`, `harness.py`), write the
`scheduler.py` of Part A (13.2's three policies, token budget, admission and
preemption by recomputation per 13.5), `block_alloc.py` and `paged_kv.py` of
Part B (this section's allocator and store with invariants I1 to I5),
`radix.py` of Part C (13.4's prefix cache), and optionally the Part D
speculator of 12.4 with `PagedKV.truncate` as rollback. The checks are the
allocator invariants under 20,000 random operations at two seeds, paged
attention against contiguous attention at `atol = rtol = 1e-5`, engine logits
against the full forward at chunk sizes 1, 7, 64 and 512 at `1e-4`, batch
invariance under 12.3's `det_mode`, prefix hit counts equal to
`d2l.oracle_hit_rate` at unbounded capacity, throughput and tail latencies
within the committed reference's bands, and an optional speculation arm with
greedy equality and a chi-square test of the first sampled token; the
references are committed as `lm-a10-trace` and `lm-a10-reference`. The written
analysis asks five questions — fit the step model, locate each policy's knee,
choose the block size with this section's formula, attribute the gap to vLLM
from a profile, and measure the cost of deterministic mode and the first
operation that breaks invariance — each at most 250 words with a plot.

## Prefix Caching and Shared-Prefix Workloads <a id="sec_lm_prefix_caching" name="sec_lm_prefix_caching"></a>

The reader runs 13.3's engine on a trace in which every request starts with the
same 512-token system prompt. The opening cell counts the prefill tokens
recomputed: every request pays for the prompt again, 512 tokens each time
against a cache that could hold them for all of them. The question is which
requests may share a prefix and how the shared blocks are found quickly; the
answer is a radix tree over page-aligned token runs whose hits are a property
of the workload, stored as blocks by the allocator of
[Paged KV Memory](#sec_lm_paged_kv).
The closing question — what happens when the shared blocks do not fit on the
GPU — is the store and routing problem of
[KV-Cache Offload, Stores and Prefix-Aware Routing](#sec_lm_kv_stores).

### When Two Requests May Share <a id="prefix-when" name="prefix-when"></a>

Two requests may share cached blocks only when the blocks hold the same keys
and values a shared computation would have produced. Five conditions make that
true, and a cache key that omits any of them returns another request's state as
if it were this request's. **Same weights**: two different checkpoints produce
different activations and different caches, so the model's identity and version
are part of the key. **Same adapter**: a low-rank adapter changes every layer's
keys and values, so a request running under adapter $a$ cannot read blocks
computed under the base or under adapter $b$; the adapter's identity is part of
the key, which is the correctness constraint of
[Serving Many Adapters](#sec_lm_multi_model_serving).
**Same tokens at the same absolute positions**: the keys of a token depend on
its absolute position through the rotary embedding, as
[Positional Information](16_chapter_attention-02-positional-information.md#sec_positional-information)
derives, so the same token at position 3 and at position 515 produces
different keys. A prefix — two prompts that begin with the same token sequence
from position 0 — satisfies this by construction; a shared *substring* in the
middle of two prompts does not, and reusing it would be approximate rather
than exact (a pointer to the non-prefix reuse literature, not a method of this
section). **Same execution configuration**: the cache's dtype, the cache's
quantization scheme, the attention scheme and any prompt-side modifier (a chat
template version, a reasoning-mode prefix) must match, because they change what
is stored in the block. And **page alignment**: sharing happens in whole pages
of the radix tree below, so the shared prefix must be a whole number of pages.

| key field | why it must match | where it comes from |
|---|---|---|
| model and version | different weights produce different keys and values | the served checkpoint |
| adapter id | LoRA changes keys and values in every layer | the request's adapter (13.9) |
| token ids of the prefix | the prefix is the content being shared | tokenizer and chat template |
| absolute positions from zero | rotary keys depend on absolute position | the prompt's positions |
| cache dtype and quantization | different storage formats hold different bits | the cache configuration (12.6) |
| attention scheme and prompt modifier | sliding window or prefix text changes the keys | the model configuration and system prompt |
| cache salt | namespaces tenants and separates otherwise identical prompts | the server's per-tenant salt |

A concrete position example makes the condition vivid. A request whose system prompt is the first 512 tokens of its prompt has matched the cached system prompt at positions 0 to 511; a second request that prepends a 128-token instruction before the same system prompt puts the same tokens at positions 128 to 639, and its keys are different at every layer. The radix tree would not match the second request at all, because its first page hash differs, and even a token-level cache could not use the system prompt's blocks without recomputing the keys for the shifted positions. The same check rejects a shared substring later in two prompts and a shared suffix; the prefix is the only reuse that keeps absolute positions identical by construction.

The key is not only a correctness device; it is a privacy boundary. Two
tenants sending the same 512-token system prompt would share blocks if the key
did not separate them, which leaks timing information about the other tenant's
requests — a hit is observable in the time to first token — and mixes
organizations' states in one pool. vLLM's `cache_salt` adds an arbitrary string
to the block hash for exactly this reason; the benchmark's engines keep separate
salts per tenant where tenants are distinguished, and the section says what the
key contains because a cache whose key omits the adapter or the salt is a
correctness and privacy bug, not a tuning choice. The hash of a page is chained
from its parent's hash, so the key is over the whole prefix a page sits on
rather than over the page alone, and two pages with the same tokens at
different points of two prompts never collide.

### The Radix Tree over Page-Aligned Runs <a id="prefix-radix" name="prefix-radix"></a>

The prefix cache is a **radix tree** whose nodes are page-aligned token runs.
The root is the empty prefix. A node's key is a sequence of page hashes — one
page is $B$ tokens, 16 in this chapter — and a node stands for the prefix from
the root through its key. A path from the root spells a token prefix that some
request has computed; the node's blocks are the pages holding the keys and
values of that prefix's last page, obtained from the allocator of 13.3. A
**match** walks from the root comparing the request's next page hash with the
children's keys; it returns the deepest node the request matches and the number
of matched tokens, always a multiple of the page size. An **insert** adds the
request's remaining pages as a new path, splitting a node at a page boundary
when the request matches part of an existing node's key and diverges before
its end, so no node ever begins or ends inside a page. A **lock** marks the
path of a running sequence's matched node so eviction cannot take its blocks
while the sequence runs; an **unlock** releases the path when the sequence
retires. **Eviction** removes unlocked leaves in least-recently-used order, and
only leaves: a node cannot be evicted while a child in the tree still holds a
path through it, so a node outlives its descendants or falls with the last of
them.

Three rules of the tree are worth stating because the tests encode them and a
naive implementation gets each wrong. First, a **full-prompt hit is capped at
`len - 1`**: a request's prompt is never allowed to match all of its own
tokens, even when every page of it is in the tree, because the last prompt
token's logits are needed to sample the first output token. The matched length
is the largest multiple of the page size not exceeding $n - 1$ for a prompt of
$n$ tokens, so a fully cached 512-token prompt at $B = 16$ matches $496$ tokens
(31 pages) and recomputes the last 16-token page; the cap costs one page of
recomputation and guarantees a request always runs at least one token's
forward pass to obtain logits. Second, **only full pages are cached**: a
partial page at the tail of a prompt is never inserted, because its keys would
depend on whichever tokens filled the rest of the page and because the page's
hash would not be reproducible; a request whose prompt ends mid-page recomputes
that page. Third, **insertion happens after the step that computed the
tokens**: a prompt's pages enter the tree after the prefill chunk that produced
them has run, so two identical prompts admitted in the same step find nothing
in the tree, compute their pages independently, and insert the same path — the
second insert finds the path and takes a reference rather than duplicating.
The full-prompt cap and the after-the-step rule are the two places where a
request's own page can be recomputed even though the cache is on.

Ownership of a block has two kinds of reference, both counted by the
allocator's reference counts. The tree holds one reference to every block
along every live node's path, and each running sequence holds one reference to
every block of its matched prefix and its own pages. A block shared by the
tree and three running sequences has a reference count of four; when a
sequence retires, its references drop and the block stays alive in the tree;
when eviction removes a leaf, the tree's reference drops and the block stays
alive while any running sequence still holds it. Eviction therefore frees only
blocks with no tree reference and no running reference; `d2l.RadixCache` is
built on `d2l.BlockAllocator` and `d2l.PagedKV`'s `fork` and `adopt_prefix`
operations, and its methods are `match`, `lock`, `unlock`, `insert`, `evict`
and `stats`. The figure `fig_lm_prefix_radix` draws a tree for six prompts
with page-aligned nodes, their locks and reference counts.

A walk makes the rules concrete. Six prompts all begin with the same 512-token system prompt; requests 1 and 2 continue with the same continuation page while request 3 continues with a different one. After request 1 inserts its pages, the tree has a chain of 32 nodes for the system prompt and nodes beyond it for the first continuation page. Request 2's match walks the 32 system-prompt page hashes and then the continuation page that agrees, and stops at its own last page (capped at `len - 1`). Request 3's match walks the 32 system-prompt pages and stops before the differing page; insert splits the path at page 32 and adds a new child for its continuation. A request whose prompt ends at 512 tokens matches 496 tokens and recomputes its last page. Each page's hash is chained from its parent's hash, the page's token ids and the extra keys of the key table, so a match on page $j$ can never reuse a page with the same tokens under a different prefix; the node stores the hash, the block id it resolves to and the reference and lock counters. `stats` reports matches, hits, evictions and the tree's nodes so that the oracle comparison and the capacity sweep read the same counters.

The two production forms of the same tree differ in granularity. vLLM's
**hash-chained blocks** are a hash table keyed by the chained hash of the page
and its parents, with the block size as the page size (16 by default) and the
extra keys — adapter name, cache dtype, cache salt — folded into the hash;
matching a request walks its page hashes through the table one page at a time,
which is the radix tree's match without a tree of nodes. SGLang's **Radix
Attention** is a token-level radix tree whose page size is 1 token: every token
is matchable, so a hit can share any common prefix, at the cost of a node and
hash lookup per token and a larger metadata footprint. Both are the same trie
at different granularity, and both must put the extra keys in the key. A page
size 1 reports higher hit rates on the same trace than a page size 16 — the
gate-level granularity catches partial-page agreement — and the notebook
compares them only at equal page size, since the hit rate's page-size
sensitivity would otherwise be mistaken for a cache-policy difference.

The tree also supplies a second, scheduling-level policy: **cache-aware
admission**. First-come-first-served admission takes the waiting requests in
arrival order, so a request whose prefix is already cached may wait behind a
longer uncached prompt that evicts it; **longest-prefix-match** admission
orders the waiting queue by the matched prefix length each request would get,
served first, with an **aging term** that raises a request's priority the
longer it has waited so that an unlucky short-prefix request cannot starve.
The scheduler of
[Continuous Batching and Chunked Prefill](#sec_lm_continuous_batching)
gains the `'lpm'` ordering as its waiting-queue policy; the trade is a higher
hit rate and lower prefill work against a longer maximum wait for the requests
that lose the ordering, which is why the notebook reports the maximum wait next
to the hit rate and why the aging parameter is the subject of an exercise.

### The Workloads That Share Most <a id="prefix-workloads" name="prefix-workloads"></a>

The gain from a prefix cache is a property of the workload rather than of the
cache: how much of a request's prompt is shared with earlier requests at the
same positions, and whether the shared blocks are still resident when the
request arrives. Three workload families share the most, and the notebook's
three workloads are these. **Multi-turn chat** grows its prefix by one turn:
each turn's prompt is the previous turn's prompt plus the assistant's reply
plus the new user message, so the previous conversation is a shared prefix and
the hit covers it except for the new turn's tokens and the last page. With a
stable chat template, a long conversation's turns share thousands of tokens;
with a template that changes the system prompt or the role markers between
turns, the shared prefix breaks at the change and the hit falls to the stable
part. **Agents** re-send the whole context at every tool call: a tool call's
result is appended to the context and the whole context is sent again, so the
hit approaches the entire previous prompt and the cache must survive the
tool's latency — seconds of wall time during which other requests may evict
the blocks. The Mooncake tool-and-agent excerpt's arrival timestamps carry
those tool-call gaps, and the open exercise measures the delay at which keeping
a request's blocks stops paying against re-prefilling them. **Parallel
samples** draw $n$ outputs from one prompt: the prompt's blocks are computed
once, forked with copy-on-write to the $n$ samples (13.3), and read once for
all $n$ rows by the shared-prefix attention kernel below; the group sampling of
[Section 25.5](09_chapter_lm-08-rl.md#sec_lm_rl_systems) and the best-of-$n$
sampling of reasoning models are this workload, and their $n$ suffixes are
where the copies happen.

The traces sort the workload families by how much of a request is shared. On the clipped Azure conversation trace a prompt often begins with a short system message and then a unique user turn, so consecutive requests share little beyond the template; the opening cell's fixed 512-token prompt is the controlled extreme. On the Mooncake tool-and-agent excerpt almost every request repeats the previous context plus a tool result, and the excerpt's hash ids make the reused blocks explicit; its hit rate is far above the conversation trace's — the direction the trace structure dictates and the notebook measures. Parallel samples share the whole prompt for all $n$ outputs and have the highest shared fraction per token of prefill: every sample after the first reads the prompt's blocks and prefills only its own suffix.

| workload | shared part of a request | what breaks the hit | dominant risk |
|---|---|---|---|
| multi-turn chat | all previous turns | template or system-prompt change | turns' growth outgrowing the cache |
| agent loop | the whole context before the tool call | eviction during the tool's latency | tool latency longer than the block's residency |
| parallel samples | the prompt, forked to $n$ outputs | copy-on-write on the first divergent token | prefix read repeated per row without a shared kernel |
| shared system prompt | the fixed prompt (the opening cell's 512 tokens) | a per-request prefix before the prompt | capacity pressure on the shared blocks |

The opening cell's trace is the simplest of these: every request starts with
the same 512-token system prompt and then appends a unique suffix. With the
cache off, every request pays 512 prefill tokens; with the cache on and the
prompt inserted after the first request, every later request matches 496 of
the 512 tokens at $B = 16$ and recomputes the last page. The number the cell
prints is the count of recomputed tokens as a fraction of the 512 the prompt
costs — a fraction that starts at one and falls toward one page over the
measurement — and the closing question is what happens to that fraction when
the shared prompt's blocks are evicted under capacity pressure and the next
request pays the 512 again. The rest of this section answers the first part;
the store and routing tiers of 13.6 answer the second.

### Predicting the Hit Rate <a id="prefix-hitrate" name="prefix-hitrate"></a>

Two predictions bracket a prefix cache's hit rate. The **oracle**,
`d2l.oracle_hit_rate`, is the hit rate a cache of unbounded capacity would get
on the same request stream: it walks the stream in arrival order, inserts every
request's full pages after the request, and scores each request's match as the
length of its prefix that is already in the tree (capped at `len - 1` and
rounded down to pages). The oracle is exact — the measured hit tokens of an
actual cache whose pool holds every block must equal the oracle exactly — and
it is the upper bound any finite cache can reach; its two uses are the
correctness check on the tree's match and insert rules and the denominator of
the capacity sweep's hit-rate curves. When the measured hit count at unbounded
capacity differs from the oracle by any token, the tree has a bug: a missplit
node, a lock that failed, a partial page inserted, or a prompt inserted before
its step ran. The oracle needs no distribution and makes no approximation; it
is the workload's reuse structure read from the trace.

Under least-recently-used eviction with a capacity of $C$ pages, the **Che
approximation** predicts the hit probability of each item from its request
rate. Let items $i = 1, \dots, K$ — pages, or whole system prompts, depending
on the granularity — be requested as independent streams with rates
$\lambda\_i$, sharing a cache of capacity $C$ items under LRU. Che's
approximation asserts that item $i$ is present at a random request with
probability about $1 - e^{-\lambda\_i T\_C}$, where the **characteristic
time** $T\_C$ solves the capacity equation

$$\sum\_i \left(1 - e^{-\lambda\_i T\_C}\right) = C.$$

The left side is the expected occupancy of the cache if every item stays
resident for a time $T\_C$ after its last request; the solution $T\_C$ is the
cache's characteristic residence time — the time on the clock at which the
sum of items seen within $T\_C$ equals the capacity. The hit probability of
item $i$ is then its chance of having been requested within the last $T\_C$,
and the request-weighted hit probability over all requests is
$\sum\_i p\_i (1 - e^{-\lambda\_i T\_C})$ with $p\_i = \lambda\_i/\sum\_j
\lambda\_j$. The expected prefill saved per request is the hit length times
the prefill cost per token, and the first-order time to first token falls by

$$t\_p(n) - t\_p(n - \text{hit}),$$

where $t\_p$ is the prefill time of the ragged step and the hit is the matched
length. [Che's Approximation Derived](#prefix-che) writes the characteristic-
time argument out, and the derivation is checked against the simulator's
hit-rate curve for the Zipf set over capacity; Che's approximation is a model
of LRU, not an identity like the oracle, and it tracks the simulated curve
within its band rather than equalling it.

The first-order saving is the reason the cache is worth its complexity. If a
prompt of $n$ tokens matches $h$ tokens, the request's prefill skips the
compute of $h$ tokens — $2 N h / P$ seconds at the weight-bound rate — and its
time to first token falls by about $t\_p(n) - t\_p(n - h)$, the difference
between the full-prompt prefill time and the remaining-prompt prefill time.
The attention over the $h$ cached keys still reads the cache and still costs
the memory traffic of the shared blocks, so the saving is on the compute term
and not on the cache-read term; at long prompts with a long matched prefix the
compute saving dominates the prefill, and at short prompts the fixed per-step
overhead caps the benefit. The model is first-order and the notebook checks
that the time to first token falls by the predicted difference where hits
occur, with the residual attributed to the chunked step's overhead and the
attention's cache read. On the opening cell's 512-token prompt, a 496-token hit
saves $496/512$ of the prompt's compute; on an agent loop where the hit is the
whole previous context, the saving per turn approaches the whole prompt's
prefill.

The two predictions fail in different directions, and the notebook reports both. The oracle overestimates any real cache because it never evicts; its gap to the measured hit rate at a pool fraction is the eviction loss, and the gap closes to zero as the capacity sweep approaches 100% of the pool, where the oracle is reproduced exactly. Che's approximation can be above or below the simulated LRU curve, because its mean field ignores the stack correlations of LRU, and the Zipf sweep is the check that it stays within the seed band on the traces where the popularity model holds. For the serving claim the relevant quantity is neither hit rate alone but the hit length weighted by the prefill saving: a cache can keep a high page hit rate by keeping short popular prefixes and still leave the long agent prompts missing, which is why the time-to-first-token curve is reported beside the hit-rate curve and why the page-size comparison holds the granularity fixed.

### Shared-Prefix Attention <a id="prefix-kernel" name="prefix-kernel"></a>

When $n$ rows share a prefix — the parallel samples forked from one prompt, or
the batch of requests that matched the same system prompt — the decode
attention of [Decode Attention Kernels](13_chapter_lm-12-inference.md#sec_lm_decode_kernels)
reads the shared prefix's blocks once per row if it runs the kernel once per
row. The **shared-prefix kernel** reads the prefix's blocks once for all $n$
rows: it tiles the $n$ queries of each head into one query block, walks the
prefix's key blocks once accumulating a partial softmax triple for each row
(with the row's query against the shared keys), and then walks each row's own
suffix blocks as the ordinary decode kernel does, merging the prefix's partial
triple with the suffix's. The merge is the online-softmax identity of
[Section 10.5](16_chapter_attention-02-positional-information.md#eq_online-softmax)
applied per row: the attention over the shared prefix and the row's suffix is
the union of the two key sets in any order. `d2l.shared_prefix_decode` is the
book's form of the read, built on 12.2's kernel; Hydragen and FlashInfer's
cascade inference are the production forms the cell names and does not build.

The saving is in cache reads and blocks. With $n$ samples of prompt length $P$
and suffix length $T$ (the prompt is the shared prefix and each sample's
generated tokens are its suffix), the independent rows read
$n (P + T) k\_{\text{KV}}$ bytes per step, while the shared-prefix kernel
reads $P k\_{\text{KV}}$ bytes of prefix once plus $n T k\_{\text{KV}}$ bytes
of suffixes: the prefix's bytes are read once instead of $n$ times, a saving
of $(n - 1) P k\_{\text{KV}}$ bytes per step. In blocks the prefix is
$\lfloor P/B \rfloor$ shared blocks plus $n \lceil T/B \rceil$ suffix blocks
rather than $n \lceil (P + T)/B \rceil$ blocks; the copy-on-write fork of 13.3
uses the same count. At $n = 8$, $P = 512$, $T = 128$ and Qwen3-0.6B's
$k\_{\text{KV}} = 114{,}688$ bytes, the independent rows read
$8 \times 640 \times 114{,}688 = 587$ MB per step and the shared kernel reads
$512 \times 114{,}688 + 8 \times 128 \times 114{,}688 = 58.7 + 117.4 = 176$ MB
— a 70% reduction in cache bytes, and the step time at $n$ in $\lbrace 1, 8,
32 \rbrace$ in the notebook's cell shows the step scaling as one prefix plus
$n$ suffixes rather than $n$ prefixes. The prefix blocks are
$512 \times 114{,}688 = 58.7$ MB, which is why 13.3's figure for a 512-token
shared prompt is the memory target of this kernel; the suffix reads scale with
$n$ and are the batch's own work.

The kernel is not only a decode optimization: a **full-prompt hit** still
recomputes the last prompt token, as the tree's cap requires, so the
shared-prefix kernel's row for a fully cached prompt batches the last token's
query against the prefix's blocks (the prefix is read once for all $n$ rows
even though each row needs its last token's logits) and then the $n$ sampled
suffixes start. The notebook's shared-prefix attention cell measures 12.2's
kernel reading the prefix blocks once for $n$ rows against $n$ independent
reads at $n$ in $\lbrace 1, 8, 32 \rbrace$, and compares the step times with
the byte ledger's prediction: one prefix plus $n$ suffixes, not $n$ prefixes.
The ledger row is the kernel's reading of `blocks_of` for the shared prefix
and the $n$ suffix tables; a row whose measured bytes contradict the ledger is
the same audit as 12.1's stage table.

### What the Notebook Measures <a id="prefix-notebook" name="prefix-notebook"></a>

The notebook asks how much prefill a prefix cache saves on three workloads,
and whether the measured hit count equals the oracle. The model is Qwen3-0.6B;
the engine is `RaggedLM` over `PagedKV` at $B = 16$ with 13.2's chunked
scheduler; the page size is 16 tokens unless a cell says otherwise. The three
workloads are the 16-times-downscaled Mooncake conversation excerpt, the
Mooncake tool-and-agent excerpt, and a synthetic set with $K$ in $\lbrace 1, 8,
64 \rbrace$ system prompts of 512 tokens under Zipf popularity and unique
suffixes from the clipped Azure prompt distribution. The downscaling maps one
512-token block id of the original to one 32-token page, so the compute ratios
differ from the original and the reuse structure is preserved; the statement
travels with every row.

The opening cell runs the shared-system-prompt trace twice, cache off and
cache on, and counts the recomputed prefill tokens. With the cache off every
request pays 512; with the cache on the first request inserts its pages and
every later request matches 496 tokens (31 of 32 pages) and recomputes the
last page — the full-prompt cap and the page rounding in one number. The
workload cells compute the oracle hit rate of each trace with
`d2l.oracle_hit_rate` and print it beside the trace's length and reuse
statistics; the hit count at unbounded capacity is the correctness check that
the tree matches the oracle exactly, with no noise, before any capacity is
imposed.

The arms are cache off, cache on with first-come-first-served admission, and
cache on with longest-prefix-match admission. Each arm runs the capacity sweep
from 10% to 100% of the pool in the simulator and three live capacity points;
the simulator's band is five seeds and the live points three seeds, with a
live point outside the seed band widened by 15% flagged. The capacity sweep's
hit rate is plotted against capacity with Che's approximation overlaid for the
Zipf set, and the tail time to first token is plotted against offered load for
the three arms. The longest-prefix-match arm reports the maximum wait next to
the hit rate: the hit-rate gain is bought with a longer wait for the requests
the ordering postpones, and the aging parameter in the exercise moves that
trade.

Two further cells measure the fork and the kernel. The fork cell forks $n$ in
$\lbrace 2, 4, 8 \rbrace$ samples per prompt with copy-on-write and reports the
blocks and the prefill tokens against the no-sharing arm; the formula
$\lfloor P/B \rfloor + n \lceil (T + r)/B \rceil$ of 13.3 and the prefill
saved by matching the shared prompt are both checked. The shared-prefix
attention cell measures 12.2's kernel reading the prefix blocks once for $n$
rows against $n$ independent reads, at $n$ in $\lbrace 1, 8, 32 \rbrace$, and
compares the step time and the cache bytes with the ledger's one-prefix-plus-
$n$-suffix prediction. The claims that survive the noise are six: the measured
hit tokens equal `d2l.oracle_hit_rate` exactly at unbounded capacity; the agent
trace's hit rate is far above the conversation trace's, measured, with the
direction from the trace structure; time to first token falls by about the
first-order model where hits occur; longest-prefix-match admission raises the
hit rate over first-come-first-served at a measured cost in maximum wait;
Che's approximation tracks the simulated hit rate against capacity for the Zipf
set; and the shared-prefix read scales as one prefix plus $n$ suffixes, not $n$
prefixes, measured against the ledger. The reused pieces are `d2l.PagedKV`
with `fork` and `adopt_prefix` and `d2l.BlockAllocator` of 13.3,
`d2l.paged_decode_attention` of 12.2, `d2l.ContinuousScheduler` with the
`'lpm'` ordering of 13.2, `d2l.load_trace` with the Mooncake hash ids of 13.1,
and 8.5's group sampling restated as the $n$-sample fork.

<!-- Figure slot: fig_lm_prefix_radix: a radix tree for six prompts with page-aligned nodes, locks and reference counts. -->
<!-- Figure slot: fig_lm_prefix_workloads: chat turns, an agent loop re-sending its context, and n forked samples, each drawn as shared and private blocks. -->
<!-- Figure slot: fig_lm_prefix_curves: hit rate against capacity (simulated, Che, live points) and tail time to first token against load for cache off, first come first served, and longest prefix match. -->

### Che's Approximation Derived <a id="prefix-che" name="prefix-che"></a>

Che's approximation is a mean-field model of a least-recently-used cache. Take
$K$ items, each requested as an independent Poisson stream of rate $\lambda\_i$,
sharing a cache that holds $C$ items and evicts the least recently used when
it overflows. Let $T\_C$ be the cache's **characteristic time**: an item is
present in the cache at a random time when it was requested within the last
$T\_C$, and the probability of that for item $i$ is

$$h\_i = 1 - e^{-\lambda\_i T\_C},$$

the complement of no arrival in an interval of length $T\_C$ in a Poisson
stream of rate $\lambda\_i$. The expected number of items present is then
$\sum\_i h\_i$, and the characteristic time is chosen to make that expected
occupancy equal the capacity:

$$\sum\_i \left(1 - e^{-\lambda\_i T\_C}\right) = C.$$

The left side increases continuously from zero to $K$ as $T\_C$ goes from zero
to infinity, so for $C \lt K$ there is a unique solution; the cache's residence
time is $T\_C$, and the expected hit probability of a request for item $i$ is
$h\_i$. The approximation is not exact — LRU's stack structure correlates the
items' presences, and Che's mean field replaces the stack depth by the
characteristic time — but it tracks simulated LRU hit rates well when the
items' request rates are not wildly unequal, which is the range the Zipf set
sweeps. For a Zipf popularity $p\_i \propto 1/i$ with $\lambda\_i = \lambda
p\_i$, the rates are proportional to $1/i$; writing $A = \lambda T\_C / H\_K$
with $H\_K = \sum\_{i=1}^{K} 1/i$, the capacity equation becomes
$\sum\_{i=1}^{K} (1 - e^{-A/i}) = C$, solved once for $A$ and then a scalar
for every capacity. The request-weighted hit probability is $\sum\_i p\_i
h\_i$.

Two sanity limits show the approximation is calibrated. With one item and $C = 1$, the equation gives $1 - e^{-\lambda T_C} = 1$, so $T_C$ is infinite and $h = 1$: a cache that holds the only item always hits. With $K$ items of equal request rate $\lambda_i = \lambda/K$, the equation is $K(1 - e^{-\lambda T_C/K}) = C$, so $T_C = -(K/\lambda)\ln(1 - C/K)$ and every item's hit probability is $h = C/K$, the share of items the cache holds, the mean-field value a symmetric LRU cache also gives in expectation; for $K = 64$ and $C = 8$ that is $T_C = 8.54/\lambda$ and $h = 0.125$. Between these limits, unequal rates lengthen the characteristic time for the hot items and shorten it for the cold: for the Zipf(1) set at $C = 8$, $T_C = 10.61/\lambda$, and the hot items' hit probabilities are far above $C/K$ while the cold items' are far below. The mean-field assumption is that an item's presence is decided by the clock $T_C$ alone rather than by its stack distance to the least recently used item; the approximation is good when the rates vary smoothly and is checked, not assumed, by the simulator overlay.

The effect on a serving request follows from the hit length. If a request of
$n$ tokens matches $h = H\_\text{hit}$ tokens of cached prefix, its prefill
computes the remaining $n - h$ tokens and skips the first $h$; its time to
first token falls from $t\_p(n)$ to about $t\_p(n - h)$, a saving of

$$t\_p(n) - t\_p(n - h),$$

where $t\_p$ is the ragged prefill time of the chunked step. For the smallest
case, two prompts that share 512 of 1,024 tokens: the first prompt computes its
1,024 tokens and inserts its pages; the second matches the 512 shared tokens
(assuming the page boundary falls on 512, which $B = 16$ does) and computes
512 tokens rather than 1,024, saving the first 512 tokens' prefill compute.
The general form of the saving is the hit length's share of the prompt's
compute, and the first-order model is the curve the notebook overlays on the
time-to-first-token measurements where hits occur. The approximation says
nothing about the attention's cache read for the matched prefix, which the
request still pays; the section's claim is about prefill compute saved, and
the residual in the overlay is the cache read plus the step overhead.

### Reading the Opening Cell <a id="prefix-opening" name="prefix-opening"></a>

The opening cell's number is the cost of a cache miss stated as a token count.
The trace has every request begin with the same 512-token system prompt; with
the cache off, every request's prefill includes those 512 tokens, so the
recomputed-token count is the number of requests times 512, and the prefill
time per request has the prompt's $t\_p(512)$ in it. With the cache on, the
first request still computes and inserts its pages, and every later request
matches 496 tokens — the 512 rounded to whole pages and capped at `len - 1` —
so the recomputed prompt tokens per request drop from 512 to 16, one page
recomputed to obtain logits, and the recomputed-token fraction falls from one
to about 3%. The gap between the two runs is the saving the rest of the section
is about; the closing question is why the later requests sometimes recompute
the whole 512 again — because under capacity pressure the shared prompt's
pages were evicted between requests, and the next request is back to a miss.
Read the cell as the workload's reuse (the 512 shared tokens) times the
cache's residency (whether the pages survive to the next request), the product
that the oracle gives exactly and Che's approximation predicts for a finite
capacity.

### Worked Cases: Two Prompts, a Zipf Set, Forked Samples and the Shared-Prefix Kernel <a id="prefix-worked" name="prefix-worked"></a>

**Two prompts sharing 512 of 1,024 tokens.** The first prompt's 1,024 tokens
fill 64 pages at $B = 16$ and insert them; the second prompt shares the first
512 tokens, which are 32 pages, and differs after them. Matching walks the
first 32 page hashes and stops at the divergence; the hit is 512 tokens (the
cap at `len - 1` does not bind because the match is not the whole prompt), and
the second prompt computes its remaining 512 tokens instead of 1,024. The
prefill compute saved is $2 N \times 512 / P$ seconds — for Qwen3-0.6B's $N
\approx 0.596 \times 10^9$ and the RTX 4090's 165 TFLOP/s, $2 \times 0.596
\times 10^9 \times 512 / 165 \times 10^{12} \approx 3.7$ ms — and the time to
first token falls by about that share of the prompt's prefill. The cache read
of the 512 shared keys still happens at attention time; the computation saved
is the projection and feed-forward work of the 512 tokens.

**A Zipf(1) set of 64 prompts at capacity 8.** Let 64 system prompts of 512
tokens each be requested with Zipf(1) popularity, $p\_i \propto 1/i$, and let
the cache hold 8 prompts' pages. With $\lambda\_i = \lambda / (i H\_{64})$ and
$H\_{64} = 4.744$, the capacity equation
$\sum\_{i=1}^{64}(1 - e^{-A/i}) = 8$ has the solution $A = 2.237$, so the
characteristic time is $T\_C = 2.237 H\_{64}/\lambda = 10.61/\lambda$. The
request-weighted hit probability is $\sum\_i (1/(i H\_{64}))(1 - e^{-A/i}) =
0.404$: about 40% of requests find their prompt in the cache, against the
57% of request mass that the top eight prompts carry — the difference is the
turnover of the cache under the Zipf stream, exactly what Che's mean field
captures and the top-eight share does not. The expected prefill saved per
request is the 512-token prompt minus the last page, times the 40.4% hit
probability, and the curve's capacity sweep from 10% to 100% of the pool is
the check of the approximation: the simulated hit rate follows the Che curve
with its band, and the hit rate at unbounded capacity equals the oracle's
one-token-short-of-full match exactly.

**The opening cell's 512-token system prompt.** A 512-token prompt is 32 pages; at 1.75 MiB a 16-token page for Qwen3-0.6B its blocks hold 58.7 MB of cache. Request 1 computes and inserts all 32 pages; request 2 matches the first 31 pages (496 tokens) and recomputes the last 16-token page, so the recomputed prompt tokens per request fall from 512 to 16 and the prefill compute saved per request is 496 tokens' worth — about 3.6 ms at the RTX 4090's rate — while the 31 matched pages are still read by attention and cost the memory time of 496 $\times$ 114,688 = 56.9 MB per step. The 3.1% recomputed share is the cap and the page rounding, not a miss; the closing question's full re-prefill returns when capacity pressure evicts the shared pages before the next request arrives.

**Forked samples and the shared-prefix kernel.** Eight samples of a
512-token prompt, each generating 128 tokens ($T = 128$), occupy
$\lfloor 512/16 \rfloor + 8 \lceil 128/16 \rceil = 32 + 8 \times 8 = 96$
blocks of 16 tokens with copy-on-write, against $8 \times \lceil 640/16
\rceil = 8 \times 40 = 320$ blocks without sharing: 64 of the saved blocks are
the shared prefix and 8 are the one partial-block copy each sample needs only
if it diverges inside the first suffix block. The kernel reads the 32 prefix
blocks once and the 64 suffix blocks, 96 block reads in all, against the 320
independent reads; in bytes, $96 \times 16 \times 114{,}688 = 176$ MB per step
against $320 \times 16 \times 114{,}688 = 587$ MB, the 70% saving of
[Shared-Prefix Attention](#prefix-kernel). The step time's ratio is slightly
better than the byte ratio because the suffix reads are small per row; the
notebook's cell measures it at $n$ in $\lbrace 1, 8, 32 \rbrace$ against the
ledger.

### The Evaluation Protocol and Artifacts <a id="prefix-protocol" name="prefix-protocol"></a>

The protocol fixes the model, the page size and the workload statements. The
model is Qwen3-0.6B, the engine `RaggedLM` over `PagedKV` at $B = 16$ with
13.2's chunked scheduler, and the page size 16 tokens unless a cell compares
page sizes; hit rates are compared only at equal page size, because the
page-size difference is a property of the granularity and not of the policy.
The three workloads — the 16-times-downscaled Mooncake conversation excerpt
with one 512-token block id mapped to one 32-token page, the Mooncake
tool-and-agent excerpt, and the Zipf synthetic set with $K$ in $\lbrace 1, 8,
64 \rbrace$ — are recorded with their windows, seeds and the downscaling
statement; the Mooncake licence is checked before the excerpt is committed,
with a fallback that ships the download script and the derivation code, and the
excerpt's hash ids are `lm-mooncake-down16-blocks`.

The correctness cells run before the capacity sweep: the oracle comparison at
unbounded capacity requires the measured hit tokens to equal
`d2l.oracle_hit_rate` exactly, with no noise band, and the tree's match, lock,
insert and evict rules are also exercised by the property tests inherited from
13.3's allocator. The arms — cache off, cache on with first-come-first-served
admission, and cache on with longest-prefix-match admission — run the capacity
sweep from 10% to 100% of the pool in the simulator (five seeds) and three
live capacity points (three seeds), with a live point outside the seed band
widened by 15% flagged. The longest-prefix-match arm reports the maximum wait
beside the hit rate, and the aging parameter is swept in the exercise. The fork
cell reports the block counts against 13.3's formula exactly and the prefill
saved against the no-sharing arm; the shared-prefix attention cell reports step
time and cache bytes at $n$ in $\lbrace 1, 8, 32 \rbrace$ against the
one-prefix-plus-$n$-suffix ledger. The live capacity points are the simulator's three fractions chosen to bracket the knee of the hit-rate curve — low, middle and high — rather than a full sweep; the simulator's capacity sweep draws the curves and the live points are the calibration that its bands are not a fiction. The longest-prefix-match arm's maximum wait is the maximum over requests and seeds of the time from intended send to admission, reported beside the hit rate and never without it; the aging sweep holds the load and the trace fixed while the aging weight moves.

The artifacts are `lm-prefix-cache-t1` (the
hit-rate and time-to-first-token rows, the capacity sweep, the arms and the
maximum-wait column), `lm-mooncake-down16-blocks` (the downscaled hash ids and
the downscaling statement), and the vLLM prefix-cache counters from the oracle
comparison. The prefixes' keys include the adapter, the cache dtype and the
cache salt as stated in [When Two Requests May Share](#prefix-when); the
engine's prefix cache is on for the cache-on arms and off wherever a earlier
sweep's prompts were not meant to repeat.

### Related Methods and Contrasts <a id="prefix-relations" name="prefix-relations"></a>

The section's tree is **RadixAttention**'s radix tree and vLLM's
hash-chained blocks at two granularities: SGLang's
[RadixAttention](https://arxiv.org/abs/2312.07104) and its
[radix cache](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/mem_cache/radix_cache.py)
give the token-level version and the fork primitive, and vLLM's
[Automatic Prefix Caching](https://docs.vllm.ai/en/latest/design/prefix_caching.html)
gives the hash-chained page-level version with the extra keys folded into the
hash. **PagedAttention** supplies the reference-counted blocks and the
copy-on-write fork the tree stands on, and the allocator and store are
[Paged KV Memory](#sec_lm_paged_kv)'s.
**Hydragen** is the shared-prefix attention relative, reading a prefix once
for many suffixes; FlashInfer's cascade inference is its production kernel
form, and the section measures 12.2's kernel rather than building either. The
**Mooncake** paper and the FAST'25 traces give the hash-id workload and the
reuse structure of real traffic; **Large Language Monkeys** gives the repeated-
sampling workload whose $n$ samples are the fork and shared-kernel cell.

The rest of the chapter is the tree's neighbours. The chunked scheduler of
[Continuous Batching and Chunked Prefill](#sec_lm_continuous_batching)
supplies the waiting-queue ordering that the `'lpm'` policy replaces, and the
cache keys' adapter field is the serving half of
[Serving Many Adapters](#sec_lm_multi_model_serving);
the store that holds shared blocks beyond the GPU's capacity is
[KV-Cache Offload, Stores and Prefix-Aware Routing](#sec_lm_kv_stores),
and the router that sends requests to the replica holding their prefix is its
routing half. The disaggregation hand-off of
[Prefill and Decode Disaggregation](#sec_lm_disaggregation)
uses `adopt_prefix` to install a transferred prefix. The positional condition
is [Positional Information](16_chapter_attention-02-positional-information.md#sec_positional-information)'s;
the non-prefix reuse that this section excludes as approximate is the KV-cache
selection and eviction literature of
[KV-Cache Eviction and Selective Reading](13_chapter_lm-12-inference.md#sec_lm_kv_eviction).
The appendix's [Model Serving](37_chapter_appendix-tools-for-deep-learning.md#sec_model_serving)
with its toy prefix cache ([fig_tools_prefix_cache](37_chapter_appendix-tools-for-deep-learning.md#fig_tools_prefix_cache))
is superseded by this section; Smola's efficiency notes give the
copy-against-recompute framing of the capacity question, and
[Inside vLLM](https://blog.vllm.ai/2025/09/05/anatomy-of-vllm.html) describes
prefix caching in the production manager. The workloads' group sampling is
[Section 25.5](09_chapter_lm-08-rl.md#sec_lm_rl_systems)'s, and the best-of-$n$
sampling of reasoning models is the parallel-sample relative.

### Limits of the Evidence <a id="prefix-limits" name="prefix-limits"></a>

The evidence is one model, one host, three traces and page-level caching. The
model is Qwen3-0.6B; the engine is the book's `RaggedLM` over `PagedKV` at
$B = 16$, and the shared-prefix kernel is 12.2's kernel called through
`shared_prefix_decode`, not Hydragen or FlashInfer's cascade inference. The
Mooncake excerpts are 16-times downscaled with one original 512-token block id
mapped to one 32-token page; the compute ratios differ from the original and
the reuse structure is preserved, and the absolute hit rates are the
downscaled trace's. The Zipf synthetic set is synthetic: its popularity and
uniform 512-token prompts are a model, and a real deployment's popularity is
neither exactly Zipf nor stationary over the day. Hit rates are compared only
at equal page size; SGLang's page size 1 reports higher hits than vLLM's 16 on
the same trace, which is why the section's policy comparisons hold the page
size fixed and the page-size exercise reports the difference separately.

The oracle comparison is exact at unbounded capacity and is the correctness
claim; the Che approximation is a model of LRU and the capacity sweep checks it
rather than equating it. The longest-prefix-match arm's maximum wait is a
measured cost on the clipped traces and the aging sweep is an exercise; a
production traffic mix with many short-prefix requests may value fairness more
than the hit-rate gain, and the section reports both. The agent trace's
tool-call gaps are the Mooncake tool-and-agent timestamps' gaps; the open
exercise models the delay at which keeping the cache stops paying, but the
notebook does not itself vary the delay. The privacy boundary is stated — the
cache salt and the key fields — and side channels are not measured. The prefix
cache is the GPU pool's; the host tier, the remote store and the routing across
replicas are 13.6's, and the capacity sweep stops at one GPU's pool. Finally,
the first-order time-to-first-token model is a prediction overlay, not a
measured identity; the residual is the cache read of the matched prefix and
the chunked step's overhead.

### Open Questions <a id="prefix-open" name="prefix-open"></a>

**Keeping or evicting through a tool call.** An agent request's tool call takes
a random delay before the next turn re-sends the context; during that delay
the cache may keep the blocks (risking eviction of other requests' blocks) or
evict them (forcing a re-prefill when the turn arrives). The Mooncake
tool-and-agent timestamps carry the gaps, and a model of the delay — a
distribution fit from the trace — would answer the delay at which keeping
stops paying at a given load and warm-prefix fraction. The open exercise asks
for that arm; deciding the policy per request from the trace's gap distribution
and the cache's occupancy is the serving question.

**Cache-aware admission and fairness.** Longest-prefix-match admission raises
the hit rate by serving the requests most likely to hit; with no aging, a
request with a short match can wait behind an endless stream of matching ones.
The aging term trades hit rate against maximum wait, and which term is fair —
age, the request's objective, a tenant's share — is a policy question beyond
the section's sweep. A two-tenant workload with different objectives and shared
system prompts would measure the trade's class split, and the virtual token
counter of
[Scheduling under Overload](#sec_lm_overload_scheduling)
is the fairness relative the admission ordering would need.

**Keys, salts and side channels.** The key must include the adapter, the cache
dtype, the attention scheme, the prompt modifier and a tenant salt, or a hit
returns another tenant's state. How the salt is managed (per tenant, per
session, per API key), how the timing of hits leaks the presence of another
tenant's prompts, and the cost of the hash chaining with the extra keys on the
critical path are not measured; vLLM's `cache_salt` is the production hook,
and a formal treatment of the side channel is open.

**Granularity between page-level and token-level.** SGLang's token-level
radix catches partial-page agreement and vLLM's page-level hash table catches
aligned prefixes; the difference is the page-size sweep's hit-rate column. A
hierarchical tree — fine granularity for hot short prefixes and coarse pages
for long ones — or a hybrid page-and-token key might keep the hit rate of
page size 1 with the metadata of page size 16; the design and its metadata
cost are not built here, and the comparison at equal page size is the
section's evidence for the trade.

**From one GPU's capacity to the fleet.** The capacity sweep evicts inside one
GPU's pool; a prefix that outlives the pool lives in host memory, NVMe or a
remote store (13.6), and a fleet of replicas has the prefix on one replica and
requests arriving at another. How eviction and promotion across tiers interact
with the radix tree's reference counts, and how a router thins the arrival
stream so each replica's hit rate stays near the oracle, are the next sections'
subject; the tree here is the data structure those tiers share.

### A Checklist for a Prefix Cache <a id="prefix-checklist" name="prefix-checklist"></a>

1. **Write the key down** with every field that changes the stored keys and
   values: model and version, adapter id, tokenizer and chat-template version,
   prompt-side modifier, cache dtype and quantization, attention scheme, and a
   tenant cache salt. A hit with a missing field is a correctness and privacy
   bug.
2. **Share only prefixes**: same tokens at the same absolute positions from
   position zero, aligned to whole pages. A mid-prompt shared substring is not
   a prefix and its reuse is approximate.
3. **Keep the tree page-aligned**: split nodes on page boundaries, match by
   page hashes, insert only full pages, and insert after the step that computed
   the tokens so two identical prompts in one step do not share.
4. **Cap a full-prompt hit at `len - 1`** (rounded down to whole pages) so the
   last prompt token's logits are always computed; on a fully cached 512-token
   prompt with $B = 16$, expect a 496-token hit and one recomputed page.
5. **Count references on both sides**: one from the tree and one per running
   sequence per block; lock a running sequence's path and unlock on retirement;
   evict only unlocked leaves in least-recently-used order so a node outlives
   its descendants. Check the oracle equality at unbounded capacity exactly.
6. **Predict before measuring**: oracle hit rate for the trace's reuse, Che's
   characteristic time $\sum\_i (1 - e^{-\lambda\_i T\_C}) = C$ for the LRU
   capacity sweep, and the first-order time-to-first-token saving
   $t\_p(n) - t\_p(n - \text{hit})$; report the measured curve against both.
7. **Compare hit rates only at equal page size** and state the page size and
   the downscaling of any excerpt; report SGLang's token-level and vLLM's
   page-level as different granularities, not different policies.
8. **Report the maximum wait next to the hit rate** for the
   longest-prefix-match admission, state the aging parameter, and show the
   first-come-first-served and cache-off arms beside it.
9. **Measure the shared-prefix kernel against the ledger**: one prefix read
   plus $n$ suffix reads, not $n$ prefixes; check the blocks against 13.3's
   fork formula and the bytes against $P k\_{\text{KV}} + n T k\_{\text{KV}}$
   at $n$ in $\lbrace 1, 8, 32 \rbrace$.
10. **Keep the cache off where prompts are not meant to repeat**, and state
    the arms' cache state in every row; the production default is on, which is
    why a synthetic benchmark that repeats prompts must switch it off.

### What the Section Establishes <a id="prefix-closing" name="sec_lm_prefix_caching"></a>

Two requests may share blocks only when the weights, the adapter, the tokens at
the same absolute positions, the execution configuration and the page alignment
all agree; the cache key carries every one of them and a tenant salt, which is
a privacy boundary as well as a correctness one. Prefix caching stores those
prefixes in a radix tree of page-aligned token runs: match walks the page
hashes from the root, insert splits at page boundaries, running sequences lock
their path, eviction removes unlocked leaves in least-recently-used order, and
the tree holds one reference to every block while running sequences hold
theirs. Three rules are the tests' core: a full-prompt hit is capped at
`len - 1` (a fully cached 512-token prompt matches 496 tokens at $B = 16$ and
recomputes one page), only full pages are cached, and insertion follows the
step that computed the tokens. vLLM's hash-chained pages and SGLang's
token-level radix tree are the same trie at two granularities; longest-prefix-
match admission raises the hit rate over first-come-first-served at a measured
maximum-wait cost. Multi-turn chat and agent loops are the workloads that share
most, and parallel samples add the copy-on-write fork and the shared-prefix
attention kernel, which reads the prefix's blocks once for all $n$ rows — 176
MB against 587 MB per step at $n = 8$, $P = 512$, $T = 128$ — rather than $n$
times. The oracle hit rate is exact at unbounded capacity and the Che
approximation predicts the LRU capacity curve from the characteristic time
$\sum\_i (1 - e^{-\lambda\_i T\_C}) = C$ (a 0.404 request-weighted hit
probability for the 64-prompt Zipf set at capacity 8), with the first-order
time-to-first-token saving $t\_p(n) - t\_p(n - \text{hit})$. The capacity
question — what happens when the shared blocks do not fit — is the next
section's store and routing.

### Notation for This Section <a id="prefix-notation" name="prefix-notation"></a>

| symbol | meaning |
|---|---|
| $B$ | page or block size in tokens (16 default) |
| $n$, $P$, $T$, $r$, $q$ | prompt length; shared prefix length; suffix length; $P \bmod B$; $\lfloor P/B \rfloor$ |
| $h$, $\text{hit}$ | matched prefix tokens |
| $K$, $C$ | number of cached items/prompts; cache capacity in items |
| $\lambda\_i$, $p\_i$ | request rate of item $i$; request probability $p\_i = \lambda\_i/\sum_j \lambda\_j$ |
| $T\_C$ | Che's characteristic time solving $\sum\_i(1 - e^{-\lambda\_i T\_C}) = C$ |
| $h\_i$ | hit probability of item $i$, $1 - e^{-\lambda\_i T\_C}$ |
| $t\_p(n)$ | prefill time of an $n$-token prompt in the ragged step |
| $k\_{\text{KV}}$ | cache bytes per token (112 KiB for Qwen3-0.6B) |
| $H\_K$ | $K$-th harmonic number, $\sum\_{i=1}^{K} 1/i$ |

### Reading the Section's Claims <a id="prefix-reading" name="prefix-reading"></a>

The section makes four kinds of statements. The **identities and derivations**
— the five sharing conditions and the key fields, the radix tree's match,
split, lock and eviction rules, the `len - 1` cap and page rounding (496 of
512 at $B = 16$), Che's characteristic-time equation
$\sum\_i (1 - e^{-\lambda\_i T\_C}) = C$ with its Zipf solution $A = 2.237$
and hit probability 0.404, the first-order saving $t\_p(n) - t\_p(n -
\text{hit})$, and the shared-prefix read's blocks
$\lfloor P/B \rfloor + n \lceil T/B \rceil$ and bytes
$P k\_{\text{KV}} + n T k\_{\text{KV}}$ — are derivations, and the worked
cases check them on numbers small enough to recompute. The **implementation
checks** — the measured hit tokens equal to `d2l.oracle_hit_rate` exactly at
unbounded capacity, the allocator invariants inherited from 13.3, the fork
block count against the formula, and the shared-prefix kernel's step time and
bytes against the one-prefix-plus-$n$-suffix ledger — are exact where they can
be and fail loudly. The **model claims** — the agent trace's hit rate far above
the conversation trace's, time to first token falling by the first-order model
where hits occur, longest-prefix-match admission raising the hit rate over
first-come-first-served at a measured maximum-wait cost, Che's approximation
tracking the simulated hit rate against capacity for the Zipf set, and the
shared-prefix read scaling as one prefix plus $n$ suffixes — are measured on
Qwen3-0.6B on this host under the stated protocol, with the downscaled Mooncake
excerpts and their statement travelling with the rows. The **directions from
the literature** — RadixAttention's tree and fork, vLLM's hash-chained blocks
and cache salt, Hydragen's shared-prefix attention and FlashInfer's cascade
inference, Mooncake's hash-id traces, and the parallel-sample workload of
repeated sampling — are stated where the measurement agrees; the magnitudes are
the notebook's and the host's.

### Summary <a id="summary-4" name="summary-4"></a>

- Requests may share blocks only with the same weights, adapter, tokens at the
  same absolute positions, execution configuration (dtype, quantization,
  attention scheme, prompt modifier) and page alignment; the key includes a
  tenant cache salt for correctness and privacy.
- The radix tree matches page hashes from the root, splits nodes at page
  boundaries, locks running sequences' paths, inserts full pages after the
  step that computed them, caps a full-prompt hit at `len - 1` (496 of 512
  tokens at $B = 16$) and evicts unlocked leaves in least-recently-used order;
  the tree holds one reference per block and each running sequence holds one.
- vLLM's hash-chained blocks (page-level) and SGLang's RadixAttention
  (token-level) are the same trie at different granularity; cache-aware
  longest-prefix-match admission with aging raises the hit rate over
  first-come-first-served at a measured cost in maximum wait.
- Multi-turn chat, agent loops and parallel samples share the most; the
  shared-prefix kernel reads the prefix's blocks once for $n$ rows
  ($P k_{\text{KV}} + n T k_{\text{KV}}$ bytes against $n(P + T)
  k_{\text{KV}}$: 176 MB against 587 MB at $n = 8$, $P = 512$, $T = 128$).
- The oracle hit rate is exact at unbounded capacity; Che's approximation gives
  $h_i = 1 - e^{-\lambda_i T_C}$ with $\sum_i(1 - e^{-\lambda_i T_C}) = C$,
  its Zipf(1) 64-prompt capacity-8 case has $A = 2.237$ and request-weighted
  hit probability 0.404, and the first-order time-to-first-token saving is
  $t_p(n) - t_p(n - \text{hit})$.
- The opening cell's 512-token system prompt falls from paying 512 recomputed
  tokens per request to 16 (one page) when the cache holds the prefix; under
  capacity pressure the miss returns, which is 13.6's store and routing
  problem.
- The notebook compares cache-off, first-come-first-served and
  longest-prefix-match arms over a 10%–100% capacity sweep and three live
  points, the fork cell ($n$ in $\lbrace 2, 4, 8 \rbrace$) and the
  shared-prefix attention cell ($n$ in $\lbrace 1, 8, 32 \rbrace$).

### Exercises <a id="exercises-4" name="exercises-4"></a>

1. **(check) Which requests may share?** Three requests arrive with the same
   first 64 tokens but different adapters, different cache dtypes and
   different first pages. Say which pairs may share blocks and which key field
   separates each pair that may not.
1. **(check) The cap and the partial page.** Explain why the last prompt token
   must be recomputed on a full hit, and what a cache that stored partial
   pages would corrupt or miscompute; compute the matched length for a
   fully cached 512-token prompt at $B = 16$.
1. **(derive) Che's approximation and the Zipf set.** Derive Che's
   approximation from the characteristic time, then compute its request-weighted
   hit probability for a Zipf(1) set of 64 prompts at capacity 8 and compare it
   with the top-eight request mass.
1. **(derive) Shared-prefix blocks and reads.** Derive the blocks and the
   bytes read by the shared-prefix kernel for $n$ samples with a shared prefix
   against $n$ independent rows, and evaluate both at $n = 8$, $P = 512$,
   $T = 128$ and $B = 16$.
1. **(measure) Page sizes on the Mooncake excerpt.** Measure the hit rate at
   page sizes 1, 16 and 64 on the Mooncake excerpt, comparing only at equal
   page size, and explain why SGLang's page size 1 reports higher hits than
   vLLM's 16 on the same trace.
1. **(measure) Maximum wait under longest-prefix-match admission.** Measure
   the maximum wait under longest-prefix-match admission against the aging
   parameter at a fixed load, with the hit rate on the same axes, and find the
   aging value where the maximum wait approaches the first-come-first-served
   arm's.
1. **(open) Through a tool call.** Build a multi-turn agent arm where each
   turn's tool call takes a random delay during which the cache must be kept or
   evicted and re-prefilled, and find the delay at which keeping stops paying
   at a given load.
1. **(check) Forked samples.** For $n = 2$, $P = 512$ and $T = 128$ at
   $B = 16$, compute the blocks with and without copy-on-write sharing and the
   prefill tokens saved by the prefix match.

## Scheduling under Overload <a id="sec_lm_overload_scheduling" name="sec_lm_overload_scheduling"></a>

The reader offers 13.2's engine 1.3 times its saturation rate. The opening cell
prints a queue that grows without bound, a tail time to first token that grows
with the length of the run, and a goodput of zero, while throughput is at its
maximum. The throughput says the GPU never idles; the goodput says not one of
the requests that count met its contract. What should a server do with work it
cannot finish in time? The answer is a set of policies the scheduler applies at
each iteration — shedding, preemption, priorities and a fair queue — and the
policy, not the hardware, sets goodput and fairness from there. Where should a
paused request's cache go? That is the swap-against-recompute question the
section derives, and the tiers beyond the host are
[KV-Cache Offload, Stores and Prefix-Aware Routing](#sec_lm_kv_stores)'s.

### Goodput and Shedding <a id="overload-shed" name="overload-shed"></a>

The queueing curve of
[Workloads and Service Objectives](#sec_lm_serving_workloads)
says what happens past the knee when nothing intervenes: the arrival rate
exceeds the server's capacity, the waiting line grows at the difference, and
the time to first token grows with the run's length. In a goodput objective —
a pair of limits on time to first token and time per output token, with a
request counted as good only when it meets both — every request whose waiting
time has already exceeded its time to first token limit is doomed: serving it
now cannot make it good, and the work spent on it delays the requests behind
it that could still be good. **Admission control** turns that observation into
a rule: a request that has already waited longer than its objective cannot be
good, so **shed** it at the head of the queue and free the capacity for the
requests that can still meet their objectives. The implementation is
`d2l.shed_at_slo`: the scheduler compares each waiting request's elapsed time
since its intended send time with its `slo_ttft`, drops the ones past the
limit from the waiting queue before admitting the rest, and counts them in the
**shed fraction**. The dropped requests are failed requests in the goodput
accounting, not invisible ones.

Shedding is a scheduling feature, not a client feature. A client that gave up
or timed out would also stop sending, but the decision would be the client's
and the server would learn of it only when the request never arrives or the
connection closes; the server's queue would still receive work it cannot
complete on time from clients that keep retrying. The scheduler that sheds has
the queue, the request's elapsed time and the objective in front of it and can
make the decision at the head of the queue every iteration; what the client
sees is a refusal (an overload response or a closed stream) that tells it
whether to retry, and the server's statistics record the shed count beside the
goodput. **Backpressure** is the same idea at the admission boundary: a server
past its capacity refuses new requests instead of enqueuing them, so the
client's retry loop, not the server's queue, holds the excess work. The
section measures the server-side shedding; the boundary's refusal policy is a
design choice the section names.

The per-iteration algorithm is small enough to state. At the top of an
iteration, before the scheduler's four moves, the engine walks the waiting
queue in arrival order and compares each request's elapsed time since its
intended send time with its `slo_ttft`; a queued request whose elapsed time
already exceeds the limit is removed from the queue and recorded as shed. The
walk stops once it reaches a request whose elapsed time is still inside its
limit if the queue is ordered by arrival time, or continues if a request with
a tight objective sits behind a loose one — the queue's order and the
shedding test interact, and in the two-class policy below the batch class is
not shed by an objective it does not have. Requests that have already started
(running, in a slot) are not shed by the elapsed-time test: a running request
has met its time to first token and is judged by its per-output-token limit
and its output length, and the preemption rules pause it if its slot or
blocks are needed. The shed requests are counted as failed in the goodput
accounting, never dropped silently, and the shed fraction is the ratio of
shed to offered requests over the run.

The goodput curve with and without shedding is the first claim of the notebook.
Without shedding, past the knee throughput stays at the server's maximum while
goodput falls to zero — a request's time to first token grows with the run's
length, so no request past the knee meets its limit. With shedding at the
objective, goodput stays near the capacity: the requests that arrive when the
queue is short are served within their limits, the ones that would miss are
refused at the head and do not consume capacity, and the measured goodput at
1.3 times saturation is a substantial fraction of the saturation throughput
rather than zero. The shed fraction rises with the offered load, because more
requests arrive than can be served; the goodput and the shed fraction are read
together. One subtlety: a request with no output limit and a generous first
token limit (the batch class of the priority policy below) is never shed by an
objective it does not have; the priority policy must handle it, and the
interaction is why the notebook measures shedding, priorities and fairness as
separate arms.

### Preemption: Recompute or Swap <a id="overload-preempt" name="overload-preempt"></a>

Shedding refuses work that has not started; **preemption** pauses work that has
started. When a running request cannot get a block from the paged allocator —
the cache is full of other requests' blocks and a new prefill chunk or a
decode row needs another block — or when a higher-priority request arrives and
the batch is at its slot limit, the scheduler must pause one running request
rather than fail. The five invariants of
[Paged KV Memory](#sec_lm_paged_kv)
say what pausing may not do: a running request's blocks are referenced by its
table, so pausing it means removing its table entries and releasing its blocks
to the free list (by recompute) or moving the blocks out of the pool (by swap),
and resuming it must put its tokens back at the same logical positions with
the same values. Which request to pause is a policy choice with three named
candidates: the **most recent** request (the last admitted, which has the least
invested work), the **lowest-priority** request (the batch class under the
priority policy below), or the **largest cache** request (freeing the most
blocks per preemption); the notebook's scheduler makes the choice a parameter
and the preemption count reports how often it fires.

**Recompute** pauses a request by freeing its blocks and requeuing it with its
generated tokens appended to its prompt. The request had a prompt of $n\_0$
tokens and has generated $g$ tokens, so its cached state is those $n\_0 + g$
tokens; freeing the blocks loses that state, and when the request is resumed
its prompt is the original prompt followed by the $g$ generated tokens, which
it must prefill again before generating token $g + 1$. The output tokens are
kept, so the request's text continues from the same place; the cost is the
recomputation of the $n\_0 + g$ tokens' prefill, about $n \cdot 2 N / P\_
\text{eff}$ seconds for $n = n\_0 + g$ cached tokens at the fitted prefill
rate. The sampling randomness must be tied to `(request, position)` with a
per-request generator, as
[Continuous Batching and Chunked Prefill](#sec_lm_continuous_batching)
requires, or the resumed request would draw different tokens than an
uninterrupted run; with the tie, preemption changes timing and not outputs.

**Swap** pauses a request by moving its blocks out of the GPU pool to pinned
host memory and moving them back when it resumes. The request's $n$ cached
tokens hold $n k\_{\text{KV}}$ bytes; the move out reads the blocks and writes
the host buffer and the move back reads the host buffer and writes the blocks,
so the round trip costs $2 n k\_{\text{KV}} / \beta\_\text{link}$ seconds at the
host link's bandwidth $\beta\_\text{link}$, plus a fixed per-transfer latency
for the copies and the stream synchronizations. `d2l.swap_blocks(paged_kv,
seq_id, direction)` is the operation: it allocates a pinned host buffer, copies
the sequence's blocks out, frees the GPU blocks and keeps the sequence's table
in a host-side list; on the way back it allocates the same number of GPU
blocks, copies each block to the same logical block index, and rebuilds the
table. The allocator's `truncate` and `adopt_prefix` operations are what the
resumed sequence uses, and a test under 12.3's `det_mode` checks that the
resumed request's logits equal an uninterrupted run's at every position it
regenerates — the same bitwise contract as the ragged step's
[Deterministic and Batch-Invariant Inference](13_chapter_lm-12-inference.md#sec_lm_deterministic_inference)
claim. The choice between recompute and swap is the break-even derived in
[Recompute against Swap: The Break-Even](#overload-derivation): swap wins when
the link is faster than $k\_{\text{KV}} P\_\text{eff} / N$, recompute wins
below it, and for Qwen3-0.6B the break-even sits near a PCIe host link's
bandwidth so the two tie within the measurement spread.

Preemption is counted and reported as part of the scheduler's behavior. The
notebook's metrics are the preemption count, the swapped-block bytes, the
recomputation time, and the resumed requests' outputs against the uninterrupted
arm. A preemption policy that fires often enough to hold the cache below its
limit is doing its job; a policy that preempts a request and swaps it back
within a few steps has paid two transfers for nothing and the count and the
swap timings show it. The `ContinuousScheduler` gains the `preempt` argument
with values `'recompute'` and `'swap'` and the policy's choice of which request
to pause; the same scheduler steps the three policies below.

The mechanics of a swap through the allocator's interface are worth
spelling out because the invariants are checked at each step. On the way out,
`swap_blocks(paged_kv, seq_id, 'out')` reads the sequence's blocks from the
GPU pool into a pinned host buffer in logical block order, calls the
allocator's `truncate` to drop the sequence's table entries and return the
blocks to the free list, and stores the host buffer with the sequence's
length and position; the request's row leaves the step batch and its slot is
free. On the way back, `'in'` allocates a fresh table of the same length from
the free list, copies each host block into the same logical index of the
pool, installs the table through `adopt_prefix`, and puts the request back in
the waiting queue or directly into the next step's decode rows at its
saved position. `copy_slot` and `adopt_prefix` move no cache bytes on the
GPU, so the only GPU traffic is the host copy in each direction; the copies
run on a separate stream so the rest of the batch can overlap them, and the
synchronization that joins them is the fixed latency of the measured round
trip. A recompute preemption is simpler and more destructive: the table is
truncated to empty, the request's prompt becomes its original prompt plus
its generated tokens, and it waits in the queue for its next chunk under the
same chunked budget, so its recovery cost is paid in prefill tokens across
the steps that admit it rather than as one transfer.

### Priorities and Deadlines <a id="overload-priority" name="overload-priority"></a>

A realistic overloaded server has two kinds of work. An **interactive** class
has a tight objective — a short time to first token and a short time per output
token — and a **batch** class has no tight objective (a long or zero limit) and
is willing to wait. Under first come first served the batch requests occupy
slots and cache for as long as their long outputs take, and the interactive
requests wait behind them past their limits; the scheduler's priority tool is
to order the work by **deadline**: the interactive request's deadline is its
arrival time plus its time to first token limit, while the batch request has no
deadline or a very late one. **Earliest-deadline-first** (EDF) serves the
runnable request with the earliest deadline and, when the batch is full and an
interactive request with an earlier deadline arrives, **preempts** a batch
request to make room — recomputing or swapping its cache by the mechanism
above. EDF is optimal for a single resource with preemption when deadlines are
the objective, which is the theoretical reason the notebook uses it as the
priority arm.

Starvation is the failure mode the objective ordering creates. If interactive
requests arrive continuously with tight deadlines, every batch request has a
later deadline than every new interactive one, so the batch class never runs
— it starves — and the goodput of the batch class is zero. **Aging** bounds
the starvation: a waiting request's effective priority improves with the time
it has waited, or equivalently its effective deadline is pulled earlier by an
aging term proportional to its wait, so after a bounded wait a batch request's
effective deadline precedes the interactive requests' and it runs. The aging
parameter is the knob: too small and the batch class starves, too large and
the interactive class's tail suffers because aged batch requests preempt
interactive ones. The notebook measures the aging parameter against the batch
class's maximum wait and the interactive class's tail time to first token — the
claim is that EDF keeps the interactive class within its objective at the
batch class's expense and that aging bounds the batch class's maximum wait,
both measured — and the exercise sweeps the aging parameter on the same pair
of axes.

The deadline order has a standard exchange proof which is worth one
paragraph because it says what the policy's assumption is. With one resource
and preemption, suppose a schedule meets all deadlines and has an inversion:
a request $A$ with a later deadline runs while a runnable request $B$ with an
earlier deadline waits. Move $B$ into the slot $A$ occupied and $A$ to where
$B$ would have run; $B$ finishes no later than before (its new slot is earlier
or equal), and $A$ finishes where $B$ did, which is before $B$'s deadline and
hence before $A$'s later deadline. Repeating removes all inversions, so
earliest-deadline-first is feasible whenever any preemptive schedule is. The
assumptions are what the engine breaks: several requests run at once in a
step, the token budget bounds the work per step rather than a unit-rate
machine, and preemption carries the recompute or swap cost, so the theorem is
a guide rather than a guarantee. Aging can be written as an effective
deadline $D^{\text{eff}} = \text{arrival} + \text{slo} - a \cdot
\text{wait}$ with aging weight $a \ge 0$ (equivalently a priority boost
proportional to wait); large $a$ makes an old batch request overtake new
interactive ones, small $a$ lets the batch class starve, and the parameter
swept in the exercise is that $a$ against the batch maximum wait and the
interactive tail.

The interaction with preemption is the part that makes the priority policy a
scheduler rather than a sort. Preempting a batch request to admit an
interactive one frees a slot and its blocks; resuming the batch request later
pays the recompute or swap cost; if interactive arrivals are frequent enough,
the batch request is preempted and resumed repeatedly and its progress per
unit of wall time collapses even under aging. The notebook's preemption count
and per-class tail latencies are read together for this reason, and the
sampling tie to `(request, position)` is what keeps the resumed batch request's
outputs equal to the uninterrupted run's while its timing changes.

### Fairness across Tenants <a id="overload-fair" name="overload-fair"></a>

The requests of an overloaded server can also belong to different tenants, and
first come first served is not fair among them in any sense a tenant can plan
against. A tenant whose arrival process is bursty — the code trace's arrival
pattern in the notebook — sends a burst of requests that fills the queue; the
steady tenant's requests arrive behind the burst and wait, and the capacity the
steady tenant gets is the residual after the burst. Formally, under first come
first served and two tenants offering rates $\lambda\_1$ and $\lambda\_2$ to a
capacity $\mu$, each tenant's share of served requests is proportional to its
offered demand, $\lambda\_i / (\lambda\_1 + \lambda\_2)$ of $\mu$, regardless of
which tenant is which or what each was promised. **A weighted fair queue over
tokens** replaces that proportional-to-demand share with a share bounded by
the tenant's weight.

The book's fair queue is the **virtual token counter** (VTC) of the fairness
paper. Each tenant $j$ has a counter $V\_j$, and the scheduler serves the
tenant with the smallest counter among those with waiting work; when the
tenant is served, its counter is charged the tokens of the work served — the
prompt tokens and the output tokens, at the rates the notebook states, with
output tokens charged more heavily than prompt tokens in the paper's weighting.
The counter is the tenant's cumulative service priced by tokens, and serving
the smallest counter is weighted fair queueing's rule: a tenant that has
received less service per unit weight has a smaller counter and is served
next. The charge per prompt token and per output token differ because a
request's cost to the server is not uniform over its tokens — a prompt token's
prefill is compute-bound and shared in a chunk, an output token's decode step
reads the whole weight and cache — and the notebook prints the weights it
charges with the fairness table so the shares can be recomputed. A tenant with
weight $w\_j$ and demand $\lambda\_j$ is guaranteed up to
$w\_j/\sum\_k w\_k \cdot \mu$ requests per second when its demand reaches that
share and its share is capped by its demand; capacity a tenant does not use
flows to the other tenants.

The counter's update rule makes the weighted share a line. Let tenant $j$
have weight $w_j$ and let one of its requests consume $c = w_{\text{in}} p
+ w_{\text{out}} o$ charged units for $p$ prompt and $o$ output tokens, with
the notebook's stated $w_{\text{in}}$ and $w_{\text{out}}$. The virtual
token counter $V_j$ is advanced by $c / w_j$ when the tenant is served, and
the scheduler always serves the waiting tenant with the smallest $V_j$ (the
counters are compared after adding the request's charge, as in weighted fair
queueing's virtual finish time). Two tenants with equal weights and equal
token charges advance equally per token, so the one that has received less
service is served next; a tenant with weight 3 advances three times more
slowly and receives three times the tokens before the counters meet. The
division by $w_j$ is what makes the guarantee $w_j / \sum_k w_k \cdot \mu$
of the capacity: the counter is service normalized by entitlement. The token
rates $w_{\text{in}} \lt w_{\text{out}}$ reflect the different cost of a
prompt token and an output token to the server; the notebook prints the two
weights with its fairness table so a reader can recompute every share.

Two tenants and a capacity make the contrast numeric; the derivation is in
[The Fair Queue's Shares](#overload-shares). With a capacity of 6 requests per
second and tenants offering 10 and 1 requests per second, first come first
served gives the heavy tenant $6 \times 10/11 = 5.45$ and the steady tenant
$6 \times 1/11 = 0.55$, so the steady tenant loses 45% of its requests even
though its demand is well inside the capacity. An equal-weight fair queue
gives each tenant up to half the capacity, 3 requests per second; the steady
tenant's demand of 1 is wholly within its share, and the unused 2 returns to
the heavy tenant, which serves 5 — the steady tenant's 1 request per second is
served in full and the heavy tenant absorbs the rest. The weighted version
with weights 3:1 gives the heavy tenant a cap of 4.5 and the steady tenant 1.5;
the steady tenant still serves its 1 and the heavy tenant takes 5. The
difference between the two congestion-control schemes is the isolation: under
first come first served the steady tenant's share falls as the bursty tenant's
demand rises, while under the fair queue a tenant inside its weighted share is
isolated from the other's demand. The cost is efficiency's: the fair queue's
order may leave the GPU less than full when the smallest-counter tenant's next
request does not fit the token budget or is waiting on its own arrival, and
the section's fairness claim is measured beside the goodput curve so the
isolation is not read without its cost.

### Overload across Replicas <a id="overload-migration" name="overload-migration"></a>

One paragraph places the same problem at the cluster's scale. A fleet of
engine replicas can be unevenly loaded — a bursty tenant's requests land on one
replica while another idles — and the cluster-level form of preemption is
**migration**: a running request on the overloaded replica is paused, its cache
is moved to a less loaded replica, and it resumes there, the Llumnix idea. The
transfer cost is the same $2 n k\_{\text{KV}} / \beta\_\text{link}$ accounting
of the swap break-even with the inter-replica link's bandwidth in place of the
host link, and the request's resume uses the same table-at-the-same-positions
invariant as swap. The migration is a cluster scheduler's preemption decision
with the request's priority and the replicas' loads as inputs; the transfer
itself and the routing of new requests to replicas are the offline store,
prefix-aware router and disaggregated pools of
[KV-Cache Offload, Stores and Prefix-Aware Routing](#sec_lm_kv_stores)
and [Prefill and Decode Disaggregation](#sec_lm_disaggregation),
and the exercise asks for the two-replica migration measurement.

### What the Notebook Measures <a id="overload-notebook" name="overload-notebook"></a>

The notebook asks which admission, preemption and fairness policy keeps goodput
under overload and gives each tenant its share. The model is Qwen3-0.6B on
`PagedKV` of [Paged KV Memory](#sec_lm_paged_kv)
with 13.2's chunked scheduler; the trace is the clipped Azure conversation
trace split into two tenants, one bursty using the code trace's arrival
pattern and one steady; the loads run from 0.8 to 1.6 times saturation, with
five simulator seeds and three live loads. The policies are first come first
served; shedding at the objective; earliest deadline first with two classes and
preemption of the batch class; and the virtual token counter across the two
tenants — each with recompute or swap as the preemption mechanism. The
opening cell is the first-come-first-served arm at 1.3 times saturation: the
queue grows without bound, the tail time to first token grows with the run's
length, goodput is zero and throughput is at its maximum.

The policies share the scheduler of
[Continuous Batching and Chunked Prefill](#sec_lm_continuous_batching):
`d2l.ContinuousScheduler` gains the `policy` values `'edf'` and `'vtc'`, the
`preempt` argument with values `'recompute'` and `'swap'`, and the choice of
which running request to pause; `d2l.shed_at_slo` is the shedding test at the
head of the waiting queue and `d2l.VirtualTokenCounter` holds the per-tenant
counters and weights. The swap cell measures `d2l.swap_blocks` moving a
request's blocks to pinned host memory and back: round-trip time against
prefix length 64 to 4,096 and against the recompute time, with the break-even
from the derivation using 13.2's fitted $P\_\text{eff}$ and the hardware
chapter's measured host bandwidth — pinned memory on the build box and the
committed A100 host-bandwidth row, both printed next to the break-even. The
metrics are goodput, shed fraction, preemption count, per-tenant share of
served tokens, per-class tail time to first token and maximum wait.

The claims that survive the noise are five. Without shedding, goodput falls to
zero past the knee while throughput stays high; with shedding it stays near
capacity — measured, with the direction from 13.1's queueing curve. Earliest
deadline first keeps the interactive class within its objective at the batch
class's expense, and aging bounds the batch class's maximum wait — measured.
The fair queue holds the steady tenant's share near its weight while first
come first served gives the bursty tenant most of the capacity — measured,
with the direction from [The Fair Queue's Shares](#overload-shares). For
Qwen3-0.6B, recompute and swap tie within the measurement spread, and the
derivation says why: its break-even link bandwidth sits at the host link's
bandwidth. The reused pieces are `d2l.ContinuousScheduler` of 13.2,
`d2l.PagedKV` of 13.3, `d2l.SimExecutor` and `d2l.ServeStepModel` of 13.2,
`d2l.goodput` and `d2l.latency_report` of 13.1, and the hardware chapter's
host-link measurement.

<!-- Figure slot: fig_lm_overload_queue: a queue under three policies: who is served, paused, refused, with the tenant and class marked. -->
<!-- Figure slot: fig_lm_overload_goodput: goodput against offered load for the admission policies. -->
<!-- Figure slot: fig_lm_overload_fairness: per-tenant share and per-class tail time to first token against offered load. -->

### Recompute against Swap: The Break-Even <a id="overload-derivation" name="overload-derivation"></a>

The two preemption mechanisms differ only in the cost of restoring a paused
request's state, and the comparison is a per-token comparison that cancels the
request's length. Pausing a request with $n$ cached tokens costs, by **swap**,
the out-and-back transfer of its $n k\_{\text{KV}}$ bytes at the host link's
bandwidth $\beta\_\text{link}$:

$$T\_\text{swap} = \frac{2 n k\_{\text{KV}}}{\beta\_\text{link}},$$

and by **recompute**, the prefill of the $n$ tokens again at the fitted
prefill rate $P\_\text{eff}$:

$$T\_\text{recompute} = \frac{2 N n}{P\_\text{eff}},$$

where the prefill of one token costs $2 N / P\_\text{eff}$ seconds — the same
$2 N$ operations per token the ragged step counts, with the fitted effective
arithmetic rate of 13.2's `ServeStepModel`. Swap wins when
$T\_\text{swap} \lt T\_\text{recompute}$, which is

$$\frac{2 n k\_{\text{KV}}}{\beta\_\text{link}} \lt \frac{2 N n}{P\_\text{eff}}
\quad\Longleftrightarrow\quad
\beta\_\text{link} \gt \frac{k\_{\text{KV}} P\_\text{eff}}{N}.$$

The request's $n$ cancels: the break-even bandwidth
$\beta^\ast = k\_{\text{KV}} P\_\text{eff} / N$ depends on the model's cache
bytes per token, its parameter count and the fitted arithmetic rate, not on
how far a request got before it was paused. A model with a large cache and a
small arithmetic-to-parameter ratio — large $k\_{\text{KV}}$, small $N$ —
favors recompute; a model with many parameters per cache byte favors swap.
The fixed per-transfer latency $\alpha$ of the copy and the stream
synchronizations shifts the comparison for short prefixes: swap's cost is
really $\alpha + 2 n k\_{\text{KV}} / \beta\_\text{link}$ and recompute's is
$\alpha' + 2 N n / P\_\text{eff}$, so for small $n$ the fixed terms dominate
and the measured round-trip time is above the bandwidth prediction; the
exercise locates the crossing between the latency-dominated small-$n$ regime
and the bandwidth-dominated large-$n$ regime.

Writing the fixed terms makes the crossing explicit. Swap's round trip is
$\alpha + 2 n k_{\text{KV}} / \beta_{\text{link}}$ and recompute's is
$\alpha' + 2 N n / P_{\text{eff}}$, where $\alpha$ is the copy launch and
stream join of one swap and $\alpha'$ the launch and scheduling of the
requeued prefill; the two lines cross where
$n^\ast = (\alpha' - \alpha) / (2 k_{\text{KV}}/\beta_{\text{link}} - 2
N/P_{\text{eff}})$, and the measured round trip at small $n$ sits above the
asymptote $2 n k_{\text{KV}} / \beta_{\text{link}}$ by $\alpha$. On the build
box the fixed join is tens of microseconds, so for prefixes above a few
hundred tokens the bandwidth line is the comparison the break-even states;
below it the latency term dominates and the exercise locates the crossing.
The swap cell fits the two constants from the length sweep's ends and reports
the fitted $\alpha$ and $\beta_{\text{link}}$ beside the hard-coded
break-even, rather than assuming the nominal host bandwidth.

For Qwen3-0.6B the numbers are $k\_{\text{KV}} = 112$ KiB per token,
$N \approx 0.44 \times 10^9$ body parameters and $P\_\text{eff} \approx 80$
TFLOP/s from the fitted step model:

$$\beta^\ast = \frac{114{,}688 \times 80 \times 10^{12}}{0.44 \times 10^9}
= 20.9 \times 10^9\ \text{bytes/s} \approx 21\ \text{GB/s}.$$

A PCIe host link delivers about that bandwidth on the build box — the
hardware chapter's pinned-memory path and the committed A100 host-bandwidth row
are printed beside the break-even — so for the smallest model recompute and
swap tie within the measurement spread, which is the notebook's fourth claim
and the reason the model's choice is a tie rather than a verdict. For
Qwen3-30B-A3B the same formula with its cache bytes per token, its active
parameter count and the fitted rate gives a break-even near 6 GB/s: the host
link is several times faster than the break-even, so swap wins there. The
direction is the useful result — bigger models, whose arithmetic per cache
byte is larger, prefer moving the cache; small models, whose prefill is cheap
relative to the bytes, prefer recomputing — and the exact threshold is the
formula above. A Qwen3-8B-scale model's break-even and whether a PCIe link
wins it is the worked case below.

### The Fair Queue's Shares <a id="overload-shares" name="overload-shares"></a>

The fair queue's allocation is weighted max-min fairness over the tenants'
demands. Let tenant $j$ have weight $w\_j$, offered demand $\lambda\_j$ and
the capacity be $\mu$. The fair allocator gives each tenant its weighted share
$w\_j / \sum\_k w\_k \cdot \mu$ capped by its demand; the capacity a
tenant cannot use (its demand below its share) is redistributed to the tenants
that can use it in the same weighted proportion, and the process repeats until
the capacity is exhausted or every demand is met. With two tenants whose
combined demand exceeds the capacity, the allocation is the unique solution of
the two caps; with a tenant whose demand is inside its share, that tenant is
served in full and the other takes the remainder. The **virtual token
counter** implements this online: each tenant's counter is its cumulative
charged tokens minus its weighted entitlement, the scheduler serves the
smallest counter, and charging the served tokens at the tenant's weight makes
the counters equalize at the weighted-fair shares. The token charge is not a
request count because requests' token costs differ; the weights $w\_j$ and the
prompt-versus-output charge rates are the notebook's stated parameters.

Take capacity $\mu = 6$ requests per second, tenants offering $\lambda\_1 =
10$ and $\lambda\_2 = 1$ requests per second. **First come first served**
serves requests in arrival order; the two streams merge in proportion to their
rates, so tenant 1 gets $6 \times 10/11 = 5.45$ and tenant 2 gets $6 \times
1/11 = 0.55$ requests per second — tenant 2's 1 request per second is 45%
unserved even though the system has capacity past tenant 2's demand.
**Equal-weight fair queue** ($w\_1 = w\_2 = 1$): each tenant's weighted share
is $3$; tenant 2's demand of 1 is below its share, so it is served in full;
the unused capacity $3 - 1 = 2$ is redistributed to tenant 1, which gets
$\min(10, 3 + 2) = 5$; tenant 1's other 5 requests per second are refused or
shed, and tenant 2's share is 1 of 1, its whole demand. **Weights 3:1** for
tenant 1 against tenant 2: tenant 1's share is $3/4 \times 6 = 4.5$ and tenant
2's $1/4 \times 6 = 1.5$; tenant 2's demand of 1 is still below its share, so
tenant 2 is served in full and tenant 1 gets $\min(10, 4.5 + 0.5) = 5$; the
realized shares are the same $(5, 1)$ because tenant 2's demand did not rise,
but the guarantee differs — if tenant 2's demand were 2, the 3:1 weights give
it 1.5 and tenant 1 4.5, while equal weights would still give tenant 2 3 and
tenant 1 3. The weighted share matters when the lightweight tenant's demand
grows; the equal-weight case shows the isolation the fair queue buys at the
capacity's full utilization.

### Reading the Opening Cell <a id="overload-opening" name="overload-opening"></a>

The opening cell is the first-come-first-served arm at 1.3 times saturation, and
its three numbers are one queue. Let the server's saturation rate be $\mu = 10$
requests per second and the offered load $1.3\mu = 13$ requests per second;
the excess of 3 requests per second joins the waiting line every second. After
30 seconds of arrivals the backlog is $90$ requests, and Little's law puts the
mean wait at $90/10 = 9$ seconds and the tail at something longer; a request
arriving at the end of the run waits behind almost the whole backlog, while
the server's throughput stays at its maximum 10 requests per second. The
time-to-first-token limit is a fraction of a second at this trace's idle
latency, so every request past the first second is outside its limit: the
goodput is zero and the tail grows with the length of the run, exactly as the
queueing model of 13.1 predicts. Add shedding at the same load: every queue
longer than $\mu \times \text{slo\_ttft}$ — about 10 requests for a one-second
limit — has its oldest members shed, the queue stops growing, the 10 requests
per second that the server can carry arrive to a queue short enough to serve
inside their limits, and the goodput is about 10 requests per second while the
shed fraction is about $3/13 = 23\\%$ of arrivals. That is the section's
picture: the same GPU, the same trace, the same offered load, and a policy
that changes goodput from zero to the capacity at the price of a stated shed
fraction.

### Worked Cases: A 40-Request Queue and Swap against Recompute <a id="overload-worked" name="overload-worked"></a>

**A 40-request queue past its objective.** Take `slo_ttft = 1` s and a queue
of 40 waiting requests, each of which has already waited 1.5 s. A request's
time to first token is measured from its intended send time, so every one of
the 40 has already spent 1.5 s, past the 1 s limit, before its prefill starts:
serving any of them now produces a request that cannot be good, whatever the
server does. Shedding at the head removes all 40 — they are counted as shed
and as failed in goodput — and the next arrival finds an empty waiting queue
and meets its limit. Without shedding, the 40 stay ahead of the new arrival:
if serving a waiting request to its first token takes about 50 ms of step time
(a rough decode-step-plus-prefill-chunk figure at this trace's prompt lengths),
the new arrival waits behind 40 requests for about 2 s and misses its own 1 s
limit as well, so the queue's backlog propagates the failure to every arrival
behind it. The shed fraction here is 40 out of the 41 requests seen; the
goodput counts the new arrival good and the 40 bad, against zero good under
first come first served. The general rule the case shows: a request whose
elapsed wait exceeds `slo_ttft` is already bad, and shedding it at the head
removes the backlog the next arrival would otherwise inherit.

**Swap against recompute for Qwen3-8B.** A Qwen3-8B-class model has 36 layers,
eight key–value heads of width 128 and BF16 entries, so
$k\_{\text{KV}} = 2 \times 36 \times 8 \times 128 \times 2 = 147{,}456$ bytes
(144 KiB) per token; take $N \approx 8.2 \times 10^9$ parameters and the
fitted $P\_\text{eff} \approx 80$ TFLOP/s. The break-even bandwidth is
$\beta^\ast = 147{,}456 \times 80 \times 10^{12} / (8.2 \times 10^9) \approx
1.44 \times 10^9$ bytes/s, about 1.4 GB/s. A PCIe host link at the committed
A100 row's tens of GB/s is more than an order of magnitude above the
break-even, so **swap wins** for this model: moving the cache out and back is
far cheaper than recomputing its prefill. The same formula with Qwen3-0.6B's
numbers gave 21 GB/s, right at the host link, so the smallest model is the
tie and the 8B model is firmly in swap's regime — the direction "larger
models prefer swap" is the one the formula predicts.

**The break-evens of the three models.** The same formula placed beside
the host link's bandwidth sorts the models: for Qwen3-0.6B the break-even is
about 21 GB/s, right at the PCIe host link, so recompute and swap tie within
the measurement spread; for Qwen3-30B-A3B, with its cache bytes per token and
active parameter count and the fitted rate, the break-even is near 6 GB/s,
so the host link is several times above it and swap wins; for Qwen3-8B the
break-even is about 1.4 GB/s, well below the link. The ordering is the ratio
$k_{\text{KV}} P_{\text{eff}} / N$: a model with many parameters per cache
byte prefers moving the cache, and the small model's cheap prefill makes
recompute competitive. A server with several model families on one host
would set each model's preemption mechanism from this formula and print the
break-even beside its link, not from a single cluster-wide default.

**One long request's round trip.** For Qwen3-0.6B, a 4,096-token cached
request holds $4{,}096 \times 114{,}688 = 469.8$ MB. At a 25 GB/s host link
the swap round trip is $2 \times 469.8\\,\text{MB} / 25\\,\text{GB/s} \approx
37.6$ ms, while recompute at $P\_\text{eff} = 80$ TFLOP/s is
$2 \times 0.44 \times 10^9 \times 4{,}096 / 80 \times 10^{12} \approx 45.1$
ms. The two are within 20%, the tie the claim states; at 64 tokens the fixed
per-transfer latency dominates and the measured round trip sits above the
bandwidth prediction, which is the exercise's crossing between the latency-
dominated and bandwidth-dominated regimes.

### The Evaluation Protocol and Artifacts <a id="overload-protocol" name="overload-protocol"></a>

Every policy row is produced under one protocol. The host, GPU, driver and
library versions, Qwen3-0.6B, the `PagedKV` store at $B = 16$ and 13.2's
chunked scheduler, the clipped Azure conversation trace split into two tenants
(the bursty tenant's arrivals from the code trace's pattern, the steady
tenant's from the clipped conversation trace), the loads from 0.8 to 1.6 times
saturation, the five simulator seeds and the three live loads are printed at
the top of the notebook and recorded in the artifact. The policy arms —
first come first served, shedding at the objective, earliest deadline first
with the interactive and batch classes and preemption of the batch class, and
the virtual token counter with its stated weights — share the scheduler and
the trace; the shedding arm's `slo_ttft` and the class objectives are the
section's scaled objectives of 13.1, recorded with each row.

The preemption mechanism is a parameter, not an arm's secret. The reconstructed
logits of a preempted-then-resumed request are compared with an uninterrupted
run under `d2l.det_mode` at every generated position, bitwise or with the
first differing operation named; a request whose sampling randomness is tied
to `(request, position)` must produce equal token ids to the uninterrupted
run. The swap cell uses pinned host memory on the build box and the committed
A100 host-bandwidth row; both numbers are printed next to the derived
break-even, and the cell measures round-trip time against prefix length 64 to
4,096 and against the recompute time on the same lengths. The fixed latency
and the bandwidth are fitted from the two ends of that length sweep, so the
latency-dominated point and the bandwidth-dominated point are reported
separately.

The artifacts are the 13.5 rows of `lm-serving-curves-t1` — one row per
policy, load, seed and class or tenant with goodput, shed fraction, preemption
count, per-tenant share, per-class tail time to first token and maximum wait
— and the swap timings with the pinned-memory and A100 host-bandwidth rows
and the fitted latency and bandwidth. The live points are compared with the
simulator's bands at the same loads, with a live point outside the seed band
widened by 15% flagged; the simulator's five seeds per load carry the band and
the three live loads per policy carry the calibration. A policy's goodput is
reported only beside its shed fraction and its maximum wait, so a policy
cannot look good by refusing all its work; a fair-queue share is reported
only beside the maximum wait and the goodput, so isolation is not read without
its efficiency cost.

### Related Methods and Contrasts <a id="overload-relations" name="overload-relations"></a>

The section's policies are the serving adaptations of classical scheduling and
fair-queueing theory. **Virtual token counter** and its fairness claim are the
fairness paper's: fairness measured over tokens served across tenants, with
the counter charged for prompt and output tokens and the weights the notebook
states. **Llumnix** gives the migration and priority across replicas that the
replica paragraph restates as the cluster-level preemption, with the transfer
cost of 13.6. **Sarathi-Serve** gives scheduling under time-to-first-token
objectives — the chunked prefill budget and its stall rate — and this section
adds the shedding, preemption and fairness layers over the same engine;
**PagedAttention** gives preemption by recompute or swap in the original
engine, and the allocator's blocks are the units the swap moves. Harchol-Balter
gives the priority-queue and fairness background — the M/G/1 priority queues,
the head-of-line effect and the work-conserving idea — for the queueing side
of overload; **Inside vLLM** and the
[vLLM V1 scheduler](https://github.com/vllm-project/vllm/blob/main/vllm/v1/core/sched/scheduler.py)
give the production loop where preemption and priorities live.

The rest of the chapter is the policies' neighbours. The queueing model of
13.1 — the wait growing as $1/(1 - \rho)$ and the goodput collapsing past the
knee — is what shedding and priority answer; the chunked scheduler and its
token budget are
[Continuous Batching and Chunked Prefill](#sec_lm_continuous_batching)'s;
the blocks a swap moves and the allocator's `truncate` and `adopt_prefix` are
[Paged KV Memory](#sec_lm_paged_kv)'s;
the swap's link and the tiers beyond the host are the hardware chapter's
[Memory and Storage Tiers](06_chapter_lm-05-hardware.md#subsec_lm_hw_tier_ladder)
and [Link Measurements](06_chapter_lm-05-hardware.md#subsec_lm_hw_measure_links);
the store that holds swapped blocks and the router that migrates requests are
[KV-Cache Offload, Stores and Prefix-Aware Routing](#sec_lm_kv_stores);
the disaggregated pools and the hand-off of a prefilled request are
[Prefill and Decode Disaggregation](#sec_lm_disaggregation);
the batch-invariance contract behind the resumed request's equal logits is
[Deterministic and Batch-Invariant Inference](13_chapter_lm-12-inference.md#sec_lm_deterministic_inference);
and Smola's efficiency notes give the copy-against-recompute framing of the
break-even. The appendix's
[Model Serving](37_chapter_appendix-tools-for-deep-learning.md#sec_model_serving)
is where the client's view of a refusal and the serving landscape belong.

### Limits of the Evidence <a id="overload-limits" name="overload-limits"></a>

The evidence is one model, one host, two tenants and a small set of policies.
The model is Qwen3-0.6B, whose recompute and swap tie at the host link's
bandwidth, so the swap arm's measurement spread covers both mechanisms and the
verdict for larger models rests on the derivation and the Qwen3-8B exercise
rather than on a large-model run; a model in swap's regime would show a wider
separation. The host is one build box whose pinned host memory and committed
A100 host-bandwidth row are the two link numbers; another machine's link moves
the break-even's tie, and the fixed per-transfer latency is the box's. The
trace is the clipped Azure conversation trace split into two tenants with one
bursty and one steady pattern; a fleet of many tenants with heterogeneous
objectives and token mixes is beyond the two-tenant arm, and the weights the
virtual token counter charges are the notebook's stated choice.

The priorities' two classes are the simplest case; more classes, deadlines
per request rather than per class, and the interaction of shedding with the
batch class (a class with no objective is not shed by an objective it does not
have, leaving the priority policy to handle it) are exercised only at the
two-class level. The fairness arm's goodput cost is measured on the same
trace and the same two tenants; the isolation-versus-efficiency trade at more
tenants is not swept. The migration paragraph names Llumnix's mechanism and
leaves the measurement to the open exercise and the cluster to 13.6 and 13.8;
no cluster is built here. The backend's shedding responses and backpressure
are described at the policy level, not measured as HTTP behaviors; the shed
fraction is the server's counter. Finally, the live measurements are three
loads per policy and the simulator's five seeds per load carry the bands; a
live point outside the band widened by 15% is flagged rather than explained,
and the aging and weight sweeps belong to the exercises.

### Open Questions <a id="overload-open" name="overload-open"></a>

**Fairness with many tenants and token weights.** Two tenants and two weights
show the isolation the virtual token counter buys; a production fleet has many
tenants with different prompt and output mixes, different objectives and
different token charges. How the counter's prompt and output weights should be
set so that equal weight means equal resource cost across a mix of prefill-heavy
and decode-heavy tenants, how many tenants a single counter can schedule
without dominating the step's CPU time, and whether fairness should be
measured over tokens, requests or good requests are open; the section states
its weights and leaves the calibration to a multi-tenant trace.

**Predicting the wait for shedding and priorities.** Shedding uses the elapsed
wait against the objective, and earliest-deadline-first uses the deadline; both
would be sharper with a prediction of the remaining wait under the current
batch and token budget. A scheduler that forecasts each waiting request's
time to first token from the fitted step model and the queue ahead could shed
before the objective is missed, not after, and could order by predicted
slack rather than by arrival deadline. The forecast's error under chunked
prefill and preemption, and its cost on the critical path, are not measured.

**Which request to pause and what it costs.** The three candidates — most
recent, lowest priority, largest cache — are named and parameterized, not
compared in the notebook's claims. A policy that chooses by the request's
remaining tokens, its class, its cache size and the swap-versus-recompute cost
of each candidate could reduce preemption's total cost; the interaction of
repeated preemption and aging (a batch request preempted and resumed many
times makes little progress) is the hardness the sooner-measured maximum wait
only bounds.

**Swap, offload and the tiers.** The break-even is a two-mechanism comparison
between recompute and moving blocks to pinned host memory; the store tiers of
13.6 — NVMe, remote memory and the network — add more bandwidth points on the
same line and the possibility of a paused request living in a lower tier for a
long time. How a preempted request's tier should be chosen, whether it should
be promoted back before its resume or recomputed from a cheaper tier, and the
queueing of transfers against decode steps are the next section's questions.

**Migration and cluster-level preemption.** Llumnix's migration is named with
13.6's transfer cost and the open exercise builds the two-replica arm; the
cluster scheduler that decides which request to migrate where, keeps the
migrations from thrashing, and trades migration bandwidth against the
replica's goodput is not implemented. The routing and disaggregation sections
give the movement and the pools; the global scheduling policy over them is
open.

### A Checklist for Overload <a id="overload-checklist" name="overload-checklist"></a>

1. **Count goodput, not throughput**: a request meets both limits or it is
   bad; report the goodput, the shed fraction and the maximum wait beside
   every policy row, so a policy cannot look good by refusing all its work.
2. **Shed at the head of the queue, by elapsed time against the objective**:
   a request already past its `slo_ttft` cannot be good; drop it before
   admitting others, count it as shed and failed, and state that shedding is
   the server's scheduling feature, not the client's timeout.
3. **Keep preemption's state contract**: freeing blocks and requeuing with
   the generated tokens appended (recompute) or moving blocks to pinned host
   memory and back (swap) must restore the same logical positions and values;
   test the resumed request's logits against an uninterrupted run under
   `det_mode`.
4. **Tie sampling to `(request, position)`** with a per-request generator so
   preemption changes timing and not outputs; state the tie with the
   preemption claim.
5. **Choose the pause candidate and the mechanism explicitly**: most recent,
   lowest priority or largest cache for the victim; recompute or swap by the
   break-even $\beta^\ast = k\_{\text{KV}} P\_\text{eff}/N$ against the host
   link's measured bandwidth; print the pinned-memory and A100 rows next to
   the break-even and fit the fixed latency from the small-prefix end.
6. **Give each class a deadline and age the batch class**: earliest deadline
   first with preemption of the batch class for the interactive objective, and
   an aging term so the batch class's maximum wait is bounded; measure the
   aging parameter against both the batch class's maximum wait and the
   interactive class's tail time to first token.
7. **Implement the fair queue over tokens with stated weights**: a virtual
   token counter per tenant, serve the smallest counter, charge prompt and
   output tokens at the stated rates; report the per-tenant share beside the
   maximum wait and the goodput, and compare with first come first served on
   the same trace.
8. **Report the share as weighted max-min**: a tenant gets up to its weighted
   share capped by its demand, unused capacity flows to the others; check the
   two-tenant examples (10 and 1 requests per second at capacity 6) against
   the measured shares.
9. **Keep the swap and recompute costs as measured, not assumed**: round-trip
   time against prefix length 64 to 4,096 and against the recompute time on
   the same lengths; separate the latency-dominated and bandwidth-dominated
   regimes and locate the crossing.
10. **Flag live points outside the simulator's seed band widened by 15%**,
    report the five simulator seeds and three live loads, and keep the
    preemption count and swap bytes with the goodput row.

### What the Section Establishes <a id="overload-closing" name="overload-closing"></a>

Past saturation the throughput is capacity while the goodput is zero, because
the wait grows with the run's length; the scheduler, not the hardware, decides
who is served, who is paused and who is refused. A request already past its
time to first token objective cannot be good, so shedding at the head of the
queue frees capacity for the requests that can still meet theirs, and the
goodput curve with shedding stays near capacity where the curve without it is
zero. Preemption pauses a running request when a block or a slot is needed:
recompute frees the blocks and requeues with the generated tokens appended
(cost $2 N n / P\_\text{eff}$), swap moves the blocks to pinned host memory and
back (cost $2 n k\_{\text{KV}} / \beta\_\text{link}$), and swap wins above the
break-even $\beta^\ast = k\_{\text{KV}} P\_\text{eff}/N$ — 21 GB/s for
Qwen3-0.6B, a tie with the host link; near 6 GB/s for Qwen3-30B-A3B and about
1.4 GB/s for Qwen3-8B, so larger models prefer swap. Two classes under
earliest-deadline-first with preemption of the batch class keep the
interactive class inside its objective, and aging bounds the batch class's
maximum wait; the virtual token counter's weighted fair queue isolates a
tenant inside its share where first come first served gives a bursty tenant
most of the capacity (5.45 against 0.55 at capacity 6, against 5 against 1
under the fair queue). The notebook measures the four policies and the two
preemption mechanisms on Qwen3-0.6B with the clipped Azure trace, the swap
break-even on the build box's pinned memory and the committed A100 host row,
and the resumed requests' logits against uninterrupted runs; the paused
request's cache beyond the host is the store and routing problem of 13.6.

### Notation for This Section <a id="overload-notation" name="overload-notation"></a>

| symbol | meaning |
|---|---|
| `slo_ttft`, `slo_tpot` | the pair of objective limits on time to first token and time per output token |
| goodput | requests per second meeting both limits |
| shed fraction | fraction of requests refused at the head of the queue past their objective |
| $n$ | cached tokens of a paused request |
| $k\_{\text{KV}}$ | cache bytes per token (112 KiB for Qwen3-0.6B) |
| $N$, $P\_\text{eff}$ | active parameters; fitted prefill arithmetic rate (80 TFLOP/s for Qwen3-0.6B) |
| $\beta\_\text{link}$, $\beta^\ast$ | host-link bandwidth; break-even $k\_{\text{KV}} P\_\text{eff}/N$ |
| $T\_{\text{swap}}$, $T\_{\text{recompute}}$ | $2 n k\_{\text{KV}} / \beta\_\text{link}$; $2 N n / P\_\text{eff}$ |
| $\lambda\_j$, $w\_j$, $V\_j$ | tenant demand; weight; virtual token counter |
| $\mu$ | server capacity in requests per second |

### Reading the Section's Claims <a id="overload-reading" name="overload-reading"></a>

The section makes four kinds of statements. The **identities and derivations**
— the shedding rule (a request past its elapsed time to first token cannot be
good), the preemption costs $T\_\text{swap} = 2 n k\_{\text{KV}} / \beta\_
\text{link}$ and $T\_\text{recompute} = 2 N n / P\_\text{eff}$ with the
break-even $\beta^\ast = k\_{\text{KV}} P\_\text{eff}/N$ and its values 21
GB/s, 6 GB/s and 1.4 GB/s, the weighted max-min shares (5.45 against 0.55
under first come first served, 5 against 1 under the fair queue at capacity
6), and the aging bound on the batch class — are derivations, and the worked
cases check them on numbers small enough to recompute. The **implementation
checks** — the resumed request's logits equal to an uninterrupted run's under
`det_mode`, the sampling tie to `(request, position)`, the swap's
same-logical-positions invariant via `truncate` and `adopt_prefix`, and the
scheduler's preemption and shed counters — are exact where they can be and
fail loudly. The **model claims** — goodput falling to zero past the knee
without shedding and staying near capacity with it, earliest-deadline-first
keeping the interactive class within its objective at the batch class's
expense with aging bounding the batch class's maximum wait, the fair queue
holding the steady tenant's share near its weight while first come first served
gives the bursty tenant most of the capacity, and recompute and swap tying
within the measurement spread for Qwen3-0.6B — are measured on Qwen3-0.6B with
the clipped Azure trace under the stated protocol, with the direction from
13.1's curve and the derivation, and with the swap timings and host-bandwidth
rows printed beside the break-even. The **directions from the literature** —
the virtual token counter of the fairness paper, Llumnix's migration, the
priority scheduling of Sarathi-Serve, and PagedAttention's preemption by
recompute or swap — are stated where the section's measurement agrees; the
magnitudes are the notebook's and the host's.

### Summary <a id="summary-5" name="summary-5"></a>

- Past saturation throughput is capacity while goodput falls to zero as the
  wait grows with the run's length; the policy, not the hardware, sets goodput
  and fairness from there.
- A request whose elapsed wait already exceeds its `slo_ttft` cannot be good;
  shedding it at the head of the queue frees capacity for the requests that
  can still meet their objectives, and with shedding goodput stays near
  capacity; shedding is a scheduling feature, not a client timeout, and
  backpressure is its admission-boundary form.
- Preemption pauses a running request when a block or slot is needed:
  recompute frees blocks and requeues with generated tokens appended (cost
  $2 N n / P\_\text{eff}$), swap moves blocks to pinned host memory and back
  (cost $2 n k\_{\text{KV}} / \beta\_\text{link}$); swap wins when
  $\beta\_\text{link} \gt k\_{\text{KV}} P\_\text{eff}/N$ — 21 GB/s for
  Qwen3-0.6B (a tie with the host link), near 6 GB/s for Qwen3-30B-A3B, about
  1.4 GB/s for Qwen3-8B (swap wins).
- Two classes under earliest-deadline-first with preemption of the batch class
  keep the interactive class within its objective at the batch class's
  expense; aging bounds the batch class's maximum wait; sampling tied to
  `(request, position)` keeps resumed outputs equal to uninterrupted runs.
- The virtual token counter's weighted fair queue isolates tenants inside
  their weighted shares, charging prompt and output tokens at stated rates:
  with capacity 6 requests per second and demands 10 and 1, first come first
  served gives 5.45 and 0.55, the fair queue gives 5 and 1 (the steady tenant
  in full); with weights 3:1 the realized shares stay 5 and 1 while the
  guarantee changes if the steady demand grows.
- Migration of a running request's cache to a less loaded replica (Llumnix)
  is the cluster-level form of preemption with the same transfer cost; the
  store, router and disaggregated pools are 13.6 and 13.8.
- The notebook compares first come first served, shedding, earliest-deadline-
  first with two classes and the virtual token counter on Qwen3-0.6B with the
  clipped Azure trace split into bursty and steady tenants over 0.8 to 1.6
  times saturation, five simulator seeds and three live loads, with the swap
  cell over prefix lengths 64 to 4,096.

### Exercises <a id="exercises-5" name="exercises-5"></a>

1. **(check) A 40-request queue.** With `slo_ttft = 1` s and a queue of 40
   requests waiting 1.5 s each, what does shedding remove and what does the
   next arrival see? Compare the goodput with and without shedding.
1. **(derive) The break-even for Qwen3-8B.** Derive the break-even link
   bandwidth for swap against recompute,
   $\beta^\ast = k\_{\text{KV}} P\_\text{eff}/N$, and evaluate it for
   Qwen3-8B (36 layers, eight key–value heads of width 128, BF16, $N \approx
   8.2 \times 10^9$, $P\_\text{eff} \approx 80$ TFLOP/s); say whether a PCIe
   host link wins.
1. **(derive) The fair queue's shares.** Derive the fair-queue shares of two
   tenants with weights 1 and 1 and demands 10 and 1 requests per second at
   capacity 6, and with weights 3 and 1; compare with first come first served.
1. **(measure) The aging parameter.** Measure the aging parameter against the
   batch class's maximum wait and the interactive class's tail time to first
   token at a fixed overload, and find the value where both are bounded.
1. **(measure) The swap cell's two regimes.** Measure the swap cell at prefix
   lengths where latency dominates (small $n$) and where bandwidth does (large
   $n$), fitting the fixed latency and the bandwidth and locating the crossing.
1. **(open) Migrate a running request.** Migrate a running request between two
   engine replicas on one GPU (the Llumnix idea) with 13.6's transfer and report
   the goodput gain under a bursty tenant.
1. **(check) Preemption's output contract.** Explain why preemption by
   recompute changes timing and not outputs only when sampling randomness is
   tied to `(request, position)`, and what test under `det_mode` checks
   it.
1. **(check) One long request's round trip.** For Qwen3-0.6B at a 25 GB/s
   host link, compute the swap round trip and the recompute time for a
   4,096-token cached request ($k\_{\text{KV}} = 114{,}688$ bytes,
   $N \approx 0.44 \times 10^9$, $P\_\text{eff} = 80$ TFLOP/s) and say which
   wins and by how much.

## KV-Cache Offload, Stores and Prefix-Aware Routing <a id="sec_lm_kv_stores" name="sec_lm_kv_stores"></a>

The reader has 13.4's prefix cache, whose hit rate falls as the GPU pool fills,
and 13.5's swap, which moves blocks to host memory and back. The opening cell
prints, for the Mooncake agent excerpt, the hit rate with a 2 GiB GPU pool,
with 8 GiB, and with a 2 GiB pool backed by 8 GiB of host memory, beside the
measured reload time and the recompute time of a 1,024-token prefix. The first
two numbers are the capacity pressure of
[Prefix Caching and Shared-Prefix Workloads](#sec_lm_prefix_caching)
read at two pool sizes; the third adds a tier the GPU does not hold. When does
reloading beat recomputing, and how far can a cache be from the GPU? The
answer is a tier ladder whose comparison is reload against recompute at each
rung, with a transfer that can hide behind prefill when the link is fast
enough. What happens when there are four replicas and a prefix is on only one
of them? That is the routing and global-store half of the section, where the
cache stops being one GPU's table and becomes a store across replicas.

### Tiers of a Cache <a id="kvstore-tiers" name="kvstore-tiers"></a>

A cache block can live in any of the tiers the hardware chapter's
[Memory and Storage Tiers](06_chapter_lm-05-hardware.md#subsec_lm_hw_tier_ladder)
measures, and each tier differs in bandwidth, latency and capacity. **GPU
HBM** is the pool paging already manages: the fastest and smallest tier, the
one the decode step reads directly. **Pinned host memory** is the CPU's RAM
locked so the GPU's copy engines and the NIC's DMA can read it without a
pageable-memory bounce; its bandwidth is the host link's — tens of GB/s on a
PCIe host, a hundred or more on a tightly coupled node — and its capacity is
the host's hundreds of gigabytes. **Local NVMe** is the machine's SSD: several
GB/s of bandwidth, latency in the hundreds of microseconds, capacity in the
terabytes. A **remote store over the network** is another machine's memory or
disk reached through the NIC and the fabric: bandwidth of a 10 to 800 Gb/s
link, one to many milliseconds of round-trip latency, and capacity set by the
store rather than by the GPU host. The hardware chapter measures the ladder;
the section restates the bandwidth rows and uses them as the link parameters
of every comparison.

| tier | bytes per token | bandwidth | latency | capacity |
|---|---|---|---|---|
| GPU HBM | $k\_{\text{KV}}$ (112 KiB for Qwen3-0.6B) | ~1 TB/s | microseconds | tens of GB |
| pinned host memory | $k\_{\text{KV}}$ | host link, tens of GB/s | tens of µs | hundreds of GB |
| local NVMe | $k\_{\text{KV}}$ | a few GB/s | ~0.1 ms | TB |
| remote store (network) | $k\_{\text{KV}}$ | 10–800 Gb/s (1.25–100 GB/s) | 0.1–several ms | store's |

The question that decides whether a tier is worth reaching is **reload against
recompute**: moving a prefix's cache from the tier to the GPU costs its bytes
over the tier's link plus the fixed latency of the transfer, while recomputing
the prefix costs its tokens' prefill arithmetic. If reloading is cheaper the
tier is a cache; if it is not, the prefix is cheaper to forget and recompute.
The comparison is with the **recompute** cost and never with the HBM
bandwidth: a reload's bandwidth (tens of GB/s) is always slower than the GPU
pool's own 1 TB/s, so comparing reload with reading from HBM would reject
every offload; the question is what the alternative — recomputing the tokens
— costs. [Reload against Recompute](#kvstore-reload) derives the threshold,
and the one subtlety the tiers add is **overlap**: a reload of a long prefix
can be pipelined layer by layer behind the prefill of the request that needs
it, so that the transfer of layer $l$'s cache runs while layer $l + 1$'s
prefill computes. The transfer is hidden behind the prefill when the per-layer
transfer time is below the per-layer prefill time, which is the same
bandwidth threshold as the reload comparison; a transfer that is exposed
when the link is slow is hidden when the link is fast, and the hardware
chapter's condition under which a transfer hides behind compute is the
general form of that overlap.

Numbers on one prefix show the ladder's range. A 1,024-token prefix of
Qwen3-0.6B is $1{,}024 \times 114{,}688 = 117.4$ MB. At a 25 GB/s pinned host
link the reload is $117.4/25 = 4.7$ ms plus $\alpha$; from a 5 GB/s NVMe it is
23.5 ms; over a 10 Gb/s network (1.25 GB/s) it is 94 ms; over a 25 Gb/s network
(3.125 GB/s) it is 37.6 ms; over a 100 Gb/s network (12.5 GB/s) it is 9.4 ms.
Recomputing the same 1,024 tokens at $P_{\text{eff}} = 80$ TFLOP/s is
$2 \times 0.44 \times 10^9 \times 1{,}024 / 80 \times 10^{12} = 11.3$ ms.
So a PCIe host tier wins clearly, a 10 Gb/s network loses, a 25 Gb/s network
loses for the small model, and a 100 Gb/s network is just below recompute —
which is the whole point of computing $\beta^\ast$ per model and per tier
rather than assuming that any offload is faster than recomputation.

### A Two-Tier Prefix Cache <a id="kvstore-twotier" name="kvstore-twotier"></a>

A **two-tier prefix cache** keeps the GPU pool and a pinned host tier under
one radix tree. The tree of 13.4 is unchanged — the same page-aligned nodes,
the same match, lock, insert and evict rules, the same reference counts — and
each node's blocks are marked with the tier they live in. A **GPU hit** matches
a node whose blocks are in HBM; the request reads them directly, the same hit
13.4 measured. A **host hit** matches a node whose blocks have been demoted to
pinned memory: the request needs those blocks in HBM, so the cache promotes
them — allocates GPU blocks, copies the blocks from the host tier into them
over the host link, installs the table through `adopt_prefix` at the same
logical positions — and then reads them as a GPU hit. A **demotion** happens
when the GPU pool is full and the eviction rule chooses a leaf whose host tier
has room: instead of freeing the block to the allocator, the cache copies it
to the host tier and frees the GPU block, so the tree node survives with its
location moved down. **Eviction** from the last tier frees the block for good.
`d2l.TieredKV` is the store built on `d2l.PagedKV` and `d2l.RadixCache`, with
the host tier allocated as pinned memory; the block's data is the same
$k\_{\text{KV}}$ bytes per token in every tier, which is the point of the
tier ladder — the tier moves the bytes, it does not change them.

Promotion and demotion policies are the new choices the second tier adds.
**Promotion on hit** is the default: a host hit promotes the blocks into the
GPU pool so the next request that matches them is a GPU hit. A **promotion on
second hit** policy promotes only on a node's second hit, leaving a one-off
hit to be read from the host tier (or recomputed) without spending GPU pool on
a prefix that is not reused; the trade is a lower hit rate on the first reuse
against less GPU pool churn and less host traffic. Promotion copies bytes
over the host link and therefore counts as host traffic in the metrics; the
notebook's exercise measures the first-hit against second-hit policy's hit
rate and host traffic. **Demotion on eviction** is the mirror: a GPU block
that would be evicted moves to the host tier if it has room and is freed
otherwise; the host tier's own eviction is least-recently-used among unlocked
leaves, the same rule as the GPU tree's. The host tier's capacity is a second
pool size: a 2 GiB GPU pool with an 8 GiB host tier is a cache of two pools
whose blocks move between them, and the tier structure means the effective
capacity is bounded by the sum, not by the GPU pool alone.

The two-tier hit rate follows from Che's approximation on the capacities.
Let $H(C)$ be the Che hit probability of 13.4 at a capacity of $C$ items —
the solution of the characteristic-time equation at that capacity — and let
the GPU tier hold $C\_{\text{gpu}}$ items and the host tier
$C\_{\text{host}}$. The GPU hit probability is $H(C\_{\text{gpu}})$; the
combined cache holds up to $C\_{\text{gpu}} + C\_{\text{host}}$ items, so the
host tier's incremental hit probability is

$$h\_{\text{host}} = H(C\_{\text{gpu}} + C\_{\text{host}}) - H(C\_{\text{gpu}}),$$

and the miss probability is $1 - H(C\_{\text{gpu}} + C\_{\text{host}})$. This is
the **two-tier hit rate as a mixture**: a request's prefix is found in the
GPU tier with probability $h\_{\text{gpu}}$, in the host tier with probability
$h\_{\text{host}}$, and missed with probability $1 - h\_{\text{gpu}} -
h\_{\text{host}}$. The expected time to first token is the mixture of the
three cases: a GPU hit pays the prefill of the unmatched suffix, a host hit
pays the reload $\alpha + n k\_{\text{KV}} / \beta\_{\text{link}}$ plus the
suffix prefill, and a miss pays the full prefill. `d2l.two_tier_hit_rate`
computes the three probabilities from $H$ and the capacities, and the notebook
overlays the predicted hit rate on the measured capacity sweep. The mixture is
a model, not an identity: the GPU and host tiers share one radix tree and a
promotion changes which tier a later request sees, so the measured hit rate is
compared with the prediction by its curve rather than by an exact equality;
the exact equality remains the oracle at unbounded capacity.

A block fetched from the host tier must be adopted at the same logical
positions with the same values, the invariant of 13.3's allocator, and the
notebook's test checks that a request promoted from the host tier produces
logits equal to an uninterrupted run under 12.3's `det_mode` contract; the same
`adopt_prefix` call that 13.4 used for a shared prefix and 13.8 uses for a
disaggregated hand-off is the operation. Pinned memory is required for the
host tier: a pageable host buffer's copy is slower and can block the copy
engine while the OS faults pages, so the notebook allocates the host tier with
pinned memory, shows the pageable copy once as the slow row of the tier
timings, and never uses it in a hit-rate arm.

The tier's ownership stays with the same reference bookkeeping of 13.3 and
13.4. A node's block has one location — a GPU block id or a host buffer
offset — and the tree's reference and every running sequence's reference
count against it exactly as before; promoting a node replaces the host
location with a fresh GPU block id and frees the host slot, demoting replaces
the GPU block id with a host buffer offset and returns the GPU block to the
free list, and neither operation changes the node's page hash or its position
in the tree. A running sequence whose blocks are promoted keeps its own
references; a sequence cannot be demoted while it is running, because its
path is locked. The invariant tests extend the allocator's I1 to I5 with a
tier check — every node's location exists and is referenced, the GPU blocks
and host slots in use equal the nodes' locations plus running references, and
freeing all trees and sequences returns every GPU block and host slot — and a
promoted request's logits equal an uninterrupted run's under the deterministic
contract. Host traffic — bytes copied up on promotion and down on demotion —
is counted beside the hit rate, because a policy that promotes and demotes the
same node repeatedly spends the link without changing the hit rate.

### Reload against Recompute <a id="kvstore-reload" name="kvstore-reload"></a>

Reloading a prefix of $n$ tokens from a tier at link bandwidth
$\beta\_{\text{link}}$ costs the transfer time plus the fixed latency
$\alpha$ of the copy and its synchronization:

$$T\_{\text{reload}} = \alpha + \frac{n k\_{\text{KV}}}{\beta\_{\text{link}}}.$$

Recomputing the same $n$ tokens costs their prefill arithmetic, $2 N n
/ P\_{\text{eff}}$ at the fitted rate of 13.2's step model (the prefill of one
token is $2 N / P\_{\text{eff}}$ seconds, and the attention's $O(n^2)$ term is
left out to first order or carried in the fitted rate):

$$T\_{\text{recompute}} = \frac{2 N n}{P\_{\text{eff}}}.$$

The $n$ cancels in the bandwidth comparison. Setting $T\_{\text{reload}} \lt
T\_{\text{recompute}}$ and dropping the fixed latency for the first-order
threshold,

$$\frac{n k\_{\text{KV}}}{\beta\_{\text{link}}} \lt \frac{2 N n}{P\_{\text{eff}}}
\quad\Longleftrightarrow\quad
\beta\_{\text{link}} \gt \beta^\ast = \frac{k\_{\text{KV}} P\_{\text{eff}}}{2 N}.$$

The factor 2 in the denominator is the two operations per parameter per
prefill token against the cache's $k\_{\text{KV}}$ bytes per token; it is
half of the swap break-even of
[Scheduling under Overload](#overload-derivation),
where a swap moves the cache out **and** back while a reload moves it once.
For Qwen3-0.6B, $k\_{\text{KV}} = 114{,}688$ bytes, $N \approx 0.44 \times
10^9$ and $P\_{\text{eff}} \approx 80$ TFLOP/s give
$\beta^\ast = 114{,}688 \times 80 \times 10^{12} / (2 \times 0.44 \times
10^9) = 10.4 \times 10^9$ bytes/s, about 10 GB/s: a PCIe host link (25–50
GB/s) is above the threshold and wins, while a 10 Gb/s network (1.25 GB/s) is
below it and loses. For Qwen3-30B-A3B the same formula with its cache bytes
and active parameters lands near 3 GB/s: a 25 Gb/s network at 3.125 GB/s is
right at the threshold, and a 100 Gb/s network wins clearly. The ordering is
the ratio $k\_{\text{KV}} P\_{\text{eff}} / (2N)$: models with many parameters
per cache byte recompute cheaply and prefer the link, models with big caches
per parameter prefer to move bytes.

The fixed latency $\alpha$ matters at small $n$ and produces the **crossing
in $n$** the notebook measures. The two cost lines are

$$T\_{\text{reload}}(n) = \alpha + \frac{n k\_{\text{KV}}}{\beta\_{\text{link}}},
\qquad
T\_{\text{recompute}}(n) = \alpha' + \frac{2 N n}{P\_{\text{eff}}},$$

with $\alpha'$ the launch and scheduling of a recomputed prefill; they cross
at $n^\ast = (\alpha' - \alpha) / (k\_{\text{KV}}/\beta\_{\text{link}} -
2N/P\_{\text{eff}})$ when the denominator's sign makes the crossing positive
(that is, when the link is faster than the threshold), and below $n^\ast$ the
fixed latency makes recompute cheaper even on a fast link. The calibration
cell measures reload time from pinned host memory and from an NVMe file (with
the page cache dropped before the run) for prefix lengths 64 to 4,096 and
compares it with recompute on the same lengths; the measured crossing where
reload begins to win is the visible form of $\alpha$. `d2l.kv_transfer_time`
computes the transfer time with the optional per-layer split: with `layers=L`
and `pipelined=True`, the transfer of layer $l$'s slice overlaps the prefill
of layer $l+1$, so the exposed time is about $\alpha + T\_x/L$ plus the
exposed part of a slower link, and the same threshold says when the transfer
hides completely behind the prefill.

Written with $L$ layers, the per-layer slice of a $n$-token prefix is
$n k_{\text{KV}}/L$ bytes and the transfer time of one layer is
$T_x/L = n k_{\text{KV}}/(L \beta_{\text{link}})$; the per-layer prefill of
the same tokens is about $2 N n /(L P_{\text{eff}})$ — the weight arithmetic
divided over the layers. The transfer of layer $l$ hides behind the prefill
of layer $l + 1$ when the per-layer transfer is no longer than the per-layer
prefill, which cancels the $L$ and the $n$ to give the same threshold
$\beta_{\text{link}} \ge k_{\text{KV}} P_{\text{eff}} / (2N)$. With a
slower link the exposed time is about $\tau_x + \max(0, T_x -
T_{\text{pre}})$ with $\tau_x = T_x/L$: the first layer's transfer is exposed
at the start, the rest overlaps until the prefill finishes, and the excess
transfers after it. A fast link makes only the first layer's latency visible;
a medium link hides the transfer behind the prefill; a slow link exposes the
difference, which is the calculation
[Prefill and Decode Disaggregation](#sec_lm_disaggregation)
reuses for its pool-to-pool hand-off. [Prefill and Decode Disaggregation](#sec_lm_disaggregation)
imports the same function for its pool-to-pool hand-off.

### Compressing the Cache for Transfer <a id="kvstore-compress" name="kvstore-compress"></a>

Two one-difference relatives change the bytes or the reuse while keeping the
tier structure. **CacheGen** compresses the cache before transferring it:
instead of moving the BF16 key and value tensors as they sit, it **delta-codes**
them — stores differences along a sequence of tokens in a layer so that
neighbouring keys and values, which change smoothly, become small integers —
and quantizes the deltas at a chosen bit rate, streaming the compressed cache
layer by layer so the receiver can start prefill while later layers arrive.
The **quality-aware bit rate** is the knob: fewer bits per value shorten the
transfer (raising the effective bandwidth by the compression factor) at a cost
in the attention's accuracy, and the bit rate is chosen per model or per layer
to stay within a quality band. CacheGen is not implemented in this book; it is
the relative that answers the case where the link is below the reload
threshold — compression multiplies $\beta\_{\text{link}}$ by the compression
ratio, at a measured quality cost the exercise's small delta code previews on
12.7's tasks. **CacheBlend** keeps the no-compression, exact-storage cache but
changes what can be reused: it retrieves **non-prefix** chunks from other
requests' caches — a RAG passage that sits in the middle of a prompt, not at
position zero — and **partially recomputes** a fraction of the tokens or layers
around the spliced chunks so that the cross-attention between chunks is
restored; it is an approximate reuse with an accuracy measurement, not the
exact prefix reuse of 13.4, and it is named as the one-difference relative
because it shares the store and transfer machinery while giving up the exact
key and position condition of
[When Two Requests May Share](#prefix-when).
Both relatives are described in one paragraph each and not built.

The two relatives answer different failures. CacheGen answers a link below the
reload threshold or a host tier whose bandwidth is not enough: compression
multiplies the effective link bandwidth by the number of bytes saved per byte
sent, so a link at half the threshold can win if the cache compresses by two,
at the price of the quality band the bit rate was chosen for. Its quality is
measured on the model's own tasks, not inferred from a reconstruction error,
because a small per-element error can compound through attention over a long
prefix. CacheBlend answers a workload whose reuse is high but not prefix —
retrieved passages placed mid-prompt, where 13.4's key and absolute-position
conditions reject the match — by accepting an approximate reuse and paying
partial recomputation to restore the cross-attention among the spliced
chunks. Its two knobs are the fraction of tokens recomputed and the fraction
of layers recomputed, and its quality is measured on the RAG task rather than
on the cache's reconstruction. Neither changes the reload-versus-recompute
comparison's structure: CacheGen scales $\beta_{\text{link}}$, and CacheBlend
changes what counts as a hit and adds a smaller recompute to it.

### Replicas and Prefix-Aware Routing <a id="kvstore-routing" name="kvstore-routing"></a>

A fleet of $R$ replicas, each with its own GPU pool and its own radix tree of
cached prefixes, faces the routing question: a request arrives at the front
end, and the router chooses the replica that will serve it. The simplest
router is **round-robin** or random: each request goes to the next replica
without regard to its prefix, so each replica sees a **thinned** stream — the
$R$-th of the arrivals whose hash sends them there, with each prefix's request
rate $\lambda\_i$ reduced to $\lambda\_i / R$. Under Che's approximation the
thinned stream at a replica of capacity $C/R$ has a lower hit rate than the
single cache of capacity $C$: the characteristic-time equation
$\sum\_i (1 - e^{-\lambda\_i T/R}) = C/R$ has a smaller solution than at
capacity $C$, and the hit probability $1 - e^{-\lambda\_i T/R}$ falls with it.
The loss is the **thinning** cost of splitting the cache across replicas even
when the total cache bytes are unchanged. **Prefix-aware routing** restores
most of the single-cache hit rate by sending a request to a replica that holds
its prefix: **prefix-hash** routing hashes the request's first page (or its
system prompt's pages) and maps the hash to a replica, so the same prefix
always goes to the same replica; a **global index** router queries a table of
which replica holds which block hashes and picks the replica with the longest
matching cached prefix. The price is load imbalance: a popular prefix's
requests all go to one replica, which becomes the hot spot, and the router's
**load cap** — if the preferred replica's load exceeds a cap, route to the
least-loaded replica instead — trades some hits for balance.

The production routers mix locality and load in the same way. SGLang's
`sgl-router` **cache-aware** policy prefers the engine holding the longest
cached prefix, with a load threshold to fall back to the least loaded;
NVIDIA Dynamo's KV-aware router scores a candidate replica's cache-aware
prefill cost against its decode load; **Preble** is the research form of
prefix-aware scheduling across replicas, matching requests to replicas by
their cached prefixes and the replicas' expected queueing. The notebook's
`d2l.ReplicaRouter(policy)` implements four policies — `round_robin`,
`least_loaded`, `prefix_hash` and `cache_aware` — and `d2l.ReplicaSim` runs
them over the committed hash lists, with each replica a `RadixCache` whose
load counter is driven by 13.2's step model. The metrics are the hit rate and
a load-imbalance measure (the spread of the replicas' loads, or the busiest
replica's load over the mean); the notebook's claim is that prefix-aware
routing recovers most of the single-cache hit rate at a measured imbalance,
and the load cap is the knob the exercise sweeps.

The imbalance the routers trade against hits is a measured statistic of the
replicas' loads. Write $L_r$ for replica $r$'s load — queue depth, active
requests or offered tokens in the simulator — and the imbalance as the busiest
replica's load over the mean, $\max_r L_r / \bar L$, or the spread
$(\max_r L_r - \min_r L_r)/\bar L$; a balanced routing has the ratio near
one, while prefix-hash sends every request of a popular prefix to one replica
and the ratio grows with the prefix's share. The cache-aware router's score
for a candidate replica can be written as a cache-aware prefill cost plus a
load penalty, $s_r = (1 - h_r)\\, t_p(n) + \gamma L_r$, where $h_r$ is the
matched fraction at replica $r$, $t_p(n)$ the prompt's prefill time and
$\gamma$ a weight converting load into seconds — Dynamo's KV-aware router and
SGLang's cache-aware policy are production forms of that score. A **load cap**
is the simpler rule: if the preferred replica's load exceeds $\kappa$ times
the mean, route to the least-loaded replica instead; $\kappa$ near one gives
least-loaded routing, a large $\kappa$ gives cache-aware routing, and the
sweep of $\kappa$ against hit rate and tail latency on the committed lists is
the exercise. The router's own cost — a hash or an index lookup per request —
is small beside the prefill saved, and the index's staleness when caches
evict between the lookup and the arrival is why the router's matched length
is a hint the engine then re-checks against its own tree.

The two-replica live check is the smallest cluster: two vLLM instances of
Qwen3-0.6B capped at 6 GiB each on one 16 GiB GPU, behind the notebook's
`d2l.ReplicaRouter`, round-robin against cache-aware, with the hit counters
read from the engines' metrics at one load. Two replicas on one GPU cannot
show a bandwidth-limited fleet, but they show the direction: the cache-aware
router's hit count is higher than round-robin's on the same trace, and the
engines' memory caps make the eviction real. The production routers named
above are read, not installed on the T1 path; the section's live check uses
the book's own router.

### A Global Store <a id="kvstore-global" name="kvstore-global"></a>

A **global store** decouples placement from routing. Instead of each replica
holding its own cache and the router choosing a replica to match the prefix,
the prefix blocks live in a shared store — **Mooncake Store** or **LMCache**
in the production systems — and any replica can fetch a prefix over the
network when it serves a request that hits. The router is then free to balance
load and the store serves locality at the transfer cost of the first
paragraph: a global hit is a network reload, $\alpha + n k\_{\\text{KV}} /
\beta\_{\\text{network}}$, which is cheaper than recompute above the threshold
$\beta^\ast$ and expensive below it. The pooled store is the fifth arm of the
notebook's replica cell: its hit rate is the single-cache oracle at the total
capacity, with no thinning and no load imbalance to pay, but its hits pay the
network transfer; the cell simulates it with the hardware chapter's network
rows, and LMCache and Mooncake Store are read through rather than installed on
the T1 path. The store must keep the prefix key and position conditions of
13.4 exact — the store's blocks are adopted at the same logical positions —
and its consistency and replication are the store's design, not the radix
tree's. Mooncake's cache-centric architecture is the production exemplar: a
global cache pool with cache-aware scheduling, where the scheduler knows which
blocks are where and the transfer engine moves them; LMCache is the
engine-agnostic store with a multi-tier cache; SGLang's HiCache is the
two-tier form inside one engine.

The global store's mechanics are a block-level index and a transfer engine.
Mooncake Store keeps the blocks in a pool reachable by every scheduler and
records which blocks exist where; a scheduler that needs a prefix queries the
index, finds the store holding the matching block hashes, and asks the
transfer engine to move them over the network into the serving engine's pool
— the same `adopt_prefix` at the same logical positions as a host-tier
promotion, with the network link's $\beta_{\text{network}}$ in place of the
host link's $\beta_{\text{link}}$. LMCache sits between an engine's cache
manager and the tiers; SGLang's HiCache is the two-tier form inside one
engine; Mooncake's cache-centric scheduling is the production exemplar of the
store-plus-scheduler design. The price is the network hop on every pooled
hit: at a 25 Gb/s network the 1,024-token prefix reload is 37.6 ms against
11.3 ms of recompute for Qwen3-0.6B, so a pooled store for the small model is
worth it only on a faster network or for longer prefixes whose recompute cost
grows with $n$ while the transfer's fixed latency is amortized. The pooled
arm's hit rate is the single-cache oracle at total capacity; its time to first
token pays the simulated network rows, and its consistency is simple because
blocks are immutable — a cached prefix block is never written after it is
inserted, so any replica can read it safely without a coherence protocol.

### What the Notebook Measures <a id="kvstore-notebook" name="kvstore-notebook"></a>

The notebook asks how much hit rate a host tier adds at fixed GPU bytes, and
whether a router that knows the prefixes recovers what splitting the cache
across replicas loses. The model is Qwen3-0.6B on `PagedKV`; the store is
`d2l.TieredKV`, a host tier of pinned blocks under 13.4's radix tree; the
workloads are the Mooncake conversation and tool-and-agent excerpts with
their windows, seeds and downscaling statements. The opening cell prints, for
the agent excerpt, the hit rate with a 2 GiB GPU pool, 8 GiB, and 2 GiB plus
8 GiB of host memory, beside the measured reload and recompute times of a
1,024-token prefix. The calibration cell measures the reload time from pinned
host memory and from an NVMe file (with the page cache dropped first) for
prefix lengths 64 to 4,096, against recompute on the same lengths, and prints
the predicted break-even from 13.2's fitted $P\_{\text{eff}}$ and the hardware
chapter's measured link rows beside the measured crossing.

The capacity sweep runs the GPU pool from 0.5 to 8 GiB with and without an
8 GiB host tier and records the hit rate by tier (GPU, host, miss), the
prefill tokens saved, and the tail time to first token at three loads; the
two-tier Che prediction of [The Two-Tier Hit Rate as a Mixture](#kvstore-derivation)
is overlaid, and the promotion-on-first-hit against promotion-on-second-hit
arm is an exercise. The sweep is where the opening cell's three numbers come
from and where the host tier's contribution is read separately from the GPU
tier's: the GPU hit rate rises with GPU capacity, and the host tier's
incremental hit rate is the gap between the combined curve and the GPU-only
curve at the same GPU bytes.

The replica cell runs on the committed hash lists: $R$ in $\lbrace 1, 2, 4,
8 \rbrace$ replicas of equal total capacity with round-robin, least-loaded,
prefix-hash and cache-aware routing in `d2l.ReplicaSim`, each replica a
`RadixCache` with a load counter driven by 13.2's step model; the hit rate
and the load imbalance are plotted per policy, and the pooled store is the
fifth arm. The live two-replica check runs two vLLM instances of Qwen3-0.6B
capped at 6 GiB each on one GPU behind `d2l.ReplicaRouter`, round-robin
against cache-aware, with the hit counters read from the engines' metrics at
one load. The claims that survive the noise are three: a host tier raises the
hit rate at fixed GPU bytes by about the two-tier prediction and lowers the
tail time to first token where host hits replace misses (measured); reloading
beats recomputing above the derived link bandwidth and the measured crossing
in $n$ reflects the link's latency (measured); and splitting the cache across
$R$ replicas under random routing lowers the hit rate as the thinning
predicts, prefix-aware routing recovers most of it at a measured imbalance,
and the pooled store recovers it without the imbalance at the transfer cost
— simulated on the committed lists, with the live two-replica check agreeing
in direction. The reused pieces are `d2l.PagedKV` and `d2l.BlockAllocator` of
13.3, `d2l.RadixCache`, `d2l.che_hit_rate` and `d2l.oracle_hit_rate` of 13.4,
`d2l.swap_blocks` of 13.5, `d2l.ServeStepModel` of 13.2, `d2l.OpenAIServer` and
`d2l.replay` of 13.1, and the hardware chapter's `alpha_beta.json` link rows
and `tiers.json`.

<!-- Figure slot: fig_lm_kvstore_tiers: GPU, host, NVMe and a remote store with their bandwidths, and one request's prefix found in the second tier. -->
<!-- Figure slot: fig_lm_kvstore_routing: four replicas with different cached prefixes, a request routed to the one that holds its prefix against the least loaded. -->
<!-- Figure slot: fig_lm_kvstore_curves: hit rate and tail time to first token against GPU capacity with and without the host tier, and hit rate against load imbalance by routing policy. -->

### The Two-Tier Hit Rate as a Mixture <a id="kvstore-derivation" name="kvstore-derivation"></a>

The two-tier prediction applies Che's approximation of 13.4 at two capacities.
For a single cache of capacity $C$ items, Che's characteristic time solves

$$\sum\_i \left(1 - e^{-\lambda\_i T}\right) = C,$$

and writing $A = \lambda T / H\_K$ for a Zipf set with $H\_K = \sum\_{i=1}^{K}
1/i$ gives $\sum\_{i=1}^{K}(1 - e^{-A/i}) = C$ for the scalar $A(C)$, with the
request-weighted hit probability $H(C) = \sum\_i p\_i (1 - e^{-A(C)/i})$. A
two-tier cache with GPU capacity $C\_{\text{gpu}}$ and host capacity
$C\_{\text{host}}$ has a combined capacity $C\_{\text{gpu}} + C\_{\text{host}}$;
the GPU tier's hit probability is $h\_{\text{gpu}} = H(C\_{\text{gpu}})$, the
incremental host hit probability is

$$h\_{\text{host}} = H(C\_{\text{gpu}} + C\_{\text{host}}) - H(C\_{\text{gpu}}),$$

and the miss probability is $h\_{\text{miss}} = 1 - H(C\_{\text{gpu}} +
C\_{\text{host}})$. The three sum to one. Given a hit of length $\ell$ and a
prompt of length $n$, the first-order time to first token is the mixture over
the three outcomes:

$$\mathbb{E}[T\_{\text{TTFT}}] = h\_{\text{gpu}}\\, t\_p(n - \ell) +
h\_{\text{host}}\\left(\alpha + \frac{\ell k\_{\text{KV}}}{\beta\_{\text{link}}}
+ t\_p(n - \ell)\right) + h\_{\text{miss}}\\, t\_p(n),$$

where $t\_p$ is the ragged prefill time and $\alpha$ the transfer latency;
the host hit pays the reload of its matched length on top of the suffix
prefill, and the GPU hit pays only the suffix prefill. Rearranged, the host
tier's saving over a miss is $h\_{\text{host}}\\,(t\_p(n) - \alpha - \ell
k\_{\text{KV}}/\beta\_{\text{link}} - t\_p(n - \ell))$, positive exactly when
the reload is cheaper than recomputing the matched length — the reload
threshold of [Reload against Recompute](#kvstore-reload) applied per hit. The
mixture is a model of Che's two capacities; it assumes the host tier is a
single LRU cache of the combined capacity, while demotion and promotion make
the real tiers' contents correlated, so the notebook compares its curve with
the measured one by the capacity sweep, not by exact equality. The smallest
case is the exercise's Zipf(1) set of 64 prompts with 8 GPU and 32 host slots:
$H(8) = 0.404$, $H(40) = 0.861$, so $h\_{\text{host}} = 0.456$ and
$h\_{\text{miss}} = 0.140$; the host tier's 32 slots add about as much hit
probability again as the GPU's 8, and the mixture's expected time to first
token is dominated by the 14% miss unless the host reload is near the suffix
prefill.

### The Thinning Argument for R Replicas <a id="kvstore-thinning" name="kvstore-thinning"></a>

Splitting one cache of total capacity $C$ across $R$ replicas of capacity
$C/R$ each, with requests routed uniformly at random, thins each replica's
arrival stream. Let prefix $i$'s total request rate be $\lambda\_i$; under
random routing each replica receives it at rate $\lambda\_i / R$, an
independent Poisson stream. Che's equation on one replica, at its capacity
$C/R$, is

$$\sum\_i \left(1 - e^{-(\lambda\_i/R) T\_R}\right) = \frac{C}{R}.$$

With $\lambda\_i = \lambda / (i H\_K)$ and $A\_R = \lambda T\_R / (R H\_K)$,
this is $\sum\_{i=1}^{K}(1 - e^{-A\_R/i}) = C/R$, the single-cache equation
evaluated at capacity $C/R$: $A\_R = A(C/R) \lt A(C)$. The replica's hit
probability is $H(C/R) = \sum\_i p\_i (1 - e^{-A\_R/i})$, strictly below the
single cache's $H(C)$ and decreasing in $R$. The loss is the price of
splitting the same total bytes into $R$ independent caches without knowing
where a prefix is: each replica sees only a fraction of the prefix's requests
and holds a fraction of the capacity, and its hit probability is the
single-cache hit probability at one-$R$-th the capacity. For the Zipf(1) set
of 64 prompts with total capacity 8 items: one replica gives $H(8) = 0.404$;
four replicas of capacity 2 each give $H(2) = 0.133$; eight replicas of
capacity 1 give $H(1) = 0.069$. The single-cache result is recovered by
sending each prefix's requests to one replica (prefix-hash routing, which is
equivalent to giving each replica the full capacity for the subset of
prefixes it receives and makes the streams assignable rather than thinned) or
by a global store that lets any replica fetch any prefix; the thinning
argument says what those schemes recover and the imbalance or transfer cost
they pay for it. The argument is made for uniform random routing; least-loaded
routing is also oblivious to prefixes and thins by load rather than by hash,
with the same qualitative loss when loads are similar. The prefix-hash router
restores the single-cache hit rate for the prefixes hashed to each replica
but can concentrate a popular prefix's load on one replica; the cache-aware
and global-index routers add load awareness to the placement, and the pooled
store removes the placement question by letting any replica reach the prefix
over the network at the transfer cost of the first paragraph.

### Worked Cases: Break-Even for Qwen3-8B, a Zipf Set and a Router <a id="kvstore-worked" name="kvstore-worked"></a>

**A break-even for Qwen3-8B and a 25 Gb/s network.** Qwen3-8B has 36 layers,
eight key–value heads of width 128 and BF16 entries, so
$k\_{\text{KV}} = 2 \times 36 \times 8 \times 128 \times 2 = 147{,}456$ bytes
(144 KiB) per token; with $N \approx 8.2 \times 10^9$ parameters and the
fitted $P\_{\text{eff}} \approx 80$ TFLOP/s the reload threshold is
$\beta^\ast = 147{,}456 \times 80 \times 10^{12} / (2 \times 8.2 \times 10^9)
\approx 0.72 \times 10^9$ bytes/s, about 0.72 GB/s. A 25 Gb/s network is
$25/8 = 3.125$ GB/s, well above the threshold, so **the network wins**: a
1,024-token prefix of 151 MB reloads over 25 Gb/s in about 48 ms plus
$\alpha$, while recomputing it at $P\_{\text{eff}}$ takes
$2 \times 8.2 \times 10^9 \times 1{,}024 / 80 \times 10^{12} = 210$ ms. This
is the same direction as Qwen3-0.6B's 10 GB/s threshold (where a 10 Gb/s
network loses and a PCIe host link wins) and Qwen3-30B-A3B's 3 GB/s
threshold: the larger model's many parameters per cache byte make recompute
expensive and the network a cache tier.

**A Zipf(1) set across two tiers.** Sixty-four prompts with Zipf(1)
popularity, 8 GPU slots and 32 host slots: Che's equation gives
$A(8) = 2.237$ and $H(8) = 0.404$ for the GPU tier, $A(40) = 27.434$ and
$H(40) = 0.861$ for the combined capacity, so the host tier's incremental hit
probability is $0.861 - 0.404 = 0.456$ and the miss probability is 0.140. A
prompt of 512 tokens at $B = 16$ shares 496 tokens on a hit; a host hit pays
the reload of 496 tokens over the host link and the GPU hit pays none. With
Qwen3-0.6B's $k\_{\text{KV}} = 114{,}688$ bytes and a 25 GB/s pinned host
link the reload is $496 \times 114{,}688 / 25 \times 10^9 \approx 2.3$ ms
plus $\alpha$, against the recompute of the 496 matched tokens'
$2 \times 0.44 \times 10^9 \times 496 / 80 \times 10^{12} \approx 5.5$ ms:
the host hit saves about 3 ms over a miss, and the mixture's expected time to
first token improves by $0.456 \times$ that saving. The host tier's 32 slots
thus roughly double the useful cache at this Zipf set — the capacity ratio
40/8 is five, and Che's concave hit-rate curve turns it into a hit
probability 2.1 times the GPU tier's.

**Thinning at capacity 8.** For the same 64-prompt Zipf(1) set with total
capacity 8 split across $R$ replicas under random routing: $R = 1$ gives
$H(8) = 0.404$; $R = 2$ gives each replica capacity 4 and $H(4) = 0.243$, a
loss of 0.161; $R = 4$ gives $H(2) = 0.133$, a loss of 0.271; $R = 8$ gives
$H(1) = 0.069$, a loss of 0.335 — the hit probability falls by more than four
fifths of its single-cache value as the cache is split across eight equal
replicas. The prefix-hash router, by sending all of a prefix's requests to
the replica that holds it, restores the single-cache hit rate for each
subset at the price of the load the popular prefixes concentrate; the
cache-aware router's load cap bounds that concentration; the pooled store
recovers the single-cache hit rate with no imbalance and pays the network
reload on its hits.

**A 1,024-token prefix across the tiers.** For Qwen3-0.6B the prefix is 117.4
MB and recompute is 11.3 ms at $P_{\text{eff}} = 80$ TFLOP/s. Pinned host
memory at 25 GB/s reloads it in 4.7 ms plus $\alpha$ and wins by about two
times; an NVMe at 5 GB/s takes 23.5 ms and loses; a 10 Gb/s network at 1.25
GB/s takes 94 ms and loses badly; a 25 Gb/s network at 3.125 GB/s takes 37.6
ms and loses for this model; a 100 Gb/s network at 12.5 GB/s takes 9.4 ms and
wins narrowly. The ordering is the threshold $\beta^\ast \approx 10$ GB/s
against the link's bandwidth, with the fixed latency $\alpha$ adding a few
tens of microseconds to each reload and mattering only at the smallest
prefixes. The opening cell's reload-versus-recompute comparison of the
1,024-token prefix is this row on the build box's pinned host memory, and the
same row for a 4,096-token prefix is four times longer for both sides,
keeping the comparison's ratio but moving the crossing in $n$ only where the
fixed latency dominates.

### The Evaluation Protocol and Artifacts <a id="kvstore-protocol" name="kvstore-protocol"></a>

The protocol fixes the tiers and the link numbers. The host, GPU, driver and
library versions, Qwen3-0.6B on `PagedKV` with `d2l.TieredKV`, the Mooncake
conversation and tool-and-agent excerpts with windows, seeds and downscaling
statements, and the hardware chapter's measured link rows (`alpha_beta.json`)
and tier capacities (`tiers.json`) are printed at the top of the notebook and
recorded in the artifact. Pinned memory is required for the host tier; the
pageable copy is shown once as the slow row and never used in a hit-rate arm;
the NVMe calibration drops the page cache before the run. The reload timing
fits the fixed latency $\alpha$ and the link bandwidth from the length sweep
64 to 4,096, and the predicted break-even from 13.2's fitted $P\_{\text{eff}}$
is printed beside the measured crossing. A block promoted from the host tier
is adopted at the same logical positions and checked against an uninterrupted
run's logits under the deterministic contract.

The capacity sweep runs the GPU pool from 0.5 to 8 GiB with and without an
8 GiB host tier at three loads and reports hit rate by tier, prefill tokens
saved and tail time to first token with intervals over seeds; the two-tier
Che prediction is overlaid. The replica cell runs on the committed hash
lists — T0, no live GPU — with $R$ in $\lbrace 1, 2, 4, 8 \rbrace$ replicas of
equal total capacity, the four router policies and the pooled-store arm, and
reports hit rate and load imbalance per policy. The live two-replica check
runs two vLLM instances of Qwen3-0.6B capped at 6 GiB each on one GPU behind
`d2l.ReplicaRouter`, round-robin against cache-aware, at one load, reading the
engines' hit counters; the pooled-store arm is simulated with the hardware
chapter's network rows. The artifacts are the tier timings, the tiered-cache
rows and the replica simulation table, with the link rows and fitted $\alpha$
and $\beta\_{\text{link}}$ recorded; the figures draw the tier ladder, the
routing policies and the capacity curves from the same rows.

### Related Methods and Contrasts <a id="kvstore-relations" name="kvstore-relations"></a>

The section's store is **Mooncake**'s cache-centric architecture and
**LMCache**'s multi-tier cache: a global pool of KV blocks with a transfer
engine, cache-aware scheduling, and placement decoupled from routing.
**SGLang's HiCache** is the two-tier form inside one engine, and the
**SGLang router**'s `cache_aware` policy and NVIDIA Dynamo's KV-aware router
are the production forms of prefix-aware routing; **Preble** is the research
form of prefix-aware scheduling across replicas, and **Llumnix** — cited in
13.5 — is the migration relative. **CacheGen** is the compression-for-transfer
relative, delta-coding and quantizing the cache at a quality-aware bit rate,
and **CacheBlend** is the non-prefix reuse relative with partial recomputation;
both are described in one paragraph and not implemented. The tier ladder and
the transfer-hides-behind-compute condition are the hardware chapter's
[Memory and Storage Tiers](06_chapter_lm-05-hardware.md#subsec_lm_hw_tier_ladder)
and [The Offload Condition](06_chapter_lm-05-hardware.md#subsec_lm_hw_offload);
the Che approximation and the two-tier mixture are
[Prefix Caching and Shared-Prefix Workloads](#sec_lm_prefix_caching)'s,
the swap break-even is
[Scheduling under Overload](#sec_lm_overload_scheduling)'s,
and the blocks are [Paged KV Memory](#sec_lm_paged_kv)'s.

The rest of the chapter is the store's neighbourhood. The ragged step and
scheduler are
[Continuous Batching and Chunked Prefill](#sec_lm_continuous_batching)'s;
the queueing and load-balance metrics are 13.1's; the prefill-pool hand-off
that imports `d2l.kv_transfer_time` and reuses the same reload threshold is
[Prefill and Decode Disaggregation](#sec_lm_disaggregation);
the prefix-cache conditions a global store must keep are
[When Two Requests May Share](#prefix-when);
the quantized cache that would reduce every tier's bytes is
[KV-Cache Quantization](13_chapter_lm-12-inference.md#sec_lm_kv_quantization);
and the CacheBlend exercise's tasks are
[KV-Cache Eviction and Selective Reading](13_chapter_lm-12-inference.md#sec_lm_kv_eviction)'s.
The appendix's [Model Serving](37_chapter_appendix-tools-for-deep-learning.md#sec_model_serving)
holds the engine landscape, CMU 11-868's KV-cache stores lecture and the
Scalable AI course cover CacheGen and CacheBlend, and Smola's efficiency
notes give the copy-against-recompute framing.

### Limits of the Evidence <a id="kvstore-limits" name="kvstore-limits"></a>

The evidence is one model, one host and a simulated fleet. The model is
Qwen3-0.6B and the engine is the book's `TieredKV` on `PagedKV`; the reload
timings are the build box's pinned memory and NVMe, with the NVMe page cache
dropped, and the hardware chapter's committed link rows stand in for a
machine with a different host link or a data-center NIC. The Mooncake
excerpts are downscaled with one 512-token block id per 32-token page and their
statements travel with the rows; the absolute hit rates are the downscaled
trace's. The two-tier hit rate is Che's approximation applied at two
capacities, a model of the tiers' combined LRU behavior rather than an exact
identity; the measured curve is compared with the prediction, and the exact
equality remains the oracle at unbounded capacity. The promotion policy's
first-hit versus second-hit comparison is an exercise, not a notebook claim.

The replica cell is simulated on the committed hash lists with the hardware
chapter's network rows; only the two-replica check is live, and two vLLM
instances on one 16 GiB GPU cannot show a bandwidth-limited fleet. The
production routers — SGLang's `cache_aware`, Dynamo's KV-aware router and
Preble — are named with their policies and read, not installed on the T1
path; the live check uses the book's `ReplicaRouter`. The pooled-store arm is
simulated, not installed; LMCache and Mooncake Store are read through, and
their consistency, replication and failure behavior is not tested. CacheGen
and CacheBlend are described in one paragraph each with no implementation and
no quality measurement; the delta-code exercise is a small preview on 12.7's
tasks, not CacheGen's quality-aware bit-rate study. The overlap of a
layer-wise transfer behind prefill is an analytic condition of the transfer
time function, not measured on a pipelined engine; the calibration measures
the exposed transfer and its fixed latency. Finally, the load-imbalance
measure is the cell's chosen statistic, and the load cap's sweep on the
committed lists is the exercise's.

### Open Questions <a id="kvstore-open" name="kvstore-open"></a>

**Compressing the host tier's blocks.** CacheGen's delta coding and
quality-aware bit rate promise to turn a slow link into a usable tier by
moving fewer bytes, at a quality cost that must be measured on the tasks the
model serves. A small delta code on the keys — differences along the token
dimension, quantized at two bit rates — on the host tier's blocks, scored on
12.7's tasks, is the exercise; a production-quality study would choose the bit
rate per layer and per model, stream the compressed layers behind a prefill,
and check the attention's accuracy against the recompute arm on long
contexts.

**Promotion and demotion policy.** Promotion on first hit spends GPU pool and
host traffic on every reused prefix; promotion on second hit keeps one-off
reuses in the host tier or recomputes them, at the cost of missing the first
reuse's GPU benefit. The optimal policy depends on the reuse distribution,
the GPU pool's pressure and the host link's traffic; a policy that tracks
each node's hit count and promotes by count or by recency, an admission rule
for the host tier, and the interaction with 13.4's longest-prefix-match
admission are not swept in the notebook's claims.

**Locality against load in the router.** The prefix-hash and cache-aware
routers recover the single-cache hit rate at the price of concentrating
load, and the load cap trades hits for balance. How the cap should move with
the offered load, whether the router should consider the prefix's popularity
or the replicas' queueing (Preble's expected-cost form), and how a router
balances a cache-aware decision against a request's objective without a
global lock-step index are open; the notebook's four policies and the
committed lists give the comparison's starting point.

**A global store at fleet scale.** The pooled-store arm assumes any replica
can fetch any prefix over the network at the tier ladder's bandwidth; a real
store — Mooncake Store's transfer engine, LMCache's multi-tier cache — faces
contention on the network, replication and consistency of blocks, and a
placement that must decide which blocks to keep where. The trade between
moving a block and recomputing it under network contention, and the store's
own eviction across its tiers, are the store's scheduling problems the
section leaves to the systems.

**Migration, disaggregation and the store.** A paused request migrated
between replicas (13.5's Llumnix) and a prefix handed from a prefill pool to a
decode pool (13.8) both use the same `kv_transfer_time` and the same
adopt-at-the-same-positions invariant as the host tier's promotion. A unified
scheduler that treats the pool, the host tier, the network store and a
disaggregated pool as one tier ladder with one reload-versus-recompute
comparison and one cache-aware placement is the direction the chapter points
to; the pieces are in the last three sections, and their joint policy is
open.

### A Checklist for a Tiered Cache <a id="kvstore-checklist" name="kvstore-checklist"></a>

1. **Compare reload with recompute, never with HBM bandwidth**: the reload
   threshold is
   $\beta^\ast = k\_{\text{KV}} P\_{\text{eff}} / (2N)$, independent of the
   prefix length to first order; print the tier's measured bandwidth and
   fitted $\alpha$ beside it, and remember the fixed latency makes small-$n$
   reloads lose.
2. **Use pinned memory for the host tier** and show the pageable copy once as
   the slow row; drop the page cache before any NVMe timing, and fit the
   bandwidth and fixed latency from the length sweep.
3. **Keep one radix tree over both tiers**: blocks carry their tier, a GPU
   hit reads HBM, a host hit promotes (or reads the host tier) after copying
   the blocks to GPU blocks, and an eviction demotes to the host tier before
   freeing. Adoption is at the same logical positions, and a promoted
   request's logits must equal an uninterrupted run.
4. **Predict the two-tier hit rate as a mixture**: $h\_{\text{gpu}} =
   H(C\_{\text{gpu}})$, $h\_{\text{host}} = H(C\_{\text{gpu}} +
   C\_{\text{host}}) - H(C\_{\text{gpu}})$, $h\_{\text{miss}}$ the remainder,
   and the expected time to first token is the three-case mixture with the
   host reload in its branch.
5. **Check the overlap condition**: a layer-wise reload hides behind the
   prefill when the per-layer transfer time is below the per-layer prefill
   time, the same threshold as the bandwidth comparison; expose what is not
   hidden and use `d2l.kv_transfer_time` with `pipelined=True` for the
   estimate.
6. **State the compression relatives**: CacheGen's delta coding and
   quality-aware bit rate multiply the link's effective bandwidth at a
   quality cost; CacheBlend's non-prefix reuse is partial recomputation, not
   the exact prefix sharing of 13.4. Measure quality on the served tasks
   before crediting a compressed rate.
7. **Count replicas before claiming a cache**: with $R$ independent caches of
   total capacity $C$ and random routing, each replica's hit rate is
   $H(C/R)$ — the thinning loss; prefix-hash or cache-aware routing recovers
   the single-cache hit rate at a measured load imbalance, and a load cap
   trades the two.
8. **Report the router's imbalance beside its hit rate** (the busiest
   replica's load over the mean, or the spread), state the policy and the load
   cap, and run the pooled-store arm with the network rows so the store's
   transfer cost is not hidden.
9. **Keep the cache key exact across tiers and replicas**: model, adapter,
   token positions from zero, dtype and cache salt travel with a block
   wherever it lives; a global store adopts at the same logical positions and
   never relaxes the prefix condition.
10. **Record the tiers, links and window**: the hardware chapter's link rows
    and tier capacities, the excerpt's downscaling, the router's policies and
    the fitted $\alpha$ and $\beta\_{\text{link}}$, so a figure and a table row
    trace to the same recorded entry.

### What the Section Establishes <a id="kvstore-closing" name="kvstore-closing"></a>

A cache that outlives one GPU's memory becomes a store across tiers: GPU HBM,
pinned host memory, local NVMe and a remote store, each with its link's
bandwidth and latency. The question that decides whether a tier is worth
reaching is reload against recompute, not reload against HBM: reloading $n$
tokens costs $\alpha + n k\_{\text{KV}} / \beta\_{\text{link}}$, recomputing
them costs $2 N n / P\_{\text{eff}}$, and to first order the reload wins above
$\beta^\ast = k\_{\text{KV}} P\_{\text{eff}} / (2N)$, independent of $n$ —
about 10 GB/s for Qwen3-0.6B (a PCIe host link wins, a 10 Gb/s network loses),
near 3 GB/s for Qwen3-30B-A3B, and about 0.72 GB/s for Qwen3-8B (a 25 Gb/s
network wins) — with a fixed latency $\alpha$ that makes small prefixes lose
until the crossing in $n$; layer-wise pipelining hides a transfer behind
prefill under the same threshold. A two-tier prefix cache keeps GPU and host
blocks under one radix tree with promotion on hit and demotion on eviction;
its hit rate is the mixture $h\_{\text{gpu}} = H(C\_{\text{gpu}})$,
$h\_{\text{host}} = H(C\_{\text{gpu}} + C\_{\text{host}}) - H(C\_{\text{gpu}})$
(0.404 and 0.456 for the 64-prompt Zipf set with 8 GPU and 32 host slots), and
the host tier raises the hit rate and lowers the tail time to first token
where host hits replace misses. CacheGen's delta coding and CacheBlend's
partial recomputation are the two one-difference relatives. Across $R$
replicas, random routing thins each replica's stream and drops its hit rate to
$H(C/R)$ (0.404 to 0.133 at four replicas for the Zipf set, 0.069 at eight);
prefix-aware routing — prefix-hash, cache-aware, Dynamo's KV-aware, Preble —
recovers most of the hit rate at a measured load imbalance, and a global
store like Mooncake Store or LMCache recovers it without the imbalance at the
network transfer cost. The notebook calibrates the reload timings, sweeps GPU
capacity with and without the host tier, and runs the replica cell over the
committed hash lists with the live two-replica check; the next section takes
the same transfer between a prefill pool and a decode pool.

### Notation for This Section <a id="kvstore-notation" name="kvstore-notation"></a>

| symbol | meaning |
|---|---|
| $n$ | prefix length in tokens |
| $k\_{\text{KV}}$ | cache bytes per token (112 KiB for Qwen3-0.6B; 96 KiB for Qwen3-30B-A3B; 144 KiB for Qwen3-8B) |
| $\beta\_{\text{link}}$, $\beta^\ast$ | tier or network link bandwidth; reload threshold $k\_{\text{KV}} P\_{\text{eff}} / (2N)$ |
| $\alpha$, $\alpha'$ | fixed transfer latency; fixed recompute-prefill launch cost |
| $T\_{\text{reload}}$, $T\_{\text{recompute}}$ | $\alpha + n k\_{\text{KV}} / \beta\_{\text{link}}$; $2 N n / P\_{\text{eff}}$ |
| $C\_{\text{gpu}}$, $C\_{\text{host}}$ | tier capacities in cached items or slots |
| $H(C)$ | Che hit probability at capacity $C$ |
| $h\_{\text{gpu}}$, $h\_{\text{host}}$, $h\_{\text{miss}}$ | the two-tier mixture probabilities |
| $R$ | number of replicas |
| $\lambda\_i$, $p\_i$ | prefix request rate; request probability |
| $H\_K$ | $K$-th harmonic number |

### Reading the Section's Claims <a id="kvstore-reading" name="kvstore-reading"></a>

The section makes four kinds of statements. The **identities and derivations**
— the tier ladder's bandwidths and latencies, the reload threshold
$\beta^\ast = k\_{\text{KV}} P\_{\text{eff}} / (2N)$ with its values 10.4
GB/s, 3 GB/s and 0.72 GB/s and the fixed-latency crossing $n^\ast$, the
two-tier mixture $h\_{\text{gpu}} = H(C\_{\text{gpu}})$ and
$h\_{\text{host}} = H(C\_{\text{gpu}} + C\_{\text{host}}) - H(C\_{\text{gpu}})$
with the Zipf numbers 0.404, 0.456 and 0.140, and the thinning argument
$H(C/R)$ (0.243, 0.133, 0.069 for $R = 2, 4, 8$ at total capacity 8) — are
derivations, and the worked cases check them on numbers small enough to
recompute. The **implementation checks** — a promoted block adopted at the
same logical positions with logits equal to an uninterrupted run, pinned
memory for the host tier, the NVMe page cache dropped, the fitted $\alpha$
and $\beta\_{\text{link}}$ from the length sweep — are exact where they can be
and fail loudly. The **model claims** — a host tier raising the hit rate by
about the two-tier prediction and lowering the tail time to first token where
host hits replace misses, reload beating recompute above the derived link
bandwidth with the measured crossing in $n$ reflecting the latency, and
random routing lowering the hit rate as thinning predicts while prefix-aware
routing recovers most of it at a measured imbalance and the pooled store
recovers it without the imbalance at the transfer cost — are measured on
Qwen3-0.6B with the Mooncake excerpts and the committed hash lists, with the
replica cell simulated and the live two-replica check agreeing in direction.
The **directions from the literature** — Mooncake's global cache pool and its
cache-aware scheduling, LMCache's multi-tier store, SGLang HiCache's two-tier
cache and its router's cache-aware policy, Dynamo's KV-aware router, Preble's
prefix-aware scheduling, CacheGen's delta coding and CacheBlend's partial
recomputation — are stated where the section's measurement agrees; the
magnitudes are the notebook's and the host's.

### Summary <a id="summary-6" name="summary-6"></a>

- A cache that outlives one GPU is a store across tiers — GPU HBM, pinned
  host memory, local NVMe, a remote store — compared by reload against
  recompute, never against HBM bandwidth.
- Reload costs $\alpha + n k\_{\text{KV}} / \beta\_{\text{link}}$;
  recompute costs $2 N n / P\_{\text{eff}}$; reload wins to first order above
  $\beta^\ast = k\_{\text{KV}} P\_{\text{eff}} / (2N)$, independent of $n$:
  about 10 GB/s for Qwen3-0.6B (PCIe host wins, 10 Gb/s network loses), near
  3 GB/s for Qwen3-30B-A3B, about 0.72 GB/s for Qwen3-8B (a 25 Gb/s network
  wins); the fixed latency $\alpha$ makes small prefixes lose until the
  crossing $n^\ast$, and layer-wise pipelining hides a transfer behind prefill
  under the same threshold.
- A two-tier prefix cache keeps GPU and host blocks under one radix tree with
  promotion on hit and demotion on eviction; its hit rate is the mixture
  $h\_{\text{gpu}} = H(C\_{\text{gpu}})$,
  $h\_{\text{host}} = H(C\_{\text{gpu}} + C\_{\text{host}}) - H(C\_{\text{gpu}})$,
  and the expected time to first token is the three-case mixture; the Zipf(1)
  64-prompt 8-GPU/32-host case gives 0.404, 0.456 and 0.140.
- CacheGen (delta coding at a quality-aware bit rate) and CacheBlend
  (non-prefix reuse with partial recompute) are the two one-difference
  relatives, described and not implemented.
- With $R$ independent caches of total capacity $C$ and random routing, each
  replica's hit rate is $H(C/R)$ — the thinning loss (for the Zipf set at
  total 8: 0.404, 0.243, 0.133 and 0.069 at $R = 1, 2, 4, 8$); prefix-hash and
  cache-aware routing recover most of it at a measured load imbalance, with a
  load cap trading hits for balance.
- A global store (Mooncake Store, LMCache) decouples placement from routing:
  any replica can fetch a prefix over the network, recovering the
  single-cache hit rate without the imbalance at the transfer cost.
- The notebook calibrates reload from pinned host memory and NVMe against
  recompute, sweeps GPU capacity with and without an 8 GiB host tier, runs
  the replica cell on the committed hash lists with a pooled-store arm, and
  checks two live vLLM replicas behind `ReplicaRouter`.

### Exercises <a id="exercises-6" name="exercises-6"></a>

1. **(check) The break-even for Qwen3-8B.** Compute the reload link
   bandwidth threshold for Qwen3-8B (36 layers, eight key–value heads of
   width 128, BF16, $N \approx 8.2 \times 10^9$, $P\_{\text{eff}} \approx 80$
   TFLOP/s) and say whether a 25 Gb/s network wins; compare the reload and
   recompute times for a 1,024-token prefix.
1. **(derive) The two-tier hit rate as a mixture.** Derive the two-tier hit
   rate from Che's approximation and the expected time to first token as the
   mixture of GPU hit, host hit and miss; evaluate the three probabilities for
   the Zipf(1) 64-prompt set with 8 GPU and 32 host slots.
1. **(derive) Thinning across replicas.** Derive the thinning argument for
   $R$ replicas under random routing and the hit rate lost at total capacity
   8 for a Zipf(1) set of 64 prompts at $R$ in $\lbrace 1, 2, 4, 8 \rbrace$.
1. **(measure) Promotion on first against second hit.** Measure the host
   tier's promotion policy — promote on first hit against promote on second
   hit — against hit rate and host traffic, and say which wins at a given
   reuse distribution.
1. **(measure) The cache-aware router's load cap.** Measure the cache-aware
   router's load cap against hit rate and tail latency on the committed hash
   lists, and locate the cap where the imbalance falls without giving back the
   hit-rate gain.
1. **(open) A delta code for the host tier.** Compress the host tier's blocks
   with a simple delta code on keys and measure the quality change on 12.7's
   tasks at two bit rates (the CacheGen idea at small scale).
1. **(check) The crossing in $n$.** Using the reload model
   $T\_{\text{reload}} = \alpha + n k\_{\text{KV}} / \beta\_{\text{link}}$
   and the recompute model $T\_{\text{recompute}} = \alpha' + 2 N n /
   P\_{\text{eff}}$, compute the crossing $n^\ast$ for Qwen3-0.6B on a 25 GB/s
   host link and say what the measured crossing in the calibration cell
   reflects.

## Tensor and Expert Parallelism for Serving <a id="sec_lm_distributed_serving" name="sec_lm_distributed_serving"></a>

The reader has a 30-billion-parameter mixture model whose 61 GB of weights do
not fit one 40 GB GPU. The opening cell prints, from the configuration and the
datasheet alone, what one 8-GPU node holds under five layouts — replicas,
tensor-parallel groups of 2, 4 and 8, and data-parallel attention with the
experts spread over 8 — columns of weights per GPU, cache bytes per token per
GPU and total cache tokens. The replica layout does not fit: 61 GB is past a
40 GB card. The others differ by several times in cache capacity, and the
8-way tensor split stores every KV head twice because the model has four
key–value heads and the split's degree is eight. Which layout serves a
workload best, and how can that be known without trying all of them? The
answer is a traffic-and-capacity accounting per layout and a fitted mixture
step model that predicts the crossover. Should prefill and decode share a
layout at all? That is the question
[Prefill and Decode Disaggregation](#sec_lm_disaggregation)
takes up.

### Why Serving Differs from Training <a id="dist-differs" name="dist-differs"></a>

A training step runs a backward pass, holds an optimizer state three or four
times the weights, and moves layer-sized tensors between GPUs; its
collectives are large enough that their bandwidth dominates and their latency
hides behind long matrix multiplies. A serving decode step has no backward
pass and no optimizer state, its messages are tiny — a decode step of $b$
requests moves $b \times d$ activations of width $d$ per layer, a few
kilobytes where training moves megabytes — and its objective is a latency
percentile, not a throughput average. The **latency** of a collective,
$\alpha$ in the hardware chapter's alpha-beta model, therefore matters as much
as its bandwidth $\beta$: a 48-layer model with two collectives per layer
issues 96 all-reduces or all-to-alls per decode step, and at batch one each
collective's latency is the step's cost while its bytes are negligible.
"More GPUs, lower latency" holds only while the collective latency is small
against the step; at small batch the latency, not the bandwidth, is the cost,
and a layout's 96 collectives can be slower than a single GPU that would have
fit the model.

The hardware chapter's
[The Decode Step](06_chapter_lm-05-hardware.md#subsec_lm_hw_decode_step)
and [The Throughput-Interactivity Frontier](06_chapter_lm-05-hardware.md#subsec_lm_hw_frontier)
give the single-GPU step-time model, and
[Multi-GPU from First Principles](19_chapter_computational-performance.md#sec_multi_gpu)
gives the alpha-beta model of a collective: a message of $V$ bytes costs
$\alpha + V/\beta$ seconds on the link. The section's fitted mixture step
model combines the two: a layout contributes its per-GPU weight bytes and
cache bytes per token, its collectives' $\alpha$ and $\beta$ rows from the
hardware chapter's `alpha_beta.json`, and the distinct experts a batch reads;
the resulting prediction ranks the layouts before any GPU is used. The
contrast with training is also why the parallel strategies differ: training's
tensor parallelism splits the matmul fuel and hides the all-reduce behind the
long backward, while serving's tensor parallelism splits the weight bytes read
per step and cannot hide 96 small collectives behind a step that is only a
few milliseconds long.

The scale of the difference is two numbers. A training step moves layer
activations of $b n d$ bytes and its collectives are bandwidth-bound; a decode
step at batch $n$ moves $n d$ bytes per layer — for $n = 1$ and $d = 2{,}048$
that is 4 KB per all-reduce against megabytes in training — and at a
per-collective latency of 5 µs the 96 collectives cost 480 µs before any
compute, longer than the roughly 21 µs of arithmetic a single token's
3.3-billion-parameter active path takes on the A100's 312 TFLOP/s. The
step-time model therefore puts the collective's $\alpha$ term beside the
roofline's memory and compute terms, and a layout that multiplies collectives
(a higher tensor degree) pays its latency at every layer while a layout that
keeps attention local (expert parallelism) pays only the dispatch and
combine.

### Tensor Parallelism for Decode <a id="dist-tp" name="dist-tp"></a>

Tensor parallelism splits each layer's weight matrices across $t$ ranks, the
column- and row-parallel structure of
[Tensor and Sequence Parallelism](07_chapter_lm-06-parallelism.md#sec_lm_tensor_parallel)
restated in one sentence per projection: the query/key/value and gate/up
projections are column-parallel (each rank holds a column slice and produces a
slice of the output), the output and down projections are row-parallel (each
rank holds a row slice and produces a partial sum), and each row-parallel
projection's partial sum is reduced across the ranks by an all-reduce. Two
all-reduces per layer — one after the attention's output projection and one
after the feed-forward's down projection — are therefore the collectives of a
tensor-parallel decode step, 96 of them for a 48-layer model. Each all-reduce
runs a ring over $t$ ranks as in
[eq_ring_traffic](19_chapter_computational-performance.md#eq_ring_traffic):
for a vector of $d$ BF16 elements ($2d$ bytes), a ring all-reduce moves
$2(t - 1)/t \times 2d$ bytes per rank per all-reduce, and the two per layer
therefore send

$$\text{TP bytes per rank per token per layer} = \frac{8 d (t - 1)}{t},$$

with the aggregate over the $t$ ranks $8 d (t - 1)$. For $d = 2{,}048$ and
$t = 8$ the per-rank figure is $8 \times 2{,}048 \times 7/8 = 14{,}336$ bytes
per token per layer and the aggregate is 114,688 bytes, the numbers the
worked case checks. The message is small because a decode step has one token
per sequence; its latency $\alpha$ is paid on every layer's all-reduce, which
is why 96 collectives' latency can dominate a step at batch one and why the
tensor degree stays inside the fastest link domain — NVLink inside a node
rather than the network between nodes, as the hardware chapter's
[Scale-Up Domains and Scale-Out Networks](06_chapter_lm-05-hardware.md#subsec_lm_hw_scaleup)
explains.

The cache in a tensor-parallel layout splits along the key–value heads and is
**replicated** when the degree exceeds the number of heads. A model with
$H\_{kv}$ key–value heads splits them over $\min(t, H\_{kv})$ ranks' worth of
heads: each rank holds $H\_{kv} / \min(t, H\_{kv})$ of the heads' cache bytes,
so the cache bytes per token per GPU are

$$k\_{\text{KV}}^{\text{gpu}}(t) = \frac{k\_{\text{KV}}}{\min(t, H\_{kv})},$$

and the cache bytes per token summed over the group are
$t / \min(t, H\_{kv}) \times k\_{\text{KV}}$: equal to the model's own cache
when $t \le H\_{kv}$, and larger by the replication factor $t / H\_{kv}$ when
$t \gt H\_{kv}$. Qwen3-30B-A3B has four key–value heads, so a 4-way tensor
group holds one head per rank and a 8-way group also holds one head per rank —
the 8-way split stores every head twice and its per-GPU cache bytes are the
same 24,576 bytes per token as the 4-way split, while the group's total cache
bytes are twice the model's. A second inefficiency appears on the expert's
tile: splitting an expert's wide matrix eight ways leaves each rank a narrow
tile whose arithmetic per byte is smaller than the card's ridge, so the
expert matrix multiply becomes less efficient as the tensor degree grows. The
degree therefore stays at 2 or 4 on an 8-GPU node in practice, with the
remaining degree made up by replicas.

A second trade is KV-head replication on the memory budget: at $t = 8$ the
8-way group's per-GPU cache bytes are 24,576 per token, the same as at $t =
4$, but the group holds twice the model's cache bytes in aggregate, so its
per-GPU capacity in tokens (about 1.32M) is only 1.3 times the 4-way group's
per-GPU capacity (about 1.01M) while it uses all eight GPUs for one model; per
GPU of the node, two 4-way replicas hold about 2.0M tokens on the eight GPUs
against the 8-way group's 1.3M. The tensor degree is chosen for the
step-time benefit at a given batch, not for capacity, and the capacity table
below shows the trade.

### Expert Parallelism with Data-Parallel Attention <a id="dist-ep" name="dist-ep"></a>

An MoE model has an alternative split: put the routed experts on different
ranks and keep attention **data-parallel**. Each rank owns a set of requests,
their cache and a full copy of the attention and other dense weights, and
every rank holds $E / e$ of the $E$ experts when the expert-parallel degree is
$e$. A decode step at a rank runs the attention with its own requests (the
data-parallel part), then **dispatches** each token to the ranks that hold
the top-$k$ experts the router chose, the destination ranks run those experts
on the tokens that arrived, and **combine** sends the expert outputs back to
the owning ranks — the dispatch and combine of
[Expert Parallelism](07_chapter_lm-06-parallelism.md#sec_lm_expert_parallel)
and the mixture layer of [Mixture of Experts (MoE)](17_chapter_transformers-02-scaling-laws.md#sec_moe)
restated in one sentence each. Dispatch and combine are all-to-alls; the
destination is deduplicated, so a token that sends to several experts on the
same remote rank sends its activation once to that rank, not once per expert.
The **pooled batch** the experts see is the sum of all ranks' tokens: each
expert runs on the tokens routed to it from every rank, so the expert's
arithmetic per byte rises with the pooled batch even though each rank's own
batch is small. The cache stays local to the rank that owns the request and
is the full model's cache bytes per token (all four key–value heads) because
the attention is replicated; that is the expert-parallel layout's capacity
advantage and disadvantage in one sentence.

Data-parallel attention ranks step together even when a rank has no requests.
The step is a collective: the all-to-alls of dispatch and combine synchronize
all ranks, and an idle rank participates with a dummy batch of zero or padded
tokens so the collectives complete. The dummy steps cost the idle rank's
compute and link time without producing tokens, and they are the first term a
cost model of the layout must include; the notebook's open exercise adds them
along with the expert tile efficiency. The traffic of an expert-parallel
layer is set by the expected number of remote destinations, derived in
[Traffic and Distinct Experts Derived](#dist-derivation): with $E$ experts,
top-$k$ and $e$ ranks each holding $E/e$ experts, a token's $k$ chosen experts
land on a given other rank with probability
$p = 1 - \binom{E - E/e}{k}/\binom{E}{k}$, so the token has
$(e - 1)p$ remote destinations on average and moves

$$\text{EP bytes per token per layer} = 2 (e - 1) p \times 2 d = 4 d (e - 1) p$$

bytes per layer across dispatch and combine (two directions, two bytes per
BF16 element, $d$ elements per activation). For $E = 128$, $k = 8$ and $e = 8$
the probability is $p = 0.6674$, the expected remote destinations are 4.67,
and the bytes are about 38 KB per token per layer against the tensor split's
114,688 bytes in aggregate — three times less data per token, which is the
traffic argument for the expert-parallel layout at scale. The dispatch latency
is still paid per layer, and the straggler rank that receives the most tokens
sets the layer's time.

The pooled batch is the layout's point. Each rank's own decode batch might be
four requests, but the expert layer sees the sum over all eight ranks — 32
requests' tokens — so a rank that holds a hot expert computes on far more
than its own share, and the all-to-all's destination deduplication keeps the
network traffic proportional to the number of destination ranks (4.67)
rather than the roughly seven remote expert selections a token makes. An
idle rank still joins every dispatch and combine with dummy tokens, so the
layout's minimum step is a collective round trip even when no request is
routed to it; the dummy steps are why the expert-parallel layout's goodput
per GPU at very low load is worse than its pooled-batch benefit at high load,
and the exercise's cost model adds them.

### The Decode Paradox of Mixtures <a id="dist-paradox" name="dist-paradox"></a>

A mixture model with 30 billion parameters and 3.3 billion active parameters
looks cheap to decode: each token computes only the active experts, so the
arithmetic per token is that of a 3-billion-parameter dense model. The cache
and the weight reads do not follow. Each token's router selects $k = 8$ of the
$E = 128$ experts, so a single token reads 8 experts' weights, and a batch of
$n$ tokens touches almost every expert on the node: the expected number of
distinct experts in a step of $n$ tokens is

$$D(n) = E\left(1 - \left(1 - \frac{k}{E}\right)^{n}\right),$$

which at $n = 16$ is 82 of 128 experts — 64% of the experts' weights read for
16 tokens — and at $n = 64$ approaches every expert. The weight traffic of a
moderate batch therefore approaches the whole model's 61 GB, not the active
3.3 billion parameters' 6.6 GB: the **decode paradox of mixtures** is that
the memory-bound decode step reads nearly every expert because the batch's
tokens collectively route to nearly every expert, while the arithmetic per
byte stays low. The batch at which the expert traffic reaches the card's
ridge point follows from the same roofline: an expert of $N\_{\text{exp}}$
parameters has arithmetic $2 N\_{\text{exp}}$ operations and $2
N\_{\text{exp}}$ bytes per token routed to it (BF16), one operation per
byte, so each expert needs about the ridge point's $\rho = P/\beta$ tokens to
reach the compute roof. Each token routes to $k$ of $E$ experts, so an expert
receives $n k / E$ tokens on average, and the step reaches the ridge at

$$n^\ast \approx \frac{E}{k}\\,\frac{P}{\beta}.$$

On the A100 of the notebook, $P/\beta \approx 200$ FLOP/byte and $E/k = 16$,
so the experts reach the ridge at about 3,210 tokens per step: below that the
experts are memory-bound and every extra distinct expert costs weight bytes;
above it the experts become compute-bound and the arithmetic, not the reads,
sets the step. That is why **wide expert parallelism** exists: an expert
parallel layout with enough ranks gives each rank enough tokens per expert to
reach the ridge, the pooled batch being the whole node's tokens; a tensor
split, by contrast, makes each expert's tile narrower rather than giving it
more tokens. The other half of the paradox is imbalance: a step's tokens do
not distribute evenly over the experts or the ranks, so the busiest rank sets
the step time even when the average is well below the ridge.

The numbers for Qwen3-30B-A3B on the A100 make the paradox concrete. The model
has 128 experts and top-8 routing; each token's active path is 3.3 billion
parameters, 6.6 GB read if the token were alone, but at a batch of 16 tokens
the step touches 82 of 128 experts — about 37 GB of expert weights plus the
dense 2.4 GB — for 16 tokens. The arithmetic is $2 \times 3.3 \times 10^9
\times 16$ operations, about 0.34 ms at the A100's BF16 peak, against 39 GB
of weight reads at 1.55 TB/s, about 25 ms: the step stays memory-bound by a
factor of about 70. Only at the ridge batch of 3,210 tokens does the
expert-layer arithmetic match the weight read; that gap is why the
expert-parallel layout needs enough ranks, or enough batch, to keep each
expert's tile fed.

### Capacity per Layout <a id="dist-capacity" name="dist-capacity"></a>

The five layouts on the 8-GPU node differ in what one GPU holds, and the
opening cell's table is the arithmetic of four quantities. **Weights per
GPU**: a replica holds all $W$ bytes (61 GB, infeasible on a 40 GB card); a
tensor group of degree $t$ holds about $W/t$ (all weights split, ignoring the
small replicated norms and embedding rows); an expert-parallel rank holds the
replicated dense weights — attention, embeddings, norms, about 2.4 GB — plus
$W\_{\text{exp}}/e$ of the expert weights, about $58.6/8 = 7.3$ GB, for about
9.7 GB. **Cache bytes per token per GPU**: the tensor group's
$k\_{\text{KV}}/\min(t, H\_{kv})$ with the replication rule above; the
expert-parallel rank's full $k\_{\text{KV}} = 98{,}304$ bytes because its
attention is replicated and its cache is local to its own requests.
**Cache tokens per GPU**: the spare memory after weights and the runtime's
reserved overhead, divided by the cache bytes per token per GPU.
**Total cache tokens on the node**: the sum over the node's groups or ranks,
with a tensor group counting its per-GPU token capacity once (every token is
stored across all $t$ ranks) and data-parallel expert ranks summing their
own separate caches.

| layout on the 8-GPU node | weights per GPU | cache bytes per token per GPU | cache tokens per GPU | total cache tokens on node |
|---|---|---|---|---|
| replicas (one model per GPU) | 61 GB | 98,304 | does not fit | does not fit |
| 4 replicas of 2-way tensor groups | 30.5 GB | 49,152 | ~193k | ~0.8M |
| 2 replicas of 4-way tensor groups | 15.3 GB | 24,576 | ~1.01M | ~2.0M |
| 1 group of 8-way tensor | 7.6 GB | 24,576 (KV heads replicated twice) | ~1.32M | ~1.3M |
| data-parallel attention + expert parallel 8 | 9.7 GB | 98,304 | ~308k | ~2.5M |

The table reproduces the opening cell's three surprises. The replica does not
fit. The 8-way tensor split's cache bytes per token per GPU are the same as
the 4-way split's, because the four key–value heads force a second
replication each — so the 8-way split does not double the per-GPU cache
capacity, while it does store every head twice in aggregate. And the
expert-parallel layout, though its weights per GPU are larger than the 8-way
tensor split's, has the largest total cache tokens on the node because each
of its eight ranks holds a full local cache for its own requests; the
tensor-split layouts spread every request's cache across all their ranks, so
their cache capacity is smaller and their cache reads are split with the
compute. The layout choice is therefore a trade among weights per GPU, cache
capacity and the collectives' cost, which the mixture step model turns into a
step-time prediction.

A reader can check the table's arithmetic from the configuration: $W = 61$ GB
in BF16, dense weights about 2.4 GB and expert weights 58.6 GB;
$k_{\text{KV}} = 98{,}304$ bytes per token and four key–value heads; usable
memory 40 GB per GPU minus weights and a small runtime reserve. The 2-way
group's 30.5 GB of weights leaves less than a quarter of the card for cache,
while the 8-way split's replication gives it the same per-GPU cache bytes as
the 2-way split's half only by storing every head twice; the expert-parallel
rank's 9.7 GB of weights leaves three quarters of the card for its own
requests' full-headed cache. The engine's reported capacity at start-up is
compared with the table in the analysis; a difference is usually a runtime
reservation — activation buffers, graph pools, the model's embedding — the
table did not count.

### A Mixture Step Model <a id="dist-stepmodel" name="dist-stepmodel"></a>

The fitted mixture step model is the step-time model of
[Continuous Batching and Chunked Prefill](#sec_lm_continuous_batching)
with the layout's weight bytes, cache bytes and collective time put in.
`d2l.MoEServeStepModel` subclasses `d2l.ServeStepModel` and counts the
**distinct experts** a step reads instead of treating the whole expert set as
the weight read:

$$t\_{\text{step}}(n, c) = t\_{\text{ovh}} + \max\left(\frac{W\_{\text{dense}} + D(n)\\,W\_{\text{exp}}/E + n L k\_{\text{KV}}^{\text{gpu}}}{\beta\_{\text{eff}}},\\; \frac{2 N\_{\text{active}}(n)\\, n}{P\_{\text{eff}}}\right) + T\_{\text{coll}}(n, c),$$

where $D(n)$ is the expected distinct experts of the step — or the recorded
routing's distinct count when the routing artifact is available —
$W\_{\text{dense}}$ is the replicated dense weights, $W\_{\text{exp}}$ the
expert weights, $N\_{\text{active}}(n)$ the active parameter arithmetic,
$k\_{\text{KV}}^{\text{gpu}}$ the cache bytes per token per GPU of the layout
and $T\_{\text{coll}}$ the collective time of the layout's per-layer
all-reduces or all-to-alls over the link's fitted $\alpha$ and $\beta$. For a
tensor-parallel layout `ServeStepModel.with_tp(t, link)` sets
$k\_{\text{KV}}^{\text{gpu}} = k\_{\text{KV}}/\min(t, H\_{kv})$ and
$T\_{\text{coll}}$ to the tensor traffic of
[Tensor Parallelism for Decode](#dist-tp) over the link row; for the
expert-parallel layout, $T\_{\text{coll}}$ is the dispatch-and-combine traffic
of [Expert Parallelism with Data-Parallel Attention](#dist-ep) and
$D(n)/E$ is the fraction of expert weights each rank's steps read. The
hardware chapter's `alpha_beta.json` link rows and `d2l.fit_alpha_beta` supply
the $\alpha$ and $\beta$; if a link row is missing, a three-minute
`torch.distributed` microbenchmark refits it, and the notebook records the
measured topology from `nvidia-smi topo -m`. The model is calibrated on the
colocated rows of the layout sweep and predicts the layouts' curves before
the high-load runs; its prediction scoring is reported as right or wrong per
layout with the reason, because the model's simplifications — collectives
partly overlapping compute, the dummy steps of idle ranks, the expert tile
inefficiency — are exactly what the exercise's cost model adds.

The production forms extend the same formula. DeepSeek-V3 runs prefill at
expert-parallel degree 32 and decode at 320 across many nodes, where the
experts' weight read is spread over the ranks and dispatch and combine cross
the network; the wide expert parallelism is the same $(e - 1)p$ traffic with
the network's $\alpha$ and $\beta$, and this node is the single-node
reduction of it. MegaScale-Infer separates attention and experts onto
different GPU groups, so attention's data-parallel cache and the experts'
pooled batch no longer share a rank; that is the one-difference relative the
next section's disaggregation takes up. The fitted model is calibrated on the
colocated rows of the layout sweep, and its predictions for the high-load rows
are scored right or wrong per layout; a wrong prediction is attributed to the
term the model omitted — the dummy steps, the tile inefficiency or the
straggler — rather than hidden in a fitted constant.

### What the Notebook Measures <a id="dist-notebook" name="dist-notebook"></a>

The notebook asks where the crossovers between tensor and expert parallelism
lie for Qwen3-30B-A3B on one node, and whether a fitted step model predicts
them. The T3 run is one 8-GPU A100 40 GB node with vLLM, `--max-model-len
8192`, prefix caching off, chunked prefill at a budget of 2,048, and the link
topology recorded with `nvidia-smi topo -m`; A100 has no FP8 tensor cores, so
the run is BF16 only and the FP8 checkpoint is not used. Before any log is
loaded, the predictions cell is written and committed: the predicted ordering
of the layouts at low and high load from the derivation and the fitted
models. The layouts swept are four replicas of 2-way tensor parallelism, one
8-way tensor group, and 8-way data-parallel attention with expert parallelism;
the 4-way tensor pair is started once for its capacity line and idle probes,
and the one-replica layout is printed as infeasible. The workload is the Azure
conversation trace with outputs clipped to 256 tokens; a closed-loop probe
finds each layout's saturation, then open-loop loads run at 0.3 to 1.3 of it
for 60 seconds plus a drain, with one repeated middle load, and the objectives
are scaled from idle probes.

The routing statistics are recorded once with Transformers across the node,
in the artifact `lm-moe-routing-qwen3-30b-a3b`: the top-8 expert ids per token
and layer on 4,096 book-corpus and 4,096 FineWeb-Edu tokens, from which the
analysis computes the distinct experts per step and the straggler factor with
and without replicating the hottest experts. The analysis on the committed
logs — T0, no live GPU — draws the curves per layout, the goodput per GPU at
three objective scales, the capacity each engine reports against the
prediction, the prediction scoring, and the mixture step model calibrated on
the colocated rows. The T2 pair is two A100s with an NVLink bridge: Qwen3-1.7B
as two replicas against one 2-way tensor group, four loads, with the tensor
penalty predicted from the bridge's all-reduce row; the routing statistics of
Qwen3-30B-A3B are also recorded on the pair (61 GB in BF16, its layers split
over the two cards) for the straggler check at $E = 128$, so the check runs
without the node. The T1 analysis cells run on the committed logs and the
committed routing, with no mixture model loaded.

The claims that survive the noise are three. At low load and small batch the
8-way tensor group has the lowest time per token if the all-reduce latency is
small enough, and replicas the highest — measured, with one repeated run
giving the spread. Past some load the expert-parallel layout overtakes the
tensor group in goodput per GPU because it pools the batch, has the largest
cache and moves less data, unless the straggler factor and the all-to-all
latency erase the gain; the sign at 8 GPUs and 128 experts is genuinely
uncertain and either outcome is reported. And the prediction scoring is
reported as right or wrong per layout with the reason. The reused pieces are
`d2l.a2a_bytes` of 6.6 and the tensor-parallel structure of 6.3 restated,
`d2l.ServingModel` and the hardware chapter's `alpha_beta.json` rows through
`d2l.fit_alpha_beta`, `d2l.launch` of 6.1 for the sweep script,
`d2l.ServeStepModel` of 13.2, `d2l.load_trace`, `d2l.replay` and
`d2l.goodput` of 13.1, and `d2l.config_memory` for the capacity arithmetic.

<!-- Figure slot: fig_lm_dist_layouts: replicas, a tensor group, data-parallel attention with expert parallelism, drawn on one node's links. -->
<!-- Figure slot: fig_lm_dist_curves: tail time per token and goodput per GPU against achieved tokens per second per GPU by layout, with the capacity bars predicted and reported. -->
<!-- Figure slot: fig_lm_dist_straggler: the straggler factor against tokens per step, theory and recorded routing, with and without hot-expert replication. -->

### Traffic and Distinct Experts Derived <a id="dist-derivation" name="dist-derivation"></a>

**Tensor-parallel traffic.** A ring all-reduce of a vector of $V$ bytes over
$t$ ranks moves $2(t - 1)/t \times V$ bytes per rank (it is a reduce-scatter
and an all-gather, each of $(t - 1)/t$ of the vector per rank, as
[eq_ring_traffic](19_chapter_computational-performance.md#eq_ring_traffic)
derives). Two all-reduces per layer of a BF16 vector of $d$ elements ($V =
2d$ bytes) give $2 \times 2(t - 1)/t \times 2d = 8 d (t - 1)/t$ bytes per
rank per token per layer; the aggregate over the $t$ ranks is $t$ times that,
$8 d (t - 1)$. For $d = 2{,}048$ and $t = 8$: $8 \times 2{,}048 \times 7/8 =
14{,}336$ bytes per rank and $8 \times 14{,}336 = 114{,}688$ bytes in
aggregate per token per layer. For $t = 2$ the per-rank bytes are
$8 \times 2{,}048 / 2 = 8{,}192$ and the aggregate the same 16,384 bytes? The
aggregate $8 d (t - 1)$ is $8 \times 2{,}048 = 16{,}384$ for $t = 2$ and
114,688 for $t = 8$: the aggregate traffic grows nearly linearly with the
degree while each rank's share falls as $(t - 1)/t$. The 96 all-reduces of a
48-layer decode step at batch $n$ cost about $96 \times (\alpha +
\text{bytes per rank per layer} \times n / \beta)$ if they serialize, which
is the collective term the step model adds; at batch one the $\alpha$ term is
96 times the per-collective latency.

**Expert-parallel traffic and destinations.** A token's router selects $k$
distinct experts of $E$, held $E/e$ per rank over $e$ ranks. For one other
rank, the probability that none of the token's $k$ experts is on it is
$\binom{E - E/e}{k}/\binom{E}{k}$ — the hypergeometric probability of
choosing all $k$ from the other $E - E/e$ experts — so the probability that
the rank is a destination is

$$p = 1 - \frac{\binom{E - E/e}{k}}{\binom{E}{k}} \approx 1 - \left(1 - \frac{1}{e}\right)^{k},$$

and the expected number of remote destination ranks is $(e - 1)p$ (excluding
the token's own rank, whose experts need no network send). For $E = 128$,
$k = 8$ and $e = 8$: the exact hypergeometric value is $p = 0.6674$ and
$(e - 1)p = 4.67$ remote destinations per token per layer. Deduplication is
what makes the destination count rather than the expert count the traffic:
the token sends its activation once to each remote rank that holds at least
one of its experts, so the layer's bytes per token are

$$2 (e - 1) p \times 2 d = 4 d (e - 1) p$$

for dispatch and combine together (two directions, $2d$ bytes per BF16
activation). With $d = 2{,}048$: $4 \times 2{,}048 \times 4.67 \approx
38{,}300$ bytes, 38 KB, against the tensor split's 114,688 bytes aggregate —
about three times less. Without deduplication the bytes would scale with
$k p$ instead of $(e - 1)p$? The expected number of remote experts is
$k(e - 1)/e \approx 7$, more than the 4.67 remote ranks, which is the saving
the dedup buys.

**Distinct experts.** Each of $n$ tokens picks $k$ of $E$ experts; the
probability that a given expert is not picked by any token is $(1 -
k/E)^n$, so the expected number of distinct experts in the step is

$$D(n) = E\left(1 - \left(1 - \frac{k}{E}\right)^{n}\right).$$

At $E = 128$, $k = 8$ and $n = 16$: $D(16) = 128(1 - (1 - 1/16)^{16}) =
82.4$, the 82 of 128 the text quotes; at $E = 256$ and $n = 16$, $D(16) =
102.0$. The batch at which 95% of the experts are touched solves $D(n) = 0.95
E$, i.e. $(1 - k/E)^n = 0.05$, or $n = \ln 0.05 / \ln(1 - k/E)$: 46.4 tokens
for $E = 128$ and 94.4 for $E = 256$ — wider expert parallelism needs a
larger batch to touch the same fraction, which is why the ridge batch of the
parade grows with $E/k$, $n^\ast \approx (E/k)(P/\beta)$ and equals about
3,210 tokens on the A100.

**The straggler factor.** The tokens' $nk$ expert choices spread over $e$
ranks; the number of tokens a rank receives is roughly a binomial with mean
$nk/e$ and standard deviation $\sqrt{nk/e}$ (each of the $nk$ expert
assignments lands on a given rank with probability $1/e$), so the coefficient
of variation of a rank's load is about $\sqrt{e/(nk)}$. The busiest of $e$
ranks sits above the mean by the expected maximum of $e$ standard normal
deviations, and

$$\text{straggler factor} \approx 1 + z\_e \sqrt{\frac{e - 1}{n k}},$$

with $z\_e$ the expected maximum of $e$ standard normal variables (about 1.42
for $e = 8$) and the $e - 1$ the finite-population correction from
sampling $nk$ assignments without replacement. At $n = 16$, $k = 8$. $e = 8$
the factor is about $1 + 1.42 \sqrt{7/128} = 1.33$: the busiest rank carries
a third more tokens than the mean at a batch of 16, and the factor falls as
the batch grows. The analysis on the recorded routing asks whether the two
text domains behave like this uniform model or worse — the actual routing is
skewed to some experts, so the recorded straggler factor is usually above
the uniform formula — and whether replicating the two hottest experts (the
EPLB idea) lowers the factor.

### The Straggler Factor and Hot-Expert Replication <a id="dist-straggler" name="dist-straggler"></a>

The straggler analysis needs the routing of real text because a uniform
random routing is the best case, not the typical one. The notebook records the
top-8 expert ids per token and layer of Qwen3-30B-A3B on 4,096 tokens of the
book corpus and 4,096 tokens of FineWeb-Edu with Transformers, in the artifact
`lm-moe-routing-qwen3-30b-a3b`; the analysis computes for each step size $n$
the distinct experts touched, the per-rank assignment counts under the
expert-parallel degree $e$, and the straggler factor $\max_r L_r / \bar L$
as a function of $n$, for each layer and pooled across layers. On real text
the factor at small $n$ is above the uniform formula because the router's
hot experts attract more than $k/E$ of the tokens; it approaches one as $n$
grows and every rank receives a large count, and the layer-to-layer spread is
larger than the pooled average, which is why the figure plots the per-layer
points.

**Hot-expert replication** is the fix the deployed load balancers, EPLB among
them, apply: copy the hottest experts to more than one rank and let the
router's tokens for that expert go to any replica, so the busiest rank's
count falls. The notebook's straggler cell replicates the two hottest experts
of each layer — the minimum replication a toy can measure — and re-computes
the straggler factor: the hottest rank's load falls by the copies' share, the
factor at small $n$ moves toward the uniform formula, and the price is the
replicated experts' extra weight bytes on the ranks that hold them. The
trade is a memory-for-balance one: replicating an expert costs its weight
bytes on another rank's memory budget and reduces the straggler's step time;
how many experts to replicate and where to place them is the load balancer's
assignment problem. The recorded routing is the only honest input for this
analysis: the uniform model's conclusion "the straggler factor is
$1 + z\_e\sqrt{(e - 1)/(nk)}$" underestimates the measured factor at the
workload's small batches, and the section states its conclusion for the two
text domains the routing was recorded on, not for every distribution.

### Worked Cases: A 2,048-Wide Layer, 128 Experts and the Layout Crossover <a id="dist-worked" name="dist-worked"></a>

**A 2,048-wide layer in tensor parallel.** With $d = 2{,}048$ and $t = 8$,
each rank sends $8 d (t - 1)/t = 8 \times 2{,}048 \times 7/8 = 14{,}336$
bytes per token per layer and the aggregate is $8 d (t - 1) = 114{,}688$
bytes. For $t = 2$ the per-rank figure is $8 \times 2{,}048 / 2 = 8{,}192$
bytes and the aggregate is $16{,}384$; for $t = 4$ it is $12{,}288$ per rank
and 49,152 aggregate. The per-rank message shrinks only slowly as $t$ grows
($7/8$ of the batch-one vector at $t = 8$), while the number of collectives
per layer stays two and the collective latency $\alpha$ is paid at every
layer; at batch one the aggregate bandwidth per layer is negligible, and the
step is 96 latencies.

**128 experts in expert parallel.** With $E = 128$, $k = 8$ and $e = 8$:
$p = 1 - \binom{112}{8}/\binom{128}{8} = 0.6674$, $(e - 1)p = 4.67$ remote
destinations per token per layer, and the bytes are
$2 \times 4.67 \times 2 \times 2{,}048 \approx 38{,}273$ bytes per token per
layer, about 38 KB — a third of the tensor split's 114,688 aggregate. The
uniform approximation $1 - (1 - 1/8)^8 = 1 - 0.3436 = 0.6564$ gives 4.60
destinations and 37.7 KB, within 2% of the exact hypergeometric value. The
distinct experts at $n = 16$ tokens are
$128(1 - (1 - 8/128)^{16}) = 82.4$ of 128; the batch at which 95% of the
experts are touched is $\ln 0.05 / \ln(1 - 8/128) = 46.4$ tokens, and for
$E = 256$ with the same $k = 8$ it is 94.4 tokens. On the A100 the experts
reach the ridge at $n^\ast \approx (E/k)(P/\beta) \approx 16 \times 200 =
3{,}210$ tokens per step.

**A 16-token batch of experts.** With $n = 16$ tokens per step and $k = 8$ on
$E = 128$ experts, a given expert receives on average $nk/E = 1$ token per
step and the step touches 82 distinct experts; each touched expert reads its
weights once for about one token, so the expert layer is memory-bound. The
ridge batch is $n^\ast = (E/k)(P/\beta) = 16 \times 200 = 3{,}210$ tokens,
where each expert sees $nk/E = 201$ tokens and its arithmetic matches the
weight read. The straggler factor at $n = 16$ from the formula is
$1 + 1.42\sqrt{7/(16 \times 8)} = 1.33$: even at 16 tokens the busiest rank
carries 33% more than the mean, and the expert-parallel layout's step time is
set by that rank rather than by the average.

**The layout crossover.** At batch one the step-time ordering follows the
collectives: the 8-way tensor group has the lowest per-token compute time if
the NVLink all-reduce latency is small enough against the step, because its
weight bytes per GPU are the smallest (7.6 GB); the replicas — four copies of
2-way tensor groups — have the largest per-token time because each GPUs holds
30.5 GB of weights, but no collective crosses a group boundary. The 8-way
group's 96 all-reduces per step at a per-collective $\alpha$ of a few
microseconds cost hundreds of microseconds of latency against a step of tens
of microseconds of compute at batch one, so "small enough" is a real
condition: the 8-way group leads only when its link's $\alpha$ is tiny, as
the T2 pair's NVLink row measures. As batch grows, the tensor group's weight
read is amortized over the batch and its collective bandwidth grows with
$n$; the expert-parallel layout pools the batch at the experts, holds the
largest cache on the node, and moves three times fewer bytes per token, so
past some load its goodput per GPU overtakes the tensor group — unless the
straggler factor and the all-to-all latency erase the gain. The batch at which
the 8-way group stops being fastest, the tensor crossover the exercise
measures over batches 1 to 256 for degrees 2, 4 and 8, is the point where the
collective bandwidth term and the cache capacity of the other layout outweigh
its latency; the prediction is written before the sweep and scored after.

### The Evaluation Protocol and Artifacts <a id="dist-protocol" name="dist-protocol"></a>

The protocol fixes the node, the flags and the prediction order. The T3 run
is on one 8-GPU A100 40 GB node; vLLM is pinned at the version whose
expert-parallel and data-parallel flags are verified, with `--max-model-len
8192`, prefix caching off and chunked prefill at a budget of 2,048. The link
topology is recorded with `nvidia-smi topo -m` and the link rows are the
hardware chapter's `alpha_beta.json`; a missing row is refitted with a
three-minute `torch.distributed` microbenchmark through `d2l.fit_alpha_beta`.
The predictions cell is committed before the logs are loaded; the layouts are
the four replicas of 2-way tensor groups, the one 8-way tensor group and the
8-way data-parallel-attention expert-parallel layout, with the 4-way pair
started once for its capacity line and idle probes and the replica layout
printed as infeasible. The workload is the clipped Azure conversation trace;
a closed-loop probe finds each layout's saturation, the open-loop sweep runs
loads from 0.3 to 1.3 of saturation for 60 seconds plus a drain with one
repeated middle load, and the objectives are scaled from idle probes. A
dry run calibrates the T3 plan at about 85 to 100 minutes and drops one load
per layout if the plan runs over two hours.

The routing artifact `lm-moe-routing-qwen3-30b-a3b` is recorded once with
Transformers on the two 4,096-token text domains; the pair run records
`lm-moe-routing-qwen3-30b-a3b-t2` with the 61 GB model's layers split over
two A100s for the straggler check at $E = 128$. The T2 pair runs Qwen3-1.7B as
two replicas against one 2-way tensor group at four loads, with the tensor
penalty predicted from the bridge's all-reduce row; the T1 analysis cells run
on the committed logs and routing with no mixture model loaded. The artifacts
are `lm-serving-t3-logs` (the layout rows), `lm-serving-t2pair-logs` (the
tensor rows), the two routing artifacts, the calibrated model JSON and the
dry-run calibration. The build box has no usable peer-to-peer link, so no
multi-GPU run happens there and the notebook says so; every multi-GPU number
is the node's or the pair's, and a figure and a row trace to the same
artifact entry.

### Related Methods and Contrasts <a id="dist-relations" name="dist-relations"></a>

**Efficiently Scaling Transformer Inference** is the analytical treatment of
sharded decode that the alpha-beta and traffic accounting restates;
**DeepSeek-V3**'s technical report and the production overview are the case
study where prefill runs at expert-parallel degree 32 and decode at 320 — the
section's formulas extended across many nodes, read as a case study rather
than reproduced; **MegaScale-Infer** is the one-difference relative that puts
attention and experts on separate GPU groups, which is the disaggregation
[Prefill and Decode Disaggregation](#sec_lm_disaggregation)
takes up. **EPLB** is the deployed expert-parallel load balancer whose hot-expert
replication the straggler cell imitates; **DeepEP** holds the GPU-initiated
dispatch and combine kernels, read only and requiring Hopper or newer; vLLM's
[Expert Parallel Deployment](https://docs.vllm.ai/en/latest/serving/expert_parallel_deployment.html)
is the data-parallel-attention plus expert-parallel deployment the node run
uses. The LMSYS DeepSeek deployment write-up is the production argument for
wide expert parallelism, and **How To Scale Your Model**'s inference chapter
gives the sharded-decode algebra the derivation restates; CMU 11-868's
mixture-of-experts and serving lectures cover the topic at lecture depth.

The rest of the chapter is the layout's neighbours. The mixture layer, its
router, top-$k$ and balancing losses are
[Mixture of Experts (MoE)](17_chapter_transformers-02-scaling-laws.md#sec_moe)'s
and are not re-taught; the column- and row-parallel structure and the
dispatch and combine are
[Tensor and Sequence Parallelism](07_chapter_lm-06-parallelism.md#sec_lm_tensor_parallel)
and [Expert Parallelism](07_chapter_lm-06-parallelism.md#sec_lm_expert_parallel)'s;
the alpha-beta model and the ring traffic are
[Multi-GPU from First Principles](19_chapter_computational-performance.md#sec_multi_gpu)'s;
the link rows, the rack domains and the hardware constraints are the hardware
chapter's [Link Measurements](06_chapter_lm-05-hardware.md#subsec_lm_hw_measure_links),
[Scale-Up Domains and Scale-Out Networks](06_chapter_lm-05-hardware.md#subsec_lm_hw_scaleup)
and [Workloads on the Roofline](06_chapter_lm-05-hardware.md#subsec_lm_hw_decode_step);
the fitted step model and the scheduler are
[Continuous Batching and Chunked Prefill](#sec_lm_continuous_batching)'s;
the capacity and the cache are
[Paged KV Memory](#sec_lm_paged_kv)'s
and the prefix cache is
[Prefix Caching and Shared-Prefix Workloads](#sec_lm_prefix_caching)'s;
the per-GPU objective, the queueing and the load-balance metrics are 13.1's;
and `d2l.launch` is 6.1's. The calm statement of the section's place is that
the two layouts are the same alpha-beta model asked at two granularities —
tensor parallelism splits each expert's matrix and pays 96 all-reduces,
expert parallelism pools the experts' batch and pays dispatch and combine —
and the step model ranks them for the node at hand.

### Limits of the Evidence <a id="dist-limits" name="dist-limits"></a>

The evidence is one node, one model family and two text domains. The node is
one 8-GPU A100 40 GB machine with BF16 only — A100 has no FP8 tensor cores,
so the FP8 checkpoint is not run and would change the roofline if it were —
and the link rows are the hardware chapter's `alpha_beta.json` or a
microbenchmark refit; a different node's NVLink topology or a network fabric
changes the collectives' $\alpha$ and $\beta$ and the crossover. Cross-node
expert parallelism is modelled with the hardware chapter's network rows and
not measured; the DeepSeek and LMSYS write-ups at 96 and more GPUs are read
as case studies of the same formulas, not reproduced. The model is
Qwen3-30B-A3B on the node and Qwen3-1.7B on the T2 pair; the pair checks the
tensor penalty of a 2-way group and records the 30B model's routing with its
layers split over the two cards, but the 30B model's full expert-parallel
run is the node's.

The sign of the expert-parallel advantage at 8 GPUs and 128 experts is
genuinely uncertain and either outcome is reported; the straggler factor and
the all-to-all latency can erase the pooling and traffic gains, and one
repeated middle load gives the spread on the measurement. The routing
statistics come from two text domains, 4,096 book-corpus and 4,096
FineWeb-Edu tokens, and the uniform-routing formula underestimates the
imbalance; the conclusion is stated for those two domains, not for every
distribution. The capacity table is configuration and datasheet arithmetic —
weights per GPU, cache bytes per token per GPU, spare memory divided by cache
bytes — not a measurement of each engine's reported capacity; the notebook
compares the engines' reported capacity against the prediction and reports
the prediction scoring per layout. The dummy steps of idle data-parallel
ranks, the expert tile inefficiency and any overlap of collectives with
compute are simplified in the fitted model, which is why the open exercise
adds them and re-ranks; the T3 run's dry-run calibration is a plan, not a
guarantee, and the build box has no usable peer-to-peer link. Finally, the
routing is recorded with Transformers rather than with the served engine's
router, so a version's router changes the recorded distribution; the
artifact records the model and the text domains.

### Open Questions <a id="dist-open" name="dist-open"></a>

**A cost model with dummy steps and tile efficiency.** The fitted mixture step
model prices the weight bytes, the distinct experts and the collective
traffic; it does not price the dummy steps of idle data-parallel ranks, the
expert tile's inefficiency when a tensor split leaves it narrow, or the
overlap of a collective with the next layer's compute. A cost model that adds
the dummy steps and the tile efficiency and is re-ranked against the measured
layouts — the exercise's question — would turn the prediction scoring from
right-or-wrong per layout into a calibrated ranking; the simplifications are
named, the combined form is open.

**The sign of the crossover at scale.** At 8 GPUs and 128 experts the
expert-parallel layout's pooling and traffic gains compete with the straggler
factor and the all-to-all latency, and the sign is uncertain; at more GPUs
the balance moves. How many experts per rank, how large the batch per expert
must be to reach the ridge, how much hot-expert replication is worth its
memory, and whether the crossover should be computed per layer or per workload
are open measurements. The recorded routing and the node's measurements give
two points; the production write-ups at hundreds of GPUs are the case studies
the formulas extend to, not reproduced here.

**Wide expert parallelism across nodes.** The section's expert-parallel
layout is one node's; DeepSeek's decode at expert-parallel degree 320 spans
nodes, and the network's $\alpha$ and $\beta$ then join the dispatch and
combine's cost, with node-limited routing — at most $M$ of the $e$ ranks per
token — as the traffic's other parameter. The exercise derives the
node-limited routing's dispatch volume against the unrestricted case; a
measured cross-node run with DeepEP-style kernels and the network rows, and
the choice of the number of nodes per expert group, are not built here.

**Prefill and decode splitting the layout.** The closing question — whether
prefill and decode should share a layout — is open in this section's
evidence: the tensor group is best at small batch, the expert-parallel layout
pools a large batch, and a prefill-heavy workload may want one layout in its
prefill phase and another in its decode phase. MegaScale-Infer's attention
and expert groups are the one-difference relative, and the next section's
disaggregated pools are the architecture; how to choose each pool's layout
from the trace's prompt-output mix and how the cache hand-off's transfer cost
interacts with the layouts' capacities is the open combination.

**Adaptive layout and elastic serving.** A node serving a trace whose load
moves from 0.3 to 1.3 of saturation has a layout that is best at one end and
another at the other; an elastic engine that reconfigures replicas, tensor
degrees or expert placement between load epochs — or migrates requests
between layouts as 13.5's Llumnix migrates between replicas — would need the
reconfiguration's cost, the cache migration's cost and a model of which
requests move. The section measures fixed layouts; the adaptive policy is
open.

### A Checklist for a Node Layout <a id="dist-checklist" name="dist-checklist"></a>

1. **Compute the capacity table from the configuration first**: weights per
   GPU for each layout, cache bytes per token per GPU with the KV-head
   replication rule $k\_{\text{KV}}/\min(t, H\_{kv})$ and the replication
   factor $t/\min(t, H\_{kv})$, the spare memory after weights and runtime
   overhead, and the cache tokens per GPU and per node. Print the infeasible
   layouts rather than omitting them.
2. **Restate the traffic accounting for the layout**: tensor parallelism's
   $8 d (t - 1)/t$ bytes per rank per token per layer (aggregate $8 d (t -
   1)$); expert parallelism's $(e - 1)p$ remote destinations with
   $p = 1 - \binom{E - E/e}{k}/\binom{E}{k}$ and $4 d (e - 1)p$ bytes per
   token per layer. Compare the aggregates, not the per-rank bytes.
3. **Include the collectives' latency and bandwidth** from the measured link
   rows (`alpha_beta.json`, refit by a microbenchmark if missing) for the two
   all-reduces per layer of tensor parallelism or the two all-to-alls of
   dispatch and combine: 96 collectives per decode step of a 48-layer model.
   At small batch the latency $\alpha$, not the bandwidth, is the cost.
4. **Count distinct experts per step**, not active parameters:
   $D(n) = E(1 - (1 - k/E)^n)$ or the recorded routing's distinct count; the
   ridge batch is $n^\ast \approx (E/k)(P/\beta)$ (about 3,210 tokens for
   $E = 128$, $k = 8$ on an A100). A moderate batch reads nearly every expert.
5. **Write the mixture step model with the layout's terms**: dense and
   distinct-expert weight bytes, cache bytes per token per GPU, active
   arithmetic and the collective time from the fitted link; `MoEServeStepModel`
   for the experts and `ServeStepModel.with_tp(t, link)` for the tensor
   degree.
6. **Record the routing on real text before the straggler analysis** (top-$k$
   expert ids per token and layer on named domains); report the distinct
   experts and the straggler factor per layer, and compare hot-expert
   replication with the uniform formula. Uniform routing underestimates the
   imbalance.
7. **Write the predictions cell before loading any log**: the predicted
   ordering of the layouts at low and high load, committed with the notebook,
   and score the prediction right or wrong per layout with the reason after the
   logs are read.
8. **Compare layouts on the throughput-latency plane or at equal fractions of
   each layout's own saturation**: a closed-loop saturation probe before the
   open-loop sweep, loads bracketing saturation, objectives scaled from idle
   probes, one repeated load for the spread, and goodput per GPU at three
   objective scales.
9. **Print the engine's reported capacity against the configuration
   prediction** and flag a discrepancy; keep the node's BF16-only constraint
   and the pinned engine version's expert-parallel and data-parallel flags in
   the artifact, and record `nvidia-smi topo -m`.
10. **State the limits of the layout claim**: one node, the model family, the
    recorded text domains, the dummy steps and tile inefficiencies the fitted
    model omits; the sign at the node's GPU and expert counts is reported as
    measured, and cross-node layouts and adaptive reconfiguration are named as
    open.

### What the Section Establishes <a id="dist-closing" name="dist-closing"></a>

Serving differs from training in its collectives and its objective: a decode
step has no backward pass or optimizer state, moves $b \times d$ activations,
and is judged on a latency percentile, so the collective's $\alpha$ matters as
much as its bandwidth and a 48-layer model pays 96 all-reduces or all-to-alls
per step. Tensor parallelism splits each layer's weights and pays two
all-reduces per layer — $8 d (t - 1)/t$ bytes per rank per token per layer and
$8 d (t - 1)$ in aggregate (14,336 and 114,688 bytes for $d = 2{,}048$, $t =
8$) — and replicates the cache when its degree exceeds the key–value heads:
$k\_{\text{KV}}/\min(t, H\_{kv})$ per GPU and a replication factor
$t/\min(t, H\_{kv})$, so Qwen3-30B-A3B's four heads make the 8-way split
store every head twice. Expert parallelism keeps each rank's requests and
cache local and shares the experts, with dispatch and combine deduplicating
destinations: $(e - 1)p$ remote destinations with
$p = 1 - \binom{E - E/e}{k}/\binom{E}{k}$ (4.67 for $E = 128$, $k = 8$, $e =
8$) and $4 d (e - 1)p \approx 38$ KB per token per layer, a third of the
tensor split's aggregate. A mixture's decode step is not cheap at moderate
batch: the distinct experts are $D(n) = E(1 - (1 - k/E)^n)$ — 82 of 128 at
$n = 16$ — and the experts reach the ridge at $n^\ast \approx (E/k)(P/\beta)
\approx 3{,}210$ tokens on the A100, which is why wide expert parallelism
exists; the recorded routing shows the straggler factor
$1 + z\_e\sqrt{(e - 1)/(nk)}$ and hot-expert replication lowers it at the
price of replicated memory. The layout capacity table shows the replica
infeasible, the tensor groups trading weights per GPU against cache capacity,
and the expert-parallel layout holding the largest total cache on the node;
`MoEServeStepModel` prices a layout's weight reads, distinct experts, cache
bytes and collective time from the measured link rows, and the notebook
scores its predictions against the node's layouts — the tensor group fastest
at small batch when the all-reduce latency is small, the expert-parallel
layout overtaking past some load unless the straggler and all-to-all latency
erase the gain. Whether prefill and decode should share a layout is the next
section's question.

### Notation for This Section <a id="dist-notation" name="dist-notation"></a>

| symbol | meaning |
|---|---|
| $t$, $e$ | tensor-parallel degree; expert-parallel degree |
| $d$ | hidden width of an activation (2,048 in the worked case) |
| $E$, $k$ | number of routed experts; top-$k$ experts per token |
| $H\_{kv}$ | key–value heads (4 for Qwen3-30B-A3B) |
| $k\_{\text{KV}}$, $k\_{\text{KV}}^{\text{gpu}}(t)$ | cache bytes per token; per GPU, $k\_{\text{KV}}/\min(t, H\_{kv})$ |
| $p$ | probability a given other rank is a remote destination |
| $D(n)$, $n^\ast$ | distinct experts at batch $n$; ridge batch $(E/k)(P/\beta)$ |
| $z\_e$ | expected maximum of $e$ standard normal variables (~1.42 at $e = 8$) |
| $\alpha$, $\beta$ | per-collective latency and bandwidth of the link |
| $W\_{\text{dense}}$, $W\_{\text{exp}}$ | dense weight bytes; total expert weight bytes |

### Reading the Section's Claims <a id="dist-reading" name="dist-reading"></a>

The section makes four kinds of statements. The **identities and derivations**
— the tensor traffic $8 d (t - 1)/t$ per rank and $8 d (t - 1)$ aggregate, the
KV-head replication $k\_{\text{KV}}/\min(t, H\_{kv})$ with factor
$t/\min(t, H\_{kv})$, the expert-parallel destinations $(e - 1)p$ with
$p = 1 - \binom{E - E/e}{k}/\binom{E}{k}$ and $4 d (e - 1)p$ bytes, the
distinct experts $D(n) = E(1 - (1 - k/E)^n)$ and the 95% batches 46.4 and
94.4 tokens for $E = 128$ and $256$, the ridge batch
$n^\ast \approx (E/k)(P/\beta) = 3{,}210$ on the A100, and the straggler
factor $1 + z\_e\sqrt{(e - 1)/(nk)}$ — are derivations, and the worked cases
check them on numbers small enough to recompute. The **implementation checks**
— the capacity table from the configuration against each engine's reported
capacity, the routing recorded on real text, the fitted link rows refit by a
microbenchmark when missing, the predictions cell committed before the logs —
are exact where they can be and fail loudly. The **model claims** — the 8-way
tensor group's lowest time per token at small batch if the all-reduce latency
is small enough and the replicas' highest, the expert-parallel layout
overtaking in goodput per GPU past some load unless the straggler factor and
all-to-all latency erase the gain, and the prediction scoring right or wrong
per layout — are measured on the 8-GPU A100 node and the T2 pair under the
stated protocol, with the sign at 8 GPUs and 128 experts reported as measured
and the routing conclusions stated for the two text domains. The **directions
from the literature** — Efficiently Scaling Transformer Inference's analytical
sharded decode, DeepSeek-V3's prefill at EP32 and decode at EP320,
MegaScale-Infer's disaggregated expert parallelism, EPLB's hot-expert
replication and DeepEP's dispatch and combine — are stated where the
measurement agrees; the node's magnitudes are the notebook's and the host's.

### Summary <a id="summary-7" name="summary-7"></a>

- Serving differs from training: no backward pass or optimizer state, tiny
  $b \times d$ messages, and a latency-percentile objective, so the
  collective's $\alpha$ matters as much as its bandwidth; a 48-layer model
  issues 96 all-reduces or all-to-alls per decode step.
- Tensor parallelism splits each layer's weights with two all-reduces per
  layer: $8 d (t - 1)/t$ bytes per rank per token per layer and $8 d (t - 1)$
  in aggregate (14,336 and 114,688 bytes for $d = 2{,}048$, $t = 8$). Its
  cache is $k\_{\text{KV}}/\min(t, H\_{kv})$ per GPU with replication factor
  $t/\min(t, H\_{kv})$; Qwen3-30B-A3B's four heads make the 8-way split store
  every head twice.
- Expert parallelism keeps each rank's requests and cache local and shares
  the experts: $(e - 1)p$ remote destinations with
  $p = 1 - \binom{E - E/e}{k}/\binom{E}{k}$ (4.67 for $E = 128$, $k = 8$, $e =
  8$) and $4 d (e - 1)p \approx 38$ KB per token per layer, three times less
  than the tensor split's aggregate; dispatch deduplicates destinations.
- A mixture's decode step reads nearly every expert at moderate batch:
  $D(n) = E(1 - (1 - k/E)^n)$ is 82 of 128 at $n = 16$ and 95% is touched by
  46.4 tokens ($E = 128$) or 94.4 ($E = 256$); the ridge batch is
  $n^\ast \approx (E/k)(P/\beta) \approx 3{,}210$ tokens on the A100, which is
  why wide expert parallelism exists. The straggler factor is
  $1 + z\_e\sqrt{(e - 1)/(nk)}$; recorded routing shows the imbalance and
  hot-expert replication lowers it.
- Capacity per layout: the replica does not fit; 2-, 4- and 8-way tensor
  layouts and the 8-way data-parallel-attention expert-parallel layout differ
  by several times in cache capacity, the expert-parallel layout holding the
  largest total cache and the 8-way tensor split replicating the KV heads.
- `MoEServeStepModel` adds distinct-expert weight reads, per-GPU cache bytes
  and the link's collective time to 13.2's fitted step time;
  `ServeStepModel.with_tp(t, link)` prices a tensor degree; the notebook's
  predictions cell is committed before the logs and scored per layout.
- The notebook sweeps four 2-way tensor replicas, one 8-way tensor group and
  the 8-way expert-parallel layout on an 8-GPU A100 node, with the 4-way pair
  for its capacity line, a T2 pair checking Qwen3-1.7B's 2-way tensor
  penalty, and the recorded routing for the straggler factor; the closing
  question — prefill and decode sharing a layout — is 13.8's.

### Exercises <a id="exercises-7" name="exercises-7"></a>

1. **(check) Why the per-GPU cache is the same at 4-way and 8-way.** Explain
   why Qwen3-30B-A3B's per-GPU cache bytes per token are the same at 8-way
   and 4-way tensor parallelism, and compute the total cache capacity of each
   of the five layouts on the node.
1. **(derive) Distinct experts and the 95% batch.** Derive the expected
   distinct experts $D(n) = E(1 - (1 - k/E)^n)$ and the batch at which 95% of
   the experts are touched for $E = 128$ and $E = 256$ with $k = 8$.
1. **(derive) Node-limited routing.** Derive the dispatch volume under
   node-limited routing (at most $M$ of the $e$ ranks per token) against the
   unrestricted case, and say how the remote-destination count changes.
1. **(measure) The tensor crossover.** Measure the step time at batches 1 to
   256 for tensor degrees 2, 4 and 8, predict the batch at which the 8-way
   degree stops being fastest before the run, and compare.
1. **(measure) The straggler factor.** Measure the straggler factor per layer
   on the recorded routing and after replicating the two hottest experts, and
   compare with the uniform formula.
1. **(open) A cost model with dummy steps and tile efficiency.** Add the dummy
   steps of idle data-parallel ranks and the expert tile inefficiency to the
   mixture step model, re-rank the layouts against the measurements, and say
   which prediction changes.
1. **(check) Traffic of the two layouts.** For $d = 2{,}048$, $t = 8$ and
   $E = 128$, $k = 8$, $e = 8$, compute the tensor split's bytes per rank and
   aggregate per token per layer and the expert split's expected remote
   destinations and bytes per token per layer; say which is larger and by how
   much.
1. **(derive) The straggler factor.** Derive the straggler factor
   $1 + z\_e\sqrt{(e - 1)/(nk)}$ from the binomial assignment of $nk$ expert
   placements over $e$ ranks, and evaluate it at $n = 16$, $k = 8$, $e = 8$.

## Prefill and Decode Disaggregation <a id="sec_lm_disaggregation" name="sec_lm_disaggregation"></a>

The reader has 13.2's chunked prefill, which bounds the stall that a long
prompt causes but still spends decode steps on prompt tokens, and 13.7's
layouts, which were chosen for decode. The opening cell prints, for the Azure
code trace — long prompts, short outputs — the fraction of each colocated
step's time spent on prefill chunks and the tail time per token at a tight
objective, then the same with prefill on two GPUs and decode on six. The
prefill chunks of the colocated run take a large share of every step that
also has to decode, and the tail time per output token pays for it; the split
run's decode steps have no prompt tokens in them. What does disaggregation buy
and cost? The answer is the interference between the two phases and the
transfer of the cache between their pools, priced by the link. Which pool does
a cached prefix belong to? That is the placement and locality question the
section closes on.

### Interference and Resource Coupling <a id="pd-why" name="pd-why"></a>

Two arguments make disaggregation worth its cost, and they are different
arguments that are often conflated. The first is **interference**: in a
colocated engine every prompt chunk scheduled in a step lengthens every decode
row's step. The token budget of
[Continuous Batching and Chunked Prefill](#sec_lm_continuous_batching)
absorbs prefill tokens in the memory-bound decode step for free only up to the
free chunk $c\_\text{free} = P/\beta - n\_\text{dec}$; past it the step's
compute term grows with the chunk, and every decode row's inter-token latency
grows with it. That is 13.2's stall rate in another form: even with the free
chunk fully used, the remaining prompt tokens of a long prompt occupy decode
steps — the engine spends its decode steps on prefill work — and the tail time
per output token at a tight objective is set by the chunks that ride with it.
The code trace makes the interference visible: its prompts are long and its
outputs are short, so most tokens the colocated engine processes are prompt
tokens and the fraction of each step's time spent on prefill chunks is large.

The second argument is **resource coupling**: prefill and decode want
different resources and different layouts. Prefill processes a prompt of $n$
tokens in parallel, its matrix products have arithmetic intensity that grows
with $n$ up to the layer's width, and it runs on the compute roof of the
hardware chapter's [Training, Prefill and Decode Workloads](06_chapter_lm-05-hardware.md#subsec_lm_hw_decode_step);
it wants compute and, on a node, a high tensor degree that splits the long
matrix products across GPUs. Decode generates one token per step, reads the
weights and the cache at an intensity of about one operation per byte, and
runs on the memory roof; it wants cache capacity and a large batch, and its
step time is dominated by the bytes read, not the arithmetic. One layout
serves neither well: a tensor degree chosen for prefill's compute leaves the
decode pool's cache replicated (13.7's head-replication rule) and its
collectives' latency on every decode step; a layout chosen for decode's cache
capacity gives prefill's long prompt a batch of one. Disaggregation gives each
phase its own pool of GPUs — prefill's pools sized and laid out for compute,
decode's pools for cache and batch — with independent objectives: the prefill
pool is judged by time to first token, the decode pool by time per output
token, and the two no longer set each other's difficulty.

**DistServe** made the two-pool argument and the goodput-optimal split;
**Splitwise** split the phases across machines over a fast backplane;
**Mooncake** is the cache-centric production scheduler where the prefill and
decode pools share a global cache store and a scheduler that knows where the
blocks are. The section's node is the single-node reduction: pools of 2-way
tensor groups on the eight A100s of 13.7, a colocated layout of four replicas
of 2-way groups against the three splits of those four groups into one, two
or three prefill groups and the rest decode. The transfer of a request's
cache from the prefill pool to the decode pool is the price of decoupling,
and the next two subsections price it.

The opening cell's two measurements are the interference argument in numbers.
On the Azure code trace — mean prompt long, mean output short — a colocated
2-way group's step is mostly prefill chunks: at the balanced steady state of
the fluid model the step carries $b n_{\text{in}}/m$ prefill tokens for every
$b$ decode rows, and when $n_{\text{in}}/m$ is large the chunk's compute term
$2 N (b n_{\text{in}}/m)/P_{\text{eff}}$ exceeds the decode rows' weight-read
time, so the fraction of the step spent on prefill chunks is large and every
decode row's inter-token latency carries it. At a tight time-per-token
objective the colocated tail crosses the objective; with the prefill on two
GPUs and the decode on six, the six decode GPUs have no chunks in their steps
and the tail time per token falls below the objective. The resource-coupling
argument explains why the split's layouts can differ: prefill's long matrix
products want the compute roof and a high tensor degree, decode's step reads
weights and cache and wants capacity and a lower degree; a colocated layout
must pick one degree for both, and disaggregation lets each pool pick its
own.

### The Costs: Moving the Cache <a id="pd-costs" name="pd-costs"></a>

The first cost is the transfer of the prompt's cache from the prefill pool to
the decode pool. A prompt of $n$ tokens leaves the prefill pool as $n k\_{\text{KV}}$ bytes of keys and values distributed over the prefill group's
ranks; the decode pool's group must receive its share, at the same logical
positions, before its first decode step can run. The transfer costs the
13.6 reload time $\alpha + n k\_{\text{KV}} / \beta\_{\text{link}}$ per
request's bytes, where $\beta\_{\text{link}}$ is the link between the pools —
NVLink or RDMA inside the node, a network between nodes — and $\alpha$ the
fixed latency of the connector and the copy. The transfer is **hidden** behind
the prefill when it is pipelined layer by layer: the thread of prompt tokens
through the model computes layer $l$ while layer $l - 1$'s cache moves, and
the exposed time is $\tau\_x + \max(0, T\_x - T\_{\text{pre}})$ with $\tau\_x =
T\_x/L$ the first layer's transfer and $T\_{\text{pre}}$ the prompt's prefill
time; it is hidden apart from the first layer's latency when
$\beta\_{\text{link}} \ge k\_{\text{KV}} P\_{\text{eff}} / (2N)$, the same
threshold as 13.6's reload, now applied per request. A link below the
threshold exposes the difference, and the worked case computes it for
Qwen3-30B-A3B's 4,096-token prompt over NVLink, a 100 Gb/s network and a
10 Gb/s network.

The second cost is that the weights are stored in both pools. A prefill pool
and a decode pool each hold the model's weights on their GPUs, so the decode
pool's GPU memory available for cache is what remains after its weights and
runtime reservation; the prefill pool's GPUs hold weights and transient
prefill activations but no long-lived cache. On the notebook's 8-GPU node a
2-way tensor group of Qwen3-30B-A3B holds 30.5 GB of weights per GPU and about
111,000 cache tokens per group — the spare memory after weights and runtime
overheads divided by the 49,152-byte per-token per-GPU cache — so a layout of
one prefill group and three decode groups has three groups' cache tokens where
the colocated four replicas have four, a quarter of the cache capacity spent
on the prefill pool's weights. That is the coupling's memory price: the
colocated layout lets every group serve both phases and share its cache
capacity, while the split gives up the prefill groups' cache capacity (beyond
the transient prompt) in exchange for removing the interference. If the
engine's reservations leave too little cache in a decode group, the notebook
moves its second pair to 4-way tensor groups and says so rather than
reporting a split it could not run.

The third cost is **pool imbalance and integer granularity**. The splits are
integer counts of pools over eight GPUs — one prefill group and three decode
groups, two and two, three and one — and a workload whose demand ratio falls
between two splits pays the nearest one's imbalance: the prefill pool idles
while the decode pool queues, or the decode pool's cache sits empty while
prefill is the bottleneck. The ratio of prompt to output work sets the
optimal split (below), and a trace's ratio moving over the day — or a
workload mixture of code and conversation — can make a fixed split the wrong
one for a pool's entire lifetime. The fourth cost is **lost prefix locality**:
a prefix cached in a prefill pool saves only prefill compute, and the request
still pays the hand-off to its decode pool; a prefix cached in a decode
replica saves the hand-off only if the router sends the request there, which
is 13.6's prefix-aware routing applied to the split system. Which pool a
prefix belongs to is the placement decision the closing question names: cache
it in the prefill pool and every request uses it before hand-off; cache it in
the decode pool where the requests are routed and the prefill is skipped
altogether; cache it in both and pay for two copies. The section measures the
split without a prefix cache and names the router's restoration as the open
exercise.

The costs are easiest to see against the node's four 2-way groups. In the
colocated layout all four groups hold cache; in the one-prefill-three-decode
split the prefill group's spare memory is transient prompt cache freed at
hand-off, so the long-lived cache capacity on the node falls from four
groups' worth to three — 111,000 tokens per group, about 333,000 against
444,000, a quarter less — while the weights are stored on all eight GPUs in
either layout. The two-two split spends half the node's weights on prefill
GPUs whose cache is transient. The transfer cost at a fast link is hidden
behind prefill; at a slow link it is exposed and its per-request time is
added to the time to first token. The split pays when the interference's tail
reduction exceeds the lost cache and the exposed transfer.

### The Transfer Path <a id="pd-transfer" name="pd-transfer"></a>

Moving a request's cache from one pool to another is a point-to-point transfer
of the blocks, and the path it takes decides the $\alpha$ and
$\beta\_{\text{link}}$ of the reload formula. A **GPU-to-GPU** path copies the
blocks directly over NVLink inside the node or over RDMA between nodes through
a transfer library — NIXL, Mooncake's Transfer Engine — with the completion
events the connector waits on; a **host-staged** path copies the blocks from
the prefill GPU to pinned host memory and from there to the decode GPU, paying
the host link twice and the driver's staging latency. The transfer library
abstracts the path, but the bandwidths differ by an order of magnitude: NVLink
inside the node is hundreds of GB/s each way, a 100 Gb/s network is 12.5 GB/s,
a 10 Gb/s network 1.25 GB/s, and a host-staged copy through one PCIe path is
slower than either production link. The section's T2 pair path uses
`d2l.handoff_kv(src, dst, seq_id, via='p2p')` over the NVLink bridge and again
`via='host'` through pinned memory; the host-staged path is the teaching
point of the pair's second measurement, not a statement about NVLink.

The engine's side of the transfer is a connector and a scheduler hook. The
prefill pool's engine finishes the prompt's prefill (or a chunked prefill's
last chunk) and hands the request's cache blocks to the connector, which
copies them to the decode pool: `PagedKV.adopt_prefix` installs the received
blocks at the same logical positions in the decode pool's table, and the
decode pool's scheduler admits the request through
`d2l.ContinuousScheduler.add(req, prefilled=True)` — the hook 13.2 defined for
a request whose prefill is already done — so its first step is a decode row at
the prompt's position. The request's slot in the decode pool is allocated, its
blocks are adopted, and its first token is sampled from the decode pool's
forward pass. The connector must preserve the block positions and the cache
values exactly, and a test compares the decode pool's first-token logits with a
colocated run under the deterministic contract; the transfer is measured under
load rather than at idle, because an idle transfer hides the queueing on the
link that a busy decode step's copies compete with.

The path also decides the pipelining. A layer-wise transfer needs the prefill
pool to expose each layer's blocks as they are computed — a layer-wise
connector or a streaming transfer before the next layer's prefill — and the
decode pool to receive them in the same order; with a whole-request transfer
after the last layer, the transfer is serialized after the prefill and its
exposed time is the full $T\_x$. The section's model prices the pipelined
path, and the T2 pair measures the exposed transfer of the two paths; the
whole-request transfer's exposure is the worst case the pipelined path
improves on.

In production the transfer is a library operation rather than a hand-written
copy loop. NIXL registers the blocks' memory regions with the NIC or NVLink
and posts one-sided reads or writes between the pools, with completion events
the connector waits on; Mooncake's Transfer Engine does the same across RDMA,
NVLink and host memory. The engine's connector batches the transfers of the
requests admitted in a step, overlaps them with the pool's other work on a
separate stream, and records the per-request bytes and exposed time; vLLM's
disaggregated prefill and SGLang's PD disaggregation expose the hand-off as a
connector against these backends. Host-staged copies through pinned memory are
the fallback when no direct path is available and are the slower row the T2
pair measures.

### A Fluid Model of Capacity <a id="pd-model" name="pd-model"></a>

The fluid model asks what request rate each layout can carry at a stated
objective, and the answer decides the split. Consider a workload with mean
prompt length $n\_{\text{in}}$ and mean output length $m$ tokens. A
**colocated** group with $b$ decode rows runs a step whose decode rows are $b$
and whose prefill chunks carry $b n\_{\text{in}}/m$ tokens per step in steady
state — every $m$ decode steps a request completes and a new request's
$n\_{\text{in}}$ prompt tokens must be prefilled, so the prefill tokens per
step are $b n\_{\text{in}}/m$ — and its step time is the fitted
$t\_s(b, b n\_{\text{in}}/m)$ of 13.2's `ServeStepModel`. The colocated
group's capacity in requests per second is

$$\lambda\_{\text{col}} = \frac{b^\ast}{m\\, t\_s(b^\ast, b^\ast n\_{\text{in}}/m)},$$

at the largest feasible $b^\ast$ — the batch where the cache capacity, the
token budget or the per-output-token objective stops the fit. The numerator
$b^\ast$ is the number of requests completing per $b^\ast$ decode steps over
$m$ tokens of each, so the rate is $b^\ast/(m t\_s)$. **Disaggregated**, the
prefill pool of $n\_p$ GPUs serves each request's prompt in time
$\tau\_p$, and with an objective allowing the pool utilization
$\rho\_{\max}$ its capacity is $n\_p \rho\_{\max} / \tau\_p$ requests per
second; the decode pool of $n\_d$ GPUs, each with $b\_d$ rows and step time
$t\_{\text{dec}}(b\_d)$ (no prefill tokens in the step), completes
$b\_d/(m t\_{\text{dec}}(b\_d))$ requests per second per GPU. The
disaggregated capacity is

$$\lambda\_{\text{dis}} = \min\left(\frac{n\_p \rho\_{\max}}{\tau\_p},\\; \frac{n\_d b\_d}{m\\, t\_{\text{dec}}(b\_d)}\right)$$

over integer splits $n\_p + n\_d = 8$, and the objective is goodput per GPU,
$\lambda/8$. The two terms of the minimum are the two pools' capacities: the
prefill pool caps the rate when prompts are long, the decode pool when
outputs are long or the cache is full. The split that maximizes the minimum
is the balanced one, and the optimal ratio of prefill to decode GPUs follows
from equating the two terms.

The model has two limits that tell the story. In the **compute-bound limit**,
the colocated step's prefill chunks and decode rows share the same compute
roof and no chunk is wasted on the decode objective — the objective is loose
enough that the colocated step's time is acceptable — then colocation and
disaggregation have the same total arithmetic and the same total weight reads,
so disaggregation can only add the transfer cost and can never beat
colocation: the fluid model's colocated capacity equals the disaggregated
one at the balanced split when the split's pools each reach the same total
utilization. In the **tight time-per-token limit**, the colocated step's
chunks lengthen the decode rows' inter-token latency past the objective while
a dedicated decode pool has no chunks in its steps and meets it; disaggregation
can bid more decode rows per GPU at that objective, and the condition on the
time-per-token objective under which it wins is exactly that the colocated
step's chunk term pushes its tail past what the decode pool's clean step
meets. The crossover map of [The Crossover Map](#pd-crossover) plots the two
regions against the prompt-to-output ratio and the objective's tightness, and
the notebook's predictions cell runs the fluid model and `d2l.ClusterSim` —
each replica a 13.2 scheduler over `SimExecutor`, with `d2l.kv_transfer_time`
on the measured link — over the map before the logs are loaded.

A worked split makes the minimization concrete. Take four 2-way groups; on a
prompt-heavy trace suppose a colocated group's capacity at the objective is 5
requests per second, a prefill-only group serves 13 requests per second (its
prompts in 0.14 s each at the allowed utilization) and a decode-only group
serves 40 requests per second. Over splits $n_p + n_d = 4$: one prefill and
three decode gives $\min(13, 120) = 13$; two and two gives
$\min(26, 80) = 26$; three prefill and one decode gives
$\min(39, 40) = 39$ requests per second. The balanced split is three prefill
groups and one decode group at 39 requests per second against the colocated
layout's four groups at $4 \times 5 = 20$: the prompt-heavy trace's ratio
pushes the split to the prefill side, and the maximization finds it without
searching every load. On a decode-heavy trace the same arithmetic moves the
balanced split to one prefill and three decode, and on a loose objective the
colocated group's 5 rises toward the disaggregated capacity until the split
stops winning.

### The Prefill-to-Decode GPU Ratio <a id="pd-ratio" name="pd-ratio"></a>

The ratio of prefill to decode GPUs is set by the trace's prompt and output
lengths and the two pools' step times. Equating the prefill pool's rate
$n\_p \rho\_{\max}/\tau\_p$ with the decode pool's
$n\_d b\_d/(m t\_{\text{dec}}(b\_d))$ gives

$$\frac{n\_p}{n\_d} = \frac{\tau\_p\\, b\_d}{\rho\_{\max}\\, m\\, t\_{\text{dec}}(b\_d)}.$$

The ratio grows with the prefill time per request $\tau\_p$ — longer prompts
want more prefill GPUs — and falls with the output length $m$ — longer
outputs want more decode GPUs — and with the decode step time
$t\_{\text{dec}}(b\_d)$. A prompt-heavy trace such as the Azure code trace,
whose mean prompt is long against a short output, has $\tau\_p$ large and $m$
small, so the ratio is large: prefill wants two or more of the four groups,
and the one-prefill-three-decode split leaves the prefill pool the
bottleneck. A conversation trace with short prompts and longer outputs moves
the ratio toward decode: one prefill group and three decode groups is the
balanced split there. Reasoning workloads with long outputs — the
chain-of-thought traces of 13.1's Mooncake excerpt statistics — shift the
ratio further toward the decode pool, because each request spends many more
decode steps than its prompt's prefill time. Agent workloads with repeated
prefixes shift the other way: when the prefix cache hits, the effective
prompt $n\_{\text{in}}$ shrinks to the uncached suffix, $\tau\_p$ falls, and
the prefill pool's share of GPUs shrinks — which is why the cached prefix's
placement matters to the ratio, and why 13.6's cache-aware router and the
prefix cache are the disaggregation's companions. These two shifts are
discussed from the Mooncake trace statistics, not from a new run.

The shift is quantitative in the formula. If a prefix cache hits $h$ of the
$n_{\text{in}}$ prompt tokens on every request, the prefill time $\tau_p$
falls to about $\tau_p(1 - h)$ and the ratio $n_p/n_d$ falls by the same
factor; an agent excerpt's hits near the whole prompt can shrink the prefill
pool's share by an order of magnitude, which is why repeated-prefix workloads
move the balanced split toward decode even though their prompts are long. A
reasoning workload whose mean output is ten times a chat trace's divides the
ratio by ten, because the decode pool's $m$ in the denominator grows; both
shifts are read from the Mooncake trace statistics — the tool-and-agent
excerpt's reuse structure and the reasoning trace's output lengths — and the
formula says which pool absorbs them.

### What the Notebook Measures <a id="pd-notebook" name="pd-notebook"></a>

The notebook asks where the crossover between colocated and disaggregated
serving lies in prompt-to-output ratio and objective tightness, and whether
the fluid model predicts it. The T3 run is the node of 13.7 — eight A100
40 GB GPUs — with vLLM and NIXL transfer over the node's links; the colocated
layout is four replicas of 2-way tensor parallelism, and the splits are one
prefill and three decode groups, two and two, and three and one, all 2-way
groups. The workloads are the Azure conversation trace and the Azure code
trace; loads run from 0.5 to 1.3 of saturation for 60 seconds plus a drain,
the objectives are scaled from idle probes, and goodput is recomputed offline
at three objective scales from the recorded per-request latencies. The
predictions cell runs the fluid model and `d2l.ClusterSim` — the colocated
layout and the three splits, each replica a 13.2 scheduler over `SimExecutor`,
with `d2l.kv_transfer_time` on the measured link — over a grid of
prompt-to-output ratios and objective scales before the logs are loaded, and
the resulting crossover map is committed.

The T2 pair runs Qwen3-0.6B on `PagedKV` with 13.2's scheduler: one colocated
GPU against one prefill GPU and one decode GPU, the hand-off through
`d2l.handoff_kv(via='p2p')` over the NVLink bridge and again `via='host'`
through pinned memory, at four loads on the clipped Azure code trace, with the
exposed transfer of the two paths measured. The T1 analysis replays the
committed pair rows and the hardware chapter's link rows through
`ClusterSim`; only the colocated side and the host-staged copy (both pools on
one device) run live, and the notebook says plainly that no live split was
measured on this hardware. The analysis on the committed logs draws the curves
per configuration and workload, places the measured points on the crossover
map, and calibrates the fluid model's colocated rows to predict the
disaggregated rows with its error reported.

The claims that survive the noise are three. Disaggregation beats the colocated
layout when the time-per-token objective is tight and prompts are long against
outputs — the code trace — and loses or ties when the objective is loose or
the split is unbalanced — the conversation trace — with the crossover where
the map puts it within the fluid model's stated error; one repeated run per
configuration gives the spread. The transfer over NVLink is hidden and its
exposed cost appears only on the host-staged path, measured on the pair. And
gains at eight GPUs may be small or negative — the crossovers, not peak
ratios, are the deliverable. The reused pieces are `d2l.kv_transfer_time` and
`d2l.ReplicaRouter` of 13.6, `d2l.ContinuousScheduler.add(req,
prefilled=True)`, `d2l.ServeStepModel` and `d2l.SimExecutor` of 13.2,
`d2l.PagedKV` of 13.3, `d2l.MoEServeStepModel` and the layout rows of 13.7,
`d2l.launch` of 6.1, and the hardware chapter's link rows.

<!-- Figure slot: fig_lm_pd_pools: one request across the prefill pool, the link and the decode pool, with the layer-wise transfer overlapping the prefill. -->
<!-- Figure slot: fig_lm_pd_curves: tail time to first token, tail time per token and goodput per GPU against offered load for colocated and the three splits on both workloads. -->
<!-- Figure slot: fig_lm_pd_crossover: the crossover map with measured points coloured by the winner. -->

### Exposed Transfer Time and Pipelining <a id="pd-derivation" name="pd-derivation"></a>

With $L$ layers, let the cache of an $n$-token prompt be $T\_x = n
k\_{\text{KV}} / \beta\_{\text{link}}$ seconds of transfer at the link's
bandwidth, and let the prompt's prefill time be $T\_{\text{pre}}$. If the
transfer is pipelined layer by layer — layer $l$'s $T\_x/L$ seconds of bytes
move while layer $l + 1$'s prefill computes — the exposed time of the
hand-off is the first layer's transfer plus whatever of the total transfer
exceeds the prefill that can hide it:

$$T\_{\text{exposed}} = \tau\_x + \max\left(0,\\; T\_x - T\_{\text{pre}}\right),
\qquad \tau\_x = \frac{T\_x}{L}.$$

When $T\_x \le T\_{\text{pre}}$ the transfer is hidden apart from the first
layer's latency $\tau\_x$; when $T\_x \gt T\_{\text{pre}}$ the exposure is
$\tau\_x + T\_x - T\_{\text{pre}}$. The prefill time of the $n$ tokens is
about $2 N n / P\_{\text{eff}}$ at the fitted arithmetic rate (the attention's
$O(n^2)$ term is in the fitted rate or left to first order), so the
hidden condition $T\_x \le T\_{\text{pre}}$ is

$$\frac{n k\_{\text{KV}}}{\beta\_{\text{link}}} \le \frac{2 N n}{P\_{\text{eff}}}
\quad\Longleftrightarrow\quad
\beta\_{\text{link}} \ge \frac{k\_{\text{KV}} P\_{\text{eff}}}{2 N},$$

which is 13.6's reload threshold restated per request, the $n$ cancelling.
The threshold is the same because the comparison is the same — moving bytes
against recomputing (here, against the prefill that can overlap the move) —
and the fixed first-layer latency $\tau\_x$ is the price the pipelined path
still pays when the link is fast.

For the 4,096-token prompt of Qwen3-30B-A3B, the cache is $4{,}096 \times
98{,}304 = 402.7$ MB (about 403 MB) and the prefill takes about 0.14 s at
half the A100's peak arithmetic. Over NVLink at hundreds of GB/s the transfer
is under a millisecond — hidden apart from $\tau\_x$, which at 48 layers is
under 20 µs if the link is 450 GB/s. Over a 100 Gb/s network at 12.5 GB/s the
transfer is $402.7\\,\text{MB}/12.5\\,\text{GB/s} = 32.2$ ms, below the 140 ms
prefill, hidden. Over a 10 Gb/s network at 1.25 GB/s the transfer is 322 ms,
above the prefill by $322 - 140 = 182$ ms, exposed by about 0.18 s plus the
first layer's $\tau\_x = 6.7$ ms. The three links are the worked case's
table, and the threshold $\beta^\ast = k\_{\text{KV}} P\_{\text{eff}}/(2N)$
sorts them without computing each: a link above the threshold hides the
transfer behind the prefill, a link below it exposes the difference.

The fluid model's two limits follow from the colocated and disaggregated
capacities. The **compute-bound limit** is the case where the colocated step's
prefill chunks and decode rows together reach the same compute roof as the
disaggregated pools' combined compute, with no objective forcing a smaller
batch in the colocated pool: then the total arithmetic and weight reads are
the same, disaggregation adds only the transfer, and
$\lambda\_{\text{col}} \ge \lambda\_{\text{dis}}$ for every split. The
condition on the time-per-token objective for disaggregation to win is that
the colocated step's chunk term makes its tail exceed the objective while the
decode pool's chunk-free step meets it: the colocated step time
$t\_s(b, b n\_{\text{in}}/m)$ is larger than $t\_{\text{dec}}(b\_d)$ by the
chunk's compute term (or by the chunk that would not fit the free chunk), and
the objective lies between the two. The tighter the time-per-token objective
and the longer the prompts against the outputs, the larger the region where
the decode pool's clean step wins; the looser the objective, the more the
colocated pool's shared weight reads win, because the split pays for the
weights twice. The crossover map measures the boundary and labels the winner
on each side.

### The Crossover Map <a id="pd-crossover" name="pd-crossover"></a>

The crossover map has the prompt-to-output ratio $n\_{\text{in}}/m$ on one
axis and the tightness of the time-per-token objective — the objective's
scale, from loose to tight — on the other. Each region is labelled by the
winner: colocated when the objective is loose or the prompt-to-output ratio is
small, disaggregated when the objective is tight and the prompts are long
against the outputs. The axes are not arbitrary. The prompt-to-output ratio
sets the prefill-to-decode ratio of [The Prefill-to-Decode GPU Ratio](#pd-ratio):
a large ratio wants a large prefill pool and makes the colocated step spend
much of its time on chunks, so the interference term that disaggregation
removes is large; a small ratio is decode-heavy and the colocated step's
chunks are minor while the split's duplicated weights and transfer cost are
paid all the same. The objective's tightness sets whether the colocated
step's chunk term crosses the limit: a loose time-per-token objective higher
than the colocated step's chunk-inflated tail lets colocation keep sharing
the weight reads; a tight one below the clean decode step's time makes the
colocated layout infeasible on the tail while the disaggregated decode pool
meets it. The fluid model's colocated and disaggregated capacities give each
grid point's winner before the run; the measured points are coloured by the
winner the logs show, and the model calibrated on the colocated rows predicts
the disaggregated rows with its error stated.

Reading the map is reading crossovers, not peak ratios. A single headline
ratio from DistServe's or Mooncake's deployment — "disaggregation gives N
times the goodput per GPU" — is not transferable: the result depends on the
objective and the prompt-to-output ratio, and a deployment with a loose
objective or a decode-heavy ratio can lose goodput to the split's duplicated
weights and transfer. The map's deliverable is the boundary and the measured
points on either side of it; a layout decision for a new trace places the
trace's $(n\_{\text{in}}/m$, objective$)$ point on the map and picks the side
it falls on, and the section's claim is that the crossover is where the map
puts it within the model's error.

The boundary is a curve rather than a line, and either axis can move a point
across it. A code trace at a loose objective ties or favors colocation,
because the colocated pools share the weight reads and the objective does not
need the clean decode step; a conversation trace at a tight objective can
still favor disaggregation if its prompts are long enough against its outputs
for the chunk term to exceed the tight limit. The measured points sit in the
ratio range of the two Azure traces; the fluid model fills the grid between
them, and the claim is the boundary's position within the model's stated
error, not a single ratio.

### Worked Cases: A 4,096-Token Prompt over Three Links and the Hand-Off <a id="pd-worked" name="pd-worked"></a>

**A 4,096-token prompt over three links.** The prompt's cache of
Qwen3-30B-A3B is $4{,}096 \times 98{,}304 = 402{,}653{,}184$ bytes, 402.7 MB;
its prefill is about 0.14 s at half the A100's peak. Over NVLink at roughly
450 GB/s the transfer is $402.7\\,\text{MB}/450\\,\text{GB/s} = 0.89$ ms, and the
pipelined first layer's $\tau\_x$ is $0.89/48 = 18.6$ µs: the transfer is
hidden and the hand-off pays only the first layer's latency. Over a 100 Gb/s
network at 12.5 GB/s the transfer is 32.2 ms, below the 140 ms prefill: hidden
apart from $\tau\_x = 0.67$ ms. Over a 10 Gb/s network at 1.25 GB/s the
transfer is 322.1 ms, above the prefill by 182 ms and exposed by about 0.18 s;
the pipelined first layer is $\tau\_x = 6.7$ ms, so the total exposure is
about 189 ms. The threshold $\beta^\ast = k\_{\text{KV}} P\_{\text{eff}}/(2N)$
puts NVLink and the 100 Gb/s network above it and the 10 Gb/s network below,
which is the same ordering the times show.

**The prefill-to-decode ratio of the two traces.** Suppose the code trace has
mean prompt $n\_{\text{in}} = 2{,}048$ tokens and mean output $m = 32$ tokens,
and the conversation trace $n\_{\text{in}} = 256$ and $m = 128$. With the
prefill time per request $\tau\_p$ growing with $n\_{\text{in}}$, a decode
step time $t\_{\text{dec}}$ independent of $m$, and the same $b\_d$ and
$\rho\_{\max}$ for both pools, the ratio formula
$n\_p/n\_d = \tau\_p b\_d/(\rho\_{\max} m t\_{\text{dec}}(b\_d))$ scales as
$n\_{\text{in}}/m$: the code trace's ratio is $2{,}048/32 = 64$, the
conversation trace's $256/128 = 2$, a factor of 32 in the desired prefill
share. On the node's four groups that is the difference between the code
trace's balanced split being two or three prefill groups to one decode
(prefill-heavy, by the formula) and the conversation trace's being one prefill
group to three decode — the code trace wants the P2+D2 or P3+D1 side and the
conversation trace P1+D3. The exact integer split is the one that maximizes
the minimum of the two pools' capacities; the ratio says which side of the
integer grid the trace sits on.

**The transfer's exposed and hidden costs.** For Qwen3-0.6B's T2 pair with a
clipped code-trace prompt of, say, 512 tokens, the cache is
$512 \times 114{,}688 = 58.7$ MB. Over the pair's NVLink bridge at hundreds
of GB/s the transfer is a fraction of a millisecond, hidden behind the
prompt's prefill of $2 \times 0.44 \times 10^9 \times 512 / 80 \times 10^{12}
= 5.6$ ms; the host-staged path through pinned memory at the box's host link
of about 25 GB/s pays two copies of $58.7/25 = 2.35$ ms — about 4.7 ms plus
the staging latency — against the 5.6 ms prefill, and the measured exposed
transfer of the two paths is the difference the notebook reports. The
host-staged path is slower than any production link, which is why the pair's
second path is the teaching point and not a statement about NVLink.

**Which pool holds a 512-token prefix.** For Qwen3-30B-A3B a 512-token prefix
is $512 \times 98{,}304 = 50.3$ MB of cache and, at the 4,096-token prompt's
0.14 s prefill scaling linearly, about 17.5 ms of prefill. Over a 100 Gb/s
network the hand-off of the 50.3 MB is 4.0 ms; over a 10 Gb/s network it is
40.3 ms, longer than the prefill it accompanies. A prefix cached in the
prefill pool skips the 17.5 ms prefill but still pays the hand-off; a prefix
cached in the decode replica the request is routed to skips both the prefill
and the hand-off, and on the 10 Gb/s link the hand-off saved is larger than
the prefill saved. That is the placement rule the closing question asks: a
prefix belongs in the decode pool whose replica the router will send the
request to when the link is slow, and in the prefill pool when the link is
fast and every request benefits from the shared prefill.

### The Evaluation Protocol and Artifacts <a id="pd-protocol" name="pd-protocol"></a>

The protocol fixes the node, the engine and the order of prediction. The T3
run is the 8-GPU A100 40 GB node of 13.7, with vLLM at its pinned version and
NIXL transfer over the node's links; the link rows are the hardware chapter's
`alpha_beta.json` and the topology is recorded with `nvidia-smi topo -m`. The
layouts are the colocated four replicas of 2-way tensor parallelism and the
three splits of one, two and three prefill groups with the rest decode, all
2-way groups; if the engine's reservations leave too little decode cache the
second pair moves to 4-way groups and the notebook says so. The workloads are
the Azure conversation and code traces with outputs clipped, the loads run
from 0.5 to 1.3 of each layout's saturation for 60 seconds plus a drain, the
objectives are scaled from idle probes, and goodput is recomputed offline at
three objective scales. The predictions cell — the fluid model and
`ClusterSim` over the prompt-to-output-ratio and objective-scale grid — is
committed before any log is loaded, and the measured points on the map are
coloured by the winner the logs show.

The transfer is measured under load rather than at idle, because an idle
transfer hides the queueing on the link that a busy step's copies compete
with. The T2 pair runs Qwen3-0.6B on `PagedKV` with 13.2's scheduler, one
colocated GPU against one prefill GPU and one decode GPU, hand-off through
`d2l.handoff_kv(via='p2p')` over the NVLink bridge and `via='host'` through
pinned memory, at four loads on the clipped Azure code trace, with the exposed
transfer of the two paths measured. The T1 analysis replays the committed pair
rows and link rows through `ClusterSim`; only the colocated side and the
host-staged copy (both pools on one device) run live, and the notebook states
that no live split was measured on this hardware. NIXL on NVLink inside the
node and the engine's connector are verified at the pinned versions; the
fallback is UCX over shared memory or SGLang's disaggregation mode, and the
artifact records which path was used.

The artifacts are the disaggregation rows of `lm-serving-t3-logs` (one row
per layout, workload, load and objective scale with time to first token, time
per token, goodput per GPU and the intervals), the hand-off rows of
`lm-serving-t2pair-logs`, the committed crossover map, and the calibrated
model JSON with the fluid model's error on the disaggregated rows. A
prediction is scored right or wrong per point with the reason; a live point
outside the simulator's seed band widened by 15% is flagged; and the
configuration, workloads, objectives and link rows are recorded so a figure
and a table row trace to the same entry.

The T3 procedure budgets about 85 to 100 minutes on the node: the engine
starts and the layouts' idle probes take a few minutes, the closed-loop
saturation probe about a minute and a half per layout, and five open-loop
loads per layout at roughly a minute and a quarter each with one repeated
middle load; a dry run calibrates the plan, and if the run would exceed two
hours the procedure drops one load per layout and says so. The T2 pair's
procedure is the shorter four-load run of the two hand-off paths. The
predictions cell is written and committed before either run; the scoring
after the logs reports, for each point on the map, whether the fluid model's
winner agreed with the measured winner and, when it did not, which model term
— the colocated step's chunk term, the transfer's exposure, the duplicated
weights or the integer split — accounts for the difference.

### Related Methods and Contrasts <a id="pd-relations" name="pd-relations"></a>

**DistServe** is the disaggregation paper whose two-pool argument,
goodput-optimal split and independent objectives the section restates;
**Splitwise** splits prefill and decode across machines over a fast
backplane, with the phase-change machines and the interconnect as the
one-difference relative; **Mooncake** is the cache-centric production
scheduler where the prefill and decode pools share a global cache store and
the scheduler places work by cache locality — the section's placement
question at production scale. **MegaScale-Infer** is the mixture-specific
relative: attention and experts on separate GPU groups, which is
disaggregation inside a mixture model rather than between prefill and decode.
The transfer paths are **NIXL**, **Mooncake's Transfer Engine**, NVIDIA
Dynamo's disaggregated serving and vLLM's disaggregated prefilling and
SGLang's PD disaggregation, with their Mooncake and NIXL backends; the LMSYS
DeepSeek deployment write-up and the CMU 11-868 disaggregated prefill and
decode lecture give the production and lecture forms.

The rest of the chapter is the section's neighbourhood. The hardware
chapter's [Training, Prefill and Decode Workloads](06_chapter_lm-05-hardware.md#subsec_lm_hw_decode_step)
and [The Throughput-Interactivity Frontier](06_chapter_lm-05-hardware.md#subsec_lm_hw_frontier)
give the two phases' roofs and the frontier; the chunked prefill and the
token budget are
[Continuous Batching and Chunked Prefill](#sec_lm_continuous_batching)'s;
the reload bound, the tier ladder and the prefix-aware router are
[KV-Cache Offload, Stores and Prefix-Aware Routing](#sec_lm_kv_stores)'s;
the layouts the pools are built from are
[Tensor and Expert Parallelism for Serving](#sec_lm_distributed_serving)'s;
the blocks that move are
[Paged KV Memory](#sec_lm_paged_kv)'s;
the scheduler hook `add(req, prefilled=True)` and the step model are
13.2's; the objectives and the goodput curves are 13.1's; the cache that a
prefix may belong to either pool is
[Prefix Caching and Shared-Prefix Workloads](#sec_lm_prefix_caching)'s;
the overload and migration policies are
[Scheduling under Overload](#sec_lm_overload_scheduling)'s;
and **How To Scale Your Model**'s inference chapter gives the sharded-decode
algebra the fluid model reuses. The appendix's
[Model Serving](37_chapter_appendix-tools-for-deep-learning.md#sec_model_serving)
is where the engine landscape and the client's view of a disaggregated server
belong.

### Limits of the Evidence <a id="pd-limits" name="pd-limits"></a>

The evidence is one node, two traces and one pair. The T3 node is eight A100
40 GB GPUs in the BF16-only configuration of 13.7, with the 2-way tensor
groups and the pinned vLLM and NIXL versions; another node's NVLink topology,
another engine's connector or larger tensor groups change the transfer's
$\alpha$ and $\beta$ and the split's capacity, and the fluid model's
coefficients are the fitted ones. The workloads are the Azure conversation and
code traces with outputs clipped; reasoning workloads with long outputs and
agent workloads with repeated prefixes are discussed from the Mooncake trace
statistics, not from a new run, so the shifts they cause to the
prefill-to-decode ratio are predictions of the formula rather than
measurements. The objectives are scaled from idle probes and goodput is
recomputed offline at three scales; a different scaling moves the crossover
map's boundary.

The T2 pair is Qwen3-0.6B on `PagedKV` with 13.2's scheduler, not the 30B
mixture on the node; the pair's hand-off rows are committed and replayed by
`ClusterSim`, and the notebook's live cells are the colocated side and the
host-staged copy on one device — no live split was measured on this hardware,
and the notebook says so. The host-staged path is slower than any production
link and is the pair's teaching point, not a statement about NVLink; the
NVLink path's exposed cost is hidden behind prefill in the model and measured
on the pair under load, because an idle transfer hides the link's queueing.
The fluid model is a steady-state model with mean lengths and a single class;
its error on the disaggregated rows is reported against the logs, and the
claims are the crossovers and their order, not peak predictors. Gains at eight
GPUs may be small or negative, and the crossovers are the deliverable; the
weights stored in both pools shrink the decode pool's cache, the integer
splits on four groups are coarse, and a single headline ratio from another
deployment is not transferable. Finally, gains from the cache prefix's
placement across the pools are the open exercise; the notebook measures the
split without a prefix cache and names the router's restoration.

### Open Questions <a id="pd-open" name="pd-open"></a>

**A router for the split system.** A request arriving at a disaggregated
deployment could go to the prefill pool for its prompt's prefill and then to
a decode pool, or go directly to a decode replica that already holds its
prefix and skip the prefill altogether. A router that sends a request to the
prefill pool only when its prefix is not already cached in a decode replica
— with 13.6's cache-aware placement and the decode replicas' hit counters —
would save the prefill and the hand-off on hits; the saved prefill and the
hit rate on the Mooncake agent excerpt are the open exercise, and the
placement question "which pool does a cached prefix belong to" is its design
decision.

**Crossovers for more workloads and scales.** The crossover map is measured
on two Azure traces and a grid of objective scales on one node; reasoning
workloads with long outputs, agent workloads with repeated prefixes,
multi-tenant mixes and larger clusters move both the prompt-to-output ratio
and the split's granularity. A deployment that predicts its own crossover
from a trace's prompt-output distribution and its objective would use the
fluid model with fitted coefficients and a larger split space; the model's
error on the two traces is the section's evidence, and its extrapolation to
other traces is open.

**Heterogeneous pools.** The section's pools are the same A100s with the same
2-way tensor groups; prefill wants compute and decode wants cache capacity, so
a deployment could put prefill on compute-heavy GPUs and decode on
memory-heavy ones, or use different tensor degrees in the two pools — the
measurement of time to first token under 2-way against 4-way tensor
parallelism in the prefill pool at a fixed decode pool is the exercise. How
the split, the tensor degrees and the hardware choices trade against the
transfer and the integer granularity is the heterogeneous-pool design problem
Splitwise and DistServe each address from one side.

**Disaggregation inside the model.** MegaScale-Infer separates attention and
experts onto different GPU groups rather than prefill and decode; the two
disaggregations can compose — a prefill pool of expert-parallel attention and
a decode pool of attention-expert split — and the mixture's distinct-expert
reads and the cache's attention heads then live in different pools. The
section's fluid model is for dense pools; how its two limits and the
prefill-to-decode ratio extend to the mixture's expert groups and the
disaggregated expert parallelism, and what the transfer path moves when the
decode pool holds only experts, is open.

**Cache ownership and locality across pools.** A prefix cached in the prefill
pool saves every request's prefill but not the hand-off; a prefix cached in a
decode replica saves both only for requests routed to it; a global store makes
any pool able to fetch it at the network cost. The ownership rule, the
duplication budget and the eviction policy across the two pools' caches, and
how the router's placement and the scheduler's admission interact when a
prefix is in one pool and the load is in another, are the placement problem
the closing question leaves to a system that combines 13.4, 13.6 and this
section.

### A Checklist for Disaggregated Serving <a id="pd-checklist" name="pd-checklist"></a>

1. **Price the interference and the coupling first**: for each trace, the
   prompt-to-output ratio $n\_{\text{in}}/m$, the fraction of a colocated
   step's time spent on prefill chunks, and the tail time per token at the
   tight objective. Disaggregation is a candidate when the chunk term pushes
   the colocated tail past the objective and the prompts are long against the
   outputs.
2. **Compute the two pools' capacities and the split**: colocated
   $\lambda\_{\text{col}} = b^\ast/(m\\, t\_s(b^\ast, b^\ast n\_{\text{in}}/m))$,
   disaggregated
   $\lambda\_{\text{dis}} = \min(n\_p \rho\_{\max}/\tau\_p,\\; n\_d b\_d/(m
   t\_{\text{dec}}(b\_d)))$ over integer splits, goodput per GPU
   $\lambda/8$; choose the split that maximizes the minimum, and compute the
   prefill-to-decode ratio
   $n\_p/n\_d = \tau\_p b\_d/(\rho\_{\max} m t\_{\text{dec}}(b\_d))$.
3. **Price the transfer with the reload formula**: $T\_x = n k\_{\text{KV}} /
   \beta\_{\text{link}}$ against $T\_{\text{pre}} = 2 N n / P\_{\text{eff}}$;
   hidden when the link exceeds $\beta^\ast = k\_{\text{KV}} P\_{\text{eff}}
   /(2N)$, with exposed time $\tau\_x + \max(0, T\_x - T\_{\text{pre}})$ and
   $\tau\_x = T\_x/L$; measure the transfer under load, not at idle.
4. **Count the weights stored twice**: the prefill and decode pools each hold
   the model's weights, so the decode pool's cache capacity shrinks (a 2-way
   group holds 30.5 GB per GPU and about 111,000 cache tokens); if the
   reservations leave too little, change the group degree and say so.
5. **Keep the hand-off's positions and values exact**:
   `PagedKV.adopt_prefix` installs the received blocks at the same logical
   positions and `add(req, prefilled=True)` admits the request as already
   prefilled; test the first-token logits against a colocated run under the
   deterministic contract.
6. **Choose the path and verify the connector**: GPU-to-GPU over NVLink or
   RDMA through NIXL or Mooncake's Transfer Engine against a host-staged copy;
   the host-staged path is slower than any production link and is a teaching
   point, not a statement about NVLink. Record the path and pin the engine and
   connector versions; fall back to UCX over shared memory or SGLang's
   disaggregation mode.
7. **Commit the predictions cell before the logs**: the fluid model and
   `ClusterSim` — each replica a 13.2 scheduler over `SimExecutor` with
   `kv_transfer_time` on the measured link — over a grid of prompt-to-output
   ratios and objective scales; score each measured point right or wrong with
   the reason.
8. **Measure the crossovers, not peak ratios**: loads from 0.5 to 1.3 of each
   layout's saturation, 60 seconds plus a drain, objectives scaled from idle
   probes, goodput recomputed offline at three objective scales, one repeated
   run per configuration for the spread; a single headline ratio from another
   deployment is not transferable.
9. **State the two limits and the placement question**: compute-bound where
   colocation cannot be beaten, tight time-per-token where disaggregation
   wins; state which pool each prefix cache belongs to and, if a router
   restores prefix locality, measure the saved prefill and hit rate on the
   target excerpt.
10. **Record the artifacts and flags**: the disaggregation rows of
    `lm-serving-t3-logs`, the hand-off rows of `lm-serving-t2pair-logs`, the
    crossover map and the calibrated model JSON; the workloads, clipped
    outputs, objectives, link rows and topology; and the statement that no
    live split ran on the hardware where it did not.

### What the Section Establishes <a id="pd-closing" name="pd-closing"></a>

Prefill and decode want different resources — prefill is compute-bound and
wants a high tensor degree for its long prompt matrices, decode is
bandwidth- and capacity-bound and wants cache and a large batch — and in a
colocated engine the prompt chunks lengthen the decode steps, so disaggregation
gives each phase its own pool with its own objective and decouples their
layouts. The price is moving the cache: $T\_x = n k\_{\text{KV}} /
\beta\_{\text{link}}$ against the prefill $T\_{\text{pre}} = 2 N n /
P\_{\text{eff}}$, hidden by layer-wise pipelining when
$\beta\_{\text{link}} \ge k\_{\text{KV}} P\_{\text{eff}}/(2N)$ with exposed
time $\tau\_x + \max(0, T\_x - T\_{\text{pre}})$, $\tau\_x = T\_x/L$; for
Qwen3-30B-A3B's 4,096-token prompt (403 MB, 0.14 s prefill) NVLink (0.9 ms)
and a 100 Gb/s network (32 ms) hide the transfer and a 10 Gb/s network (322
ms) exposes about 0.18 s. The other costs are the weights stored in both
pools (the decode pool's cache shrinks: 2-way group, 30.5 GB per GPU, about
111,000 cache tokens), the integer pool splits on eight GPUs and the lost
prefix locality unless a router restores it. The transfer path is GPU-to-GPU
over NVLink or RDMA with NIXL or Mooncake's Transfer Engine against a
host-staged copy, with `adopt_prefix` and `add(req, prefilled=True)` as the
engine's hook. The fluid model gives colocated capacity
$\lambda\_{\text{col}} = b^\ast/(m\\, t\_s(b^\ast, b^\ast n\_{\text{in}}/m))$
and disaggregated capacity
$\min(n\_p \rho\_{\max}/\tau\_p,\\; n\_d b\_d/(m t\_{\text{dec}}(b\_d)))$ over
splits, goodput per GPU $\lambda/8$, with the compute-bound limit where
colocation cannot be beaten and the tight time-per-token limit where
disaggregation wins; the prefill-to-decode ratio
$n\_p/n\_d = \tau\_p b\_d/(\rho\_{\max} m t\_{\text{dec}}(b\_d))$ follows the
trace's prompt-to-output ratio, shifted toward decode by reasoning workloads
and toward cache hits by repeated prefixes. The notebook's T3 run sweeps the
colocated four 2-way replicas and the three splits on the Azure conversation
and code traces, the T2 pair measures the NVLink and host-staged hand-offs of
Qwen3-0.6B, and the crossover map is the deliverable — the crossovers, not
peak ratios, and the placement of a cached prefix between the pools is the
question the next deployment's router must answer.

### Notation for This Section <a id="pd-notation" name="pd-notation"></a>

| symbol | meaning |
|---|---|
| $n$, $n\_{\text{in}}$, $m$ | prompt length; mean prompt length; mean output length |
| $k\_{\text{KV}}$ | cache bytes per token (98,304 for Qwen3-30B-A3B; 114,688 for Qwen3-0.6B) |
| $T\_x$, $T\_{\text{pre}}$, $\tau\_x$ | transfer time $n k\_{\text{KV}}/\beta\_{\text{link}}$; prefill time $2Nn/P\_{\text{eff}}$; first-layer transfer $T\_x/L$ |
| $\beta\_{\text{link}}$, $\beta^\ast$ | pool-to-pool link bandwidth; hidden-transfer threshold $k\_{\text{KV}} P\_{\text{eff}}/(2N)$ |
| $n\_p$, $n\_d$ | GPUs in the prefill pool and the decode pool |
| $\tau\_p$, $\rho\_{\max}$ | prefill time per request; utilization the objective allows the prefill pool |
| $b$, $b^\ast$, $b\_d$ | decode rows; largest feasible colocated batch; decode batch per GPU |
| $t\_s$, $t\_{\text{dec}}$ | fitted colocated step time; decode step time |
| $\lambda\_{\text{col}}$, $\lambda\_{\text{dis}}$ | colocated and disaggregated capacity in requests per second |
| $T\_{\text{exposed}}$ | $\tau\_x + \max(0, T\_x - T\_{\text{pre}})$ |

### Reading the Section's Claims <a id="pd-reading" name="pd-reading"></a>

The section makes four kinds of statements. The **identities and derivations**
— the interference and resource-coupling arguments, the transfer cost
$T\_x = n k\_{\text{KV}}/\beta\_{\text{link}}$ against $T\_{\text{pre}}$, the
hidden-transfer threshold $\beta^\ast = k\_{\text{KV}} P\_{\text{eff}}/(2N)$
and the exposed time $\tau\_x + \max(0, T\_x - T\_{\text{pre}})$, the
colocated capacity $\lambda\_{\text{col}} = b^\ast/(m\\, t\_s(b^\ast, b^\ast
n\_{\text{in}}/m))$, the disaggregated capacity
$\min(n\_p \rho\_{\max}/\tau\_p,\\; n\_d b\_d/(m t\_{\text{dec}}(b\_d)))$ and
the prefill-to-decode ratio
$n\_p/n\_d = \tau\_p b\_d/(\rho\_{\max} m t\_{\text{dec}}(b\_d))$, with the
4,096-token prompt's transfer times over NVLink (0.89 ms), 100 Gb/s (32 ms)
and 10 Gb/s (322 ms) — are derivations, and the worked cases check them on
numbers small enough to recompute. The **implementation checks** — the
hand-off's blocks adopted at the same logical positions and the decode pool's
first-token logits equal to a colocated run under the deterministic contract,
the transfer measured under load, the pinned connector versions and the
recorded path, and the T2 pair's two paths' exposed transfer — are exact where
they can be and fail loudly. The **model claims** — disaggregation beating
colocation when the time-per-token objective is tight and prompts are long
against outputs (the code trace) while losing or tying with a loose objective
or an unbalanced split (the conversation trace), the crossover where the map
puts it within the fluid model's stated error, the NVLink transfer hidden and
the host-staged path exposed, and the caveat that gains at eight GPUs may be
small or negative — are measured on the node and the pair under the stated
protocol, with the predictions cell committed before the logs and the
measured points on the crossover map coloured by the winner. The **directions
from the literature** — DistServe's two-pool argument and goodput-optimal
split, Splitwise's machines and backplane, Mooncake's cache-centric scheduler,
MegaScale-Infer's attention-expert split, and NIXL and the engines'
disaggregated-prefill modes — are stated where the measurement agrees; the
node's magnitudes are the notebook's and the host's.

### Summary <a id="summary-8" name="summary-8"></a>

- Prefill and decode disagree on the colocated step: every prompt chunk
  lengthens every decode step (13.2's stall rate in another form), prefill is
  compute-bound and wants a high tensor degree, decode is bandwidth- and
  capacity-bound and wants cache and a large batch; disaggregation gives each
  phase its own pool and objective.
- Moving the cache costs $T\_x = n k\_{\text{KV}}/\beta\_{\text{link}}$
  against the prefill $T\_{\text{pre}} = 2 N n/P\_{\text{eff}}$; layer-wise
  pipelining hides it when $\beta\_{\text{link}} \ge k\_{\text{KV}}
  P\_{\text{eff}}/(2N)$, leaving exposed time $\tau\_x + \max(0, T\_x -
  T\_{\text{pre}})$ with $\tau\_x = T\_x/L$. For Qwen3-30B-A3B's
  4,096-token prompt (403 MB; 0.14 s prefill): NVLink 0.89 ms and 100 Gb/s
  32 ms hidden; 10 Gb/s 322 ms exposed by about 0.18 s.
- Other costs: weights stored in both pools (a 2-way group holds 30.5 GB per
  GPU and about 111,000 cache tokens, so the decode pool's cache shrinks),
  integer pool splits on eight GPUs and pool imbalance, and lost prefix
  locality unless a router restores it.
- The transfer path is GPU-to-GPU over NVLink or RDMA with NIXL or Mooncake's
  Transfer Engine against a host-staged copy; `PagedKV.adopt_prefix` and
  `add(req, prefilled=True)` are the engine's hooks; measure the transfer under
  load, not at idle.
- The fluid model: colocated $\lambda\_{\text{col}} = b^\ast/(m\\, t\_s(b^\ast,
  b^\ast n\_{\text{in}}/m))$; disaggregated $\min(n\_p \rho\_{\max}/\tau\_p,\\;
  n\_d b\_d/(m t\_{\text{dec}}(b\_d)))$ over integer splits, goodput per GPU
  $\lambda/8$; the prefill-to-decode ratio is
  $n\_p/n\_d = \tau\_p b\_d/(\rho\_{\max} m t\_{\text{dec}}(b\_d))$. The
  compute-bound limit favors colocation; a tight time-per-token objective
  with long prompts favors disaggregation.
- The crossover map plots the winner against prompt-to-output ratio and
  objective tightness; reasoning workloads with long outputs shift toward
  decode, agent workloads with repeated prefixes shrink the prefill pool;
  crossovers, not peak ratios, are the deliverable, and a single headline
  ratio is not transferable.
- The notebook runs the T3 node with colocated four 2-way replicas against
  the three splits on the Azure conversation and code traces, the T2 pair's
  NVLink and host-staged hand-offs on Qwen3-0.6B, and `ClusterSim` on the
  committed logs; which pool a cached prefix belongs to is the open placement
  question.

### Exercises <a id="exercises-8" name="exercises-8"></a>

1. **(check) The 4,096-token prompt over three links.** For Qwen3-30B-A3B's
   4,096-token prompt (403 MB of cache, 0.14 s prefill, 48 layers), say
   whether a layer-wise pipelined transfer is hidden over NVLink, a 100 Gb/s
   network and a 10 Gb/s network, and compute the exposed time on each.
1. **(derive) The prefill-to-decode GPU ratio.** Derive the ratio
   $n\_p/n\_d = \tau\_p b\_d/(\rho\_{\max} m t\_{\text{dec}}(b\_d))$ from the
   two pools' capacities, and evaluate it for a trace whose mean prompt and
   output lengths are 2,048 and 32 tokens against one whose are 256 and 128.
1. **(derive) The compute-bound limit.** Derive the compute-bound limit in
   which colocation cannot be beaten, and the condition on the time-per-token
   objective under which disaggregation can win.
1. **(measure) Throttle the staging copy.** Throttle the staging copy to
   emulate links of 1 to 16 GB/s on the hand-off toy and locate the bandwidth
   at which the split crosses colocation, against the derived break-even
   $\beta^\ast = k\_{\text{KV}} P\_{\text{eff}}/(2N)$.
1. **(measure) The prefill pool's tensor degree.** Measure time to first token
   under 2-way against 4-way tensor parallelism in the prefill pool at a fixed
   decode pool, and say what the transfer's exposed time does to the
   comparison.
1. **(open) A router for the split system.** Build a router that sends a
   request to the prefill pool only when its prefix is not already cached in a
   decode replica (13.6), and report the saved prefill and the hit rate on the
   Mooncake agent excerpt.
1. **(check) The cache bytes and the two pools' weights.** Compute the cache
   bytes of a 4,096-token Qwen3-30B-A3B prompt and the decode cache capacity
   a 2-way tensor group has on a 40 GB A100 after its 30.5 GB of weights;
   explain why disaggregation shrinks the decode pool's cache.
1. **(check) Hidden or exposed?** For a link at 5 GB/s, compute the hidden
   threshold, the transfer time and the exposed time of the 4,096-token
   prompt, and state which of the three links of the worked case it sits
   between.

## Serving Many Adapters <a id="sec_lm_multi_model_serving" name="sec_lm_multi_model_serving"></a>

The reader has eight adapters from Chapter 7 on one base model. The opening
cell prints the memory of eight full copies of Qwen3-0.6B — eight times the
1.19 GB of BF16 weights, 9.5 GB — against the memory of one base plus eight
adapters, about 1.35 GB for a rank-16 adapter on all seven projections at
20.2 MB each, and the decode throughput of an engine that serves one adapter
at a time by merging and unmerging as requests interleave. The adapters fit
with room to spare, and the serial engine's throughput falls with the number
of adapters in flight because every switch pays a merge pass. How many
adapters can one batch carry, and what does it cost? The answer is bytes per
distinct adapter, not arithmetic: the base term is shared by every token and
only the low-rank term depends on the request. Is a prefix computed under one
adapter worth anything to another? That is the cache-key question the section
answers with a no — an adapter changes every later layer's keys and values, so
the prefix cache's key carries the adapter and a cache without it returns
wrong tokens.

### Why Adapters Share a Batch <a id="adapt-why" name="adapt-why"></a>

A LoRA adapter modifies each adapted projection by a low-rank update of the
base weight. With input $x$ of width $d\_{\text{in}}$, the base weight
$W$ of shape $[d\_{\text{out}}, d\_{\text{in}}]$, and adapter $a$'s factors
$A\_a$ of shape $[r, d\_{\text{in}}]$ and $B\_a$ of shape $[d\_{\text{out}},
r]$ with rank $r$ and scaling $s = \alpha / r$, the adapted projection is

$$y = x W^{\mathsf{T}} + s (x A\_a^{\mathsf{T}}) B\_a^{\mathsf{T}}.$$

The two terms behave differently in a batch. The **base term** $x
W^{\mathsf{T}}$ is the same matrix for every token of every request in the
step: the base weights $W$ are read once and every token's row multiplies
them, regardless of which adapter the token's request carries. The
**low-rank term** is per request: the token's adapter $a$ selects its own
$A\_a$ and $B\_a$, of $r(d\_{\text{in}} + d\_{\text{out}})$ parameters, $2r
(d\_{\text{in}} + d\_{\text{out}})$ BF16 bytes, per adapted projection. The
adapter, its scaling, its merge and unmerge are those of
[Low-Rank Adaptation](08_chapter_lm-07-finetuning.md#sec_lm_lora) and are not
re-taught; what the serving engine adds is the observation that a batch of
tokens from different adapters shares one base product and pays only the
low-rank products of the adapters actually present in the step.

**Merged serving** folds the adapter into a copy of the base weights: $W'
= W + s B\_a A\_a$, and the adapted projection is one matrix product $x
W'^{\mathsf{T}}$ with no extra bytes or arithmetic per token. It costs one
full copy of the base weights per adapter — or a merge and unmerge of a
shared base whenever the served adapter changes — and it serves exactly one
adapter per replica. **Unmerged serving** keeps one base weight and the
adapters' small factors, and computes the low-rank term for each distinct
adapter present in the step: the base weights are read once, and the step
adds the bytes of the distinct adapters' factors, not their per-token
arithmetic. The choice is a traffic statistic, not a model property: when one
adapter dominates a replica's traffic, merging it into the replica's weights
removes even the small per-token overhead and the adapter lookup, and the
long tail of rare adapters can be batched; when the traffic is a long tail of
many adapters, each used by a few requests, unmerged batching serves them all
from one base and pays bytes per distinct adapter instead of a weight copy per
adapter. The serial engine of the opening cell makes the wrong choice for the
long tail: it merges and unmerges the base as requests interleave, so its
throughput falls as the number of adapters in flight rises, while the batched
engine's throughput stays near the base-only engine's. The break-even between
merging and batching is derived in
[Bytes of Heterogeneous Batching](#adapt-derivation).

The opening cell's serial engine shows the cost on the build box's numbers.
Merging a rank-16 adapter into a merged copy touches the seven adapted
projections of each layer: the base weights of those projections are read and
written once per merge, and an unmerge restores the base. Each pass touches
roughly the block weights' 0.88 GB of BF16 matrices read and written (1.76 GB
of traffic) at the GPU's 1 TB/s, about 1.8 ms, against a decode step of about
1.5 ms; when requests of different adapters interleave at every token, the
engine pays a merge or unmerge about every step and its throughput falls by
half or more, and the fall deepens with the number of adapters swapping in and
out. The batched engine of the rest of the section does none of this: its
base weights stay intact and the tokens of all adapters share one forward
pass, so the opening cell's third number — the serial throughput falling as
adapters interleave — is the motivation for the bytes account.

### Three Ways to Compute the Batched Term <a id="adapt-modes" name="adapt-modes"></a>

The low-rank term $s (x A\_a^{\mathsf{T}}) B\_a^{\mathsf{T}}$ for a step's
$T$ tokens with $A\_{\text{dist}}$ distinct adapters and $N$ resident adapters
can be computed in three ways, and they trade bytes, launches and
implementation simplicity differently. **Grouped by adapter** sorts the
tokens by adapter id and for each adapter's segment computes the two small
matrix products $x\_\text{seg} A\_a^{\mathsf{T}}$ and then $(\cdot)
B\_a^{\mathsf{T}}$; each adapter's factors are read once per step, the base
product is shared, and the cost is $2 A\_{\text{dist}} r(d\_{\text{in}} +
d\_{\text{out}})$ bytes per projection — the fewest bytes of the three — at
the price of two small launches per adapter segment (plus the gather and
scatter of the segments). **Gathered per token** computes, for every token,
its adapter's two small products: one launch per projection that gathers each
token's $A\_a$ row and multiplies, then the $B\_a$ row; it reads an adapter's
factors per token, $2 T r(d\_{\text{in}} + d\_{\text{out}})$ bytes, which is
independent of the number of distinct adapters but grows with the batch $T$ —
at a large $T$ it is the most bytes of the three — and it is simple and
launch-efficient. **Dense masking** stacks the $N$ resident adapters into
dense matrices of shape $[N r, d\_{\text{in}}]$ and $[d\_{\text{out}}, N r]$,
builds a mask that zeros every adapter but the token's own, and runs two
dense matrix products over the full batch: $2 N r(d\_{\text{in}} +
d\_{\text{out}})$ bytes, independent of $T$ and $A\_{\text{dist}}$ but
growing with the resident count $N$, with two dense launches. The three modes
are the same arithmetic with different storage layouts; the production
kernels — Punica's **SGMV** (segmented gather matrix-vector) for the
per-token and grouped forms, **BGMV** (batched gather matrix-vector) for the
batched form, and an engine's own fused kernel — are fused forms of the
grouped and gathered modes that remove the intermediate tensor and the launch
per projection.

The three modes' byte accounts are the section's first derivation. For one
projection, with base weight bytes $2 d\_{\text{in}} d\_{\text{out}}$, the
low-rank term reads

$$2 A\_{\text{dist}} r (d\_{\text{in}} + d\_{\text{out}})
\quad\text{(grouped)}, \qquad
2 T r (d\_{\text{in}} + d\_{\text{out}})
\quad\text{(gathered)}, \qquad
2 N r (d\_{\text{in}} + d\_{\text{out}})
\quad\text{(dense)}.$$

Over Qwen3-0.6B's seven projections at $r = 16$ the grouped overhead is
0.0229 $A\_{\text{dist}}$ of the base bytes, so grouped batching doubles the
decode bytes at about 44 distinct adapters; the dense mode's overhead is
0.0229 $N$, so it costs the same as grouped with $N$ resident; the gathered
mode's overhead is 0.0229 $T$, so at the notebook's $T = 32$ it adds 73% of
the base bytes for any number of adapters. The ranking at the notebook's
smallest case — $T = 32$ tokens, $A\_{\text{dist}} = 4$ distinct adapters,
$N = 16$ resident — is in the worked case: grouped has the fewest bytes and
the most launches, gathered the fewest launches and the most bytes, and dense
sits between them. The reference grouped mode is launch-bound for large
$A\_{\text{dist}}$ and can look worse than dense masking for a small pool;
the fused kernel is the remedy, and the text says so rather than tuning the
reference into a production kernel it is not.

The production kernels remove the reference's two handicaps. Punica's
**SGMV** (segmented gather matrix-vector) takes the tokens sorted by adapter,
the adapter ids and the stacked factors with per-adapter offsets and ranks,
and computes the two small products for all segments in a single launch per
projection — the grouped mode's bytes with the gathered mode's launch count —
by gathering each segment's $A_a$ and $B_a$ inside the kernel. **BGMV**
(batched gather matrix-vector) is the batched form for a few adapters with
large batches; the engine's own fused kernel in vLLM's LoRA path is a further
specialization for its tensor-parallel layout. The kernels do not change the
byte account — SGMV still reads each distinct adapter once, BGMV reads per
token — they change the launch term the reference grouped mode pays; the
notebook's timing of the reference modes therefore shows the bytes ordering
clearly and the launch penalty of its grouped implementation, and the text
names the fused kernel as the production form rather than hiding the
reference's launch-bound cost.

### Adapters in the Engine <a id="adapt-engine" name="adapt-engine"></a>

Adding adapters to 13.2's ragged step is small in the model and large in the
scheduler. The `d2l.StepBatch` of
[Continuous Batching and Chunked Prefill](#sec_lm_continuous_batching)
gains an `adapter_ids` array, one small integer per token: the adapter id of
the request the token belongs to, with `-1` for a token served by the base
model with no adapter. `d2l.multi_lora_linear(x, W, A_stack, B_stack,
adapter_ids, scale, mode)` is the adapted projection: it takes the base
weight, the stacked adapter factors, the per-token adapter ids and the mode of
[Three Ways to Compute the Batched Term](#adapt-modes); `d2l.attach_adapters`
installs the adapter-aware projections into the model in place of the base
projections, and `d2l.detach_adapters` removes them. The model's forward pass
and the scheduler's four moves are unchanged; the adapter id travels with the
request as one more field of its state, and sampling, positions and the cache
write are untouched. The adapted projections are the seven LoRA-targeted
projections — query, key, value, output, gate, up and down — on each layer.

The adapters themselves live in a **pool** of resident slots, `d2l.AdapterPool`,
managed as a cache. The pool holds $N$ adapter slots in GPU (or pinned host)
memory; a request whose adapter is in the pool runs with it, a request whose
adapter is not waits for a slot — admission waits until a slot is free — and
evicting an adapter to make room is a least-recently-used choice. Running
requests' adapters are **pinned**: an adapter with a running request cannot be
evicted, so the eviction scans only the unlocked adapters and the pool has
room for the running requests' distinct adapters in addition to the prefetched
ones. The hit rate of the pool is the cache hit rate of 13.4 applied to a
uniform-size item with request probability by popularity; Che's approximation
predicts it, and the notebook's pool of 16 slots over 64 adapters under Zipf
popularity is the same curve as 13.4's capacity sweep: the measured hit rate
follows Che within a few points. A pool miss costs the adapter's load from
host memory over the host-to-device link: the 20.2 MB rank-16 adapter of
Qwen3-0.6B loads in $20.2\\,\text{MB} / 25\\,\text{GB/s} = 0.8$ ms at the
notebook's host bandwidth, small against a decode step's few milliseconds, so
the load stalls are negligible for these adapters; the rank-64 adapter on
Qwen3-8B is about 349 MB and loads in 14 ms at 25 GB/s or 70 ms at 5 GB/s,
which is arithmetic in the table and a load stall no longer negligible — the
rank-16 adapters are the notebook's regime and the larger adapters show why
adapter size matters.

**Prefetching** hides the load even for the larger adapters: the scheduler
can look ahead at the waiting queue, and a second stream loads the adapters
of the next $k$ waiting requests before their admission, so a miss's load
overlaps the current step's compute. The lookahead's value depends on the
miss rate and the load time: the exercise prefetches the next $k$ waiting
requests' adapters at a 70% pool hit rate and compares the tail time to first
token against the predicted stall of the misses that were not prefetched. The
pool's slots and the paged cache's blocks can be **paged in one pool** — the
S-LoRA design's unified paging of adapter weights alongside the KV cache
blocks — so the engine's memory budget is one pool where cache blocks and
adapter weights compete for capacity; the notebook's pool is a separate
16-slot array, and the unified paging is named as the production form.

The pool's accounting is small enough to state. A slot holds an adapter's
factors for all seven projections across all layers: 20.2 MB for the rank-16
Qwen3-0.6B adapter, 349 MB for the rank-64 Qwen3-8B adapter. Sixteen slots of
the rank-16 adapter hold 323 MB in host memory, against the 1.19 GB base on
the GPU; the host-side pool is what lets 64 adapters exist where GPU memory
could not hold their copies, and a miss copies one adapter's 20.2 MB over the
host link into a GPU slot. The admission path is: a request arrives with an
adapter id; the scheduler looks it up in the pool; a hit pins the slot and
sets the token's adapter id; a miss takes the least recently used unpinned
slot, loads the adapter into it with `d2l.AdapterPool.load`, and waits or
enqueues the load; if every slot is pinned by a running request, the newly
admitted request waits for a slot before admission, the wait showing up in
its time to first token. Prefetch looks at the waiting queue's next requests
and loads their adapters on a second stream before the scheduler admits them,
so a miss's 0.8 ms load overlaps the current step rather than stalling the
request's admission.

### Cache Correctness <a id="adapt-cache" name="adapt-cache"></a>

A prefix computed under one adapter is worth nothing to another, and this is
the section's closing question. The adapter's low-rank update changes the
projection $y$ at every adapted layer, and every later layer's keys and values
depend on that layer's output: the same token sequence prefilled under adapter
$a$ and under adapter $b$ produces different keys and values from the first
adapted projection onwards. A prefix cache that stores blocks under a key of
the token ids alone would return adapter $a$'s activations to adapter $b$'s
request — **wrong activations, not stale ones** — and the error would appear
at the first decode token as a plausible but wrong continuation. The prefix
cache's key therefore includes the adapter id, exactly as
[When Two Requests May Share](#prefix-when)
requires: `d2l.RadixCache(key_prefix=...)` takes the adapter id as part of the
key's prefix for the lookup, and `d2l.TieredKV`'s and the host tier's blocks
inherit the same key. Two requests share a cached prefix only when they carry
the same adapter (or both carry none); a base-model request never shares with
an adapted one; and an adapter's own requests share its prefix as 13.4
describes. The notebook's correctness cell caches a prefix under adapter $a$,
shows the hit for $a$, the miss for $b$, and shows once — as a negative
test — that a cache constructed without the adapter in its key returns wrong
tokens for $b$. The correctness test is part of the prefix cache's contract,
not an optimization: an engine that serves many adapters has one cache per
key space, and the shared base weights are the only thing the adapters share.

The key's shape matters for the cache's memory as well as its correctness. A
prefix cached under adapter $a$ is stored once in the GPU pool (or host tier)
and reused by every request under $a$; the adapter's own cache can be shared
across its requests exactly as 13.4's radix tree shares a base model's
prompt, and the per-adapter key prefix is one more field in the hash chain of
13.4's page hashes. A server with 64 adapters and a shared system prompt does
not hold 64 copies of the prompt's blocks when adapters differ — it holds one
copy per adapter that has actually used the prompt, which is the price of the
exact answer: each adapter's keys and values for the prompt are different, so
each adapter's cache entry is distinct. Unified paging makes those per-adapter
entries and the adapter weights compete for the same pool's slots; eviction
must treat a cache block shared by many of an adapter's requests as more
valuable than a private one, and the prefix cache's reference counts from
13.3 decide when a per-adapter block can be freed.

### Routing between Models and Cascades <a id="adapt-routing" name="adapt-routing"></a>

The same serving stack can route between models of different sizes, and the
one-paragraph form of the idea is a **cascade**: a cheap model answers first,
a confidence signal decides whether to escalate to the strong model, and the
strong model answers the escalated queries; a **router** instead picks the
model before generating, from features of the query. The cost of a cascade is
the cheap model's cost on every query plus the strong model's cost on the
escalated fraction; its accuracy is the cheap model's on the non-escalated
queries and the strong model's on the escalated ones. Two reference lines
bound what routing can achieve. The **random-mixing line** is the straight
line between the weak-only and strong-only operating points: a router that
ignores the query and mixes the two models at random lands on it, and any
router that reads the query must lie above it in the accuracy-against-cost
plane to be worth its cost. The **oracle bound** is $p\_S + \min(\delta, q)$:
$p\_S$ is the strong model's accuracy, $\delta$ the fraction of queries the
weak model answers correctly where the strong model is wrong, and $q$ the
fraction of queries the cascade can afford to escalate — an oracle that knows
which queries the weak model gets right improves on the strong model by at
most the smaller of the two. The evaluation of a confidence router and a
learned router against these two lines — accuracy against mean cost per query
for Qwen3-0.6B, Qwen3-1.7B and Qwen3-4B on a verifiable task, with paired
intervals over items — is the open exercise; the committed per-item outputs
`lm-cascade-items` are generated with `d2l.generate(..., return_logprobs=True)`
and scored with `d2l.extract_answer`, so the exercise runs without a live
model. The rest of this section is about serving adapters of one base model;
routing between base models is the same batching stack asked at the model
level.

The accuracy-cost picture is a plane with the cheap model's operating point,
the strong model's operating point and the random-mixing line between them; a
router's curve is a path above that line from one point to the other, and its
quality is the area between its curve and the line — the accuracy it buys per
unit cost. A cascade has two thresholds to tune: the confidence at which to
escalate and the cost budget $q$; a router has one decision per query and no
strong model call on the queries it does not route. The oracle bound
$p_S + \min(\delta, q)$ says the most a cascade can gain over the strong
model is the smaller of the weak model's unique-correct fraction and the
escalation budget, so a task where the weak model is rarely right where the
strong model is wrong has little room for a cascade, and a task where it is
often right in exactly those places has the most. The exercise's per-item
outputs let the reader draw both curves without a live model.

### What the Notebook Measures <a id="adapt-notebook" name="adapt-notebook"></a>

The notebook asks how decode step time grows with the number of distinct
adapters in a batch, and whether the batched engine holds its goodput where
the serial one loses it. The model is Qwen3-0.6B through `RaggedLM` with
`d2l.attach_adapters`; the adapters are rank-16 adapters on all seven
projections — random adapters for timing, and the trained rank-8 adapter
`lm-lora-r1-demo` of 7.4 zero-padded to 16 for correctness; the pool holds 16
slots over 64 adapters in host memory. The correctness cell checks that each
mode equals the merged-weight output for each adapter's tokens (float32,
`atol = rtol = 1e-5`), equals PEFT for one adapter, and equals the base for
tokens with adapter id $-1$; the prefix cache cell checks the hit under
adapter $a$, the miss under adapter $b$, and the cache without the key
returning wrong tokens once. The microbenchmark measures step time at $T =
32$ for $A\_{\text{dist}}$ in $\lbrace 1, 2, 4, 8, 16, 32 \rbrace$ under
grouped, gathered, dense-masked, base-only and serial-merge modes, and fits
the slope against the ideal 0.0229 per adapter. The curves run the 13.2
scheduler with adapters assigned by Zipf popularity over 64 adapters on the
clipped Azure conversation trace, at six loads and with three engines —
base-only, batched, serial merge; the pool's hit rate against slots is plotted
with Che's curve, and the simulator sweeps with the fitted overhead and three
live loads calibrate the curves.

The claims that survive the noise are six. Grouped step time grows about
linearly in $A\_{\text{dist}}$ with a slope near the ideal bytes times a
measured inefficiency. Gathering costs a constant proportional to $T$ even at
one adapter. Dense masking costs a constant in the resident count $N$. Serial
merging scales as $A\_{\text{dist}}$, measured. Under Zipf popularity the
batched engine's goodput stays near the base-only engine's across the load
range while the serial engine's saturation falls with the number of distinct
adapters in flight, measured. And the pool's hit rate follows Che's
approximation within a few points and load stalls are negligible for the
20.2 MB adapters, measured, while the 349 MB rank-64 adapter on the 8B base
is arithmetic in a table. The reused pieces are `d2l.LoRALinear` and
`d2l.add_lora` of 7.4, `d2l.RaggedLM`, `d2l.StepBatch.adapter_ids`,
`d2l.ContinuousScheduler`, `d2l.ServeStepModel` and `d2l.SimExecutor` of
13.2, `d2l.RadixCache(key_prefix=...)` and `d2l.che_hit_rate` of 13.4,
`d2l.replay` and `d2l.latency_report` of 13.1, and the hardware chapter's
host-to-device bandwidth for the load times.

<!-- Figure slot: fig_lm_lora_batch: one step's tokens grouped by adapter, the shared base product and the per-adapter low-rank products. -->
<!-- Figure slot: fig_lm_lora_modes: decode step time relative to base-only against distinct adapters for the four modes with the ideal-bytes line. -->
<!-- Figure slot: fig_lm_lora_goodput: goodput against offered load for the three engines, and pool hit rate against slots with Che's curve. -->

### Bytes of Heterogeneous Batching <a id="adapt-derivation" name="adapt-derivation"></a>

The byte account of a projection with base weight $W$ of shape
$[d\_{\text{out}}, d\_{\text{in}}]$, rank $r$, batch $T$, $A\_{\text{dist}}$
distinct adapters and $N$ resident adapters is four terms against the base's
$W$-read of $2 d\_{\text{in}} d\_{\text{out}}$ bytes. **Grouped** reads the
base weights once and each distinct adapter's $A\_a$ and $B\_a$ once:

$$B\_{\text{grouped}} = 2 d\_{\text{in}} d\_{\text{out}} +
2 A\_{\text{dist}} r (d\_{\text{in}} + d\_{\text{out}}).$$

**Gathered per token** reads the adapter's factors per token, so its adapter
term is $2 T r(d\_{\text{in}} + d\_{\text{out}})$ and its overhead grows with
the batch $T$ rather than the distinct count; **dense masking** reads all $N$
resident adapters' factors via the full dense matrices, $2 N r(d\_{\text{in}} +
d\_{\text{out}})$, growing with the pool $N$ rather than the batch; and
**serial merging** serves one adapter per pass, so with $A\_{\text{dist}}$
adapters in flight it costs about $A\_{\text{dist}}$ weight passes — each pass
reads the base weights again — against grouped's one pass plus the small
adapter terms. Summed over the seven adapted projections, the adapter term's
ratio to the base term is

$$\frac{\text{adapter bytes}}{\text{base bytes}} = 0.0229\\,A\_{\text{dist}}$$

for grouped at Qwen3-0.6B's seven projections and $r = 16$ (the
0.0229 per adapter is $\sum\_{\text{proj}} r(d\_{\text{in}} + d\_{\text{out}})
/(d\_{\text{in}} d\_{\text{out}})$ with BF16's factor two cancelling), and
the same 0.0229 multiplies $N$ for dense and $T$ for gathered. The grouped
overhead doubles the step's weight bytes at $A\_{\text{dist}} = 1/0.0229
\approx 44$ distinct adapters, which is the break-even number the notebook's
slope checks; the dense mode doubles at $N \approx 44$ resident; the gathered
mode doubles at $T \approx 44$ tokens regardless of how few adapters are
present. Serial merging loses for every $A\_{\text{dist}} \ge 2$: at two
adapters it pays two full weight passes against grouped's one pass plus
$2 \times 0.0229 = 4.6\\%$ of a pass, and merging one dominant adapter into a
separate pass never pays at decode for the same reason — the separate pass
adds nearly a full base-weight read (the decoded step reads all the weights,
1.19 GB for Qwen3-0.6B) while the batched low-rank term for even a few
adapters costs 0.0229 of that per adapter, and the arithmetic per token is
unchanged. Merging pays only when an adapter's traffic is so dominant that
its replica serves no other adapter at all — one merged copy per replica,
with the unmerged pool not involved — which is the traffic-statistic regime
the opening cell's serial engine gets wrong.

The formula's terms are worth reading one by one. The base read $2
d_{\text{in}} d_{\text{out}}$ is independent of $T$: the base matrix is read
once for the whole step, and every token's row multiplies it from registers or
cache, so batching lowers the base bytes per token by the batch. The grouped
adapter term $2 A_{\text{dist}} r(d_{\text{in}} + d_{\text{out}})$ is also
independent of $T$: each distinct adapter's factors are read once, and the
tokens of its segment reuse them, so a batch of many tokens from a few
adapters pays the same adapter bytes as one token from each. The gathered
term grows with $T$ because each token's gather reads its adapter's row; the
dense term grows with $N$ because the dense product reads every resident
adapter's factors for every token, masked or not. The derivation's per-adapter
constant 0.0229 is the sum over the seven projections of $r(d_{\text{in}} +
d_{\text{out}})/(d_{\text{in}} d_{\text{out}})$; the numerator is the
adapter's two factors' rows and columns, the denominator the base weight's
rows times columns, and the ratio is small because the base weight is a full
matrix while the adapter factors are low-rank strips. A rank $r$ doubles the
constant; halving the rank halves it; and a target-module set with fewer
projections lowers it proportionally.

### Rank Heterogeneity: Padding against Grouping <a id="adapt-rank" name="adapt-rank"></a>

Adapters need not share a rank, and a batch that carries ranks 8, 16, 32 and
64 together exposes the difference between padding and grouping. A batched
kernel that stacks the adapters' factors into one array must pad every
adapter to the largest rank $r\_{\max}$ of the stack, so every adapter's
bytes are charged at $r\_{\max}$ even when its own rank is smaller: for one
adapter of each rank $\lbrace 8, 16, 32, 64 \rbrace$, padding to
$r\_{\max} = 64$ reads $4 \times 64 = 256$ rank-units against the true
$8 + 16 + 32 + 64 = 120$, a padded overhead of $256/120 = 2.13$ times the
unpadded bytes — 113% extra. **Grouping by rank** instead runs the kernel per
distinct rank (or uses a kernel with per-adapter offsets and ranks, as
Punica's SGMV does), reading each adapter at its own rank and paying the
launch per rank group rather than per adapter. The padding overhead's formula
is $\sum\_i r\_{\max} / \sum\_i r\_i$ for $i$ the adapters in the batch, and
it is the reason a server with mixed-rank adapters should either group by
rank or pad only to the rank buckets it serves (rank-8 and rank-64 buckets
separately). The exercise measures rank heterogeneity by padding against
grouping by rank on the same batch and reports both the bytes and the step
time; the notebook's timing adapters are all rank 16 so that the slope's
0.0229 is the clean ideal, and the rank-8 trained adapter is zero-padded to
16 for correctness only.

A server with a mix of ranks can bucket the pool by rank rather than pad
every adapter to the largest: one bucket of rank-8 and rank-16 adapters,
another of rank-32 and rank-64, each bucket's kernel stack reads its members
at their own ranks or at the bucket's maximum. The extreme is one bucket per
rank, which reads every adapter at exactly its rank and pays the launch per
rank; the grouping-by-rank exercise measures the middle ground. The padded
rank's cost is also paid in the pool's memory: a rank-8 adapter padded to rank
64 occupies four times its unpadded bytes in the stacked matrices, so a pool
of mixed-rank adapters that stores padded copies wastes memory as well as
bandwidth; storing each adapter at its own rank and padding only inside the
kernel's temporary stack avoids both.

### Worked Cases: T = 32, Four Adapters and a Rank-64 Adapter <a id="adapt-worked" name="adapt-worked"></a>

**Ranking the three modes at $T = 32$, $A\_{\text{dist}} = 4$, $N = 16$.**
The adapter bytes relative to the base pass are 0.0229 times the count each
mode multiplies: grouped $0.0229 \times 4 = 0.0916$ (9.2% of the base bytes),
dense $0.0229 \times 16 = 0.366$ (36.6%), gathered $0.0229 \times 32 = 0.733$
(73.3%), and serial merging about $A\_{\text{dist}} = 4$ weight passes
(roughly 4 times the base bytes). Ranked by bytes, grouped is smallest, then
dense, then gathered, then serial. Ranked by launches per projection: gathered
is one launch, dense two dense products, grouped two small products per
adapter segment ($2 \times 4 = 8$ launches, unless a fused kernel runs the
segments in one launch), and serial merging the merge and unmerge work plus a
pass per adapter. The ranking is the trade the mode choice reads: at this
small $T$ and small $A\_{\text{dist}}$, grouped has the fewest bytes but the
most launches, gathered has one launch and the most bytes of the three,
and dense sits between; the reference grouped mode's eight launches can make
it slower than dense masking at this size, and the fused SGMV kernel is the
remedy named rather than a tuned reference.

**The opening cell's memory and serial engine.** Eight full copies of
Qwen3-0.6B's 1.19 GB BF16 weights are 9.52 GB; one base plus eight rank-16
adapters of 20.2 MB is $1.19 + 0.162 = 1.35$ GB, a saving of 8.17 GB and the
difference between fitting on one 16 GB GPU and not. The serial engine's merge
pass reads and writes the adapted blocks' 0.88 GB of weights, 1.76 GB of
traffic at 1 TB/s, about 1.8 ms per merge or unmerge against a decode step of
about 1.5 ms; with eight adapters interleaving the engine pays a merge or
unmerge near every step and its throughput falls, while the batched engine
runs all eight adapters from the single 1.19 GB base and pays the 20.2 MB
adapters' bytes instead. If the trained `lm-lora-r1-demo` adapter is
unavailable, the correctness cell trains three one-epoch adapters of about two
minutes each; the timing adapters are random and the sizes are the same.

**A rank-64 adapter on Qwen3-8B.** Qwen3-8B has 36 layers, hidden width
4,096, intermediate width 12,288, a query/output width of 4,096 and
key/value widths of 1,024; its seven adapted projections' $d\_{\text{in}} +
d\_{\text{out}}$ sum to $8{,}192 + 5{,}120 + 5{,}120 + 8{,}192 + 16{,}384 +
16{,}384 + 16{,}384 = 75{,}776$ per layer, or $75{,}776 \times 36 =
2{,}727{,}936$ over the model. At rank $r = 64$ an adapter on all seven
projections has $64 \times 2{,}727{,}936 = 174{,}587{,}904$ parameters, or
$2 \times 174{,}587{,}904 = 349.2$ MB in BF16. Loading it at the notebook's
25 GB/s host-to-device bandwidth takes $349.2\\,\text{MB}/25\\,\text{GB/s} =
14.0$ ms; at 5 GB/s it takes 69.8 ms. Against the 0.8 ms of a 20.2 MB
rank-16 adapter on Qwen3-0.6B, the rank-64 adapter is the case where a pool
miss is a visible stall and prefetching matters; the sizes also show why a
server with many rank-64 adapters on an 8B base cannot keep many resident —
$349$ MB a slot times $N$ slots against the GPU's memory left after a 16 GB
base model.

**The break-even between serial merging and grouped batching.** Serial
merging serves one adapter at a time by merging it into the base: with
$A\_{\text{dist}}$ adapters in flight a step (or a switch) pays about
$A\_{\text{dist}}$ weight passes, each reading the base weights once.
Grouped batching pays one base pass plus $0.0229 A\_{\text{dist}}$ of a pass.
At $A\_{\text{dist}} = 2$: serial pays about 2 base passes, grouped pays
$1 + 2(0.0229) = 1.046$ base passes, so grouped is cheaper; the gap widens
with $A\_{\text{dist}}$. Merging one dominant adapter into a separate pass
never pays at decode because the separate pass adds a full base-weight read
while keeping the dominant adapter in the shared batch would add only
$0.0229$ of a pass; merging is for the replica that serves that one adapter
and no other, where there is no second pass.

**The pool's hit rate at 16 slots and 64 adapters.** Under Zipf(1)
popularity over 64 adapters, Che's capacity equation at $C = 16$ slots gives
$A(16) = 5.706$ and a request-weighted hit probability of about 0.592; at 16
slots the pool serves just under three fifths of requests from a resident
adapter, and the remaining two fifths pay the adapter load. For the 20.2 MB
rank-16 adapters at 25 GB/s that load is 0.8 ms, small against the step, so
the miss's stall is negligible; the measured hit rate follows Che within a
few points across the slot sweep, and prefetching the next waiting requests'
adapters covers the misses that remain.

### The Evaluation Protocol and Artifacts <a id="adapt-protocol" name="adapt-protocol"></a>

The protocol fixes the model, the adapters and the exactness order. The model
is Qwen3-0.6B through `RaggedLM` with `d2l.attach_adapters`; the timing
adapters are rank-16 adapters on all seven projections drawn at fixed seeds;
the correctness adapter is the trained rank-8 `lm-lora-r1-demo` of 7.4
zero-padded to 16, and if it is unavailable three one-epoch adapters are
trained (about two minutes each) for correctness while the random adapters
serve for timing. The pool holds 16 slots over 64 adapters in host memory;
the host-to-device bandwidth for the load times is the hardware chapter's
measured row. The correctness cells run before timing: each mode equals the
merged-weight output for each adapter's tokens in float32 at `atol = rtol =
1e-5`, equals PEFT for one adapter, and equals the base for adapter id $-1$;
the prefix cache cell checks the hit under adapter $a$, the miss under $b$,
and the wrong tokens from a cache without the key once.

The microbenchmark measures step time at $T = 32$ for $A\_{\text{dist}}$ in
$\lbrace 1, 2, 4, 8, 16, 32 \rbrace$ under grouped, gathered, dense-masked,
base-only and serial-merge modes, with the fitted slope against the ideal
0.0229 per adapter and the launches per mode reported; the rank heterogeneity
measurement (padding against grouping by rank) and the prefetching cell are
exercises. The curves run the 13.2 scheduler with adapters assigned by Zipf
popularity over 64 adapters on the clipped Azure conversation trace at six
loads, three engines (base-only, batched, serial merge), with the simulator
sweeps using the fitted overhead and three live loads calibrating them; every
curve is reported as goodput, tail time to first token and tail time to first
token with intervals over seeds. vLLM's adapter serving
(`--enable-lora`, `--max-loras`, `--max-lora-rank`) is the production
comparison at the pinned version and is read from the committed artifact or
run live. The artifacts are `lm-multilora-timing` (the microbenchmark rows,
the fitted slopes, the launches and the pool hit rates) and `lm-cascade-items`
(the committed per-item outputs of the routing exercise); the figures draw
the batch diagram, the mode curves and the goodput curves from the same rows.

The notebook's statistical protocol is 13.1's: each microbenchmark point is
repeated with warm-up discarded and minimum and maximum reported; the curves'
loads are six from 0.2 to 1.3 of each engine's saturation with three seeds
from three trace windows; the hit-rate sweep of the pool is the simulator's
five seeds; and the live points are three loads compared with the simulator's
band, with a point outside the band widened by 15% flagged. The serial
engine's curve is the reference's behavior with merge and unmerge on every
switch; the vLLM adapter-serving rows at the pinned flags are read from the
committed artifact and marked as the production comparison, not run inside the
reference notebook's timing loop. The artifacts record the adapter seeds, the
ranks, the pool slot count and the host-to-device bandwidth row with every
row.

### Related Methods and Contrasts <a id="adapt-relations" name="adapt-relations"></a>

The section's systems are **S-LoRA**, which introduced unified paging of many
concurrent adapters and heterogeneous batching and named the bytes-per-adapter
cost, and **Punica**, which introduced the segmented gather-matrix-vector
kernel (SGMV) and multi-tenant adapter scheduling; the production kernels —
SGMV, BGMV and an engine's fused form — are fused versions of the grouped and
gathered modes. vLLM's [LoRA Adapters](https://docs.vllm.ai/en/latest/features/lora.html)
is adapter serving in a production engine, with `--enable-lora`,
`--max-loras` and `--max-lora-rank` as the flags the notebook compares
against. **RouteLLM** is the learned-router framework and **FrugalGPT** the
cascade paper behind the routing paragraph and the open exercise; the
evaluation's oracle bound and random-mixing line are the section's own
framing of their accuracy-cost trade. The low-rank layer, its scale, its
merge and unmerge are
[Low-Rank Adaptation](08_chapter_lm-07-finetuning.md#sec_lm_lora)'s — the
`d2l.LoRALinear` and `d2l.add_lora` of 7.4 — and the low-rank update itself
is the SVD low-rank approximation's relative in
[Singular Value Decomposition and Low-Rank Approximation](30_chapter_mdl-linear-algebra-05-spectra-in-practice.md#sec_mdl-svd-low-rank).

The rest of the chapter is the section's neighbourhood. The ragged step, the
`StepBatch` and the scheduler are
[Continuous Batching and Chunked Prefill](#sec_lm_continuous_batching)'s;
the prefix cache keys and Che's approximation are
[Prefix Caching and Shared-Prefix Workloads](#sec_lm_prefix_caching)'s;
the cache blocks that share a pool with adapter weights are
[Paged KV Memory](#sec_lm_paged_kv)'s;
the objectives and goodput curves are 13.1's; the tensor-parallel and
expert-parallel layouts a multi-adapter server runs on are
[Tensor and Expert Parallelism for Serving](#sec_lm_distributed_serving)'s;
the hardware chapter's decode bound is why the bytes per distinct adapter,
not the arithmetic, set the cost at decode
([The Decode Step](06_chapter_lm-05-hardware.md#subsec_lm_hw_decode_step)),
and its host-to-device bandwidth is the load-time row. The appendix's
[Model Serving](37_chapter_appendix-tools-for-deep-learning.md#sec_model_serving)
holds the engine landscape; CMU 11-868's LoRA and QLoRA lecture is the course
relative, Thinking Machines' *LoRA Without Regret* is the quality relative
cited from 7.4, and [Inside vLLM](https://blog.vllm.ai/2025/09/05/anatomy-of-vllm.html)
describes where adapters enter the production engine loop.

### Limits of the Evidence <a id="adapt-limits" name="adapt-limits"></a>

The evidence is one base model, one host and one benchmark. The model is
Qwen3-0.6B with rank-16 adapters on all seven projections; a larger base, a
different target-module set or a different rank changes the 0.0229 per
adapter — the formula is the derivation, the constant is the notebook's — and
the 8B rank-64 adapter is arithmetic in a table, not a live benchmark. The
timing adapters are random; a trained adapter's factors are the same size, so
the bytes and the time are unaffected, but the correctness adapter is the
trained rank-8 one zero-padded to 16, and the zero-padding makes its rank-8
factors a rank-16 computation whose extra rows are zeros. The host is one
build box; the load times use the hardware chapter's host-to-device
bandwidth, and a machine with a different PCIe link or a different pinned
path moves the 0.8 ms and the 14 ms in proportion.

The reference grouped mode is launch-bound for large $A\_{\text{dist}}$ and
may look worse than dense masking for a small pool; the text says so and
names the fused kernel as the remedy rather than tuning the reference. The
pool's hit rate follows Che's approximation as a model of LRU over adapters
and the load stalls are measured for the 20 MB adapters; the 349 MB rank-64
adapter's load time is arithmetic and its stall is not measured. The pool is a
separate 16-slot array, not the unified paging of adapter weights and cache
blocks that S-LoRA describes; the unified pool is named as the production
form. The serial-merge engine is the book's reference that merges and
unmerges per adapter switch, not a production engine's merged replicas; the
curve shows the wrong regime for a long tail, not the performance of a
merged deployment with one adapter per replica. The routing and cascade
material is one paragraph plus a committed-items exercise; no router is
trained and no cascade is served live in the section's claims, and the
accuracy-cost curves with paired intervals are the exercise. Finally, the
notebook does not test multi-tenant fairness across adapters or the
interaction of adapter pools with preemption and overload (13.5) beyond the
scheduler's pinning rule; those are combinations left to a deployment.

The unified-paging paragraph names S-LoRA's design and the notebook's separate
pool is a simplification; a deployment's unified pool's eviction interacts
with the prefix cache's per-adapter keys in a way the section's separate
arrays do not exercise. The load-time table's larger adapters are arithmetic
from the model configuration and the hardware bandwidth row, not a live stall
measurement; a server with rank-64 adapters on a 16 GB base would find the 14
ms and 70 ms rows matter, and the pool's lookahead is the mitigation. The
exercise's routing and cascade curves are the section's only accuracy-cost
evidence, on committed items rather than a live router; the vLLM flags are
the production comparison, not a full port of the reference modes.

### Open Questions <a id="adapt-open" name="adapt-open"></a>

**Routing and cascades.** The routing paragraph states the random-mixing line
and the oracle bound $p\_S + \min(\delta, q)$ but does not train a router or
serve a cascade; the open exercise draws accuracy against mean cost per query
for a confidence router and a learned router on the committed per-item outputs
of Qwen3-0.6B, Qwen3-1.7B and Qwen3-4B, with paired intervals over items, and
asks when a cascade beats the strong model alone at lower cost. What features
a confidence signal needs, how the threshold moves with the task, and whether
a learned router trained on preference data generalizes to the verified task
are the open questions the data can answer.

**Fused kernels for grouped and gathered adapters.** The reference grouped
mode's launches grow with $A\_{\text{dist}}$ and the gathered mode's bytes grow
with $T$; a fused kernel that reads each adapter's factors once, handles
per-adapter ranks and offsets without padding, and fuses the gather or scatter
into the two small products would move the byte and launch curves together.
SGMV, BGMV and DeepEP-style kernels are the production forms; a Triton kernel
built and measured against the reference modes, and the pool size at which
grouped beats dense, is the open kernel exercise.

**The adapter pool's policy.** Least-recently-used eviction with pinning is the
first policy; a pool that knows the Zipf popularity, prefetches the next
waiting requests' adapters, or reserves slots for a tenant's adapters could
raise the hit rate and hide the larger-rank load stalls. The prefetching
exercise at a 70% hit rate is the first measurement; how the lookahead's
depth, the load time and the miss rate trade against the tail time to first
token under a real popularity mix, and how the pool's memory competes with the
KV cache in a unified pool, are open.

**Unified paging and heterogeneous parallel layouts.** S-LoRA pages adapter
weights and cache blocks in one pool; the section's pool is separate. How a
unified pool's eviction treats an adapter block (shared by many requests)
against a cache block (private or prefix-shared), how adapter-aware tensor
parallelism replicates or shards adapter factors, and how an adapter batch
coexists with the expert-parallel layouts of 13.7 are the resource-management
questions a production multi-adapter server faces.

**Prefixes across adapters.** The section answers the closing question
sharply: a prefix computed under one adapter is not shareable with another
without wrong activations, because the adapter changes every later layer's
keys and values. Whether a base-model prefix computed once can be reused
approximately by adapting only the layers or tokens that matter — the
CacheBlend-style partial recomputation applied to adapters — or whether an
adapter's prefix can be stored as a base prefix plus a delta, is not exact
prefix sharing and its quality cost is open; the exact answer remains the
per-adapter key.

### A Checklist for an Adapter Server <a id="adapt-checklist" name="adapt-checklist"></a>

1. **Decide merged against batched by the traffic**, not by the model: if one
   adapter dominates a replica's traffic, a merged copy per replica removes
   the per-token adapter term; if the traffic is a long tail of adapters,
   the unmerged pool pays bytes per distinct adapter and one base weight
   read. Print the break-even: grouped overhead $0.0229 A\_{\text{dist}}$ of
   the base bytes at Qwen3-0.6B's seven projections and $r = 16$, doubling at
   about 44 distinct adapters, and serial merging losing for every
   $A\_{\text{dist}} \ge 2$.
2. **Carry the adapter id per token** in the `StepBatch` (`adapter_ids`, with
   $-1$ for base tokens) and compute the low-rank term in the mode the step's
   shape favors: grouped for few distinct adapters and large $T$, gathered for
   many tokens and a simple launch, dense for a small resident pool; name the
   fused kernel as the production remedy for the reference grouped mode's
   launches.
3. **Check the three modes' exactness before timing**: each mode equals the
   merged-weight output for each adapter's tokens (float32, `atol = rtol =
   1e-5`), equals PEFT for one adapter, and equals the base for adapter id
   $-1$.
4. **Put the adapter in the prefix cache key**: `RadixCache(key_prefix=...)`
   with the adapter id, and a cache without it returns wrong activations, not
   stale ones; test the hit under adapter $a$, the miss under $b$, and the
   wrong-token negative once.
5. **Size the adapter pool by Che's cache curve**: a pool of $N$ slots under
   Zipf popularity has the hit probability of Che at capacity $N$ (about 0.592
   for 16 slots over 64 adapters), and the miss's load is the adapter's bytes
   over the host-to-device link (20.2 MB rank-16 on Qwen3-0.6B loads in 0.8
   ms at 25 GB/s; 349 MB rank-64 on Qwen3-8B in 14 ms at 25 GB/s or 70 ms at
   5 GB/s).
6. **Pin running requests' adapters** so an eviction never removes an adapter
   in use, admit a request only when a slot is free, and prefetch the next
   $k$ waiting requests' adapters on a second stream to hide the miss's load;
   report the tail time to first token against the miss rate and load time.
7. **Bucket or group by rank** rather than padding every adapter to
   $r\_{\max}$: padding ranks $\lbrace 8, 16, 32, 64 \rbrace$ to 64 reads
   256 rank-units against 120, 2.13 times the bytes; group by rank or use a
   kernel with per-adapter offsets.
8. **Count all three modes' bytes before choosing**: grouped
   $2 A\_{\text{dist}} r(d\_{\text{in}} + d\_{\text{out}})$, gathered
   $2 T r(d\_{\text{in}} + d\_{\text{out}})$, dense
   $2 N r(d\_{\text{in}} + d\_{\text{out}})$ against the base's
   $2 d\_{\text{in}} d\_{\text{out}}$ per projection; at $T = 32$,
   $A\_{\text{dist}} = 4$, $N = 16$, grouped is 9.2% of the base bytes,
   dense 36.6%, gathered 73.3%, serial about four weight passes.
9. **Report the goodput against base-only and serial merge**: under Zipf
   popularity the batched engine's goodput stays near the base-only engine's
   across the loads while the serial engine's saturation falls with the
   adapters in flight; quote the pool hit rate and the load stalls beside the
   curve.
10. **State what the evaluation does not cover**: one base model and one host,
    random rank-16 timing adapters, zero-padded trained adapter for
    correctness, separate pool rather than unified paging, arithmetic rank-64
    load time, and the routing and cascade exercise with its committed items
    rather than a trained router.

### What the Section Establishes <a id="adapt-closing" name="adapt-closing"></a>

An adapter's projection is $y = x W^{\mathsf{T}} + s (x A\_a^{\mathsf{T}})
B\_a^{\mathsf{T}}$: the base term is shared by every token of the step and
only the low-rank term depends on the request, so adapters sharing a base
model can share one batch at the cost of bytes per distinct adapter, not
per-token arithmetic. Merged serving folds one adapter into a replica's
weights and is free per token but serves one adapter; unmerged serving keeps
one base and pays $2 r(d\_{\text{in}} + d\_{\text{out}})$ BF16 bytes per
adapted projection per distinct adapter, and the choice is a traffic
statistic — merging for a dominant adapter, batching for a long tail. The
three modes compute the batched term as grouped (each adapter read once,
$2 A\_{\text{dist}} r(d\_{\text{in}} + d\_{\text{out}})$ bytes), gathered
per token ($2 T r(\cdot)$, growing with the batch) or dense-masked
($2 N r(\cdot)$, growing with the resident pool), with SGMV and BGMV as the
production fused kernels; over Qwen3-0.6B's seven projections at $r = 16$ the
grouped overhead is 0.0229 $A\_{\text{dist}}$ of the base bytes, doubling at
about 44 distinct adapters, while serial merging pays about $A\_{\text{dist}}$
weight passes and loses for every $A\_{\text{dist}} \ge 2$; at $T = 32$,
$A\_{\text{dist}} = 4$, $N = 16$ the byte ranking is grouped (9.2%), dense
(36.6%), gathered (73.3%), serial (about four passes), and the launch ranking
prefers gathered. In the engine the adapter id is a per-token field of the
step batch, adapters live in a pinned LRU pool whose hit rate follows Che's
curve (about 0.592 for 16 slots over 64 Zipf adapters) with prefetching to
hide the load (20.2 MB in 0.8 ms at 25 GB/s; the rank-64 Qwen3-8B adapter,
349 MB, loads in 14 ms at 25 GB/s or 70 ms at 5 GB/s), and mixed ranks are
grouped or bucketed rather than padded to $r\_{\max}$ (padding ranks 8, 16,
32, 64 to 64 reads 2.13 times the bytes). The closing question has a sharp
answer: a prefix computed under one adapter is worth nothing to another,
because the adapter changes every later layer's keys and values, so the prefix
cache's key carries the adapter id and a cache without it returns wrong
activations; routing between models and cascades — the cheap model, the
confidence signal, the random-mixing line and the oracle bound $p\_S +
\min(\delta, q)$ — is the section's one-paragraph relative and its open
exercise.

### Notation for This Section <a id="adapt-notation" name="adapt-notation"></a>

| symbol | meaning |
|---|---|
| $W$, $A\_a$, $B\_a$ | base weight $[d\_{\text{out}}, d\_{\text{in}}]$; adapter factors $[r, d\_{\text{in}}]$ and $[d\_{\text{out}}, r]$ |
| $r$, $s$, $\alpha$ | adapter rank; scaling $s = \alpha/r$ |
| $T$ | tokens in the step |
| $A\_{\text{dist}}$, $N$ | distinct adapters in the step; resident adapters in the pool |
| $d\_{\text{in}}$, $d\_{\text{out}}$ | input and output widths of a projection |
| $r\_{\max}$ | largest rank in a padded batch |
| $p\_S$, $\delta$, $q$ | strong-model accuracy; weak-right-strong-wrong fraction; escalation fraction |
| $N$ slots | adapter pool capacity (16 over 64 adapters in the notebook) |

### Reading the Section's Claims <a id="adapt-reading" name="adapt-reading"></a>

The section makes four kinds of statements. The **identities and derivations**
— the projection $y = x W^{\mathsf{T}} + s (x A\_a^{\mathsf{T}})
B\_a^{\mathsf{T}}$, the bytes of the three modes
$2 A\_{\text{dist}} r(\cdot)$, $2 T r(\cdot)$ and $2 N r(\cdot)$ against the
base's $2 d\_{\text{in}} d\_{\text{out}}$, the 0.0229 per adapter over
Qwen3-0.6B's seven projections at $r = 16$ and the break-even near 44
adapters, the adapter sizes and load times (20.2 MB and 0.8 ms for rank 16 on
Qwen3-0.6B; 349 MB and 14 ms at 25 GB/s or 70 ms at 5 GB/s for rank 64 on
Qwen3-8B), the padded-rank overhead 2.13 for ranks 8, 16, 32 and 64, and the
routing paragraph's random-mixing line and oracle bound $p\_S + \min(\delta,
q)$ — are derivations, and the worked cases check them on numbers small
enough to recompute. The **implementation checks** — each mode equal to the
merged-weight output for each adapter's tokens at `atol = rtol = 1e-5`,
equal to PEFT for one adapter, equal to the base for adapter id $-1$, the
prefix cache's hit under $a$ and miss under $b$, and the cache without the
key returning wrong tokens — are exact to tolerance and fail loudly. The
**model claims** — grouped step time growing about linearly in
$A\_{\text{dist}}$ with a slope near the ideal bytes times a measured
inefficiency, gathering costing a constant proportional to $T$ even at one
adapter, dense masking a constant in $N$, serial merging scaling as
$A\_{\text{dist}}$, the batched goodput staying near base-only under Zipf
popularity while the serial engine's saturation falls, and the pool's hit
rate following Che within a few points with negligible load stalls for the
20.2 MB adapters — are measured on Qwen3-0.6B with the clipped Azure trace
under the stated protocol, with vLLM's adapter serving read from the committed
artifact or run live and the 349 MB load time arithmetic in a table. The
**directions from the literature** — S-LoRA's unified paging and
heterogeneous batching, Punica's SGMV kernel and multi-tenant scheduling,
RouteLLM's routers and FrugalGPT's cascades, and vLLM's adapter-serving flags
— are stated where the section's measurement agrees; the magnitudes are the
notebook's and the host's.

### Summary <a id="summary-9" name="summary-9"></a>

- An adapter's projection is
  $y = x W^{\mathsf{T}} + s (x A\_a^{\mathsf{T}}) B\_a^{\mathsf{T}}$; the
  base term is shared by every token and the low-rank term is per request, so
  adapters sharing a base can share one batch at the cost of bytes per
  distinct adapter, not per-token arithmetic. Merged serving is free per token
  but one adapter per replica; unmerged serves a long tail from one base.
- Three modes: grouped by adapter ($2 A\_{\text{dist}} r(d\_{\text{in}} +
  d\_{\text{out}})$ bytes, each adapter read once, launches per adapter),
  gathered per token ($2 T r(\cdot)$, one launch, bytes grow with the batch)
  and dense-masked ($2 N r(\cdot)$, bytes grow with the resident pool);
  SGMV and BGMV are the production fused kernels.
- Over Qwen3-0.6B's seven projections at $r = 16$ the grouped overhead is
  0.0229 $A\_{\text{dist}}$ of the base bytes, doubling at about 44 distinct
  adapters; serial merging pays about $A\_{\text{dist}}$ weight passes and
  loses for every $A\_{\text{dist}} \ge 2$; at $T = 32$, $A\_{\text{dist}} =
  4$, $N = 16$ the ranking is grouped (9.2%), dense (36.6%), gathered
  (73.3%), serial (about 4 passes).
- In the engine the adapter id is a per-token `adapter_ids` field; a 16-slot
  pool over 64 Zipf adapters follows Che (about 0.592 hit probability) with
  LRU eviction, pinning of running requests and prefetching. A 20.2 MB
  rank-16 adapter loads in 0.8 ms at 25 GB/s; a 349 MB rank-64 adapter on
  Qwen3-8B loads in 14 ms at 25 GB/s or 70 ms at 5 GB/s. Padding ranks 8, 16,
  32, 64 to 64 reads 2.13 times the bytes; group or bucket by rank.
- A prefix computed under one adapter is worth nothing to another: the adapter
  changes every later layer's keys and values, so the prefix cache's key
  includes the adapter id and a cache without it returns wrong activations.
- Routing between models and cascades is the one-paragraph relative: a cheap
  model answers and escalates on confidence, a router picks the model before
  generating; the random-mixing line and the oracle bound $p\_S +
  \min(\delta, q)$ frame the exercise's accuracy-cost curves.
- The notebook checks the three modes' exactness and the cache key first, then
  measures the microbenchmark over $A\_{\text{dist}}$ 1 to 32 at $T = 32$, the
  Zipf curves over 64 adapters for base-only, batched and serial engines, and
  the pool hit rate against Che's curve.

### Exercises <a id="exercises-9" name="exercises-9"></a>

1. **(check) A rank-64 adapter on Qwen3-8B.** Compute the BF16 size of a
   rank-64 adapter on all seven projections of Qwen3-8B (36 layers, hidden
   4,096, intermediate 12,288, key/value width 1,024) and its load time at 25
   and 5 GB/s.
1. **(check) Ranking the three modes.** For $T = 32$, $A\_{\text{dist}} = 4$
   and $N = 16$, rank grouped, gathered, dense-masked, base-only and serial
   merge by bytes and by launches, and say which mode a fused kernel changes.
1. **(derive) The break-even for serial merging.** Derive the break-even
   number of adapters for serial merging against grouped batching, and explain
   why merging one dominant adapter into a separate pass never pays at decode.
1. **(derive) The padded-rank overhead.** Derive the padded-rank overhead when
   ranks $\lbrace 8, 16, 32, 64 \rbrace$ share a batch at $r\_{\max}$, and
   evaluate it against grouping by rank.
1. **(measure) Rank heterogeneity.** Measure rank heterogeneity by padding
   against grouping by rank on the same batch of mixed-rank adapters, and
   report bytes and step time for both.
1. **(measure) Prefetching the next adapters.** Prefetch the next $k$ waiting
   requests' adapters on a second stream and measure the tail time to first
   token at a 70% pool hit rate, predicting the stall from the miss rate and
   the load time first.
1. **(open) Routing between models and cascades.** For Qwen3-0.6B, Qwen3-1.7B
   and Qwen3-4B on a verifiable task, draw accuracy against mean cost per
   query for a confidence router and a learned router against the
   random-mixing line and the oracle bound $p\_S + \min(\delta, q)$, with
   paired intervals over items, and say when a cascade beats the strong model
   alone at lower cost.
1. **(check) The opening cell's memory and pool hit rate.** Compute the memory
   of eight full copies of Qwen3-0.6B against one base plus eight rank-16
   adapters (20.2 MB each), and Che's hit probability for the 16-slot pool
   over 64 Zipf adapters.
