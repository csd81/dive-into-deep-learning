## Workloads and Service Objectives <a id="sec_lm_serving_workloads" name="sec_lm_serving_workloads"></a>

The reader sends two requests to the decoder of
[A Fast Decoder on One GPU](24_chapter_lm-12-inference-01-a-fast-decoder-on-one-gpu.md#sec_lm_fast_decoder)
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
[Prefill and Decode Disaggregation](24_chapter_lm-13-serving-08-prefill-and-decode-disaggregation.md#sec_lm_disaggregation).
An agent trace re-sends a context that grows by each tool call, so its prompts
are long, its output is short and its repeats make the prefix cache of
[Prefix Caching and Shared-Prefix Workloads](24_chapter_lm-13-serving-04-prefix-caching-and-shared-prefix-workloads.md#sec_lm_prefix_caching)
matter. A chat trace with long outputs is the decode-heavy relative, and the
batch-size and capacity questions of
[Continuous Batching and Chunked Prefill](24_chapter_lm-13-serving-02-continuous-batching-and-chunked-prefill.md#sec_lm_continuous_batching)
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
[Prefix Caching and Shared-Prefix Workloads](24_chapter_lm-13-serving-04-prefix-caching-and-shared-prefix-workloads.md#sec_lm_prefix_caching).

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
chapter's treatment of [Energy per Token](24_chapter_lm-05-hardware.md#subsec_lm_hw_energy_token)
gives the decomposition into leakage, static clock power and dynamic power and
the arithmetic that turns a draw into joules per token; this section's sweep
takes a draw every 100 ms and is the serving-side measurement of the same
quantity. At low load the card is mostly idle and each token is charged the
idle power that the step's duration spans; as the batch fills, the same idle
power is divided over more tokens and joules per output token falls. Past the
knee the token rate stops rising while the draw stays near the card's power
limit, so the energy per token is flat or rises slightly. The cost per million
tokens then combines the energy with a price from
[Cost per Token](24_chapter_lm-05-hardware.md#subsec_lm_hw_cost) and the rental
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
[A Fast Decoder on One GPU](24_chapter_lm-12-inference-01-a-fast-decoder-on-one-gpu.md#sec_lm_fast_decoder)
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
hardware chapter's [The Decode Step](24_chapter_lm-05-hardware.md#subsec_lm_hw_decode_step)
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
[Continuous Batching and Chunked Prefill](24_chapter_lm-13-serving-02-continuous-batching-and-chunked-prefill.md#sec_lm_continuous_batching).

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
[Continuous Batching and Chunked Prefill](24_chapter_lm-13-serving-02-continuous-batching-and-chunked-prefill.md#sec_lm_continuous_batching)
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
[The Throughput-Interactivity Frontier](24_chapter_lm-05-hardware.md#subsec_lm_hw_frontier)
draws the same trade in the language of cost per token and latency: its frontier
is the roofline of a batched step, while this section's goodput curve is that
frontier after a queue and an objective are placed on it. Its
[Workloads on the Roofline](19_chapter_computational-performance.md#subsec_hw-two-workloads)
and the language-model hardware chapter's
[The Decode Step](24_chapter_lm-05-hardware.md#subsec_lm_hw_decode_step) give the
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
[A Fast Decoder on One GPU](24_chapter_lm-12-inference-01-a-fast-decoder-on-one-gpu.md#sec_lm_fast_decoder)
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
[Continuous Batching and Chunked Prefill](24_chapter_lm-13-serving-02-continuous-batching-and-chunked-prefill.md#sec_lm_continuous_batching)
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
[Scheduling under Overload](24_chapter_lm-13-serving-05-scheduling-under-overload.md#sec_lm_overload_scheduling)
and the prefix-aware routing of
[KV-Cache Offload, Stores and Prefix-Aware Routing](24_chapter_lm-13-serving-06-kv-cache-offload-stores-and-prefix-aware-routing.md#sec_lm_kv_stores)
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
