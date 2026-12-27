# Serving Systems — Part 1 of 3

Part 1 of 3 of [Serving Systems](14_serving.md).

## Workloads and Service Objectives <a id="sec_lm_serving_workloads" name="sec_lm_serving_workloads"></a>

The reader sends two requests to the decoder of
[A Fast Decoder on One GPU](13_inference-01-a-fast-decoder-on-one-gpu.md#sec_lm_fast_decoder)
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
[Prefill and Decode Disaggregation](14_serving-03-prefill-and-decode-disaggregation.md#sec_lm_disaggregation).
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
chapter's treatment of [Energy per Token](06_hardware.md#subsec_lm_hw_energy_token)
gives the decomposition into leakage, static clock power and dynamic power and
the arithmetic that turns a draw into joules per token; this section's sweep
takes a draw every 100 ms and is the serving-side measurement of the same
quantity. At low load the card is mostly idle and each token is charged the
idle power that the step's duration spans; as the batch fills, the same idle
power is divided over more tokens and joules per output token falls. Past the
knee the token rate stops rising while the draw stays near the card's power
limit, so the energy per token is flat or rises slightly. The cost per million
tokens then combines the energy with a price from
[Cost per Token](06_hardware.md#subsec_lm_hw_cost) and the rental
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
serving form of the graphs of 29.1. The usage of these tools is left to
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
[A Fast Decoder on One GPU](13_inference-01-a-fast-decoder-on-one-gpu.md#sec_lm_fast_decoder)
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
hardware chapter's [The Decode Step](06_hardware.md#subsec_lm_hw_decode_step)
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
[The Throughput-Interactivity Frontier](06_hardware.md#subsec_lm_hw_frontier)
draws the same trade in the language of cost per token and latency: its frontier
is the roofline of a batched step, while this section's goodput curve is that
frontier after a queue and an objective are placed on it. Its
[Workloads on the Roofline](19_chapter_computational-performance.md#subsec_hw-two-workloads)
and the language-model hardware chapter's
[The Decode Step](06_hardware.md#subsec_lm_hw_decode_step) give the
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
[A Fast Decoder on One GPU](13_inference-01-a-fast-decoder-on-one-gpu.md#sec_lm_fast_decoder)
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
[Scheduling under Overload](14_serving-02-scheduling-under-overload.md#sec_lm_overload_scheduling)
and the prefix-aware routing of
[KV-Cache Offload, Stores and Prefix-Aware Routing](14_serving-02-scheduling-under-overload.md#sec_lm_kv_stores)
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

The reader runs 30.1's static batch of eight on mixed-length requests. The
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
the query's own offset. A decode row has $q\_\text{pos} = \text{kv\\_len}$ and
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
`d2l.StaticKVCache` of [A Fast Decoder on One GPU](13_inference-01-a-fast-decoder-on-one-gpu.md#fast-cache),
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
30.1's batch server: admit only when $B = 8$ requests are waiting, prefill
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
[Prefill and Decode Disaggregation](14_serving-03-prefill-and-decode-disaggregation.md#sec_lm_disaggregation)
and the simulator of [Scheduling under Overload](14_serving-02-scheduling-under-overload.md#sec_lm_overload_scheduling)
use. Sampling randomness is tied to `(request, position)` with a per-request
generator rather than to a single global stream, so that preemption and
recompute in 30.5, which change the order and the steps in which a request is
served, change timing but not outputs; with a global stream, two runs of the
same request would draw different tokens whenever the schedule differed.

### The Token Budget and the Free Chunk <a id="cb-budget" name="cb-budget"></a>

The token budget is the scheduler's second resource after the slot count. It
caps the total tokens a single step may contain — decode rows plus prefill
chunk tokens — and it is the same quantity as vLLM's `--max-num-batched-tokens`
and SGLang's chunked-prefill budget. Why a budget helps follows from the two
roofs of the hardware chapter's [The Decode Step](06_hardware.md#subsec_lm_hw_decode_step):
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
[Structured Outputs and Constrained Decoding](11_agents.md#sec_lm_structured_outputs)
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

The engine's deterministic mode is [Deterministic and Batch-Invariant Inference](13_inference-01-a-fast-decoder-on-one-gpu.md#sec_lm_deterministic_inference)'s
`d2l.det_mode` applied to the ragged step. A ragged step's shapes — the number
of decode rows, the chunk sizes, the co-batched requests — vary from step to
step, so the batch-invariance question is sharper here than in 29.3's
single-stream test: under `det_mode` the engine's logits at every generated
position must be bitwise equal to its own batch-one run of the same request
across policies, chunk sizes and co-batched neighbors, or the first operation
that diverges is named and the fallback recorded. The notebook's deterministic
cell makes that comparison and reports tokens per second in both modes, so the
cost of invariance on the ragged step is a measured number rather than an
assumption. The ragged step is not captured in a CUDA graph — its shapes
change every iteration — and the graphs of 29.1's pure-decode step remain the
graph relative for a fixed batch; the exercise asks how much of the gap to
vLLM the graphs would close on the pure-decode steps.

### What the Notebook Measures <a id="cb-notebook" name="cb-notebook"></a>

The notebook asks what continuous batching and chunked prefill do to
throughput, tail time to first token and tail inter-token latency on one
trace, and whether a fitted step model predicts it. The model is Qwen3-0.6B;
the engine is `d2l.RaggedLM` over 29.1's slots, the clipped Azure conversation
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

The deterministic-mode cell runs the engine under `d2l.det_mode` (29.3) and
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
two terms of [The Decode Step](06_hardware.md#subsec_lm_hw_decode_step),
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
position $p = \text{kv\\_len}$, the slot's cache holds keys at absolute columns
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
30.2 rows of `lm-serving-curves-t1` (one row per policy, budget, load, seed,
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
[A Fast Decoder on One GPU](13_inference-01-a-fast-decoder-on-one-gpu.md#sec_lm_fast_decoder)'s;
the decode attention kernel that the chunked step calls for long caches is
[Decode Attention Kernels](13_inference-01-a-fast-decoder-on-one-gpu.md#sec_lm_decode_kernels)'s;
the batch-invariance contract applied to the ragged step is
[Deterministic and Batch-Invariant Inference](13_inference-01-a-fast-decoder-on-one-gpu.md#sec_lm_deterministic_inference)'s.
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
30.1's static batch and queueing curve are the policy this section replaces;
[Paged KV Memory](#sec_lm_paged_kv)
replaces the slot store's fixed slab with blocks so the cache room in the
scheduler's admission test stops being a slot count;
[Prefix Caching and Shared-Prefix Workloads](#sec_lm_prefix_caching)
lets two requests share prefill blocks, so a chunk that would be prefilled is
skipped on a hit;
[Scheduling under Overload](14_serving-02-scheduling-under-overload.md#sec_lm_overload_scheduling)
adds shedding and preemption to the scheduler's four moves;
[Prefill and Decode Disaggregation](14_serving-03-prefill-and-decode-disaggregation.md#sec_lm_disaggregation)
uses the `add(req, prefilled=True)` hook to hand a computed prefix into another
pool. The speculative decoding and multi-token prediction of
[Speculative Decoding](13_inference-02-speculative-decoding.md#sec_lm_speculative)
and [Drafters and Multi-Token Prediction](13_inference-02-speculative-decoding.md#sec_lm_drafters)
add rows with $T = \gamma + 1$ or a tree's tokens to the same ragged step, and
the structured-output masks of
[Structured Outputs and Constrained Decoding](11_agents.md#sec_lm_structured_outputs)
are the other CPU work between steps. The hardware chapter's
[The Decode Step](06_hardware.md#subsec_lm_hw_decode_step) and
[The Throughput-Interactivity Frontier](06_hardware.md#subsec_lm_hw_frontier)
supply the step-time formula and the ridge that set the token budget; the
roofline's optimum batch is the same $P/\beta$ comparison asked at the level
of a batch rather than a chunk.

### Limits of the Evidence <a id="cb-limits" name="cb-limits"></a>

The evidence is one model, one host, one trace and one reference engine. The
model is Qwen3-0.6B with 28 layers, eight key-value heads and the tied head of
29.1; a larger model has a different balance of weight bytes and cache bytes,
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
make, and those are 30.3 and 30.4.

The simulator is calibrated on the same host and model and compared with three
live loads per policy; its bands are only as good as the fitted step model and
the golden-schedule test, which checks order but not GPU time. The from-scratch
`RaggedLM` trails vLLM, and the notebook's profile attributes the gap to idle
time between kernels rather than kernel time; closing that gap needs graphs on
the pure-decode steps and the kernels of 29.2, neither of which the ragged step
uses. The ragged step is not captured in a graph, so its step time includes
the host launch cost of every kernel; the step-time sweep measures the launch
overhead in `t_ovh` and the limits section of 29.1's graph analysis applies to
it. The deterministic mode's cost is measured only on this engine and model,
and the structured-output masks are named as the next CPU cost but not measured
in a live structured-output arm; the exercise asks for that arm. The sweep's
budgets 64, 256 and 1,024 are three points around the free chunk, not a search
for the optimum, and the queueing and overload behavior past saturation is
[Scheduling under Overload](14_serving-02-scheduling-under-overload.md#sec_lm_overload_scheduling)'s.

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
step is not settled. The weighted fairness and classes of 30.5 are the next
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
[Speculative Decoding](13_inference-02-speculative-decoding.md#sec_lm_speculative)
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
thing to replace, with blocks in 30.3.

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
  is the hand-off hook for 30.8.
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
  computation overlap that work. The engine's deterministic mode is 29.3's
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
   $\lceil n/(\text{token\\_budget} - \text{max\\_num\\_seqs}) \rceil$ steps and
   no decode starves; say what breaks when `max_num_seqs` equals the budget.
1. **(measure) The budget sweep at 0.9 saturation.** Run the budget sweep at
   0.9 of each policy's saturation, predict the inter-token knee from the
   fitted $c\_\text{free}$ before looking at the curve, and compare the
   measured knee with the prediction.
1. **(measure) Graphs on the pure-decode steps.** After warm-up, capture the
   pure-decode steps through 29.1's `decode_step`, predict from the profile
   how much of the gap to vLLM they close and which cause remains, and measure
   the gap closed.
1. **(open) Structured output ahead of the step.** Build a structured-output
   arm with the grammar masks of
   [Structured Outputs and Constrained Decoding](11_agents.md#sec_lm_structured_outputs)
   computed on the critical path and one step ahead on a second thread, and
   report the tail inter-token latency of both at three offered loads.
1. **(check) Static utilization.** For the four requests of 10, 20, 40 and 80
   output tokens, compute the slot utilization and the idle fraction; compare
   with $1/H\_4$ for exponential lengths and say which policy moves the
   utilization toward one.

## Paged KV Memory <a id="sec_lm_paged_kv" name="sec_lm_paged_kv"></a>

The reader runs 30.2's engine with a fixed 8 GiB pool at a load above the slot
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
| paged blocks of $B$ | at most $B - 1$ (mean $(B - 1)/2$ for uniform residue) | none: every free block is usable | yes; removed by sharing in 30.4 |

The distinction matters because the fixes are different. Paging does not shrink
the cache; it removes the waste around the cache. The bytes per token of a real
key and value are unchanged by paging, and shrinking those bytes is a different
axis — [KV-Cache Quantization](13_inference-03-kv-cache-quantization.md#sec_lm_kv_quantization)
reduces the bits stored per entry and
[Latent Attention and Cross-Layer KV Sharing](15_architectures-02-latent-attention-and-cross-layer-kv-sharing.md#sec_lm_mla)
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
per layer for keys and one for values, with shape $[\text{num\\_blocks}, B,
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
protocol of [A Fast Decoder on One GPU](13_inference-01-a-fast-decoder-on-one-gpu.md#fast-invariants)
(`append`, `view`, `copy_slot`, `copy_cols`, `reset`, `nbytes`) and the
`KVManager` methods that 30.2's scheduler and ragged forward need, plus the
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
[Decode Attention Kernels](13_inference-01-a-fast-decoder-on-one-gpu.md#sec_lm_decode_kernels)
with one indirection. The contiguous kernel walks a slab from column zero to
`kv_len`; the paged kernel walks logical positions $t = 0, \dots,
\text{kv\\_len} - 1$, computes `physical = table[row, t // B]` and `offset = t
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
as 30.2's ragged forward.

The reference gather is the straightforward version a reader can check by
hand. For each layer it allocates a contiguous buffer of $\ell$ key columns and
$\ell$ value columns, copies each block's tokens from its physical position
into logical positions $jB, \dots$, then runs an explicit attention over the
buffer. It is exact to a float tolerance and deliberately slow: the copy reads
and writes the whole cache once per layer per attention call, so on a long
context the gather can dominate the step time and hide the kernel's cost. The
notebook therefore reports the gather time separately from the kernel time and
uses 29.2's `paged_decode_attention` as the fast path inside `RaggedLM`; the
exactness cells compare the reference gather, the paged kernel and the
contiguous attention against each other at $B$ in $\lbrace 1, 4, 16 \rbrace$
with float32 and `atol = 1e-5`, and the end-to-end logits of `RaggedLM` on
`PagedKV` against the full-sequence forward at `atol = rtol = 1e-4`.

The cost of the indirection is a few percent and depends on the block size.
On the notebook's host and at 32,768 tokens, 29.2's kernel reads a paged cache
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
prefix cache of 30.4 extends the same table with blocks that are shared across
requests rather than within one request's samples; `adopt_prefix` is the
operation that installs such blocks in a new sequence's table.

### What the Notebook Measures <a id="paged-notebook" name="paged-notebook"></a>

The notebook asks how much concurrency paging buys for the same pool and what
the block size costs. The model is Qwen3-0.6B; the engine is `RaggedLM` with
30.2's chunked scheduler at a budget of 256 and `max_num_seqs = 128`; both
stores are given an 8 GiB pool, and the equality is asserted after tables and
scratch to within 1%. The opening cell runs 30.2's engine on the slot store at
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
$\lbrace 1, 4, 16 \rbrace$; 29.2's paged kernel against the reference at the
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
the prefix hit rate on the Mooncake excerpt as a preview of 30.4 (hits only on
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
exactly. The reused pieces are `d2l.KVCache` and `KVPolicy.make_cache` of 29.1,
`d2l.paged_decode_attention` of 29.2, `d2l.KVManager`, `d2l.SlotKV`,
`d2l.RaggedLM`, `d2l.ContinuousScheduler`, `d2l.ServeStepModel` and
`d2l.SimExecutor` of 30.2, `d2l.config_memory` for the hybrid-state table, and
`d2l.load_trace`, `d2l.replay` and `d2l.latency_report` of 30.1.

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
stores whole blocks (30.4), so a match can share at most the blocks on which two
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
exercise's sweep with 29.2's kernel inside the engine, and they are the
kernel-side half of the block-size choice: $B$ large enough that the address
cost is negligible, small enough that waste and prefix granularity stay small.

The reference gather's cost is different and is reported separately. For a
batch of 32 sequences at 32,768 tokens, one layer's contiguous buffer holds
$32 \times 32{,}768 \times 4{,}096$ bytes (keys and values, eight key–value
heads of width 128 at two bytes) = 4.29 GB, copied from the pool and copied
back out by attention; the gather reads and writes the cache at least once
before attention reads it, so its time grows with the batch times the context
and can dominate the layer's decode time at long contexts. The notebook's
step-time sweep reports the gather arm beside the 29.2 kernel arm so the gap
is attributed to the copy rather than to paging; `PagedKV`'s `view` returns the
block table and the pool to the kernel, and the kernel walks them without
materializing a contiguous buffer. The `d2l.paged_attention_online` helper is
the online-softmax check only: it iterates over the blocks in table order,
applies the merge identity of [eq_online-softmax](16_chapter_attention-02-positional-information.md#eq_online-softmax)
block by block, and matches the gather's output, which is the identity the
kernel relies on. The paged kernel is also where the block size meets 29.2's
split-KV: the split over the key axis walks logical blocks rather than the
contiguous columns, and the split count follows `kv_len` as in 29.3's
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
29.2's kernel against the reference, `RaggedLM`'s logits on `PagedKV` against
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
hit rates), the 30.3 rows of the curves file with one row per store, load and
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
[A Fast Decoder on One GPU](13_inference-01-a-fast-decoder-on-one-gpu.md#sec_lm_fast_decoder)'s;
the decode kernel the paged variant modifies is
[Decode Attention Kernels](13_inference-01-a-fast-decoder-on-one-gpu.md#sec_lm_decode_kernels)'s.
[Prefix Caching and Shared-Prefix Workloads](#sec_lm_prefix_caching)
builds the radix tree on the same blocks and extends reference counting across
requests; block-size waste and the allocation's prefix granularity are its
concern as much as this section's.
[Scheduling under Overload](14_serving-02-scheduling-under-overload.md#sec_lm_overload_scheduling)
frees a preempted request's blocks through the allocator and recomputes;
[KV-Cache Offload, Stores and Prefix-Aware Routing](14_serving-02-scheduling-under-overload.md#sec_lm_kv_stores)
moves blocks between tiers and
[Prefill and Decode Disaggregation](14_serving-03-prefill-and-decode-disaggregation.md#sec_lm_disaggregation)
hands transferred blocks in through `adopt_prefix`. The architectural relatives
shrink the values rather than the waste: grouped-query attention and the
reductions of [The KV Cache and Cache Reduction](17_chapter_transformers-01-the-transformer-block.md#sec_kv-cache),
cache quantization in [KV-Cache Quantization](13_inference-03-kv-cache-quantization.md#sec_lm_kv_quantization),
and latent attention in
[Latent Attention and Cross-Layer KV Sharing](15_architectures-02-latent-attention-and-cross-layer-kv-sharing.md#sec_lm_mla).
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

The block-size sweep's hit-rate preview is a preview of 30.4 on a downscaled
Mooncake excerpt and not a prefix-cache measurement; the downscaling (one
512-token block id to one 32-token page) changes the absolute hit rate and is
stated with the rows. The recurrent-state figures for Qwen3.5-2B are arithmetic
from the configuration, not measured by an engine; the hybrid allocator itself
is the production relative named, not implemented in the notebook, and the
sliding-window and recurrent operations of the assignment's Part B are the
toy that tests their invariants. The reference gather's cost is reported
separately and is not a claim about production kernels; 29.2's paged kernel is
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
30.4 matches whole blocks; a pair of requests that agree on 20 tokens share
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
preempts requests, recomputes or swaps them (30.5), and a priority class may
want to evict another class's shared blocks. An allocator that makes eviction
and recompute decisions with the block's reference count, its tier and its
tenant's objective as inputs, and the fragmentation that results under
overload, is the next section's and 30.6's territory.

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
   that uses 29.2's paged kernel is the one that measures the indirection, and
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
random operations check before any timing. The paged read is 29.2's decode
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
- The paged read is 29.2's decode kernel with the block-table indirection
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
   and three contexts with 29.2's kernel inside the engine, and attribute the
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
`scheduler.py` of Part A (30.2's three policies, token budget, admission and
preemption by recomputation per 30.5), `block_alloc.py` and `paged_kv.py` of
Part B (this section's allocator and store with invariants I1 to I5),
`radix.py` of Part C (30.4's prefix cache), and optionally the Part D
speculator of 29.4 with `PagedKV.truncate` as rollback. The checks are the
allocator invariants under 20,000 random operations at two seeds, paged
attention against contiguous attention at `atol = rtol = 1e-5`, engine logits
against the full forward at chunk sizes 1, 7, 64 and 512 at `1e-4`, batch
invariance under 29.3's `det_mode`, prefix hit counts equal to
`d2l.oracle_hit_rate` at unbounded capacity, throughput and tail latencies
within the committed reference's bands, and an optional speculation arm with
greedy equality and a chi-square test of the first sampled token; the
references are committed as `lm-a10-trace` and `lm-a10-reference`. The written
analysis asks five questions — fit the step model, locate each policy's knee,
choose the block size with this section's formula, attribute the gap to vLLM
from a profile, and measure the cost of deterministic mode and the first
operation that breaks invariance — each at most 250 words with a plot.

## Prefix Caching and Shared-Prefix Workloads <a id="sec_lm_prefix_caching" name="sec_lm_prefix_caching"></a>

The reader runs 30.3's engine on a trace in which every request starts with the
same 512-token system prompt. The opening cell counts the prefill tokens
recomputed: every request pays for the prompt again, 512 tokens each time
against a cache that could hold them for all of them. The question is which
requests may share a prefix and how the shared blocks are found quickly; the
answer is a radix tree over page-aligned token runs whose hits are a property
of the workload, stored as blocks by the allocator of
[Paged KV Memory](#sec_lm_paged_kv).
The closing question — what happens when the shared blocks do not fit on the
GPU — is the store and routing problem of
[KV-Cache Offload, Stores and Prefix-Aware Routing](14_serving-02-scheduling-under-overload.md#sec_lm_kv_stores).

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
[Serving Many Adapters](14_serving-03-prefill-and-decode-disaggregation.md#sec_lm_multi_model_serving).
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
| adapter id | LoRA changes keys and values in every layer | the request's adapter (30.9) |
| token ids of the prefix | the prefix is the content being shared | tokenizer and chat template |
| absolute positions from zero | rotary keys depend on absolute position | the prompt's positions |
| cache dtype and quantization | different storage formats hold different bits | the cache configuration (29.6) |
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
values of that prefix's last page, obtained from the allocator of 30.3. A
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
once, forked with copy-on-write to the $n$ samples (30.3), and read once for
all $n$ rows by the shared-prefix attention kernel below; the group sampling of
[Section 25.5](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_rl_systems) and the best-of-$n$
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
the store and routing tiers of 30.6 answer the second.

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
attention of [Decode Attention Kernels](13_inference-01-a-fast-decoder-on-one-gpu.md#sec_lm_decode_kernels)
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
book's form of the read, built on 29.2's kernel; Hydragen and FlashInfer's
cascade inference are the production forms the cell names and does not build.

The saving is in cache reads and blocks. With $n$ samples of prompt length $P$
and suffix length $T$ (the prompt is the shared prefix and each sample's
generated tokens are its suffix), the independent rows read
$n (P + T) k\_{\text{KV}}$ bytes per step, while the shared-prefix kernel
reads $P k\_{\text{KV}}$ bytes of prefix once plus $n T k\_{\text{KV}}$ bytes
of suffixes: the prefix's bytes are read once instead of $n$ times, a saving
of $(n - 1) P k\_{\text{KV}}$ bytes per step. In blocks the prefix is
$\lfloor P/B \rfloor$ shared blocks plus $n \lceil T/B \rceil$ suffix blocks
rather than $n \lceil (P + T)/B \rceil$ blocks; the copy-on-write fork of 30.3
uses the same count. At $n = 8$, $P = 512$, $T = 128$ and Qwen3-0.6B's
$k\_{\text{KV}} = 114{,}688$ bytes, the independent rows read
$8 \times 640 \times 114{,}688 = 587$ MB per step and the shared kernel reads
$512 \times 114{,}688 + 8 \times 128 \times 114{,}688 = 58.7 + 117.4 = 176$ MB
— a 70% reduction in cache bytes, and the step time at $n$ in $\lbrace 1, 8,
32 \rbrace$ in the notebook's cell shows the step scaling as one prefix plus
$n$ suffixes rather than $n$ prefixes. The prefix blocks are
$512 \times 114{,}688 = 58.7$ MB, which is why 30.3's figure for a 512-token
shared prompt is the memory target of this kernel; the suffix reads scale with
$n$ and are the batch's own work.

The kernel is not only a decode optimization: a **full-prompt hit** still
recomputes the last prompt token, as the tree's cap requires, so the
shared-prefix kernel's row for a fully cached prompt batches the last token's
query against the prefix's blocks (the prefix is read once for all $n$ rows
even though each row needs its last token's logits) and then the $n$ sampled
suffixes start. The notebook's shared-prefix attention cell measures 29.2's
kernel reading the prefix blocks once for $n$ rows against $n$ independent
reads at $n$ in $\lbrace 1, 8, 32 \rbrace$, and compares the step times with
the byte ledger's prediction: one prefix plus $n$ suffixes, not $n$ prefixes.
The ledger row is the kernel's reading of `blocks_of` for the shared prefix
and the $n$ suffix tables; a row whose measured bytes contradict the ledger is
the same audit as 29.1's stage table.

### What the Notebook Measures <a id="prefix-notebook" name="prefix-notebook"></a>

The notebook asks how much prefill a prefix cache saves on three workloads,
and whether the measured hit count equals the oracle. The model is Qwen3-0.6B;
the engine is `RaggedLM` over `PagedKV` at $B = 16$ with 30.2's chunked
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
$\lfloor P/B \rfloor + n \lceil (T + r)/B \rceil$ of 30.3 and the prefill
saved by matching the shared prompt are both checked. The shared-prefix
attention cell measures 29.2's kernel reading the prefix blocks once for $n$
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
with `fork` and `adopt_prefix` and `d2l.BlockAllocator` of 30.3,
`d2l.paged_decode_attention` of 29.2, `d2l.ContinuousScheduler` with the
`'lpm'` ordering of 30.2, `d2l.load_trace` with the Mooncake hash ids of 30.1,
and 25.5's group sampling restated as the $n$-sample fork.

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
30.2's chunked scheduler, and the page size 16 tokens unless a cell compares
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
30.3's allocator. The arms — cache off, cache on with first-come-first-served
admission, and cache on with longest-prefix-match admission — run the capacity
sweep from 10% to 100% of the pool in the simulator (five seeds) and three
live capacity points (three seeds), with a live point outside the seed band
widened by 15% flagged. The longest-prefix-match arm reports the maximum wait
beside the hit rate, and the aging parameter is swept in the exercise. The fork
cell reports the block counts against 30.3's formula exactly and the prefill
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
form, and the section measures 29.2's kernel rather than building either. The
**Mooncake** paper and the FAST'25 traces give the hash-id workload and the
reuse structure of real traffic; **Large Language Monkeys** gives the repeated-
sampling workload whose $n$ samples are the fork and shared-kernel cell.

The rest of the chapter is the tree's neighbours. The chunked scheduler of
[Continuous Batching and Chunked Prefill](#sec_lm_continuous_batching)
supplies the waiting-queue ordering that the `'lpm'` policy replaces, and the
cache keys' adapter field is the serving half of
[Serving Many Adapters](14_serving-03-prefill-and-decode-disaggregation.md#sec_lm_multi_model_serving);
the store that holds shared blocks beyond the GPU's capacity is
[KV-Cache Offload, Stores and Prefix-Aware Routing](14_serving-02-scheduling-under-overload.md#sec_lm_kv_stores),
and the router that sends requests to the replica holding their prefix is its
routing half. The disaggregation hand-off of
[Prefill and Decode Disaggregation](14_serving-03-prefill-and-decode-disaggregation.md#sec_lm_disaggregation)
uses `adopt_prefix` to install a transferred prefix. The positional condition
is [Positional Information](16_chapter_attention-02-positional-information.md#sec_positional-information)'s;
the non-prefix reuse that this section excludes as approximate is the KV-cache
selection and eviction literature of
[KV-Cache Eviction and Selective Reading](13_inference-03-kv-cache-quantization.md#sec_lm_kv_eviction).
The appendix's [Model Serving](37_chapter_appendix-tools-for-deep-learning.md#sec_model_serving)
with its toy prefix cache ([fig_tools_prefix_cache](37_chapter_appendix-tools-for-deep-learning.md#fig_tools_prefix_cache))
is superseded by this section; Smola's efficiency notes give the
copy-against-recompute framing of the capacity question, and
[Inside vLLM](https://blog.vllm.ai/2025/09/05/anatomy-of-vllm.html) describes
prefix caching in the production manager. The workloads' group sampling is
[Section 25.5](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_rl_systems)'s, and the best-of-$n$
sampling of reasoning models is the parallel-sample relative.

### Limits of the Evidence <a id="prefix-limits" name="prefix-limits"></a>

The evidence is one model, one host, three traces and page-level caching. The
model is Qwen3-0.6B; the engine is the book's `RaggedLM` over `PagedKV` at
$B = 16$, and the shared-prefix kernel is 29.2's kernel called through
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
replicas are 30.6's, and the capacity sweep stops at one GPU's pool. Finally,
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
[Scheduling under Overload](14_serving-02-scheduling-under-overload.md#sec_lm_overload_scheduling)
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
remote store (30.6), and a fleet of replicas has the prefix on one replica and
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
   plus $n$ suffix reads, not $n$ prefixes; check the blocks against 30.3's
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
unbounded capacity, the allocator invariants inherited from 30.3, the fork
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
  capacity pressure the miss returns, which is 30.6's store and routing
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
