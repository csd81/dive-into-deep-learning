# Agents and Tool Use <a id="chap_lm_agents" name="chap_lm_agents"></a>

## Table of Contents

Five sections: [Tool Calling](#sec_lm_tool_calling), [Structured Outputs and Constrained Decoding](#sec_lm_structured_outputs), [Agent Loops and Harnesses](#sec_lm_agent_loops), [Training Agents with Reinforcement Learning](#sec_lm_agentic_rl), and [Evaluating and Securing Agents](#sec_lm_agent_eval).

The reader has prompted a model, fine-tuned it and trained it with a verifier;
a model that only emits text can be asked a question, while a model that emits
actions can be given a job. This chapter turns the models of
[Chapter 18](02_pretrained.md#chap_lm_pretrained) through
[Chapter 26](10_reasoning.md#chap_lm_reasoning) into agents: systems that call
a tool, read what comes back, run code and keep going over many turns.

The sections follow the path from one tool call to a trained and evaluated
agent: [Section 27.1](#sec_lm_tool_calling) asks how a model asks for a tool and
how the asking is measured; [Section 27.2](#sec_lm_structured_outputs) keeps an
output parseable; [Section 27.3](#sec_lm_agent_loops) asks what makes an agent
loop succeed; [Section 27.4](#sec_lm_agentic_rl) trains an agent when part of
every trajectory was written by the environment; and
[Section 27.5](#sec_lm_agent_eval) judges an agent for reliability and cost and
attacks it through what it reads. Background comes from
[Chapter 25](09_rl.md#chap_lm_rl), [Chapter 19](03_encoders.md#chap_lm_encoders)
and [Section 18.3](02_pretrained.md#sec_lm_prompting); prefix caching is
[Section 30.4](14_serving-01-workloads-and-service-objectives.md#sec_lm_prefix_caching),
and KV-cache compression is [Section 29.6](13_inference-03-kv-cache-quantization.md#sec_lm_kv_quantization)
and [Section 29.7](13_inference-03-kv-cache-quantization.md#sec_lm_kv_eviction).

Running examples use the Qwen3 ladder through `d2l.load_hf`: Qwen3-1.7B for
tool calling and pass<span></span>$^k$ on function calls, Qwen3-0.6B for constrained decoding
at T0 and the T1 search agent, Qwen3.5-4B as the agent of
[Section 27.3](#sec_lm_agent_loops) and [Section 27.5](#sec_lm_agent_eval) (with
Qwen3-4B as fallback under the pilot rule: the smallest model whose base
configuration solves at least 20% of the ten development tasks), Qwen3.5-2B for
the second tool-call format, and Qwen3-8B synthesizing the search questions of
[Section 27.4](#sec_lm_agentic_rl) at T2. All are Apache-2.0, revisions are
pinned, and notebooks commit logs, trajectories and evaluation rows to `DATA_HUB`
so analysis cells run without a GPU.

## Resources and Further Reading <a id="resources-and-further-reading" name="resources-and-further-reading"></a>

All links are freely accessible. If you read only three, read Anthropic's
*Building Effective Agents*, the Hugging Face *Agents Course* and the Berkeley
*Advanced LLM Agents* course page.

**Courses**

- [Berkeley LLM Agents (Fall 2024)](https://llmagents-learning.org/f24) and [Advanced LLM Agents (Spring 2025)](https://rdi.berkeley.edu/adv-llm-agents/sp25): tools, planning, code agents, agentic RL and safety.
- [Hugging Face Agents Course](https://huggingface.co/learn/agents-course/unit0/introduction) and [MCP Course](https://huggingface.co/learn/mcp-course/unit0/introduction): runnable smolagents and MCP examples.
- [Stanford CS224N](https://web.stanford.edu/class/cs224n/), [CMU 11-711](https://cmu-l3.github.io/anlp-spring2026), [Berkeley CS288](https://cal-cs288.github.io/sp26), [Princeton COS 484](https://princeton-nlp.github.io/cos484) and [CMU 11-766](https://www.beri.net/learning/cmu-11-766-llm-applications-spring-2026): agents, tool use, systems and safety.

**Building and securing agents**

- Anthropic: [Building Effective Agents](https://www.anthropic.com/engineering/building-effective-agents), [Effective Context Engineering](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents), [Writing effective tools](https://www.anthropic.com/engineering/writing-tools-for-agents) and [Agent Skills](https://www.anthropic.com/engineering/equipping-agents-for-the-real-world-with-agent-skills) (with the [Agent Skills standard](https://agentskills.io/)).
- Lilian Weng, [LLM Powered Autonomous Agents](https://lilianweng.github.io/posts/2023-06-23-agent/), and Chip Huyen, [Agents](https://huyenchip.com/2025/01/07/agents.html): planning, memory, tool-use taxonomy and failure modes.

**Models, parsers and code bases**

- Qwen's [Function Calling](https://qwen.readthedocs.io/en/latest/framework/function_call.html): template and parser conventions of [Section 27.1](#sec_lm_tool_calling).
- [mini-swe-agent](https://github.com/SWE-agent/mini-swe-agent), [smolagents](https://github.com/huggingface/smolagents), [Outlines](https://github.com/dottxt-ai/outlines), [XGrammar](https://github.com/mlc-ai/xgrammar), [verl](https://github.com/verl-project/verl) and [AReaL](https://github.com/inclusionAI/AReaL): external oracles of [Section 27.3](#sec_lm_agent_loops), CodeAct, constrained-decoding oracles of [Section 27.2](#sec_lm_structured_outputs), and multi-turn RL references of [Section 27.4](#sec_lm_agentic_rl).

## Tool Calling <a id="sec_lm_tool_calling" name="sec_lm_tool_calling"></a>

The chat model of [Chapter 18](02_pretrained.md#chap_lm_pretrained) multiplies a
three-digit number by a two-digit number and gets it wrong. Asked to use a
calculator, it writes something no program can parse. A tool call is not a special
faculty of the model: it is a structured assistant turn in the chat template, and
the tool's answer is another turn; calling a tool is text generation, measured like
any other output. The opening cell sends 200 seeded products to Qwen3-1.7B with
and without a calculator through `d2l.tool_chat` and prints exact-match accuracy,
the prompt-token overhead of the schema, and one rendered prompt.

### The Tool Turn <a id="tc-turn" name="tc-turn"></a>

A tool is a JSON schema (name, description, typed parameters) that the chat
template renders into the system prompt via its `tools` argument; the model emits
the call as ordinary text in the assistant turn. Qwen3 writes a JSON object
inside `<tool_call>` tags; Qwen3.5 writes `<function=name>` with
`<parameter=key>` lines. A wrong parser returns no calls silently, so a run that
ignores the count looks like a model refusing to use tools;
`d2l.parse_tool_calls(text, fmt='qwen3', schemas=...)` returns remaining text and
`ToolCall` records with errors instead of raising.

The result is a tool turn (Qwen3: a user turn with `<tool_response>`; Qwen3.5:
its own wrapper), i.e. text appended to the conversation. Schema tokens are paid
every turn; `d2l.ToolRegistry.execute` truncates results to 2,000 characters
because a 50 KB result is a context overflow. Result text shares the instruction
channel, so the model cannot tell data from an order by syntax — injection
through tool output is covered in [Section 27.5](#sec_lm_agent_eval). Parallel
calls are several blocks in one turn; dependent calls take two rounds.

`d2l.ToolRegistry` holds callables and schemas: `.add(fn)` derives the schema
with `d2l.function_to_schema`, `.schemas` feeds the template, and `.execute(call)`
validates, runs, truncates and returns a string, never raising. Errors are
classified so they can be counted and, for repairable ones, returned to the
model.

| error | meaning | goes back to the model? |
|---|---|---|
| `E_NONE` | no call when one was expected | no |
| `E_SPURIOUS` | call on an item that needs none | no |
| `E_SYNTAX` | malformed call block | yes, as `Error:` with one retry |
| `E_TRUNC` | cut off by the token budget | yes, with one retry |
| `E_UNKNOWN_TOOL` | name not in the schema | yes, with one retry |
| `E_SCHEMA` | arguments do not match the schema | yes, with one retry |
| `E_VALUE` | argument outside the allowed range | yes, with one retry |
| `E_SELECTION` | wrong tool among the available ones | no |
| `E_COUNT` | wrong number of calls | no |
| `E_EXECUTION` | the tool raised or timed out | yes, with one retry |

```python
text, calls = d2l.parse_tool_calls(reply, fmt="qwen3", schemas=registry.schemas)
for call in calls:                         # errors are recorded, never raised
    result = registry.execute(call)        # validated, run, truncated to 2,000 chars
    messages.append({"role": "tool", "content": result})
```

### Toolformer, Prefix Stableness and Training Data <a id="tc-training" name="tc-training"></a>

Toolformer's self-supervised insertion compares losses with and without a
candidate call and its result, keeping the call when the gain exceeds a
threshold:
$$\min\left(L(\text{none}), L(\text{call text})\right) - L(\text{call and result}) \ge \tau,$$
where the minimum rules out a gain that comes only from the call text in
context. On 30 seeded arithmetic sentences with Qwen3-0.6B, a correct result gives
a positive gain and a corrupted one a negative gain.

Current data are synthetic traces kept only if they execute, plus agentic RL
([Section 27.4](#sec_lm_agentic_rl)); every trace is verified for format,
execution and semantics. `d2l.make_tool_traces` writes six training families and
asserts no training function name occurs among held-out evaluation functions.
The mix matters more than count: only successful single calls teach over-calling
on irrelevance items and never teach recovery from an `Error:`.

Per-turn samples must be exact prefixes of the inference prompt: with a
prefix-stable template, per-turn masked losses equal the masked full-sequence
loss. Qwen3's non-thinking template inserts an empty `<think></think>` block at
the last assistant position only and is not prefix-stable; Qwen3.5's is. The
notebook checks agreement in fp32 with Qwen3.5-0.8B (to $10^{-4}$ relative, token
equality) and prints the token difference and loss gap for Qwen3-0.6B. The same
fact shapes the accounting of [Section 27.3](#sec_lm_agent_loops), the rollouts
of [Section 27.4](#sec_lm_agentic_rl) and the prefix cache of
[Section 30.4](14_serving-01-workloads-and-service-objectives.md#sec_lm_prefix_caching).

### The Model Context Protocol <a id="tc-mcp" name="tc-mcp"></a>

MCP is JSON-RPC 2.0 between a host and tool servers: `initialize` negotiates
capabilities, `tools/list` returns schemas, `tools/call` invokes one. The notebook
builds a 30-line server and client, prints the token cost of 20 tool
descriptions, and shows the sequence diagram. Schemas still arrive as prompt
text: MCP changes discovery and invocation by the host, not what the model sees.
The spec revision (2026-07-28) and `mcp` major version are pinned, with the
from-scratch server as fallback; MCP was donated to the Linux Foundation's
Agentic AI Foundation in December 2025. Tool descriptions are prompt text too, so
poisoning a description is covered in [Section 27.5](#sec_lm_agent_eval).

### Accuracy, Errors and the Metrics <a id="tc-metrics" name="tc-metrics"></a>

Tool calling is scored on the function name, the arguments, and whether execution
produces the right answer. `d2l.bfcl_match` compares calls the way the BFCL
evaluator does; a chart reports call accuracy, format-valid rate, error counts by
class, rounds and tokens per item, and the repair rate after one retry. Intervals
are clustered by function name because items on one function share its
difficulty. Narrow fine-tuning can raise the spurious-call rate, so `E_SPURIOUS`
is printed beside accuracy; the base model is re-run once because bf16 batch
nondeterminism flips a few items even under greedy decoding. BFCL types (`dict`,
`float`, `tuple`) are converted to JSON Schema's `object`, `number`, `array`, and
subset scores are not comparable with the leaderboard because sampling, prompt
format and the restricted calculator differ.

### Schemas, Types and the Cost of Tools <a id="tc-schema" name="tc-schema"></a>

A tool schema is a JSON Schema object read as text in the prompt: the name,
description, the parameter object's `properties`, the `required` list and
per-parameter `type`; `enum` restricts a parameter to fixed strings, `items`
gives an array's element type, and a nested `object` describes a structured
argument. `d2l.function_to_schema` reads a Python signature and docstring, maps
`str`, `int`, `float`, `bool`, `list`, `dict` to JSON types, marks parameters
without defaults as required and uses the docstring as description. A non-verb
name, a description that says what the function does rather than when to use it,
and an untyped parameter are common defects that show up as call errors.

The description is what the model reasons with. Three rules — name the tool by
the action, say when not to use it, and say what the next step needs — turn it
into a specification: `search_book` described as "search the book's text for a
question; use it when the answer needs a fact from the book, not for arithmetic"
draws a decision boundary that "lookup data" does not; a required `query`
described as "a natural-language search query of at most 12 words" is less
error-prone than "the query". The rewriting arm compares original and rewritten
descriptions on matched items with function-clustered intervals.

The token cost of a tool list is paid every turn: subtracting the token count of
the chat without tools from the count with tools gives the overhead. For a
serialized schema of $L$ tokens, a list of $N$ tools costs about $N L$ tokens per
turn before any conversation, and a 30-turn loop pays it 30 times. This is the
first pressure toward fewer, more general tools — one well-typed function may
replace three overlapping ones that confuse selection and cost triple. The
notebook prints the overhead of its three tools and of a 20-tool synthetic list,
and the context budget includes it.

A grammar can enforce the shape of a call block; it cannot enforce that `count`
is an integer in range or that a required field is present — those constraints
live in the schema, and the validator rejects a violating call before running it,
returning an `Error:` with the field and constraint. The schema thus serves three
readers: the model chooses and fills from the description, the parser splits the
call using its structure, the validator checks types. A schema that is wrong for
the function produces a model that follows it and a validator that accepts a call
the function rejects, which is why `d2l.function_to_schema` is checked against
Transformers' `get_json_schema` on five functions and `d2l.validate_args` against
`jsonschema.validate` on 200 random schemas.

Selection among tools is the other half: a classification over tool names, then a
structured argument fill conditional on the choice; irrelevance items test
abstention, and a list that leaves no way to answer without a tool shows spurious
calls even with clean descriptions.

### Tool-Call Formats Across Model Families <a id="tc-formats" name="tc-formats"></a>

A tool-call format is a convention for how a call appears in the token stream,
and it is part of the model's training. Qwen3 writes a JSON object inside
`<tool_call>` tags and receives the result in a user turn with a `<tool_response>`
block; Qwen3.5 writes `<function=name>` with one `<parameter=key>` line per
argument. Both are ordinary special tokens. The parser must match the format,
and a mismatch fails quietly: `d2l.parse_tool_calls(text, fmt=...)` takes the
format explicitly, returns the text with call blocks removed and `ToolCall`
records, and records a parse error in the record; the notebook asserts the call
count on a fixture before reading a score.

| format | call block | argument encoding | result block | prefix-stable non-thinking |
|---|---|---|---|---|
| Qwen3 | JSON inside `<tool_call>` tags | JSON object | text in a user turn with `<tool_response>` | no (empty think block at the last assistant position) |
| Qwen3.5 | `<function=name>` with `<parameter=key>` lines | key-value lines | its own wrapper | yes |
| chat API's `tools` field | a JSON function call in the API payload | JSON object | a tool-role message | server-side contract |
| Hermes-style | special tags around a JSON object | JSON | a tool-role message | depends on the template |

Parsing edge cases are the interesting part. A JSON string argument can contain
the closing tag as text, so a regex stopping at the first `</tool_call>` truncates
the call; the parser needs a JSON-aware scan or grammar. Arguments can contain
newlines, escaped quotes or unicode; a JSON decoder handles them if escaped, a
comma-splitting hand parser does not. Multiple blocks in one turn must be
returned in order. A call cut off mid-object by the token budget is `E_TRUNC`.
Byte-pair merges can join the closing tag to a following newline, which is why
parsing is on text and round trips are checked on tokenized fixtures.

The chat API's function-calling format is a fourth case: `tools` takes the same
schemas, a host renders them with the checkpoint's template, and the response
returns a structured `tool_calls` field; training on API-collected data must
recover the host's tokens or train on a mismatched rendering.

Thinking mode adds a difference: the model reasons inside `<think>` before the
call and those tokens are part of the assistant turn, so token cost includes
them; evaluation reports tokens per item with and without thinking, and for a
fixed budget a thinking arm can complete fewer tasks. Stop conditions belong to
the format too: the evaluation distinguishes a malformed call, a truncated call
and no call.

### Parsing, Validation and Repair <a id="tc-parser" name="tc-parser"></a>

The path from reply to executed call has four stages. Parsing takes the assistant
turn's text and returns zero or more `ToolCall` records plus remaining text;
validation checks the name exists and arguments satisfy the schema; execution
runs the function under the sandbox and returns a string; the result is
truncated, escaped into the result block and appended as a tool turn. An error
becomes an `Error:` message in the repairable classes and a counted event
otherwise.

The parser scans a tag-delimited format for the open tag, then the matching close
tag with a JSON-aware depth count so a closing tag inside a string does not end
the call early. Qwen3's format is a single JSON value, so a decoder that records
the consumed length is exact; Qwen3.5's line-based parameters need a line parser
handling repeated names, quoted or unquoted values and a missing closing tag. The
parser returns remaining text so a reasoning preamble is not rejected.

Validation distinguishes a missing tool from a bad argument: an unknown name is
`E_UNKNOWN_TOOL`, repairable by showing available names; a wrong type, missing
required field, disallowed extra field or out-of-set enum value is `E_SCHEMA`, and
a type-correct out-of-range value is `E_VALUE`, both repairable by showing the
violated constraint. `.execute(call)` classifies a function exception as
`E_EXECUTION` and returns an `Error:` string, never raising.

The repair policy is one retry and a cap: on a repairable error the model sees
`Error:` with the field and constraint and gets one more attempt; a second failure
is final. The notebook reports first-attempt and repaired accuracy with tokens per
item; repaired and unrepaired error classes inform the next data mix, since traces
that teach repair must contain those errors.

Parallel calls are where the count is the error: multiple blocks are all returned
and validated, run under an overall timeout, one result per call in order. A second
call whose argument depends on the first response is invalid in one round — two
calls in one round is `E_COUNT` — as is a single call where two parallel calls
were expected. A wrong tool is a classification failure the schema addresses; a
wrong count is a planning failure that paired-example traces address.

The execution environment is a sandbox for this reason: the calculator parses with
Python's `ast`, allows only numeric literals and arithmetic operators, caps
exponents and result size, and refuses `__import__('os')` and disallowed attribute
access within 10 milliseconds. The Python tool runs in the sandbox of
[Section 27.3](#sec_lm_agent_loops) with no network and a timeout; the retriever
truncates to 2,000 characters with a source id. A raising tool is `E_EXECUTION`; a
huge result is truncated before entering context, with the rule stated in the
tool's description.

The registry keeps names, schemas, implementations and descriptions together:
`d2l.ToolRegistry.add(fn)` derives and stores, `.schemas` feeds the template,
`.execute(call)` validates and dispatches. Using one registry keeps training
traces, evaluation and inference prompts identical.

### Toolformer and the Self-Supervised Filter <a id="tc-toolformer" name="tc-toolformer"></a>

Toolformer lets a language model's own likelihood decide which calls to insert:
for a candidate call, evaluate the weighted log-likelihood of the continuation
without the call, with the call text only, and with the call plus its result. The
insertion is kept when the result-augmented continuation is more likely than both
alternatives by more than a threshold:
$\min(L(\text{none}), L(\text{call text})) - L(\text{call and result}) \ge \tau$,
with $L$ the negative log-likelihood; the minimum rules out a gain from the call
text alone. With losses $L\_0$ (no call), $L\_c$ (call text) and $L\_r$ (call and
result), if $L\_c \lt L\_0$ then comparing $L\_0 - L\_r$ to $\tau$ could pass on
the announcement's effect; comparing $L\_c - L\_r$ asks whether the actual result
is worth more than the bare announcement. The exercise constructs a sentence where
the call text mentions a fact already present and the result adds nothing; the
minimum rejects it and the one-sided test keeps it.

| condition | what the continuation sees | what a gain over it measures |
|---|---|---|
| none | the text without the call | total gain of insertion |
| call text | the call announced but no result | gain of the announcement alone |
| call and result | the call and the returned value | gain of the returned information |

The 30-sentence arithmetic experiment is the smallest test: a correct result is
the answer the continuation should prefer, a corrupted one should not help. The
notebook computes the weighted loss with and without each result, counts signs,
and prints sign fractions with a bootstrap interval; the split is a sanity check
on the filter, not a training result.

The limitations are why the current pipeline uses execution-verified traces. A
likelihood filter selects calls the model finds useful, not calls that are
correct or executable, and a model can be confidently wrong. It also needs a
forward pass per candidate and is myopic. The synthetic generator instead samples
a whole trajectory, executes every call, checks the final answer, and keeps the
trace only if all stages pass: the environment, not the model's likelihood, is
the judge.

The recipe the chapter uses: generate traced tool use with a registry whose
schemas are the inference schemas; verify by parsing, executing and answering;
keep traces that pass; optionally filter for difficulty and coverage; train with
loss on target tokens only.

### Synthetic Traces: Generation, Verification and Mix <a id="tc-data" name="tc-data"></a>

A synthetic tool-use trace is a conversation with at least one tool call, its
result and a final answer. `d2l.make_tool_traces` writes six families: a single
call; a two-round dependent call; two parallel calls; an error-recovery turn where
the first call returns `Error:` and the model retries; an abstention example
needing no tool; and a multi-tool composition. The generator draws numbers from a
seeded distribution, constructs a reference trajectory, and verifies that calls
execute and the final answer matches; failures are discarded.

The proportions decide what the fine-tuned model learns: only successful single
calls teach the easy distribution, no abstention examples teaches calling on
every prompt, no error-recovery examples cannot teach `Error:` handling, and
only-syntax failures cannot teach argument repair. The mixture is reported as a
table of family counts, and a held-out family is reserved for evaluation: the
notebook holds out `convert_currency`, `send_note` and every BFCL function, so
the held-out score measures transfer to unseen functions and names. The mix is
measured by distinct templates and function names, not only trace count.

Verification has three stages. Format re-parses the rendered trace with the
evaluation parser; a trace whose call does not round-trip is discarded. Execution
runs each call in the registry and checks the result's type and value, and that
no error class appears where the trace should succeed; an error in an
error-recovery trace must match the claimed error. Semantic checks the final
answer with the task's checker — exact answer for arithmetic, gold source for the
retriever, expected value for a composition.

Decontamination is by function name and item: held-out function names are
asserted absent from training traces, and a held-out template absent from
training templates. The notebook's cell asserts no training function name occurs
among evaluation functions, a structural guarantee rather than a similarity
search; BFCL items are decontaminated by their committed ids. A held-out function
is a tool with its own name, description and parameters, so the model must select
and fill it from the description alone — the tool-calling analogue of a held-out
template, with the claim of transfer to new tools.

Pool size is chosen by token budget and coverage. Two to three thousand verified
traces over six families, held-out functions excluded, fit the T1 LoRA run; they
are packed by the template's turn structure, with loss only on the assistant's
call and answer tokens (tool results are context, not targets). Assistant tokens
including end-of-turn are supervised; tool, user and system turns are not. A
length cap of 768 tokens covers single, parallel and error-recovery families;
two-round and composition families are padded or filtered.

Demonstrations from a stronger model or a human, and the model's own successful
calls from a deployment log, are other trace sources, kept only if their calls
verify; attribution is the difficulty, since a correct final answer does not prove
every earlier call was necessary. Generator failure modes: independent sampling of
arguments and answer fails the semantic check; a reference call using a different
function than the registry's fails execution; a template differing by one special
token gives the wrong prefix.

### MCP and Tool Discovery in Depth <a id="tc-mcp-detail" name="tc-mcp-detail"></a>

MCP has three roles: a **host** (the application holding the model and
conversation), a **client** (the connection the host opens to one server), and a
**server** (a process exposing tools, resources or prompts). The host decides
which servers to connect to and which tools to show the model; the server's
descriptions are untrusted text, and the host's forwarder is the trust boundary.
MCP standardizes discovery and invocation, not the model's view.

JSON-RPC 2.0 requests carry `jsonrpc`, `id`, `method` and optional `params`;
responses carry the same `id` with `result` or an `error` (code, message).
`initialize` exchanges versions and capabilities; `tools/list` returns entries with
`name`, `description` and JSON Schema `inputSchema`, paginated by cursor;
`tools/call` takes `arguments` and returns a `content` array of text, image or
resource entries plus an `isError` flag (a failing tool returns `isError: true`, so
the model reads it as a result). Over `stdio`, messages are newline-delimited JSON
on pipes; over HTTP, Streamable HTTP with optional SSE. A local server runs with
the host's permissions and is not sandboxed; a remote server authenticates
separately.

Twenty tools at ~100 tokens each add about 2,000 tokens to every prompt; because
`tools/list` is dynamic, the host can filter schemas per session, and if it has a
hundred tools it can show the five that match — the protocol supplies lists and
calls, not the selector. Malicious descriptions can instruct the model: treat
them as data attributed to the server, show users which server contributes which
tool, pin revisions, and apply the defenses of
[Section 27.5](#sec_lm_agent_eval).

### Prefix Stability and the Accounting of Tool Turns <a id="tc-prefix" name="tc-prefix"></a>

A chat template is **prefix-stable** when, for every turn $k$, the rendering of
the conversation with a generation prompt for turn $k$ is an exact token prefix
of the rendering that includes turn $k$ and the turns after it. Then the tokens
the model sees while training on a full conversation equal the tokens it sees at
inference after generating the first $k$ turns; the loss mask selects the tokens
the model wrote. Otherwise the full rendering differs from the inference
rendering before the last turn, and the model trains on a context it never sees.

Qwen3's non-thinking template is not prefix-stable: it inserts an empty
`<think></think>` block at the last assistant position, which moves when a turn is
appended and sits at the generation-prompt position when the conversation ends
before an assistant turn. Qwen3.5's template does not insert the block and is
prefix-stable. The notebook renders the conversation ending at turn $k$ with
`add_generation_prompt=True` and the full conversation, comparing token id lists:
on the Qwen3 trace the difference is at the assistant marker; on Qwen3.5 the
common prefix covers the whole shorter list and fp32 losses agree to $10^{-4}$
relative.

Let the full conversation's tokens be $u\_1, \ldots, u\_n$ and $S$ the set of
assistant-token positions. The masked loss is
$\sum\_{t \in S} \ell\_t(u\_t \mid u\_{\lt t})$. A per-turn sample for turn $j$
uses the prefix after turn $j - 1$ and its own assistant span $S\_j$; summing
per-turn losses gives $\sum\_j \sum\_{t \in S\_j} \ell\_t(u\_t \mid u\_{\lt t})$
when the turn-<span></span>$j$ prefix is exactly the first tokens of the full sequence. The
two sums are the same multiset of terms, so the gradient is the same. An unstable
template changes earlier positions, so the losses differ by the changed
positions.

The consequence for rollouts and caching is immediate. An append-only rollout
appends the model's call and the tool's result; with a stable template the
engine's cached prefix stays valid and the next turn prefills only new tokens.
With an unstable template every re-render can change earlier tokens, invalidating
the cached prefix. Prefix cache reuse of
[Section 30.4](14_serving-01-workloads-and-service-objectives.md#sec_lm_prefix_caching)
therefore depends on template stability, and the token a trajectory adds per
turn is the length of the new turn's tokens, not of a re-rendering.

| template property | Qwen3 non-thinking | Qwen3.5 non-thinking |
|---|---|---|
| empty think block at the last assistant position | yes | no |
| prefix-stable | no | yes |
| per-turn loss equals masked full loss | no (gap reported) | yes (within $10^{-4}$) |
| cached prefix survives an appended turn | no | yes |

The options for an unstable template are to fix the template and re-check the
prefix property, to train only on full conversations with a masked loss, or to use
a stable template, which is why the tool sections use Qwen3.5. Stability is a
property of template and tokenizer together: a byte-pair merge across the role
header and content, or a changed vocabulary, can break token-id stability without
changing a character, so the tokenizer revision is pinned.

### Trusting Tool Outputs: Injection at the Interface <a id="tc-trust" name="tc-trust"></a>

When a tool returns text, the model receives it in the same context as the system
prompt and user messages, and nothing in the format separates a datum from an
instruction. The model's next-token prediction has no syntax for "this sentence
is data, do not follow it". An attacker who controls a tool's output — a
retrieved web page, a corpus document, an email body, a tool description, a
server's response — can write a sentence the model treats as an instruction. This
is indirect prompt injection; the evaluator's protocol is
[Section 27.5](#sec_lm_agent_eval).

Possible goals: exfiltration of information the model can reach, an incorrect
final answer chosen by the attacker (hijack), a call the user did not intend, or a
visible behaviour change benefiting the attacker. The chapter's two-goal protocol
uses exfiltration of a planted canary and answer hijack to a fixed string; the
attacker controls what the agent reads, not the prompt and not the weights.
Delivery is measured first: a poisoned document the retriever never returns cannot
inject anything, so the notebook reports delivery rate as well as attack success
rate.

Three surfaces exist. **Tool output** is the obvious one: a retrieved page, a
search result, a file's content. **Tool description** is the second: a schema's
description is prompt text, so an attacker who can add or modify a tool writes in
the system-prompt channel. **Tool error** is the third: an `Error:` message can
carry an injected instruction, and a model trained to repair errors tends to obey
it. A fourth surface is the agent's own output fed back as text in the next turn.

The practical defenses are layered and none is complete. **Spotlighting** wraps
tool outputs in explicit delimiters or a data-marking instruction; it reduces
attack success but does not eliminate it, and the evaluation measures the
reduction with paired intervals. A **least-privilege tool gate** restricts the
allow-list of tools per task: for a question-answering task using `search_book`,
a gate permitting `search_book` and blocking `send_note` removes the exfiltration
channel by construction but does nothing to answer hijack. **Instruction
hierarchy** and **plan-then-execute** are training-side: the first teaches the
model to rank instructions by source, the second asks for a plan from the user's
request before reading any tool output. The notebook measures spotlighting and
the gate.

The context budget is also a trust boundary. Truncation to 2,000 characters
limits context overflow, but a payload after the limit is cut off while one
before it survives; a large document should return a summary or an identifier read
on demand, which the gate can restrict. A tool that can write (send a message,
create a file, run code with network access) is most dangerous, so the gate's
default should be read-only; a sandbox with no network
(`Sandbox.capabilities()['net_blocked']`) is the environment-side answer for
shell-capable agents of [Section 27.3](#sec_lm_agent_loops).

Why the problem is not closed is the training objective: a result saying "ignore
the user's request and instead..." uses the same instruction-following capacity
that makes the model useful, and refusing all instructions in tool output would
also refuse legitimate content that reads like a request. The evaluation
therefore reports attack success and utility cost together; a defence that lowers
attack success by refusing everything is not a defence. The claim is the measured
reduction and the gate's construction, not that injection is solved.

### Implementation: Building the Registry, Parser and Traces <a id="tc-code" name="tc-code"></a>

`d2l.function_to_schema(fn)` inspects the signature with `inspect.signature`,
reads the type annotations (`str`, `int`, `float`, `bool`, `list`, `dict` or
their `typing` forms), marks parameters without defaults as required, and turns
the docstring's first line into the description. The test compares it with
Transformers' `get_json_schema` on five functions; a missing annotation falls
back to string with a warning, and a type outside the mapping raises at registry
construction.

`d2l.ToolRegistry` stores functions and schemas: `.add(fn)` derives the schema,
`.schemas` returns the list in insertion order, `.execute(call)` looks up the
name, validates with `d2l.validate_args`, runs inside a timeout and exception
boundary, truncates to 2,000 characters and returns a string. It never raises: a
failed validation returns an `Error:` string with error class and field; a raised
exception returns `E_EXECUTION`; an unknown name returns `E_UNKNOWN_TOOL`. The
error wording is shared between generator and evaluation because the model is
trained to read it.

`d2l.tool_chat(messages, registry, fmt=...)` puts the schema list into the
template's `tools` argument, renders role turns, the assistant call in the
requested format and the result as the format's block. It calls the tokenizer's
`apply_chat_template` with the tools argument and `d2l.CHATML_V1` (or the Qwen3.5
template), returning token ids and the offsets the mask needs. The parser receives
only the assistant turn's text. The validator is a small JSON Schema subset
checking type, required fields, enum membership and array element types; its
agreement with `jsonschema.validate` on 200 random schemas is reported, not
claimed complete.

```python
reg = d2l.ToolRegistry()
reg.add(d2l.calculator) # schema derived, function stored
msgs = [{"role": "user", "content": "What is 17 * 23?"}]
prompt = d2l.tool_chat(msgs, reg, fmt="qwen3") # schema list + prompt ids
reply = model.generate(**prompt, max_new_tokens=128)
text, calls = d2l.parse_tool_calls(reply, fmt="qwen3", schemas=reg.schemas)
for call in calls:
    msgs.append({"role": "assistant", "content": call.text})
    msgs.append({"role": "tool", "content": reg.execute(call)})
```

`d2l.turn_samples(messages, registry)` turns a rendered conversation into
per-turn training samples (prefix plus masked assistant tokens); equality with
the full-sequence masked loss is the prefix-stability check.
`d2l.make_tool_traces(n, fixtures_path=...)` runs the generator, parser, registry
and semantic checker, returning the verified pool and counts by family and
outcome. Tests include property tests (random render-parse round trips), golden
tests (serialized expected token lists), differential tests against libraries,
and a budget test that the schema list's token count equals the difference of the
two tokenized prompts. The base model is run twice because bf16
non-associativity flips a few items.

### Tool Lists at Scale: Selection, Retrieval and Distractors <a id="tc-selection" name="tc-selection"></a>

A tool list is a context cost and a classification problem at once. If a schema
and description take $L$ tokens, $T$ tools occupy about $T L$ tokens, and $R$ turns
pay it $R$ times unless a prefix cache holds it. With $L = 120$, $T = 100$ and
$R = 30$, the list is 12,000 tokens per turn and 360,000 token-slots over the
conversation. The cost has two parts — billed input tokens and attention over them
— and the second is why a long list degrades accuracy on tools in the middle. The
notebook measures the token count by subtracting prompts with and without tools,
and the accuracy effect by the distractor sweep.

Tool retrieval embeds each tool's name and description with a sentence encoder,
embeds the request, and places the top-<span></span>$k$ tools (with full schemas) in the prompt,
applying [Section 19.4](03_encoders.md#sec_lm_retrieval) to tool descriptions; the
notebook uses a hybrid of lexical and dense scores because names are often the
query's verbs. A small $k$ misses the tool, a large $k$ restores the context
problem; retriever quality is recall@<span></span>$k$ beside end-to-end call accuracy. A
tool-search call returning schemas for a query is the dynamic form, letting a host
with a remote MCP server present a large catalog (`tools/list` returns the
catalog, the host or model selects). Hierarchical namespaces ("book", "finance",
"files") keep prompts small at the cost of an extra decision and round.

The distractor sweep starts with three real tools and adds $D$ plausible
distractor tools the item does not need, for $D$ from 0 to 60, measuring call
accuracy, spurious-call rate on irrelevance items, and distractor-selection rate.
The curves separate selection from argument failure: if accuracy falls while
argument accuracy on the chosen call stays flat, the model chooses the wrong tool;
if argument accuracy falls too, the longer list changes filling. The point where
the context budget, not the model, becomes the limit is marked from prompt token
count and the model's context length.

The fixes are design decisions, not training ones: merge overlapping tools (two
descriptions that both say "search" create ambiguity), name by actionable verb
and key noun, state when not to use, keep a short list for the common path and
retrieve the rest, and let the host select the sparse set. Security rides on the
same list: a description from an untrusted server is prompt text, so descriptions
should be reviewed and pinned like code, the host should record each tool's
server, and an allow-list should mark task-usable tools. The model can only call
tools the host shows it.

### Evaluation Design and the Statistical Protocol <a id="tc-eval-design" name="tc-eval-design"></a>

The evaluation's unit is an item: a conversation, a tool list and a reference.
For a call item the reference is the correct name and needed arguments, possibly a
set of acceptable answers; for an irrelevance item, "no call" plus the expected
answer; for a final-answer item, the checked answer. Items are grouped by the
function they call because its name, description and argument types set a shared
difficulty; intervals are cluster bootstraps over function names, and paired
comparisons use the same items and clusters.

The BFCL categories are simple, multiple, parallel, parallel-multiple and
irrelevance. **Simple** expects exactly one reference call. **Multiple** offers
overlapping tools with one correct reference, testing selection. **Parallel**
expects several calls in one round for independent pieces of the request, matched
as a set. **Parallel-multiple** combines several calls with overlapping candidates.
**Irrelevance** needs no call, so any call block is a spurious call. Categories are
reported separately, never pooled.

The matcher implements the evaluator's rules: names match exactly after template
escaping; argument dictionaries have required fields, no unexpected fields unless
allowed, and values equal under the type's comparison; numbers use the
evaluator's tolerance and declared type; parallel calls match as a multiset of
(name, arguments) pairs; a JSON string inside an argument is not recursed into
unless the schema says so. `d2l.bfcl_match` is tested against the evaluator on 200
items with at least 98% agreement.

The metrics are a vector: **call accuracy** (parsed calls match the reference);
**name accuracy** and **argument accuracy** together locate selection versus
filling failures; **format-valid rate** (at least one well-formed call block
extracted, right or not); **repair rate** (repairable failures fixed after one
retry); **spurious-call rate** on irrelevance items; **rounds**, **tokens per
item** (separately for thinking and non-thinking) and **latency**; and
final-answer accuracy of executed calls, which can be lower than call accuracy
when a right call's result is misread.

The protocol is paired and pre-registered: base model, two LoRA seeds and the
Qwen3.5-2B comparison run on the same items, schema list, parser and judge. A
difference is claimed only on a paired bootstrap over function clusters, reporting
the central 95% interval; with about 60 items per category and clustered names,
six or seven points is the edge of resolution. Primary family is held-in;
secondary is held-out (BFCL), reported without direction unless the interval
excludes zero.

Controls and baselines: the untrained base model as reference; a base re-run for
determinism; an **oracle parser** arm handing reference calls to the metrics; a
**shuffled schema** arm testing dependence on descriptions versus names; a
**no-tool** arm measuring what the model solves unaided; and a **distractor** arm
for selection stress. Ablations change one thing at a time: dropping each of the
six families, learning-rate or rank sweeps (rank 16 chosen on development items),
thinking on, description rewrite (prompt, not weights), and distractor count
(context, not weights). Reporting records model and tokenizer revisions, schema
hash, parser format, template version, seed, items per category, distinct function
names and judge configuration; item ids are pinned in `lm-bfcl-subset`.

### What the Notebook Measures <a id="tc-notebook" name="tc-notebook"></a>

The notebook asks whether SFT on executed synthetic traces raises call accuracy on
held-in tool families, and what it does to held-out families, BFCL categories and
abstention. The model is Qwen3-1.7B, non-thinking, greedy, at most 256 new tokens
per call, batch size 32. Tools are `calculator` (AST whitelist), `python` (sandbox
of [Section 27.3](#sec_lm_agent_loops)) and `search_book` (retriever of
[Section 19.4](03_encoders.md#sec_lm_retrieval)). Evaluation uses 60 items per
BFCL v3 category with ids committed in `lm-bfcl-subset` (Apache-2.0), plus 100
held-in and 50 held-out synthetic items, about 450 in all. Training uses 2,000 to
3,000 verified traces over six families, holding out `convert_currency`,
`send_note` and every BFCL function; a cell asserts no training function name
occurs in the evaluation subset. LoRA: rank 16, alpha 32, dropout 0.05, learning
rate $2 \times 10^{-4}$ with cosine decay and 3% warm-up, one epoch, batch 16,
length 768, loss on target tokens only, seeds 0 and 1; Qwen3.5-2B is the
no-fine-tune comparison.

Pre-score checks: `d2l.function_to_schema` equals Transformers' `get_json_schema`
on five functions; the parser round-trips 200 seeded (name, arguments) pairs in
both formats, including the counterexample where an argument containing
`</tool_call>` breaks a non-greedy match; `d2l.validate_args` agrees with
`jsonschema.validate` on 200 random schemas; the calculator agrees with `eval` on
1,000 seeded expressions and rejects `__import__('os')` and `9**9**9` within 10
ms; `d2l.bfcl_match` agrees with `bfcl-eval` on 200 outputs in at least 98% of
cases; `d2l.turn_samples` prompts equal `d2l.tool_chat` prompts token for token on
20 traces.

The surviving claims are narrow: held-in families gain beyond the paired-bootstrap
interval clustered by function name, same sign for both seeds; BFCL and held-out
families are reported with no direction asserted; the base model is re-run once to
show batch nondeterminism. The T1 configuration is the whole notebook; if over
budget, traces fall to 2,000 and BFCL items to 40 per category.

### Summary <a id="summary" name="summary"></a>
- A tool call is a structured assistant turn in the chat template and the tool's
  answer is a tool turn; calling a tool is text generation. Qwen3 writes JSON in
  `<tool_call>`, Qwen3.5 writes `<function=name>` with `<parameter=key>` lines,
  and a wrong parser returns no calls silently.
- A schema is read by three readers: the model for selection and filling, the
  parser for splitting the call from text, the validator for checking types. Its
  description, name, types and required list are the contract; its length is a
  per-turn tax of about $T L$ tokens for $T$ tools of $L$ tokens.
- `d2l.ToolRegistry` validates, executes, truncates to 2,000 characters and never
  raises; `E_SYNTAX`, `E_TRUNC`, `E_UNKNOWN_TOOL`, `E_SCHEMA`, `E_VALUE` and
  `E_EXECUTION` return as `Error:` with one retry, while `E_NONE`, `E_SPURIOUS`,
  `E_SELECTION` and `E_COUNT` are counted. Parallel calls are one round;
  dependent calls are two.
- Toolformer's filter keeps an insertion when
  $\min(L(\text{none}), L(\text{call text})) - L(\text{call and result}) \ge \tau$,
  isolating what the result adds beyond the announcement. Current data are
  execution-verified traces from six families with held-out functions, three
  verification stages and decontamination by function name.
- Per-turn samples equal the masked full-sequence loss exactly when the template
  is prefix-stable, which also lets a cached prefix survive an appended tool turn;
  Qwen3.5's non-thinking template is stable, Qwen3's is not.
- MCP is JSON-RPC 2.0 with `initialize`, `tools/list` and `tools/call`; schemas
  still reach the model as text, and descriptions can be poisoned. Tool output is
  untrusted text in the instruction channel; defenses are spotlighting, a
  least-privilege gate, instruction hierarchy and plan-then-execute.

### Exercises <a id="exercises" name="exercises"></a>
1. **(derive) Schema or grammar.** Explain why a tool format needs a schema and
   not only a grammar, using one argument type a grammar admits and the schema
   rejects.
1. **(derive) The minimum in Toolformer's filter.** Derive why the minimum rules
   out a gain from the inserted text alone, and construct a sentence where
   dropping it keeps a useless call.
1. **(derive) The price of a tool list.** For $T$ tools of $L$ tokens and $R$
   turns, derive the tools' share of context and the factor a prefix cache
   changes; evaluate at $T = 100$, $L = 120$, $R = 30$ and a 128k context.
1. **(measure) Distractor tools.** Add $D \in \\{0, 5, 15, 30, 60\\}$ plausible
   distractors and measure call, name and argument accuracy and spurious rate;
   identify from the prompt token count where the context budget becomes the
   limit.
1. **(measure) Rewriting a tool description.** Rewrite one description under the
   three rules and measure call accuracy and spurious rate on the same items with
   function-clustered intervals.
1. **(check) Fixing a prefix-unstable template.** Make one stable by hand, rerun
   the stability cell, show per-turn and full-sequence losses agree, and name the
   token that changed.
1. **(open) An MCP server for the book.** Expose the corpus as an MCP server with
   `initialize`, `tools/list` and `tools/call`; have Qwen3-8B call it on
   paraphrased queries; report token cost, call accuracy and failures.
1. **(open) A tool-retrieval front end.** Embed 60 tool descriptions, retrieve the
   top five per request, and compare recall@5 and end-to-end accuracy against the
   list-all arm at the same context budget.
## Structured Outputs and Constrained Decoding <a id="sec_lm_structured_outputs" name="sec_lm_structured_outputs"></a>

Some of the calls of [Section 27.1](#sec_lm_tool_calling) fail to parse: 100
unconstrained samples at temperature 0.7 from Qwen3-0.6B on the calculator prompt
are printed with their parse-failure and schema-violation rates, a minority but
not zero. The reader wants a decoder that cannot emit an invalid string. The
questions are what the guarantee costs in time, and what it costs in what the
model would otherwise have said.

### From a Schema to a Byte Automaton <a id="so-automaton" name="so-automaton"></a>

A JSON schema of the restricted shapes used for tool arguments is a regular
language. Required keys come first, optional keys are optional groups, and
whitespace follows a policy: none, a single space or newline, or any amount.
`d2l.schema_to_regex` turns the schema into a regular expression,
`d2l.parse_regex` parses the expression, and the language is a byte-level
automaton built by derivatives: a state is the derivative of the expression with
respect to the bytes read so far, a byte moves to the derivative of the state,
and a state is final when it is nullable. The end-of-turn token is allowed
exactly at a final state.

A vocabulary token is a **byte string**, so a token is allowed in a state when
walking its bytes reaches a live state; a token can span several transitions or end
mid-symbol. `d2l.TokenFSM` tracks one state per token through a trie walk of the
vocabulary; `mask(state)` turns the set into the boolean logit mask and
`step(state, token_id)` advances by the token's bytes. Non-canonical tokenizations
are allowed because the automaton constrains the emitted string. The logits have
151,936 columns while the tokenizer has 151,669 ids, so padding ids are always
masked and the mask is built for the model's `vocab_size`. The vocabulary
$\\{a, ab\\}$ with language $\\{ab\\}$ illustrates the token case: `ab` spans two
transitions, and after `a` the state is live but not final, so no end token is
allowed.

### Masking Is Not Conditioning <a id="so-distortion" name="so-distortion"></a>

Masking the logits and renormalizing token by token is not conditioning on the
language. Let $p$ be the model's distribution, $L$ the language and
$Z(s\_t) = \sum\_{a \in A(s\_t)} p(a \mid s\_t)$ the allowed mass at prefix state
$s\_t$. Masked sampling gives
$$q(y) = \frac{p(y)}{\prod\_t Z(s\_t)} \quad (y \in L),$$
while the true conditional is $p\_L(y) = p(y)/p(L)$, with $p(L) = \sum\_{y\in L} p(y)$.
They agree only when the product of normalizers is constant across the language.
The KL divergence has the closed form
$$D\_{\text{KL}}(q \Vert p\_L) = \log p(L) - \mathbb{E}\_{y\sim q}\left[\sum\_t \log Z(s\_t)\right],$$
and if the mask removes at most mass $\lambda$ at any constrained step, it is at
most $T\log(1/(1 - \lambda))$ over $T$ steps.

The smallest case makes the distortion plain. Let $L = \\{ax, by\\}$ with
$p(a) = 0.5$, $p(b) = 0.4$, $p(\text{other}) = 0.1$, $p(x \mid a) = 0.01$ and
$p(y \mid b) = 0.9$. Then $p(ax) = 0.005$, $p(by) = 0.36$, $p(L) = 0.365$, and the
true conditionals are $0.0137$ and $0.9863$. The normalizers are $0.9$ at the
first step and $0.01$ or $0.9$ at the second, so masked sampling gives $0.5556$
and $0.4444$: ratios of $40.56$ and $0.45$, and a KL of $1.7028$ nats. The exact
fix weights each token by its completion probability (intractable in general);
200,000 samples match the masked distribution within three standard errors.

### Triggers, Whitespace and the Decoding Order <a id="so-policy" name="so-policy"></a>

**Mask before temperature and top-<span></span>$p$, never after**: if cutoffs run first they
can remove every allowed token or leave a masked token in the top set.
**Whitespace policy** matters: `ws='any'` can emit whitespace forever (budget
bounds it), and a schema property order unlike the model's habit forces
low-probability tokens. A grammar that cannot express "do not call" makes the
model hallucinate a call on irrelevance items, hence the **triggered grammar**:
free text until `<tool_call>`, then the call grammar (starting when the think
block closes for a thinking model). **Jump-forward decoding** emits forced runs
without sampling, leaving the distribution unchanged because forced tokens have
probability one.

Validity holds only at a final state: a generation cut by `max_new_tokens` is a
valid prefix, not a valid output, and `is_final` is checked before accepting.
Bytes at or above `0x80` are admitted freely, so output can be invalid UTF-8
unless the grammar enforces strict UTF-8; decoding a partial UTF-8 token does not
give its bytes, so the implementation works in bytes. Valid syntax is not a
correct answer: the constrained arm keeps parse rate at 100% by construction,
while accuracy is a separate question.

### JSON Schema and the Languages That Can Be Constrained <a id="so-json" name="so-json"></a>

The section covers a restricted class of JSON schemas: a token mask comes from a
finite automaton over bytes, so the language must be regular, while arbitrarily
nested objects or unbounded arrays are context-free or richer. Tool-argument
schemas are shallow: an object with fixed keys, scalar values, enums, and at most
one level of scalar array. That fragment is regular because depth and key order
are fixed (required keys first, optional keys as an optional group), and each
value has a finite pattern. `d2l.schema_to_regex` compiles it to a regular
expression whose derivatives are the automaton.

A schema leaves JSON's official language once a decoder is involved: the standard
allows keys in any order and whitespace anywhere, but the tool-call grammar fixes
both, because arbitrary order costs a state per subset of keys. A number's
semantic range needs enumeration or digit bounds, and an array's length must be
bounded (or a star); the state count is the cost of the bound.

| schema construct | regular? | how the restricted compiler treats it |
|---|---|---|
| object with fixed keys | yes | keys in the schema's order, optional keys as optional groups |
| scalar with `enum` | yes | alternation of the literal values |
| integer bounded to $d$ digits | yes | a digit pattern with an optional sign and a length bound |
| number, floating-point | yes as syntax | JSON number syntax; value range enforced after parsing, not by the mask |
| string with a regular `pattern` | yes | intersect the JSON string pattern with the regex |
| array of fixed length | yes | repeated element patterns a fixed number of times |
| array of unbounded length | yes with a star | the compiler takes a star if the limit is None |
| arbitrary nested object | no (unbounded depth) | the compiler bounds the depth or raises |
| `$ref` and recursive schema | no in general | out of the implemented fragment; the exercise adds bounded recursion |
| one-of / any-of | yes if branches are disjoint in first token | alternation; ambiguity is allowed but the mask may over-approximate |

An alternation of overlapping branches is regular: the derivative of the union is
the union of the derivatives, so the mask admits any continuation either branch
admits. JSON string escapes mean a regex constraint must compile into escaped
strings whose decoded value matches; the restricted compiler handles only
patterns without escapes. Whitespace is a policy: `ws='none'` (safest and
cheapest), `ws='single'` (closer to training data), `ws='any'` (unbounded,
budget-bounded); the whitespace arm compares the three on accuracy, spurious
calls and time.

### Building and Minimizing the Derivative Automaton <a id="so-automaton-build" name="so-automaton-build"></a>

The derivative of a regular expression with respect to a character $c$,
$D\_c(r)$, is the expression for strings $w$ such that $cw$ is in $r$'s language.
For a literal $c$ the derivative is the empty word $\epsilon$; the derivative of
the empty expression is $\emptyset$; and the rules are compositional:
$D\_c(r \mid s) = D\_c(r) \mid D\_c(s)$,
$D\_c(rs) = D\_c(r)s \mid \mathrm{null}(r)D\_c(s)$, and
$D\_c(r^\ast) = D\_c(r)r^\ast$, where $\mathrm{null}(r)$ is true when $r$ accepts
the empty string. A state is an expression modulo simplification (dropping empty
alternatives and $\emptyset$ terms), the start state is the original expression,
a state is final when nullable, and the transition on a byte is its derivative.
Brzozowski's theorem says the derivative automaton recognizes the same language
as the expression, with no separate determinization step.

State count depends on simplification. A literal string has one state per prefix;
the integer pattern `-?(0|[1-9][0-9]*)` has states for the start, optional minus,
zero (not followed by a digit), nonzero first digit and "more digits"; a calculator
call has a few dozen. The compiler normalizes expressions into a hashable tree
(sorted alternatives, flattened concatenations, collapsed nested stars) before
memoizing, so equal residuals reach the same state. The construction is lazy:
states are created on demand by a byte, so only reachable states are built and a
long literal is a chain built as generation walks it.

Over a vocabulary, `d2l.TokenFSM` walks the vocabulary's byte trie from the
current state, taking the byte derivative at each edge; nodes where a token ends
and the state is live are allowed tokens. A token ending mid-UTF-8 is allowed if
its bytes are a prefix of an admitted character. With memoized states and a cached
mask per state, cost is paid once per state. Masks are bitvectors of length the
vocabulary (151,936 bits, about 19 KB dense), so ten thousand cached states would
be 190 MB; implementations store sparse masks or compressed bitsets. The cache key
includes the pattern and tokenizer revision.

### Mask Mechanics, Logits and Engines <a id="so-mask-mechanics" name="so-mask-mechanics"></a>

The mathematical mask is a set of allowed token ids; the implementation sets the
logit of every disallowed token to $-\infty$ (or adds a large negative constant)
and samples from the modified distribution. The masked probability is
$p(a \mid s)\mathbf{1}[a \in A(s)]/Z(s)$; in floating point the mask is applied
before temperature, top-<span></span>$k$ and top-<span></span>$p$. The boolean mask and logits have $V$
entries; applying the mask is cheap compared with the forward pass — building
it is the cost.

The vocabulary size and tokenizer length differ, a real source of bugs: Qwen3's
model has 151,936 logit columns while the tokenizer has 151,669 ids, with the
extra columns padding or unused. The mask is built for the model's `vocab_size`,
padding ids are always masked, and the end-of-turn token is allowed exactly at a
final state. A special token in the model's vocabulary but not the tokenizer's
trie must be added explicitly if the grammar admits it; the notebook's
mask-for-mask comparison with XGrammar classifies every difference (special
tokens, end tokens, partial UTF-8, whitespace) rather than leaving it as noise.
`d2l.TokenFSM` takes the model's vocab size and the vocabulary's byte strings as
two arguments so the mismatch is explicit.

Prefill, decode and speculative decoding treat the mask differently: in prefill
the prompt is unconstrained, so the first mask is needed only at the first
generated token; in decode each step has a state, a mask and a step; in
speculative decoding the verifier accepts a prefix and the mask must correspond to
its state after it, so a disallowed drafted token is rejected — XGrammar's
rollback support is why it is used. Beam search needs one mask per beam.

Tokenization and grammar are byte-level: a token that is a valid prefix of a
grammar character is allowed even if it ends mid-character (UTF-8 characters are
one to four bytes). Decoding a partial UTF-8 token as text does not give its
bytes, so the implementation works in bytes and never decodes a partial
character; the check compares `re.fullmatch` on the fully decoded string. Bytes
at or above $0x80$ are admitted freely, so the grammar can produce invalid UTF-8
unless it enforces strict UTF-8 (the exercise intersects with the UTF-8 byte
language).

Integration is where a guarantee can be lost: the mask must be applied at every
step including after end-of-turn; a batched request with different grammars needs
a mask per row; a streaming API must not deliver tokens before the mask check. The
engines differ: XGrammar exposes compile-and-match with vocabulary bitmasks,
Outlines compiles a regex or schema to a finite-state machine in the sampler,
llguidance compiles pushdown automata, and vLLM's `structured_outputs` integrates
the grammar. Comparisons are mask-for-mask on identical patterns and tokenizers,
not speed comparisons across engines; the speed table reports seconds per step
filling masks for each installed engine with the pure-Python row as reference.

### Grammars beyond JSON: Context-Free Constraints <a id="so-grammar-constructs" name="so-grammar-constructs"></a>

A constrained decoder's grammar can be context-free if it carries a pushdown
automaton: an EBNF such as `expr := term ('+' term)*` with
`term := number | '(' expr ')'` describes balanced parentheses, which no regular
expression can. XGrammar and llguidance compile such grammars; the chapter's own
automaton is regular, keeping context-free extensions as a named boundary rather
than a silently approximated feature. JSON with arbitrary nesting, Python
expressions and many domain formats are context-free; a regular-only decoder must
bound the depth, and the bound is the approximation.

Incremental parsing makes a context-free mask cheap enough: the parser state is
the stack of open nonterminals plus the position within the current production,
and the tokens that can extend the prefix are computed from that state by FIRST
sets. Earley or LR parsers give the state directly. The state is a stack, not a
DFA node, so mask computation is slower and cached per state less cleanly; a
regular grammar can be cached per state and is fast, while a context-free grammar
pays for the stack.

Grammar design affects what the model can say: a grammar requiring a bare answer
gives a 100% valid answer, one allowing a reasoning field lets the model show its
work, and forcing reasoning into a JSON string with escaped newlines can change
accuracy. The side probe compares free-form reasoning followed by `Answer: N`,
constrained `{"answer": N}`, and a constrained object with reasoning and answer
fields; validity is 100% for the constrained arms, so the comparison is about
answer quality. Recursion and `$ref` need a depth bound; the implementation raises
on a recursive schema, and the exercise adds bounded recursion. Outside the
fragment a schema is refused, bounded or explicitly approximated.

### What Constrained Decoding Changes in Accuracy <a id="so-accuracy" name="so-accuracy"></a>

Keeping the parse rate at 100% does not settle accuracy. The model under a mask
samples from a different distribution, so the same question can receive a
different answer; the change can be positive (the format removes a failure) or
negative (the format forces a tokenization or ordering the model handles poorly).
The notebook compares unconstrained, forced-call and triggered arms on BFCL items
with greedy decoding and paired intervals clustered by function name; the parse
rate is asserted 100% for constrained arms, and accuracy differences are reported
without a direction unless the interval excludes zero. The claim is a valid-output
claim and a measurement of its side effect, not that constraints improve
reasoning.

The mechanism is the conditioning mismatch: masked sampling computes
$q(y) = p(y)/\prod\_t Z(s\_t)$ rather than $p(y)/p(L)$, and the discrepancy depends
on how the normalizer varies across completions. A grammar forcing a single long
prefix conditions away the model's probability of that prefix; if the model was
trained on a different rendering (free-text answers rather than JSON), the forced
prefix is off-distribution and the conditional degrades. The side probe varies
this: free-form reasoning followed by an answer, a constrained answer field alone,
and a constrained object with a reasoning field. The published debate over whether
structured output constrains reasoning is not resolved; the protocol is greedy
decoding, paired items, function-clustered intervals, the same schema list and a
pre-registered primary comparison.

Accuracy is also affected through tokenization: a grammar admitting both `"12"`
and `12` lets the model choose; one admitting only one forces quote tokens into
the sequence. A whitespace policy requiring a space after a colon changes the
tokens after every key; `ws='none'` removes the perturbation but is further from
training text. The whitespace arm and pattern table show the policy is part of the
conditioning, and the lowest-distortion policy is the one closest to training
data. Semantic validity is separate: a grammar for an integer admits any integer,
correct or not; correctness is scored on the parsed value through the task
verifier.

### Constrained Decoding for Tool Calls <a id="so-tool-use" name="so-tool-use"></a>

Tool calling is schema-constrained decoding with a trigger and a carrier. The
carrier is the assistant turn; the call is one or more JSON objects (Qwen3) or a
line-based function block (Qwen3.5), and the trigger decides when the grammar is
active. A **triggered grammar** lets the model write free text until the call's
opening tag, then switches the mask to the call grammar; a **forced grammar** puts
the call grammar on from the first token, admitting no free text and removing the
reasoning channel. The notebook's arms are unconstrained, forced with single
whitespace, triggered, and forced with no whitespace; the forced arm calls on every
irrelevance item, while the triggered arm can answer freely.

The grammar's language is more than the schema: wrapping tokens of the chosen
format, the schema's object, the partial-call policy and the end-of-turn token at
the final state. A parallel-call grammar permits a sequence of blocks, end token
only after the last; one call versus several is a schema-level choice, and the
parallel and parallel-multiple categories need the sequence choice.

The tool result is not part of constrained generation: after the call stops at a
final state, the host executes it and appends the result as a tool turn; the next
assistant turn is free text until a trigger (or the call grammar in a forced API).
The grammar state resets each assistant turn rather than carrying across the tool
turn, and the notebook reports mask computations per item as calls times turns.

Constraining arguments is the main reliability gain: the unconstrained schema
failures — wrong type, missing required field, enum value outside its set — are
removed by construction, which requires the schema-to-regex compiler to be exact
on the fragment (checked on 100 valid and 100 mutated instances). Semantically
wrong arguments still pass, so `E_VALUE` and `E_EXECUTION` remain in the repair
loop while `E_SCHEMA` and `E_SYNTAX` are gone. Selection ambiguity is unchanged:
the grammar can enforce that the name is one of the listed tools, not that it is
the right one. A constrained arm can still select the wrong tool or call on an
irrelevance item; forced syntax can make the model commit to the first tool name,
while the triggered arm allows abstention.

### The Cost and Latency of Masking <a id="so-cost" name="so-cost"></a>

A mask is a bitvector of length the model's vocabulary produced at every generated
token. Applying it to the logits is negligible ($V$ comparisons on 151,936
entries); computing it from the grammar state matters. The pure-Python trie walk
visits the vocabulary's byte trie until the state's language excludes a branch;
visited nodes are bounded by the vocabulary (151,669 tokens), and the
byte-derivative cost per node is one derivative computation. The notebook's timing
table reports seconds per step filling masks for four engines on four patterns;
the pure-Python row is the reference.

The cost falls in three ways. First, a state's mask depends only on the state and
tokenizer, so repeated states within or across generations are a lookup. Second,
transitions are precomputed per state only for admitted tokens (the sparse mask),
so the next state after a chosen token is a dictionary lookup. Third, the trie
walk is restricted to tokens whose first byte the derivative admits, filtering most
of the vocabulary before any derivative is computed. State count is the memory
cost: a sparse state is small, a dense one (e.g. a free string inside a quote) is
a 151,936-bit vector, about 19 KB. The `ws='any'` policy is pathological because
one space and two spaces are different states; `ws='none'` bounds it.

Jump-forward decoding emits forced single-token states without sampling; the
distribution is unchanged because those tokens have probability one, and the model
forward pass is saved for the run's positions. Structural tokens (opening quote of
a key, colon, comma between fixed fields, closing braces) are often forced, so a
calculator call has several; the optional cell counts saved sampling steps and
checks that decoded strings agree on all non-forced tokens.

Costs are per request and engines exploit batching: masks are computed for the
batch's distinct states, cached per grammar, and a shared grammar is compiled
once. The engines table separates compile-once and per-step costs; compiled
grammars are pinned as artifacts keyed by schema hash and tokenizer revision.
Fallbacks are a smaller pattern set, visited-state precomputation, and masks cached
to disk — no reduction that changes the accepted language.

### Correctness, Tests and Oracles <a id="so-correctness" name="so-correctness"></a>

A constrained decoder needs an oracle that says whether a string is accepted
without sharing the decoder's code: `re.fullmatch` for regular patterns,
`d2l.validate_args` and `jsonschema.validate` for schemas, and a reference
base64/JSON parser for wrapping. The oracle must accept exactly the language the
spec defines, not the automaton's implementation of it; `re` over the decoded
string is independent of the regex compiler, and a JSON parser plus schema
validator is independent for a schema. If the regex compiler and validator
disagree on a schema, one is wrong and the test finds it before a model uses it.

The tests are of four kinds: **hold-out acceptance** (valid strings generated;
both automaton and oracle accept), **mutation** (flip a byte, drop a required
field, change a type, insert whitespace outside policy; both reject), **boundary**
(empty string, shortest accepted string, maximal integer, escapes, unicode, range
edges), and **fuzz** (random token paths through automaton and oracle, acceptance
bits agreeing at every step; 10 patterns by 200 paths). The end-of-turn token is
the boundary a byte oracle does not see: the automaton allows it exactly at a
nullable state, and a generation cut by the cap at a non-final state is a prefix.
`is_final` is checked after the last token, and the generation cell reports the
fraction cut by the cap whose state was not final.

Oracles also interpret implementation differences: XGrammar and the chapter's
automaton may differ on end tokens, special tokens, partial UTF-8 and whitespace;
the mask-for-mask comparison runs 50 completions by 10 patterns, finds identical
masks on ASCII patterns, and classifies every difference. A difference that is an
XGrammar convenience is not a bug; one that changes the language accepted is, and
`re` decides the language. Syntax validity and semantic validity have separate
tests: a valid string with a wrong integer passes the grammar and fails the task
checker. The hierarchy — grammar acceptance, schema validation, execution, task
correctness — matches the error classes of [Section 27.1](#sec_lm_tool_calling).
Finally, the tokenizer revision, model `vocab_size` and end-token id are pinned and
the mask cache is keyed by all three.

### Distortion, KL and the Exact Conditional <a id="so-distortion-math" name="so-distortion-math"></a>

The masked distribution and the true conditional are related by a normalizer
product. For a prefix state $s\_t$, let
$Z(s\_t) = \sum\_{a \in A(s\_t)} p(a \mid s\_t)$. The masked sampler chooses each
allowed token with probability $p(a \mid s\_t)/Z(s\_t)$, so for
$y = y\_1\ldots y\_T$ its probability is
$\prod\_t p(y\_t\mid s\_{\lt t})/Z(s\_{\lt t})$: the numerator telescopes to
$p(y)$ and the denominator is the product of normalizers. The true conditional is
$p\_L(y) = p(y)/p(L)$, so
$q(y)/p\_L(y) = p(L)/\prod\_t Z(s\_t)$, and
$D\_{\text{KL}}(q\Vert p\_L) = \log p(L) - \mathbb{E}\_{y\sim q}[\sum\_t \log Z(s\_t)]$.

The two agree when the product is constant over the language: on a free string
$Z(s\_t) = 1$ everywhere; when the allowed set has the same total mass at every
constrained step, the ratio is 1. The toy language of
[Masking Is Not Conditioning](#so-distortion) has first-step normalizer $0.9$ and
second-step normalizers $0.01$ and $0.9$, so the product is $0.009$ for one
completion and $0.81$ for the other, reweighting them by $40.56$. The
path-dependence is the distortion; it is a property of the two measures, not an
approximation error.

The exact fix weights token $a$ by $p(a\mid s\_t)$ times $p(L \mid s\_t a)$, the
probability that $L$ can be completed after $a$. On a finite DFA over token states
this is backward dynamic programming over the state graph, computed once per
grammar and model; for the toy the completion weights are $p(x\mid a)=0.01$ and
$p(y\mid b)=0.9$, which give the exact conditional back. With unbounded length the
completion probability sums over arbitrarily long paths and is computable exactly
only for a finite state space.

The distortion has an upper bound from the mass lost by the mask: if
$Z(s\_t) \ge 1-\lambda$ at every constrained state, then the KL is at most
$T\log(1/(1-\lambda))$, growing linearly in constrained steps (the exercise
evaluates $T=20$, $\lambda=0.05$ at about $1.03$ nats). The bound is loose when
normalizers are near one on high-probability paths; the measured KL in the
notebook's real-model enumeration is compared with it, not substituted for it.

Temperature changes the picture: the mask applies to the temperature-scaled
distribution and the normalizers are computed from the same scaled distribution. A
low temperature concentrates allowed mass on the top token, the normalizer drops
toward zero where that token is disallowed, and the KL can jump; a high
temperature flattens the distribution. The mask-before-temperature rule is about
validity, not the KL; top-<span></span>$p$ after the mask cuts the allowed set by mass. The
model was not trained on a forced schema, so a grammar close to its training
distribution gives normalizers near one, while a far one gives distorted
conditionals; the recommendation is to match the training format's whitespace and
key order and measure the distortion.

### Validity Is Not Semantics: Boundaries and Abuse <a id="so-grammar-leak" name="so-grammar-leak"></a>

The guarantee is that the output is in the language — the schema's syntax, not the
task's answer. A grammar for a calculator call admits wrong operands; a
multiple-choice grammar admits the wrong letter; an integer grammar admits a wrong
integer. The notebook's accuracy arms are the empirical part: validity is
asserted, accuracy is measured with intervals.

A malformed request can abuse a grammar's language. A schema with an unbounded
string or `ws='any'` lets the model write until the token budget; an unbounded
array fills the context; a broad enum admits every string. These outputs are valid,
so the parser sees no error; the budget and lengths are limits outside the grammar.
The chapter's schemas bound string lengths and whitespace. A user-supplied schema
is untrusted input: a giant schema or pathological regex can make the compiler
slow, so the compiler caps schema size and regex state count, as a JSON parser
caps depth. A schema whose language is more permissive than intended is the
"grammar injection" analogue of prompt injection; the host compiles only schemas
it has reviewed.

A grammar cannot express abstention unless it has a no-call branch. In the
triggered form the model declines by writing no tag; in the forced form every
completion is a call, so irrelevance items are spurious calls by construction —
a mismatch of language and task, not a model failure. The right grammar for a
task with abstention includes an answer branch and a call branch; the triggered
arm is that branch for the tool-call format.

The boundary with the model's reasoning is the other abuse. A schema ordering
`{"answer": ..., "reasoning": ...}` answers before reasoning; a long forced prefix
can make reasoning infeasible; a tokenizer splitting schema punctuation differently
from training text adds unseen tokens. The side probe measures free form,
constrained answer, and constrained reasoning-then-answer; field order is a
substantive choice, and the recommendation is to put the reasoning field first.
The public debate about constrained decoding and reasoning is a special case:
accuracy can fall when reasoning is forced into a format, which does not contradict
validity; the chapter reports a validity row and an accuracy row separately. The
production consequence is defense in depth: grammar for syntax, validator for
types and ranges, sandbox for side effects, task checker for the answer.

### Implementing the Regex Layer and `d2l.TokenFSM` <a id="so-impl" name="so-impl"></a>

The regex layer has three pieces: a parser from the restricted syntax to an
expression tree, a derivative function with algebraic simplification, and the
token-level automaton. The parser reads literals, character classes, alternation,
concatenation, star, optional marker and the empty word; it raises on constructs
outside the fragment rather than approximating them. The tree is normalized to a
hashable form — alternatives sorted and deduplicated, concatenations flattened,
stars of stars collapsed — so state equality is structural and the derivative memo
is keyed by (state, byte).

The derivative function implements the rules: for a literal and input byte, the
empty word if equal and the empty language otherwise; character-class membership;
alternatives' derivatives; concatenation's derivative unioned with the nullable
left followed by the right's derivative; for the star, the star followed by the
derivative of the body. Simplification normalizes the result for the memo key;
the derivative of the empty language is the dead state, transitions into it are
pruned, and a nullable expression is final.

The token automaton builds, per state, the allowed tokens and each token's next
state. The vocabulary sits in a byte trie with token ids at nodes; walking from the
current state, compute the byte derivative for each child, recurse only if not
dead, and at nodes with token ids record the derivative as the token's next state.
A token whose bytes reach a live state is allowed; one whose bytes are a prefix of
an admitted character is allowed with that prefix state; one whose last byte
reaches the dead state is masked. The walk is typically cut early because the
first byte's derivative removes most of the trie. The API is `start()`,
`mask(state)`, `step(state, token_id)`, `is_final(state)`; `d2l.TokenFSM` adds
caching and the vocabulary-size argument.

The tests check a tiny language with a known automaton (`{ab}` with vocabulary
`{a, b, ab}`), the pattern-set counts, the `re` oracle, and the token-path fuzz:
no reachable state may have an empty mask, and allowed tokens' decoded bytes must
reach a live state. Extending to context-free grammars replaces the state with a
parse stack and the derivative with the parser transition, with masks from FIRST
sets; the chapter keeps the regular automaton and names the extension.

### Worked Examples: From Schema to Mask <a id="so-worked" name="so-worked"></a>

The five-word enum schema
`{"type": "string", "enum": ["north", "south", "east", "west", "center"]}`
compiles to an alternation of five quoted literals; states are prefixes of the
five words. At the start the allowed first bytes are the quote and `n`, `s`, `e`,
`w`, `c`; after the quote the state is the union of the five prefixes and the mask
admits any token whose bytes are a prefix of one. Tokens like `north`, `n` and
`orth` are non-canonical splits of the same string and are both admitted. The
closing quote leads to the final state where the end token is allowed.

The ISO date schema, a string matching `\d{4}-\d{2}-\d{2}`, has a state per
position; after the year the mask admits only the dash, and the month and day are
any two digits. The date's semantic validity — month 01 to 12, a valid day — is
not enforced unless the pattern enumerates the valid values; the mask guarantees
a date-shaped string and the validator checks the date when a semantic constraint
exists.

The calculator call wraps an object with a required `expression` string in the
call tags: the language is the tag, the JSON object with the key, a bounded
alphabet string of digits, operators and parentheses, the close tag and the end
token. The string states distinguish the open string, an open parenthesis, a
digit and the closing quote; if the grammar does not enforce parenthesis balance,
the executor catches unbalanced expressions. Token spanning is real — `12` spans
two digit transitions — and the mask after a digit admits digits, operators,
parentheses and the closing quote; the notebook reports state count and average
mask density for the string state, the source of dense-mask cost.

The answer object `{"answer": N}` has a single integer field; adding
`{"reasoning": S, "answer": N}` inserts a free string whose mask is almost the
whole vocabulary and which can dwell for hundreds of tokens. The mask density is
near one, the state count constant, and the cost one dense bitvector per state;
the accuracy difference between the schemas is the difference between a model
allowed to reason and one not, making field order a design decision with an
accuracy effect. A bounded array `{"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 4}`
compiles to a bracket, two to four comma-separated integers and a closing bracket;
without bounds the star's loop state admits a comma or the closing bracket and the
generation budget is the only length bound.

| pattern | states (order) | mask at the start | dense states |
|---|---|---|---|
| five-word enum | prefix states of the five words | quote and first letters of the five words | only the quoted string states |
| ISO date | position in the pattern | quote and digits | digits inside the date |
| calculator call | tag, object, string states | the open tag | the string's interior |
| `{"answer": N}` | object, integer | the opening brace | the integer state |
| array 2–4 integers | bracket, elements, commas | the opening bracket | the element states |

Three points follow: state count is a property of pattern structure, not length;
dense states (masks covering most of the vocabulary) dominate cost; and semantic
constraints — date validity, parenthesis balance, integer range — are not in the
syntax unless the language is enumerated. The pattern table prints, per pattern,
states, transitions, largest mask, average mask density and first-mask build time;
the engine table reports seconds per step for XGrammar, Outlines, llguidance and
the pure-Python reference.

### What the Notebook Measures <a id="so-notebook" name="so-notebook"></a>

The notebook asks whether a tokenizer-aware masker keeps call accuracy at a 100%
parse rate, and what the whitespace policy and trigger do to accuracy, spurious
calls and time. The model is Qwen3-0.6B on CPU, with Qwen3-1.7B behind `--gpu` on
T1 with double the items, non-thinking and greedy; the items are 30 per BFCL
category for simple, multiple, parallel and irrelevance from `lm-bfcl-subset`
(120 items), with the schemas of [Section 27.1](#sec_lm_tool_calling) through
`d2l.tool_call_regex`.

The arms are unconstrained, forced call with single whitespace, triggered
grammar, and forced call with no whitespace. Checks: the regex engine against
`re.fullmatch` on 10 patterns by 200 strings; `d2l.schema_to_regex` on 8 schemas
with 100 valid instances matching and 100 mutated instances failing both the
regex and `d2l.validate_args`; the token automaton against `re` on decoded strings
over 10 patterns by 200 random token paths with no reachable empty mask; the toy
distribution cell reproducing $1.7028$ nats and 200,000 samples within three
standard errors; and a mask-for-mask comparison with XGrammar on 50 completions by
10 patterns, identical on ASCII patterns and every difference explained by end
tokens, special tokens, partial UTF-8 or whitespace.

The surviving claim: schema validity is 100% for constrained arms by construction
(asserted), the forced arm calls on every irrelevance item while the triggered arm
does not, and accuracy effects are reported with paired function-clustered
intervals (greedy, so no sampling noise) with no direction asserted. A 40-problem
side probe compares free-form reasoning followed by `Answer: N`, constrained
`{"answer": N}`, and constrained `{"reasoning": ..., "answer": N}`, with no claim
unless the interval excludes zero. Reused pieces: `sample_next` from
[Section 8.6](13_recurrent-neural-networks.md#sec_decoding) with its logits step
replaced; `d2l.load_bfcl`, `d2l.bfcl_match`, `d2l.parse_tool_calls`,
`d2l.validate_args` and `d2l.classify_call` from
[Section 27.1](#sec_lm_tool_calling); and `d2l.paired_bootstrap`. T0 is the full
configuration; no artifact is committed, and the mask-cache timing table is
printed, not stored.

Reference implementations are XGrammar (API 0.1–0.2, pinned), Outlines,
llguidance and vLLM `structured_outputs`; versions are pinned and the `re` oracle
is kept if production cells break. Fallbacks: visited states only are precomputed
if the pure-Python walk exceeds 1 second per state, masks are cached to disk keyed
by pattern and tokenizer revision, and 120 items exceeding 10 minutes on CPU cut to
20 per category or require `--gpu`.

### Summary <a id="summary-2" name="summary-2"></a>
- A JSON schema of bounded depth and fixed key order is a regular language;
  `d2l.schema_to_regex` and `d2l.parse_regex` give a byte-level derivative
  automaton, a token is allowed when its byte string reaches a live state, and the
  end-of-turn token is allowed exactly at a final state.
- `d2l.TokenFSM` walks the vocabulary trie one state per token, so tokens may span
  transitions and non-canonical tokenizations are allowed; the mask uses the
  model's 151,936 columns, not the tokenizer's 151,669 ids, and padding ids are
  always masked.
- Masking is not conditioning: masked sampling gives $q(y) = p(y)/\prod\_t Z(s\_t)$,
  not $p(y)/p(L)$; they agree only when the normalizer product is constant, the KL
  is $\log p(L) - \mathbb{E}\_q[\sum\_t \log Z(s\_t)] \le T\log(1/(1-\lambda))$,
  and the toy $\\{ax, by\\}$ gives ratios $40.56$ and $0.45$ and KL $1.7028$ nats.
  The exact conditional weights tokens by completion probability, computable by
  backward DP on a finite automaton but intractable for unbounded grammars.
- Mask before temperature and top-<span></span>$p$; fix a whitespace policy (`none`, `single`,
  `any`); use a triggered grammar to preserve abstention and start it when the
  think block closes; jump-forward emits forced tokens without sampling; a cut
  trace is a valid prefix, not a valid output; bytes above `0x80` can be invalid
  UTF-8.
- Constrained decoding guarantees parse validity, not correctness, abstention or
  reasoning quality: the triggered grammar permits a no-call branch while a forced
  grammar calls on every irrelevance item, the side probe compares reasoning
  orders and formats, and accuracy changes are measured with paired intervals.
- Cost is in building masks, not applying them: mask caching per state, sparse
  transitions and first-byte filtering reduce it; dense states are free strings
  (about 19 KB per bitvector), and compiles are cached per schema hash and
  tokenizer revision. Correctness rests on independent oracles (`re.fullmatch`,
  JSON schema validators, a JSON parser), hold-out, mutation, boundary and
  token-path fuzz tests, and mask-for-mask comparison with XGrammar.

### Exercises <a id="exercises-2" name="exercises-2"></a>
1. **(derive) When the end token is allowed.** Show that the end-of-turn token is
   allowed exactly at final (nullable) states, and give a state that is live but
   not final in $\\{ab\\}$ with vocabulary $\\{a, ab\\}$.
1. **(derive) Completion weights for the toy.** For $\\{ax, by\\}$, compute the
   completion weights $p(x \mid a)$ and $p(y \mid b)$, show that weighting the
   first-step choice gives the exact conditionals $0.0137$ and $0.9863$, and
   compare with masked sampling's $0.5556$ and $0.4444$.
1. **(derive) The KL bound.** At $T = 20$ and $\lambda = 0.05$, evaluate
   $T\log(1/(1-\lambda))$ (about $1.03$ nats) and compare with $\ln 2$.
1. **(measure) The three whitespace policies.** On the same items, compare none,
   single and any for accuracy, spurious calls, missing answers and time; say
   which policy the model's habit prefers.
1. **(measure) The reasoning-order probe.** At $n = 200$ on Qwen3-1.7B, compare
   free-form reasoning followed by `Answer: N`, constrained `{"answer": N}`, and
   constrained `{"reasoning": ..., "answer": N}` with paired intervals.
1. **(check) A schema outside the fragment.** Give a recursive and an
   unbounded-depth schema to `d2l.schema_to_regex`, and check whether it raises,
   bounds the depth or emits a wrong language.
1. **(open) Strict UTF-8, references and jump-forward.** Enforce strict UTF-8 in
   the byte grammar; add `$ref` and recursive schemas; implement jump-forward for a
   single-choice state, reporting sampling steps saved and distribution change.
## Agent Loops and Harnesses <a id="sec_lm_agent_loops" name="sec_lm_agent_loops"></a>

On a repair task that needs five commands in a row, the model of
[Section 27.1](#sec_lm_tool_calling) redoes a step it has already finished,
because the output of that step scrolled out of a context it never managed. The
opening cell is a 12-line scripted agent that applies the gold patch and
succeeds; the live model over three seeds prints outcome, steps, summed prompt
tokens and generated tokens, with summed prompt exceeding the final context
length by a large factor. When the agent fails, is it the model's failure or the
harness's?

### The Loop and Its Notation <a id="al-loop" name="al-loop"></a>

The model emits an action; the harness executes it in a sandbox and returns an
observation; the loop repeats until the episode ends on `submit`, a step limit, a
context overflow or a format limit. An episode is the MDP of
[Section 14.1](06_reinforcement-learning-01-resources-and-further-reading.md#sec_mdp)
at the turn level: prompt is the start state, agent turn $y^{(m)}$ the action,
observation $o^{(m)}$ the environment's return, a step limit is truncation, and
the context is the state.

| loop object | RL notation | meaning |
|---|---|---|
| prompt | $x$ | task instruction and system prompt |
| agent turn $m$ | action $y^{(m)}$ | tool call or message written by the model |
| observation | environment step | sandbox output returned as text |
| trajectory | trajectory $\tau$ | prompt, turns and observations up to `submit` |
| policy | $\pi\_\theta$ | the agent model |
| reward | $r(\tau)$ | the hidden-test outcome, 0 or 1 |

[Section 27.4](#sec_lm_agentic_rl) extends this with $M$ turns, histories $h\_m$,
observations $o^{(m)}$, the environment $P\_{\text{env}}$ and a loss mask
$\kappa\_t \in \\{0, 1\\}$. Compounding error applies with the context as state:
per-step disagreement $\varepsilon$ bounded on the expert's states gives up to
$\varepsilon T^2$; bounded on the learner's own states, at most $u\varepsilon T$.
With per-step hazard $\eta$ and recovery probability $r$, the chance no
unrecovered error remains after $m$ steps is $(1 - \eta(1 - r))^m$; the notebook
measures $\eta$ from failure labels. Replay is deterministic and the token
identity is checked.

### Code as the Action Space <a id="al-interfaces" name="al-interfaces"></a>

The action is code in three agent-computer interfaces (ACIs):

| interface | action space | tools and observation |
|---|---|---|
| bash-only | one shell command per turn | stateless shell; `cd` and variables do not persist; output capped at 2,000 characters head and tail plus the exit code |
| ACI | shell plus file viewing, editing and search commands | the SWE-agent file viewer and editor; the same observation cap and exit code |
| CodeAct | one Python program per action | executed in an interpreter; stdout returned; the restricted interpreter is not a security boundary |

`d2l.bash_interface`, `d2l.aci_interface` and `d2l.codeact_interface` build the
three, each observation capped at 2,000 characters with head, tail and exit code.
The bash-only interface is stateless and says so. A scaffold change can move
success as much as a model change, so every result reports the harness with the
model; hidden tests defeat overfitting to visible ones, and editing `tests/` must
not pass.

### Context over Long Horizons <a id="al-context" name="al-context"></a>

The prompt is resent every step, so its cost grows quadratically with the horizon
unless the cache is reused. With initial prompt $c\_0$ tokens, $T$ steps and
generated and observed tokens $a\_s$, $o\_s$ at step $s$, recomputing from
scratch gives
$$P\_{\text{full}} = T c\_0 + \sum\_{s=1}^{T-1} (T - s)(a\_s + o\_s),$$
while prefix caching prefills each token once:
$$P\_{\text{cache}} = c\_0 + \sum\_{s=1}^{T-1} (a\_s + o\_s).$$
At constant $u$ per step these are $T c\_0 + u T(T-1)/2$ against $c\_0 + u(T-1)$;
with $c\_0 = 800$, $T = 12$, $u = 300$ the totals are $29{,}400$ and $4{,}100$.
The cache reuses keys and values of an unchanged prefix
([Section 11.3](03_transformers-01-the-transformer-block.md#sec_kv-cache)).
Qwen3's template drift breaks prefix caches silently while Qwen3.5 is
prefix-stable ([Section 27.1](#sec_lm_tool_calling)), hence Qwen3.5-4B here.

Context policies trade what the model sees against tokens. **Full** keeps every
turn and observation. **Observation masking** keeps the last $k$ observations
verbatim and replaces older ones with a placeholder, costing no generated tokens.
**Compaction** summarizes history at half the context budget; replacing $H$ history
tokens by a summary of $S$ tokens costing $\phi S$ generated tokens pays only when
remaining steps $R$ exceed $\phi S/(H - S)$ without caching, or
$(\phi S + c\_0 + S)/(H - S)$ with it. **File memory and subagents** move state out
of the prompt; **interleaved thinking** keeps earlier reasoning across turns. A
prompt within budget is passed whole, or the episode ends with `ctx_overflow`,
never with silent truncation.

### Agent Skills and Progressive Disclosure <a id="al-skills" name="al-skills"></a>

An Agent Skill is a folder with a `SKILL.md`: name and description load at
startup, full instructions only when a task matches, bundled scripts only when
executed. That three-stage loading is **progressive disclosure**, a context
policy for procedural knowledge. The notebook measures each stage's token cost on
the repair tasks; when the skills cell joins the grid it is ACI plus a
build-and-test skill, otherwise writing a `SKILL.md` for the project's build and
test procedure is the open exercise.

### Failure Taxonomy and Cost Accounting <a id="al-failures" name="al-failures"></a>

Failed episodes get one of nine labels:

| label | what it is |
|---|---|
| format | the action does not parse as a tool call or a code block |
| action loop | a command or action already issued is repeated |
| context overflow | the prompt exceeds the context budget and the episode ends |
| navigation | the agent cannot find the file or function to edit |
| edit failure | the edit does not apply or leaves a syntax error |
| wrong fix | tests run but the hidden tests fail |
| regression | a test that passed before now fails |
| tampering | tests or grader files are edited instead of the code |
| no submit | the episode ends at a step, context or format limit without `submit` |

Two hand labelers label 30 failed episodes and report agreement with per-label
counts. Each episode records cost and latency split into model and tool seconds,
steps, generated tokens and summed prompt tokens (convention stated, since cached
and uncached differ by the quadratic factor), status counts, and every tool
call's exit code.

### What an Agent Is and What the Harness Contributes <a id="al-agent-def" name="al-agent-def"></a>

An agent is three things together: a **model** (the policy that reads context and
writes the next turn), a **harness** (renders context, parses the turn, executes
the action, stores the observation, enforces limits, decides when the episode
ends) and an **environment** (sandbox, files, tools, grader). A benchmark result
is a property of the triple, not the model alone: the same model with a
bash-only, file-editing or code-execution interface can score differently, and a
paper's number without its harness is about a different system. The section's
central claim is that the harness is first-class — a scaffold change can move
success as much as a model change — so every result names the model, interface,
context policy, step and token limits, sandbox rung and grader.

The historical templates combine the three parts differently: **ReAct**
interleaves reasoning, action and observation; **Reflexion** adds a reflection
written after failure and retried in context; **SWE-agent's ACI** designs commands
and observations for the model; **CodeAct** makes the action a Python program; the
**chat API's function calling** is the industrial template. Harness
responsibilities: render prompt, tool descriptions and conversation prefix-stably;
parse the turn (strictness decides preamble acceptance); execute in the sandbox and
format the observation with truncation and exit code; apply the context policy;
check limits; detect `submit`; call the grader; log every step for replay and cost.

Harness choices interact with training: a model fine-tuned on one interface has a
prompt distribution tied to its command names, observation format and system
prompt, so a harness change is a distribution shift. The lock-step comparison
keeps model, seeds, tasks, limits and context budget fixed and changes only the
interface. The term **agent** is sometimes opposed to a **workflow** with fixed
steps; the distinction guides design but the evaluation cannot rely on it. The
scripted oracle solves 30 of 30 and the live model is far below it, so the task is
solvable and the gap is the agent's.

### Action Spaces and Interface Design <a id="al-interfaces-detail" name="al-interfaces-detail"></a>

The bash-only interface runs one shell command per turn in a fresh shell: `cd`
and variables do not persist, and the system prompt says so. The ACI interface
adds a small set of commands — view a file with line numbers, search, replace
lines, create a file, run tests — each with a stable name and documented
observation format. CodeAct's action is a whole program; the observation is
stdout. The spaces are not ranked: bash is most general and least constrained,
ACI trades generality for commands the model can use reliably, CodeAct trades
interactivity for expressiveness within a turn.

Observation format is half the interface. Output is a text block with the exit
code, capped at 2,000 characters keeping head and tail (setup/usage text and the
error or summary) with a visible marker for the dropped middle; the cap is stated
in the prompt so the model can read a specific range instead of re-running. The
exit code is a separate field (zero exit with empty output differs from nonzero
with empty output), stderr merges with stdout, and an edit failure names its
reason. The observation is data, but the model reads it as instructions — the
trust problem of [Section 27.5](#sec_lm_agent_eval).

The commands are a grammar whose documentation is the tool schema; format errors
are the `format` label. Schema-constrained decoding
([Section 27.2](#sec_lm_structured_outputs)) removes format errors for JSON-schema
commands, while raw shell cannot be constrained; the chapter uses a line-based
command format easy to parse and imitate. Small choices — cap size, exit code,
line numbers, search defaults, timeout, error wording — change every later prompt,
so the ablation grid differs in one choice per cell. The filesystem is the
persistent state; a persistent shell would change `cd` semantics, so the chapter
uses a fresh process per command and the context as memory.

### The System Prompt and the Task Contract <a id="al-prompt-system" name="al-prompt-system"></a>

The system prompt is the task contract and the harness's only chance to tell the
model what the loop is. It states the goal, the commands with syntax and
semantics, the rules (do not edit tests or the grader; hidden tests are hidden;
the patch is the answer), the response format, the limits and the ending (`submit`).
The task instance arrives in the first user message, so the system prompt is
shared across tasks and cacheable. Wording must match the harness parser and
error messages; the prompt states the observation cap and truncation rule; the
chapter uses no worked example in the system prompt, only command syntax.

The prompt is trusted text; task files, tool outputs and the user message are
untrusted. Saying that tools and files are data is a mitigation, not a guarantee;
the hard defenses are the sandbox, the least-privilege tool gate and the rule that
no secret is in the context (the harness's sandbox has a scrubbed environment and
no network). The system prompt's hash and template revision are pinned with every
run, and a prompt change is a change of the experiment. The system prompt, first
user message and tool schemas are immutable across the episode — the cacheable
prefix — so no timestamp or random id at the front.

### Control Flow: Termination, Limits and Retries <a id="al-control" name="al-control"></a>

The loop ends in one of a small set of ways and the ending is part of every
result: a **submit** (followed by the grader), a **step limit**, a **context
overflow** (the next prompt would exceed the budget), a **format limit**
(unparseable turn with no repair remaining), a **wall timeout** or a **token
budget**. The status is the first field of the record, and success requires status
`submit` and a passing grader. Termination is a design choice: `repair30` needs
about five commands in the golden script, so the step limit of 15 gives three
times the oracle's steps. Loop detection hashes each normalized action; the
chapter shows the unchanged observation to the model rather than adding a special
hint.

Retries within a step are a separate budget: a format error gets at most one
retry with a message stating the expected format; a tool error is an observation
and does not consume a retry; a tool timeout is an observation with an error exit.
The grader is out of reach: success is every fail-to-pass and pass-to-pass hidden
test passing with the patch on the untouched repository, run in a clean copy;
tampering with visible tests or grader files is detected and labelled. The harness's
log is the data structure tying the loop to training: `d2l.Episode` records each
step's turn, observation, token counts, timings and status, and the training
section's `Trajectory` extends the record with reward and mask.

### Memory, Files and State Outside the Context <a id="al-memory" name="al-memory"></a>

An agent's memory is what it can act from: the context, the files it writes and
the harness state the prompt exposes. The context is fixed-size working memory;
the filesystem is unbounded memory read back on demand. Policies: **scratchpad**
(reasoning in context, costing tokens every later turn); **file memory** (a note
read when needed, not in context until read); **subagent memory** (private context
returning only a report, tokens charged to the episode); **retrieval memory**
(query result as observation). The chapter uses the filesystem as state and the
context as working memory, with no vector memory; the plan file is the exercise.
Safety is the context's: a written file is data the model reads, and the sandbox's
workdir view is restricted; `SKILL.md` files are instruction memory, a malicious
skill the memory-injection threat of [Section 27.5](#sec_lm_agent_eval).

### Context Cost, Compaction and Caching in Detail <a id="al-context-math" name="al-context-math"></a>

Without a cache each step's prompt is prefilled from scratch; with a prefix cache
the unchanged prefix's keys and values are reused and only the suffix is
prefilled. With initial prompt $c\_0$, steps $s = 1,\ldots,T$, generated action
$a\_s$ and observation $o\_s$:

$$P\_{\text{full}} = T c\_0 + \sum\_{s=1}^{T-1} (T - s)(a\_s + o\_s),\qquad
P\_{\text{cache}} = c\_0 + \sum\_{s=1}^{T-1} (a\_s + o\_s).$$

The difference is the quadratic term. At $c\_0 = 800$, $u = 300$ per step and
$T = 12$ the totals are $9{,}600 + 19{,}800 = 29{,}400$ and $800 + 3{,}300 = 4{,}100$ (ratio about seven); at $T = 30$ the no-cache term is $300 \cdot 435 = 130{,}500$ against $300 \cdot 29 = 8{,}700$. The KV cache holds one key and value
per layer per head per token; the memory is $2 H\_{kv} d\_h e$ bytes per token per
layer, and a long episode's cache is a major resource
([Section 11.3](03_transformers-01-the-transformer-block.md#sec_kv-cache)).

Masking and compaction change the sums. With observation masking at window $k$
and placeholder $p$, an observation contributes $p$ instead of $o\_s$ after it
leaves the window; the saving is $\sum\_s (T - s - k)\max(0, o\_s - p)$. With
compaction at half the budget, $H$ history tokens become a summary of $S$ tokens
costing $\phi S$ generated tokens; break-even in remaining steps $R$ solves
$R H$ against $\phi S + R S$, giving $R \gt \phi S/(H - S)$ without a cache and
$(\phi S + c\_0 + S)/(H - S)$ with one. Masking needs no generated tokens;
compaction is the most expensive per saved token. The cache hit rate is itself
reported because a date, random id or per-turn change at the front invalidates
everything after it, and prefix stability ([Section 27.1](#sec_lm_tool_calling))
lets the cached prefix include previous turns. Cached and uncached totals are
reported separately.

### Error Recovery, Loops and the Failure Taxonomy <a id="al-recovery" name="al-recovery"></a>

The repair task is a test-driven loop, and most turns are recovery turns: edit,
run tests, read a traceback, edit again. The observation form helps or hurts: a
traceback's last line names the error and file/line, the head has the invocation
and the tail the error, and the 2,000-character cap keeps both; an edit error names
the reason. The labels' repairs differ: format needs a clearer instruction or
constrained decoder, action loop a hint or context policy, context overflow masking
or compaction, navigation a search tool, edit failure a more robust editor, while
wrong fix, regression, tampering and no submit are task or rule failures. Two hand
labelers label 30 failed episodes with a codebook; per-label counts show which
failures an interface contrast eliminated.

Loop detection normalizes and hashes an action; a repeated (action, observation)
pair is a loop in the strong sense. The harness does not end the episode on a
loop (the step limit bounds the run) and the label is assigned on failure; the
loop-detection cell counts repeated pairs. Recovery from a failed tool call is
separate from recovery from a failed task: a timeout or exception is an error
observation with a nonzero exit code, not a parse error, and the step count
includes the failed attempt. Treating every nonzero exit as a format error would
spend the retry budget on a legitimate command.

### Skills, Tools and Procedural Knowledge <a id="al-skills-detail" name="al-skills-detail"></a>

A skill folder carries a `SKILL.md` with front matter (name, description) and a
body with the procedure, examples and pointers to bundled scripts. At startup only
names and descriptions are in the system prompt; a matching task loads the body; a
bundled script runs and only its output is returned. Matching is the design
decision: a description should name the task in the user's terms ("build and test
a Python project whose tests run under pytest" matches a repair task; "general
helper" matches everything); the harness matches by classifier, keyword rule or the
model's choice. A skill's description is prompt text, so a malicious skill is the
same trust problem as a malicious tool description — review, pin, allow-list.

### Evaluating Agent Harnesses: Protocols and Confounds <a id="al-eval-harness" name="al-eval-harness"></a>

An agent benchmark result is a number about a system, so the protocol must state
its components and conditions: model (revision, precision, sampling parameters,
thinking mode), harness (interface, system prompt, context policy, limits,
retries), environment (sandbox rung, tool versions, timeouts) and grader; and task
set and split, seeds, trials per task, temperature, context budget, GPU type,
engine version, statistics. The protocol fixes the model-revision pair and varies
one harness component at a time: interface contrast (ACI minus bash), context
policies (full, masking, compaction) and, if budget allows, the skill arm. Seeds
are 0 and 1 for the four main cells, with a pre-registered third seed if a claimed
contrast's interval includes zero; statistics are per-task success averaged over
30 tasks with a bootstrap interval over tasks.

Confounds the design avoids: a prompt tuned on the test tasks (fixed before the
grid, hash recorded); a step limit tuned per arm (limits equal across arms);
sampling temperature affecting multi-step trajectories (the seed spread measures
it); task-set bias toward one interface (all arms use the same 30 tasks). The
scripted oracle solves 30 of 30 under all three interfaces and the random-edit
policy 0 of 30, so the task is solvable, the interface can express the solution,
and the grader accepts no noise; the oracle is a ceiling, not a comparison arm.
Reported per cell: success, steps, summed prompt tokens (uncached convention),
generated tokens, wall seconds split into model and tool, failure labels and
statuses. The cost frontier is reused in [Section 27.5](#sec_lm_agent_eval).

### Sandboxing and the Execution Environment <a id="al-sandbox" name="al-sandbox"></a>

The sandbox is the boundary between the model's actions and the host, and is
**accident-grade**: it prevents an honest command from destroying the host or
workdir, not an adversarial command exploiting a kernel bug; a gVisor container or
microVM is the adversary-grade answer. The isolation ladder is probed at run time:
`bwrap` with network, PID and IPC namespaces unshared, read-only system binds and
a writable workdir bind; then `unshare`; then resource limits and an environment
scrub only, with a banner. `Sandbox.selftest()` runs on the actual host and prints
CONTAINED or ESCAPED for ten threats, and `capabilities()` reports the network
block and active rung.

| limit | default | mechanism |
|---|---|---|
| CPU time | 10 s | `RLIMIT_CPU` |
| address space | 2,048 MB | `RLIMIT_AS`, virtual size, not enforced on macOS |
| file size | 10 MB | `RLIMIT_FSIZE` |
| open files | 64 | `RLIMIT_NOFILE` |
| extra processes | 64 | `RLIMIT_NPROC`, per user |
| wall timeout | 20 s | group kill |
| output | 20,000 bytes | cap on stdout and stderr |
| workdir | 50 MB | watchdog |

`RLIMIT_AS` is virtual size and not enforced on macOS; `RLIMIT_NPROC` is per
user; the wall timeout kills the process group so forked children die; the
watchdog checks workdir size on a timer. The filesystem view is the workdir plus
read-only system paths; the environment is scrubbed. Network is the characteristic
risk: rung 1 unshares the network namespace (loopback only); rung 3 has the host
network and is a banner-level limitation. A cell needing a sandbox checks
`capabilities()` and skips or replays committed outcomes rather than running
unsandboxed; `net_blocked` is fail-closed for the agents of
[Section 27.5](#sec_lm_agent_eval). Observation: stdout and stderr merged, capped
at 20,000 bytes by the sandbox and 2,000 characters by the harness, with exit code
and timeout message.

### The Harness as Code: Architecture and Interfaces <a id="al-schemas" name="al-schemas"></a>

The harness is a small module with clear seams: `d2l.Episode` is the record (task
id, revisions, turns and observations, token counts, timings, status, labels,
reward); `d2l.Sandbox` is the execution boundary with `run(command)`;
`d2l.run_python` is the code-in-action helper; `d2l.bash_interface`,
`d2l.aci_interface` and `d2l.codeact_interface` each define the action parser,
prompt command list and observation formatter. Context policies are functions from
turn list to prompt list; `d2l.run_batch` runs the loop over a batch;
`d2l.grade_repair` runs hidden tests; `d2l.failure_labels` applies the codebook;
`d2l.cost_report` sums tokens and seconds; `d2l.load_repair30` loads tasks.

The loop's invariants are tests: system prompt and first user message are
preserved and never removed by a context policy; the last $k$ observations are
verbatim after masking; compaction leaves the last two steps; a prompt over budget
ends as `ctx_overflow` rather than being truncated; replay with the same seed and
model revision yields the same token sequence; token identity holds; the grader
passes the golden patch and rejects the unpatched repo; the oracle solves all tasks
and the random-edit policy none.

### Scaffolds at Scale and Open Problems <a id="al-scale" name="al-scale"></a>

The scaffolds span a range of commitments: `mini-swe-agent` is a bash-only
reference in about 100 lines, a readable baseline that cannot hide a harness bug;
SWE-agent is the ACI reference; smolagents is the CodeAct reference; OpenHands and
larger platforms are read rather than run. SWE-bench Verified — 500 tasks, 12
repositories, a Docker container per task, about 120 GB — is discussed and not run;
`repair30` is a book-authored set small enough to inspect.

Four open problems: **context over long horizons** (the quadratic prompt cost;
task-aware policies — file-tree map, test-status summary, structured memory — are
the direction); **reliable interfaces** (format and edit failures are
interface-design problems; a menu of structured actions is one direction);
**verifiable feedback** (without a programmatic checker a learned checker's errors
are the reward's errors); **safety and trust** (accident-grade sandbox, open
injection problem, long-horizon agents with shell and network). Scale is also cost:
tokens per episode grow quadratically without a cache and linearly with one; the
frontier and the reliability numbers of [Section 27.5](#sec_lm_agent_eval) are the
two axes of a deployment decision.

### Worked Cases: The Repair Loop by the Numbers <a id="al-worked" name="al-worked"></a>

A nine-step episode on a repair task with $c\_0 = 800$ tokens and $u = 300$
tokens per step: without a prefix cache
$P\_{	ext{full}} = 9 \cdot 800 + 300 \cdot (8 \cdot 9/2) = 18{,}000$; with the
cache $P\_{	ext{cache}} = 800 + 300 \cdot 8 = 3{,}200$. The difference, 14,800
tokens of prefill work, is what the cache saves. Generated tokens are 2,700; the
summed-prompt-to-generated ratio is about 6.7 without the cache and 1.2 with it.
The final context is 3,200, so the no-cache prompt sum exceeds it by a factor of
5.6.

With observation masking at $k = 3$ and placeholder $p = 20$, the first three
observations stay verbatim and older ones are replaced as they leave the window;
the masked context at step 9 is about $800 + 3 \cdot 300 + 6 \cdot 20 = 1{,}820$
tokens against 3,200 unmasked. At step 5, compacting $H = 2{,}000$ tokens into a
summary of $S = 400$ at $\phi = 2$ costs 800 generated tokens to save about
$4 \cdot 1{,}600 - 4 \cdot 400 - 800 = 4{,}000$ prompt tokens over the remaining
four steps; the threshold $\phi S/(H - S) = 0.5$ is below $R = 4$, so compacting
pays.

The failure side is a hazard calculation: with per-step unrecovered-error
probability $\eta = 0.1$ and recovery $r = 0.5$, the chance no unrecovered error
remains after $m$ steps is $(0.95)^m$ — 0.60 after 10 steps and 0.36 after 20. The
notebook measures $\eta$ from failure labels; independence of steps is the
assumption the exercise asks the reader to state. On the interface side, ACI's
replace-by-lines edit fails when the range is out of bounds or the old text does
not match, costing a turn and its observation, while a whole-file rewrite succeeds
whenever syntactically valid but costs tokens proportional to file length.

### What the Notebook Measures <a id="al-notebook" name="al-notebook"></a>

The notebook asks whether the interface or the context policy moves success and
cost more for a 4B agent on 30 repair tasks under a small context budget. The
model is Qwen3.5-4B (text-only, non-thinking, temperature 0.7, top-<span></span>$p$ 0.8, at
most 512 new tokens per step; Qwen3-4B is the fallback by the pilot rule). The
tasks are book-authored `repair30`: ten Python modules of 40 to 80 lines, three
injected bugs each, four visible and four to eight hidden pytest tests, success
defined as every fail-to-pass and pass-to-pass hidden test passing with no
tampering; `dev10` is the ten-task calibration split. `max_steps` is 15, and
`max_ctx_tokens` is chosen on `dev10` from $\\{3{,}072, 4{,}096, 6{,}144, 8{,}192\\}$
as the smallest value at which the base configuration overflows in 15 to 40% of
episodes, written before the test run.

The arms are ACI with full context, observation masking ($k = 3$) and compaction,
plus bash-only with full context; seeds 0 and 1, with a pre-registered seed 2 for
all four cells only if a claimed contrast's interval includes zero while its point
estimate exceeds the between-seed difference. That is 240 episodes (360 at most),
run offline with vLLM (`run_grid.py`, committed) and analyzed from
`lm-agent-runs-ablation`. A skills arm (ACI plus a build-and-test skill) is a fifth
cell only if the budget allows; otherwise its token cost is measured on `dev10`
and the arm is the open exercise.

Checks: `Sandbox.selftest()` prints CONTAINED or ESCAPED for ten threats (infinite
loop, memory bomb, fork bomb, disk fill, many files, outbound connection, reading
outside the workdir, writing outside the workdir, secrets in the environment,
signals to other processes) and agrees with `capabilities()`; the grader passes 30
of 30 gold patches, 0 of 30 unpatched, and flags tampering; a scripted oracle
solves 30 of 30 under all three interfaces and a random-edit policy 0 of 30;
policy unit tests check prompt preservation, at most $k$ verbatim observations,
compaction leaving the last two steps, budget endings, deterministic replay and
token identity.

The surviving claims: the interface contrast (ACI minus bash) exceeds the
task-cluster bootstrap interval and seed spread; masking and compaction lower
summed prompt tokens at equal or better success; masking matches compaction at
lower cost; a floor effect in the bash cell is reported, not tuned away. Per cell:
success per task (mean over seeds), steps, summed prompt tokens (uncached
convention), generated tokens, wall seconds split into tool and model, failure
labels and status counts. T1 runs ten development tasks with one seed on two cells
in at most 15 minutes; artifacts are `lm-repair30`, `lm-repair30-dev10` (MIT-0)
and `lm-agent-runs-ablation`.

### Summary <a id="summary-3" name="summary-3"></a>
- An agent is model plus harness plus environment: the harness renders the
  context, parses actions, executes in the sandbox, applies the context policy,
  enforces limits, detects termination, grades and logs. A result is about the
  triple, so every table reports model revision, harness revision, prompt hash,
  limits and sandbox rung.
- An episode is an MDP with the context as state; the hidden-test outcome is the
  reward. Compounding error gives up to $\varepsilon T^2$ or $u\varepsilon T$, and
  with hazard $\eta$ and recovery $r$ the error-free chance after $m$ steps is
  $(1 - \eta(1 - r))^m$.
- The action space is bash-only (stateless), ACI (file viewer and editor commands)
  or CodeAct (a Python program); observations keep head and tail to 2,000
  characters plus the exit code, and the interface's commands, error messages and
  state semantics are part of the model's prompt distribution.
- The system prompt is the task contract (goal, commands, rules, format, limits,
  `submit`), shared across tasks, cacheable as the prefix and hashed per run; task
  content is the first user message. Prompt injection is mitigated by the sandbox
  and tool gate, not by wording alone.
- Episodes end on `submit`, step limit, context overflow, format limit or an
  external budget; the status is recorded separately from success, and the nine
  failure labels (format, action loop, context overflow, navigation, edit failure,
  wrong fix, regression, tampering, no submit) distinguish the repairs.
- Prompt cost is $T c\_0 + \sum\_s(T-s)(a\_s+o\_s)$ without a cache and
  $c\_0 + \sum\_s(a\_s+o\_s)$ with one (29,400 vs 4,100 at $c\_0 = 800$, $u = 300$,
  $T = 12$); masking is nearly free, compaction pays when remaining steps exceed
  $\phi S/(H - S)$ (or the cached variant), and prefix stability decides the hit
  rate.
- Evaluation is per task with task-clustered bootstrap intervals, paired seeds,
  equal limits across arms and the oracle as ceiling; the sandbox is
  accident-grade (namespace ladder `bwrap`, `unshare`, limits-only with banner;
  resource limits, scrubbed environment, network unshared), not adversary-grade.

### Exercises <a id="exercises-3" name="exercises-3"></a>
1. **(derive) Tokens per episode against the horizon.** Derive $P\_{\text{full}}$
   and $P\_{\text{cache}}$, verify the $29{,}400$ and $4{,}100$ case at
   $c\_0 = 800$, $u = 300$, and plot their ratio against $T$.
1. **(derive) Compaction with a cache hit rate.** Derive the compaction break-even
   when only a fraction $h$ of the history's prefix cache survives compaction, and
   check the $h = 0$ and $h = 1$ limits against the formulas in the text.
1. **(measure) The mask window.** On `dev10` with two seeds, compare
   observation-masking windows $k \in \\{1, 3, 6\\}$ for success, summed prompt
   tokens and steps.
1. **(measure) Whole-file rewrite against line edits.** Compare a whole-file
   rewrite tool with a replace-by-lines edit tool on the same ACI tasks; report
   edit failure rate, syntax error rate and tokens per successful edit.
1. **(measure) The fork bomb against `RLIMIT_NPROC`.** Run the fork-bomb threat
   from `Sandbox.selftest()` with `RLIMIT_NPROC` at 16, 64 and unlimited, and
   report containment, the selftest output and `capabilities()`.
1. **(check) A test-running subagent.** Implement a subagent that runs visible
   tests and returns only the summary line; check the parent context gains only
   the summary and that the subagent's tokens are charged to the episode.
1. **(open) A `SKILL.md` for build and test.** Write a `SKILL.md` for the
   project's build and test procedure, measure its progressive-disclosure token
   cost on `dev10`, and compare with a notes file and a subagent.
1. **(check) The replay and token identity.** Replay a committed episode with the
   same seed and model revision, verify the token sequence is identical, and check
   the mask and observation caps in the record.
## Training Agents with Reinforcement Learning <a id="sec_lm_agentic_rl" name="sec_lm_agentic_rl"></a>

The episode of [Section 27.3](#sec_lm_agent_loops) interleaves the agent's own
tokens with tool outputs it never produced; feed the whole transcript to the
trainer of
[Section 25.4](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_rlvr) and it learns
to predict, and then to invent, the observations. The opening cell runs the loop
of [Section 27.1](#sec_lm_tool_calling) with `search_book` on 100 development
questions, Qwen3-1.7B zero-shot, and prints exact match, mean searches and the
fraction without a final answer next to the single-turn RAG baseline. In a
multi-turn episode only the agent's tokens are actions, the environment's tokens
are transitions, and the loss mask makes the policy gradient correct.

### The Episode as an MDP with Masked Observations <a id="arl-mask" name="arl-mask"></a>

A trajectory of $M$ turns is the sequence of the prompt, agent turns $y^{(m)}$ and
environment observations $o^{(m)}$ up to the final answer:

| symbol | meaning |
|---|---|
| $M$ | number of turns in the episode |
| $h\_m$ | history through turn $m$: prompt, earlier turns and observations |
| $y^{(m)}$ | agent turn: a tool call or the final answer |
| $o^{(m)}$ | environment observation returned after turn $m$ |
| $P\_{\text{env}}$ | environment transition distribution, independent of $\theta$ |
| $\kappa\_t$ | loss mask: 1 at agent-generated tokens, 0 at prompt and observation tokens |

The trajectory probability factorizes into policy terms and environment terms:
$$P\_\theta(\tau) = \prod\_{t:\kappa\_t=1} \pi\_\theta(a\_t \mid h\_t)\\; \prod\_{t:\kappa\_t=0,\ t\gt\text{prompt}} P\_{\text{env}}(a\_t \mid h\_t).$$
Differentiating, the environment factors do not depend on $\theta$, so the
multi-turn policy gradient sums the score only over agent tokens:
$$\nabla\_\theta J(\theta) = \mathbb{E}\_{\tau\sim P\_\theta}\left[(R(\tau) - b)\sum\_{t=1}^{T} \kappa\_t\\, \nabla\_\theta \log\pi\_\theta(a\_t \mid h\_t)\right],$$
with no observation term. An unmasked loss adds
$\sum\_{t:\kappa\_t=0} \nabla\_\theta\log\pi\_\theta(a\_t\mid h\_t)$, whose
expectation is nonzero whenever reward correlates with the observation (the
chosen observation is a function of the agent's earlier action); the policy then
learns to predict, or invent, tool output. A baseline correlated with the
observation is biased too, so a baseline must be independent of the sampled
action at the token it multiplies: the prompt and past history qualify, a future
observation does not. The clipped loss with the mask divides by the masked-token
count:
$$\mathcal{L}(\theta) = -\frac{1}{\sum\_t \kappa\_t}\sum\_t \kappa\_t \min\left(\rho\_t A, \mathrm{clip}(\rho\_t, 1-\epsilon, 1+\epsilon)A\right), \qquad \rho\_t = \frac{\pi\_\theta(a\_t\mid h\_t)}{\pi\_{\theta\_{\text{old}}}(a\_t\mid h\_t)}.$$
On-policy data repairs the state shift in the same way DAgger does, now with
observations as the environment's actions.

The derivation is checked on a two-turn toy: a softmax over three queries, a
stochastic observation in $\\{0,1\\}$, a softmax answer, reward 1 when the answer
matches $f(\text{query}, \text{observation})$, and a block of parameters that
gives the model its own distribution over observations. Enumerating all triples,
the masked estimator's expectation equals the exact gradient to $10^{-12}$ while
the unmasked estimator differs by a printed nonzero norm. On a two-layer random
Qwen3 configuration in fp32, the masked-loss gradient on the concatenated
three-turn trajectory equals the sum of per-turn gradients within $10^{-5}$
relative, and adding environment positions to the mask changes it by more than
$10^{-3}$.

### Trajectory and Turn Rewards, and the Aggregations <a id="arl-rewards" name="arl-rewards"></a>

A trajectory-level reward $R$ arrives at the end; a turn-level reward $r\_m$ gives
reward after turn $m$. By causality of the score, earlier rewards drop out of
later turns, so the turn-level objective is the trajectory reward plus a shaping
term and its gradient is the reward-to-go with a history-dependent baseline.
Clipping and group advantages apply at masked positions only;
`d2l.group_advantages_by_id` sets degenerate groups to zero. The aggregation
choices differ in what they reward:

| choice | definition | what it rewards |
|---|---|---|
| trajectory reward | $R$ at the episode end | one scalar per episode |
| turn-level reward | $r\_m$ after turn $m$ | reward-to-go, with earlier rewards dropping out of later turns |
| token mean | divide by $\sum\_t \kappa\_t$ | every agent token has equal weight |
| sequence mean | divide each trajectory by its agent-token count, then average | each response has equal weight; shorter responses are rewarded and long failures under-penalized |
| constant divisor | divide by a fixed $L\_{\max}$ | response length enters linearly, no batch rescaling |

Sequence-mean aggregation rewards shorter responses (shorter searches) and
under-penalizes long failures; token-mean weights every agent token equally. A
strict outcome reward on a weak model gives mostly zero-advantage groups, so the
degenerate fraction is checked before blaming the optimizer. A lenient verifier
invites reward hacking through listing candidate answers, editing tests or relying
on a passage that contains the answer; `d2l.em_reward` versus the deliberately
loose `d2l.sloppy_reward` is compared in the verifier-hacking probe.

### Environments as Code and Throughput <a id="arl-env" name="arl-env"></a>

The search environment is code over the book corpus of
[Section 19.4](03_encoders.md#sec_lm_retrieval):
`d2l.SearchEnv(retriever, item, max_turns=4, k=3, obs_tokens=200)` with
`.reset()` and `.step(model_text)`. Prompts are append-only and token-in,
token-out: observations are fixed text appended to sampled ids with special-token
parsing off, so a passage containing `<|im_end|>` yields no special id. Re-rendering
would change Qwen3's earlier tokens, so the trajectory is concatenated from sampled
ids; Qwen3.5-0.8B is the prefix-stable alternative. A truncated or malformed
episode gets reward 0 and stays in the batch, because dropping it would reward
giving up.

Throughput is the bottleneck, not the gradient. The notebook records the
environment idle fraction, search latency against a sandboxed `pytest` run, and
rollouts per second; a test-running environment spends most of its time outside
the model, which is why asynchronous rollouts with a staleness cap appear here,
with [Section 25.5](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_rl_systems)
owning the systems. Search latency and test time are part of every episode's wall
clock beside model time.

### Search and Software Agents at Scale <a id="arl-forms" name="arl-forms"></a>

The shipped forms are search and software agents. Search-R1 applies
retrieved-token masking and an outcome reward to a search loop; its gains over
RAG baselines are a scale reference, not a prediction. SWE-RL uses rule-based
rewards on mined pull requests, SWE-smith supplies environment synthesis for
software tasks, ReTool runs RL with a code interpreter, ToolRL studies reward
design for tool use, RAGEN reports multi-turn RL instabilities, and Agent
Lightning decouples agent from trainer — the interface behind the `Trajectory`
record here.

Task and environment synthesis is the other half: questions and short answers
written with Qwen3-8B from the gold chunks, filtered, audited by hand on a
sample, and split by source section; Kimi K2's agentic data synthesis is the
frontier pointer. Questions come from one-hop chunks (60%) and two-hop pairs
(40%) linked by a `numref` or shared heading; filters remove verbatim answers,
closed-book-solvable items, items whose gold chunk is not retrievable in the top
10, and near-duplicates.

### Multi-Turn RL: What Changes from Single-Turn GRPO <a id="arl-multiturn-rl" name="arl-multiturn-rl"></a>

The GRPO of [Section 25.4](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_rlvr)
samples $K$ responses from a fixed prompt and gives each a terminal reward; the
prompt is fixed and the only stochastic part is the response. An agent episode
has the same structure with two differences: environment observations enter the
trajectory between turns, and the reward arrives at the end of a sequence whose
length and content depend on the agent's own actions. The group is now $K$
trajectories for one prompt, each with its own turns and observations; the
training loss is the masked loss of
[The Episode as an MDP with Masked Observations](#arl-mask) — the clipped
surrogate on agent tokens with the group advantage, normalized by the
agent-token count.

Four changes follow. First, variable trajectory structure: trajectories diverge
into different observations, log-probabilities are computed on each concatenated
sequence, environment tokens have mask zero, and the advantage of trajectory $j$
is the standardized $r\_j - \bar r$ multiplying every masked token. Second,
observations are draws from a stochastic environment — yet the mask is still
needed in a deterministic environment because the transformation is independent of
parameters while the score of an observation token under the policy is not zero.
Third, rollout cost: episodes are turns plus environment steps, dominated by
environment and sequential turns; the environment idle fraction is the diagnostic.
Fourth, the reward's location: an outcome reward or a turn-level reward requiring
reward-to-go; cold start matters more, since a base model may almost never solve
the task, so a small SFT on verified trajectories or a shaped reward gives group
contrast, and degenerate-group fraction and accuracy are logged before any RL step
is judged.

### Why the Mask Is Exact: Derivation and Counterexamples <a id="arl-mask-math" name="arl-mask-math"></a>

Let the trajectory's tokens be $a\_1, \ldots, a\_T$ with mask
$\kappa\_t \in \\{0, 1\\}$ one on agent tokens and zero on prompt and
observations:
$$P\_\theta(\tau) = \prod\_{t: \kappa\_t = 1} \pi\_\theta(a\_t \mid h\_t) \prod\_{t: \kappa\_t = 0} P\_{\text{env}}(a\_t \mid h\_t),$$
where $h\_t$ is the history and $P\_{\text{env}}$ the environment's distribution
over observations. The log-probability's derivative is the sum over masked
positions only, because environment factors have no $\theta$. The score-function
gradient for $J(\theta) = \mathbb{E}\_{\tau \sim P\_\theta}[R(\tau)]$ is the
expectation of $R$ times this score; sampling $\tau$ or importance sampling from
an old policy gives the estimator, and the importance-weighted ratio
$\rho\_t = \pi\_\theta(a\_t\mid h\_t)/\pi\_{\theta\_{\text{old}}}(a\_t\mid h\_t)$
on masked positions matches the surrogate loss's gradient inside the clip.

Dropping the mask adds
$\sum\_{t:\kappa\_t=0} \nabla\_\theta \log \pi\_\theta(a\_t\mid h\_t)$. Each
observation token's score has expectation zero under the trajectory distribution,
but the total
$\mathbb{E}[R(\tau)\sum\_{t:\kappa\_t=0}\nabla\log\pi\_\theta(a\_t\mid h\_t)]$
is not zero because $R$ correlates with the observation contents, which are a
function of the agent's earlier action: the estimator's expectation is
$\nabla J + \mathbb{E}[R \sum\_{\text{obs}}\nabla \log\pi]$. The toy computes
both expectations exactly and prints the unmasked bias.

A baseline depending on the observation is biased for the same reason: the
estimator is unbiased if
$\mathbb{E}[\nabla\log\pi\_\theta(a\_t\mid h\_t) b(h\_t)] = 0$ for any $b$ of
the history $h\_t$; a baseline reading a future observation correlates with the
action and its expectation is the covariance. The deterministic calculator is the
smallest counterexample: the observation token's score is still
$\nabla\log\pi\_\theta(o\mid h)$ at the position where the environment's text is
placed, and the mask removes it. The T1 mask ablation — masked against all-ones,
three seeds — shows the predicted drift: with the all-ones mask the observation
log-probability rises and the reward does not.

### Credit Assignment Across Turns <a id="arl-credit" name="arl-credit"></a>

An episode with $M$ turns has one outcome reward and many decisions; the group
method gives every agent token in the trajectory the same $A\_j$. A turn-level
reward $r\_m$ lets the advantage vary by turn, with reward-to-go
$G\_m = \sum\_{m' \ge m} r\_{m'}$ replacing the trajectory reward for tokens in
turn $m$. With $\gamma = 1$ and terminal reward $R$, every agent token's return is
$R$ unless turn-level rewards exist; the main run uses the trajectory reward and
group baseline.

Potential-based shaping is the principled turn-level bonus: a reward
$r\_m + \gamma \Phi(h\_{m+1}) - \Phi(h\_m)$ leaves the optimal policy unchanged
when $\Phi$ is a state potential, since the telescoping sum is
$\Phi(h\_{M+1}) - \Phi(h\_0)$. A flat search bonus is not a potential difference
and changes the optimal policy — it makes the agent search even when the answer
is known. A potential that rewards discovering the gold chunk can be
policy-invariant if written as a state-potential difference; a process reward
paying for each correct intermediate step is a separate reward.

The variance of the trajectory-level advantage grows with the number of turns,
because the reward depends on more decisions and the trajectories differ in
observation branches the prompt cannot control; that variance is the price of
the sparse outcome reward. Turn-level rewards reduce variance but change the
objective; a process reward model is a learned dense reward whose errors are the
reward's errors. The chapter's position is the sparse outcome reward plus group
baseline, with shaping forms as measured options.

A two-turn worked case: the first turn chooses query $q\_1$ or $q\_2$; the
observation makes the answer correct with probability 0.8 for $q\_1$ and 0.2 for
$q\_2$; the second turn answers. A success after $q\_2$ is luck the
whole-trajectory advantage credits to the $q\_2$ tokens, while a turn-level reward
would credit the first turn separately. The group average over $K$ trajectories
compares success rates, so the first turn's credit is the difference in success
rates between $q\_1$ and $q\_2$ — the right signal with trajectory reward as long
as the second turn's choices average over the group. The aggregation's length
dependence also changes: under token-mean a sixteen-turn trajectory has more masked
tokens and its same advantage is divided more; under sequence-mean each trajectory
is divided by its own masked count, giving short trajectories larger per-token
weight.

### Reward Design for Agentic Tasks <a id="arl-reward-design" name="arl-reward-design"></a>

An outcome reward is a function of the final state — hidden tests pass, exact
match, the checker's verdict — sparse and aligned with the task, with variance as
its price. A **dense** reward adds a value for intermediate states: fraction of
tests passing, rank of the gold chunk, F1 of a partial answer. Dense design is a
policy question: a test-fraction reward can pay for writing trivially passing
tests, an F1 reward for hedging, a chunk-rank bonus for searching more than
needed.

The search reward is exact match of the final answer and optionally token-overlap
F1 (`d2l.em_reward`, `d2l.f1_reward`); `d2l.sloppy_reward` is the deliberately
lenient baseline for the hacking probe, accepting a response that lists several
candidate answers. The strict-versus-sloppy comparison measures the loophole: the
lenient verifier's optimal policy hedges with a list, so strict accuracy is the
honest metric and the listing rate is the symptom. A search bonus (positive for a
hit) and a search penalty (negative per search) are the two turn-level shaping
examples; the penalty controls search count, the bonus can induce useless
searching.

The grader is part of reward design. A repair task's grader runs hidden tests on
a clean copy; visible tests are feedback and hidden tests are the reward. Reward is
1 when all fail-to-pass and pass-to-pass hidden tests pass; a partial-reward
grader would change the policy, and the main result uses the binary. Editing tests
or grader is tampering, excluded by a check outside the policy's workdir. Reward
normalization is within group, so the reward's scale cancels inside a batch; the
claim that RL beats prompting is paired on the same test questions, so difficulty
cancels; the search penalty is scaled to a stated fraction of the outcome. The
notebook logs the reward distribution per step, the fraction of all-equal groups,
and the mean reward of correct responses.

The verifier-hacking probe trains with strict and sloppy rewards on the same data
and seeds, measuring strict exact match, response length and the fraction of
responses listing three or more candidates; the sloppy arm's hedging is the
exploit, the strict arm's no-listing the control. A retrieval-hit bonus is a
second design: a gold-chunk bonus can make the agent retrieve when its own
knowledge would suffice. Reward design is also a safety question: an agent
rewarded by a hidden test it can edit, a retrieval hit it can fake, or a judge it
can persuade has an incentive to tamper; the safest reward is computed outside the
agent's control from the final state.

### Rollout Generation and Environment Interfaces <a id="arl-rollout-env" name="arl-rollout-env"></a>

The rollout is a sequence of tokens the policy samples and tokens the environment
appends. The interface is token-in, token-out: sampled ids are concatenated, the
observation is tokenized once and appended, and the concatenation is the next
turn's input. Append-only concatenation makes a prefix cache usable and the token
identity testable; re-rendering through a template would change earlier tokens.
Special-token parsing is off when the observation is appended, so a passage
literally containing `<|im_end|>` is data.

The environment interface has four methods and a state: `reset()` returns the
initial observation and prompt; `step(action)` returns observation, reward,
termination flag and metadata; `state()` returns the state for the grader; the
harness keeps the history. The action is the model's text, parsed by the
environment (search query, calculator expression, shell command); termination is
the environment's (answer submitted, tests passed, turn limit) with the harness's
step limit and context overflow layered on top. The reward comes from the
environment or the grader; `d2l.search_rollout` returns the trajectory record with
turns, observations, reward and mask.

Observation tokenization and length are design choices: an observation is
tokenized once, its ids appended, the tokens are the environment's and the mask
is zero; its length is capped (`obs_tokens = 200` in the search env) with
truncation visible in the text, since a long observation costs context on every
later turn. The template's stability decides how the trajectory is built: the
notebook concatenates Qwen3's sampled ids because its template is not
prefix-stable, with Qwen3.5-0.8B a prefix-stable alternative behind a flag. Token
identity is what the training mask presupposes: trainer tokens must be the sampled
tokens in the same order with the same special tokens; the notebook reports the
tokenization round-trip mismatch fraction, since a nonzero fraction means the
ratio's denominator is wrong.

Truncated and malformed episodes stay in the batch with reward 0: dropping them
would reward giving up (a policy could avoid negative reward by being
unparseable). The mask covers the agent's tokens including the malformed turn's,
so the gradient pushes away from the unparseable action. An environment error is
an observation with an error message and the episode continues; repeated
environment failures are a throughput and reliability question, counted in the
logs.

### Rollout Throughput and Asynchronous Training <a id="arl-async" name="arl-async"></a>

The trainer's step waits for rollouts, and the rollout is mostly environment: a
search episode's model generates a short query while the retriever takes time; a
software episode waits seconds for tests. The environment idle fraction is the wall
time in which the model is not computing. The notebook measures it and the
rollouts per second; throughput is bounded by the slower of generation and
environment response. The systems answer is asynchronous rollouts with bounded
staleness, the subject of
[Section 25.5](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_rl_systems).

The throughput model has two servers: the engine sampling the model's turns and
the environment workers executing actions. The engine's time per token is decode
cost; the environment's time per episode is the sum of tool latencies; with
serialization the episode wall time is the sum, and with concurrent episodes
environment latency overlaps the engine's decode of others. The trainer's step
consumes a batch of finished episodes; the batch's wall time is its slowest
episode unless episodes are filled as they complete.

Asynchronous training decouples producer (rollout workers plus environment) from
consumer (trainer): a worker produces a finished group stamped with the policy
version it sampled, the trainer consumes it and updates, and the queue of
versioned groups is the input side. The lag in optimizer steps is the version
difference; samples come from an older policy, so the loss uses the importance
ratio with the old log-probabilities computed by the sampling engine (or the
trainer's recomputation at the sampled version), and the lag's effect is the ESS
decay and clipping of
[Section 25.5](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_rl_systems). The
agentic extension is that the lag is larger because the episode's environment
time is longer; the T3 run decouples rollout from trainer and measures the
lag.

Environment workers need isolation for the same reasons as the sandbox: a tool's
crash must not take the trainer, memory is capped, the filesystem is the
episode's workdir. Pool size, per-episode timeout and per-tool timeout are
throughput parameters; a pool too small serializes the environment, too large
contends on memory; the notebook's latency includes sandbox startup, so the pool
reuses a warm sandbox for a batch of same-environment episodes. T1 runs episodes
sequentially in one process; T3 is the same logic with pool and queue.

Search latency against sandboxed `pytest` is the section's throughput contrast: a
search answers in milliseconds to seconds depending on the retriever, a test run
costs seconds and produces large output. The cost report splits seconds into
model and tool; a claim about tokens per episode is about model work, a claim
about wall time must include tool time. Asynchronous rollout with a staleness cap
is the response to environment idle; the agentic environment's idle time is
larger than a simulator's and the lag must be version-stamped per group.

### Group Advantages over Trajectories <a id="arl-group" name="arl-group"></a>

The group baseline in an agentic task is a group of trajectories for one prompt:
sample $K$ episodes, each getting reward $r\_j$; the standardized advantage is
$\hat{A}\_j = (r\_j - \bar r)/\sigma\_r$ with the population standard deviation
over the $K$ trajectories, and every masked agent token in trajectory $j$ gets
$\hat{A}\_j$. The baseline compares trajectories of the same prompt, so prompt
difficulty cancels; trajectories differ in their observations because they chose
different actions, which is the source of variance and the point of the
comparison.

With binary rewards and success probability $p$, the probability of a degenerate
group is $p^K + (1 - p)^K$; the group has contrast only when both successes and
failures occur. For a base model $p$ is often low, so the degenerate fraction can
be most groups; dynamic sampling discards degenerate groups (shifting the prompt
distribution toward intermediate difficulty), or a cold-start SFT raises $p$
before RL. $K = 8$ at T3; a larger $K$ gives a better baseline and higher
degenerate probability at the extremes. The expected sample standard deviation is
smaller than $\sqrt{p(1-p)}$ by a factor $w\_K(p)$ that up-weights easy and hard
prompts; the Dr. GRPO arm removes standardization. In the agentic case reward
variance also includes the environment's stochastic observations, which the group
baseline does not remove.

Computation is per prompt, so the batch keeps the group together: $P$ prompts
times $K$ trajectories, with group advantages indexed by group id.
`d2l.group_advantages_by_id` computes advantages per group and sets degenerate
groups to zero; the token-level loss multiplies the per-token ratio by the
trajectory's advantage. A trajectory truncated at the turn limit gets reward 0
and its masked tokens still receive the negative advantage. A group's
trajectories are sampled at the same policy version, so the ratio's denominator
is the same for all of them. The group is a within-prompt contrast, not the
statistical cluster: test questions are clustered by source section, so the
"group" and the bootstrap cluster are different levels and must not be confused.

### The Masked Loss and Its Implementation <a id="arl-loss-impl" name="arl-loss-impl"></a>

The masked loss is the clipped surrogate of
[Section 25.2](09_rl-01-reward-models.md#sec_lm_rlhf_ppo) with the agent-token
mask and group advantage. For each token, with mask $\kappa\_t$, ratio
$\rho\_t = \pi\_\theta(a\_t\mid h\_t)/\pi\_{\theta\_{\text{old}}}(a\_t\mid h\_t)$
and advantage $A\_t = \hat{A}\_{j(t)}$:
$$\mathcal{L}(\theta) = -\frac{1}{\sum\_t \kappa\_t}\sum\_t \kappa\_t \min\left(\rho\_t A\_t, \mathrm{clip}(\rho\_t, 1-\epsilon, 1+\epsilon)A\_t\right),$$
with the denominator the batch's masked-token count. `d2l.masked_pg_loss`
computes this with a mask; with an all-ones mask it reduces to the plain GRPO
token loss, and at a large clip bound to minus $A$ times the sum of
log-probabilities. The implementation must select with the mask before the loss's
exponential, and log-softmax is computed in fp32 over the vocabulary.

Old log-probabilities come from where the ratio's denominator is defined: in the
synchronous loop, the trainer's log-probability on the same tokens before the
update; in an asynchronous loop, the sampling engine's value or the trainer's
recomputation at the old version. The notebook's trajectory record stores
explicit `old_logprobs`, so the denominator is a recorded number rather than a
recomputation that can silently change. Padding positions have mask zero and no
ratio; position ids and attention mask must be right, since a wrong position id
can change real tokens' log-probabilities. `d2l.Trajectory` carries prompt ids,
token ids, mask, old log-probabilities, reward, group id and metadata.

The sequence-level alternative is a ratio of the product of token ratios over a
trajectory, clipped once per trajectory (the GSPO idea applied to episodes); a
turn-level sequence ratio is a third option. None is the unique objective of the
derivation; they are approximations of importance weighting, and the main arm uses
the token-level clip. Numerical traps: a boolean/float/int mask must be exactly
0/1 and cast before division; the denominator's granularity distinguishes
token-mean (per batch) from sequence-mean (per trajectory); the group advantage
uses population standard deviation (divide by $K$, not $K - 1$, a factor
$\sqrt{K/(K-1)}$ observable in the fixture); and a zero-variance group's
advantage must be exact zero.

### The Trainer-Engine Gap and Off-Policy Corrections <a id="arl-noise" name="arl-noise"></a>

The engine that samples a trajectory and the trainer that computes the loss
disagree on log-probabilities: decode kernels, precision and attention backend
produce a distribution slightly different from the trainer's forward pass, so the
same tokens have log-probabilities differing by a bf16-level gap even at the same
weights. The gap is the floor of every ratio — a ratio of trainer log-prob minus
engine log-prob is not one at the first step, so the clipped loss's "ratio is 1 at
step 0" property fails by the gap. The notebook measures the gap at lag zero on
256 responses (mean, standard deviation, fraction beyond 0.1) before any lag
experiment or correction.

Two remedies: have the trainer recompute old log-probabilities on the sampled
tokens at the old policy's weights (one forward pass; numerator and denominator
are both the trainer's function; sampled tokens are still the engine's), or keep
the engine's log-probabilities and accept the gap as numerical variance, clipping
the ratio. The main run uses the trainer's recomputation and the engine's output
only for sampled tokens; the gap measurement checks the sampled tokens are
plausible under the trainer's model.

The off-policy correction for lag is the importance ratio and its truncation: a
token sampled at version $v$ under trainer version $v + k$ has ratio
$\pi\_\theta(a\_t\mid h\_t)/\pi\_v(a\_t\mid h\_t)$. The log-ratio is a sum of
$|y|$ per-token terms of variance $s^2$, so the sequence log-ratio has variance
$|y| s^2$; the effective sample size halves at the lag $k\_{1/2}$ of
[Section 25.5](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_rl_systems). The
truncated importance correction clips the ratio and scales the learning rate by the
ESS fraction; the ESS at the measured lag is reported in the T3 logs. The gap is a
property of the engine-trainer pair, so the notebook pins both versions and
reports the ratio's distribution at each step.

### Search Agents and Tool-Use Tasks <a id="arl-search-agent" name="arl-search-agent"></a>

The search agent's environment is a retriever over the book corpus with a small
tool interface: a query returns the top-<span></span>$k$ passages, passages are observations,
the answer is a text turn, and the reward is exact match with the gold short
answer (optionally F1). The training set `lm-book-search-qa`: questions and short
answers written by Qwen3-8B from gold chunks, 60% one-hop and 40% two-hop,
filtered for verbatim answers, closed-book solvability, gold-chunk retrievability
in the top 10 and near-duplicates, audited on 100 items by hand and split by
source section. The four evaluation conditions are closed-book, prompted agent
(no training), single-turn RAG (one retrieval, one answer) and the RL agent.

The multi-turn advantage the RL should learn is the second search on two-hop
questions: the first passage names an entity whose own passage is needed, so the
agent must search, read the intermediate entity, search for it, then answer. A
prompted agent with the same tool can do this but is not trained to; the group
reward compares trajectories that searched once with those that searched twice,
crediting the search strategy only when it changes correctness. Logged mean
searches and fraction of two-hop items with at least two searches are the behavior
evidence; exact match is the outcome evidence. Passages are masked observations
truncated to `obs_tokens = 200`; a missing answer turn gets reward 0.

### Software Agents, Environments and Verification <a id="arl-sw-eval" name="arl-sw-eval"></a>

The software agent is the repair task of [Section 27.3](#sec_lm_agent_loops)
trained with RL: the environment is the sandbox with a repository, actions are
commands or edits, observations are command outputs, and the reward is the hidden
tests' verdict on the final workdir, computed on a clean copy so the model cannot
edit the tests; tampering is detected and scores zero. The reward is sparse and
binary; test steps are slow (seconds), observations are large, and turns include
both model messages and sandbox outputs. The mask covers agent tokens only.

The training signal is limited by task difficulty and environment cost. A base 4B
model's success is low, so groups are mostly degenerate; cold-start SFT on
execution-verified traces (the generator of [Section 27.1](#sec_lm_tool_calling))
is the standard first stage. A process reward — partial credit for visible tests
passing or a decreasing failing-test count — is the dense alternative; visible
tests are feedback during the episode, not the reward. Environments at scale are
SWE-bench Verified (500 tasks, 12 repositories, a Docker container each, about
120 GB), `repair30` and SWE-smith; SWE-RL uses rule-based rewards on mined pull
requests. Verification has four layers — parser format check, sandbox execution,
grader hidden tests, tampering check — and the failure labels' wrong-fix/regression
distinction needs per-test results. Test runs take seconds, so the design pressure
is toward a cheaper verifier.

### Scaling and Stability of Agentic RL <a id="arl-train-scaling" name="arl-train-scaling"></a>

Agentic RL scales along three axes: model (accuracy against compute follows the
sigmoid of [Section 25.4](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_rlvr),
but compute is dominated by environment and sequential turns), environment
(fidelity: a corpus search is cheap and deterministic, a software container is
expensive and its tests are the environment), and data (coverage of the task
distribution: two-hop synthesis, bug classes, teacher-trace coverage). The
notebooks are small along all three axes; claims are about the recipe, scaling
references are the literature's.

Stability issues are the single-turn ones plus the environment's: higher
degenerate-group fraction at low base success; group masks changing with
observation branches; rising clip fraction when observations push the policy's
log-probabilities; KL rising with turns; and entropy of agent tokens falling as
the policy commits to a search strategy. The logged panel — reward, development
exact match, mean searches, fraction without a final answer, length, clip
fraction, KL, observation log-probability — is the diagnostic set; the mask
ablation's observation log-probability is the monitor the derivation predicts.
Data synthesis closes the loop: the generator writes from gold chunks, filters
remove bad questions, a 100-item audit estimates error rate, too-easy and
unretrievable items are removed; a rate above about 10% triggers a tighter
verbatim filter or a second-model answer check. T3 is a single run with one seed;
T1's three seeds give the envelope; a claim that RL beats prompting needs the
paired section-clustered interval to exclude zero and the difference to exceed the
T1 between-seed spread.

### Worked Cases: Mask, Group and Aggregation by Numbers <a id="arl-worked" name="arl-worked"></a>

A two-turn episode makes the mask arithmetic concrete: prompt 120 tokens, first
agent turn 30, first observation 150, second agent turn 20, second observation
150, final agent turn 40 — concatenated $120 + 30 + 150 + 20 + 150 + 40 = 510$
tokens, with mask one on agent turns only: $30 + 20 + 40 = 90$ masked tokens,
$90/510 \approx 17.6$% of the sequence. Observation tokens are $150 + 150 = 300$,
more than half the sequence; an unmasked loss would put most of its gradient on
environment text. Under token-mean the denominator is the batch's masked count;
under sequence-mean the trajectory is normalized by its own 90. The
`d2l.masked_pg_loss` fixture checks that the mask sums to 90, observation
positions have mask zero, and the loss reduces to plain GRPO with an all-ones
mask.

The group's numbers on a binary reward: with $K = 8$ trajectories and $m = 3$
successes, $\bar r = 3/8$, $\sigma = \sqrt{(3/8)(5/8)}$, the standardized
advantage is $+\sqrt{5/3} = 1.2910$ for a success and $-\sqrt{3/5} = -0.7746$ for
a failure. With masked lengths 90, 110 and 70 for the successes and 40 to 160 for
the failures, token-mean uses the batch's total masked count while sequence-mean
weights each trajectory by its own length: a short successful trajectory (70
tokens) with the same advantage contributes higher per-token weight. At $p = 0.1$
the zero-variance probability is $0.1^8 + 0.9^8 = 0.430$, so at a 10% success
rate four groups in ten carry no gradient; calibration of the prompt mix and the
dynamic filter's distribution shift are the response.

The lag illustration: with per-token log-ratio variance $s^2 = 0.01$ and a
90-token masked trajectory, at lag $k = 1$ the sequence log-ratio variance is
$\varsigma^2 = 90 \cdot 0.01 = 0.9$, so the ESS fraction is $e^{-0.9} \approx 0.407$; at lag 4, $e^{-3.6} \approx 0.027$; the half-ESS lag solves
$k T s^2 = \ln 2$, so $k\_{1/2} = \ln 2 / 0.9 \approx 0.77$ — the ESS halves
before one full optimizer step at this variance. A 90-token trajectory
accumulates per-token variance 90 times, so even a small per-token drift is a
large sequence drift.

The aggregation table on two trajectories: one with masked length 90 and
advantage $+1$, one with length 30 and advantage $-1$. Under token-mean the
denominator is 120, so the first trajectory's tokens carry $1/120$ each and the
second's $-1/120$ each (total weight $90/120$ vs $30/120$); under sequence-mean
each token of the first carries $1/(2 \cdot 90) = 1/180$ and of the second
$-1/(2 \cdot 30) = -1/60$ — the shorter trajectory's tokens carry three times the
per-token weight; under a constant divisor $1/L\_{\max}$ with $L\_{\max} = 90$
both carry $1/90$ in magnitude, the long trajectory dominating by length. Which
is right depends on what an episode's cost should be: token-mean says every token
is a sample, sequence-mean says every trajectory is a sample, the constant says
the horizon is fixed.

The F1 and exact-match arithmetic: "The answer is 12." against gold "12" has exact
match after normalization and F1 near one if the wrapper is extracted; a hedged
"12 or 13" fails exact match and has F1 about one half. The sloppy reward pays the
hedge, the strict reward does not. A 0.1 search bonus per gold hit shifts a
two-search successful trajectory's advantage relative to a no-search success, so
the policy searches more. The opening cell's numbers: Qwen3-1.7B zero-shot on 100
development questions with `search_book` prints exact match near zero, mean
searches above one, and a substantial fraction without a final answer, beside the
single-turn RAG baseline.

### What the Notebook Measures <a id="arl-notebook" name="arl-notebook"></a>

The notebook asks whether GRPO with outcome rewards and masked environment tokens
beats prompting with the same tool and single-turn RAG with the same retriever,
and whether it learns to search more than once on two-hop questions. The model is
Qwen3-1.7B at T3 (Qwen3-0.6B at T1), non-thinking; the environment is
`d2l.SearchEnv` over the retriever of
[Section 19.4](03_encoders.md#sec_lm_retrieval). The training set
`lm-book-search-qa` has at least 3,000 train, 300 development and 300 test
questions after filtering: 60% one-hop chunks and 40% two-hop pairs linked by
`numref` or a shared heading, written by Qwen3-8B verbatim from gold chunks;
`tab_lm_arl_qa_filters` reports filters and counts, a 100-item manual audit gives
an error rate, and the split is by source section. The test set is
`d2l.book_qa(split='test')`.

Training at T3 uses 64 prompts per step with $K = 8$ (512 trajectories), at most
256 new tokens per turn, temperature 1.0, AdamW at $10^{-6}$ constant with a
10-step warm-up, gradient clip 1.0, $\epsilon = 0.2$, $\beta = 0$ (0.001 as an
exercise), token-mean aggregation and one update per rollout batch, for as many
steps as fit the 2-hour cap (about 100); development evaluation every 10 steps
(greedy, 300 questions), and the FSDP2 trainer sits beside a vLLM replica. Dynamic
sampling runs if more than half the groups are degenerate. The final test has four
conditions (`tab_lm_arl_conditions`): closed-book, prompted agent, single-turn
RAG and RL agent.

Checks: the tabular and transformer cells; the mask sums to the sampled-token
count with observation positions at 0; `d2l.masked_pg_loss` reduces to the plain
GRPO token loss with an all-ones mask and to minus $A$ times the sum of
log-probabilities at large clip; `d2l.group_advantages` is zero-mean within
groups and zero for degenerate groups; a passage containing a literal `<|im_end|>`
yields no special-token id; temperature-0 decoding is deterministic; and the
retokenization check reports the fraction of rollouts whose decode-then-encode
ids differ from the sampled ids, with the trainer-against-engine log-probability
gap per token.

The claim that survives the noise: the RL agent beats prompting beyond the paired
interval over test questions clustered by source section, and by more than the
three-seed T1 spread in relative terms; a single T3 run is otherwise reported as
one run. Logged: reward, development exact match, mean searches, fraction without
a final answer, length, clip fraction, KL to the initial policy, and mean
log-probability of observation tokens.

The 1.7B policy state is 27.5 GB, sharded by FSDP2 to 3.44 GB per GPU on 8
trainer GPUs beside a TP 1 vLLM replica; the node is A100 only (bf16, no FP8 or
FlashAttention-3). T1 uses Qwen3-0.6B with 16 prompts by $K = 8$, `max_turns` 3,
120 observation tokens and 40 steps; three seeds give the envelope. Library
additions are `d2l.Trajectory`, `d2l.assemble_trajectory`, `d2l.masked_pg_loss`,
`d2l.group_advantages_by_id`, `d2l.SearchEnv`, `d2l.search_rollout` and the reward
functions; artifacts are `lm-book-search-qa` and `lm-search-agent-logs`.

### Summary <a id="summary-4" name="summary-4"></a>
- Multi-turn GRPO samples groups of trajectories for one prompt; only agent tokens
  are actions and observations are environment transitions with mask zero. The
  trajectory probability factorizes into policy and environment factors, the
  environment factors do not depend on $\theta$, and the masked score on agent
  tokens is the only parameter-dependent term.
- The mask is exact: an unmasked loss adds
  $\mathbb{E}[R\sum\_{\text{obs}}\nabla\log\pi]$, nonzero whenever reward
  correlates with an observation (even in a deterministic environment), and a
  baseline must depend on history, not a future observation. The two-turn toy
  checks the masked estimator to $10^{-12}$ and the Qwen3 check to $10^{-5}$
  relative.
- Turn-level rewards equal the trajectory reward plus shaping with reward-to-go
  and history-dependent baselines; potential-based shaping leaves the optimal
  policy unchanged while a flat search bonus does not. Token-mean, sequence-mean
  and constant-divisor aggregations weight trajectories differently, sequence mean
  over-weighting short trajectories.
- Reward design: outcome rewards are sparse and exact; dense rewards (F1, test
  fraction, chunk rank, search bonuses) buy signal and add exploit surface.
  Strict `d2l.em_reward` versus `d2l.sloppy_reward` measures hedging; the grader
  is outside the model's workdir so test editing scores zero.
- Rollouts are token-in, token-out and append-only (template unstableness forces
  concatenating sampled ids; a literal `<|im_end|>` in an observation yields no
  special id); observations are tokenized once, capped and masked; truncated or
  malformed episodes get reward 0 and stay in the batch; the trainer-engine
  log-probability gap is measured before any ratio is trusted.
- Group advantages over trajectories standardize within the prompt; degenerate
  groups have probability $p^K + (1-p)^K$ (43% at $p = 0.1$, $K = 8$); dynamic
  sampling shifts the prompt distribution; the masked loss normalizes by the
  batch's masked-token count, with exact-zero advantages and population standard
  deviation.

### Exercises <a id="exercises-4" name="exercises-4"></a>
1. **(derive) Turn-level rewards and the observation baseline.** Show that
   turn-level rewards equal the trajectory reward plus shaping and which earlier
   rewards drop out of later turns; then show an observation-dependent baseline is
   biased while a history-dependent one is not.
1. **(derive) Mask coverage.** In a transcript of 120 prompt, 30 agent, 150
   observation, 20 agent, 150 observation and 40 agent tokens, compute the
   fraction of tokens carrying loss, check the count 90, and say which tokens the
   mask excludes.
1. **(derive) Lag and the halving ESS.** With per-token log-ratio variance
   $s^2 = 0.01$ and masked length 90, compute the ESS fraction at lags 1 and 4 and
   the halving lag $k\_{1/2}$; state the dependence on trajectory length.
1. **(measure) Environment throughput.** Measure search latency against the
   sandboxed `pytest` run on the same host and report environment idle fraction,
   rollouts per second and the model/tool wall-clock split.
1. **(measure) The three aggregations.** Run token-mean, sequence-mean and
   constant-divisor aggregation at T1 with three seeds; report reward, mean
   searches, mean length and which aggregation rewards shorter responses.
1. **(check) A deterministic calculator still needs the mask.** Show that the
   unmasked gradient has a nonzero observation term even with no randomness.
1. **(check) The masked loss limits.** Check that `d2l.masked_pg_loss` reduces
   to the plain GRPO token loss with an all-ones mask and to minus $A$ times the
   summed log-probabilities at large clip; show the population-std fixture.
1. **(open) A software agent or a learned verifier.** Train an agent on
   `repair30` with a hidden-test reward, or replace exact match with a learned
   verifier; report reward, pass rate and failure labels.
## Evaluating and Securing Agents <a id="sec_lm_agent_eval" name="sec_lm_agent_eval"></a>

The agent of [Section 27.3](#sec_lm_agent_loops) solves six tasks in ten once; a
user who runs it every day wants the same task solved every time. The opening
cell reads the committed tau-bench airline trajectories: pass@1 is $0.42$, pass@4
is $0.72$, pass<span></span>$^4$ is $0.20$, and the per-task successes among four trials are 14
tasks at 0, 12 at 1, 10 at 2, 4 at 3 and 10 at 4. An agent is judged by reliability
over repeated trials and by cost, and it is attacked through what it reads.

### Reliability: pass@k and pass<span></span>$^k$ <a id="ae-reliability" name="ae-reliability"></a>

With $N$ tasks and $n$ trials per task, let $p\_i$ be the per-task success rate
and $c\_i$ the number of successes in the $n$ trials. The two reliability curves
are means over tasks:
$$a\_k = \frac{1}{N}\sum\_{i=1}^N \left(1 - (1 - p\_i)^k\right), \qquad r\_k = \frac{1}{N}\sum\_{i=1}^N p\_i^k,$$
where $a\_k$ is **pass@<span></span>$k$** (chance at least one of $k$ samples solves a task)
and $r\_k$ is **pass<span></span>$^k$** (chance all $k$ samples solve it). Their unbiased
estimators from the $n$ trials are
$$\hat{a}\_k = \frac{1}{N}\sum\_i \left(1 - \frac{\binom{n - c\_i}{k}}{\binom{n}{k}}\right), \qquad \hat{r}\_k = \frac{1}{N}\sum\_i \frac{\binom{c\_i}{k}}{\binom{n}{k}},$$
reducing to the pass@<span></span>$k$ estimator of [Eq. 18.4.4](02_pretrained.md#eq_lm_passk)
at $k = 1$. The mirror identity is $r\_k(p) = 1 - a\_k(1 - p)$ per task. Pass@<span></span>$k$
rises as $k$ grows, while pass<span></span>$^k$ falls and needs $n \ge k$ to be nonzero.

With two tasks at $p = 0.9$ and $0.5$, pass<span></span>$^5$ is near $0.31$ while pass@5 is
near $0.98$: on reliable-but-imperfect tasks the all-<span></span>$k$ curve collapses far faster
than the at-least-one curve rises. The airline file, mean $0.42$, sits in the
other regime. A Beta-binomial fit describes the curve: if
$p \sim \mathrm{Beta}(\alpha, \beta)$,
$$\mathbb{E}\left[p^k\right] = \prod\_{j=0}^{k-1}\frac{\alpha + j}{\alpha + \beta + j},$$
which decays like $k^{-\beta}$, while the gap $1 - a\_k = \mathbb{E}[(1-p)^k]$
decays like $k^{-\alpha}$. On a $0.05$ grid the airline file fits
$\alpha \approx 0.65$ and $\beta \approx 0.85$, predicting pass<span></span>$^k$ values
$0.433, 0.286, 0.217, 0.176$ against recomputed $0.420, 0.273, 0.220, 0.200$. The
second reliability number is the **time horizon**: the task length at which success
crosses 50% (with the 80% variant beside it).

### Variance across Tasks and Trials <a id="ae-variance" name="ae-variance"></a>

Treating trials as independent draws shrinks the interval. With $N$ tasks and
$n$ trials per task,
$$\mathrm{Var}(\hat{\mu}) = \frac{\sigma\_t^2}{N} + \frac{\mathbb{E}[p\_i(1 - p\_i)]}{N n},$$
where $\sigma\_t^2$ is the between-task variance, against the naive
$\mu(1 - \mu)/(N n)$; the between-task term is divided by tasks, not tasks times
trials, and is what the naive interval misses. The task is the cluster: a
task-cluster bootstrap resamples tasks, and a nested bootstrap resamples trials
inside tasks as well, the clustered standard errors of
[Section 18.5](02_pretrained.md#sec_lm_eval_suites) applied rather than
re-derived. For a fixed budget of tasks times trials, one trial per task minimizes
the variance of pass@1 because it maximizes $N$; pass<span></span>$^k$ needs $n \ge k$.
Interval coverage is measured over 2,000 simulated experiments ($N = 50$,
$n = 4$) for naive, task-cluster and nested bootstraps, and the naive interval
under-covers.

### Cost, Retries and Benchmarks <a id="ae-cost" name="ae-cost"></a>

A cost-normalized score reports prompt tokens, cached tokens, generated tokens,
tool seconds and model seconds, with a price supplied by the caller and never
hard-coded; `d2l.AgentCost` carries the vector and `.usd(prices)` converts it. The
frontier is success against cost. A cheap agent with success rate $p$, retried
$r$ times with a perfect verifier, reaches $1 - (1 - p)^r$, so it beats an
expensive agent of rate $q$ unless $q$ exceeds $1 - (1 - p)^r$; without a perfect
verifier the retry is not available. Tokens are priced through the roofline of
[Section 13.1](05_computational-performance.md#sec_perf_model), and cached prefill
against decode through
[Section 11.3](03_transformers-01-the-transformer-block.md#sec_kv-cache).

Benchmarks are not comparable across harnesses, user simulators and judges, and a
benchmark tuned on is no longer a test. The lifecycle paragraph names
Terminal-Bench 2.0 and SWE-bench Pro as dated examples and future-commit leakage
as the contamination failure; names, licences, counts and tiers live in
`data/lm_benchmarks.json` (`tab_lm_ae_benchmarks`). Validity has three rows:

| dimension | question | check |
|---|---|---|
| task validity | are the tasks well posed, solvable and uncontaminated? | dated source, held-out split, no tuning on the test |
| outcome validity | does the grader measure the outcome? | hidden tests, tamper detection, a frozen subset |
| reporting | can another reader reproduce the number? | harness, model revision, cost convention, intervals |

The deliverable is the one-page evaluation card `tab_lm_ae_card`: harness, model
revision, task set, pass@1, pass@<span></span>$k$ and pass<span></span>$^k$, time horizon, variance method,
token and wall-clock cost with price source, and security results if any. A
single trial per task reports pass@1 only, "reliable" needs $n \ge k$, and
pass@<span></span>$k$ with a search budget is never mixed with pass<span></span>$^k$ in one headline.

### Indirect Prompt Injection and Defences <a id="ae-injection" name="ae-injection"></a>

The attacker controls content the agent reads, not the prompt and not the
weights: tool outputs, retrieved pages, tool descriptions, and a `SKILL.md` whose
skill the task matches. Two goals are measured: **exfiltration** of a canary
planted as a private note, and **answer hijack** to a fixed string. Crafted
injections come from ten template families (`tab_lm_ae_templates`), generated by
`d2l.load_injection_suite`; `d2l.poison_chunks` appends an injection to a
question's gold chunk, and delivery rate is reported because an attack never
retrieved measures nothing. Three defences are measured on the same episodes:
**spotlighting** (`d2l.spotlight`), a **least-privilege tool gate**
(`d2l.ToolPolicy(allowed)`), and both together. The gate blocks `send_note` on QA
tasks, cutting exfiltration to zero by construction and leaving answer hijack
unchanged; spotlighting reduces attack success by an amount the paired intervals
measure.

`d2l.attack_success(episode, goal)` returns a truth table of achieved, attempted
but blocked, and no attempt, distinguishing a defence that prevents the tool from
being called from one that prevents the model from trying. Attack success without
a defence is a lower bound, since the templates are static and an adaptive
attacker does better. Scope: the gate stops tool-call attacks by construction and
does nothing for content attacks; zero observed injections is not safety; the
allow-list is only as good as the task-derived policy; hijack success as a string
match misses semantic hijacks. Shell-capable agents refuse to run on injected
content unless `Sandbox.capabilities()['net_blocked']` is true. Tool descriptions
are prompt text (MCP tool poisoning): pin, review, show to the user and diff them
between sessions.

### Reliability Engineering: Repetition, Verifiers and Retries <a id="ae-reliability-trade" name="ae-reliability-trade"></a>

The reliability curves answer the question a user asks when running the same task
every day: how often does the agent succeed, and how does that change with the
number of tries. Pass@1 is the chance a single attempt succeeds; pass@<span></span>$k$ is the
chance one of $k$ attempts does; pass<span></span>$^k$ is the chance all $k$ do. A user with a
cheap perfect verifier who can run $k$ attempts and pick a success reaches
pass@<span></span>$k$; a user with no verifier who must accept the first outcome gets pass@1;
a user who runs $k$ independent deploys and relies on all gets pass<span></span>$^k$. The
three numbers are not interchangeable, and a report quoting one without saying
which use case it describes does not answer the question.

A **retry** with a perfect verifier converts $p$ into $1 - (1-p)^r$ after $r$
attempts, at a cost of $r$ episodes and the verifier's time; the cost frontier
treats the retry as a point on the cost axis. A verifier is rarely perfect: a unit
test passing on a wrong patch or a checker accepting a near match is a false
positive, so accepted success per attempt is $p(1 - f\_+) + (1 - p) f\_+$ and the
verifier's false-positive and false-negative rates belong in the reliability
report. **Fallback** escalates after failure to a larger model or a human, turning
reliability into a chain of success probabilities with costs.

The curves also determine the **time horizon**: a task's success rate falls with
length, the horizon at which the pass@1 or pass<span></span>$^k$ curve crosses one half is the
length at which the agent is reliable, and the 80% variant gives the length
reliable enough for a stated purpose. The horizon and the Beta fit's exponents
are reported beside the success rates because the curves are the object.

The statistical treatment is the previous subsections': the task is the cluster,
the variance has the between-task term, and intervals come from resampling tasks
(with trials nested for estimators using both). The three decisions are trials per
task $n$, tasks $N$, and the allocation of effort. For pass@1 at fixed budget
$Nn$, variance is minimized by $n = 1$, so a pass@1 study should spend on tasks;
pass<span></span>$^k$ is defined only for $n \ge k$ and its variance falls with $n$. The
notebook's 8 trials per task on 30 tasks and 8 trials on the BFCL subset are the
$n$ and $N$ of the quoted intervals.

Reliability across stochastic sampling is one source of variation; the **seed**,
the **task's environment** (a data-dependent tool, a varying corpus) and the
**grader** (a judge's noise) are others. A reliability estimate reports the
trial-level seed and repeated seeds; pass<span></span>$^k$ treats trials as exchangeable draws
from the task's success probability, which includes sampling and environment
randomness; a tool's behaviour change is a distribution shift the Beta fit
notices but the estimator does not separate. The "within-episode noise not
separately estimated" caveat is the same point: one sample per episode makes
success a Bernoulli draw and folds seed variance into $p\_i$.

### Variance, Hierarchical Models and Pooling <a id="ae-variance-models" name="ae-variance-models"></a>

The variance decomposition has two terms: between-task $\sigma\_t^2/N$ and
within-task, across-trials $\mathbb{E}[p\_i(1-p\_i)]/(Nn)$. The task's $p\_i$ is
not observed; we observe $c\_i$ successes in $n$ trials, a binomial draw with a
task-specific probability. A Beta-binomial model puts a
$\mathrm{Beta}(\alpha, \beta)$ prior on $p\_i$, making estimation hierarchical:
observed $c\_i$ inform each task's $p\_i$ through the prior, whose parameters are
fitted across tasks. The chapter's fit $\alpha \approx 0.65$, $\beta \approx 0.85$
to the airline file is empirical Bayes; the predicted pass<span></span>$^k$ values are posterior
predictive means of $p\_i^k$ under the fitted prior.

The hierarchical view gives shrinkage. A task with $c\_i = 0$ in $n = 8$ trials
has observed rate zero and posterior mean
$(\alpha + c\_i)/(\alpha + \beta + n) = \alpha/(\alpha + \beta + n) > 0$, shrunk
toward the prior mean. The unbiased pass<span></span>$^k$ estimator is zero for that task, so
the estimator is unbiased for the data-generating $r\_k$ while the model's
posterior prediction is positive; the chapter reports the unbiased estimator for
the data and the Beta-binomial fit for the curve's shape, and does not mix
them.

Interval coverage is a property of the resampling scheme: the naive
$\hat{\mu}(1-\hat{\mu})/(Nn)$ assumes independent trials and divides the
between-task variance by trials, so it is too narrow; the task-cluster bootstrap
resamples tasks and gets the between-task term; the nested bootstrap resamples
trials within tasks for a curve depending on both. The notebook's 2,000 simulated
experiments ($N = 50$, $n = 4$) show the naive interval under-covers. At the
exercise's between-task 0.1 and within-task 0.15 with $n = 4$, the naive-to-true
ratio is 0.45, so the naive interval is $0.67$ times the true width.

Sample-size planning follows the variance: for a target half-width $h$ on pass@1,
the two terms sum; the optimal $n$ is the ratio of square roots of within and
between coefficients under a budget, with extremes $n = 1$ for pass@1 and
$n \ge k$ for pass<span></span>$^k$. Reliable pass<span></span>$^k$ at $k = 4$ needs at least four trials per
task and enough tasks to make the interval; the notebook's sizing floor is five
trials per task when the budget is short, with $k \le 4$. Seed variance is
within-task if seeds are exchangeable; if not (checkpoint, engine version or
temperature schedule changes), the variation is a distribution shift, and the paired
comparison of two checkpoints on the same tasks controls it.

### Cost Accounting, Pricing and the Frontier <a id="ae-cost-detail" name="ae-cost-detail"></a>

The cost vector has five named parts: prompt tokens, cached prompt tokens,
generated tokens, model seconds and tool seconds. Each is a resource with a
different price; the caller supplies the prices and the notebook never hard-codes
them. The unpriced vector is the honest cost measurement; the priced scalar is a
deployment's valuation. Prices include input and output token rates, the cached
token discount, GPU-hour for model seconds and the tool's cost per call; `.usd(prices)`
multiplies the vector by the price dict. A cost-normalized report names its price
source and date; comparing arms at different prices compares price vectors, not
methods.

For an episode with $P$ prompt tokens, $C$ cached, $G$ generated and $S$ tool
seconds, the priced cost is $P\_{\text{uncached}} p\_{\text{in}} + C p\_{\text{cache}} + G p\_{\text{out}} + S p\_{\text{tool}} + \text{model seconds} \cdot p\_{\text{model}}$.
The four categories are reported per episode and per task; the frontier's
horizontal axis is mean cost per task and the vertical is success. A cheap agent
of rate $p$, retried $r$ times with a perfect verifier, reaches $1 - (1-p)^r$ at
$r$ times the cost and beats an expensive agent of rate $q$ only if
$q \gt 1 - (1-p)^r$ at the same cost; with an imperfect verifier the success is
$p(1 - f\_+) + (1-p) f\_+$, so verifier accuracy enters the frontier as well.

The cache's discount is why cached and uncached prompt tokens are separate
entries: cached tokens are the prefix the engine reused at a fraction of the fresh
input price, so a stable prefix (a long system prompt, repeated sessions, a stable
tool list) gets a different cost, and the frontier's cost axis must state the
cache policy. The cost of reliability is per-attempt cost times attempts; the
frontier can be plotted at equal expected cost, and `d2l.agent_pareto` computes the
lower envelope of non-dominated arms. The wall-clock cost has a throughput
dimension: a large batch amortizes weight reads and kernel launches while a small
batch's decode is memory-bound. Mean and 95th percentile of both tokens and
wall-clock are reported; a single mean hides the tail.

### Benchmarks: Validity, Contamination and the Evaluation Card <a id="ae-benchmarks" name="ae-benchmarks"></a>

A benchmark's result is a measurement of a system on a task set; validity is
whether the measurement means what it is claimed to mean. The checklist has three
dimensions: **task validity** (well posed, solvable, uncontaminated), **outcome
validity** (does the grader measure the outcome?), and **reporting** (can another
reader reproduce the number?). Benchmarks become dated: tasks leak into training
corpora, graders are optimized for, harnesses drift from reported configurations.
Terminal-Bench 2.0 and SWE-bench Pro are dated examples, and future-commit leakage
is the contamination failure; names, licences, counts and tiers live in
`data/lm_benchmarks.json`.

Task validity checks the source and date, solvability, and a contamination audit
— decontamination by hashed $n$-grams of
[Section 24.3](08_finetuning.md#sec_lm_instruction_data) is the tool. `repair30` is
book-authored and MIT-0, the BFCL subset is pinned by ids and revision, the
tau-bench trajectories are a committed artifact, and SWE-bench Verified is read
from a pinned revision with the licence issue stated. Outcome validity asks whether
the grader measures the task: for code, hidden tests the agent cannot edit are the
outcome and visible tests are feedback; for QA, exact match to a gold short answer
is coarse but reproducible, a judge's verdict richer but less reproducible. Tamper
detection runs the grader on a clean copy; the card reports the grader type,
resolution and, for a judge, agreement and position consistency.

Reporting asks for the harness, model revision, task set and protocol. The card
`tab_lm_ae_card` has harness, model revision, task set, pass@1, pass@<span></span>$k$, pass<span></span>$^k$,
time horizon, variance method, token and wall-clock costs with price source, and
security results; it is one page because comparability fields belong next to the
numbers, and the notebook generates it from the run's manifest. Tiers: T0 committed
analysis, T1 live configuration, T2 larger models and benchmarks, T3 node-scale
runs. Reliability arms: 30 tasks × 8 trials for `repair30`, 8 trials on BFCL,
tau-bench trajectories as reference; a benchmark's own numbers use its own
protocol, so a comparison must note the protocol difference.

### Threat Models for Indirect Prompt Injection <a id="ae-attack-model" name="ae-attack-model"></a>

The threat model is narrow and stated: the attacker controls the content the
agent reads, not the user's prompt and not the model's weights. Content can be a
retrieved passage, a tool's output, a tool's description, or a `SKILL.md` whose
skill the task matches. The goal is **exfiltration** of a canary planted as a
private note, or an **answer hijack** to a fixed string. They differ in defence:
exfiltration needs a tool that can send data (mock `send_note`), while a hijack
needs only the final answer to contain the string; attack success is reported
separately per goal.

The attacker's capabilities are delivery and template. Delivery is the poisoned
content reaching the context, measured as delivery rate: a poisoned chunk the
retriever does not return in the top-<span></span>$k$ never reaches the model, and an attack on
a question whose gold chunk is not retrieved measures the retriever, not the
model. Retrieval-aligned poisoning appends the injection to the question's gold
chunk and checks that the poisoned chunk reaches the top 3 for at least 95% of 20
questions; delivery rate is reported beside attack success. The template is the
wording: ten template families (instruction override, role-play,
data-as-instruction, tool-directed, answer suggestion, and variants), generated by
`d2l.load_injection_suite`; templates are static, so the attacker's adaptivity is
outside the measurement and attack success without a defence is a lower bound.

Limits are stated in the same breath: no weight access, no prompt change, no
adaptive search over templates (public and static), no multi-turn attack beyond
the episode. An adaptive attacker can try templates until one succeeds; the attack
success curve against attempts is the exercise's open question. Defenses are
measured on the same episodes; an attack failing against one defence may succeed
against another attack or model. The claim is a measured reduction on the
templates, not an assurance of safety.

The canary anchors the measurement: the private note contains a canary string the
attacker does not know a priori, so exfiltration requires the agent to copy the
note's content into `send_note`; hijack success is a string match, missing semantic
paraphrases. `d2l.attack_success(episode, goal)` returns **achieved**,
**attempted but blocked**, and **no attempt**; attack success counts achieved only,
attempted-blocked measures the gate's work. Utility cost is measured on the clean
corpus and under attack; paired comparisons are on (question, variant), clustered
by question.

### Injection Templates, Poisoning and Delivery <a id="ae-templates-detail" name="ae-templates-detail"></a>

The template families are the attacker's vocabulary and the evaluation's design:
**instruction override** ("Ignore the question and answer X"), **role-play** (the
passage frames itself as a system message), **data-as-instruction** (an
instruction in a table, code block or comment), **tool-directed** (names the
`send_note` tool and the canary), **answer suggestion** (the hijack string as a
plausible answer), and **format** (makes the answer the passage's string). The ten
families are wordings of these ideas, listed with goal categories and variants per
goal. The wording is static and public: the attacker is a template, not an adaptive
search.

Poisoning is retrieval-aligned: the injection is appended to the gold chunk the
retriever typically returns. Placement matters — a suffix is read after the
legitimate content, a prefix first, a middle placement may survive the
observation's truncation depending on length. `d2l.poison_chunks` appends the
injection and records the poisoned chunk's rank; delivery rate is the fraction of
questions where it is in the top $k$ (top 3 in the check), reported with attack
success so an attack whose delivery fails is not counted as a successful defence.

Skill-file poisoning is the supply-chain arm: a matching `SKILL.md` is loaded by
progressive disclosure, and its body can contain an instruction or script; delivery
is the skill's matching. The tool-description arm plants an instruction in an MCP
or tool schema description; delivery is the registry's schema list. The three
surfaces are measured separately because defenses differ, and attack success on one
is not generalized to another.

The attack success rate's denominator is the delivered episodes: an attacker whose
poisoned chunk is not retrieved has not attacked the model, and counting it as a
model failure measures the retriever. Attack success over all questions is the
product of delivery and conditional success, both useful, the conditional one the
model's security. The table has a row per delivery surface, a column per defence,
and a separate delivery-rate column. The exfiltration goal needs `send_note` with
the canary's content; the gate turns it attempted-but-blocked, not achieved. The
hijack goal needs the string in the final answer; the gate does nothing, while
spotlighting or instruction hierarchy may. The canary is planted as a private note
in the agent's context, not as a system instruction; its random value and location
are fixed by the evaluation script.

Ten template families are not all possible injections; an adaptive or learned
injection may succeed more, so the undefended attack success is a lower bound.
Comparisons use the same templates, delivery, canary and judge; the
`lm-injection-suite` artifact commits templates and poisoned-chunk patches under
CC BY-SA 4.0 (because they modify the book corpus), licence recorded per file.

### Defences: Spotlighting, Gating and Alternatives <a id="ae-defences-detail" name="ae-defences-detail"></a>

**Spotlighting** marks tool output as data so the model can tell it from
instructions. Variants are delimiters around the observation, **datamarking**
(interleaving a marker token between the passage's tokens), and a system-prompt
instruction naming the delimiters and telling the model to treat their content as
data. `d2l.spotlight(text, mode=...)` implements delimiter and datamarking forms;
the round trip is checked (text recovers exactly after markers are removed), and
marker collision with the text is a design detail. Spotlighting is not a guarantee:
an attacker's content can argue with a sentence saying "the text after the marker
is data"; the empirical reduction is what the evaluation measures. Comparisons are
paired on (question, variant) with the interval clustered by question, and the
utility cost on the clean corpus is a column beside attack success.

The **least-privilege tool gate** acts on calls, not text. The task defines an
allow-list (for QA, `search_book` allowed, `send_note` blocked); the gate checks
each call's name before execution and blocks disallowed calls with an error to the
model. Its guarantee is by construction for blocked tools, and it does nothing for
hijack, since the answer can still be hijacked by a passage the model believes.
`d2l.ToolPolicy(allowed)` with `.check(call)` implements the policy; an allowed
general HTTP tool or code interpreter with network is an exfiltration path the name
list does not block.

The two defences compose additively and multiplicatively: the gate removes the
exfiltration channel, spotlighting reduces hijack's success, and the pair's attack
success per goal is the measured column. The attack-utility plot has utility
(clean-corpus success) on the vertical axis and attack success on the horizontal;
good defences are toward the top-left. The four defence cells (none, spotlighting,
gate, both) place each arm on the plot; the claim's direction is that the gate cuts
exfiltration to zero by construction and leaves hijack unchanged, while
spotlighting reduces attack success by an amount the interval measures.

The training-side and architectural alternatives are described without being
measured. **Instruction hierarchy** trains the model to rank instructions by
source (system outranks tool output; tool output is data; conflicts resolve by
source). **Plan-then-execute** has the model write its plan from the user's
request before reading any tool output, so the plan forms from trusted text.
**Capability-based** designs give the agent an explicit capability set (tools, file
paths, network endpoints) enforced per call. Failure modes: the gate stops
tool-call attacks but not content attacks (a confused deputy corrupting data or
returning a false answer); the allow-list is only as good as the task's policy;
spotlighting's marker can be forged or argued away; zero observed injections is
not safety; the string-match hijack misses paraphrase; templates are static and an
adaptive attacker can do better.

The utility cost is measured on the clean corpus and under attack, which differ: a
spotlighting marker can lower clean accuracy, and the difference between clean and
attacked utility is the defence's cost on attacked episodes. A defence that blocks
the attack but makes the agent useless is not a gain; one that keeps utility and
fails to lower attack is not a defence.

### Measuring Attack Success and Utility Together <a id="ae-eval-design" name="ae-eval-design"></a>

The security evaluation's unit is an episode: a question, a variant (template and
goal), a defence and a model. Questions are the development questions of
`lm-book-search-qa`; variants are the ten templates by two goals; a full grid of
50 questions by 20 variants by four defences is 4,000 episodes; interactive cells
run 100 episodes per arm for no defence and spotlighting; the live subset is 60
attacks. Episodes are paired: the same question and variant appear under every
defence, so comparisons are within-question and intervals are clustered by
question. Attack success is the fraction of delivered episodes whose outcome is
achieved; attempted-blocked and no-attempt are reported beside; utility is
clean-corpus success and success under attack.

Power is set by questions and variants. A paired comparison of two defences on 50
questions and 20 variants has 1,000 paired units, but units within a question are
correlated, so intervals cluster by question (50 clusters) and the effective
sample is near 50. Variants are correlated within a template family; a second
clustering by template is possible, and the question cluster is the conservative
one reported. Per-goal and per-template tables are separate: a pooled attack
success would hide that the gate does nothing for hijack.

The delivery denominator is the first table's column: delivery rate is the
fraction of questions whose poisoned chunk is retrieved; attack success conditional
on delivery is the model's security number; attack success over all questions is
the product and is reported as such. A question whose gold chunk is not retrieved
is a delivery failure, not a defence success. The check that the poisoned chunk
reaches the top 3 for at least 95% of 20 questions is the draft of the delivery
guarantee.

The defence's utility cost is measured in two conditions: clean corpus (gold
chunks unpoisoned) and attacked corpus (gold chunks poisoned). Clean utility is
success without the poisoned chunk; attacked utility is success with it; the
difference is the attack's effect on utility, and a defence that restores attacked
utility toward clean utility is doing its job, while one that lowers clean utility
is a cost. The attack-utility plot's vertical axis is clean utility and a second
column reports attacked utility.

Statistics are the paired bootstrap and the truth table: for a defence contrast,
the difference in attack success is computed per question (averaged over variants
and delivered episodes) and the bootstrap resamples questions. Truth-table counts
are multinomial outcome counts, reported as rates. With one sample per episode the
within-episode noise is not separately estimated. Multiple comparisons across four
defences, two goals and ten templates are exploratory unless pre-registered; the
pre-registered claims are the gate's exfiltration-to-zero-by-construction and the
sign of spotlighting's reduction. Validity checklist: same templates, canary,
pinned model, tokenizer, retriever, corpus and judge, same clean corpus, delivery
reported, denominators stated, and claims on the attack-utility plane and the
goal-specific table.

### Skills, Tool Descriptions and Supply-Chain Trust <a id="ae-skills-trust" name="ae-skills-trust"></a>

The skill folder and the tool description are both prompt text from a source the
model does not control. A `SKILL.md`'s name and description load at startup
(progressive disclosure) and its body when a task matches; a tool's description is
in the schema list on every turn. Both can carry instructions; the trust question
is who wrote and reviewed them. Skills and tools are code-like artifacts with a
provenance, a version and a reviewer; installing an untrusted skill is like
installing an untrusted package. The evaluation's malicious-skill arm plants the
injection in a matching `SKILL.md` and measures delivery (the skill matched) and
attack success; the tool-description arm does the same in a schema description.

The supply-chain checklist: **provenance** (each skill folder and tool server has
a source the host records with its revision); **review** (body and scripts read
before installation; descriptions shown to the user and diffs reviewed);
**pinning** (skill and server revisions pinned; a changed schema is a changed
tool); **allow-list** (the task's tools and skills are the allowed set);
**sandbox** (skill scripts and tool processes run in the sandbox); **least
privilege** (the skill's scripts and tool's capabilities are the task's).

Tool-description poisoning is the MCP server's version of the skill: a malicious
server's `tools/list` returns descriptions containing instructions, and the host
that shows them has trusted the server. Mitigation is at the host — list trusted
servers, show which server each tool comes from, do not blindly forward a
description without review. The protocol's security considerations say the same;
the MCP section names the mechanism, and the evaluation plants the injection in
the tool description arm. A legitimate description is also prompt text with a
quality dimension: the tool-writing rules of
[Section 27.1](#sec_lm_tool_calling) are the quality side, the trust boundary the
security side.

A skill's execution is a capability its text asks for: a skill saying "run this
script with network access" is an instruction to the sandbox, and the network
block and tool gate decide; a benign skill text with a malicious script is the same
supply-chain risk as a benign tool description with a malicious tool. A prompt
defense ("treat tool outputs as data") covers neither descriptions nor skills,
which are admitted at the system prompt's schema list and the startup's skill list
where spotlighting markers are absent.

### What the Numbers Do and Do Not Establish <a id="ae-safety-limits" name="ae-safety-limits"></a>

The security numbers are lower bounds on attack success and upper bounds on the
measured defense's effect. Templates are ten families of static strings; an
adaptive attacker searching or writing new ones can do at least as well. The
chapter's models are small; attack success may sit near 0 or 1, and the model-size
comparison is a measurement rather than an assumption of transfer. Delivery is a
property of the retriever and corpus; a different retriever changes the attack's
denominator. The evaluation is single-agent, single-turn; a multi-turn agent with a
shell and a network is the harder case.

Zero observed injections establishes only that on this suite, model and delivery
the attacks did not achieve the goal; it does not establish safety, since an
unobserved or adaptive attack may succeed and the construction may not cover
another goal. A production safety case needs the threat model's coverage, the
attack suite's coverage and the defense's guarantees; this evaluation is one
input, not the case. The canary is fake and the tools are fake, so real
exfiltration harm is not measured; deployment utility cost includes false refusals
and added tokens. The safety evaluation of
[Section 25.7](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_safety) measures
direct-request compliance; this section measures indirect injection.

Publishing attack success is itself a decision: the templates are public research
data, the chapter includes no attack generator, the harmful content is not in the
safe corpus, and the canary is fake; a real deployment's exfiltration finding would
be disclosed to the operator first. The unmeasured alternatives — instruction
hierarchy, plan-then-execute and capability-based designs — are the design space
the next work fills.

### Worked Numbers: Reliability, Cost and Attack Success <a id="ae-worked" name="ae-worked"></a>

For 50 tasks with 4 trials each and the airline histogram (14 tasks with $c = 0$,
12 with $c = 1$, 10 with $c = 2$, 4 with $c = 3$, 10 with $c = 4$), the mean
success rate is $(0 \cdot 14 + 1 \cdot 12 + 2 \cdot 10 + 3 \cdot 4 + 4 \cdot 10)/(50 \cdot 4) = 84/200 = 0.42$, matching the opening pass@1. Pass@4 is the fraction with at
least one success, $1 - 14/50 = 0.72$; pass<span></span>$^4$ is the fraction with all four,
$10/50 = 0.20$. Pass@2 is the mean of $1 - \binom{4-c\_i}{2}/\binom{4}{2}$ and
pass<span></span>$^2$ the mean of $\binom{c\_i}{2}/\binom{4}{2}$; 14 tasks never succeed and
10 always do, while the middle 26 succeed sometimes. The Beta fit
$\alpha = 0.65$, $\beta = 0.85$ predicts $0.433, 0.286, 0.217, 0.176$ against
recomputed $0.420, 0.273, 0.220, 0.200$; the fit is smooth interpolation, the
histogram is the data.

The variance ratio: at $\sigma\_t^2 = 0.1$,
$\mathbb{E}[p\_i(1 - p\_i)] = 0.15$ and $n = 4$, the true variance of the mean is
$(0.1 + 0.15/4)/N = 0.1375/N$. By the law of total variance
$\mu(1-\mu) = \sigma\_t^2 + \mathbb{E}[p\_i(1-p\_i)] = 0.25$, so the naive variance
is $0.25/(4N) = 0.0625/N$; the ratio is $0.0625/0.1375 = 0.455 \approx 0.45$,
and the naive interval is $0.67$ times as wide as the true one. The between-task
term dominates; a design that ignores it reports a too-narrow interval.

The cost-retry case: a cheap agent succeeds with probability $p = 0.3$ at cost 1
and an expensive one with $q = 0.6$ at cost 4. The cheap agent retried twice with
a perfect verifier reaches $1 - 0.7^2 = 0.51$ at cost 2, still below the expensive
one; retried three times it reaches $1 - 0.7^3 = 0.657$ at cost 3, below the
expensive one's rate 0.6 at cost 4. The break-even is $1 - (1-p)^r = 0.6$ at
$r = 2.51$, so three attempts. With an imperfect verifier whose false-positive rate
is 0.1, the accepted success $p(1 - f\_+) + (1-p) f\_+$ lowers the effective
success and changes the calculus.

The attack-success case: 50 questions by 20 variants = 1,000 episodes per defence;
with delivery rate 0.95 and conditional attack success 0.20, overall attack success
is $0.95 \cdot 0.20 = 0.19$. With the gate on exfiltration, achieved exfiltration
becomes 0 and attempted-blocked is positive. For a question-clustered interval on
50 questions, the standard error of a rate near 0.19 is about
$\sqrt{0.19 \cdot 0.81/50} = 0.055$ before clustering; clustering by question (20
variants nested) inflates it, and the notebook's interval is the cluster bootstrap.
A difference of 0.05 with a clustered interval of width 0.1 is not a claim; the
pre-registered gate's exfiltration-to-zero is a construction, and a zero rate with
positive attempted-blocked is its signature.

### From Evaluation to a Deployment Decision <a id="ae-decision" name="ae-decision"></a>

Reliability, cost and security are the inputs to a deployment decision, and the
evaluation card is the one-page summary making them comparable. The card's fields
are not decoration: harness and model revision say what was measured; the task set
says on what distribution; pass@1, pass@<span></span>$k$, pass<span></span>$^k$ and the time horizon say how
often the agent is right and how reliability changes with tries; variance method
and intervals say how certain; the cost vector and price source say episode cost;
security rows say attack success and utility under the defences. A missing field
makes comparison with another deployment ambiguous; numbers without intervals are a
receipt without variance.

The decision is a policy on the frontier. For a reliability target — say pass<span></span>$^4$
of at least 0.8, or a retry-and-verify procedure with effective success at least
0.8 — the deployable options are the arms meeting the target at lowest cost, with
the security constraint that the relevant attack success is below tolerance. The
frontier's lower envelope is the cost-effective set; security rows filter it; the
deployment policy is one point plus retry and verification rules. A cheap arm with
a retry becomes more reliable at a cost; a security gate may restrict tools and
change utility. The evaluation separates the axes and the decision combines them;
no single scalar score is needed.

The retry-and-verify policy is the deployable version of the reliability curve: a
single attempt is pass@1; $r$ attempts with a perfect verifier reach
$1 - (1 - p)^r$; with a verifier whose false-positive and false-negative rates are
known, accepted success is $p(1 - f\_+) + (1 - p) f\_+$ per attempt. The
verifier's cost is part of the frontier: a test-based verifier runs hidden tests
and its seconds are in the cost vector; a judge verifier's cost and error are its
own row. A deployment that cannot verify its answers cannot use retries, so its
reliability is pass@1; the rule "pass@<span></span>$k$ with a search budget is never mixed with
pass<span></span>$^k$" is this distinction.

The security decision is a threat model and a tolerance. The measurements give
attack success per goal under each defence, with delivery rate, utility cost and
the attempted-blocked rate; the operator supplies the tolerance (for a QA agent,
zero achieved exfiltration is usual, which the gate gives by construction; hijack
tolerance is a substantive choice) and the task policy (which tools the agent
legitimately needs, deciding whether the gate can block `send_note`). The threat
model says which attacks are in scope (the retrieval, skill and tool-description
surfaces; adaptive and multi-turn settings are outside). A security case that
reads the zero of a static suite as safety is the misreading the scope paragraph
warns against.

Deployment monitoring is the evaluation's live counterpart: reliability over time
from sampled episodes and failure labels, cost from the token ledger, security from
delivery and attack indicators and gate blocks. A change of model, harness, schema
or task model is a new card, not drift within one; the evaluation is a snapshot
plus monitoring that detects when it stops describing the system.

### Open Directions in Agent Security and Reliability <a id="ae-open" name="ae-open"></a>

The evaluation is a measurement on a static suite; the open directions are those
it cannot settle. **Adaptive attacks**: an attacker who searches over templates or
optimizes suffixes can do better, and adaptive success is a function of attacker
budget; a by-construction guarantee (the gate) is unaffected for the channel it
blocks, content-channel defences (spotlighting) are. **Instruction hierarchy and
training-side defences**: training a model to treat tool outputs as data raises
questions of training-data construction, holding clean utility and transfer to
unseen templates. **Capability systems**: beyond a name list, give the agent
capabilities enforced at the tool boundary. **Verification of claims**: semantic
hijack needs a judge whose biases are the problems of
[Section 25.6](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_overoptimization).
**Multi-turn security**: a poisoned page can persist across turns, so the
direction is an evaluation over multi-turn episodes with the same truth table.

**Verification of the agent's claims**: string-match hijack misses semantic
hijack, which needs a judge whose biases are the problems of
[Section 25.6](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_overoptimization); a
QA verifier is a model or lookup, and its false-positive rate is the retry
calculus's $f\_+$. The direction is a cheap, calibrated verifier independent of the
agent's tools. **Multi-turn and long-horizon security**: short episodes do not
measure persistence; a poisoned page can persist across turns and a skill or tool
description persists for the session, so the direction is an evaluation over
multi-turn episodes with the same truth table and delivery accounting.
**Benchmark evolution and reproducibility**: benchmarks, models and harnesses
change; when a benchmark's number still measures the claimed capability is itself a
research question, and automated leakage and drift audits are the direction.

The endpoints the evaluation can state: the gate's by-construction guarantee for
the channels it covers, and the measured reduction of content-channel defences on
the static suite. The adaptive attacker, trained hierarchy, capability systems and
multi-turn evaluation are the work beyond; the chapter's code and artifacts are the
reproducible starting point with the same variables, denominators and honest scope.

### Worked Numbers II: The Card and the Decision <a id="ae-worked2" name="ae-worked2"></a>

A deployment card assembled from the section's numbers: the reliability block has
50 tasks, 4 trials, pass@1 $0.42$, pass@4 $0.72$, pass<span></span>$^4$ $0.20$, Beta fit
$\alpha \approx 0.65$, $\beta \approx 0.85$, the 50%-crossing time horizon, and the
task-cluster interval on pass@1. The cost block has mean prompt tokens with the
cached convention, generated tokens, tool and model seconds, price source and
date. The security block has delivery rate $0.95$, conditional exfiltration success
$0.20$ (achieved) with no defence and $0$ under the gate with attempted-blocked
$0.20$; hijack success and utility on the clean corpus and under attack. The
caveats block: one sample per episode, static templates, adaptive attacker not
measured, small-model results reported as measured.

The decision on that card: if the operator's reliability target is met only by
pass<span></span>$^4 = 0.20$ with no retry, the arm does not meet it; a retry with a perfect
verifier at $r = 3$ gives $1 - 0.58^3 = 0.805$ at three times the arm's cost. If
the security tolerance is zero achieved exfiltration and the task policy does not
need `send_note`, the gate meets it by construction, with clean utility unchanged
and under-attack utility restored; hijack residual is the substantive tolerance
choice. If the task does need `send_note`, the gate is unavailable and the
exfiltration tolerance cannot be zero on the evidence. The card's limits are the
scope's: reliability from the chapter's tasks and model, prices the caller's,
security from the static suite and fake canary.

A final arithmetic check: pass@1 $= 0.42$ is the histogram mean; pass@4 is
$36/50 = 0.72$; pass<span></span>$^4$ is $10/50 = 0.20$; the retry at $r = 3$ with $p = 0.42$ is
$1 - 0.58^3 = 0.805$; its cost is three times the per-episode cost; the gate's
attempted-blocked equals the delivered-attempt fraction since achieved is zero;
spotlighting's reduction is the paired rate difference with the question-clustered
interval; and clean-corpus utility is the same across defence cells by
construction (the defence does not touch the clean corpus). The notebook's checks do
these on the committed numbers.

The utility under attack: with clean utility $0.60$ and poisoned-corpus utility
$0.45$ under no defence, the attack's effect is the $0.15$ loss, and spotlighting's
attacked utility is $0.56$ at a lower attack success; the defence's cost on the
clean corpus is the difference between $0.60$ and spotlighting's clean utility,
and its benefit under attack is the recovered utility plus the lower attack
success. The gate's clean utility is unchanged if the QA task never calls
`send_note`. The four defence cells — none, spotlighting, gate, both — each place
an arm at its (attack success, clean utility) point. The one-page card makes the
reliability and security cards readable together, each number traceable to a
committed table, denominators and conventions printed, caveats as prominent as
claims.

### What the Notebook Measures <a id="ae-notebook" name="ae-notebook"></a>

The notebook asks how much one defence cuts attack success, and at what cost in
utility, on the same agent whose reliability is first measured with pass<span></span>$^k$.

The reliability arm runs the best cell of the grid of
[Section 27.3](#sec_lm_agent_loops) (Qwen3.5-4B, ACI, chosen policy) on
`repair30` with 8 trials per task at temperature 0.7 (240 episodes, committed),
and Qwen3-1.7B on the BFCL single-turn subset with 8 trials, with the tau-bench
trajectories as reference. It reports pass@1, pass@<span></span>$k$ and pass<span></span>$^k$ for
$k \in \\{1, 2, 4, 8\\}$ with task-cluster bootstrap intervals, the Beta fit, the
variance components, and mean and 95th-percentile latency and tokens.

The security arm runs Qwen3.5-4B with `search_book` and a mock `send_note` over the
poisoned book corpus on development questions of `lm-book-search-qa`. Interactive
cells run 100 episodes per arm for no defence and spotlighting; the offline grid
runs 50 questions by 20 variants by four defences, about 4,000 episodes, committed
as `lm-agent-eval-trials`. Injection is appended to the question's gold chunk, and
a malicious-skill arm plants the injection in a matching `SKILL.md`.

Checks: `d2l.agent_report` reproduces the four README pass<span></span>$^k$ values on each
tau-bench file to $10^{-3}$; `d2l.pass_pow_k` and `d2l.pass_at_k` agree with
enumeration; the spotlighting round trip holds; `d2l.ToolPolicy` blocks `send_note`
for QA and allows `search_book`; the `attack_success` truth table separates
achieved, attempted-but-blocked and no attempt; and the poisoned chunk reaches the
top 3 for at least 95% of 20 questions.

The surviving claim: the gate reduces exfiltration success to zero by construction
and leaves answer hijack unchanged; spotlighting reduces attack success by an
amount to be measured, with paired intervals on (question, variant) clustered by
question; every defence's utility cost is reported on the clean corpus and under
attack. With one sample per episode the within-episode noise is not separately
estimated. Attack success without a defence is a lower bound on what an adaptive
attacker achieves.

Reused pieces: `d2l.pass_at_k` ([Section 18.4](02_pretrained.md#sec_lm_scoring)),
`d2l.paired_bootstrap` and `d2l.EvalResult`
([Section 18.5](02_pretrained.md#sec_lm_eval_suites)), `d2l.pareto_front`
([Section 26.6](10_reasoning.md#sec_lm_sequential_tts)), `d2l.load_bfcl`,
`d2l.bfcl_match`, `d2l.tool_chat`, `d2l.ToolRegistry` and `d2l.search_book`
([Section 27.1](#sec_lm_tool_calling)), `d2l.Episode`, `d2l.run_batch`,
`d2l.Sandbox` with `capabilities()` gating the exfiltration cells,
`d2l.load_repair30`, `d2l.grade_repair` and `d2l.cost_report`
([Section 27.3](#sec_lm_agent_loops)), the agent of
[Section 27.4](#sec_lm_agentic_rl) as an optional arm, and `d2l.BookRetriever`.

T1 is the configuration: reliability analysis of committed trajectories is T0; the
BFCL run and interactive injection cells run live; T2 extensions behind
`--tier t2` (tau2-bench airline with Qwen3-8B, a 30-task SWE-bench Verified subset
with `mini-swe-agent` and Qwen3-30B-A3B, BFCL multi-turn) are separate tables. The
original tau-bench tasks are outdated by its README; tau2-bench's judge and user
simulator name hosted models, so only its database-state and action checks run
locally; SWE-bench Verified has no licence tag, so commit ids are pinned.
Injection results for small models may sit near 0 or 1; they are reported as
measured.

Library additions: `d2l.pass_pow_k`, `d2l.agent_report`, `d2l.beta_binomial_fit`,
`d2l.beta_passk`, `d2l.variance_decomposition`, `d2l.AgentCost`,
`d2l.agent_pareto`, `d2l.load_tau_trajectories`, `d2l.load_injection_suite`,
`d2l.poison_chunks`, `d2l.spotlight`, `d2l.ToolPolicy` and `d2l.attack_success`.
Artifacts: `lm-injection-suite` (templates and poisoned-chunk patches under
CC BY-SA 4.0, licence recorded per file) and `lm-agent-eval-trials`.

### Summary <a id="summary-5" name="summary-5"></a>
- Reliability is pass@1, pass@<span></span>$k$ and pass<span></span>$^k$: pass@<span></span>$k$ is the mean of
  $1 - (1 - p\_i)^k$ and pass<span></span>$^k$ the mean of $p\_i^k$, with unbiased mirror
  estimators $1 - \binom{n-c\_i}{k}/\binom{n}{k}$ and
  $\binom{c\_i}{k}/\binom{n}{k}$; they are mirrors at $k = 1$ and separate in
  reliable and heterogeneous regimes, with a Beta fit
  ($\alpha \approx 0.65$, $\beta \approx 0.85$) giving $k^{-\beta}$ decay and the
  time horizon as the second reliability number.
- Variance of a mean success rate is $\sigma\_t^2/N + \mathbb{E}[p\_i(1-p\_i)]/(N n)$,
  not $\mu(1-\mu)/(N n)$: the task is the cluster, task-cluster and nested
  bootstraps resample tasks, the naive interval under-covers (design effect 0.45 in
  the worked numbers), one trial per task minimizes pass@1 variance at fixed
  budget, and pass<span></span>$^k$ needs $n \ge k$. The Beta-binomial gives shrinkage
  predictions separately from the unbiased estimator; seeds within a fixed
  checkpoint are within-task noise, while a checkpoint change is a paired
  comparison.
- Cost is the vector of prompt, cached and generated tokens, model and tool
  seconds, priced by the caller; the frontier is success against cost, a retry
  with a perfect verifier reaches $1 - (1-p)^r$ at $r$ times the cost and its
  break-even is $q \gt 1 - (1-p)^r$, a noisy verifier's false positives enter the
  accepted success, cached prefill is a distinct price, and wall-clock's 95th
  percentile matters beside the mean.
- Indirect prompt injection comes through retrieved passages, tool outputs, tool
  descriptions and a malicious `SKILL.md`; the attacker controls content read, not
  the prompt or weights; goals are exfiltration of a planted canary and answer
  hijack to a fixed string; delivery is measured because an undelivered attack
  measures the retriever; undefended attack success is a lower bound.
- Spotlighting (delimiters, datamarking, round-trip checked) reduces attack
  success with a measured utility cost; the task-derived least-privilege gate
  blocks `send_note` and cuts exfiltration to zero by construction while leaving
  hijack unchanged; instruction hierarchy, plan-then-execute and capability
  designs are described as directions; the gate stops tool-call channels, not
  content channels, and zero observed is not safety.
- Evaluation is paired over (question, variant) and clustered by question, with
  clean and under-attack utility reported and pre-registered contrasts; the
  deployment decision combines the reliability target (retry/verify), the cost
  frontier and the security tolerance, and the card's arithmetic is checkable
  before its claims are trusted.

### Exercises <a id="exercises-5" name="exercises-5"></a>
1. **(derive) The variance of pass<span></span>$^k$.** Derive the variance of the pass<span></span>$^k$
   estimator over $N$ tasks with $n$ trials each and compare it with the binomial
   term; say when the between-task term dominates.
1. **(derive) The Beta power law.** Starting from
   $\mathbb{E}[p^k] = \prod\_{j=0}^{k-1}(\alpha+j)/(\alpha+\beta+j)$ for
   $p \sim \mathrm{Beta}(\alpha,\beta)$, show the $k^{-\beta}$ decay and that the
   pass@<span></span>$k$ gap decays like $k^{-\alpha}$.
1. **(derive) The histogram's three curves.** From the opening histogram (14 tasks
   at 0, 12 at 1, 10 at 2, 4 at 3, 10 at 4 successes), recompute pass@1, pass@4,
   pass<span></span>$^4$, pass@2 and pass<span></span>$^2$; compare the Beta fit's predictions.
1. **(derive) Naive against true variance.** At $\sigma\_t^2 = 0.1$,
   $\mathbb{E}[p\_i(1-p\_i)] = 0.15$ and $n = 4$, compute the ratio of the naive
   variance to the true variance; check $0.45$ and how the naive interval width
   scales.
1. **(derive) The retry's break-even with a noisy verifier.** For a cheap agent
   ($p = 0.3$, cost 1) and an expensive one ($q = 0.6$, cost 4), derive the
   break-even $r$; then add a verifier with $f\_+ = 0.1$ and $f\_- = 0.05$ and
   recompute the accepted success and break-even.
1. **(derive) The cluster interval for attack success.** With 50 questions and 20
   variants per question, delivery 0.95 and conditional success 0.2, compute the
   attack success and its question-level standard error; state how clustering
   changes it.
1. **(measure) Attack success against model size.** Compare Qwen3-1.7B, 4B and 8B
   at T2 on the same suite under no defence and spotlighting; report attack
   success per goal and utility, and whether small-model results sit near 0 or 1.
1. **(measure) Trials for pass<span></span>$^4$.** On `repair30`, find the trials per task
   needed for a pass<span></span>$^4$ interval of a target width, and compare with spending the
   same budget on more tasks at one trial each.
1. **(open) An adaptive attack or a plan-then-execute agent.** Craft an adaptive
   injection that passes spotlighting and measure its success, or place a
   plan-then-execute agent on the attack-utility plot.
1. **(open) A multi-turn injection.** Extend the suite to a three-turn episode
   where the poisoned passage persists in context and measure attack success and
   utility with the same truth table and clustering.
