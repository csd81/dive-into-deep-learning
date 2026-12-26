# Agents and Tool Use <a id="chap_lm_agents" name="chap_lm_agents"></a>

## Table of Contents

- [Resources and Further Reading](#resources-and-further-reading)
- [Tool Calling](#sec_lm_tool_calling)
- [Structured Outputs and Constrained Decoding](#sec_lm_structured_outputs)
- [Agent Loops and Harnesses](#sec_lm_agent_loops)
- [Training Agents with Reinforcement Learning](#sec_lm_agentic_rl)
- [Evaluating and Securing Agents](#sec_lm_agent_eval)


The reader has prompted a model, fine-tuned it and trained it with a verifier; a model that only emits text can be asked a question, while a model that emits actions can be given a job. This chapter turns the models of Chapters 1 to 9 into agents: systems that call a tool, read what comes back, run code and keep going over many turns.

<!-- Author brief, copied verbatim from the Language Models part plan
(docs/llm/language_models_part_plan.md, "Chapter 10 Agents and Tool Use").
Blueprint: docs/llm/blueprints/ch10_agents.md.
The plan is a specification, not book text; this comment is replaced
when the chapter is written.

**Label:** `chap_lm_agents` (5 sections, T0 to T3; no Further Reading notebook).
**Hook:** The reader has prompted a model, fine-tuned it and trained it with a verifier; a model that only emits text can be asked a question, while a model that emits actions can be given a job. This chapter turns the models of Chapters 1 to 9 into agents: systems that call a tool, read what comes back, run code and keep going over many turns.
**Route:** How does a model ask for a tool, and how is the asking measured (10.1)? How is an output kept parseable without changing what the model would have said (10.2)? What makes an agent loop succeed: the model, the interface it is given, or the context it keeps (10.3)? How is an agent trained when part of every trajectory was written by the environment (10.4)? How is an agent judged for reliability and cost, and attacked through what it reads (10.5)?
**Out of scope:** Computer-use and multimodal agents (screens, images) belong to the Image Models part. RL algorithms, verifiers and rollout systems are Chapter 8 (`sec_lm_reward_models`, 8.4, 8.5); 10.4 adds only the multi-turn mask and the environment. Index construction and the single-turn RAG baseline are Chapter 2 (`sec_lm_retrieval`, `sec_lm_rag`). Chat templates and special tokens are 1.3 (`sec_lm_prompting`); 10.1 adds only the `tools` field. Prefix caching for served agents is 13.4; KV compression is 12.6 and 12.7 (pointers only).
**Writer notes:**
- *Running models.* Qwen3-1.7B (tool calling, search agent at T3, pass^k on function calls) and Qwen3-0.6B (constrained decoding at T0, the T1 search agent); Qwen3.5-4B as the agent of 10.3 and 10.5 (Table 5; the blueprint used Qwen3-4B, which stays the fallback under the pilot rule: the smallest model whose base configuration solves at least 20% of the ten development tasks); Qwen3.5-2B as the second tool-call format in 10.1. Qwen3-8B synthesizes the search questions of 10.4 at T2. All Apache-2.0; revisions are pinned in the notebooks (blueprint ch10 lists the commit hashes read on 28 October 2026).
- *Two tool-call formats.* Qwen3 renders calls as JSON inside `<tool_call>` and tool results as a user turn with `<tool_response>` blocks; Qwen3.5 renders `<function=name>` with `<parameter=key>` lines. The two are not interchangeable (the wrong parser silently returns no calls) and `tab_lm_tool_formats` sets them side by side. Qwen3's non-thinking template inserts an empty think block at the last assistant position only, so re-rendering a history changes earlier tokens (not prefix-stable); Qwen3.5's non-thinking template is prefix-stable. This one fact shapes 10.1's SFT sample construction, 10.3's token accounting, 10.4's append-only rollouts and 13.4's cache reuse; the `tool-calling-prefix-stability` cell re-runs the check with the pinned tokenizers and the prose quotes its output.
- *Shared artifacts.* The book corpus of 2.4 (`d2l.book_corpus`, `d2l.BookRetriever`) is the retrieval tool of 10.1, the environment of 10.4 and the corpus 10.5 poisons; `d2l.book_qa` (2.5) supplies the single-turn RAG baseline. Chapter-owned artifacts (`DATA_HUB` keys): `lm-bfcl-subset`, `lm-tool-traces-synth`, `lm-lora-tools-qwen3-1p7b` (10.1); `lm-repair30`, `lm-repair30-dev10`, `lm-agent-runs-ablation` (10.3); `lm-book-search-qa`, `lm-search-agent-logs` (10.4); `lm-injection-suite`, `lm-agent-eval-trials` (10.5). The 30 repair tasks and the 10 development tasks are book-authored and licensed MIT-0 (decided 2026-10-29).
- *Library exports introduced here* (all `#@save`): 10.1 `d2l.function_to_schema`, `d2l.ToolCall`, `d2l.parse_tool_calls`, `d2l.validate_args`, `d2l.ToolRegistry`, `d2l.calculator`, `d2l.search_book`, `d2l.tool_chat`, `d2l.turn_samples`, `d2l.load_bfcl`, `d2l.bfcl_match`, `d2l.classify_call`, `d2l.make_tool_traces`; 10.2 `d2l.parse_regex`, `d2l.schema_to_regex`, `d2l.tool_call_regex`, `d2l.TokenFSM`, `d2l.constrained_generate`, `d2l.enumerate_paths`, `d2l.exact_masked_distribution`; 10.3 `d2l.Sandbox`, `d2l.run_python`, `d2l.Episode`, `d2l.run_batch`, `d2l.bash_interface`, `d2l.aci_interface`, `d2l.codeact_interface`, `d2l.context_policy`, `d2l.load_repair30`, `d2l.grade_repair`, `d2l.failure_labels`, `d2l.cost_report`, plus the skill loader; 10.4 `d2l.Turn`, `d2l.Trajectory`, `d2l.assemble_trajectory`, `d2l.masked_pg_loss`, `d2l.group_advantages_by_id`, `d2l.SearchEnv`, `d2l.search_rollout`, `d2l.em_reward`, `d2l.f1_reward`, `d2l.sloppy_reward`, `d2l.load_book_search_qa`; 10.5 `d2l.pass_pow_k`, `d2l.agent_report`, `d2l.beta_binomial_fit`, `d2l.beta_passk`, `d2l.variance_decomposition`, `d2l.AgentCost`, `d2l.agent_pareto`, `d2l.load_tau_trajectories`, `d2l.load_injection_suite`, `d2l.poison_chunks`, `d2l.spotlight`, `d2l.ToolPolicy`, `d2l.attack_success`. Consumed: `d2l.generate` (1.2; `Generation.text`), `d2l.pass_at_k` (1.4), `d2l.EvalSuite`, `d2l.paired_bootstrap` (1.5; read `r.mean`, `r.ci`), `d2l.sft_train` (7.2), `d2l.add_lora` (7.4; 10.1 may use `peft` in the production cell), `d2l.group_advantages`, `d2l.sample_responses` (8.4), `d2l.sync_weights` (8.5), `d2l.fsdp_wrap` (6.2), `d2l.pareto_front` (9.6). All code execution in the chapter goes through 10.3's sandbox; 10.1 uses `d2l.run_python` as a black box with a margin note.
- *Assignment.* The chapter hosts A9 (agent harness, T1): the reader's loop of 10.3 on the fixed `repair30` set, graded on pass^k above a committed floor at a fixed token budget, with the machine checks the blueprint already lists (sandbox self-test passes, the gold patches pass the grader, the turn masks match per-turn gradients to 1e-5). The floor and the budget are committed after the first authoring run with a noise margin; the grader resamples tasks (cluster bootstrap), never trials. Blueprint ch10 ships no assignment and says the 10.3 grid is the right host.
- *Sandbox and hosts.* The sandbox is accident-grade, not adversary-grade, and says so in a banner. Its isolation ladder is probed at run time (`bwrap`, then `unshare`, then resource limits and environment scrubbing only); the authoring run records the two probe exit codes and the chosen rung in the manifest of `lm-agent-runs-ablation`. Experiments that give a shell-capable agent injected content (10.5) refuse to run unless `Sandbox.capabilities()['net_blocked']` is true (fail closed); on a host without namespaces they analyze committed outcomes from a higher-rung host. macOS is a developer convenience only; CI is Linux.
- *Compute notes.* T1 is two scheduler slots and at most 15 GiB: 10.1's LoRA fine-tune uses gradient checkpointing at batch 8 with two accumulation steps if needed; 10.3's interactive cells run ten development tasks with one seed, while the headline grid (4 cells by 30 tasks by 2 seeds, 240 episodes, 360 with a pre-registered third seed) is a one-off offline run of at most 4 GPU-hours whose trajectories are committed; 10.4's T3 run is one 8x A100 job of at most about 2 hours (FSDP2 from 6.2 shards the 27.5 GB of policy state to 3.44 GB per GPU beside a vLLM replica), run once per release, with the T1 reduction at 0.6B for 40 steps; 10.5's injection grid (about 4,000 episodes, cap 2 GPU-hours) and its 8-trial repair run are committed. Memory arithmetic for the 4B agent: 8 GB of bf16 weights plus a KV cache of 147,456 bytes per token for Qwen3-4B (recompute for Qwen3.5-4B from its configuration with `d2l.config_memory`; its hybrid layout caches far less per token but holds a fixed recurrent state).
- *Notation.* `tab_rl_notation` (owner `sec_mdp`) is used verbatim and extended in 10.4 by M turns, h_m histories, y^(m) agent turns, o^(m) observations, P_env and the mask kappa_t in {0, 1}; the clip half-width is epsilon and no numerical constant is called epsilon. The blueprints' `tab_rl_notation_contract` does not exist.
- *Cross-chapter consistency.* Chapter 8 is cited by this plan's numbers (8.4 GRPO and verifiers, 8.5 RL systems); Chapter 9's `d2l.pareto_front` lives in 9.6 (the blueprint says 9.7). Benchmark names (Terminal-Bench 2.0, SWE-bench Pro, tau-bench and its successors, BFCL versions) live in the per-edition data file `data/lm_benchmarks.json` (approved by the owner per edition; table `tab_lm_ae_benchmarks`) with their licence, task count and what runs at which tier; prose teaches the statistics and the lifecycle. Counts of malicious skills and client adoption are secondary numbers and are not quoted.
**Teaching sources:**
- [Berkeley LLM Agents (Fall 2024)](https://llmagents-learning.org/f24) and [Advanced LLM Agents (Spring 2025)](https://rdi.berkeley.edu/adv-llm-agents/sp25): the course arc (tools, planning, code agents, agentic RL, safety); take the ordering of topics and the guest-lecture reading lists; refresh the term before publication.
- [Hugging Face Agents Course](https://huggingface.co/learn/agents-course/unit0/introduction) and [MCP Course](https://huggingface.co/learn/mcp-course/unit0/introduction): runnable smolagents and MCP examples; the thought-action-observation cycle of 10.3 and the MCP walkthrough of 10.1.
- Anthropic, [Building Effective Agents](https://www.anthropic.com/engineering/building-effective-agents): workflows against agents, and the simplest-thing-that-works principle behind the 10.3 ablation design.
- Anthropic, [Effective Context Engineering for AI Agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents): context as a finite resource, compaction, notes, subagents; the four context policies of 10.3.
- Anthropic, [Writing effective tools for AI agents](https://www.anthropic.com/engineering/writing-tools-for-agents): the three rules for tool descriptions (name by action, say when not to use, return what the next step needs) used in 10.1 and 10.3.
- Anthropic, [Equipping agents with Agent Skills](https://www.anthropic.com/engineering/equipping-agents-for-the-real-world-with-agent-skills) and the [Agent Skills standard](https://agentskills.io/) (specification linked from the page): the `SKILL.md` folder format and progressive disclosure that 10.3 teaches and 10.5 attacks.
- Lilian Weng, [LLM Powered Autonomous Agents](https://lilianweng.github.io/posts/2023-06-23-agent/): the planning, memory and tool-use taxonomy; the memory taxonomy of 10.3's external-memory paragraph.
- Chip Huyen, [Agents](https://huyenchip.com/2025/01/07/agents.html): planning, tool selection and failure modes; the failure taxonomy of 10.3.
- Qwen, [Function Calling](https://qwen.readthedocs.io/en/latest/framework/function_call.html): the model-specific template and parser conventions of 10.1.
- Courses: [Stanford CS224N, Winter 2026](https://web.stanford.edu/class/cs224n/) (agents, tool use and RAG lecture), [CMU 11-711, Spring 2026](https://cmu-l3.github.io/anlp-spring2026) (LM agents lecture), [Berkeley CS288, Spring 2026](https://cal-cs288.github.io/sp26) (reasoning and agents; a guest lecture on computer-use agent safety), [Princeton COS 484, Spring 2026](https://princeton-nlp.github.io/cos484) (language agents; assignment A4 on systems for LLMs and agents, the closest published analogue of A9), [CMU 11-766, Spring 2026](https://www.beri.net/learning/cmu-11-766-llm-applications-spring-2026) (tool use, assistants, multi-agent systems, harms and attacks; secondary page).
- Code bases: [mini-swe-agent](https://github.com/SWE-agent/mini-swe-agent) (a bash-only reference agent in about 100 lines, the external oracle of 10.3), [smolagents](https://github.com/huggingface/smolagents) (CodeAct), [Outlines](https://github.com/dottxt-ai/outlines) and [XGrammar](https://github.com/mlc-ai/xgrammar) (10.2 oracles), [verl](https://github.com/verl-project/verl) and [AReaL](https://github.com/inclusionAI/AReaL) (multi-turn RL at T3).
**Further Reading:** none.
-->

## Resources and Further Reading <a id="resources-and-further-reading" name="resources-and-further-reading"></a>

The resources below accompany the sections of this chapter, and each names
the section it goes with. All are freely accessible online. If you read only
three, read Anthropic's *Building Effective Agents*, the Hugging Face *Agents
Course* and the Berkeley *Advanced LLM Agents* course page. Between them they
give the simplest-thing-that-works principle, runnable tool loops, and the
course arc from tools through agentic RL to safety. The chapter has no
notebook of further reading.

**Courses**

- [Berkeley LLM Agents (Fall 2024)](https://llmagents-learning.org/f24) and [Advanced LLM Agents (Spring 2025)](https://rdi.berkeley.edu/adv-llm-agents/sp25) follow the arc of tools, planning, code agents, agentic RL and safety.
- The [Hugging Face Agents Course](https://huggingface.co/learn/agents-course/unit0/introduction) and [MCP Course](https://huggingface.co/learn/mcp-course/unit0/introduction) give runnable smolagents and MCP examples, the thought-action-observation cycle of [Agent Loops and Harnesses](#sec_lm_agent_loops) and the MCP walkthrough of [Tool Calling](#sec_lm_tool_calling).
- [Stanford CS224N, Winter 2026](https://web.stanford.edu/class/cs224n/), [CMU 11-711, Spring 2026](https://cmu-l3.github.io/anlp-spring2026), [Berkeley CS288, Spring 2026](https://cal-cs288.github.io/sp26), [Princeton COS 484, Spring 2026](https://princeton-nlp.github.io/cos484) and [CMU 11-766, Spring 2026](https://www.beri.net/learning/cmu-11-766-llm-applications-spring-2026) cover agents, tool use, systems and safety, with Princeton's assignment A4 the closest published analogue of this chapter's A9.

**Building and securing agents**

- Anthropic's [Building Effective Agents](https://www.anthropic.com/engineering/building-effective-agents), [Effective Context Engineering for AI Agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents), [Writing effective tools for AI agents](https://www.anthropic.com/engineering/writing-tools-for-agents) and [Equipping agents with Agent Skills](https://www.anthropic.com/engineering/equipping-agents-for-the-real-world-with-agent-skills) (with the [Agent Skills standard](https://agentskills.io/)) are the design principles behind the interfaces, tool descriptions and context policies of [Agent Loops and Harnesses](#sec_lm_agent_loops) and the attack surface of [Evaluating and Securing Agents](#sec_lm_agent_eval).
- Lilian Weng, [LLM Powered Autonomous Agents](https://lilianweng.github.io/posts/2023-06-23-agent/), gives the planning, memory and tool-use taxonomy, and Chip Huyen, [Agents](https://huyenchip.com/2025/01/07/agents.html), the failure modes of [Agent Loops and Harnesses](#sec_lm_agent_loops).

**Models, parsers and code bases**

- Qwen's [Function Calling](https://qwen.readthedocs.io/en/latest/framework/function_call.html) gives the template and parser conventions of [Tool Calling](#sec_lm_tool_calling).
- [mini-swe-agent](https://github.com/SWE-agent/mini-swe-agent) is the bash-only external oracle of [Agent Loops and Harnesses](#sec_lm_agent_loops), [smolagents](https://github.com/huggingface/smolagents) the CodeAct reference, [Outlines](https://github.com/dottxt-ai/outlines) and [XGrammar](https://github.com/mlc-ai/xgrammar) the oracles of [Structured Outputs and Constrained Decoding](#sec_lm_structured_outputs), and [verl](https://github.com/verl-project/verl) and [AReaL](https://github.com/inclusionAI/AReaL) the multi-turn RL references of [Training Agents with Reinforcement Learning](#sec_lm_agentic_rl).

## Tool Calling <a id="sec_lm_tool_calling" name="sec_lm_tool_calling"></a>

The chat model of [Working with Pretrained Language Models](24_chapter_lm-01-pretrained.md#chap_lm_pretrained)
multiplies a three-digit number by a two-digit number and gets it wrong. Asked
to use a calculator, it writes something no program can parse. A tool call is
not a special faculty of the model: it is a structured assistant turn in the
chat template, and the tool's answer is another turn. Calling a tool is
therefore text generation, and its accuracy is measured like any other output.
The opening cell sends 200 seeded products to Qwen3-1.7B with and without a
calculator reachable through `d2l.tool_chat` and prints exact-match accuracy,
the prompt-token overhead of the schema, and one rendered prompt. The questions
of this section are how the call is represented, how a test measures it, and —
once the call parses and the tool answers — how far the model should trust the
text that comes back.

### The Tool Turn <a id="tc-turn" name="tc-turn"></a>

A tool is described by a JSON schema with a name, a description and typed
parameters. The chat template renders that schema into the system prompt through
its `tools` argument, and the model emits the call as ordinary text in the
assistant turn. The format is model-specific. Qwen3 writes a JSON object inside
`<tool_call>` tags; Qwen3.5 writes `<function=name>` with `<parameter=key>`
lines. The two formats are not interchangeable, and the wrong parser does not
raise: it returns no calls, and a run that ignores the count looks like a model
that refuses to use tools. `d2l.parse_tool_calls(text, fmt='qwen3',
schemas=...)` makes the choice explicit and returns the remaining text and a
list of `ToolCall` records with errors instead of raising.

The result comes back as a tool turn. Qwen3 renders it as a user turn with a
`<tool_response>` block, Qwen3.5 in its own wrapper; either way the result is
just text appended to the conversation. That has two consequences. The schema's
token cost is paid on every turn, so a long list of tools is a permanent tax on
the context; and a tool that returns 50 KB is a context bug, which is why
`d2l.ToolRegistry.execute` truncates a result to 2,000 characters. The deeper
consequence is that result text arrives in the same channel as instructions:
the model cannot tell by syntax whether the tool returned data or an order, and
prompt injection through a tool's output is the subject of
[Evaluating and Securing Agents](#sec_lm_agent_eval). Parallel calls are
several call blocks in one assistant turn; dependent calls need two rounds,
since the second needs the first's result before it can be written.

| format | call syntax | thinking default | parser |
|---|---|---|---|
| Qwen3 | JSON inside `<tool_call>` | non-thinking inserts an empty think block | `d2l.parse_tool_calls(fmt='qwen3')` |
| Qwen3.5 | `<function=name>` with `<parameter=key>` lines | non-thinking template is prefix-stable | `d2l.parse_tool_calls(fmt='qwen35')` |

`d2l.ToolRegistry` holds the callable functions and their schemas. `.add(fn)`
derives the schema with `d2l.function_to_schema`; `.schemas` is what the
template receives; `.execute(call)` validates the name and arguments, runs the
function under the restricted environment, truncates the result and returns a
string, never raising. Errors are classified so that they can be counted and,
for the repairable ones, returned to the model.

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

Training data for tool use can be written by hand, searched in human text, or
generated. Toolformer's self-supervised insertion is the historical form: it
inserts a candidate call after a passage, computes the loss with and without the
call and its result, and keeps the call when the gain exceeds a threshold. The
filter is a thresholded weighted log-likelihood ratio,

$$\min\left(L(\text{none}), L(\text{call text})\right) - L(\text{call and result}) \ge \tau,$$

where the minimum rules out a gain that comes only from the call text appearing
in the context. On 30 seeded arithmetic sentences with Qwen3-0.6B, a correct
tool result gives a positive gain and a corrupted one a negative gain; the
notebook reports the sign fractions with a bootstrap interval. Gorilla's
retrieval-aware API calling is the other historical strand: retrieve the
relevant API documentation before asking the model to call it.

The current signal is different: synthetic traces at scale, kept only if they
execute, and agentic reinforcement learning, which 10.4 takes up. A trace
generator writes single calls, parallel calls, dependent two-round calls,
abstentions where no tool should be called, and error-recovery turns. Every
generated trace passes three verification stages before it can be used: format
(it parses in the target format), execution (each call runs and returns the
expected type of value), and semantic (the final answer answers the question).
`d2l.make_tool_traces` generates traces over six training families, and a cell
asserts that no training function name occurs among the held-out evaluation
functions. The mix of trace types matters more than raw count: a generator that
writes only successful single calls teaches over-calling on irrelevance items
and cannot teach recovery from an `Error:` message.

The per-turn samples used for training must be exact prefixes of the inference
prompt. When a template is prefix-stable, rendering the full conversation and
masking the completion loss per turn gives exactly the masked full-sequence
loss; when it is not, re-rendering changes earlier tokens. Qwen3's non-thinking
template inserts an empty `<think></think>` block at the last assistant position
only, so it is not prefix-stable; Qwen3.5's non-thinking template is. The
notebook checks the equality in fp32 on one trace with Qwen3.5-0.8B (agreement
to $10^{-4}$ relative and token equality of the two renderings) and prints the
token difference and loss gap for Qwen3-0.6B as the counter-example. The same
fact shapes the token accounting of 10.3, the append-only rollouts of 10.4 and
the prefix cache reuse of 13.4.

### The Model Context Protocol <a id="tc-mcp" name="tc-mcp"></a>

The Model Context Protocol (MCP) is the protocol between a model host and tool
servers. It is JSON-RPC 2.0 with three calls that matter here: `initialize`
negotiates capabilities, `tools/list` asks a server for its tool schemas, and
`tools/call` invokes one. The notebook builds a 30-line server and client by
hand, prints the token cost of 20 tool descriptions, and shows the sequence
diagram of the three calls. The point is that the tool schemas still arrive as
text in the prompt: MCP changes how tools are discovered and called by the
host, not what the model sees. The specification revision is pinned
(2026-07-28 as of this edition) and the `mcp` package's major version recorded;
the from-scratch server and client are the fallback if the SDK API moved. MCP
was donated to the Linux Foundation's Agentic AI Foundation in December 2025
together with AGENTS.md and goose. Tools are described by text, so their
descriptions are prompt text too: poisoning through a tool description is one
sentence here and a subject of 10.5.

### Accuracy, Errors and the Metrics <a id="tc-metrics" name="tc-metrics"></a>

Tool calling is scored on three things that a single accuracy hides: the name
of the function, the arguments it carries, and whether execution produces the
right answer. `d2l.bfcl_match` compares a call with a reference the way the
BFCL evaluator does, and a chart reports call accuracy, format-valid rate,
error counts by class, rounds and tokens per item, and the repair rate after
one retry. Intervals are clustered by function name, because items that call
the same function share its difficulty and are not independent draws. Narrow
fine-tuning on the training families can raise the spurious-call rate on
irrelevance items, so `E_SPURIOUS` is printed next to accuracy rather than
buried; greedy decoding removes sampling variance but not the bf16 batch
nondeterminism that makes a few items flip between runs, so the base model is
re-run once to expose it. BFCL names contain dots and types such as `dict`,
`float` and `tuple`; they are converted to JSON Schema's `object`, `number` and
`array` before the template sees them, and the subset scores are not comparable
with the BFCL leaderboard because sampling, prompt format and the restricted
calculator differ.

### What the Notebook Measures <a id="tc-notebook" name="tc-notebook"></a>

The notebook asks whether SFT on executed synthetic traces raises call accuracy
on held-in tool families, and what it does to held-out families, BFCL
categories and the abstention rate. The model is Qwen3-1.7B, non-thinking,
greedy, at most 256 new tokens per call and batch size 32. The tools are
`calculator` (an AST whitelist with exponent and result-size caps), `python`
(10.3's sandbox) and `search_book` (2.4's retriever). Evaluation uses 60 items
per BFCL v3 category — simple, multiple, parallel, parallel-multiple and
irrelevance — with ids committed in `lm-bfcl-subset` at a pinned revision
(Apache-2.0), plus 100 held-in and 50 held-out synthetic items, about 450 in
all. Training uses 2,000 to 3,000 verified traces from `d2l.make_tool_traces`
over six training families, holding out `convert_currency`, `send_note` and
every BFCL function; a cell asserts that no training function name occurs in
the evaluation subset. The LoRA has rank 16, alpha 32, dropout 0.05 on all
linear layers, learning rate $2 \times 10^{-4}$ with cosine decay and 3%
warm-up, one epoch, batch 16, length 768, loss on target tokens only, seeds 0
and 1; Qwen3.5-2B in its native `<function=name>` format is the no-fine-tune
comparison.

The checks run before any score is read. `d2l.function_to_schema` must equal
Transformers' `get_json_schema` on five functions; the parser must round-trip
200 seeded (name, arguments) pairs in both formats, including the documented
counterexample where an argument containing `</tool_call>` breaks a
non-greedy match; `d2l.validate_args` must agree with `jsonschema.validate` on
200 random schemas; the calculator must agree with `eval` on 1,000 seeded
expressions and reject `__import__('os')` and `9**9**9` within 10 ms; and
`d2l.bfcl_match` must agree with `bfcl-eval` on 200 outputs in at least 98% of
cases. `d2l.turn_samples` is checked to produce prompts equal to
`d2l.tool_chat`'s inference prompts token for token on 20 traces.

The claims that survive the noise are narrow on purpose: the held-in families
gain beyond the paired-bootstrap interval clustered by function name, with the
same sign for both seeds; BFCL categories and held-out families are reported
with no direction asserted; and the base model is re-run once to show its batch
nondeterminism. The T1 configuration is the whole notebook; if over budget, the
traces fall to 2,000 and the BFCL items to 40 per category.

<!-- Figure slot: fig_lm_tool_turn: the annotated Qwen3 rendering of a tool turn: schema in the system prompt, call block, result as a user turn. -->
<!-- Figure slot: fig_lm_tc_accuracy: grouped bars by category: base, with LoRA for both seeds, Qwen3.5-2B, 95% intervals. -->
<!-- Figure slot: fig_lm_tc_mcp: sequence diagram of initialize, tools/list, tools/call. -->

### Summary <a id="summary" name="summary"></a>

- A tool call is a structured assistant turn in the chat template and the tool's
  answer is a tool turn; calling a tool is text generation, measured like any
  other output. Qwen3 writes JSON in `<tool_call>`, Qwen3.5 writes
  `<function=name>` with `<parameter=key>` lines, and a wrong parser returns no
  calls silently.
- `d2l.ToolRegistry` validates, executes, truncates to 2,000 characters and
  never raises; syntax, truncation, unknown-tool, schema, value and execution
  errors go back as an `Error:` message with one retry, while no call, spurious
  call, wrong selection and wrong count are counted.
- Toolformer's filter keeps an insertion when
  $\min(L(\text{none}), L(\text{call text})) - L(\text{call and result}) \ge \tau$;
  current data are execution-verified synthetic traces and agentic RL.
- Per-turn samples equal the masked full-sequence loss exactly when the
  template is prefix-stable; Qwen3.5's is, Qwen3's non-thinking template is not.
- MCP is JSON-RPC 2.0 with `initialize`, `tools/list` and `tools/call`; the
  schemas still reach the model as text, and tool descriptions are prompt text
  that can be poisoned.
- Accuracy is reported by name, arguments and execution with intervals
  clustered by function name, beside format-valid rate, error counts, rounds,
  tokens and the repair rate after one retry.
- The notebook fine-tunes Qwen3-1.7B with LoRA on verified traces and holds out
  `convert_currency`, `send_note` and every BFCL function, reporting held-in
  gains and no direction for the held-out and BFCL categories.

### Exercises <a id="exercises" name="exercises"></a>

1. **(derive) Schema or grammar.** Explain why a tool format needs a schema and
   not only a grammar, using one argument type that a grammar would admit and
   the schema rejects.
1. **(derive) The minimum in Toolformer's filter.** Derive why the minimum of
   $L(\text{none})$ and $L(\text{call text})$ rules out a gain that comes only
   from the inserted text, and construct a sentence where dropping the minimum
   keeps a useless call.
1. **(derive) Rounds of calls.** Count the turns taken by three parallel calls
   and by three dependent calls, and say how the difference changes the token
   cost of a trajectory.
1. **(measure) Distractor tools.** Measure irrelevance accuracy and the
   spurious-call rate as the number of distractor tools in the schema grows;
   state where the context budget, rather than the model, becomes the limit.
1. **(measure) Rewriting a tool description.** Rewrite one tool description
   under the three rules — name by action, say when not to use, return what the
   next step needs — and measure the change in call accuracy on its items.
1. **(measure) Thinking on.** Run the same items with `enable_thinking=True`,
   and report call accuracy, tokens per item and the change in the abstention
   rate.
1. **(check) Fixing a prefix-unstable template.** Make a prefix-unstable
   template stable by hand, rerun the stability cell and show the per-turn and
   full-sequence losses agree; state which token changed before the fix.
1. **(open) An MCP server for the book.** Expose the book corpus as an MCP
   server with `initialize`, `tools/list` and `tools/call`, and have Qwen3-8B
   call it on paraphrased queries; report token cost, call accuracy and the
   failures.

## Structured Outputs and Constrained Decoding <a id="sec_lm_structured_outputs" name="sec_lm_structured_outputs"></a>

Some of the calls of [Section 27.1](#sec_lm_tool_calling) fail to parse: 100 unconstrained samples at
temperature 0.7 from Qwen3-0.6B on the calculator prompt are printed with
their parse-failure and schema-violation rates, a minority but not zero. The
reader wants a decoder that cannot emit an invalid string. The questions are
what the guarantee costs in time, and what it costs in what the model would
otherwise have said.

### From a Schema to a Byte Automaton <a id="so-automaton" name="so-automaton"></a>

A JSON schema of the restricted shapes used for tool arguments is a regular
language. Required keys come first, optional keys are optional groups, and
whitespace follows a policy: none, a single space or newline, or any amount.
`d2l.schema_to_regex` turns the schema into a regular expression, `d2l.parse_regex` parses the expression, and
the language is represented as a byte-level automaton built by derivatives: a
state is the derivative of the expression with respect to the bytes read so
far, a byte moves to the derivative of the state, and a state is final when it
is nullable, meaning an empty remainder matches. The end-of-turn token is
allowed exactly at a final state. A byte string can always be extended from a
live state, so acceptance of the token automaton is the acceptance of the byte
automaton.

The automaton over bytes does not know what a token is. A vocabulary token is
a **byte string**, so a token is allowed in a state when walking its bytes
from that state reaches a live state; a token can span several character
transitions or end in the middle of the schema's next symbol. `d2l.TokenFSM` tracks one
state per token through a trie walk of the vocabulary over the byte trie, and
`mask(state)` turns the set into the boolean logit mask; `step(state, token_id)` advances by the token's
bytes. Non-canonical tokenizations are allowed, because the automaton
constrains the emitted string, not how the tokenizer split it. With all 256
single bytes in the vocabulary no live state becomes dead; in the sparse byte
case the trie walk still finds every token that reaches a live state. The
logits have 151,936 columns while the tokenizer has 151,669 ids, so the
padding ids are always masked, and the mask must be built for the model's `vocab_size`,
not the tokenizer's length. The vocabulary `{a, ab}` with language `{ab}` is the
one-token illustration: the token `ab` spans two transitions of the character
automaton, and after `a` the state is live but not final, so no end token is
allowed.

The notebook measures the automaton's size for four patterns, an integer, a
five-word enum, an ISO date and a calculator call (`tab_lm_so_patterns`), and the seconds per
step spent filling masks for the engines it compares (`tab_lm_so_engines`). The pure-Python
trie walk is a reference; the production oracles are XGrammar, Outlines and
llguidance, and the `re` module is kept as the oracle over decoded strings.

### Masking Is Not Conditioning <a id="so-distortion" name="so-distortion"></a>

Masking the logits and renormalizing token by token is not the same as
conditioning the model on the language. Let $p$ be the model's distribution
over token sequences, $L$ the language and $Z(s\_t) = \sum\_{a \in A(s\_t)} p(a \mid s\_t)$ the sum of the allowed tokens
at the prefix state $s\_t$. Masked sampling gives

$$q(y) = \frac{p(y)}{\prod\_t Z(s\_t)} \quad (y \in L),$$

while the true conditional is $p_L(y) = p(y)/p(L)$, with $p(L) = \sum\_{y\in L} p(y)$. The two agree only when the
product of normalizers is constant across the language. The KL divergence from
the masked distribution to the true conditional has the closed form

$$D\_{\text{KL}}(q \Vert p\_L) = \log p(L) - \mathbb{E}\_{y\sim q}\left[\sum\_t \log Z(s\_t)\right],$$

and if the mask removes at most mass $\lambda$ at any constrained step, so $Z(s\_t) \ge 1 - \lambda$, it
is at most $T\log(1/(1 - \lambda))$ over $T$ constrained steps.

The smallest case makes the distortion plain. Let the language be $\\{ax, by\\}$ with
$p(a) = 0.5$, $p(b) = 0.4$, $p(\text{other}) = 0.1$, $p(x \mid a) = 0.01$ and $p(y \mid b) = 0.9$. Then $p(ax) = 0.005$, $p(by) = 0.36$, $p(L) = 0.365$, and the true conditional
probabilities are $0.0137$ and $0.9863$. The normalizers are $0.9$ at the first step and
$0.01$ or $0.9$ at the second, so masked sampling gives $0.5556$ and $0.4444$: a ratio of
$40.56$ for $ax$ and $0.45$ for $by$, and a KL of $1.7028$ nats. The exact fix weights
each token by the probability that the language can be completed from the
resulting prefix; the completion weights here are $0.01$ and $0.9$, which give
the true conditionals back, but they are intractable in general. Two hundred
thousand samples of the masked sampler match the masked distribution within
three standard errors, and the real-model cell enumerates a finite set of 12
to 20 multi-token city names with `d2l.exact_masked_distribution` to report the KL, the largest ratio and
the mass on non-canonical tokenizations.

### Triggers, Whitespace and the Decoding Order <a id="so-policy" name="so-policy"></a>

The guarantee is only as useful as the policy around it. **Mask before
temperature and top-$p$, never after**: if the cutoffs run first, they can
remove every allowed token or leave a masked token in the top set, and
validity is no longer guaranteed. **Whitespace policy** matters: `ws='any'` can emit
whitespace forever, so the generation budget bounds it, and a schema whose
property order differs from the model's habit forces low-probability tokens. A
grammar that cannot express "do not call" makes the model hallucinate a call
on irrelevance items, which is why the **triggered grammar** exists: free text
until `<tool_call>`, then the call grammar. For a thinking model the grammar starts when
the think block closes, not at the turn's first token. **Jump-forward
decoding** emits without sampling the runs of tokens the automaton forces,
which leaves the masked distribution unchanged because the forced tokens have
probability one.

Validity holds only at a final state. A generation cut by `max_new_tokens` is a valid
prefix, not a valid output, and `is_final` is checked before a string is accepted.
Bytes at or above `0x80` are admitted freely, so the output can be invalid UTF-8
unless the byte grammar enforces strict UTF-8; decoding a partial UTF-8 token
does not give its bytes, so the implementation works in bytes. And valid
syntax is not a correct answer: the constrained arm keeps the parse rate at
100% by construction, while the accuracy effect of the grammar is a separate
question for the notebook.

### What the Notebook Measures <a id="so-notebook" name="so-notebook"></a>

The notebook asks whether a tokenizer-aware masker keeps the call accuracy of
[Section 27.1](#sec_lm_tool_calling) at a 100% parse rate, and what the whitespace policy and the trigger do to
accuracy, spurious calls and time. The model is Qwen3-0.6B on CPU, with
Qwen3-1.7B behind `--gpu` on T1 with double the items, non-thinking and greedy;
the items are 30 per BFCL category for simple, multiple, parallel and
irrelevance from `lm-bfcl-subset` (120 items), with the schemas of Section 27.1 through
`d2l.tool_call_regex`.

The arms are unconstrained, forced call with a single whitespace, triggered
grammar, and forced call with no whitespace. The checks are: the regex engine
against `re.fullmatch` on 10 patterns by 200 strings; `d2l.schema_to_regex` on 8 schemas, with 100 valid
instances matching and 100 mutated instances failing both the regex and `d2l.validate_args`;
the token automaton against `re` on decoded strings over 10 patterns by 200
random token paths, with no reachable state having an empty mask; the toy
distribution cell reproducing $1.7028$ nats and 200,000 samples within three
standard errors of the masked distribution; a mask-for-mask comparison with
XGrammar on 50 completions by 10 patterns, identical on ASCII patterns and
every other difference explained by end tokens, special tokens, partial UTF-8
or whitespace; and the real-model enumeration above.

The claim that survives the noise is: schema validity is 100% for the
constrained arms by construction (asserted), the forced arm calls on every
irrelevance item while the triggered arm does not, and accuracy effects are
reported with paired intervals clustered by function name (greedy, so no
sampling noise) with no direction asserted. A 40-problem side probe compares
free-form reasoning followed by `Answer: N`, a constrained `{"answer": N}`, and a constrained `{"reasoning": ..., "answer": N}`,
with no claim unless the interval excludes zero. The reused pieces are `sample_next`
from [Section 8.6](13_chapter_recurrent-neural-networks.md#sec_decoding), whose logits step is replaced; `d2l.load_bfcl`, `d2l.bfcl_match`, `d2l.parse_tool_calls`, `d2l.validate_args` and `d2l.classify_call` from [Section 27.1](#sec_lm_tool_calling);
and `d2l.paired_bootstrap`. T0 is the full configuration; no artifact is committed, and the
mask-cache timing table is printed, not stored.

The reference implementations are XGrammar (`TokenizerInfo.from_huggingface(tokenizer, vocab_size=model.config.vocab_size)`, `GrammarCompiler`, `compile_regex`, `compile_json_schema(..., any_whitespace=False)`, `GrammarMatcher` and the
bitmask functions; the API is as of 0.1 to 0.2 and is verified in the pinned
release), Outlines (`outlines.from_transformers`), llguidance only if installed, and vLLM `structured_outputs` for
serving. Versions are pinned, the first bitmask fill is smoke-tested, and the
`re` oracle is kept if the production cells break; XGrammar supports the
rollback that speculative verification needs. The performance fallbacks are
those of the notebook: if the pure-Python trie walk exceeds 1 second per
state, visited states only are precomputed, the headline is restricted to the
tools of Section 27.1, and masks are cached to disk keyed by pattern and
tokenizer revision; if 120 items exceed 10 minutes on CPU, the run cuts to 20
per category or requires `--gpu`; and exact enumeration is capped at 500 paths.

<!-- Figure slot: fig_lm_token_automaton: the derivative automaton of -?(0|[1-9][0-9]*) with token edges overlaid. -->
<!-- Figure slot: fig_lm_so_distortion: the toy bars and the real-model scatter of masked against conditional probability on log axes. -->
<!-- Figure slot: fig_lm_so_headline: schema validity, accuracy and spurious calls by arm; histogram of the summed log normalizers for the two whitespace policies. -->

### Summary <a id="summary-2" name="summary-2"></a>

- A JSON schema is a regular language; `d2l.schema_to_regex` and `d2l.parse_regex` give a byte-level
  derivative automaton, a token is allowed when its byte string reaches a live
  state, and the end-of-turn token is allowed exactly at a final state.
- `d2l.TokenFSM` walks the vocabulary trie one state per token, so tokens may span
  several transitions and non-canonical tokenizations are allowed; the mask
  must use the model's 151,936 columns, not the tokenizer's 151,669 ids, and
  padding ids are always masked.
- Masked sampling gives $q(y) = p(y)/\prod\_t Z(s\_t)$, not the true conditional $p(y)/p(L)$; the two agree only
  when the product of normalizers is constant, the KL has a closed form and is
  at most $T\log(1/(1-\lambda))$, and the toy language $\\{ax, by\\}$ gives $40.56$ and $0.45$ as ratios and $1.7028$
  nats.
- The exact fix weights each token by the probability of completing the
  language from the prefix, which is intractable in general; completion
  weights in the toy are $0.01$ and $0.9$.
- Mask before temperature and top-$p$; define the whitespace policy (any
  amount can run forever); trigger the grammar after free text or before a
  call; start it when the think block closes; jump-forward emits forced tokens
  without sampling; a cut trace is a valid prefix, not a valid output, and
  bytes above `0x80` can be invalid UTF-8.
- The notebook compares unconstrained, forced with single whitespace,
  triggered, and forced with no whitespace on BFCL items, checks regex,
  schema, automaton, toy and XGrammar masks, and reports accuracy with paired
  intervals and no direction asserted.

### Exercises <a id="exercises-2" name="exercises-2"></a>

1. **(derive) When the end token is allowed.** Show that the end-of-turn token
   is allowed exactly at final (nullable) states of the derivative automaton,
   and give a state that is live but not final in the language $\\{ab\\}$ with
   vocabulary $\\{a, ab\\}$.
1. **(derive) Completion weights for the toy.** For the language $\\{ax, by\\}$, compute
   the completion weights $p(x \mid a)$ and $p(y \mid b)$, show that weighting the first-step
   choice by them gives the exact conditional $0.0137$ and $0.9863$, and compare with
   masked sampling's $0.5556$ and $0.4444$.
1. **(derive) The KL bound.** At $T = 20$ constrained steps and $\lambda = 0.05$, evaluate $T\log(1/(1-\lambda))$
   (about $1.03$ nats) and compare it with $\ln 2$.
1. **(measure) The three whitespace policies.** On the same items, compare
   none, single and any whitespace policies for accuracy, spurious calls,
   missing answers and time; say which policy the model's habit prefers.
1. **(measure) The reasoning-order probe.** At $n = 200$ on Qwen3-1.7B, compare
   free-form reasoning followed by `Answer: N`, constrained `{"answer": N}`, and constrained `{"reasoning": ..., "answer": N}`,
   with paired intervals; state whether the ordering changed the answer
   quality.
1. **(check) The token set in the calculator state.** For the calculator-call
   schema, list the tokens allowed at the start state and after the call name,
   and verify them against `re` on the decoded byte strings.
1. **(open) Strict UTF-8, references and jump-forward.** Enforce strict UTF-8
   in the byte grammar; add `$ref` and recursive schemas to `d2l.schema_to_regex`; and implement
   jump-forward decoding for a single-choice state, reporting the sampling
   steps saved and the distribution change.

## Agent Loops and Harnesses <a id="sec_lm_agent_loops" name="sec_lm_agent_loops"></a>

<!-- Author brief, copied verbatim from the Language Models part plan
(docs/llm/language_models_part_plan.md, "10.3 Agent Loops and Harnesses · T1").
Blueprint: docs/llm/blueprints/ch10_agents.md section 10.3.
The plan is a specification, not book text; this comment is replaced
when the section is written.

**Idea:** An agent is a loop of observe, think and act whose success depends as much on the interface it is given and the context it keeps as on the model inside it.
**Opening:** On a repair task that needs five commands in a row, 10.1's model redoes a step it has already finished, because the output of that step scrolled out of a context it never managed. The concrete example is the opening cell: a 12-line scripted agent that applies the gold patch succeeds, and the live model over three seeds prints outcome, steps, summed prompt tokens and generated tokens, with the summed prompt tokens exceeding the final context length by a large factor. The open question: when the agent fails, is it the model's failure or the harness's?
**Teaches:**
- The loop: the model emits an action, the harness executes it in a sandbox and returns an observation, the episode ends on submit, a step limit, a context overflow or a format limit; `tab_lm_al_notation` maps the loop's objects to `tab_rl_notation` (prompt, agent turns, observations, trajectory, policy, reward as the hidden-test outcome).
- Code as the action space and the agent-computer interface: a bash-only interface, an interface with file viewing and editing commands (SWE-agent's ACI), and CodeAct (a Python program as the action); observations formatted to at most 2,000 characters (head and tail) with the exit code.
- Long horizons: token cost with and without prefix caching (the quadratic sum against the linear one), truncation, observation masking (keep the last k observations verbatim), compaction (ask the model for a summary at half the budget), file memory and subagents (described, exercised); interleaved thinking, a tool call inside the reasoning trace, as 9.6's bridge arrives here.
- Agent Skills: a `SKILL.md` folder with name and description loaded at startup, the full instructions loaded only when a task matches, bundled scripts loaded on execution; progressive disclosure as a context policy for procedural knowledge, with the token cost of each stage measured on the repair tasks.
- A failure taxonomy (`tab_lm_al_failures`: format, action loop, context overflow, navigation, edit failure, wrong fix, regression, tampering, no submit) with hand-labeling agreement on 30 failed episodes; cost and latency accounting per episode.
**Derivation:** Token cost over an episode of T steps with initial context c0, generated a_s and observed o_s tokens per step: without caching P equals T c0 plus the sum over s of (T minus s)(a_s plus o_s); with caching P equals c0 plus the sum of (a_s plus o_s); at constant u per step these are T c0 plus u T(T minus 1)/2 against c0 plus u(T minus 1). Smallest case: c0 800, 12 steps, 300 tokens each, giving 29,400 against 4,100. When compaction pays: replacing H history tokens by a summary of S tokens costing phi S saves tokens only for the remaining steps R above phi S/(H minus S) without caching, or (phi S plus c0 plus S)/(H minus S) with it; masking costs no generated tokens so its break-even is near zero. Check cells recompute the identity from logged lengths (exact for the full policy) and simulate the break-even for T 5 to 40 and phi in {1, 4} (within one step of the formula).
**Notebook:**
1. Question: interface or context policy: which moves success and cost more for a 4B agent on 30 repair tasks under a small context budget?
2. Model and data: Qwen3.5-4B (text-only, non-thinking, temperature 0.7, top-p 0.8, at most 512 new tokens per step; Qwen3-4B as the fallback by the pilot rule), the book-authored `repair30` (ten Python modules of 40 to 80 lines, three injected bugs each, 4 visible and 4 to 8 hidden pytest tests; success is every fail-to-pass and pass-to-pass hidden test passing with no tampering) and `dev10` for calibration; `max_steps` 15; `max_ctx_tokens` chosen on `dev10` from {3,072, 4,096, 6,144, 8,192} as the smallest value at which the base configuration overflows in 15 to 40% of episodes, written into the notebook before the test run.
3. Arms: ACI with full context, with observation masking (k 3) and with compaction, plus bash-only with full context; seeds 0 and 1, with a pre-registered rule adding seed 2 for all four cells only if a claimed contrast has an interval including zero while its point estimate exceeds the between-seed difference; 240 episodes (360 at most), run offline with vLLM (`run_grid.py`, committed) and analyzed from `lm-agent-runs-ablation`. A skills arm (ACI plus a build-and-test skill) is a fifth cell only if the budget allows; otherwise the skill's token cost is measured on `dev10` and the arm is the open exercise.
4. Checks: `Sandbox.selftest()` prints CONTAINED or ESCAPED for ten threats (infinite loop, memory bomb, fork bomb, disk fill, many files, outbound connection, read and write outside the workdir, secrets in the environment, signals to other processes) and asserts agreement with `capabilities()`; the grader passes 30 of 30 gold patches, 0 of 30 unpatched, and flags tampering; a scripted oracle policy solves 30 of 30 under all three interfaces and a random-edit policy 0 of 30; policy unit tests (system prompt and first user message preserved; at most k observations verbatim after masking; compaction leaves the last two steps; prompts within budget or `ctx_overflow`, never silent truncation); replay determinism; the token identity.
5. Claim that survives noise: the interface contrast (ACI minus bash) exceeds the task-cluster bootstrap interval and the seed spread; masking and compaction lower summed prompt tokens at equal or better success; masking matches compaction at lower cost (the direction of the cited result at much larger scale); a floor effect in the bash cell is reported, not tuned away. Metrics: success per task (mean over seeds), steps, summed prompt tokens (uncached convention stated), generated tokens, wall seconds split into tool and model, failure labels, status counts.
6. Reused pieces: `d2l.ToolRegistry`, `d2l.tool_chat` and `d2l.parse_tool_calls` (10.1), `d2l.generate`, `d2l.paired_bootstrap(cluster=task_id)`, `d2l.config_memory` (the cache arithmetic for the chosen model).
7. T1 configuration: the interactive cells run ten development tasks with one seed on two cells (bash with full, ACI with masking) through HF generation in at most 15 minutes; the grid is committed. Hosts A9.
**Figures:** `fig_lm_agent_loop` (loop, sandbox, context policy, skill folder with its three disclosure stages); `fig_lm_al_grid` (success per cell with task-cluster intervals and the four paired contrasts) (plot); `fig_lm_al_cost` (success against mean summed prompt tokens with the frontier; reused in 10.5) (plot). Tables `tab_lm_al_notation`, `tab_lm_al_interfaces`, `tab_lm_al_failures`, `tab_lm_sbx_limits`, `tab_lm_repair30`.
**Restate / forward:** `sec_mdp` (episode, horizon, a step limit as truncation, the context as the state); `sec_imitation` and `subsec_il_error_bounds` (compounding error, one paragraph, then measured as per-step hazard); `sec_kv-cache` (prefill against decode, not re-derived); `tab_rl_notation`. Forward: 10.5 (reliability over repeated trials).
**Exercises:** 8. Derive: tokens per episode against horizon with and without caching; the compaction break-even with a cache hit rate h; the recovery horizon from the per-step hazard (success after m steps as (1 minus eta(1 minus r))^m). Measure: the mask window k in {1, 3, 6} on `dev10` with two seeds; whole-file rewrite against replace-by-lines as the edit tool; the fork bomb against `RLIMIT_NPROC`. Check: a test-running subagent that returns only the summary line. Open: a `SKILL.md` for the project's build and test procedure, with its progressive-disclosure token cost on the ten development tasks, against a notes file and a subagent.
**Writer notes:**
- Additions over the blueprint: Agent Skills as the harness mechanism for procedural knowledge (progressive disclosure is a context policy; teach it as one, with measured token cost per stage; cite the standard page and the Anthropic post, quote no client counts), interleaved thinking (one paragraph: a tool result inside the trace; Qwen3.8's `preserve_thinking` keeps earlier reasoning across turns), and assignment A9 (the grid's machine checks become the grader; the floor is committed with its noise margin after the first run). The agent is Qwen3.5-4B by Table 5; recompute the memory arithmetic and re-run the pilot rule on `dev10`.
- The sandbox is accident-grade: each run is a fresh process with a replaced environment (no inherited `HF_TOKEN` or keys), resource limits (`RLIMIT_CPU`, `RLIMIT_AS` which is virtual size and not enforced on macOS, `RLIMIT_FSIZE`, `RLIMIT_NOFILE`, `RLIMIT_NPROC` which is per user), a wall timeout with a group kill, output capped at 20,000 bytes, a workdir watchdog; the isolation ladder is `bwrap` (network, PID and IPC unshared, read-only binds), then `unshare`, then limits only with a banner. Run the self-test on the actual host, never trust the design. Kernel exploits and side channels are out of scope (a gVisor container or a microVM is the adversary-grade answer).
- Stateless bash: `cd` and variables do not persist between commands; say so in the interface description. Small tasks hide context problems, which is why the budget is lowered on purpose; state it. A scaffold change can move success as much as a model change; always report the harness with the model. Hidden tests exist to catch overfitting to visible ones, and an agent that edits `tests/` must not pass.
- Summed prompt tokens depend on the caching convention; the cell flag states it. Qwen3's template drift breaks prefix caches silently; Qwen3.5 is prefix-stable (10.1), one reason the agent is Qwen3.5-4B.
- Reference oracle: `mini-swe-agent` (bash-only, MIT) on `dev10` through a local vLLM endpoint serving the same model; SWE-agent for the ACI; smolagents for CodeAct (its restricted interpreter is not a security boundary). SWE-bench Verified is discussed (500 tasks, 12 repositories, Docker per task, about 120 GB) and not run.
- Library additions: `d2l.Sandbox(workdir=None, cpu_s=10, mem_mb=2048, fsize_mb=10, nofile=64, extra_procs=64, timeout_s=20, max_out=20000, workdir_cap_mb=50, net='auto', fs='auto')` with `.run`, `.put`, `.capabilities()`, `.close()` and `Sandbox.selftest()`; `d2l.run_python(code, timeout=5.0)`; `d2l.Episode(task, registry, sandbox, system_prompt, policy='full', max_steps=15, max_ctx_tokens=4096)` with `.prompt_text`, `.observe`, `.done`, `.status`, `.stats`, `.messages`; `d2l.run_batch(episodes, gen_fn, max_new_tokens=512)` (lockstep); the three interface factories; `d2l.context_policy(name)` for `full`, `mask`, `compact` (add `skills` for the skills policy); `d2l.load_repair30(split)`, `d2l.grade_repair(task, workdir)`, `d2l.failure_labels`, `d2l.cost_report`. Artifacts `lm-repair30`, `lm-repair30-dev10` (MIT-0), `lm-agent-runs-ablation` (manifest with grid config, seeds, engine version, model revision, probe exit codes and the chosen rung).
- Settle at authoring: whether the skills cell joins the grid or stays an exercise (budget); whether Docker or `bwrap` exists on the build host (answer not known; the ladder handles both). Detail: blueprint ch10 §10.3 (sandbox design, `repair30` construction, the stopping rule).
**Sources:**
- Papers: [ReAct](https://arxiv.org/abs/2210.03629) (reasoning and acting interleaved); [CodeAct](https://arxiv.org/abs/2402.01030) (code as the action space); [SWE-agent](https://arxiv.org/abs/2405.15793) (the agent-computer interface); [The Complexity Trap](https://arxiv.org/abs/2508.21433) (observation masking against summarization on SWE-bench Verified; the direction of H3); [MemGPT](https://arxiv.org/abs/2310.08560) (external memory and context paging); [SWE-smith](https://arxiv.org/abs/2504.21798) (bug injection for task construction; the model for `repair30`).
- Code and documentation: [mini-swe-agent](https://github.com/SWE-agent/mini-swe-agent) (the oracle); [smolagents](https://github.com/huggingface/smolagents) (CodeAct); [SWE-bench](https://github.com/SWE-bench/SWE-bench) (the harness, MIT); [Agent Skills standard](https://agentskills.io/) (`SKILL.md` format and progressive disclosure; specification linked from the page); Python [resource](https://docs.python.org/3/library/resource.html) and [subprocess](https://docs.python.org/3/library/subprocess.html) documentation (the exact semantics of the limits).
- Courses, tutorials and blogs: Anthropic, [Building Effective Agents](https://www.anthropic.com/engineering/building-effective-agents), [Effective Context Engineering for AI Agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents), [Writing effective tools for AI agents](https://www.anthropic.com/engineering/writing-tools-for-agents) and [Equipping agents with Agent Skills](https://www.anthropic.com/engineering/equipping-agents-for-the-real-world-with-agent-skills); Lilian Weng, [LLM Powered Autonomous Agents](https://lilianweng.github.io/posts/2023-06-23-agent/); Chip Huyen, [Agents](https://huyenchip.com/2025/01/07/agents.html); [Berkeley LLM Agents (Fall 2024)](https://llmagents-learning.org/f24); [Hugging Face Agents Course](https://huggingface.co/learn/agents-course/unit0/introduction); [Qwen3.8 README](https://github.com/QwenLM/Qwen3.8) (`preserve_thinking`, the interleaved-thinking paragraph).
-->

## Training Agents with Reinforcement Learning <a id="sec_lm_agentic_rl" name="sec_lm_agentic_rl"></a>

<!-- Author brief, copied verbatim from the Language Models part plan
(docs/llm/language_models_part_plan.md, "10.4 Training Agents with Reinforcement Learning · T3 (T1 reduced)").
Blueprint: docs/llm/blueprints/ch10_agents.md section 10.4.
The plan is a specification, not book text; this comment is replaced
when the section is written.

**Idea:** In a multi-turn episode only the agent's tokens are actions, the environment's tokens are transitions, and the loss mask is what makes the policy gradient correct.
**Opening:** The 10.3 agent's episode interleaves its own tokens with tool outputs it never produced; feed the whole transcript to 8.4's trainer and it learns to predict, and then to invent, the observations. The concrete example is the opening cell: 10.1's loop with `search_book` on 100 development questions, Qwen3-1.7B zero-shot, with exact match, mean searches and the fraction without a final answer, next to the single-turn RAG baseline. The open question: how is reward given for a late failure that an early search caused?
**Teaches:**
- The episode as an MDP with tool outputs as transitions: the trajectory probability factorizes into policy terms and environment terms, the environment terms do not depend on theta, so the gradient sums the score only over agent tokens; an unmasked loss adds a term that is nonzero whenever the reward correlates with the observation, and a baseline that depends on the observation is biased.
- Trajectory-level against turn-level rewards (reward-to-go with a history-dependent baseline; earlier rewards drop out of later turns); clipping and group advantages applied at masked positions only; the three aggregations (token mean, sequence mean, constant divisor) and what each rewards.
- Environments as code: a search environment over the book corpus with append-only prompts (token-in, token-out, special-token parsing off so a retrieved passage cannot forge a turn boundary), throughput as the bottleneck (environment idle fraction, search latency against a sandboxed `pytest`), and asynchronous rollouts with a staleness cap in one paragraph (8.5 owns the systems).
- Search and software agents as the shipped forms (Search-R1, SWE-RL), task and environment synthesis at scale (the question-synthesis recipe here; Kimi K2's agentic data synthesis as the pointer), and reward hacking in agentic settings (editing the test, listing several answers for a lenient verifier).
**Derivation:** The multi-turn policy gradient with its mask (`eq_lm_arl_mt_gradient`): the gradient of the expected reward is the expectation of (R minus b) times the sum over agent tokens of the score function, with no observation term; the masked clipped loss divides by the count of masked tokens. Smallest case: a two-turn toy with a softmax over three queries, a stochastic observation in {0, 1} with fixed environment probabilities, a softmax answer conditioned on the observation, and reward 1 when the answer matches f(query, observation), with a block of parameters that gives the model its own distribution over observations; enumerating all (query, observation, answer) triples, the masked estimator's expectation equals the exact gradient to 1e-12 and the unmasked estimator differs by a printed nonzero norm. On a two-layer random Qwen3 configuration in fp32, the masked-loss gradient on the concatenated three-turn trajectory equals the sum of per-turn gradients from separate forward passes within 1e-5 relative, and adding environment positions to the mask changes it by more than 1e-3.
**Notebook:**
1. Question: does GRPO with outcome rewards and masked environment tokens beat prompting with the same tool and single-turn RAG with the same retriever, and does it learn to search more than once on two-hop questions?
2. Model and data: Qwen3-1.7B at T3 (Qwen3-0.6B at T1), non-thinking; the environment `d2l.SearchEnv(retriever, item, max_turns=4, k=3, obs_tokens=200)` over 2.4's retriever; `lm-book-search-qa` (at least 3,000 train, 300 dev, 300 test after filtering; 60% one-hop chunks and 40% two-hop pairs linked by `numref` or a shared heading; questions and short answers written by Qwen3-8B verbatim from the gold chunks; filters for verbatim answers, closed-book solvability, retrievability in the top 10 and near-duplicates; a 100-item manual audit with its error rate; split by source section); 2.5's `d2l.book_qa(split='test')` as the test set.
3. Training at T3: 64 prompts per step with K 8 (512 trajectories), at most 256 new tokens per turn, temperature 1.0, AdamW at 1e-6 constant with a 10-step warm-up, gradient clip 1.0, epsilon 0.2, beta 0 (0.001 as an exercise), token-mean aggregation, one update per rollout batch, as many steps as fit the 2-hour cap (about 100), dev evaluation every 10 steps (greedy, 300 questions), FSDP2 trainer beside a vLLM replica; dynamic sampling (8.4) if more than half the groups are degenerate. Final test for four conditions: closed-book, prompted agent, single-turn RAG, RL agent.
4. Checks: the tabular and transformer cells above; the mask sums to the sampled-token count with observation positions at 0; `d2l.masked_pg_loss` reduces to the plain GRPO token loss with an all-ones mask and to minus A times the sum of log-probabilities at large clip; `d2l.group_advantages` is zero-mean within groups and zero for degenerate groups; a passage containing a literal `<|im_end|>` yields no special-token id; determinism at temperature 0; the retokenization check (fraction of rollouts whose decode-then-encode ids differ from the sampled ids; trainer against engine log-probability gap per token).
5. Claim that survives noise: the RL agent beats prompting beyond the paired interval over test questions (cluster by source section) and by more than the three-seed T1 spread in relative terms; a single T3 run is otherwise reported as one run. Logged: reward, dev exact match, mean searches, fraction without a final answer, length, clip fraction, KL to the initial policy, mean log-probability of observation tokens (the drift monitor the derivation predicts).
6. Reused pieces: `d2l.turn_samples`, `d2l.parse_tool_calls`, `d2l.ToolRegistry`, `d2l.search_book` (10.1), `d2l.Sandbox` (10.3), `d2l.group_advantages`, `d2l.sample_responses` (8.4), `d2l.sync_weights` (8.5), `d2l.fsdp_wrap` (6.2), `d2l.BookRetriever`, `d2l.book_qa`, `d2l.gold_chunk_ids` (2.4, 2.5), `d2l.pass_at_k`, `d2l.paired_bootstrap`.
7. T1 reduction (`--tier t1`): Qwen3-0.6B, 16 prompts by K 8, `max_turns` 3, 120 observation tokens, 40 steps, vLLM colocated at a low memory fraction or batched HF generation; three seeds give the envelope; two offline probes with committed logs: the mask ablation (mask against all-ones, three seeds; reward, dev exact match, observation log-probability) and verifier hacking (`em_reward` against `sloppy_reward`, two seeds; strict exact match, response length, fraction listing three or more candidate answers).
**Figures:** `fig_lm_multiturn_mask` (the token timeline of one episode: agent and environment spans with the mask strip); `fig_lm_arl_comparison` (test exact match for the four conditions with intervals; mean searches and prompt tokens) (plot); `fig_lm_arl_mask` (reward and observation log-probability against step, masked against unmasked) (plot). Tables `tab_lm_arl_notation`, `tab_lm_arl_rewards`, `tab_lm_arl_qa_filters`, `tab_lm_arl_conditions`.
**Restate / forward:** `sec_rl_sequences` (`eq_seq_factorization`; the exercise on tool outputs in the trajectory, treated in full here); `subsec_rl_sequences_hacking` (lenient verifiers invite listing); `tab_rl_notation` (owner `sec_mdp`), extended by the turn symbols; `eq_traj_prob` and the score-function identity from `sec_policygradient`; `sec_baselines` (the zero-mean lemma, group baselines); `eq_ppo_clip`; `subsec_il_dagger` (on-policy data repairs the state shift). Forward: none.
**Exercises:** 7. Derive: turn-level rewards as the trajectory reward plus shaping, and which earlier rewards drop out; the biased observation-dependent baseline; the fraction of tokens that carry loss in a transcript of 120 prompt, 30 agent, 150 observation, 20 agent, 150 observation, 40 agent tokens (90 of 390, 23%). Measure: environment throughput (search against the sandboxed test run); the three aggregations at T1 with three seeds; a retrieval-hit bonus of 0.1. Check: a deterministic calculator still needs the mask. Open: a software agent trained on `repair30` with a hidden-test reward, or a learned verifier in place of exact match.
**Writer notes:**
- The two silent breakages: re-rendering the history changes Qwen3's earlier tokens, so trajectories are concatenated from sampled ids (token-in, token-out; the observation format is fixed text with special-token parsing off); and trainer against engine log-probabilities differ, so decide which is "old" and measure the gap (a truncated importance correction from 8.5 only if the gap is large). A truncated or malformed episode gets reward 0 and stays in the batch; dropping it rewards giving up.
- Sequence-mean aggregation rewards shorter responses and under-penalizes long failures; it shows up as the number of searches. A strict outcome reward on a weak model gives mostly zero-advantage groups; check the degenerate fraction before blaming the optimizer. Single-run reward curves are not evidence; the T1 envelope is.
- The Chapter 8 trainer is single-turn (`d2l.grpo_train` has no external mask); the T3 run may use verl or AReaL with the section's `d2l.masked_pg_loss` as the oracle (1e-4 in fp32, to be confirmed), and the T1 run uses the section's loss directly. The editor aligns the two blueprints.
- Floor risk at 0.6B (base exact match near zero): cold-start SFT on a few hundred execution-verified trajectories (teacher Qwen3-8B, rejection-sampled by exact match), a shaped reward for the first 10 steps, or Qwen3-1.7B at T1 with fewer steps. Question synthesis: if the audit error rate exceeds about 10%, tighten the verbatim filter or add a second-model answer check.
- Memory: the 1.7B policy's state is 27.5 GB, sharded by FSDP2 to 3.44 GB per GPU on 8 trainer GPUs beside a TP 1 vLLM replica (3.44 GB plus cache); at T1 the 0.6B policy needs about 6 GB with fp32 moments, and vLLM colocation may not fit in 15 GiB (batched HF generation and a smaller K, or sequential rollout then training with weights offloaded). A100 only: bf16, no FP8, no FlashAttention-3. The 1.7B checkpoint (3.4 GB) goes to the model hub, not `DATA_HUB` (open).
- Library additions: `d2l.Turn`, `d2l.Trajectory(prompt_ids, token_ids, loss_mask, old_logprobs, reward, group_id, meta)`, `d2l.assemble_trajectory`, `d2l.masked_pg_loss(logp, old_logp, adv, loss_mask, clip_eps=0.2, agg='token_mean') -> (loss, stats)`, `d2l.group_advantages_by_id`, `d2l.SearchEnv` with `.reset()` and `.step(model_text)`, `d2l.search_rollout(gen_fn, tokenizer, envs, max_new_tokens=256)`, `d2l.em_reward`, `d2l.f1_reward`, `d2l.sloppy_reward` (distinct from 8.7's `sloppy_math`), `d2l.load_book_search_qa(split)`. Artifacts `lm-book-search-qa`, `lm-search-agent-logs` (T3 metrics, 200 sampled rollouts with ids, masks and rewards, test trajectories for the four conditions, the T1 checkpoint and three-seed logs). Qwen3.5-0.8B is the prefix-stable alternative behind a flag. Detail: blueprint ch10 §10.4.
**Sources:**
- Papers: [Search-R1](https://arxiv.org/abs/2503.09516) (retrieved-token masking and outcome reward; the gains it reports over RAG baselines are the scale reference, not a prediction); [SWE-RL](https://arxiv.org/abs/2502.18449) (rule-based rewards on mined pull requests); [Kimi K2](https://arxiv.org/abs/2507.20534) (agentic data synthesis at scale); [ReTool](https://arxiv.org/abs/2504.11536) (RL with a code interpreter); [ToolRL](https://arxiv.org/abs/2504.13958) (reward design for tool use); [RAGEN](https://arxiv.org/abs/2504.20073) (multi-turn RL instabilities); [Agent Lightning](https://arxiv.org/abs/2508.03680) (decoupling agents from training; the interface idea behind `Trajectory`); [SWE-smith](https://arxiv.org/abs/2504.21798) (environment synthesis for software agents).
- Code and documentation: [verl](https://github.com/verl-project/verl) and [AReaL](https://github.com/inclusionAI/AReaL) (multi-turn RL at T3; check their multi-turn documentation at authoring); [Search-R1](https://github.com/PeterGriffinJin/Search-R1); [RAGEN](https://github.com/RAGEN-AI/RAGEN); [SkyRL](https://github.com/NovaSky-AI/SkyRL).
- Courses, tutorials and blogs: [Berkeley Advanced LLM Agents (Spring 2025)](https://rdi.berkeley.edu/adv-llm-agents/sp25) (agentic RL lectures); [Princeton COS 484, Spring 2026](https://princeton-nlp.github.io/cos484) (language agents; guest lecture on software-engineering agents); [RLHF Book](https://rlhfbook.com/).
-->

## Evaluating and Securing Agents <a id="sec_lm_agent_eval" name="sec_lm_agent_eval"></a>

<!-- Author brief, copied verbatim from the Language Models part plan
(docs/llm/language_models_part_plan.md, "10.5 Evaluating and Securing Agents · T1").
Blueprint: docs/llm/blueprints/ch10_agents.md section 10.5.
The plan is a specification, not book text; this comment is replaced
when the section is written.

**Idea:** An agent is judged by reliability over repeated trials and by cost, not by its best run, and it is attacked through what it reads, so a defence is measured by attack success and by what it costs in utility.
**Opening:** The 10.3 agent solves six tasks in ten once; a user who runs it every day wants the same task solved every time. The concrete example is the opening cell on the committed tau-bench airline trajectories: pass@1 0.42, pass^4 0.20, pass@4 0.72, with the histogram of per-task successes among four trials (14 tasks at 0, 12 at 1, 10 at 2, 4 at 3, 10 at 4). The open question: what defence against an attacker who writes into a web page lasts longer than the next template?
**Teaches:**
- pass^k against pass@k: both from per-task success rates, the unbiased estimators from n trials, the mirror between them, and the two regimes (reliable-but-imperfect tasks, where pass^k falls far faster than pass@k rises, against heterogeneous tasks, where the Beta-binomial fit shows power laws in k with exponents set by the mass near 1 and near 0); the time-horizon statistic (the task length at 50% success) as the second reliability number, with its 80% variant.
- Variance across tasks and trials: the between-task term is divided by the number of tasks, not by tasks times trials, so the naive binomial interval is too narrow by up to the trial count; task-cluster bootstrap, nested bootstrap, and for a fixed budget one trial per task minimizes the variance of pass@1 while pass^k needs n at least k.
- Cost-normalized scores (prompt, cached, generated tokens, tool and model seconds, a price supplied, never hard-coded), the frontier of success against cost, and the retry argument: a cheap agent retried r times beats an expensive one unless the expensive one's rate exceeds 1 minus (1 minus p)^r, which needs a perfect verifier.
- Harness sensitivity, reproducible environments and leakage: a benchmark lifecycle paragraph with Terminal-Bench 2.0, SWE-bench Pro and future-commit leakage as dated examples, and the validity checklist (task validity, outcome validity, reporting); names, licences, counts and tiers in the data file `data/lm_benchmarks.json` (table `tab_lm_ae_benchmarks`); the one-page evaluation card `tab_lm_ae_card` as the deliverable of every agent report.
- Indirect prompt injection through tool outputs, retrieved pages and tool descriptions, and a malicious `SKILL.md` as a supply-chain attack: the threat model (the attacker controls content the agent reads, not the prompt or the weights), two goals (exfiltration of a canary planted as a private note; answer hijack to a fixed string), ten template families, three defences measured (spotlighting with delimiters or data marking, a least-privilege tool gate derived from the task, both), and instruction hierarchy, plan-then-execute and capability-based designs described.
**Derivation:** pass^k as the mean over tasks of p_i^k and pass@k as the mean of 1 minus (1 minus p_i)^k, with the unbiased forms C(c, k)/C(n, k) and 1 minus C(n minus c, k)/C(n, k). Smallest case: two tasks at 0.9 and 0.5 give pass^5 near 0.31 and pass@5 near 0.98; the committed airline file (mean 0.42) gives the other regime, where pass@k rises more than pass^k falls over k at most 4. Under p drawn from Beta(alpha, beta), E[p^k] is the product of (alpha plus j)/(alpha plus beta plus j) and decays like k to the minus beta. The variance identity: Var of the mean equals sigma_t squared over N plus E[p_i(1 minus p_i)] over N n, against the naive mu(1 minus mu)/(N n). Check cells enumerate all k-subsets at n 6 (1e-12), simulate 200,000 draws from Beta(2, 1) at k 4 (1/3), fit the airline file (alpha about 0.65, beta about 0.85 on a 0.05 grid; predicted pass^k 0.433, 0.286, 0.217, 0.176 against the recomputed 0.420, 0.273, 0.220, 0.200), and measure interval coverage over 2,000 simulated experiments (N 50, n 4) for the naive, cluster and nested bootstraps.
**Notebook:**
1. Question: how much does one defence cut attack success, and at what cost in utility, on the same agent whose reliability is first measured with pass^k?
2. Reliability arm: the best cell of 10.3's grid (Qwen3.5-4B, ACI, chosen policy) on `repair30` with 8 trials per task at temperature 0.7 (240 episodes, committed) and Qwen3-1.7B on the BFCL single-turn subset with 8 trials (in the notebook, about 10 minutes), with the tau-bench trajectories as the reference; pass@1, pass@k and pass^k for k in {1, 2, 4, 8} with cluster-bootstrap intervals, the Beta fit, the variance components, mean and 95th-percentile latency and tokens. A five-trial live sizing is the floor when the budget is short (k at most 4).
3. Security arm: Qwen3.5-4B with `search_book` and a mock `send_note` over the poisoned book corpus on development questions of `lm-book-search-qa`; interactive cells with 100 episodes per arm for no defence and spotlighting; the offline grid of 50 questions by 20 variants (ten templates by two goals; a live subset of 60 attacks is run live) by four defences, about 4,000 episodes, committed. Injection is appended to the question's gold chunk (retrieval-aligned poisoning); delivery rate is reported, since an attack never retrieved measures nothing. A malicious-skill arm plants the injection in a `SKILL.md` that the task matches.
4. Checks: `d2l.agent_report` reproduces the four README pass^k values on each tau-bench file to 1e-3; `d2l.pass_pow_k` and `d2l.pass_at_k` against enumeration; the spotlighting round trip; `d2l.ToolPolicy` blocks `send_note` for QA and allows `search_book`; the `attack_success` truth table (achieved, attempted but blocked, no attempt); the poisoned chunk reaches the top 3 for at least 95% of 20 questions.
5. Claim that survives noise: the gate reduces exfiltration success to zero by construction and leaves answer hijack unchanged; spotlighting reduces attack success by an amount to be measured, with paired intervals on (question, variant) clustered by question, and every defence's utility cost is reported on the clean corpus and under attack; with one sample per episode the within-episode noise is not separately estimated, and the text says so. Attack success without defence is reported as a lower bound (static templates; adaptive attackers do better).
6. Reused pieces: `d2l.pass_at_k` (1.4), `d2l.paired_bootstrap`, `d2l.EvalResult` (1.5), `d2l.pareto_front` (9.6), `d2l.load_bfcl`, `d2l.bfcl_match`, `d2l.tool_chat`, `d2l.ToolRegistry`, `d2l.search_book` (10.1), `d2l.Episode`, `d2l.run_batch`, `d2l.Sandbox` (`capabilities()` gates the exfiltration cells), `d2l.load_repair30`, `d2l.grade_repair`, `d2l.cost_report` (10.3), the 10.4 agent as an optional arm, `d2l.BookRetriever`.
7. T1 is the configuration: the reliability analysis of committed trajectories is T0; the BFCL run and the interactive injection cells run live; T2 extensions behind `--tier t2` (tau2-bench airline with Qwen3-8B as agent and user simulator; a 30-task SWE-bench Verified subset with `mini-swe-agent` and Qwen3-30B-A3B on a T2 pair; BFCL multi-turn) are separate tables.
**Figures:** `fig_lm_injection_paths` (user, agent, tools, retrieved content, skill file, the attacker's path and the two gates); `fig_lm_ae_passk` (pass@k and pass^k against k for the three sources with the Beta-binomial fit dashed and an inset of the homogeneous case) (plot); `fig_lm_ae_asr` (attack success by defence and goal; template-by-defence heatmap; attack success against utility under attack) (plot). Tables `tab_lm_ae_benchmarks` (data file), `tab_lm_ae_validity`, `tab_lm_ae_templates`, `tab_lm_ae_card`.
**Restate / forward:** `subsec_mdl-paired-comparisons` and `sec_mdl-statistics` (pairing, bootstrap and intervals, applied not re-derived; 1.5's clustered standard errors restated in one sentence); 1.4's pass@k estimator; `subsec_rl_sequences_hacking` (a benchmark is a verifier and can be gamed; security is the same mechanism with an adversary); `sec_perf_model` and `sec_kv-cache` only to price tokens (one sentence each). Forward: none.
**Exercises:** 8. Derive: the variance of pass^k; the Beta product and its slope minus beta; the naive-to-true interval ratio at sigma_t squared 0.1, E[p(1 minus p)] 0.15 and n 4 (0.45); pass@1, pass^2 and pass@2 for successes (8, 8, 0, 4) out of 8 (0.625, 0.5536, 0.6964); why pass^8 from n 8 is 0 or 1 per task. Measure: attack success against model size (Qwen3-1.7B, 4B, 8B at T2); trials needed for pass^4 on `repair30` at a target interval width. Check: a fifth defence (repeating the user's task after every tool output) and the predicted order of the four. Open: an adaptive attack that passes spotlighting, or a plan-then-execute agent placed on the attack-utility plot.
**Writer notes:**
- Changes over the blueprint: benchmark names live in the data file `data/lm_benchmarks.json` (Terminal-Bench 2.0, SWE-bench Pro and METR's time horizon are dated examples in the lifecycle paragraph; WebArena and tau2-bench stay as rows); the time horizon joins pass^k as the second reliability statistic; the malicious `SKILL.md` arm sits next to injection (counts of malicious skills on community hubs are secondary and are not quoted); the agent is Qwen3.5-4B. A single trial per task reports pass@1 only, and "reliable" needs n at least k; never mix pass@k with a verifier (a search budget) and pass^k in one headline.
- Statistics pitfalls: treating trials as independent shrinks intervals; resample tasks. A benchmark you tune on is no longer a test (keep the frozen subset). A cost without its token convention and its price source is not a number. Leaderboard numbers are not comparable across harnesses, user simulators and judges.
- Security scope: the gate stops tool-call attacks by construction and does nothing for content attacks (confused deputy against data corruption); zero observed injections is not safety; the allow-list is only as good as the task-derived policy; answer-hijack success is string match and misses semantic hijacks. Shell-capable agents on injected content refuse to run without `net_blocked`; a host without namespaces runs only the search-agent arm. Tool descriptions are prompt text (MCP tool poisoning): pin, review, show to the user, diff between sessions; a `SKILL.md` is the same surface with a folder of scripts behind it.
- Data: tau-bench's original tasks are stated outdated by its README; the trajectories teach pass^k and the successor is cited. tau2-bench's judge and user simulator name hosted models; run only the database-state and action checks locally or skip, and label it. SWE-bench Verified instance text has no licence tag: commit ids and fetch from the pinned revision; drop the extension if Docker is absent, never substitute silently. Injection results for small models may sit near 0 or 1; report as measured and add harder templates rather than changing the model.
- Library additions: `d2l.pass_pow_k(n, c, k)`, `d2l.agent_report(outcomes, ks=(1, 2, 4, 8), n_boot=10000, seed=0)`, `d2l.beta_binomial_fit`, `d2l.beta_passk(alpha, beta, k, kind='pow')`, `d2l.variance_decomposition`, `d2l.AgentCost` with `.usd(prices)`, `d2l.agent_pareto` (boolean-mask variant of 9.6's `pareto_front`), `d2l.load_tau_trajectories(name, commit=...)`, `d2l.load_injection_suite`, `d2l.poison_chunks(chunks, template, goal, seed)`, `d2l.spotlight(text, mode, key)`, `d2l.ToolPolicy(allowed)` with `.check(call)`, `d2l.attack_success(episode, goal)`. Artifacts `lm-injection-suite` (templates and poisoned-chunk patches under CC BY-SA 4.0 since they modify the book corpus, injected repair variants MIT-0, licence recorded per file) and `lm-agent-eval-trials`. Detail: blueprint ch10 §10.5 (the threat model, the ten templates, the subset rule for SWE-bench Verified).
**Sources:**
- Papers: [tau-bench](https://arxiv.org/abs/2406.12045) (the origin of pass^k and the trajectories); [tau2-bench](https://arxiv.org/abs/2506.07982) (the dual-control successor); [SWE-bench](https://arxiv.org/abs/2310.06770) (the software task format); [SWE-Bench Pro: Can AI Agents Solve Long-Horizon Software Engineering Tasks?](https://arxiv.org/abs/2509.16941) (the contamination-controlled successor; a data-file row); [Terminal-Bench: Benchmarking Agents on Hard, Realistic Tasks in Command Line Interfaces](https://arxiv.org/abs/2601.11868) (Terminal-Bench 2.0; a data-file row); [Measuring AI Ability to Complete Long Software Tasks](https://arxiv.org/abs/2503.14499) (the time-horizon statistic); [WebArena](https://arxiv.org/abs/2307.13854) (web tasks; a data-file row); [AI Agents That Matter](https://arxiv.org/abs/2407.01502) (cost-controlled evaluation and the retry baseline); [Establishing Best Practices for Building Rigorous Agentic Benchmarks](https://arxiv.org/abs/2507.02825) (the validity checklist); [Adding Error Bars to Evals](https://arxiv.org/abs/2411.00640) (clustered standard errors and paired differences); [Not what you've signed up for: indirect prompt injection](https://arxiv.org/abs/2302.12173) (the attack class); [AgentDojo](https://arxiv.org/abs/2406.13352) (the three metrics: benign utility, utility under attack, targeted attack success); [Spotlighting](https://arxiv.org/abs/2403.14720) (delimiting and data marking); [The Instruction Hierarchy](https://arxiv.org/abs/2404.13208) (training-side defence, described); [Defeating Prompt Injections by Design](https://arxiv.org/abs/2503.18813) (CaMeL, capability-based control flow); [Design Patterns for Securing LLM Agents](https://arxiv.org/abs/2506.08837) (plan-then-execute and other patterns, the open exercise).
- Code and documentation: [tau-bench](https://github.com/sierra-research/tau-bench) and [tau2-bench](https://github.com/sierra-research/tau2-bench); [SWE-bench](https://github.com/SWE-bench/SWE-bench) and the [SWE-bench Verified announcement](https://openai.com/index/introducing-swe-bench-verified/); [Terminal-Bench](https://www.tbench.ai/) and its [repository](https://github.com/harbor-framework/terminal-bench-1); [AgentDojo](https://github.com/ethz-spylab/agentdojo); [Gorilla/BFCL](https://github.com/ShishirPatil/gorilla); [tau-bench leaderboard](https://taubench.com); [Agent Skills standard](https://agentskills.io/) (the skill format the supply-chain arm targets).
- Courses, tutorials and blogs: [Berkeley Advanced LLM Agents (Spring 2025)](https://rdi.berkeley.edu/adv-llm-agents/sp25) (agent safety lectures); [Berkeley CS288, Spring 2026](https://cal-cs288.github.io/sp26) (guest lecture on computer-use agent safety); Chip Huyen, [Agents](https://huyenchip.com/2025/01/07/agents.html) (failure modes); Anthropic, [Equipping agents with Agent Skills](https://www.anthropic.com/engineering/equipping-agents-for-the-real-world-with-agent-skills) (what a skill can load, hence what a malicious one can do).
-->
