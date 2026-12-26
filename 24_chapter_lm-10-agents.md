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

On a repair task that needs five commands in a row, the model of [Section 27.1](#sec_lm_tool_calling) redoes a
step it has already finished, because the output of that step scrolled out of
a context it never managed. The opening cell is a 12-line scripted agent that
applies the gold patch and succeeds, and the live model over three seeds
prints outcome, steps, summed prompt tokens and generated tokens, with the
summed prompt tokens exceeding the final context length by a large factor.
When the agent fails, is it the model's failure or the harness's? An agent is
a loop of observe, think and act whose success depends as much on the
interface it is given and the context it keeps as on the model inside it.

### The Loop and Its Notation <a id="al-loop" name="al-loop"></a>

The model emits an action; the harness executes it in a sandbox and returns an
observation; the loop repeats until the episode ends on `submit`, a step limit, a
context overflow or a format limit. An episode is the MDP of [Section 14.1](20_chapter_reinforcement-learning-01-resources-and-further-reading.md#sec_mdp) at the token
or turn level: the prompt is the start state, each agent turn $y^{(m)}$ is an
action, each observation $o^{(m)}$ is what the environment returns, a step limit is
truncation, and the context itself is the state. The hidden-test outcome is
the reward, and the loop's objects map to the notation of `tab_rl_notation` as follows:

| loop object | RL notation | meaning |
|---|---|---|
| prompt | $x$ | task instruction and system prompt |
| agent turn $m$ | action $y^{(m)}$ | tool call or message written by the model |
| observation | environment step | sandbox output returned as text |
| trajectory | trajectory $\tau$ | prompt, turns and observations up to `submit` |
| policy | $\pi\_\theta$ | the agent model |
| reward | $r(\tau)$ | the hidden-test outcome, 0 or 1 |

[Section 27.4](#sec_lm_agentic_rl) extends this table with $M$ turns, histories $h\_m$, turns $y^{(m)}$, observations
$o^{(m)}$, the environment $P\_{\text{env}}$ and a loss mask $\kappa\_t$ in $\\{0, 1\\}$.

The compounding-error paragraph of [Section 14.5](20_chapter_reinforcement-learning-02-exploration.md#sec_imitation) applies directly: with per-step
disagreement $\varepsilon \le 1$ bounded on the expert's states (condition (i)) the shortfall
can grow as $\varepsilon T(T+1)/2 \le \varepsilon T^2$, while bounded on the learner's own states (condition (ii)) it
is at most $u\varepsilon T$ when one wrong step costs at most $u$ ([Quadratic and Linear Error Growth](20_chapter_reinforcement-learning-02-exploration.md#subsec_il_error_bounds)). In an agent the
context is the state the model acts from, so the per-step error is a hazard
$\eta$: if a deviation is recovered with probability $r$, the chance that no
unrecovered error remains after $m$ steps is $(1 - \eta(1 - r))^m$, and the notebook measures
$\eta$ from the failure labels rather than assuming a constant. The prompt plus
the accumulated turns and observations is the state passed to the policy at
each step; the replay is deterministic and the token identity is checked.

### Code as the Action Space <a id="al-interfaces" name="al-interfaces"></a>

The action is code in three interfaces, each a different agent-computer
interface (ACI):

| interface | action space | tools and observation |
|---|---|---|
| bash-only | one shell command per turn | stateless shell; `cd` and variables do not persist; output capped at 2,000 characters head and tail plus the exit code |
| ACI | shell plus file viewing, editing and search commands | the SWE-agent file viewer and editor; the same observation cap and exit code |
| CodeAct | one Python program per action | executed in an interpreter; stdout returned; the restricted interpreter is not a security boundary |

`d2l.bash_interface`, `d2l.aci_interface` and `d2l.codeact_interface` build the three, and each observation is formatted to at most
2,000 characters, keeping head and tail, with the exit code beside it. The
bash-only interface is stateless, and its description says so; a reader who
expects `cd` to carry between commands misreads the action space. A scaffold
change can move success as much as a model change, so every result reports the
harness with the model. Hidden tests exist to catch overfitting to visible
ones, and an agent that edits `tests/` must not pass.

### Context over Long Horizons <a id="al-context" name="al-context"></a>

The prompt is resent at every step, so its cost grows quadratically with the
horizon unless the cache is reused. Let $c\_0$ be the initial prompt tokens, $T$
the number of steps and $a\_s$ and $o\_s$ the generated and observed tokens at step
$s$. Summing the prompts recomputed from scratch gives

$$P\_{\text{full}} = T c\_0 + \sum\_{s=1}^{T-1} (T - s)(a\_s + o\_s),$$

while with prefix caching each token is prefilled once and

$$P\_{\text{cache}} = c\_0 + \sum\_{s=1}^{T-1} (a\_s + o\_s).$$

At a constant $u$ tokens per step these are $T c\_0 + u T(T-1)/2$ against $c\_0 + u(T-1)$; with $c\_0 = 800$, $T = 12$ and
$u = 300$ the two totals are $29{,}400$ and $4{,}100$. The cache reuses the keys and values of an
unchanged prefix ([Section 11.3](17_chapter_transformers-01-the-transformer-block.md#sec_kv-cache)), and prefill and decode differ as that section
describes; the identity is checked against the logged lengths, exact for the
full policy. Qwen3's template drift breaks prefix caches silently, while
Qwen3.5 is prefix-stable ([Section 27.1](#sec_lm_tool_calling)), which is why the agent of this section is
Qwen3.5-4B.

The context policies trade what the model sees against tokens. **Full** keeps
every turn and observation. **Observation masking** keeps the last $k$
observations verbatim and replaces the older ones with a short placeholder; it
costs no generated tokens, so its break-even is near zero. **Compaction** asks
the model for a summary of the history at half the context budget; replacing
$H$ history tokens by a summary of $S$ tokens that costs $\phi S$ generated tokens
pays only when the remaining steps $R$ exceed $\phi S/(H - S)$ without caching, or $(\phi S + c\_0 + S)/(H - S)$ with
it. **File memory and subagents** move state out of the prompt: a file written
by the agent is memory it can read back, and a subagent runs a subtask in a
separate context and returns only its report. **Interleaved thinking** is the
other side of the same budget: a tool result arrives inside a reasoning trace,
and Qwen3.8's `preserve_thinking` keeps earlier reasoning across turns, the bridge from the
thinking models of [Section 26.6](24_chapter_lm-09-reasoning.md#sec_lm_sequential_tts).

Observation masking keeps the last $k$ observations verbatim and no more; a
test asserts at most $k$ observations survive and that compaction leaves the
last two steps. A prompt within the budget is passed whole, or the episode
ends with `ctx_overflow`, never with silent truncation. Truncation and context overflow
are different endings and are counted separately.

### Agent Skills and Progressive Disclosure <a id="al-skills" name="al-skills"></a>

An Agent Skill is a folder with a `SKILL.md` file: its name and description are
loaded at startup, the full instructions are loaded only when a task matches,
and bundled scripts are read only when they are executed. That three-stage
loading is **progressive disclosure**, a context policy for procedural
knowledge: the startup cost is a line or two per skill, the full procedure is
paid only on the tasks that need it, and a script is paid only at execution.
The notebook measures the token cost of each stage on the repair tasks; when
the skills cell joins the grid it is ACI plus a build-and-test skill, and
otherwise a `SKILL.md` for the project's build and test procedure is the open
exercise, with its token cost measured against a notes file and a subagent.

### Failure Taxonomy and Cost Accounting <a id="al-failures" name="al-failures"></a>

Failed episodes are labelled with one of nine labels:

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

Two hand labelers label 30 failed episodes and the agreement is reported with
the per-label counts. Each episode also records cost and latency split into
model and tool seconds, steps, generated tokens and summed prompt tokens; the
summed-prompt convention is stated, because the cached and uncached counts
differ by the quadratic factor above. Status counts (`submit`, `step_limit`, `ctx_overflow`, `format_limit`) are
reported beside the labels; a cut generation is a valid prefix, not a valid
output, and the exit code of every tool call is kept.

### What the Notebook Measures <a id="al-notebook" name="al-notebook"></a>

The notebook asks whether the interface or the context policy moves success
and cost more for a 4B agent on 30 repair tasks under a small context budget.

The model is Qwen3.5-4B (text-only, non-thinking, temperature 0.7, top-$p$
0.8, at most 512 new tokens per step; Qwen3-4B is the fallback by the pilot
rule). The tasks are the book-authored `repair30`: ten Python modules of 40 to 80
lines, three injected bugs each, four visible and four to eight hidden pytest
tests, with success defined as every fail-to-pass and pass-to-pass hidden test
passing and no tampering; `dev10` is the ten-task calibration split. `max_steps` is 15,
and `max_ctx_tokens` is chosen on `dev10` from $\\{3{,}072, 4{,}096, 6{,}144, 8{,}192\\}$ as the smallest value at which the base
configuration overflows in 15 to 40% of episodes, written into the notebook
before the test run.

The arms are ACI with full context, with observation masking ($k = 3$) and with
compaction, plus bash-only with full context; seeds 0 and 1 run, with a
pre-registered rule adding seed 2 for all four cells only if a claimed
contrast has an interval including zero while its point estimate exceeds the
between-seed difference. That is 240 episodes (360 at most), run offline with
vLLM (`run_grid.py`, committed) and analyzed from `lm-agent-runs-ablation`. A skills arm (ACI plus a
build-and-test skill) is a fifth cell only if the budget allows; otherwise the
skill's token cost is measured on `dev10` and the arm is the open exercise.

The checks are: `Sandbox.selftest()` prints CONTAINED or ESCAPED for ten threats (infinite
loop, memory bomb, fork bomb, disk fill, many files, outbound connection,
reading outside the workdir, writing outside the workdir, secrets in the
environment, signals to other processes) and asserts agreement with `capabilities()`; the
grader passes 30 of 30 gold patches, 0 of 30 unpatched, and flags tampering; a
scripted oracle policy solves 30 of 30 under all three interfaces and a
random-edit policy 0 of 30; policy unit tests check that the system prompt and
first user message are preserved, at most $k$ observations are verbatim after
masking, compaction leaves the last two steps, and prompts stay within budget
or end as `ctx_overflow`; replay is deterministic and the token identity holds.

The claims that survive the noise are: the interface contrast (ACI minus bash)
exceeds the task-cluster bootstrap interval and the seed spread; masking and
compaction lower summed prompt tokens at equal or better success; masking
matches compaction at lower cost, the direction of the cited result at much
larger scale; and a floor effect in the bash cell is reported, not tuned away.
Reported per cell are success per task (mean over seeds), steps, summed prompt
tokens with the uncached convention stated, generated tokens, wall seconds
split into tool and model, failure labels and status counts.

The reused pieces are `d2l.ToolRegistry`, `d2l.tool_chat` and `d2l.parse_tool_calls` from [Section 27.1](#sec_lm_tool_calling), `d2l.generate`, `d2l.paired_bootstrap(cluster=task_id)` from [Section 18.5](24_chapter_lm-01-pretrained.md#sec_lm_eval_suites), and `d2l.config_memory`
for the cache arithmetic of the chosen model. The T1 configuration runs the
interactive cells on ten development tasks with one seed on two cells (bash
with full context and ACI with masking) through Hugging Face generation in at
most 15 minutes; the grid is committed. The section hosts assignment A9.

The sandbox is accident-grade, not adversary-grade, and says so in a banner.
Each run is a fresh process with a replaced environment (no inherited `HF_TOKEN` or
keys), resource limits, a wall timeout with a group kill, output capped at
20,000 bytes and a workdir watchdog; the isolation ladder is `bwrap` (network, PID
and IPC unshared, read-only binds), then `unshare`, then limits only with the
banner. The self-test runs on the actual host, never trusting the design;
kernel exploits and side channels are out of scope, and a gVisor container or
a microVM is the adversary-grade answer. The limits and their mechanisms are:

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

Reference oracles are `mini-swe-agent` (bash-only, MIT) on `dev10` through a local vLLM
endpoint serving the same model, SWE-agent for the ACI and smolagents for
CodeAct (its restricted interpreter is not a security boundary). SWE-bench
Verified is discussed and not run: 500 tasks, 12 repositories, a Docker
container per task, about 120 GB. The artifacts are `lm-repair30` and `lm-repair30-dev10` (MIT-0), with
`lm-agent-runs-ablation` carrying the manifest of grid configuration, seeds, engine version, model
revision, probe exit codes and the chosen rung. The notebook states that the
context budget was lowered on purpose, because small tasks hide context
problems, and that the model's template was chosen for prefix stability.

<!-- Figure slot: fig_lm_agent_loop: the loop, sandbox, context policy and skill folder with its three disclosure stages. -->
<!-- Figure slot: fig_lm_al_grid: success per cell with task-cluster intervals and the four paired contrasts. -->
<!-- Figure slot: fig_lm_al_cost: success against mean summed prompt tokens with the frontier; reused in Section 27.5. -->

### Summary <a id="summary-3" name="summary-3"></a>

- An agent is a loop of observe, think and act: the model emits an action, the
  sandbox returns an observation, and the episode ends on `submit`, a step limit, a
  context overflow or a format limit; the loop's objects map to `tab_rl_notation`, with the
  hidden-test outcome as reward.
- Compounding error applies with the context as the state: condition (i) on
  the expert's states can give $\varepsilon T^2$, condition (ii) on the learner's own states
  at most $u\varepsilon T$, and with per-step hazard $\eta$ and recovery $r$ the error-free
  chance after $m$ steps is $(1 - \eta(1 - r))^m$.
- Code is the action space: bash-only is stateless, ACI adds file viewing and
  editing, CodeAct executes a Python program; observations keep head and tail
  to 2,000 characters with the exit code, and hidden tests defeat visible-test
  overfitting.
- Prompt cost is $T c_0 + \sum\_{s}(T-s)(a\_s+o\_s)$ without prefix caching against $c_0 + \sum\_s(a\_s+o\_s)$ with it (29,400
  against 4,100 at $c_0 = 800$, $T = 12$, $u = 300$); masking, compaction, file memory, subagents
  and interleaved thinking manage the horizon, with compaction break-even at
  $\phi S/(H-S)$ or $(\phi S + c_0 + S)/(H-S)$.
- Agent Skills load a name and description at startup, full instructions when
  a task matches and bundled scripts on execution; progressive disclosure is a
  context policy whose token cost is measured on the repair tasks.
- Failed episodes carry one of nine labels (format, action loop, context
  overflow, navigation, edit failure, wrong fix, regression, tampering, no
  submit), with hand-labeler agreement on 30 episodes and cost split into
  model and tool seconds.
- The notebook compares ACI and bash interfaces and full, masking and
  compaction contexts on `repair30` with Qwen3.5-4B, checks the sandbox, grader,
  oracle policies, masks and determinism, and reports success, tokens, time,
  labels and status counts.

### Exercises <a id="exercises-3" name="exercises-3"></a>

1. **(derive) Tokens per episode against the horizon.** Derive $P\_{\text{full}}$ and $P\_{\text{cache}}$
   over an episode of $T$ steps, verify the $29{,}400$ and $4{,}100$ case at $c_0 = 800$ and $u = 300$,
   and plot their ratio against $T$ at fixed $c_0$ and $u$.
1. **(derive) Compaction with a cache hit rate.** Derive the compaction
   break-even when only a fraction $h$ of the history's prefix cache survives
   compaction, and check the $h = 0$ and $h = 1$ limits against the formulas in the
   text.
1. **(derive) The recovery horizon.** From the per-step hazard $\eta$ and
   recovery probability $r$, derive success after $m$ steps as $(1 - \eta(1 - r))^m$; find the
   $m$ at which it falls below one half for $\eta = 0.1$ and $r = 0.5$, and state which
   assumption the independence of steps hides.
1. **(measure) The mask window.** On `dev10` with two seeds, compare
   observation-masking windows $k \in \\{1, 3, 6\\}$ for success, summed prompt tokens and
   steps; state which window the cost and accuracy trade selects.
1. **(measure) Whole-file rewrite against line edits.** Compare a whole-file
   rewrite tool with a replace-by-lines edit tool on the same ACI tasks;
   report edit failure rate, syntax error rate and tokens per successful edit.
1. **(measure) The fork bomb against `RLIMIT_NPROC`.** Run the fork-bomb threat from `Sandbox.selftest()`
   with `RLIMIT_NPROC` set at 16, 64 and unlimited, and report whether the sandbox
   contains it, what the selftest prints and how `capabilities()` changes.
1. **(check) A test-running subagent.** Implement a subagent that runs the
   visible tests and returns only the summary line; check that the parent
   context gains the summary without the test output, and that the subagent's
   own tokens are charged to the episode cost.
1. **(open) A `SKILL.md` for build and test.** Write a `SKILL.md` for the project's build
   and test procedure and measure its progressive-disclosure token cost on the
   ten development tasks; compare it with a notes file and a subagent on the
   same tasks.

## Training Agents with Reinforcement Learning <a id="sec_lm_agentic_rl" name="sec_lm_agentic_rl"></a>

The episode of [Section 27.3](#sec_lm_agent_loops) interleaves the agent's own tokens with tool outputs it
never produced; feed the whole transcript to the trainer of [Section 25.4](24_chapter_lm-08-rl.md#sec_lm_rlvr) and it learns
to predict, and then to invent, the observations. The opening cell runs the
loop of [Section 27.1](#sec_lm_tool_calling) with `search_book` on 100 development questions, Qwen3-1.7B zero-shot, and
prints exact match, mean searches and the fraction without a final answer next
to the single-turn RAG baseline. How reward is given for a late failure that
an early search caused is the open question. In a multi-turn episode only the
agent's tokens are actions, the environment's tokens are transitions, and the
loss mask is what makes the policy gradient correct.

### The Episode as an MDP with Masked Observations <a id="arl-mask" name="arl-mask"></a>

A trajectory of $M$ turns is the sequence of the prompt, the agent turns $y^{(m)}$
and the environment observations $o^{(m)}$ up to the final answer. The notation
extends `tab_rl_notation` with the turn symbols:

| symbol | meaning |
|---|---|
| $M$ | number of turns in the episode |
| $h\_m$ | history through turn $m$: prompt, earlier turns and observations |
| $y^{(m)}$ | agent turn: a tool call or the final answer |
| $o^{(m)}$ | environment observation returned after turn $m$ |
| $P\_{\text{env}}$ | environment transition distribution, independent of $\theta$ |
| $\kappa\_t$ | loss mask: 1 at agent-generated tokens, 0 at prompt and observation tokens |

The trajectory probability factorizes into policy terms and environment terms
([Eq. 15.8.1](21_chapter_deep-reinforcement-learning-02-deep-q-networks.md#eq_seq_factorization) and [Eq. 14.7.3](20_chapter_reinforcement-learning-03-optimal-control-lqr-and-model-predictive-control.md#eq_traj_prob)):

$$P\_\theta(\tau) = \prod\_{t:\kappa\_t=1} \pi\_\theta(a\_t \mid h\_t)\\; \prod\_{t:\kappa\_t=0,\ t\gt\text{prompt}} P\_{\text{env}}(a\_t \mid h\_t),$$

because the environment draws the observations from $P\_{\text{env}}$ while the policy draws
the agent tokens. Differentiating, the environment factors do not depend on
$\theta$, so the score sums only over agent tokens and the multi-turn policy
gradient is

$$\nabla\_\theta J(\theta) = \mathbb{E}\_{\tau\sim P\_\theta}\left[(R(\tau) - b)\sum\_{t=1}^{T} \kappa\_t\\, \nabla\_\theta \log\pi\_\theta(a\_t \mid h\_t)\right],$$

with no observation term. The score-function identity and the cancellation of
the transition kernel are those of [Section 14.7](20_chapter_reinforcement-learning-03-optimal-control-lqr-and-model-predictive-control.md#sec_policygradient), and the zero-mean lemma and group
baselines are those of [Section 14.8](20_chapter_reinforcement-learning-04-baselines-and-variance-reduction.md#sec_baselines); this section applies them with the mask.

An unmasked loss treats observation tokens as actions, and its gradient adds
$\sum\_{t:\kappa\_t=0} \nabla\_\theta\log\pi\_\theta(a\_t\mid h\_t)$. Its expectation is nonzero whenever the reward correlates with the
observation, because the chosen observation is a function of the agent's
earlier action; the policy then learns to predict, and with a slightly wrong
model to invent, the tool output. A baseline that depends on the observation
is correlated with the trajectory in the same way and biases the estimate, so
a baseline must be independent of the sampled action at the token it
multiplies; the prompt and past history qualify, a future observation does
not. The clipped loss with the mask divides by the count of masked tokens:

$$\mathcal{L}(\theta) = -\frac{1}{\sum\_t \kappa\_t}\sum\_t \kappa\_t \min\left(\rho\_t A, \mathrm{clip}(\rho\_t, 1-\epsilon, 1+\epsilon)A\right), \qquad \rho\_t = \frac{\pi\_\theta(a\_t\mid h\_t)}{\pi\_{\theta\_{\text{old}}}(a\_t\mid h\_t)},$$

with the clip of [Eq. 15.2.9](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#eq_ppo_clip). On-policy data repairs the state shift in the same way
DAgger does ([Dataset Aggregation](20_chapter_reinforcement-learning-02-exploration.md#subsec_il_dagger)), now with observations as the environment's actions.

The derivation is checked on a two-turn toy: a softmax over three queries, a
stochastic observation in $\\{0,1\\}$ with fixed environment probabilities, a softmax
answer conditioned on the observation, reward 1 when the answer matches $f(\text{query}, \text{observation})$,
and a block of parameters that gives the model its own distribution over
observations. Enumerating all (query, observation, answer) triples, the masked
estimator's expectation equals the exact gradient to $10^{-12}$ while the unmasked
estimator differs by a printed nonzero norm. On a two-layer random Qwen3
configuration in fp32, the masked-loss gradient on the concatenated three-turn
trajectory equals the sum of the per-turn gradients from separate forward
passes within $10^{-5}$ relative, and adding environment positions to the mask
changes it by more than $10^{-3}$. The token timeline of one episode, with agent and
environment spans and the mask strip, is the first figure.

### Trajectory and Turn Rewards, and the Aggregations <a id="arl-rewards" name="arl-rewards"></a>

A trajectory-level reward $R$ arrives at the end. A turn-level reward $r\_m$
gives reward after turn $m$; by the causality of the score, earlier rewards
drop out of later turns, so the turn-level objective is the trajectory reward
plus a shaping term, and its policy gradient is the reward-to-go with a
history-dependent baseline. Clipping and group advantages are applied at
masked positions only: `d2l.group_advantages_by_id` gives the group weights and sets degenerate groups
to zero. The three aggregation choices differ in what they reward:

| choice | definition | what it rewards |
|---|---|---|
| trajectory reward | $R$ at the episode end | one scalar per episode |
| turn-level reward | $r\_m$ after turn $m$ | reward-to-go, with earlier rewards dropping out of later turns |
| token mean | divide by $\sum\_t \kappa\_t$ | every agent token has equal weight |
| sequence mean | divide each trajectory by its agent-token count, then average | each response has equal weight; shorter responses are rewarded and long failures under-penalized |
| constant divisor | divide by a fixed $L\_{\max}$ | response length enters linearly, no batch rescaling |

Sequence-mean aggregation shows up as the number of searches: it rewards
shorter responses and under-penalizes long failures, while token-mean weights
every agent token equally. A strict outcome reward on a weak model gives
mostly zero-advantage groups, so the degenerate fraction is checked before
blaming the optimizer; single-run reward curves are not evidence, and the T1
envelope is.

A lenient verifier invites the reward hacking of [Section 15.8](21_chapter_deep-reinforcement-learning-02-deep-q-networks.md#subsec_rl_sequences_hacking). In an agent there are
two more forms besides listing several candidate answers in one response:
editing the tests or the grader, and letting a search rely on a passage that
happens to contain the answer without using the retrieved evidence. The exact
match reward `d2l.em_reward` and the deliberately loose `d2l.sloppy_reward` (distinct from the `sloppy_math` checker
of [Section 25.7](24_chapter_lm-08-rl.md#sec_lm_safety)) are compared in the verifier-hacking probe; editing tests is caught by
the grader of [Section 27.3](#sec_lm_agent_loops), and an episode that edits `tests/` cannot score.

### Environments as Code and Throughput <a id="arl-env" name="arl-env"></a>

The search environment is code over the book corpus of [Section 19.4](24_chapter_lm-02-encoders.md#sec_lm_retrieval): `d2l.SearchEnv(retriever, item, max_turns=4, k=3, obs_tokens=200)` with `.reset()` and
`.step(model_text)`. Prompts are append-only and token-in, token-out: the observation is fixed
text appended to the sampled ids, with special-token parsing off, so a
retrieved passage containing a literal `<|im_end|>` yields no special-token id.
Re-rendering the history would change Qwen3's earlier tokens (the template is
not prefix-stable, [Section 27.1](#sec_lm_tool_calling)), so the trajectory is concatenated from the sampled
ids; Qwen3.5-0.8B is the prefix-stable alternative behind a flag. A truncated
or malformed episode gets reward 0 and stays in the batch, because dropping it
would reward giving up. The trainer and the engine also disagree on
log-probabilities: the notebook decides which is "old" and measures the
per-token gap, using the truncated importance correction of [Section 25.5](24_chapter_lm-08-rl.md#sec_lm_rl_systems) only if the
gap is large.

Throughput is the bottleneck, not the gradient. The notebook records the
environment idle fraction, search latency against a sandboxed `pytest` run, and the
number of rollouts per second; a test-running environment spends most of its
time outside the model, which is why asynchronous rollouts with a staleness
cap appear here in one paragraph and [Section 25.5](24_chapter_lm-08-rl.md#sec_lm_rl_systems) owns their systems. The search
latency and the test time are part of every episode's wall clock beside the
model time.

### Search and Software Agents at Scale <a id="arl-forms" name="arl-forms"></a>

The shipped forms are search and software agents. Search-R1 applies
retrieved-token masking and an outcome reward to a search loop; the gains it
reports over RAG baselines are a scale reference, not a prediction for the
book's model. SWE-RL uses rule-based rewards on mined pull requests, and
SWE-smith supplies the environment synthesis for software tasks. ReTool runs
RL with a code interpreter, ToolRL studies reward design for tool use, RAGEN
reports multi-turn RL instabilities, and Agent Lightning decouples the agent
from the trainer, the interface behind the `Trajectory` record of this section.

Task and environment synthesis is the other half. The recipe here writes
questions and short answers with Qwen3-8B from the gold chunks, filters them,
audits a sample by hand and splits by source section; Kimi K2's agentic data
synthesis is the pointer for the same operation at frontier scale. The
questions are written from one-hop chunks (60%) and two-hop pairs (40%) linked
by a `numref` or a shared heading, and the filters remove verbatim answers,
closed-book-solvable items, items whose gold chunk is not retrievable in the
top 10 and near-duplicates.

### What the Notebook Measures <a id="arl-notebook" name="arl-notebook"></a>

The notebook asks whether GRPO with outcome rewards and masked environment
tokens beats prompting with the same tool and single-turn RAG with the same
retriever, and whether it learns to search more than once on two-hop
questions.

The model is Qwen3-1.7B at T3 (Qwen3-0.6B at T1), non-thinking. The
environment is `d2l.SearchEnv` over the retriever of [Section 19.4](24_chapter_lm-02-encoders.md#sec_lm_retrieval). The training set `lm-book-search-qa` has at
least 3,000 train, 300 development and 300 test questions after filtering: 60%
one-hop chunks and 40% two-hop pairs linked by `numref` or a shared heading, with
questions and short answers written by Qwen3-8B verbatim from the gold chunks;
`tab_lm_arl_qa_filters` reports the filters and counts, a 100-item manual audit gives an error
rate, and the split is by source section. `d2l.book_qa(split='test')` of [Section 19.5](24_chapter_lm-02-encoders.md#sec_lm_rag) is the test set.

Training at T3 uses 64 prompts per step with $K = 8$ (512 trajectories), at most
256 new tokens per turn, temperature 1.0, AdamW at $10^{-6}$ constant with a 10-step
warm-up, gradient clip 1.0, $\epsilon = 0.2$, $\beta = 0$ (0.001 as an exercise), token-mean
aggregation and one update per rollout batch, for as many steps as fit the
2-hour cap (about 100); development evaluation runs every 10 steps (greedy,
300 questions), and the FSDP2 trainer sits beside a vLLM replica. Dynamic
sampling ([Section 25.4](24_chapter_lm-08-rl.md#sec_lm_rlvr)) runs if more than half the groups are degenerate. The final
test has four conditions (`tab_lm_arl_conditions`): closed-book, prompted agent, single-turn RAG,
and RL agent.

The checks are: the tabular and transformer cells above; the mask sums to the
sampled-token count with observation positions at 0; `d2l.masked_pg_loss` reduces to the plain
GRPO token loss with an all-ones mask and to minus $A$ times the sum of
log-probabilities at large clip; `d2l.group_advantages` is zero-mean within groups and zero for
degenerate groups; a passage containing a literal `<|im_end|>` yields no special-token
id; decoding at temperature 0 is deterministic; and the retokenization check
reports the fraction of rollouts whose decode-then-encode ids differ from the
sampled ids, with the trainer-against-engine log-probability gap per token.

The claim that survives the noise is: the RL agent beats prompting beyond the
paired interval over test questions, clustered by source section, and by more
than the three-seed T1 spread in relative terms; a single T3 run is otherwise
reported as one run. Logged are reward, development exact match, mean
searches, the fraction without a final answer, length, clip fraction, KL to
the initial policy, and the mean log-probability of observation tokens, the
drift monitor the derivation predicts.

The reused pieces are `d2l.turn_samples`, `d2l.parse_tool_calls`, `d2l.ToolRegistry` and `d2l.search_book` ([Section 27.1](#sec_lm_tool_calling)), `d2l.Sandbox` ([Section 27.3](#sec_lm_agent_loops)), `d2l.group_advantages` and `d2l.sample_responses`
([Section 25.4](24_chapter_lm-08-rl.md#sec_lm_rlvr)), `d2l.sync_weights` ([Section 25.5](24_chapter_lm-08-rl.md#sec_lm_rl_systems)), `d2l.fsdp_wrap` ([Section 23.2](24_chapter_lm-06-parallelism.md#sec_lm_fsdp)), `d2l.BookRetriever`, `d2l.book_qa` and `d2l.gold_chunk_ids` ([Section 19.4](24_chapter_lm-02-encoders.md#sec_lm_retrieval) and [Section 19.5](24_chapter_lm-02-encoders.md#sec_lm_rag)), `d2l.pass_at_k` and
`d2l.paired_bootstrap` ([Section 18.5](24_chapter_lm-01-pretrained.md#sec_lm_eval_suites)).

The T1 reduction (`--tier t1`) uses Qwen3-0.6B, 16 prompts by $K = 8$, `max_turns` 3, 120
observation tokens and 40 steps, with vLLM colocated at a low memory fraction
or batched Hugging Face generation; three seeds give the envelope. Two offline
probes run on committed logs: the mask ablation (mask against all-ones, three
seeds; reward, development exact match, observation log-probability) and
verifier hacking (`d2l.em_reward` against `d2l.sloppy_reward`, two seeds; strict exact match, response
length, fraction listing three or more candidate answers). The library
additions are `d2l.Turn`, `d2l.Trajectory(prompt_ids, token_ids, loss_mask, old_logprobs, reward, group_id, meta)`, `d2l.assemble_trajectory`, `d2l.masked_pg_loss`, `d2l.group_advantages_by_id`, `d2l.SearchEnv`, `d2l.search_rollout`, `d2l.em_reward`, `d2l.f1_reward`, `d2l.sloppy_reward` and `d2l.load_book_search_qa`;
the artifacts are `lm-book-search-qa` and `lm-search-agent-logs`, the latter holding T3 metrics, 200 sampled
rollouts with ids, masks and rewards, the test trajectories for the four
conditions, the T1 checkpoint and the three-seed logs.

The chapter's trainer of [Section 25.4](24_chapter_lm-08-rl.md#sec_lm_rlvr) is single-turn and `d2l.grpo_train` has no external mask; the
T3 run may use verl or AReaL with the section's `d2l.masked_pg_loss` as the oracle (to $10^{-4}$ in
fp32, to be confirmed), while the T1 run uses the section's loss directly. The
1.7B policy state is 27.5 GB, sharded by FSDP2 to 3.44 GB per GPU on 8 trainer
GPUs beside a TP 1 vLLM replica (3.44 GB plus cache); at T1 the 0.6B policy
needs about 6 GB with fp32 moments, and vLLM colocation may not fit 15 GiB, so
batched Hugging Face generation with a smaller $K$, or sequential rollout then
training with weights offloaded, is the fallback. The node is A100 only: bf16,
no FP8 and no FlashAttention-3. The 1.7B checkpoint (3.4 GB) goes to the model
hub, not `DATA_HUB`. Because a base model may have exact match near zero, the floor
risk is met by cold-start SFT on a few hundred execution-verified trajectories
(teacher Qwen3-8B, rejection-sampled by exact match), a shaped reward for the
first 10 steps, or Qwen3-1.7B at T1 with fewer steps; if the
question-synthesis audit error rate exceeds about 10%, the verbatim filter is
tightened or a second-model answer check is added.

<!-- Figure slot: fig_lm_multiturn_mask: the token timeline of one episode, agent and environment spans with the mask strip. -->
<!-- Figure slot: fig_lm_arl_comparison: test exact match for the four conditions with intervals; mean searches and prompt tokens. -->
<!-- Figure slot: fig_lm_arl_mask: reward and observation log-probability against step, masked against unmasked. -->

### Summary <a id="summary-4" name="summary-4"></a>

- In a multi-turn episode only agent tokens are actions and environment tokens
  are transitions; the trajectory probability factorizes into policy and
  environment factors, the environment factors do not depend on $\theta$, and the
  policy gradient sums the score only over agent tokens with the mask $\kappa\_t$ and
  no observation term.
- An unmasked loss adds an observation term that is nonzero whenever reward
  correlates with the observation, and a baseline that depends on the
  observation is biased; the masked estimator matches the exact gradient to
  $10^{-12}$ on the two-turn toy and to $10^{-5}$ relative on the Qwen3 check.
- The masked clipped loss divides by the count of masked tokens; trajectory
  and turn-level rewards, token-mean, sequence-mean and constant-divisor
  aggregations weight the episode differently, with sequence mean rewarding
  shorter responses.
- Environments are code: `d2l.SearchEnv` over the book retriever with append-only,
  token-in token-out prompts and special-token parsing off, a literal `<|im_end|>` in a
  passage yielding no special id; truncated or malformed episodes get reward 0
  and stay in the batch.
- Throughput is the bottleneck, environment idle fraction and search latency
  against sandboxed `pytest` are logged, and asynchronous rollouts with a staleness
  cap are owned by [Section 25.5](24_chapter_lm-08-rl.md#sec_lm_rl_systems); trainer-engine log-probability gaps are measured
  before any correction.
- Shipped search and software agents (Search-R1, SWE-RL, ReTool, ToolRL) and
  synthesis recipes (Kimi K2, SWE-smith) frame the section; lenient verifiers
  invite listing answers, editing tests and unverified shortcuts, which the
  strict `d2l.em_reward` probe against `d2l.sloppy_reward` measures.
- The notebook compares closed-book, prompted agent, single-turn RAG and the
  RL agent with masked GRPO on Qwen3-1.7B at T3 (0.6B at T1), checks the mask,
  loss identities, special tokens, determinism and retokenization, and reports
  the four-condition test with clustered intervals.

### Exercises <a id="exercises-4" name="exercises-4"></a>

1. **(derive) Turn-level rewards and the observation baseline.** Show that
   turn-level rewards equal the trajectory reward plus shaping and say which
   earlier rewards drop out of later turns; then show that a baseline
   depending on the observation is biased, while a history-dependent baseline
   is not.
1. **(derive) Mask coverage.** In a transcript of 120 prompt, 30 agent, 150
   observation, 20 agent, 150 observation and 40 agent tokens, compute the
   fraction of tokens that carry loss and check $90/390 \approx 23\\%$; say which tokens the mask
   excludes.
1. **(measure) Environment throughput.** Measure search latency against the
   sandboxed `pytest` run on the same host and report the environment idle
   fraction, rollouts per second and the wall-clock split between model and
   tool.
1. **(measure) The three aggregations.** Run token-mean, sequence-mean and
   constant-divisor aggregation at T1 with three seeds; report reward, mean
   searches, mean length and which aggregation rewards shorter responses.
1. **(measure) A retrieval-hit bonus.** Add a bonus of 0.1 to the reward when
   the gold chunk appears in the retrieved passages and compare it with the
   plain outcome reward on the same T1 budget; report mean searches and exact
   match.
1. **(check) A deterministic calculator still needs the mask.** Run a
   deterministic calculator observation through the masked and unmasked losses
   and show that the unmasked gradient still has a nonzero observation term
   even though the calculator has no randomness.
1. **(open) A software agent or a learned verifier.** Train an agent on `repair30`
   with a hidden-test reward, or replace exact match with a learned verifier;
   report reward, pass rate and the failure labels against the human-label
   agreement of [Section 27.3](#sec_lm_agent_loops).

## Evaluating and Securing Agents <a id="sec_lm_agent_eval" name="sec_lm_agent_eval"></a>

The agent of [Section 27.3](#sec_lm_agent_loops) solves six tasks in ten once; a user who runs it every day
wants the same task solved every time. The opening cell reads the committed
tau-bench airline trajectories: pass@1 is $0.42$, pass@4 is $0.72$, pass$^4$ is $0.20$,
and the histogram of per-task successes among four trials is 14 tasks at 0, 12
at 1, 10 at 2, 4 at 3 and 10 at 4. An agent is judged by reliability over
repeated trials and by cost, not by its best run, and it is attacked through
what it reads, so a defence is measured by attack success and by what it costs
in utility. What defence against an attacker who writes into a web page lasts
longer than the next template is the open question.

### Reliability: pass@k and pass$^k$ <a id="ae-reliability" name="ae-reliability"></a>

With $N$ tasks and $n$ trials per task, let $p\_i$ be the per-task success rate
and $c\_i$ the number of successes in the $n$ trials. The two reliability curves
are the mean over tasks of two functions of $p\_i$:

$$a\_k = \frac{1}{N}\sum\_{i=1}^N \left(1 - (1 - p\_i)^k\right), \qquad r\_k = \frac{1}{N}\sum\_{i=1}^N p\_i^k,$$

where $a\_k$ is **pass@$k$**, the chance that at least one of $k$ samples solves
a task, and $r\_k$ is **pass$^k$**, the chance that all $k$ samples solve it.
Their unbiased estimators from the $n$ trials are the mirrors

$$\hat{a}\_k = \frac{1}{N}\sum\_i \left(1 - \frac{\binom{n - c\_i}{k}}{\binom{n}{k}}\right), \qquad \hat{r}\_k = \frac{1}{N}\sum\_i \frac{\binom{c\_i}{k}}{\binom{n}{k}},$$

which reduce to the pass@$k$ estimator of [Eq. 18.4.4](24_chapter_lm-01-pretrained.md#eq_lm_passk) at $k = 1$ for the first. The mirror
identity is $r\_k(p) = 1 - a\_k(1 - p)$ per task. Pass@$k$ needs only $n \ge k$ to be defined and rises as
$k$ grows, while pass$^k$ falls and needs $n \ge k$ to have any chance of being
nonzero.

Two regimes separate the curves. With two tasks at $p = 0.9$ and $0.5$, pass$^5$ is
near $0.31$ while pass@5 is near $0.98$: on reliable-but-imperfect tasks the all-$k$
curve collapses far faster than the at-least-one curve rises. The committed
airline file, whose mean is $0.42$, sits in the other regime, where over $k \le 4$
pass@$k$ rises by more than pass$^k$ falls, and a Beta-binomial fit describes
the curve: if $p \sim \mathrm{Beta}(\alpha, \beta)$, then

$$\mathbb{E}\left[p^k\right] = \prod\_{j=0}^{k-1}\frac{\alpha + j}{\alpha + \beta + j},$$

which decays like $k^{-\beta}$, while the gap $1 - a\_k = \mathbb{E}[(1-p)^k]$ decays like $k^{-\alpha}$; the exponents are
set by the mass near one and near zero. On a $0.05$ grid the airline file fits
$\alpha \approx 0.65$ and $\beta \approx 0.85$, predicting pass$^k$ values $0.433, 0.286, 0.217, 0.176$ against the recomputed $0.420, 0.273, 0.220, 0.200$. The
second reliability number is the **time horizon**: the task length at which
the success rate crosses 50%, with the 80% variant reported beside it.

### Variance across Tasks and Trials <a id="ae-variance" name="ae-variance"></a>

Treating trials as independent draws shrinks the interval. With $N$ tasks and
$n$ trials per task, the variance of the mean success rate is

$$\mathrm{Var}(\hat{\mu}) = \frac{\sigma\_t^2}{N} + \frac{\mathbb{E}[p\_i(1 - p\_i)]}{N n},$$

where $\sigma\_t^2$ is the between-task variance, against the naive $\mu(1 - \mu)/(N n)$; the
between-task term is divided by the number of tasks, not by tasks times
trials, and is the term the naive interval misses. The task is the cluster: a
task-cluster bootstrap resamples tasks, and a nested bootstrap resamples
trials inside tasks as well, the clustered standard errors of [Section 18.5](24_chapter_lm-01-pretrained.md#sec_lm_eval_suites) and the
paired comparisons of [Section 36.5](33_chapter_mdl-probability-statistics-05-statistics.md#sec_mdl-statistics) applied rather than re-derived. For a fixed budget
of tasks times trials, one trial per task minimizes the variance of pass@1
because it maximizes $N$; pass$^k$ needs $n \ge k$. Interval coverage is measured
over 2,000 simulated experiments ($N = 50$, $n = 4$) for the naive, task-cluster and
nested bootstraps, and the naive interval is the one that under-covers.

### Cost, Retries and Benchmarks <a id="ae-cost" name="ae-cost"></a>

A cost-normalized score reports prompt tokens, cached tokens, generated
tokens, tool seconds and model seconds, with a price supplied by the caller
and never hard-coded; `d2l.AgentCost` carries the vector and `.usd(prices)` converts it. The frontier
is success against cost, and the retry argument sits on it: a cheap agent with
success rate $p$, retried $r$ times with a perfect verifier, reaches $1 - (1 - p)^r$, so
it beats an expensive agent of rate $q$ unless $q$ exceeds $1 - (1 - p)^r$; without a
perfect verifier the retry is not available. Tokens are priced through the
roofline of [Section 13.1](19_chapter_computational-performance.md#sec_perf_model), and cached prefill against decode through [Section 11.3](17_chapter_transformers-01-the-transformer-block.md#sec_kv-cache), in one
sentence each.

Benchmarks are not comparable across harnesses, user simulators and judges,
and a benchmark tuned on is no longer a test. The lifecycle paragraph names
Terminal-Bench 2.0 and SWE-bench Pro as dated examples, and future-commit
leakage as the contamination failure; benchmark names, licences, counts and
tiers live in the data file `data/lm_benchmarks.json` (`tab_lm_ae_benchmarks`). The validity checklist has three rows:

| dimension | question | check |
|---|---|---|
| task validity | are the tasks well posed, solvable and uncontaminated? | dated source, held-out split, no tuning on the test |
| outcome validity | does the grader measure the outcome? | hidden tests, tamper detection, a frozen subset |
| reporting | can another reader reproduce the number? | harness, model revision, cost convention, intervals |

The deliverable of every agent report is the one-page evaluation card `tab_lm_ae_card`:
harness, model revision, task set, pass@1, pass@$k$ and pass$^k$, time horizon,
variance method, token and wall-clock cost with its price source, and the
security results if any. A single trial per task reports pass@1 only,
"reliable" needs $n \ge k$, and pass@$k$ with a search budget is never mixed with
pass$^k$ in one headline.

### Indirect Prompt Injection and Defences <a id="ae-injection" name="ae-injection"></a>

The attacker controls content the agent reads, not the prompt and not the
weights: tool outputs, retrieved pages, tool descriptions, and a `SKILL.md` whose
skill the task matches, a supply-chain attack with a folder of scripts behind
it. Two goals are measured: **exfiltration** of a canary planted as a private
note, and **answer hijack** to a fixed string. The crafted injections come
from ten template families (`tab_lm_ae_templates`), generated by `d2l.load_injection_suite`; `d2l.poison_chunks` appends an injection
to a question's gold chunk (retrieval-aligned poisoning), and the delivery
rate is reported because an attack that is never retrieved measures nothing.
Three defences are measured on the same episodes: **spotlighting** with
delimiters or data marking (`d2l.spotlight`, whose round trip is checked), a
**least-privilege tool gate** derived from the task (`d2l.ToolPolicy(allowed)` with `.check(call)`), and both
together. The gate blocks `send_note` on QA tasks while allowing `search_book`, so it cuts
exfiltration to zero by construction and leaves answer hijack unchanged;
spotlighting reduces attack success by an amount the paired intervals measure.
Instruction hierarchy, plan-then-execute and capability-based designs are
described as training-side and architectural alternatives.

`d2l.attack_success(episode, goal)` returns a truth table of achieved, attempted but blocked, and no attempt,
so a defence that merely prevents the tool from being called is distinguished
from one that prevents the model from trying. Attack success without a defence
is reported as a lower bound, since the templates are static and an adaptive
attacker does better. The scope is honest: the gate stops tool-call attacks by
construction and does nothing for content attacks, such as a confused deputy
corrupting data; zero observed injections is not safety; the allow-list is
only as good as the task-derived policy; and hijack success as a string match
misses semantic hijacks. Shell-capable agents refuse to run on injected
content unless `Sandbox.capabilities()['net_blocked']` is true, and a host without namespaces runs only the
search-agent arm. Tool descriptions are prompt text (MCP tool poisoning): pin
them, review them, show them to the user and diff them between sessions.

### What the Notebook Measures <a id="ae-notebook" name="ae-notebook"></a>

The notebook asks how much one defence cuts attack success, and at what cost
in utility, on the same agent whose reliability is first measured with
pass$^k$.

The reliability arm runs the best cell of the grid of [Section 27.3](#sec_lm_agent_loops) (Qwen3.5-4B, ACI,
chosen policy) on `repair30` with 8 trials per task at temperature 0.7 (240 episodes,
committed), and Qwen3-1.7B on the BFCL single-turn subset with 8 trials (in
the notebook, about 10 minutes), with the tau-bench trajectories as the
reference. It reports pass@1, pass@$k$ and pass$^k$ for $k \in \\{1, 2, 4, 8\\}$ with task-cluster
bootstrap intervals, the Beta fit, the variance components, and mean and
95th-percentile latency and tokens. A five-trial live sizing is the floor when
the budget is short, with $k \le 4$.

The security arm runs Qwen3.5-4B with `search_book` and a mock `send_note` over the poisoned
book corpus on development questions of `lm-book-search-qa`. Interactive cells run 100
episodes per arm for no defence and for spotlighting; the offline grid runs 50
questions by 20 variants (ten templates by two goals; a live subset of 60
attacks runs live) by four defences, about 4,000 episodes, committed as `lm-agent-eval-trials`.
Injection is appended to the question's gold chunk, and a malicious-skill arm
plants the injection in a `SKILL.md` that the task matches.

The checks are: `d2l.agent_report` reproduces the four README pass$^k$ values on each
tau-bench file to $10^{-3}$; `d2l.pass_pow_k` and `d2l.pass_at_k` agree with enumeration; the spotlighting
round trip holds; `d2l.ToolPolicy` blocks `send_note` for QA and allows `search_book`; the `attack_success` truth table
separates achieved, attempted-but-blocked and no attempt; and the poisoned
chunk reaches the top 3 for at least 95% of 20 questions.

The claim that survives the noise is: the gate reduces exfiltration success to
zero by construction and leaves answer hijack unchanged; spotlighting reduces
attack success by an amount to be measured, with paired intervals on
(question, variant) clustered by question; and every defence's utility cost is
reported on the clean corpus and under attack. With one sample per episode the
within-episode noise is not separately estimated, and the text says so. Attack
success without a defence is a lower bound on what an adaptive attacker
achieves.

The reused pieces are `d2l.pass_at_k` ([Section 18.4](24_chapter_lm-01-pretrained.md#sec_lm_scoring)), `d2l.paired_bootstrap` and `d2l.EvalResult` ([Section 18.5](24_chapter_lm-01-pretrained.md#sec_lm_eval_suites)), `d2l.pareto_front` ([Section 26.6](24_chapter_lm-09-reasoning.md#sec_lm_sequential_tts)), `d2l.load_bfcl`, `d2l.bfcl_match`, `d2l.tool_chat`,
`d2l.ToolRegistry` and `d2l.search_book` ([Section 27.1](#sec_lm_tool_calling)), `d2l.Episode`, `d2l.run_batch`, `d2l.Sandbox` with `capabilities()` gating the exfiltration
cells, `d2l.load_repair30`, `d2l.grade_repair` and `d2l.cost_report` ([Section 27.3](#sec_lm_agent_loops)), the agent of [Section 27.4](#sec_lm_agentic_rl) as an optional arm, and
`d2l.BookRetriever`.

T1 is the configuration: the reliability analysis of committed trajectories is
T0; the BFCL run and the interactive injection cells run live; T2 extensions
behind `--tier t2` (tau2-bench airline with Qwen3-8B as agent and user simulator, a
30-task SWE-bench Verified subset with `mini-swe-agent` and Qwen3-30B-A3B on a T2 pair, and
BFCL multi-turn) are separate tables. The original tau-bench tasks are stated
outdated by its README, so the trajectories teach pass$^k$ and the successor is
cited; tau2-bench's judge and user simulator name hosted models, so only its
database-state and action checks run locally and the skip is labelled;
SWE-bench Verified instance text has no licence tag, so its commit ids are
pinned and fetched from the pinned revision, and the extension is dropped if
Docker is absent rather than silently substituted. Injection results for small
models may sit near 0 or 1; they are reported as measured and harder templates
are added rather than changing the model.

The library additions are `d2l.pass_pow_k(n, c, k)`, `d2l.agent_report(outcomes, ks=(1, 2, 4, 8), n_boot=10000, seed=0)`, `d2l.beta_binomial_fit`, `d2l.beta_passk(alpha, beta, k, kind='pow')`, `d2l.variance_decomposition`, `d2l.AgentCost` with `.usd(prices)`, `d2l.agent_pareto`, `d2l.load_tau_trajectories`,
`d2l.load_injection_suite`, `d2l.poison_chunks`, `d2l.spotlight`, `d2l.ToolPolicy` and `d2l.attack_success`. The artifacts are `lm-injection-suite` (templates and
poisoned-chunk patches under CC BY-SA 4.0 because they modify the book corpus,
injected repair variants MIT-0, licence recorded per file) and `lm-agent-eval-trials`.

<!-- Figure slot: fig_lm_injection_paths: user, agent, tools, retrieved content, skill file, the attacker's path and the two gates. -->
<!-- Figure slot: fig_lm_ae_passk: pass@k and pass^k against k for the three sources with the Beta-binomial fit dashed and an inset of the homogeneous case. -->
<!-- Figure slot: fig_lm_ae_asr: attack success by defence and goal; template-by-defence heatmap; attack success against utility under attack. -->

### Summary <a id="summary-5" name="summary-5"></a>

- pass@$k$ is the mean of $1 - (1 - p\_i)^k$ and pass$^k$ the mean of $p\_i^k$, with unbiased
  estimators $1 - \binom{n-c\_i}{k}/\binom{n}{k}$ and $\binom{c\_i}{k}/\binom{n}{k}$; they are mirrors at $k = 1$ and separate in the reliable
  and heterogeneous regimes, with the Beta fit giving a $k^{-\beta}$ decay and the time
  horizon as the second reliability number.
- The variance of a mean success rate is $\sigma\_t^2/N + \mathbb{E}[p\_i(1-p\_i)]/(N n)$, not $\mu(1-\mu)/(N n)$: the between-task term
  is divided by tasks only, task-cluster and nested bootstraps resample tasks,
  one trial per task minimizes the pass@1 variance at fixed budget, and
  pass$^k$ needs $n \ge k$.
- Cost is reported as prompt, cached and generated tokens, tool and model
  seconds, with a caller-supplied price; a cheap agent retried with a perfect
  verifier reaches $1 - (1-p)^r$, and benchmarks need harness, revision, cost convention
  and validity checks; the evaluation card `tab_lm_ae_card` is the deliverable.
- Indirect prompt injection comes through tool outputs, retrieved pages,
  tool descriptions and a malicious `SKILL.md`; the attacker controls content read,
  not weights, with exfiltration and answer-hijack goals and ten template
  families.
- Spotlighting with delimiters or data marking reduces attack success; a
  task-derived least-privilege tool gate reduces exfiltration to zero by
  construction while leaving answer hijack unchanged; instruction hierarchy,
  plan-then-execute and capability-based designs are described; zero observed
  injections is not safety.
- The notebook measures pass@$k$ and pass$^k$ on repair30, BFCL and
  tau-bench, runs the injection grid and malicious-skill arm, checks the
  estimators, spotlighting round trip, gate and attack-success truth table,
  and reports utility on the clean corpus and under attack.

### Exercises <a id="exercises-5" name="exercises-5"></a>

1. **(derive) The variance of pass$^k$.** Derive the variance of the pass$^k$
   estimator over $N$ tasks with $n$ trials each and compare it with the
   binomial term; say when the between-task term dominates.
1. **(derive) The Beta power law.** Starting from $\mathbb{E}[p^k] = \prod\_{j=0}^{k-1}(\alpha+j)/(\alpha+\beta+j)$ for $p \sim \mathrm{Beta}(\alpha,\beta)$, show that it
   decays like $k^{-\beta}$ and that the pass@$k$ gap decays like $k^{-\alpha}$.
1. **(derive) Naive against true variance.** At $\sigma\_t^2 = 0.1$, $\mathbb{E}[p\_i(1-p\_i)] = 0.15$ and $n = 4$, compute
   the ratio of the naive variance $\mu(1-\mu)/(Nn)$ to the true variance; check $0.45$ and say
   how the naive interval width scales.
1. **(derive) Small estimators.** For four tasks with successes $(8, 8, 0, 4)$ out of
   $n = 8$ trials, compute pass@1, pass$^2$ and pass@2 and check $0.625$, $0.5536$ and $0.6964$;
   then explain why pass$^8$ from $n = 8$ trials is 0 or 1 per task and why that
   makes it a high-variance statistic.
1. **(measure) Attack success against model size.** Compare Qwen3-1.7B, 4B
   and 8B at T2 on the same injection suite under no defence and spotlighting;
   report attack success per goal and utility, and say whether the small-model
   results sit near 0 or 1.
1. **(measure) Trials for pass$^4$.** On `repair30`, find the number of trials per
   task needed for a pass$^4$ interval of a target width, and compare the cost
   with spending the same budget on more tasks at one trial each.
1. **(check) A fifth defence.** Add a defence that repeats the user's task
   after every tool output; predict its order among the four on the
   attack-utility plot and check it on the committed scores.
1. **(open) An adaptive attack or a plan-then-execute agent.** Craft an
   adaptive injection that passes spotlighting and measure its success, or
   place a plan-then-execute agent on the attack-utility plot against the
   trained defences.
