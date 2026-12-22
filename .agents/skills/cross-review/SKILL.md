---
name: cross-review
description: "Run an independent cross-model code review loop (or a 3-family parallel council audit) for Transcribe changes using T3 Code delegate_task. Picks a different model family from the author, enforces blocker/should/nit severities, and halts on scope creep or missing independent providers."
---

# Cross-Model Review

Get an independent audit from at least one model family other than the author before calling a Transcribe change ready to merge.

## Model Selection

1. Call `orchestrator_capabilities` once per thread to see available providers and models.
2. Identify the author's **model family** by model name, not provider wrapper (`claude-*` = Claude, `gpt-*` = OpenAI/Codex, `gemini-*` = Gemini).
3. **`antigravity` must never run a non-Gemini model.** Never select `antigravity/claude-*`; always run Claude models via `claudeAgent` and Gemini models via `antigravity`.
4. Choose reviewer(s) from **different** model families using this panel (unless the user explicitly overrides a model):
   - **Codex:** `codex` / `gpt-6.3-astra` (`reasoningEffort: "xhigh"`)
   - **Claude:** `claudeAgent` / `claude-opus-5-6` (`effort: "xhigh"`)
   - **Gemini:** `antigravity` / `gemini-4-neon` (`thought_level: "xhigh"`)
5. **Hard gate:** Every review must include at least one model family different from the author's, and an author-family review never counts as independent approval. If no non-author model family is available in `orchestrator_capabilities`, stop immediately and return `BLOCKED: independent review`.

## Modes

### 1. Review Loop (default)

Use for Tier 1–2 changes, or after fixing findings from `/thermos` or `/interrogate`.

- **Round budget:** Max **3 rounds** for Tier 1–2 changes; max **5 rounds** for manual Tier 3 high-consequence changes (`billing.py`, `cache.py`, `provider.py`, `config.py`, `model.py`, `wire.py`, `host.py`, `workers/**`, `pyproject.toml`, `uv.lock`, `scripts/deploy.py`, `scripts/check_mutants.py`, `scripts/check-suppressions.py`, `scripts/setup-worktree.sh`, `scripts/t3-workflows/**`, `.github/**`, `.agents/**`, `.claude/**`, `.codex/**`, `**/.mcp.json`, `**/.ignore`, `**/.gitignore`, `**/AGENTS.md`, `**/AGENTS.override.md`, `**/CLAUDE.md`, `**/CLAUDE.local.md`, `**/GEMINI.md`, `t3.json`). *(Automated `scripts/t3-workflows/transcribe-factory.ts` caps at `MAX_REVIEW_ROUNDS = 3` before escalating to a human.)*
- **Fresh delegate per round:** Every round is a **new** `delegate_task` (`role: "review"`, read-only — reviewer must not edit files). Never reuse an old reviewer thread with `t3_thread_send`.
- **Brief contents:** Include:
  1. Target commit SHA (`git rev-parse HEAD`) and base branch (`origin/main`).
  2. Exact `git diff origin/main...HEAD` (or file list + diff summary when large) and affected `AGENTS.md` guarantees.
  3. Previous round's findings and your responses/fixes (so the reviewer re-verifies fixes and checks for regressions without repeating resolved points).
  4. Instructions to report findings strictly as:
     - `blocker` — correctness bug, spend-cap or duplicate-submission invariant violation, provenance/validation bypass, silent skip, lint/suppression/mutant weakening, or broken CLI/wire/cache contract.
     - `should` — real edge case, missing boundary validation, misleading error/doc/skill drift, or structural complexity that makes bugs easy to write.
     - `nit` — optional polish (never blocks merge).
  5. Explicit permission to use read-only subagents when the reviewer deems it useful (e.g., to trace callers, inspect invariants across modules, or investigate edge cases in parallel).
  6. Instructions to return `APPROVE` (0 blockers, 0 shoulds) or `CHANGES_REQUESTED` with exact `file:line` citations and concrete failure scenarios.
- **After each round:**
  - Verify every finding against the actual code before editing. Fix real `blocker` and `should` findings; record concise technical rebuttals for any false positive.
  - **Scope-creep guard:** If review-driven fixes materially bloat the diff (e.g., >50% net line growth outside tests, or a production file crossing 1,000 lines without justification), stop the loop and surface the tradeoff to the user instead of spiraling.
  - Re-run `bash .agents/skills/verify-transcribe/scripts/verify.sh --fast` after every edit round before starting the next review round.
- **Exit:** Stop when the reviewer returns `APPROVE` on the exact `<HEAD>` SHA (0 open `blocker`, 0 open `should`), or when the round budget is exhausted (downgrade to human review).

### 2. Council Mode (`council` / 3-family audit)

Use for architectural proposals, protocol/cache/worker redesigns, or high-consequence Tier 3 PRs.

1. Launch 2–3 read-only `delegate_task` reviewers in parallel (`mode: "async"`, `role: "review"`): include all available **non-author** model families (required), and optionally include the author's family only as a third perspective for architectural proposals (never counted as independent approval).
2. Give every reviewer the exact same commit SHA, diff, intent, and `AGENTS.md` checklist. Explicitly state that reviewers may spawn read-only subagents when they deem it useful, and ask each to return:
   - Score out of 10 (`X/10`)
   - Prioritized `blocker` / `should` / `nit` findings with exact `file:line` evidence
   - Explicit check of Transcribe's core guarantees ($0 spend protection, single-submission/no duplicate GPU billing, provenance + result validation, project scope + wire framing) and hard-stop triggers.
3. Wait for all reviewers without polling, deduplicate overlapping findings (weight multi-family agreement highest), resolve disagreements against the source code, and report the synthesized verdict with each reviewer's model and score.

## Output Format

Record the review outcome so it pastes cleanly into `.github/pull_request_template.md`:

```markdown
- Author model / harness: <model> (<harness>)
- Reviewer model(s) / verdict / reviewed SHA: <model(s)> — APPROVE | CHANGES_REQUESTED @ <short-sha> (round N/M)
- Open `blocker` or `should` findings: <count>
```
