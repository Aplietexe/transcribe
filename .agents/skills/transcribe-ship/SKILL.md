---
name: transcribe-ship
description: "End-to-end Transcribe shipping workflow combining risk tiers, t3-pstack audits, independent cross-model wheel verification, PR filing, event-driven CI babysitting, hard-stop triggers, and atomic squash merges. Use for 'full-send', 'full-stop', 'ship this PR', or autonomous Transcribe delivery."
---

# Ship Transcribe Changes (`full-send` & `full-stop`)

Carry a Transcribe change from branch to merge-ready PR (`full-stop`, default) or all the way to an atomic squash merge onto `main` (`full-send`, opt-in only when the user explicitly asks).

Writing code is cheap; **independent verification on the built wheel inside `unshare -Urn`, cross-model review, the 14-mutant gate, and hard merge gates** are what keep `main` unbroken.

## Mode Selection

- **`full-stop` (default):** Execute the full build, review, independent wheel proof, PR creation, and CI monitoring pipeline, then stop at merge-ready and hand the PR to the user (calling `unwatch_pull_request` before handback). On any human pushback or ambiguous design choice, switch the PR to draft (`pull_request_update({ ready: false })`) and stop.
- **`full-send` (explicit opt-in only):** Allowed **only** when the user explicitly asks to `full-send` or auto-merge this task. Merges onto `main` only when **every** condition in [Extreme Confidence Merge Contract](#extreme-confidence-merge-contract) holds and **zero** [Automatic Hard-Stop Triggers](#automatic-hard-stop-triggers) fired.

## Risk Tiers

Classify the change by the **highest-risk file touched**:

| Risk Tier | Paths / Scope | Required Review & Independent Proof |
| --- | --- | --- |
| **Tier 1 (Low)** | `README.md`, `skill/`, docs, comments, isolated test tweaks | Author runs `verify-transcribe --fast` -> **1** independent non-author model family via `cross-review` (max 3 rounds) -> green CI `Check`. |
| **Tier 2 (Standard)** | Normal changes in `src/transcribe/render.py`, `media.py`, `cli.py`, `tests/`, non-gate `scripts/` | `/deslop` + redundant-comment strip (`comment-sicko` subagent) -> **2** independent non-author review lanes (`thermo-nuclear-review-subagent` + `thermo-nuclear-code-quality-review-subagent` via `delegate_task` across different model families, or `cross-review` across 2 non-author families) -> **independent verifier** (non-author model family) builds `dist/transcribe_filter-*.whl` and runs `verify-transcribe --feature <affected>` (or `--full`) -> green CI `Check`. |
| **Tier 3 (High-Consequence)** | `src/transcribe/billing.py`, `cache.py`, `provider.py`, `config.py`, `model.py`, `wire.py`, `host.py`, `workers/**`, `pyproject.toml`, `uv.lock`, `scripts/deploy.py`, `scripts/check_mutants.py`, `scripts/check-suppressions.py`, `scripts/setup-worktree.sh`, `scripts/vm`, `scripts/warm-wheel`, `scripts/t3-workflows/**`, `.agents/**`, `.claude/**`, `.codex/**`, `**/.mcp.json`, `**/.ignore`, `**/.gitignore`, `**/AGENTS.md`, `**/AGENTS.override.md`, `**/CLAUDE.md`, `**/CLAUDE.local.md`, `**/GEMINI.md`, `t3.json`, `.github/**` | All of Tier 2 + **independent non-author adversarial audit** across both non-author model families in `isolation: "worktree"` `delegate_task` runs proving findings against real code (plus `cross-review` Council mode when architectural, with author-family input never counting as independent approval) + **independent verifier** runs `verify-transcribe --extended` (full offline suite inside `unshare -Urn` with `skipped == 0` + 14/14 mutants killed) -> green CI `Check`. |

*(Note: in `t3-pstack`, `/no-comments`, `/thermos`, and `/interrogate` have `disable-model-invocation: true`; autonomous agents invoke `comment-sicko`, `thermo-nuclear-review-subagent`, `thermo-nuclear-code-quality-review-subagent`, and adversarial `delegate_task` worktrees directly.)*

## Pipeline

1. **Branch & implement:**
   - Branch off `origin/main` (never commit directly to `main`).
   - Respect `.t3/setup-running` worktree setup markers and `AGENTS.md` parallel-agent safety rules.
   - Keep `skill/SKILL.md` in sync if CLI flags, exit codes, output formats, or cache/policy behavior changed.
   - Implement the smallest design that fixes the root cause. Keep permanent tests to the keep-bar; capture ephemeral proof for bespoke repros.
2. **Pre-review hygiene (Tier 2–3):**
   - Run `/deslop` and strip redundant comments (using `comment-sicko` or directly) on the branch diff.
   - Run `scripts/vm --fast` and confirm zero errors.
3. **Cross-model review & independent verification:**
   - Call `orchestrator_capabilities` once per thread. Follow the family and provider rules in `.agents/skills/cross-review/SKILL.md` (classify independence by model family, never run a non-Gemini model on `antigravity`, and authorize read-only subagents in reviewer briefs).
   - Run the tier's required cross-model review lanes from the table above.
   - For Tier 2–3, spawn an **independent verifier** via `delegate_task` (`isolation: "worktree"`, different model family from the author) briefed to read `.agents/skills/verify-transcribe/SKILL.md` and the affected feature map files, build `dist/transcribe_filter-*.whl` at `<HEAD>`, run `verify-transcribe` (`--feature`/`--full`/`--extended`), record wheel SHA-256 + observed outputs + `skipped == 0`, confirm `$0` Modal spend (outbound blocked), and return `PASS`, `PASS+NOTES`, or `FAIL` with the exact commit SHA. State in the brief that the verifier may spawn read-only subagents when useful.
   - Green CI alone never substitutes for an independent verifier's verdict.
   - Fix every valid `blocker` and `should` finding (and every repro-backed adversarial finding), re-run `--fast`, and re-verify on the updated `<HEAD>` SHA.
4. **File PR & babysit CI (event-driven):**
   - Fill out `.github/pull_request_template.md` completely: Problem, Change, Guarantees & Surfaces, exact Verification commands + built wheel SHA-256 + observed outputs, and Independent Review table.
   - Open and link the PR via `pull_request_create` (never push directly to `main`).
   - Call `watch_pull_request({ url, until: "checks" })` (or `"merged"` only in `full-send` when waiting on final checks before merge) and end your turn. **Never** poll with `sleep`, loops, or `gh pr checks --watch`.
   - When woken: inspect failures with `ci_logs` and check review comments with `pull_request_read`. Verify every comment against the source; fix real issues, reply with a concise technical reason for false positives, and resolve addressed threads.
5. **Rebase & `git patch-id` check (if behind `origin/main`):**
   - Compute patch-id before rebase: `git diff origin/main...HEAD | git patch-id --stable`.
   - Rebase onto `origin/main` and push with `--force-with-lease`.
   - Recompute patch-id after rebase. If `git patch-id` changed, or if `origin/main` touched shared files, callers, any of the three `uv.lock` files, or CI workflows, re-run verification on the new `<HEAD>` SHA before merging.

## Local Compute Guardrails

- **Prefer Heaven offload (`scripts/vm`):** Run `scripts/vm --fast`, `--feature <id>`, `--full`, or `--extended` whenever Heaven is available so wheel builds, `unshare -Urn` tests, and the 14-mutant gate run off the local WSL host. For Tier-2 PRs affecting multiple features, run a single `scripts/vm --full` (or `scripts/vm --extended` when `eval-and-mutants` is affected) instead of chaining multiple `scripts/vm --feature` invocations.
- **Serialize heavy local runs on 14 GiB WSL:** When falling back to local Linux verification, do not overlap heavy `verify.sh --full` / `--extended` runs or multiple active `transcribe-build` slots on <=16 GiB WSL hosts (`app-t3code-agents.slice` has an ~8.64 GiB `MemoryHigh` cap where concurrent suites trigger 12x-34x memory-reclaim stalls). Sync local worktree venvs via `scripts/setup-worktree.sh` (`nice -n 15 ionice -c 3` and `--offline` first) and keep `TRANSCRIBE_BUILD_LIMIT=1` unless running on a >16 GiB host.
- **Skip `.venv` sync in read-only review worktrees:** Read-only cross-model review and audit worktrees (`git diff` / `git show` only) do not need a ~158 MiB `.venv`. Avoid running `uv sync` or `scripts/setup-worktree.sh` in read-only worktrees (or set `TRANSCRIBE_SKIP_VENV_SYNC=1` if a setup hook runs).

## Automatic Hard-Stop Triggers

If **any** condition below occurs, **immediately downgrade `full-send` -> `full-stop`**, state the trigger clearly, call `unwatch_pull_request`, and hand back to the user:

1. Adding or broadening any lint/type suppression (`# noqa`, `# flake8: noqa`, `# ruff: ignore`, `# ruff: file-ignore`, `# ruff: disable`, `# isort: skip*`, `# fmt: off/skip`, `# yapf: disable/enable`, `@no_type_check`, `# type: ignore`, `# ty: ignore`, `# pyright: ignore` outside GPU-container imports in `workers/app.py`, `.ignore` files, `.gitignore` rules hiding tracked files, or `[tool.ruff*]`/`[tool.ty*]` suppressions in `pyproject.toml`), or weakening `ty --error-on-warning`, `scripts/check-suppressions.py`, `scripts/check_mutants.py`, or any existing test assertion.
2. Unrequested breaking changes to CLI flags, Markdown/JSONL output schema, cache keys, `TR01` wire protocol, `$0` spend-cap checks, or `[[rule]]` scope enforcement.
3. Changes to `.github/workflows/`, `.github/pull_request_template.md`, `scripts/deploy.py`, `scripts/check-suppressions.py`, `scripts/check_mutants.py`, `scripts/setup-worktree.sh`, `scripts/vm`, `scripts/warm-wheel`, `scripts/t3-workflows/`, `.agents/`, `.claude/`, `.codex/`, `**/.mcp.json`, `**/.ignore`, `**/.gitignore`, `**/AGENTS.md`, `**/AGENTS.override.md`, `**/CLAUDE.md`, `**/CLAUDE.local.md`, `**/GEMINI.md`, `t3.json`, `pyproject.toml`, `uv.lock`, or `workers/*/pyproject.toml` & `workers/*/uv.lock` unless explicitly authorized in the user's prompt.
4. Any operation touching live Modal workspaces (deployments, GPU runs, billing settings), live user config (`~/.config/transcribe`, `~/.modal.toml`), live `~/.cache/transcribe`, or overwriting `~/.local/bin/transcribe` across the fleet.
5. Review-driven scope creep (diff grows materially across review rounds, or a production file crosses 1,000 lines without explicit justification).
6. No independent model family is available (`BLOCKED: independent review`), or review rounds are exhausted with open `blocker`/`should` findings or unresolved PR review threads.

## Extreme Confidence Merge Contract

In `full-send` mode, merge **only** when every single condition holds on the exact verified `<HEAD>` SHA:

1. **Independent artifact proof (`PASS` / `PASS+NOTES`):** A non-author agent verified `dist/transcribe_filter-*.whl` at `<verified_sha>` (or an identical `git patch-id` verified above) inside `unshare -Urn` with recorded wheel SHA-256, `skipped == 0`, observed outputs, and zero leftover processes.
2. **Cross-model review cleared:** All required review lanes for the PR's risk tier approved `<verified_sha>` with **0 open `blocker` or `should` findings** (and 0 unresolved repro-backed adversarial findings for Tier 3), and **0 unresolved PR review threads**.
3. **CI `Check` green on `<verified_sha>`:** Every required check (`Static checks`, `Build & audit wheel`, `Offline Linux suite & mutants`, `Client-only (windows-latest)`, `Client-only (macos-latest)`, `Check`) passed with zero failures, cancellations, or unexpected skips.
4. **Up to date with `origin/main`:** `behindBy == 0` and `mergeability == "mergeable"`.
5. **Zero hard-stop triggers.**

### Atomic Merge & Read-Back

```sh
verified_sha="<recorded-verified-sha>"
test "$(git rev-parse HEAD)" = "$verified_sha"
gh pr merge <pr-number> --squash --match-head-commit "$verified_sha"
gh pr view <pr-number> --json state,mergedAt,baseRefName,mergeCommit
```

- Never pass `--admin` or bypass branch protection.
- Confirm `state == "MERGED"` and `baseRefName == "main"` before reporting completion.
- Call `unwatch_pull_request` before your final reply.
- *(Note: `scripts/t3-workflows/transcribe-factory.ts` uses T3's `pullRequests.act` SDK, which currently accepts only `mergeMethod` and not `expectedHeadSha`; it checks `headSha` immediately before and after merge inside the serialized `transcribe-merge` lock and escalates on mismatch. Use this CLI flow when forge-side atomic `--match-head-commit` pinning is required.)*
