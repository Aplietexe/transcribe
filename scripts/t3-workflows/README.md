# Transcribe T3 Code Durable Workflows

`transcribe-factory.ts` defines two durable T3 Code workflows (Effect v4 `effect/workflow`) kept version-controlled inside Transcribe:

1. **`transcribe-factory`** — manual or invoked multi-model pipeline:
   - **Active build pool (`within("transcribe-build", { limit: 2 })`):** limits concurrent implement/review/fix runs without letting parked 3-day human approvals block new runs.
   - **Author (`claudeAgent/claude-fable-5-2`, `effort: xhigh`):** starts in an isolated worktree off `origin/main`, implements the task, keeps `skill/SKILL.md` in sync, runs `/deslop`, strips redundant comments, runs `verify-transcribe --fast`, commits, pushes, and opens the PR using `.github/pull_request_template.md`. The workflow reads the canonical 40-char `headSha` directly from the forge.
   - **Review & proof loop (up to 3 rounds):**
     1. **Independent Verifier (`codex/gpt-6.3-astra`, `reasoningEffort: xhigh`):** checks out the exact forge `headSha` in a fresh worktree, independently assesses risk tier, reviews correctness/invariants, and runs `verify-transcribe` (`--fast` / `--feature` / `--full` / `--extended`) on the built wheel inside `unshare -Urn` ($0 Modal spend).
     2. **Third-Family Auditor & Proof Checker (`antigravity/gemini-4-neon`, `thought_level: xhigh`):** read-only audit in a fresh worktree inspecting both the code diff against `AGENTS.md` / hard-stop rules (`verdict: APPROVE | CHANGES_REQUESTED`) **and** Astra's captured proof (`proofVerdict: VALID | INSUFFICIENT`) separately.
     3. **Branch on outcome:** if there are code findings, the workflow resumes Fable's original thread (`fix-rN`), reads the new forge `headSha`, and enters the next round. If code is clean and only proof was `INSUFFICIENT` (or the tier was upgraded), the workflow skips Fable and re-runs Astra directly with Neon's proof feedback.
   - All three roles are explicitly permitted to spawn subagents when useful (`antigravity` only runs Gemini models).
   - **CI wait & serialized merge gate (`within("transcribe-merge", { limit: 1 })`):** once a round clears cleanly, waits on `Check`, posts a factory gate summary comment, asks for human approval outside all locks unless `autoMerge: true` with zero hard-stop triggers, checks `open`, `!isDraft`, `base=main`, `headSha`, `mergeable`, and `baseComparison === "up-to-date"`, squash-merges via `step.try` + `pullRequests.act`, and reads back `state === "merged"` and `headSha`.
2. **`transcribe-issue-factory`** — triggers automatically when a GitHub issue labeled `transcribe-auto` is opened in this project, invoking `transcribe-factory` with `autoMerge: false` so every issue-driven PR pauses for your merge click.

## Setup

1. From `main`, copy the workflow into T3 Code's watched workflows directory (`~/.t3/workflows/` or `$T3CODE_WORKFLOWS`):
   ```sh
   bash scripts/t3-workflows/install.sh
   ```
   *(Installed as a copy, not a symlink, so branch switches in `~/code/transcribe` cannot break parked runs. Bump `version` in `transcribe-factory.ts` before reinstalling if active runs exist.)*
2. Turn on **Settings -> Labs -> Workflows** in T3 Code.
3. If Transcribe does not live at `~/code/transcribe`, set `TRANSCRIBE_PROJECT_DIR=/path/to/transcribe` in the **T3 Code server's environment**.

## Manual Start

```sh
t3 workflow start transcribe-factory \
  --key feat-my-change \
  --input '{"title":"Short title","brief":"What to build and why","riskTier":"tier2","autoMerge":false}'
```

Set `"autoMerge": true` only when you explicitly want `full-send` behavior; any hard-stop trigger still pauses for human approval.
