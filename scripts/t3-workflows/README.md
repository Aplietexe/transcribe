# Transcribe T3 Code Durable Workflows

`transcribe-factory.ts` defines two durable T3 Code workflows (Effect v4 `effect/workflow`) kept version-controlled inside Transcribe:

1. **`transcribe-factory`** — manual or invoked multi-model pipeline:
   - **Active build pool (`within("transcribe-build", { limit: 2 })`):** limits concurrent implement/review/fix runs without letting parked 3-day human approvals block new runs.
   - **Author (`claudeAgent/claude-fable-5-2`, `effort: xhigh`):** starts in an isolated worktree off `origin/main`, checks for an existing open PR for the task/issue before creating a new one, implements the task, keeps `skill/SKILL.md` in sync, runs `/deslop`, strips redundant comments, runs `verify-transcribe --fast`, commits, pushes, and opens the PR using `.github/pull_request_template.md`. The workflow validates `prUrl` via Effect v4 `Schema.isPattern`, reads the canonical 40-char `headSha` from the forge, and deterministically reads the PR's changed file list via `gh api --paginate` (failing closed to `tier3` + hard-stop if changed files cannot be read) so Tier-3 escalation, Hard-Stop Rule 3, and affected verification features cannot fail open on self-reported booleans.
   - **Review & proof loop (up to 3 rounds before escalating to a human; manual `cross-review` allows up to 5 rounds on Tier 3):**
     1. **Independent Verifier (`codex/gpt-6.3-astra`, `reasoningEffort: xhigh`):** checks out the exact forge `headSha` in a fresh worktree, independently assesses risk tier and affected features from `git diff`, reviews correctness/invariants, and runs `verify-transcribe` (`--fast` / `--feature` / `--full` / `--extended`) on the built wheel inside `unshare -Urn` ($0 Modal spend).
     2. **Third-Family Auditor & Proof Checker (`antigravity/gemini-4-neon`, `thought_level: xhigh`):** read-only audit in a fresh throwaway worktree inspecting both the code diff against `AGENTS.md` / hard-stop rules (`verdict: APPROVE | CHANGES_REQUESTED`) **and** Astra's captured proof (`proofVerdict: VALID | INSUFFICIENT`) separately.
     3. **Branch on outcome:** if there are code findings, the workflow resumes Fable's original thread (`fix-rN`), reads the new forge `headSha` and updated PR changed-file list, and enters the next round. If code is clean and only proof was `INSUFFICIENT` (or the tier was upgraded), the workflow skips Fable and re-runs Astra directly with Neon's proof feedback.
   - All three roles are explicitly permitted to spawn subagents when useful (`antigravity` only runs Gemini models).
   - **CI wait & serialized merge gate (`within("transcribe-merge", { limit: 1 })`):** once a round clears cleanly, waits on `Check`, posts a factory gate summary comment, asks for human approval outside all locks unless `autoMerge: true` with zero hard-stop triggers, checks `open`, `!isDraft`, `base=main`, `headSha`, `mergeable`, and `baseComparison === "up-to-date"`, squash-merges via `step.try` + `pullRequests.act`, and reads back `state === "merged"` and `headSha`.
     - **SDK & concurrency caveats:** GitHub's `Protect main` ruleset enforces unresolved review-thread blocking at merge time. T3's `pullRequests.read` does not expose per-reviewer verdicts, and `pullRequests.act` accepts only `mergeMethod` (no `expectedHeadSha`, unlike manual `transcribe-ship` CLI merges which pass `gh pr merge --match-head-commit`), so `transcribe-factory` verifies `headSha` immediately before and after merge inside the serialized `transcribe-merge` lock and escalates on mismatch. If two concurrent runs target `main`, the second run escalates when it sees `behindBy > 0` so the rebased SHA is explicitly re-verified rather than merging stale proof.
2. **`transcribe-issue-factory`** — triggers automatically when a **newly opened** GitHub issue carries the `transcribe-auto` label in this project (labeling an already-open issue does not trigger it; start `transcribe-factory` manually for existing issues). Invokes `transcribe-factory` with `autoMerge: false` so every issue-driven PR pauses for your merge click.

## Setup

1. **Register `~/code/transcribe` as a project in T3 Code** (or your `TRANSCRIBE_PROJECT_DIR`); T3 rejects workflow starts for unregistered project directories.
2. From `main`, install a copy into T3 Code's watched workflows directory (`~/.t3/workflows/` or `$T3CODE_WORKFLOWS`):
   ```sh
   bash scripts/t3-workflows/install.sh
   ```
   *(Installed atomically as a copy, not a symlink, so branch switches in `~/code/transcribe` cannot break parked runs. If changing workflow control flow while runs are active or parked on asks, keep the previous workflow `version` defined alongside the new `version` until older runs end — replacing a version in place while runs are parked is rejected by the T3 workflow runtime.)*
3. Turn on **Settings -> Labs -> Workflows** in T3 Code. (Nothing executes until that toggle is enabled.)
4. If Transcribe does not live at `~/code/transcribe`, set `TRANSCRIBE_PROJECT_DIR=/path/to/transcribe` in the **T3 Code server's environment** (not just an interactive shell).

## Manual Start

Once `~/code/transcribe` is registered and Workflows are enabled in T3 Code, start `transcribe-factory` from the T3 Code Workflows UI or via `t3`:

```sh
t3 workflow start transcribe-factory \
  --key feat-my-change \
  --input '{"title":"Short title","brief":"What to build and why","riskTier":"tier2","autoMerge":false}'
```

Set `"autoMerge": true` only when you explicitly want `full-send` behavior; any hard-stop trigger (including deterministic Rule-3 path changes) still pauses for human approval.
