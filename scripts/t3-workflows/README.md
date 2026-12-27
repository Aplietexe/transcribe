# Transcribe T3 Code Durable Workflows

`transcribe-factory.ts` defines two durable T3 Code workflows (Effect v4 `effect/workflow`) kept version-controlled inside Transcribe:

1. **`transcribe-factory`** — manual or invoked multi-model pipeline:
   - **Active build pool (`within("transcribe-build", { limit: 2 })`):** limits concurrent implement/review/fix runs without letting parked 3-day human approvals block new runs.
   - **Author (`claudeAgent/claude-opus-5-6`, `effort: xhigh`):** starts in an isolated worktree off `origin/main`, checks for an existing open PR for the task/issue before creating a new one, implements the task, keeps `skill/SKILL.md` in sync, runs `/deslop`, strips redundant comments, runs `verify-transcribe --fast`, commits, pushes, and opens the PR using `.github/pull_request_template.md`. The workflow validates `prUrl` via Effect v4 `Schema.isPattern`, reads the canonical 40-char `headSha` from the forge, and deterministically reads the PR's changed file list via `gh api --paginate` (failing closed to `tier3` + hard-stop if changed files cannot be read) so Tier-3 escalation, Hard-Stop Rule 3, and affected verification features cannot fail open on self-reported booleans.
   - **Review & proof loop (up to 3 rounds before escalating to a human; manual `cross-review` allows up to 5 rounds on Tier 3):**
     1. **Independent verifier** (`codex/gpt-6.3-astra`, `reasoningEffort: xhigh`) checks out the forge head in a clean worktree, reviews the diff and runs `scripts/vm` with outbound traffic blocked during tests. Tier 1 uses `--full`. Tier 2 combines the author's selection with features inferred from changed files, including `quality-replay` for `tests/eval/`. It uses `--feature <id>` for one feature and `--full` for multiple features, no features or an unmapped source, script or test. Tier 3 always uses `--extended`. The author's `--fast` check builds no wheel.
     2. **Independent auditor** (`antigravity/gemini-4-neon`, `thought_level: xhigh`) reviews the code and the verifier's proof separately. Both reviews must cover the same head. The factory requires a passing verifier verdict, the exact command run, a 64-digit hexadecimal wheel SHA-256, observed results, code approval and a valid proof verdict. A full run covers any single feature. An extended run also covers a full run.
     3. **Retries** go to the verifier if infrastructure is unavailable, evidence is incomplete, the head under review was wrong or the risk increased to Tier 3. Only code or policy findings on the requested head send the author a fix request. After a fix, the factory reads the head and changed files again. Three unsuccessful rounds pause the run for human review without posting a gate summary or attempting a merge.
   - All three roles are explicitly permitted to spawn subagents when useful (`antigravity` only runs Gemini models).
   - **CI wait & serialized merge gate (`within("transcribe-merge", { limit: 1 })`):** once a round clears cleanly, waits on `Check`, posts a factory gate summary comment, asks for human approval outside all locks unless `autoMerge: true` with zero hard-stop triggers, checks `open`, `!isDraft`, `base=main`, `headSha`, `mergeable`, and `baseComparison === "up-to-date"`, squash-merges via `step.try` + `pullRequests.act`, and reports success only if the forge confirms a merge into `main` with the exact reviewed PR head. A missing, malformed or different head triggers a human review after the merge attempt. The returned `headSha` identifies the PR head, which differs from the squash commit on `main`.
     - **SDK & concurrency caveats:** GitHub's `Protect main` ruleset enforces unresolved review-thread blocking at merge time. T3's `pullRequests.read` does not expose per-reviewer verdicts, and `pullRequests.act` accepts only `mergeMethod` (no `expectedHeadSha`, unlike manual `transcribe-ship` CLI merges which pass `gh pr merge --match-head-commit`), so `transcribe-factory` verifies `headSha` immediately before and after merge inside the serialized `transcribe-merge` lock and escalates on mismatch. If two concurrent runs target `main`, the second run escalates when it sees `behindBy > 0` so the rebased SHA is explicitly re-verified rather than merging stale proof.
2. **`transcribe-issue-factory`** — triggers automatically when a **newly opened** GitHub issue carries the `transcribe-auto` label in this project (labeling an already-open issue does not trigger it; start `transcribe-factory` manually for existing issues). Invokes `transcribe-factory` with `autoMerge: false` so every issue-driven PR pauses for your merge click.

## Upgrading an installed copy

The installer replaces the watched file atomically. Pulling `main` leaves that copy unchanged. Before reinstalling, pause manual starts and avoid opening issues with the `transcribe-auto` label. Let all active, paused and parked runs of **both** workflows finish on their original definitions. This file defines version 2 of both workflows and does not include version 1 for replay.

Reinstall before starting new runs against the updated checkout. Copies from before PR #56 can still request the retired `eval-and-mutants` selector. New checkouts accept `quality-replay` instead. If an old run cannot obtain proof, keep the merge on hold and start a fresh review after the upgrade.

## Setup

1. **Register `~/code/transcribe` as a project in T3 Code** (or your `TRANSCRIBE_PROJECT_DIR`); T3 rejects workflow starts for unregistered project directories.
2. From `main`, install a copy into T3 Code's watched workflows directory (`~/.t3/workflows/` or `$T3CODE_WORKFLOWS`):
   ```sh
   bash scripts/t3-workflows/install.sh
   ```
3. Turn on **Settings -> Labs -> Workflows** in T3 Code. (Nothing executes until that toggle is enabled.)
4. If Transcribe does not live at `~/code/transcribe`, set `TRANSCRIBE_PROJECT_DIR=/path/to/transcribe` in the **T3 Code server's environment** (not just an interactive shell). For a fork, also set `TRANSCRIBE_GITHUB_REPO=owner/repository` there. It defaults to `Aplietexe/transcribe`.

## Manual Start

Once `~/code/transcribe` is registered and Workflows are enabled in T3 Code, start `transcribe-factory` from the T3 Code Workflows UI or via `t3`:

```sh
t3 workflow start transcribe-factory \
  --key feat-my-change \
  --input '{"title":"Short title","brief":"What to build and why","riskTier":"tier2","autoMerge":false}'
```

Set `"autoMerge": true` only when you explicitly want `full-send` behavior; any hard-stop trigger (including deterministic Rule-3 path changes) still pauses for human approval.
