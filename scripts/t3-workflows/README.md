# Transcribe T3 Code Durable Workflows

`transcribe-factory.ts` defines two durable T3 Code workflows (Effect v4 `effect/workflow`) kept version-controlled inside Transcribe:

1. **`transcribe-factory`** — manual or invoked multi-model pipeline:
   - **Active build pool (`within("transcribe-build", { limit: 2 })`):** limits concurrent implement/review/fix runs without letting parked 3-day human approvals block new runs.
   - **Author (`claudeAgent/claude-opus-5-6`, `effort: xhigh`):** starts in an isolated worktree off `origin/main`, checks for an existing open PR for the task/issue before creating a new one, implements the task, keeps `skill/SKILL.md` in sync, runs `/deslop`, strips redundant comments, runs `verify-transcribe --fast`, commits, pushes, and opens the PR using `.github/pull_request_template.md`. The workflow validates `prUrl` via Effect v4 `Schema.isPattern`, reads the canonical 40-char `headSha` from the forge, and deterministically reads the PR's changed file list via `gh api --paginate` (failing closed to `tier3` + hard-stop if changed files cannot be read) so Tier-3 escalation, Hard-Stop Rule 3, and affected verification features cannot fail open on self-reported booleans.
   - **Review & proof loop (up to 3 rounds before escalating to a human; manual `cross-review` allows up to 5 rounds on Tier 3):**
     1. **Independent Verifier (`codex/gpt-6.3-astra`, `reasoningEffort: xhigh`):** checks out the exact forge `headSha` in a fresh worktree, independently assesses risk tier and affected features from `git diff`, reviews correctness/invariants, and runs `verify-transcribe` (`--fast` / `--feature` / `--full` / `--extended`) on the built wheel inside `unshare -Urn` ($0 Modal spend).
     2. **Third-Family Auditor & Proof Checker (`antigravity/gemini-4-neon`, `thought_level: xhigh`):** read-only audit in a fresh throwaway worktree inspecting both the code diff against `AGENTS.md` / hard-stop rules (`verdict: APPROVE | CHANGES_REQUESTED`) **and** Astra's captured proof (`proofVerdict: VALID | INSUFFICIENT`) separately.
     3. **Branch on outcome:** if there are code findings, the workflow resumes Opus's original thread (`fix-rN`), reads the new forge `headSha` and updated PR changed-file list, and enters the next round. If code is clean and only proof was `INSUFFICIENT` (or the tier was upgraded), the workflow skips Opus and re-runs Astra directly with Neon's proof feedback.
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

## T3 Workflow SDK Reference (Semantics Used by `transcribe-factory.ts`)

This local reference documents the exact T3 Code durable workflow primitives, parameter shapes, return fields, and runtime caveats used by `scripts/t3-workflows/transcribe-factory.ts` so reviewers can verify workflow changes in `<5s` instead of spending `18+ min` (`1,091.5s` in PR #1 Round 1) reverse-engineering minified `~/.t3/wsl-runtime` binaries.

### Runtime Globals & Module Rules

- **Injected globals:** `T3`, `Effect` (`Effect.fn`, `Effect.gen`, `Effect.map`, `Effect.try`), `Schema`, `Option` (`Option.isNone`), `Duration`, and `Schedule` are provided by the T3 workflow runtime. Never `import` from `"effect"` or T3; only Node built-ins (e.g. `node:child_process`, `node:os`, `node:path`) are imported.
- **Destructured from `T3`:** `workflow`, `agent`, `step`, `ask`, `stop`, `title`, `tags`, `subject`, `invoke`, `within`, `pullRequests`, `issues`, and `Issue`.

### Workflow Registration & `version` Stability

- **`workflow(name, config, Effect.fn(function* (payload) { ... }))`:** Registers a durable workflow (`transcribe-factory`, `transcribe-issue-factory`).
  - `config` fields used: `version` (`1`), `payload` (Effect v4 `Schema` or `T3.Issue`), optional `asks` (map of ask kinds such as `{ merge, escalate }` to display prompts), and optional `triggers` (e.g. `[issues.opened({ project, labels: ["transcribe-auto"] })]`).
  - **`version` stability rule:** Never mutate workflow control flow (step order, step names, `yield*` graph, or persisted schemas) in-place for a `version` that has active or parked runs; define the new `version` alongside the previous one until older runs finish, because replacing an active version in place is rejected by the T3 runtime.
- **Run metadata & termination:** `yield* title(str)`, `yield* tags([...])`, `yield* subject(urlOrIssue)` (updates the run's UI subject link, e.g. from the source issue to the opened PR), and `yield* stop(reason)`.

### Concurrency Locks (`within`)

- **`within(poolName, { limit }, effect)`:** Acquires a named concurrency slot across workflow runs for the duration of `effect`.
  - `within("transcribe-build", { limit: 2 }, ...)` bounds active implement/review/fix work.
  - `within("transcribe-merge", { limit: 1 }, ...)` serializes pre-merge checks, squash merge, and post-merge read-back.
- **Keep parked waits outside locks:** Never place `ask(...)` (3-day human timeout) or `pullRequests.wait(...)` (2-hour CI wait) inside a `within(...)` block so parked runs never block other active runs.

### Durable Steps (`step` & `step.try`) & `Schema` Validation

- **`step(stepName, { returns }, effect)`:** Persists a named effect's decoded output for durable replay; every `stepName` must be unique and deterministic across replay (e.g. `read-head-init`, `post-summary`, `read-pr-before-merge`, `confirm-merged`, `read-issue`).
- **`step.try(stepName, { returns }, effect)`:** Same durable boundary, but captures failures into a tagged union `{ outcome: "succeeded", value }` | `{ outcome: "failed", reason }` instead of aborting the workflow (used for `gh api --paginate` in `readPrChangedFiles`, failing closed to `tier3` + hard-stop, and for `merge-pr`).
- **`Schema` (Effect v4):** Validates workflow payloads, `agent` return objects, and `step`/`step.try` outputs using `Schema.Struct`, `Schema.Literals`, `Schema.Array`, `Schema.NullOr`, `Schema.optional`, `Schema.String`, `Schema.Boolean`, `Schema.Number`, `Schema.Void`, and `Schema.String.check(Schema.isPattern(regex))`.

### Agents (`agent`) — Spawn vs. Resume

- **Fresh isolated worktree:** `yield* agent(stepName, { project, model: { instanceId, model, options }, workspace: { type: "worktree", baseRef: "origin/main", startFromOrigin: true }, runtimeMode: "full-access", timeout, quiet, title, brief, returns })`.
  - Returns a handle with `.value` (validated against `returns`) and `.thread` (thread handle).
  - Read-only audits (`audit-gemini-r${round}`) use a fresh throwaway worktree with `runtimeMode: "full-access"` so non-interactive `git fetch` / `git diff` commands run without approval pauses while the brief forbids edits or pushes; the worktree is discarded on completion.
- **Resuming an existing thread:** `yield* agent(\`fix-r${round}\`, { thread: impl.thread, timeout, quiet, brief, returns })` resumes the author's original `impl.thread` and worktree directly.

### Pull Requests (`pullRequests`) & Verified Caveats

All `pullRequests` calls take `pr = { project, url }`:

- **`pullRequests.read(pr)`:** Returns PR metadata mapped into `PrSnapshot`: `state`, `isDraft`, `mergeability`, `baseBranch`, `baseComparison` (fallback `"unknown"`), `headSha` (nullable), and `behindBy` (nullable).
  - **Caveat:** Does **not** expose per-reviewer verdicts (GitHub's `Protect main` ruleset enforces unresolved review-thread blocking at merge time).
- **`pullRequests.wait(stepName, pr, { until: "checks", timeout })`:** Durable wait for PR checks; returns an `Option` (`Option.isNone(standing)` on timeout; otherwise `standing.value` carries `state` and `checks`, e.g. `state === "open"` and `checks === "passing"`).
- **`pullRequests.comment(pr, markdown)`:** Posts a PR comment (wrapped in `step("post-summary", { returns: Schema.Void }, ...)`).
- **`pullRequests.act(pr, "merge", { mergeMethod: "squash" })`:** Performs the merge (wrapped in `step.try("merge-pr", ...)`).
  - **Caveat:** Accepts only `{ mergeMethod }` and has **no `expectedHeadSha`** parameter (unlike `gh pr merge --match-head-commit`). `transcribe-factory.ts` therefore checks `state === "open"`, `!isDraft`, `baseBranch === "main"`, `headSha === currentHeadSha`, `mergeability === "mergeable"`, `baseComparison === "up-to-date"`, and `(behindBy ?? 0) === 0` immediately before merging inside `within("transcribe-merge", { limit: 1 })`, then confirms `state === "merged"` and `headSha === currentHeadSha` via `confirm-merged` and escalates on mismatch.

### Human Gates (`ask`), Issue Triggers (`issues`), & Child Workflows (`invoke`)

- **`ask(stepName, { kind, title, choices, data, timeout })`:** Parks outside locks for a human decision (`kind` must match a key in `workflow`'s `asks` map); returns an `Option` (`Option.isNone(decision)` on timeout, else `decision.value.choice`).
- **`issues.opened({ project, labels })` & `issues.read(issue)`:** Triggers only on **newly opened** matching issues (not when labeling an existing issue); `issue` provides `key` and `displayKey`, and `issues.read(issue)` returns `{ title, body, url }`.
- **`invoke(stepName, workflowRef, input, { key })`:** Invokes a child workflow idempotently by `key` (e.g. `issue/${issue.key}`) and returns `{ outcome: "completed", value }` or `{ outcome, reason }`.
