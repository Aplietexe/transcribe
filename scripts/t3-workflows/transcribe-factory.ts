// Durable T3 Code multi-model factory for Transcribe.
// Install a copy into ~/.t3/workflows/ from main with: bash scripts/t3-workflows/install.sh
// Requires ~/code/transcribe registered as a T3 project and Settings -> Labs -> Workflows enabled.
// If changing workflow control flow while runs are active or parked on asks, keep the previous
// workflow `version` defined alongside the new `version` until all older runs end (or wait for
// parked runs to end before reinstalling); replacing a version in place is rejected by T3.
// Never import from "effect" or T3; T3, Effect, Schema, Option, Duration, Schedule are globals.

import * as NodeChildProcess from "node:child_process";
import * as NodeOS from "node:os";
import * as NodePath from "node:path";

const {
  workflow,
  agent,
  step,
  ask,
  stop,
  title,
  tags,
  subject,
  invoke,
  within,
  pullRequests,
  issues,
  Issue,
} = T3;

const PROJECT =
  process.env.TRANSCRIBE_PROJECT_DIR || NodePath.join(NodeOS.homedir(), "code", "transcribe");
const EXPECTED_REPO = (process.env.TRANSCRIBE_GITHUB_REPO || "Aplietexe/transcribe").toLowerCase();
const MAX_REVIEW_ROUNDS = 3;

const GIB = 1024 ** 3;
const LOW_RAM_LINUX_THRESHOLD_BYTES = 16 * GIB;

const resolveBuildLimit = (
  rawEnv: string | undefined = process.env.TRANSCRIBE_BUILD_LIMIT,
  platform: string = NodeOS.platform(),
  totalMemBytes: number = NodeOS.totalmem(),
): number => {
  const trimmed = rawEnv?.trim();
  if (trimmed) {
    if (!/^[1-9]\d*$/u.test(trimmed)) {
      throw new Error(`TRANSCRIBE_BUILD_LIMIT must be a positive integer, got: ${rawEnv}`);
    }
    const parsed = Number.parseInt(trimmed, 10);
    if (!Number.isSafeInteger(parsed) || parsed < 1) {
      throw new Error(`TRANSCRIBE_BUILD_LIMIT must be a positive integer, got: ${rawEnv}`);
    }
    return parsed;
  }
  return platform === "linux" && totalMemBytes <= LOW_RAM_LINUX_THRESHOLD_BYTES ? 1 : 2;
};

const BUILD_LIMIT = resolveBuildLimit();

const PR_URL_PATTERN = /^https:\/\/github\.com\/([^/]+)\/([^/]+)\/pull\/(\d+)$/u;
const HTTP_URL_PATTERN = /^https?:\/\/.+$/u;

const MODELS = {
  author: {
    instanceId: "claudeAgent",
    model: "claude-opus-5-6",
    options: [{ id: "effort", value: "xhigh" }],
  },
  verifier: {
    instanceId: "codex",
    model: "gpt-6.3-astra",
    options: [{ id: "reasoningEffort", value: "xhigh" }],
  },
  auditor: {
    instanceId: "antigravity",
    model: "gemini-4-neon",
    options: [{ id: "thought_level", value: "xhigh" }],
  },
};

type RiskTierValue = "tier1" | "tier2" | "tier3";
type FeatureIdValue =
  | "billing-and-policy"
  | "cache-and-dedup"
  | "wire-and-clients"
  | "media-and-rendering"
  | "provider-and-workers"
  | "eval-and-mutants";

const RiskTier = Schema.Literals(["tier1", "tier2", "tier3"]);
const FeatureId = Schema.Literals([
  "billing-and-policy",
  "cache-and-dedup",
  "wire-and-clients",
  "media-and-rendering",
  "provider-and-workers",
  "eval-and-mutants",
]);
const PrUrl = Schema.String.check(Schema.isPattern(PR_URL_PATTERN));

const FactoryPayload = Schema.Struct({
  title: Schema.String,
  brief: Schema.String,
  riskTier: Schema.optional(RiskTier),
  autoMerge: Schema.optional(Schema.Boolean),
  issueUrl: Schema.optional(Schema.String),
});

const ImplementResult = Schema.Struct({
  prUrl: PrUrl,
  branch: Schema.String,
  riskTier: RiskTier,
  affectedFeatures: Schema.Array(FeatureId),
  hardStopTriggered: Schema.Boolean,
  hardStopReason: Schema.NullOr(Schema.String),
  summary: Schema.String,
});

const FixResult = Schema.Struct({
  hardStopTriggered: Schema.Boolean,
  hardStopReason: Schema.NullOr(Schema.String),
  summary: Schema.String,
});

const VerifierResult = Schema.Struct({
  verdict: Schema.Literals(["PASS", "PASS+NOTES", "FAIL"]),
  assessedTier: RiskTier,
  reviewedSha: Schema.String,
  wheelSha256: Schema.NullOr(Schema.String),
  commandsRun: Schema.Array(Schema.String),
  blockers: Schema.Array(Schema.String),
  shoulds: Schema.Array(Schema.String),
  proofSummary: Schema.String,
  hardStopTriggered: Schema.Boolean,
  hardStopReason: Schema.NullOr(Schema.String),
});

const AuditorResult = Schema.Struct({
  verdict: Schema.Literals(["APPROVE", "CHANGES_REQUESTED"]),
  assessedTier: RiskTier,
  proofVerdict: Schema.Literals(["VALID", "INSUFFICIENT"]),
  proofNotes: Schema.String,
  reviewedSha: Schema.String,
  blockers: Schema.Array(Schema.String),
  shoulds: Schema.Array(Schema.String),
  hardStopTriggered: Schema.Boolean,
  hardStopReason: Schema.NullOr(Schema.String),
  summary: Schema.String,
});

const PrSnapshot = Schema.Struct({
  state: Schema.String,
  isDraft: Schema.Boolean,
  mergeability: Schema.String,
  baseBranch: Schema.String,
  baseComparison: Schema.String,
  headSha: Schema.NullOr(Schema.String),
  behindBy: Schema.NullOr(Schema.Number),
});

const IssueBody = Schema.Struct({
  title: Schema.String,
  body: Schema.String,
  url: Schema.String,
});

const TIER_RANK: Record<RiskTierValue, number> = { tier1: 1, tier2: 2, tier3: 3 };
const maxTier = (...tiers: ReadonlyArray<RiskTierValue>): RiskTierValue =>
  tiers.reduce<RiskTierValue>((acc, cur) => (TIER_RANK[cur] > TIER_RANK[acc] ? cur : acc), "tier1");

const TIER3_EXACT_PATHS = new Set([
  "src/transcribe/billing.py",
  "src/transcribe/cache.py",
  "src/transcribe/provider.py",
  "src/transcribe/config.py",
  "src/transcribe/model.py",
  "src/transcribe/wire.py",
  "src/transcribe/host.py",
  "pyproject.toml",
  "uv.lock",
  "scripts/deploy.py",
  "scripts/check_mutants.py",
  "scripts/check-suppressions.py",
  "scripts/setup-worktree.sh",
  "scripts/vm",
  "scripts/warm-wheel",
  "AGENTS.md",
  "AGENTS.override.md",
  "CLAUDE.md",
  "CLAUDE.local.md",
  "GEMINI.md",
  "t3.json",
  ".mcp.json",
  ".ignore",
  ".gitignore",
]);

const TIER3_PREFIXES = [
  "workers/",
  "scripts/t3-workflows/",
  ".agents/",
  ".claude/",
  ".codex/",
  ".github/",
];

const RULE3_EXACT_PATHS = new Set([
  ".github/pull_request_template.md",
  "scripts/deploy.py",
  "scripts/check-suppressions.py",
  "scripts/check_mutants.py",
  "scripts/setup-worktree.sh",
  "scripts/vm",
  "scripts/warm-wheel",
  "AGENTS.md",
  "AGENTS.override.md",
  "CLAUDE.md",
  "CLAUDE.local.md",
  "GEMINI.md",
  "t3.json",
  ".mcp.json",
  ".ignore",
  ".gitignore",
  "pyproject.toml",
  "uv.lock",
  "workers/ocr/pyproject.toml",
  "workers/ocr/uv.lock",
  "workers/speech/pyproject.toml",
  "workers/speech/uv.lock",
]);

const RULE3_PREFIXES = [
  ".github/workflows/",
  "scripts/t3-workflows/",
  ".agents/",
  ".claude/",
  ".codex/",
];

const GOVERNANCE_BASENAME_SUFFIXES = [
  "/.ignore",
  "/.gitignore",
  "/AGENTS.md",
  "/AGENTS.override.md",
  "/CLAUDE.md",
  "/CLAUDE.local.md",
  "/GEMINI.md",
  "/.mcp.json",
];

const isTier3Path = (file: string): boolean =>
  TIER3_EXACT_PATHS.has(file) ||
  TIER3_PREFIXES.some((prefix) => file.startsWith(prefix)) ||
  GOVERNANCE_BASENAME_SUFFIXES.some((suffix) => file.endsWith(suffix));

const isTier2Path = (file: string): boolean =>
  file.startsWith("src/") || file.startsWith("scripts/") || file.startsWith("tests/");

const isRule3HardStopPath = (file: string): boolean =>
  RULE3_EXACT_PATHS.has(file) ||
  RULE3_PREFIXES.some((prefix) => file.startsWith(prefix)) ||
  GOVERNANCE_BASENAME_SUFFIXES.some((suffix) => file.endsWith(suffix));

const deriveFeaturesFromFiles = (
  files: ReadonlyArray<string>,
): { readonly features: Array<FeatureIdValue>; readonly needsFullFallback: boolean } => {
  const found = new Set<FeatureIdValue>();
  let needsFullFallback = false;

  for (const file of files) {
    let matched = false;
    if (
      file === "src/transcribe/billing.py" ||
      file === "src/transcribe/config.py" ||
      file === "tests/unit/test_billing.py" ||
      file === "tests/unit/test_config.py"
    ) {
      found.add("billing-and-policy");
      matched = true;
    }
    if (
      file === "src/transcribe/cache.py" ||
      file === "src/transcribe/model.py" ||
      file === "tests/unit/test_model.py" ||
      file === "tests/integration/test_coordinator.py" ||
      file === "tests/integration/test_histories.py" ||
      file === "tests/integration/test_races.py" ||
      file === "tests/integration/test_schedules.py"
    ) {
      found.add("cache-and-dedup");
      matched = true;
    }
    if (
      file === "src/transcribe/wire.py" ||
      file === "src/transcribe/host.py" ||
      file === "src/transcribe/cli.py" ||
      file === "tests/unit/test_cli.py" ||
      file === "tests/integration/test_transport.py" ||
      file === "tests/system/test_installed.py"
    ) {
      found.add("wire-and-clients");
      matched = true;
    }
    if (
      file === "src/transcribe/media.py" ||
      file === "src/transcribe/render.py" ||
      file === "tests/unit/test_render.py" ||
      file === "tests/integration/test_media.py"
    ) {
      found.add("media-and-rendering");
      matched = true;
    }
    if (
      file === "src/transcribe/provider.py" ||
      file.startsWith("workers/") ||
      file === "scripts/deploy.py" ||
      file === "tests/fakes/modal_grpc.py" ||
      file === "tests/unit/test_contracts.py" ||
      file === "tests/integration/test_worker_contracts.py" ||
      file === "tests/integration/test_provider.py" ||
      file === "tests/integration/test_workers.py" ||
      file === "tests/integration/test_deploy.py"
    ) {
      found.add("provider-and-workers");
      matched = true;
    }
    if (file.startsWith("tests/eval/") || file === "scripts/check_mutants.py") {
      found.add("eval-and-mutants");
      matched = true;
    }
    if (
      !matched &&
      (file.startsWith("src/") || file.startsWith("scripts/") || file.startsWith("tests/"))
    ) {
      needsFullFallback = true;
    }
  }

  return { features: Array.from(found), needsFullFallback };
};

const selectVerifyCommand = (
  effectiveTier: RiskTierValue,
  combinedFeatures: ReadonlyArray<FeatureIdValue>,
  needsFullFallback: boolean,
): string => {
  if (effectiveTier === "tier3") {
    return "scripts/vm --extended";
  }
  if (effectiveTier === "tier2") {
    const includesMutants = combinedFeatures.includes("eval-and-mutants");
    if (!needsFullFallback && combinedFeatures.length === 1) {
      return `scripts/vm --feature ${combinedFeatures[0]}`;
    }
    return includesMutants ? "scripts/vm --extended" : "scripts/vm --full";
  }
  return "scripts/vm --fast";
};

const TIER3_PATHS =
  "src/transcribe/billing.py, src/transcribe/cache.py, src/transcribe/provider.py, src/transcribe/config.py, src/transcribe/model.py, src/transcribe/wire.py, src/transcribe/host.py, workers/**, pyproject.toml, uv.lock, scripts/deploy.py, scripts/check_mutants.py, scripts/check-suppressions.py, scripts/setup-worktree.sh, scripts/vm, scripts/warm-wheel, scripts/t3-workflows/**, .agents/**, .claude/**, .codex/**, **/.mcp.json, **/.ignore, **/.gitignore, **/AGENTS.md, **/AGENTS.override.md, **/CLAUDE.md, **/CLAUDE.local.md, **/GEMINI.md, t3.json, .github/**";

const HARD_STOP_RULES = [
  "1. Any added/broadened lint or type suppression (# noqa, # flake8: noqa, # ruff: ignore, # ruff: file-ignore, # ruff: disable, # isort: skip*, # fmt: off/skip, # yapf: disable/enable, @no_type_check, # type: ignore, # ty: ignore, # pyright: ignore outside GPU-container imports in workers/app.py, .ignore/.gitignore hiding tracked files, or pyproject.toml suppressions), or weakening of ty --error-on-warning, scripts/check-suppressions.py, scripts/check_mutants.py, or existing test assertions.",
  "2. Unrequested breaking changes to CLI flags, Markdown/JSONL schema, cache keys, TR01 wire protocol, $0 spend-cap checks, or [[rule]] scope enforcement.",
  "3. Changes to .github/workflows/, .github/pull_request_template.md, scripts/deploy.py, scripts/check-suppressions.py, scripts/check_mutants.py, scripts/setup-worktree.sh, scripts/vm, scripts/warm-wheel, scripts/t3-workflows/, .agents/, .claude/, .codex/, **/.mcp.json, **/.ignore, **/.gitignore, **/AGENTS.md, **/AGENTS.override.md, **/CLAUDE.md, **/CLAUDE.local.md, **/GEMINI.md, t3.json, pyproject.toml, uv.lock, or workers/*/pyproject.toml & workers/*/uv.lock unless explicitly authorized in the task brief.",
  "4. Any action touching live Modal workspaces (deployments, GPU runs, billing), ~/.config/transcribe, ~/.modal.toml, ~/.cache/transcribe, or fleet installs (~/.local/bin/transcribe).",
  "5. Production Python file crossing 1,000 lines without explicit justification, or material scope creep.",
].join("\n");

const readPrSnapshot = (
  stepName: string,
  pr: { readonly project: string; readonly url: string },
) =>
  step(
    stepName,
    { returns: PrSnapshot },
    Effect.map(pullRequests.read(pr), (detail) => ({
      state: detail.state,
      isDraft: detail.isDraft,
      mergeability: detail.mergeability,
      baseBranch: detail.baseBranch,
      baseComparison: detail.baseComparison ?? "unknown",
      headSha: detail.headSha ?? null,
      behindBy: detail.behindBy ?? null,
    })),
  );

const readPrChangedFiles = (stepName: string, prUrl: string) =>
  step.try(
    stepName,
    { returns: Schema.Array(Schema.String) },
    Effect.try(() => {
      const match = PR_URL_PATTERN.exec(prUrl.trim());
      if (!match) {
        throw new Error(`Unsupported GitHub PR URL: ${prUrl}`);
      }
      const [, owner, repo, number] = match;
      if (`${owner}/${repo}`.toLowerCase() !== EXPECTED_REPO) {
        throw new Error(`PR URL repo ${owner}/${repo} does not match expected ${EXPECTED_REPO}`);
      }
      const stdout = NodeChildProcess.execFileSync(
        "gh",
        [
          "api",
          "--paginate",
          `repos/${owner}/${repo}/pulls/${number}/files`,
          "--jq",
          ".[] | .filename, (.previous_filename // empty)",
        ],
        { encoding: "utf8", stdio: ["ignore", "pipe", "pipe"], timeout: 30_000 },
      );
      return Array.from(
        new Set(
          stdout
            .split(/\r?\n/u)
            .map((line) => line.trim())
            .filter(Boolean),
        ),
      );
    }),
  );

const transcribeFactory = workflow(
  "transcribe-factory",
  {
    version: 1,
    payload: FactoryPayload,
    asks: {
      merge: "Approve merge to main?",
      escalate: "Resolve factory hold?",
    },
  },
  Effect.fn(function* (payload) {
    const requestedTier = payload.riskTier ?? "tier2";
    const autoMerge = payload.autoMerge ?? false;
    yield* title(`Transcribe: ${payload.title}`);
    yield* tags(["transcribe", requestedTier, autoMerge ? "full-send" : "full-stop"]);
    if (payload.issueUrl && HTTP_URL_PATTERN.test(payload.issueUrl.trim())) {
      yield* subject(payload.issueUrl.trim());
    }

    // Hold a build slot only during active implement/review/fix work, never across 3-day human asks.
    // Default to 1 concurrent build on <=16 GiB Linux/WSL hosts to avoid cgroup memory-reclaim thrashing
    // (override with TRANSCRIBE_BUILD_LIMIT).
    const buildResult = yield* within(
      "transcribe-build",
      { limit: BUILD_LIMIT },
      Effect.gen(function* () {
        const impl = yield* agent("implement", {
          project: PROJECT,
          model: MODELS.author,
          workspace: { type: "worktree", baseRef: "origin/main", startFromOrigin: true },
          runtimeMode: "full-access",
          timeout: "2 hours",
          quiet: "20 minutes",
          title: `Factory impl: ${payload.title}`,
          brief: [
            `Implement the following Transcribe task in this isolated worktree, strictly following AGENTS.md and .agents/skills/transcribe-ship/SKILL.md.`,
            `You may spawn subagents when useful (e.g., for codebase research, /deslop, or the comment-sicko subagent). Never run a non-Gemini model on antigravity.`,
            `Do not run your own cross-model review or independent wheel verification — the workflow will run GPT-6.3 Astra and Gemini 4 Neon after you open the PR.`,
            ``,
            `Task title: ${payload.title}`,
            `Minimum risk tier: ${requestedTier} (upgrade to tier3 if you touch ${TIER3_PATHS}).`,
            payload.issueUrl ? `Source issue: ${payload.issueUrl}` : "",
            ``,
            `Brief:`,
            payload.brief,
            ``,
            `Required steps before submitting your return object:`,
            `1. Respect .t3/setup-running before invoking uv.`,
            `2. Keep the change minimal and idiomatic. Update skill/SKILL.md if CLI behavior changed. Run /deslop and strip redundant comments.`,
            `3. Run: scripts/vm --fast`,
            `4. Idempotency check before creating a PR: run \`gh pr list --state open --json number,url,headRefName,title\` to check whether an earlier attempt already opened a PR for this task or source issue. If one exists, fetch and continue on that branch and update that PR instead of opening a duplicate. Otherwise commit on a descriptive branch (never main), push, and open a non-draft PR targeting main using .github/pull_request_template.md with exact commands and observed outputs. Return the full https://github.com/.../pull/<n> URL in prUrl.`,
            `5. Check these hard-stop rules and set hardStopTriggered=true if any apply:\n${HARD_STOP_RULES}`,
          ]
            .filter(Boolean)
            .join("\n"),
          returns: ImplementResult,
        });

        const prUrl = impl.value.prUrl.trim();
        const prMatch = PR_URL_PATTERN.exec(prUrl);
        if (!prMatch || `${prMatch[1]}/${prMatch[2]}`.toLowerCase() !== EXPECTED_REPO) {
          return {
            outcome: "stop" as const,
            reason: `implement returned invalid or out-of-repo PR URL: ${prUrl}`,
          };
        }

        const pr = { project: PROJECT, url: prUrl };
        // Transition this factory run's subject from the source issue (retained by transcribe-issue-factory)
        // to the opened PR so subsequent check/merge UI links point straight to the PR.
        yield* subject(prUrl);

        const initPr = yield* readPrSnapshot("read-head-init", pr);
        if (!initPr.headSha) {
          return {
            outcome: "stop" as const,
            reason: "forge did not report PR headSha after implement",
          };
        }

        let effectiveTier = maxTier(requestedTier, impl.value.riskTier);
        let hardStopReason = impl.value.hardStopTriggered
          ? (impl.value.hardStopReason ?? "author flagged hard-stop trigger")
          : null;
        let currentChangedFiles: Array<string> = [];
        let deterministicDerivedFeatures: Array<FeatureIdValue> = [];
        let needsFullFallback = false;

        const applyChangedFilesAudit = (
          outcome:
            | { readonly outcome: "succeeded"; readonly value: ReadonlyArray<string> }
            | { readonly outcome: "failed"; readonly reason: string },
        ) => {
          if (outcome.outcome !== "succeeded") {
            // Fail closed: if changed files cannot be read deterministically, treat as tier3 + hard-stop.
            effectiveTier = "tier3";
            needsFullFallback = true;
            if (!hardStopReason) {
              hardStopReason = `could not deterministically read PR changed files (${outcome.reason})`;
            }
            return;
          }
          currentChangedFiles = [...outcome.value];
          const tier3Hits = currentChangedFiles.filter(isTier3Path);
          if (tier3Hits.length > 0) {
            effectiveTier = "tier3";
          } else if (currentChangedFiles.some(isTier2Path)) {
            effectiveTier = maxTier(effectiveTier, "tier2");
          }
          const rule3Hits = currentChangedFiles.filter(isRule3HardStopPath);
          if (rule3Hits.length > 0 && !hardStopReason) {
            hardStopReason = `Rule 3 governance/build/CI path modified: ${rule3Hits.slice(0, 5).join(", ")}${rule3Hits.length > 5 ? ` (+${rule3Hits.length - 5} more)` : ""}`;
          }
          const derived = deriveFeaturesFromFiles(currentChangedFiles);
          deterministicDerivedFeatures = derived.features;
          needsFullFallback = derived.needsFullFallback;
        };

        const initFiles = yield* readPrChangedFiles("read-files-init", prUrl);
        applyChangedFilesAudit(initFiles);
        yield* tags(["transcribe", effectiveTier, autoMerge ? "full-send" : "full-stop"]);

        let currentHeadSha = initPr.headSha;
        let lastVerifier = null;
        let lastAuditor = null;
        let priorProofFeedback: string | null = null;
        let cleared = false;

        for (let round = 1; round <= MAX_REVIEW_ROUNDS; round++) {
          const combinedFeatures = Array.from(
            new Set<FeatureIdValue>([...deterministicDerivedFeatures, ...impl.value.affectedFeatures]),
          );
          const verifyCmd = selectVerifyCommand(effectiveTier, combinedFeatures, needsFullFallback);

          const verified = yield* agent(`verify-codex-r${round}`, {
            project: PROJECT,
            model: MODELS.verifier,
            workspace: { type: "worktree", baseRef: "origin/main", startFromOrigin: true },
            runtimeMode: "full-access",
            timeout: "90 minutes",
            quiet: "20 minutes",
            title: `Factory verify r${round}: ${payload.title}`,
            brief: [
              `You are the independent verifier and correctness reviewer (round ${round}/${MAX_REVIEW_ROUNDS}). You did NOT write this PR.`,
              `You may spawn read-only subagents when you deem it useful (e.g., to trace callers or inspect invariants in parallel). Never run a non-Gemini model on antigravity.`,
              `PR: ${prUrl}`,
              `Branch: ${impl.value.branch}`,
              `Expected HEAD SHA: ${currentHeadSha}`,
              `Current risk tier: ${effectiveTier} (independently assess git diff --name-status origin/main...${currentHeadSha}: classify as tier3 if it touches or renames ${TIER3_PATHS}, and if you upgrade to tier3 run scripts/vm --extended immediately).`,
              combinedFeatures.length > 0 ? `Affected features: ${combinedFeatures.join(", ")}` : "",
              currentChangedFiles.length > 0
                ? `Changed files from forge (${currentChangedFiles.length}): ${currentChangedFiles.join(", ")}`
                : "",
              priorProofFeedback ? `Prior proof audit feedback to address: ${priorProofFeedback}` : "",
              ``,
              `Steps:`,
              `1. Fetch origin and checkout ${currentHeadSha} (detached HEAD). Verify git rev-parse HEAD == ${currentHeadSha} and git status --short is clean.`,
              `2. Read AGENTS.md and .agents/skills/verify-transcribe/SKILL.md plus affected files in .agents/skills/verify-transcribe/features/ derived directly from the diff.`,
              `3. Audit git diff origin/main...${currentHeadSha} for correctness bugs, spend-cap or duplicate-submission breaks, provenance/validation gaps, silent skips, or CLI/wire/cache breaks.`,
              `4. Run real offline wheel verification ($0 Modal spend): ${verifyCmd} (use --extended if you assess tier3).`,
              `   For tier3, also try to break the change with concrete offline repro commands against the built wheel.`,
              `5. Confirm zero live Modal calls and zero leftover processes from your run.`,
              `6. Check hard-stop rules:\n${HARD_STOP_RULES}`,
              `7. Return full 40-char reviewedSha, assessedTier, every exact command in commandsRun, the built wheel SHA-256, and observed proofSummary. Return PASS or PASS+NOTES only if verification passed on ${currentHeadSha} with 0 blockers and 0 shoulds. Otherwise return FAIL with exact file:line findings.`,
            ]
              .filter(Boolean)
              .join("\n"),
            returns: VerifierResult,
          });

          const expectedTierAfterVerify = maxTier(effectiveTier, verified.value.assessedTier);
          const auditExpectedVerifyCmd = selectVerifyCommand(
            expectedTierAfterVerify,
            combinedFeatures,
            needsFullFallback,
          );
          // Runs in a fresh throwaway worktree with full-access so non-interactive read-only
          // `git fetch` / `git diff` commands execute without approval pauses; the agent is
          // instructed not to edit, push, or materialize a local `.venv` (t3.json leaves worktree
          // setup opt-in, and setup-worktree.sh honors TRANSCRIBE_SKIP_VENV_SYNC=1), and the
          // worktree is discarded after completion.
          const audited = yield* agent(`audit-gemini-r${round}`, {
            project: PROJECT,
            model: MODELS.auditor,
            workspace: { type: "worktree", baseRef: "origin/main", startFromOrigin: true },
            runtimeMode: "full-access",
            timeout: "45 minutes",
            quiet: "20 minutes",
            title: `Factory audit r${round}: ${payload.title}`,
            brief: [
              `You are the independent third-family structural, policy, and proof auditor (round ${round}/${MAX_REVIEW_ROUNDS}). Read-only audit: do NOT edit or push files, and do NOT run scripts/setup-worktree.sh, uv sync, or scripts/vm (no local .venv needed; set TRANSCRIBE_SKIP_VENV_SYNC=1 if any setup hook runs).`,
              `You may spawn read-only subagents when you deem it useful (e.g., to inspect cross-module callers or invariants). Never run a non-Gemini model on antigravity.`,
              `PR: ${prUrl}`,
              `Branch: ${impl.value.branch}`,
              `Expected HEAD SHA: ${currentHeadSha}`,
              `Current risk tier: ${expectedTierAfterVerify} (independently classify assessedTier; tier3 if touching ${TIER3_PATHS}).`,
              ...(combinedFeatures.length > 0
                ? [`Affected features: ${combinedFeatures.join(", ")}`]
                : []),
              `Expected verification command: ${auditExpectedVerifyCmd}`,
              ``,
              `Verifier (GPT-6.3 Astra) report to audit:`,
              JSON.stringify(verified.value, null, 2),
              ``,
              `Steps:`,
              `1. Fetch origin and inspect git diff origin/main...${currentHeadSha} and git show ${currentHeadSha}:<path> without modifying repository files or materializing .venv.`,
              `2. Audit the CODE against AGENTS.md: single invariant ownership, $0 spend protection, no suppressions or weakened checks/mutants, 1,000-line file discipline, skill/SKILL.md sync, and simplicity. Report CODE/POLICY findings only in blockers/shoulds and set verdict="APPROVE" if 0 code blockers and 0 code shoulds (else "CHANGES_REQUESTED").`,
              `3. Separately audit the verifier's CAPTURED PROOF: confirm reviewedSha == ${currentHeadSha} on a clean tree, confirm commandsRun covered the required risk tier (including --extended and 14/14 mutants for tier3) and affected feature map journeys with zero silent skips and $0 Modal spend, and confirm external effects were observed. Set proofVerdict="VALID" if adequate or "INSUFFICIENT" with concrete instructions in proofNotes — do NOT add proof-only gaps to code blockers/shoulds or flip code verdict to CHANGES_REQUESTED.`,
              `4. Check all hard-stop rules:\n${HARD_STOP_RULES}`,
              `5. Return full 40-char reviewedSha and assessedTier.`,
            ].join("\n"),
            returns: AuditorResult,
          });

          lastVerifier = verified.value;
          lastAuditor = audited.value;

          const nextTier = maxTier(
            effectiveTier,
            verified.value.assessedTier,
            audited.value.assessedTier,
          );
          const tierUpgraded = nextTier !== effectiveTier;
          effectiveTier = nextTier;
          if (tierUpgraded) {
            yield* tags(["transcribe", effectiveTier, autoMerge ? "full-send" : "full-stop"]);
          }

          if (verified.value.hardStopTriggered && !hardStopReason) {
            hardStopReason = verified.value.hardStopReason ?? "verifier flagged hard-stop trigger";
          }
          if (audited.value.hardStopTriggered && !hardStopReason) {
            hardStopReason = audited.value.hardStopReason ?? "auditor flagged hard-stop trigger";
          }

          const shaMatches =
            verified.value.reviewedSha === currentHeadSha &&
            audited.value.reviewedSha === currentHeadSha;
          const hasCodeFindings =
            verified.value.verdict === "FAIL" ||
            audited.value.verdict !== "APPROVE" ||
            verified.value.blockers.length > 0 ||
            verified.value.shoulds.length > 0 ||
            audited.value.blockers.length > 0 ||
            audited.value.shoulds.length > 0;
          const needsProofRerun =
            !shaMatches || audited.value.proofVerdict !== "VALID" || tierUpgraded;

          if (!hasCodeFindings && !needsProofRerun) {
            cleared = true;
            break;
          }

          if (round === MAX_REVIEW_ROUNDS) {
            break;
          }

          const proofFeedbackParts = [];
          if (!shaMatches) {
            proofFeedbackParts.push(
              `Reviewed SHA mismatch (expected ${currentHeadSha}, verifier=${verified.value.reviewedSha}, auditor=${audited.value.reviewedSha}).`,
            );
          }
          if (tierUpgraded) {
            proofFeedbackParts.push(
              `Risk tier upgraded to ${effectiveTier}; re-run verification at ${effectiveTier} depth.`,
            );
          }
          if (audited.value.proofVerdict !== "VALID") {
            proofFeedbackParts.push(audited.value.proofNotes);
          }
          priorProofFeedback = proofFeedbackParts.length > 0 ? proofFeedbackParts.join(" ") : null;

          if (!hasCodeFindings && needsProofRerun) {
            continue;
          }

          const fix = yield* agent(`fix-r${round}`, {
            thread: impl.thread,
            timeout: "90 minutes",
            quiet: "20 minutes",
            brief: [
              `Independent review round ${round}/${MAX_REVIEW_ROUNDS} on ${currentHeadSha} did not clear.`,
              `You may spawn subagents when useful. Never run a non-Gemini model on antigravity.`,
              `Codex verifier (${verified.value.verdict}, tier=${verified.value.assessedTier} @ ${verified.value.reviewedSha}):`,
              `  Blockers: ${JSON.stringify(verified.value.blockers)}`,
              `  Shoulds: ${JSON.stringify(verified.value.shoulds)}`,
              `  Proof: ${verified.value.proofSummary}`,
              `Gemini auditor (${audited.value.verdict}, tier=${audited.value.assessedTier}, proof=${audited.value.proofVerdict} @ ${audited.value.reviewedSha}):`,
              `  Blockers: ${JSON.stringify(audited.value.blockers)}`,
              `  Shoulds: ${JSON.stringify(audited.value.shoulds)}`,
              `  Proof notes: ${audited.value.proofNotes}`,
              `  Summary: ${audited.value.summary}`,
              ``,
              `Verify each finding against the code, fix every valid blocker/should without scope creep, run scripts/vm --fast, update the PR body if needed, and push to ${impl.value.branch}.`,
            ].join("\n"),
            returns: FixResult,
          });

          const afterFix = yield* readPrSnapshot(`read-head-fix-r${round}`, pr);
          if (!afterFix.headSha) {
            return {
              outcome: "stop" as const,
              reason: `forge did not report PR headSha after fix round ${round}`,
            };
          }
          currentHeadSha = afterFix.headSha;
          const afterFixFiles = yield* readPrChangedFiles(`read-files-fix-r${round}`, prUrl);
          const tierBeforeFix = effectiveTier;
          applyChangedFilesAudit(afterFixFiles);
          if (effectiveTier !== tierBeforeFix) {
            yield* tags(["transcribe", effectiveTier, autoMerge ? "full-send" : "full-stop"]);
          }
          if (fix.value.hardStopTriggered && !hardStopReason) {
            hardStopReason = fix.value.hardStopReason ?? "fix round flagged hard-stop trigger";
          }
        }

        return {
          outcome: cleared ? ("cleared" as const) : ("not-cleared" as const),
          prUrl,
          headSha: currentHeadSha,
          effectiveTier,
          hardStopReason,
          lastVerifier,
          lastAuditor,
        };
      }),
    );

    if (buildResult.outcome === "stop") {
      return yield* stop(buildResult.reason);
    }

    const pr = { project: PROJECT, url: buildResult.prUrl };
    const { headSha: currentHeadSha, effectiveTier, hardStopReason, lastVerifier, lastAuditor } =
      buildResult;

    if (buildResult.outcome !== "cleared") {
      yield* ask("escalate-review", {
        kind: "escalate",
        title: `Transcribe factory paused after ${MAX_REVIEW_ROUNDS} review rounds: ${payload.title}`,
        choices: ["acknowledge"],
        data: {
          prUrl: buildResult.prUrl,
          headSha: currentHeadSha,
          verifier: lastVerifier,
          auditor: lastAuditor,
        },
        timeout: "3 days",
      });
      return yield* stop("review did not converge within round budget");
    }

    const standing = yield* pullRequests.wait("ci-checks", pr, {
      until: "checks",
      timeout: "2 hours",
    });
    if (Option.isNone(standing)) {
      return yield* stop("timed out waiting for PR checks");
    }
    if (standing.value.state !== "open") {
      return yield* stop(`PR is already ${standing.value.state}`);
    }
    if (standing.value.checks !== "passing") {
      yield* ask("escalate-ci", {
        kind: "escalate",
        title: `CI ${standing.value.checks} on ${buildResult.prUrl}`,
        choices: ["acknowledge"],
        data: { standing: standing.value, headSha: currentHeadSha },
        timeout: "3 days",
      });
      return yield* stop(`CI checks ${standing.value.checks}`);
    }

    const reviewSummary = [
      `### Transcribe Factory Gate`,
      `- **Reviewed HEAD:** \`${currentHeadSha}\``,
      `- **Risk tier:** \`${effectiveTier}\``,
      `- **Author:** \`${MODELS.author.instanceId}/${MODELS.author.model}\``,
      `- **Independent Verifier:** \`${MODELS.verifier.instanceId}/${MODELS.verifier.model}\` — **${lastVerifier?.verdict}** (\`wheel sha256\`: \`${lastVerifier?.wheelSha256 ?? "n/a"}\`)`,
      `- **Third-Family Auditor & Proof Check:** \`${MODELS.auditor.instanceId}/${MODELS.auditor.model}\` — **${lastAuditor?.verdict}** (proof: **${lastAuditor?.proofVerdict}**)`,
      `- **Hard-stop triggers:** ${hardStopReason ?? "none"}`,
      `- **Proof summary:** ${lastVerifier?.proofSummary ?? ""}`,
    ].join("\n");

    yield* step("post-summary", { returns: Schema.Void }, pullRequests.comment(pr, reviewSummary));

    const needsHumanApproval = !autoMerge || hardStopReason !== null;
    if (needsHumanApproval) {
      const decision = yield* ask("approve-merge", {
        kind: "merge",
        title: hardStopReason
          ? `Hard-stop (${hardStopReason}) — merge ${payload.title}?`
          : `Ready to squash-merge ${payload.title}?`,
        choices: ["merge", "hold"],
        data: {
          prUrl: buildResult.prUrl,
          headSha: currentHeadSha,
          riskTier: effectiveTier,
          hardStopReason,
          wheelSha256: lastVerifier?.wheelSha256 ?? null,
          proofSummary: lastVerifier?.proofSummary ?? "",
        },
        timeout: "3 days",
      });
      if (Option.isNone(decision) || decision.value.choice !== "merge") {
        return yield* stop("held at merge gate");
      }
    }

    const mergeOutcome = yield* within(
      "transcribe-merge",
      { limit: 1 },
      Effect.gen(function* () {
        const snapshot = yield* readPrSnapshot("read-pr-before-merge", pr);
        if (snapshot.state !== "open") {
          return { outcome: "stop" as const, reason: `PR already ${snapshot.state}` };
        }
        if (snapshot.isDraft) {
          return { outcome: "stop" as const, reason: "PR was moved back to draft" };
        }
        if (snapshot.baseBranch !== "main") {
          return {
            outcome: "stop" as const,
            reason: `refusing to merge into non-main base ${snapshot.baseBranch}`,
          };
        }
        if (snapshot.headSha !== currentHeadSha) {
          return {
            outcome: "stop" as const,
            reason: `PR head moved from verified ${currentHeadSha} to ${snapshot.headSha ?? "unknown"}`,
          };
        }
        if (
          snapshot.mergeability !== "mergeable" ||
          snapshot.baseComparison !== "up-to-date" ||
          (snapshot.behindBy ?? 0) > 0
        ) {
          return { outcome: "needs-rebase" as const, snapshot };
        }

        // T3's pullRequests.act SDK accepts only mergeMethod (no expectedHeadSha).
        // We check headSha immediately before and after merge inside the serialized
        // transcribe-merge lock and escalate on any mismatch; use CLI transcribe-ship
        // (`gh pr merge --match-head-commit`) when forge-side atomic SHA pinning is required.
        const merged = yield* step.try(
          "merge-pr",
          { returns: Schema.Void },
          pullRequests.act(pr, "merge", { mergeMethod: "squash" }),
        );

        const after = yield* readPrSnapshot("confirm-merged", pr);
        if (after.state !== "merged") {
          const detail = merged.outcome === "failed" ? ` (${merged.reason})` : "";
          return {
            outcome: "stop" as const,
            reason: `PR state is ${after.state} after merge attempt${detail}`,
          };
        }
        if (after.headSha && after.headSha !== currentHeadSha) {
          return {
            outcome: "head-mismatch" as const,
            mergedSha: after.headSha,
          };
        }
        return {
          outcome: "merged" as const,
          value: {
            merged: true,
            prUrl: buildResult.prUrl,
            headSha: currentHeadSha,
            riskTier: effectiveTier,
          },
        };
      }),
    );

    if (mergeOutcome.outcome === "needs-rebase") {
      yield* ask("escalate-mergeability", {
        kind: "escalate",
        title: `PR not up-to-date/mergeable (${mergeOutcome.snapshot.mergeability}, ${mergeOutcome.snapshot.baseComparison}): ${payload.title}`,
        choices: ["acknowledge"],
        data: { prUrl: buildResult.prUrl, snapshot: mergeOutcome.snapshot },
        timeout: "3 days",
      });
      return yield* stop(
        `PR not mergeable (${mergeOutcome.snapshot.mergeability}, baseComparison=${mergeOutcome.snapshot.baseComparison})`,
      );
    }
    if (mergeOutcome.outcome === "head-mismatch") {
      yield* ask("escalate-head-mismatch", {
        kind: "escalate",
        title: `WARNING: PR merged head ${mergeOutcome.mergedSha} differs from verified ${currentHeadSha}`,
        choices: ["acknowledge"],
        data: {
          prUrl: buildResult.prUrl,
          verifiedSha: currentHeadSha,
          mergedSha: mergeOutcome.mergedSha,
        },
        timeout: "3 days",
      });
      return yield* stop(
        `merged head ${mergeOutcome.mergedSha} differed from verified ${currentHeadSha}`,
      );
    }
    if (mergeOutcome.outcome === "stop") {
      return yield* stop(mergeOutcome.reason);
    }
    return mergeOutcome.value;
  }),
);

workflow(
  "transcribe-issue-factory",
  {
    version: 1,
    payload: Issue,
    triggers: [issues.opened({ project: PROJECT, labels: ["transcribe-auto"] })],
  },
  Effect.fn(function* (issue) {
    yield* subject(issue);
    yield* title(`${issue.displayKey} ${issue.title}`);
    yield* tags(["transcribe", "issue-auto"]);

    const detail = yield* step(
      "read-issue",
      { returns: IssueBody },
      Effect.map(issues.read(issue), (d) => ({
        title: d.title,
        body: d.body ?? "",
        url: d.url,
      })),
    );

    const outcome = yield* invoke(
      "run-factory",
      transcribeFactory,
      {
        title: `${issue.displayKey}: ${detail.title}`,
        brief: detail.body || detail.title,
        riskTier: "tier2",
        autoMerge: false,
        issueUrl: detail.url,
      },
      { key: `issue/${issue.key}` },
    );

    if (outcome.outcome !== "completed") {
      return yield* stop(`factory ${outcome.outcome}: ${outcome.reason}`);
    }
    return outcome.value;
  }),
);
