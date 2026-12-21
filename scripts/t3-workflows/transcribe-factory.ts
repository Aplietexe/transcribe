// Durable T3 Code multi-model factory for Transcribe.
// Install a copy into ~/.t3/workflows/ from main with: bash scripts/t3-workflows/install.sh
// Requires Settings -> Labs -> Workflows enabled in T3 Code.
// Bump `version` whenever changing the workflow body while runs may still be active.
// Never import from "effect" or T3; T3, Effect, Schema, Option, Duration, Schedule are globals.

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
const MAX_REVIEW_ROUNDS = 3;

const MODELS = {
  author: {
    instanceId: "claudeAgent",
    model: "claude-fable-5-2",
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

const RiskTier = Schema.Literals(["tier1", "tier2", "tier3"]);
const FeatureId = Schema.Literals([
  "billing-and-policy",
  "cache-and-dedup",
  "wire-and-clients",
  "media-and-rendering",
  "provider-and-workers",
  "eval-and-mutants",
]);

const FactoryPayload = Schema.Struct({
  title: Schema.String,
  brief: Schema.String,
  riskTier: Schema.optional(RiskTier),
  autoMerge: Schema.optional(Schema.Boolean),
  issueUrl: Schema.optional(Schema.String),
});

const ImplementResult = Schema.Struct({
  prUrl: Schema.String,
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

const TIER_RANK: Record<string, number> = { tier1: 1, tier2: 2, tier3: 3 };
const maxTier = (...tiers: Array<"tier1" | "tier2" | "tier3">): "tier1" | "tier2" | "tier3" =>
  tiers.reduce((acc, cur) => (TIER_RANK[cur] > TIER_RANK[acc] ? cur : acc), "tier1");

const TIER3_PATHS =
  "src/transcribe/billing.py, src/transcribe/cache.py, src/transcribe/provider.py, src/transcribe/config.py, src/transcribe/model.py, src/transcribe/wire.py, src/transcribe/host.py, workers/**, scripts/deploy.py, scripts/check_mutants.py, scripts/check-suppressions.py, scripts/t3-workflows/**, .agents/skills/**, .claude/skills/**, AGENTS.md, .github/**";

const HARD_STOP_RULES = [
  "1. Any added/broadened lint or type suppression (# noqa, # flake8: noqa, # ruff: disable, # type: ignore, # ty: ignore, # pyright: ignore outside GPU-container imports in workers/app.py), or weakening of ty --error-on-warning, scripts/check-suppressions.py, scripts/check_mutants.py, or existing test assertions.",
  "2. Unrequested breaking changes to CLI flags, Markdown/JSONL schema, cache keys, TR01 wire protocol, $0 spend-cap checks, or [[rule]] scope enforcement.",
  "3. Changes to .github/workflows/, .github/pull_request_template.md, scripts/deploy.py, scripts/check-suppressions.py, scripts/check_mutants.py, scripts/t3-workflows/, .agents/skills/, .claude/skills/, AGENTS.md, or new dependencies unless explicitly authorized in the task brief.",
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
    if (payload.issueUrl) {
      yield* subject(payload.issueUrl);
    }

    // Hold a build slot only during active implement/review/fix work, never across 3-day human asks.
    const buildResult = yield* within(
      "transcribe-build",
      { limit: 2 },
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
            `3. Run: bash .agents/skills/verify-transcribe/scripts/verify.sh --fast`,
            `4. Commit on a descriptive branch (never main), push, and open a non-draft PR targeting main using .github/pull_request_template.md with exact commands and observed outputs.`,
            `5. Check these hard-stop rules and set hardStopTriggered=true if any apply:\n${HARD_STOP_RULES}`,
          ]
            .filter(Boolean)
            .join("\n"),
          returns: ImplementResult,
        });

        const pr = { project: PROJECT, url: impl.value.prUrl };
        yield* subject(impl.value.prUrl);

        const initPr = yield* readPrSnapshot("read-head-init", pr);
        if (!initPr.headSha) {
          return {
            outcome: "stop" as const,
            reason: "forge did not report PR headSha after implement",
          };
        }

        let effectiveTier = maxTier(requestedTier, impl.value.riskTier);
        yield* tags(["transcribe", effectiveTier, autoMerge ? "full-send" : "full-stop"]);

        let currentHeadSha = initPr.headSha;
        let hardStopReason = impl.value.hardStopTriggered
          ? (impl.value.hardStopReason ?? "author flagged hard-stop trigger")
          : null;
        let lastVerifier = null;
        let lastAuditor = null;
        let priorProofFeedback: string | null = null;
        let cleared = false;

        for (let round = 1; round <= MAX_REVIEW_ROUNDS; round++) {
          const verifyCmd =
            effectiveTier === "tier3"
              ? "bash .agents/skills/verify-transcribe/scripts/verify.sh --extended"
              : effectiveTier === "tier2" && impl.value.affectedFeatures.length > 0
                ? impl.value.affectedFeatures
                    .map(
                      (f) => `bash .agents/skills/verify-transcribe/scripts/verify.sh --feature ${f}`,
                    )
                    .join(" && ")
                : effectiveTier === "tier2"
                  ? "bash .agents/skills/verify-transcribe/scripts/verify.sh --full"
                  : "bash .agents/skills/verify-transcribe/scripts/verify.sh --fast";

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
              `PR: ${impl.value.prUrl}`,
              `Branch: ${impl.value.branch}`,
              `Expected HEAD SHA: ${currentHeadSha}`,
              `Current risk tier: ${effectiveTier} (independently assess the diff: classify as tier3 if it touches ${TIER3_PATHS}, and if you upgrade to tier3 run verify.sh --extended immediately).`,
              priorProofFeedback ? `Prior proof audit feedback to address: ${priorProofFeedback}` : "",
              ``,
              `Steps:`,
              `1. Fetch origin and checkout ${currentHeadSha} (detached HEAD). Verify git rev-parse HEAD == ${currentHeadSha}.`,
              `2. Read AGENTS.md and .agents/skills/verify-transcribe/SKILL.md plus affected files in .agents/skills/verify-transcribe/features/.`,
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
          const audited = yield* agent(`audit-gemini-r${round}`, {
            project: PROJECT,
            model: MODELS.auditor,
            workspace: { type: "worktree", baseRef: "origin/main", startFromOrigin: true },
            runtimeMode: "full-access",
            timeout: "45 minutes",
            quiet: "20 minutes",
            title: `Factory audit r${round}: ${payload.title}`,
            brief: [
              `You are the independent third-family structural, policy, and proof auditor (round ${round}/${MAX_REVIEW_ROUNDS}). Read-only audit: do NOT edit or push files.`,
              `You may spawn read-only subagents when you deem it useful (e.g., to inspect cross-module callers or invariants). Never run a non-Gemini model on antigravity.`,
              `PR: ${impl.value.prUrl}`,
              `Branch: ${impl.value.branch}`,
              `Expected HEAD SHA: ${currentHeadSha}`,
              `Current risk tier: ${expectedTierAfterVerify} (independently classify assessedTier; tier3 if touching ${TIER3_PATHS}).`,
              `Expected verification command: ${verifyCmd}`,
              ``,
              `Verifier (GPT-6.3 Astra) report to audit:`,
              JSON.stringify(verified.value, null, 2),
              ``,
              `Steps:`,
              `1. Fetch origin and inspect git diff origin/main...${currentHeadSha} without modifying repository files.`,
              `2. Audit the CODE against AGENTS.md: single invariant ownership, $0 spend protection, no suppressions or weakened checks/mutants, 1,000-line file discipline, skill/SKILL.md sync, and simplicity. Report CODE/POLICY findings only in blockers/shoulds and set verdict="APPROVE" if 0 code blockers and 0 code shoulds (else "CHANGES_REQUESTED").`,
              `3. Separately audit the verifier's CAPTURED PROOF: confirm reviewedSha == ${currentHeadSha}, confirm commandsRun covered the required risk tier (including --extended and 14/14 mutants for tier3) and affected feature map journeys with zero silent skips and $0 Modal spend, and confirm external effects were observed. Set proofVerdict="VALID" if adequate or "INSUFFICIENT" with concrete instructions in proofNotes — do NOT add proof-only gaps to code blockers/shoulds or flip code verdict to CHANGES_REQUESTED.`,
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
              `Verify each finding against the code, fix every valid blocker/should without scope creep, run verify.sh --fast, update the PR body if needed, and push to ${impl.value.branch}.`,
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
          if (fix.value.hardStopTriggered && !hardStopReason) {
            hardStopReason = fix.value.hardStopReason ?? "fix round flagged hard-stop trigger";
          }
        }

        return {
          outcome: cleared ? ("cleared" as const) : ("not-cleared" as const),
          prUrl: impl.value.prUrl,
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
