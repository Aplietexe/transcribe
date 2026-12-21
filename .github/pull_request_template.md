## Problem

<!-- What defect, gap, or requirement does this PR address, and why does it matter? -->

## Change

<!-- Concise summary of the design and files changed. Note any simpler options considered. -->

## Guarantees & Surfaces

Mark each applicable guarantee and note how this change preserves or affects it:

- [ ] Spend protection ($0 spend limit, 30-day `verified_on`, `$0` billed / Plan Cost checks, exit 75 vs. 77)
- [ ] Single submission & recovery (`flock` dedup, atomic cache writes, unresolved-pending blocking, retryable `Failed`)
- [ ] Provenance & result validation (`app`/`settings`/`revision`/`sha256` match, ordering and duration checks)
- [ ] Project scope & cross-platform framing (`[[rule]]` intersection, NFC/casefold paths, `TR01` hello handshake, `wsl.exe`/`ssh -T`)
- [ ] Zero unintended Modal spend (offline tests pass with outbound network blocked; live GPU runs authorized separately)
- [ ] CLI flags, Markdown/JSONL output, `skill/SKILL.md`, and worker lockfiles checked

## Verification

<!-- Exact commands run, built wheel SHA-256, and observed outputs (not just "tests pass"). -->

- Commands run:
- Built wheel SHA-256 (if applicable):
- Observed proof / tests kept (note ephemeral repro vs. permanent regression test):
- Unverified / limits:

## Independent Review

<!-- Fill in before merging autonomous or cross-model reviewed PRs. -->

- Author model / harness:
- Reviewer model(s) / verdict / reviewed SHA:
- Open `blocker` or `should` findings:
