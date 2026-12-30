# Assumptions

We do not write code or tests for cases that can only happen when one of these assumptions is false. Threat models belong here alongside other operating assumptions.

## Operating assumptions

1. Only trusted local users and agents run or modify Transcribe. They may make mistakes, but they do not attack the program or try to evade checks, and they rely only on behavior stated in [requirements.md](requirements.md).
2. The host and client machines work and are set up as described in [README.md](README.md). Disk space is sufficient, clocks are accurate, environment settings do not alter how Python, FFmpeg, ssh, or Modal behave, and nobody edits cached files by hand.
3. Modal enforces the $0 monthly spend limit on each configured Starter workspace, stopping work when free credit runs out without charging the account. Transcribe checks remaining credit up front only to fail early with a clear message.
4. Modal keeps finished call results for several days by call ID and reports clearly when a call is gone.
5. Slow cold starts, dropped connections, and killed commands happen during normal use. Other failures occur one at a time, and a Modal login that works at the start of a command keeps working until it finishes.
6. Verified external programs, libraries, and models keep behaving consistently, and validated data does not corrupt inside Transcribe.
7. Inputs are real PDFs, scans, photos, screenshots, voice notes, lectures, and videos. Files that ordinary tools cannot open may be rejected. Files arrive whole because download or copy tools report truncation, and each recording comes from one device with consistent audio characteristics throughout.
8. Large samples of saved OCR pages from real documents passed through `TRANSCRIBE_PAGES` represent what the OCR model writes, so HTML quirks absent from those pages are rare.

## Adding or changing assumptions

Propose a new or wider assumption when work or review turns up a failure case under conditions this project should not have to handle. New or wider assumptions must follow these rules.

1. State a fact about the environment, callers, or threat model. Coding shortcuts do not belong here.
2. Rule out a whole class of cases.
3. Do not rule out anything required by [requirements.md](requirements.md).

Prefer widening an existing assumption over adding a new one. Put the edit in the same PR where the case came up, and list it at the top of the PR description so the owner sees it first. A proposed assumption applies during the remaining review rounds of that PR. Any unrequested edit here needs owner approval before merging.

If a real case breaks an assumption, tell the owner which one broke. When the owner decides to support that case, narrow or remove the assumption first, then change the program.
