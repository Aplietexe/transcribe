# Billing and policy

Before dispatching new inference work, `transcribe-host` verifies workspace identity, `spend_limit == 0`, a non-expired `verified_on` date (<31 days), `$0` billed cost, zero unexpected plan charges, and sufficient Starter credit headroom, intersected with project `[[rule]]` policies.

## Sub-features

- `spend-cap-gates` rejects non-zero `spend_limit`, `bool`/`float` TOML literals, expired or future `verified_on` dates, missing `Credits` adjustments, and non-zero billed or Plan Cost with exit `77`.
- `router-pinning-and-failover` can try another workspace only before pinning new work. The router rechecks credit after four PDF dispatches or 60 seconds. Low credit on the pinned workspace stops new work with exit `75`.
- `project-rules` intersects `[[rule]]` policies across input path, resolved symlink path, and current working directory using NFC-normalized paths (case-insensitive on macOS, Windows, and `/mnt/<drive>`), with `allow = []` blocking automatic runs.
- `zero-cred-cache-hit` serves full cache hits without connecting to Modal or requiring workspace credentials.

## How to get to it (user POV)

- Enroll workspaces and `[[rule]]` policies in `~/.config/transcribe/config.toml` (or `$XDG_CONFIG_HOME/transcribe/config.toml`).
- Run `transcribe` from a restricted directory, on a restricted file, or with stdin `-` inside a restricted cwd.
- Observe exit `75` on transient/credit limits and exit `77` on policy, enrollment, or billing anomalies.

## Driving it with verify-transcribe

Preconditions:

- `verify.sh --doctor` reports `.venv`, `unshare -Urn`, `jq`, `rg`, and `ffmpeg` available.
- No manual override points `HOME`, `XDG_CONFIG_HOME`, or `XDG_CACHE_HOME` at real `~/.config/transcribe` or `~/.cache/transcribe`.

- **Run full billing-and-policy feature suite.** Execute `scripts/vm --feature billing-and-policy`. Unit billing/config suites, real-SDK loopback gRPC billing/identity tests (`test_provider.py`), and installed-wheel policy/spend/cache-hit tests (`test_installed.py`) all pass inside `unshare -Urn` with `skipped == 0`.
- **Check refusal and replay separately.** In `junit.xml`, find the installed cases starting with `test_installed_spend_policy` and `test_cold_pdf_image_and_delayed_video`. The first asserts exit `77` and zero lookups, billing reads and accepted calls for `allow = []`. The second removes credentials after three accepted PDF pages. Replay by new filename and stdin leaves all three counters unchanged.
- **Verify exit 75 vs. 77 split.** Inspect `test_provider.py` (`test_connect_remaining_and_identity_mismatch`): gRPC `UNAVAILABLE` during connect or billing yields exit `75`, while `PERMISSION_DENIED`, wrong workspace name, or non-zero `billed_cost` yields exit `77`.

## Gotchas

- `Router.choose(..., recover=...)` intentionally bypasses `verified_on` and `remaining()` checks so an already-accepted `Pending` call can still be recovered without resubmitting, as long as the recorded workspace remains enrolled and in scope.
- Empty `XDG_CONFIG_HOME=""` or `XDG_CACHE_HOME=""` must fall back to `~/.config` and `~/.cache`, not resolve relative to cwd.
