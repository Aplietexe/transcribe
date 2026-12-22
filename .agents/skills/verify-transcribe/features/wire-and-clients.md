# Wire and clients

`transcribe` communicates with `transcribe-host` over length-prefixed binary frames beginning with a `b"TR01"` + `Hello` handshake, enabling client-only installs on Windows (`wsl.exe`) and macOS (`ssh -T`) without `modal` installed while failing fast on unexpected banner text.

## Sub-features

- `hello-handshake-and-banners` verifies `b"TR01"` + `Hello` version/cache-root framing and decodes UTF-8 or UTF-16LE `wsl.exe`/SSH error banners into exit `75` diagnostics.
- `short-read-and-duplex-framing` loops `read_exact` across short/unbuffered pipe reads and surfaces queued `Error` frames over broken pipes.
- `client-only-isolation` verifies the wheel installs without `modal` on client machines and serves `--version`, `--pages`, `--lang`, `--jsonl`, and stdin `-` cleanly.
- `cross-platform-helper-command` builds exact `wsl.exe --distribution <distro> --cd ~ --exec .local/bin/transcribe-host` on `win32` and `ssh -T -o BatchMode=yes ...` on `darwin`.

## How to get to it (user POV)

- Run `transcribe --version`, `transcribe --pages 3,1-2 book.pdf`, `transcribe --jsonl - < scan.png`, or pipe output to `rg`/`jq`.
- Run `transcribe-host` directly over stdin/stdout to inspect the `TR01` + `Hello` handshake.
- Set `host = "wsl"` and optional `wsl_distribution` in client `~/.config/transcribe/config.toml`.

## Driving it with verify-transcribe

Preconditions:

- Fresh wheel built in `dist/` and `jq`/`rg` installed on `PATH`.

- **Run full wire-and-clients feature suite.** Execute `bash .agents/skills/verify-transcribe/scripts/verify.sh --feature wire-and-clients`. Runs `test_cli.py`, `test_config.py`, `test_transport.py`, and `test_installed.py` (including both client-only and `[host]` venv installs, wheel `RECORD` audit, and `ssh` shim banner/framing tests) with `skipped == 0`.
- **Verify client-only venv lacks `modal`.** Confirm `test_installed.py` asserts `import modal` exits non-zero in the client-only venv while Markdown/JSONL/stdin pipes succeed.
- **Verify cross-machine parity (opt-in manual release check only, requires explicit user authorization, $0).** When explicitly authorized after a fleet rollout on live `wsl`/`pc`/`mac` installs, run `.venv/bin/python scripts/verify_fleet.py --wheel dist/transcribe_filter-*.whl` outside `unshare -Urn` to verify version, `Hello`, cache-root, and >160 KiB output parity. **Warning:** `verify_fleet.py` temporarily writes and deletes a random-nonce probe entry in live `~/.cache/transcribe`; never run it during automated PR verification (per `AGENTS.md`).

## Gotchas

- Windows OpenSSH (`sshd`) stalls on interactive bidirectional binary pipes, which is why `win32` uses `wsl.exe` directly; `verify_fleet.py` runs Windows handshake checks directly from Windows Python via `helper_command(settings())`.
- Post-completion teardown errors in `host.py` or slow helper exit in `cli.py` must warn on stderr without corrupting already-complete stdout.
