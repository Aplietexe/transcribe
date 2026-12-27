# Wire and clients

`transcribe` communicates with `transcribe-host` over length-prefixed binary frames beginning with a `b"TR01"` + `Hello` handshake, enabling client-only installs on Windows (`wsl.exe`) and macOS (`ssh -T`) without `modal` installed while failing fast on unexpected banner text.

## Sub-features

- `hello-handshake-and-banners` verifies `b"TR01"` + `Hello` version/cache-root framing and decodes UTF-8 or UTF-16LE `wsl.exe`/SSH error banners into exit `75` diagnostics.
- `short-read-and-duplex-framing` reassembles short reads and surfaces queued `Error` frames over broken pipes. The allowed failure codes are `1`, `2`, `75` and `77`.
- `client-only-isolation` exercises the installed client without Modal on Linux. Windows and macOS CI separately install the wheel, check that Modal is absent and run `--version`.
- `cross-platform-helper-command` builds exact `wsl.exe --distribution <distro> --cd ~ --exec .local/bin/transcribe-host` on `win32` and `ssh -T -o BatchMode=yes ...` on `darwin`.

## How to get to it (user POV)

- Run `transcribe --version`, `transcribe --pages 3,1-2 book.pdf`, `transcribe --jsonl - < scan.png`, or pipe output to `rg`/`jq`.
- Run `transcribe-host` directly over stdin/stdout to inspect the `TR01` + `Hello` handshake.
- Set `host = "wsl"` and optional `wsl_distribution` in client `~/.config/transcribe/config.toml`.

## Driving it with verify-transcribe

Preconditions:

- The VM runner builds the wheel and supplies `jq` and `rg`.

- **Run offline.** Execute `scripts/vm --feature wire-and-clients`. Check `junit.xml` for CLI and config tests, wire exit codes in `test_contracts.py`, transport cases in `test_transport.py` and zero skips.
- **Check both installs.** In `test_installed.py`, the fixture imports Modal in the host venv and checks for `ModuleNotFoundError` in the client venv. Find `test_pipes_and_format_change_without_modal_installed` for Markdown, JSONL and stdin. The development venv includes test dependencies and cannot prove client isolation.
- **Check the offline fleet simulation.** Find both cases of `test_fleet_with_eligible_project_never_contacts_modal` in `test_fleet.py`. Temporary tool paths and an SSH shim simulate WSL and macOS. One case checks output over 160 KiB and the other rejects cache root skew. Both check for zero provider contact and no cache creation.
- **Check actual machines only with explicit authorization after rollout.** From WSL outside the offline namespace, run `.venv/bin/python scripts/verify_fleet.py --wheel dist/transcribe_filter-*.whl`. The installed helper receives only an empty-scope request and must return a `77` error frame. Each client separately renders a synthetic reply from a temporary WSL file as over 160 KiB of JSONL. This writes no live cache entry.

## Gotchas

- The fleet script compares client versions with each other, helper `Hello` versions with each other, and cache roots across machines. It allows different client and helper versions. `--wheel` prints a reference digest only. It does not compare installed files.
- For Windows the script uses `ssh pc` to start the installed uv tool's `Scripts\python.exe -I -c` via PowerShell. That Python process calls `wsl.exe` directly for the helper and separately for `/bin/cat` to read the synthetic frame.
- Post-completion teardown errors in `host.py` or slow helper exit in `cli.py` must warn on stderr without corrupting already-complete stdout.
