# Working on Transcribe

Read [requirements.md](requirements.md) and [assumptions.md](assumptions.md) first. [README.md](README.md) covers installation, and [skill/SKILL.md](skill/SKILL.md) is what other agents read. Each fact stands in one of these files only.

**The goal is extreme confidence that every requirement is met wherever the assumptions hold.** Anywhere else, a clear error is enough. The assumptions keep the set of cases small, so that all effort goes into being sure of that set. These rules come before those of any skill.

**The job comes first.** Transcribe exists to give the whole text of a real lecture or book. A guard that refuses such work, cuts it off or throws it away is as bad a fault as wrong text.

## When something goes wrong, or could

This holds for a failed run, a reviewer's finding and an idea of your own.

**First say it from the user's side:** what they did, what they got and what they should have got, without naming anything inside the program. If nothing is wrong there, there is nothing to repair.

Then take the first answer that fits:

1. **An assumption closes it.** Change nothing. If none does but a reasonable one would, [add it](assumptions.md#adding-one). When new code is reviewed for the first time, this should be the usual answer.
2. **Something is removed or changed so that it cannot happen.**
3. **The general rule that should have prevented it is repaired,** in the one place where it belongs.
4. **A special case is added.** This needs a requirement that asks for it, or a real document or log that shows it. Say which.

Whoever asks for code or a test says why the answers before it do not fit. Whoever removes something only has to say that no requirement needs it.

## Code

- Every piece serves a requirement. If you cannot name it, remove the piece.
- **Nothing inside the program is the user's problem.** A size, a number or a time may decide how the work is done, never whether it is done. Whoever brings in a number says what happens on the other side of it, and the answer has to be: the same result. So no time limit, maximum, counter or reserve of ours makes the program stop, refuse or hang.
- **Only a bound of something outside may reach the user.** One run at Modal can take 24 hours, for example. We ask for all of it, and we do not build anything to go beyond it.
- **Goals for speed are written in the documents, not in the code.** One example is "a command makes at most two round trips". A test may count the round trips from outside, but it never measures time.
- One place turns everything unforeseen into exit 1 and says what went wrong.
- One rule has one place. A comment says only what the code cannot, such as why, or an oddity of another program.
- Client, helper and workers are updated together. Nothing supports an older version.

## Checks

- **A check is worth keeping if it can catch a fault that nobody thought of.** Whoever can name a fault can make it impossible instead. So there are no tests for a single imagined fault, no versions of the program broken on purpose, and no tests of tests.
- **Check what must hold for every input, on much and varied input.** "Every page comes out once, in order, with its own text" is such a rule. Good input is real documents and recordings, saved OCR pages, generated files, and random orders of commands, kills and lost connections.
- **Ask each question where the answer comes fastest.** Inside one process, a rule can be tried on thousands of inputs in a second. Start the installed program only for what shows nowhere else: that the parts fit together, two commands at once, a kill, a pipe, another computer.
- **Two checks of one requirement look at it in different ways,** such as many random orders inside one process and a few with real programs.
- **Judge what comes out, by something independent.** Not by private names, by calls inside, or by a copy of the program's own rule.
- **Widen a check before you add one.** A real failure joins the input of the check that should have caught it, as the document itself or as a kind of file that is generated from now on.
- **Try it yourself.** Before a review, use what you changed as an agent would, on files that the checks do not have. Say in the pull request what you ran and what came out.

| When | Command | Time |
|---|---|---|
| After an edit | `./check tests/test_text.py`, or the tests that fit | A few seconds |
| Before a review, and in CI | `./check` | Under half a minute |
| After a change to the text | `TRANSCRIBE_PAGES=~/code/books/.ocr_benchmark/ocr-2026-11-28-b ./check tests/test_text.py`, and `-d` | Under a minute |
| After a change to the sharing | `HISTORIES=200 ./check tests/test_sharing.py` | A minute or two |
| To try it yourself | `scripts/try.py 'transcribe FILE; …'` | |
| After a deployment | `uv run --locked --extra host pytest -n 4 tests/live.py`, with real workers and credit | Minutes |

The times are goals. If a new check makes a command slower than this, make the check faster before you move it to a later row.

In `scripts/try.py`, `transcribe` is your version, with its own home folder and a stand-in for Modal. The checks run on this computer, and CI tries the command on Windows and a Mac too. If something heavier is needed, use the `heaven` skill, and leave logins, recordings, personal documents and saved results here.

## Order of work

1. Write the code and try it. If a requirement has no check yet, write that first.
2. Clean up. Remove all code that no requirement needs, and every test that another one makes unnecessary.
3. Get it reviewed, and open a pull request against `main`. [transcribe-ship](.agents/skills/transcribe-ship/SKILL.md) says how.

## Never without the owner's word

- Change a requirement.
- Deploy workers, use Modal credit, or change `~/.config/transcribe`, `~/.modal.toml`, `~/.cache/transcribe` or the installed `transcribe`.
- Push to `main`, or merge past a failing `Check`.

Stop only processes that you started, by their number, because other agents run `transcribe` on the same computer. Use `uv`, never `pip`. The clients on Windows and the Mac have no other packages, so whatever the helper needs goes in the `host` extra. Fix what Ruff and ty report instead of silencing it.
