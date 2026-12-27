---
name: transcribe-ship
description: Take a Transcribe change from a branch to a pull request that is ready to merge, or merge it too when the user says "full-send". Use for "ship this", "full-stop" or "full-send".
---

# Ship a change

By default, stop when the pull request is ready to merge (`full-stop`). Merge it yourself only when the user says `full-send` for this task.

1. Finish the first two steps of the order of work in `AGENTS.md`.
2. Get a review with the `council` skill. Use all three reviewers if the change touches money, project rules, or how work is shared or sent to Modal. Otherwise use one, from another model family than the author's. The guarantees are `requirements.md`.
3. Open the pull request. Give new assumptions first, then what changed and why, what you ran and what came out, and the table from `council`.
4. Call `watch_pull_request` and end your turn.
5. If `main` has moved, rebase and run `./check` again. The reviewers look again only if your own change became different.
6. `full-stop`: call `unwatch_pull_request` and hand over. `full-send`: merge exactly the commit that was reviewed and checked, and confirm that it is on `main`.

   ```sh
   gh pr merge <number> --squash --match-head-commit <commit>
   ```

Also with `full-send`, stop and ask when something under "Never without the owner's word" in `AGENTS.md` comes up, or when the reviews do not come to an end.
