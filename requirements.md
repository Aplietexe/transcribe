# What Transcribe must do

One file goes in, and its whole text comes out, for free. The file can have any size, length and number of pages that the programs and services behind Transcribe can handle. This list is complete. Anything else may end in an error that says what went wrong.

1. **Documents.** A PDF gives one `## Page N` heading and the text of every page asked for, once and in order, blank pages too. An image gives its text. Pages are read upright and sharp enough for small print.
2. **Recordings.** Audio or video gives the speech of its default track, in English or Spanish. The times are those of the recording. Silence gives an empty result.
3. **Readable text.** Headings, lists, tables, formulas and ticked boxes survive as Markdown, and nothing that the model read is dropped. `--jsonl` gives the same text with page numbers or times, and what the model wrote.
4. **Complete or no.** Exit 0 means that everything asked for was written. Cut-off or endlessly repeating output is an error, and so is a reply from workers with other settings. What was written before an error is correct.
5. **Shared work.** What was recognized once is not recognized again, whatever the file is called, whichever pages are asked for and in either format. Agents that ask at the same time share one run.
6. **Killed commands.** The next command picks up the work that is already running at Modal.
7. **No charges.** Work goes only to a Modal workspace that is listed in the configuration, has free credit left and shows no charge.
8. **Project rules.** A folder can forbid Transcribe or limit it to some workspaces. The rule holds for the file, for what a link points to and for the current folder, however the path is spelled, and also when the text is already saved.
9. **Three computers.** The same command works on `wsl`, `pc` and `mac`, and they share saved text.
10. **Exit codes.** 0 complete, 1 failed, 2 wrong input or options, 75 try again later, 77 not allowed. If WSL does not answer, that is 75. Only the transcript goes to stdout.

## Outside

- That nothing ever runs twice. After an error, or when Modal's answer was lost, the next command may run the work again.
- Speaker names, subtitles, translation, and languages other than English and Spanish.
- Images with several frames, and unusual colour formats.
- Reading what an older version saved.
