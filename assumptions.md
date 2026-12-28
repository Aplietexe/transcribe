# Assumptions

What Transcribe takes as true about the world, without proof. A case that can only happen when one of these is false gets no code and no check.

1. **A clear error in a rare case costs little.** The agent reads it and runs the command again, or tells the owner. Four things do harm: ordinary work that is refused or never ends, text that is wrong or incomplete but looks right, a charge, and material sent from a project that forbids it.
2. **Modal keeps the $0 spend limit.** When the free credit is used up, Modal stops the work, reports that it has ended, and charges nothing. Transcribe looks at the credit first only to say no early and clearly.
3. **Modal keeps finished work for some days** and gives it out by its number. When it is gone, Modal says so.
4. **Running something twice now and then is fine.** It costs a little free credit. Only agents that ask for the same thing at the same time, or again later, must share the work.
5. **Slow starts, lost connections and killed commands are ordinary. Everything else goes wrong one at a time.** Nothing else fails while Transcribe deals with a fault. A login that worked at the start works to the end.
6. **What was right once stays right.** Checked data does not change inside Transcribe, and other programs, libraries and models do what they did when they were tried. This requires a check of everything where it comes in: the command, the input file, the configuration and what the workers send back.
7. **Only the owner's agents use Transcribe, on the owner's three computers.** They make mistakes, but they do not attack. They rely on nothing that [requirements.md](requirements.md) does not say.
8. **The computers work and are set up as the README says.** The disk has room and the clock is right. No setting changes how Python, FFmpeg, ssh or Modal's library behave, and nobody changes saved results by hand.
9. **Input is what people really have:** PDFs, scans, photos, screenshots, voice notes, lectures and videos. A file that ordinary programs cannot open may be refused. A file is whole, because whatever downloads or copies one says so when it breaks off. A recording comes from one device, so its kind of sound stays the same from beginning to end.
10. **The saved OCR pages show what the OCR model writes.** They are thousands of pages from real books, kept outside this repository. What none of them holds is rare.
11. **Nobody gets around a check on purpose.** Whoever works on Transcribe may forget something, but does not look for a hidden way. So a simple check is enough, and none watches over another.

## Adding one

This list is meant to grow, most of all when new code is reviewed for the first time. A good assumption

- is a fact about the world, not a decision about the code,
- closes a whole kind of case, not only the one at hand,
- is simple to state, because a scope that needs a number or an exception is usually too large or too small,
- asks nothing of the user, such as staying below a size or coming back within a week,
- holds in ordinary use, as far as anybody has seen,
- takes nothing away from a requirement.

If one here nearly fits, widen it instead. If the code has to do something so that it holds, say so in one sentence, as in 6.

Add it in the pull request where it came up, and put it at the top of the description. It counts from then on. The owner may strike it. When real use shows that one is false, correct or remove it, and then deal with the case.
