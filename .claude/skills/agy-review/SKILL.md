---
name: agy-review
description: Adversarial cross-model review of the current diff using Antigravity (agy). Use when asked for an adversarial review, a second opinion, or before finishing a large change.
---

1. Get the diff: `git diff main...HEAD` (or `git diff` if uncommitted). If empty, stop.
2. Run:
   git diff main...HEAD | agy -p "You are a skeptical senior reviewer. Try to
   break this change. Look for bugs, race conditions, unhandled edge cases,
   wrong assumptions, and simpler designs. Read surrounding files as needed.
   For each finding give: severity, file:line, a concrete failing scenario,
   and a suggested fix. Do not edit files. $ARGUMENTS" --mode plan --output-format json
3. Do not trust findings blindly. For each one, reproduce it (write a failing
   test or trace the code). Label it CONFIRMED or REJECTED with the reason.
4. Fix confirmed findings, rerun the tests, then run the review once more.
   Stop after 3 rounds or a clean pass.
5. Report: confirmed and fixed, rejected and why, still open.
