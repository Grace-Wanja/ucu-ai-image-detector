# MazimaCheck: scope, objectives and boundaries

## Intended user and task
- **User:** a fact-checker, journalist, or any person in Uganda or East Africa who receives a photo (often through WhatsApp or social media) and needs a quick, honest first screening before sharing it.
- **Task:** estimate how likely a still photo is to be AI-generated, show where in the photo the model's suspicion is highest, and say how reliable that kind of verdict has been on test images.
- **Decision supported:** triage. "Does this image need extra verification before I share it?" It is a screening aid, not a judge.
- **Operating environment:** any modern browser on a phone or laptop. Everything runs on the user's device, so photos are never uploaded. First use downloads about 45 MB of model files once, then works offline.

## System objectives (what completeness is measured against)
| # | Objective | How it is verified |
|---|-----------|--------------------|
| O1 | Score a photo with a verdict zone (likely real, uncertain, likely AI) and a plain-language meaning, in the browser, without notebooks | `tests/test_app.py` |
| O2 | Zones are defined from measured test outcomes, not guessed | Zone table in the report, 941 held-out images |
| O3 | Show where the suspicion is highest (suspicion map) | App, "Show the suspicion map" |
| O4 | Let a user test how compression changes the verdict (stress test) | Lab, `tests/test_app.py` |
| O5 | Score a whole folder and return a confusion matrix (batch test) | Lab, batch test |
| O6 | Work offline after first load, keep history on the device, never upload photos | Service worker, history view |
| O7 | Reject bad input clearly and never crash | `tests/test_app.py` (text file, corrupt image, oversized file, tiny image, extreme aspect ratio) |
| O8 | Report measured speed and resource use | `docs/benchmark.json`, timing line under every score |

## What the system does not claim
- It does **not** prove that a photo is real. A "likely real" verdict was right 84% of the time on the 941 test images, so it is useful but not proof.
- It does **not** catch every AI image. At the 40% decision line it missed 23% of AI photos overall and 31% of those shared on Reddit. About 10% of AI photos scored low enough to be called "likely real".
- It raises false alarms. At the 40% decision line about 31% of real photos were scored as AI (35% on Reddit), which is why scores from 30% to 50% are shown as Uncertain.
- It does **not** identify people, locate where a photo was taken, or replace a human fact-checker.
- Video and face-swap checks were built and tested, then removed: they had no measured accuracy of their own (the face-swap model flagged real faces).
- The suspicion map shows where the model's own scores are highest. It is a guide for where to look, not an explanation of why.
- Results on Ugandan content are indicative only: the evaluation uses public datasets plus a small local set, not a large representative sample.
