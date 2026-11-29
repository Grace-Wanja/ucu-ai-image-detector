# MazimaCheck: scope, objectives and boundaries

## Intended user and task
- **User:** a fact-checker, journalist, or any person in Uganda or East Africa who receives a photo or clip (often through WhatsApp or social media) and needs a quick, honest first screening before sharing it.
- **Task:** estimate how likely a still photo is to be AI-generated, show where in the photo the model's suspicion is highest, and say how reliable that kind of verdict has been on test images.
- **Decision supported:** triage. "Does this image need extra verification before I share it?" It is a screening aid, not a judge.
- **Operating environment:** any modern browser on a phone or laptop. Everything runs on the user's device, so photos are never uploaded. First use downloads about 94 MB of model files once, then works offline.

## System objectives (what completeness is measured against)
| # | Objective | How it is verified |
|---|-----------|--------------------|
| O1 | Score a photo with a verdict zone (likely real, uncertain, likely AI) and a plain-language meaning, in the browser, without notebooks | `tests/test_app.py` |
| O2 | Zones are defined from measured test outcomes, not guessed | Zone table in the report, 941 held-out images |
| O3 | Show where the suspicion is highest (suspicion map) | App, "Show the suspicion map" |
| O4 | Check individual faces for one style of face swap and say so honestly | App face check, forged-face model evaluation |
| O5 | Let a user test how compression changes the verdict (stress test) | Lab, `tests/test_app.py` |
| O6 | Score a whole folder and return a confusion matrix (batch test) | Lab, batch test |
| O7 | Screen video frame by frame and plot the scores over time | App, Video tab (screening only, not separately evaluated) |
| O8 | Work offline after first load, keep history on the device, never upload photos | Service worker, history view |
| O9 | Reject bad input clearly and never crash | `tests/test_app.py` (text file, corrupt image, oversized file, tiny image, extreme aspect ratio) |
| O10 | Report measured speed and resource use | `docs/benchmark.json`, timing line under every score |

## What the system does not claim
- It does **not** prove that a photo is real. A "likely real" verdict was right about 79% of the time on the test images, so it is weak evidence.
- It does **not** catch every AI image. On the test images it missed about 38% of AI photos, and about 47% of those shared on Reddit.
- It does **not** identify people, locate where a photo was taken, or replace a human fact-checker.
- The face check recognises one style of face swap. Other kinds of fake can pass it.
- The video check scores sampled frames with the photo model. It has no measured accuracy of its own.
- The suspicion map shows where the model's own scores are highest. It is a guide for where to look, not an explanation of why.
- Results on Ugandan content are indicative only: the evaluation uses public datasets plus a small local set, not a large representative sample.
