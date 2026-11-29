# MazimaCheck

Check a photo or video before you trust it. MazimaCheck estimates whether an image is AI-generated, shows where its suspicion is highest, boxes and checks faces, and tests whether the verdict survives chat-app compression. Everything runs in your browser: nothing is uploaded.

Live at https://mazimacheck.dev (the earlier version is kept at /classic/).

The How it works page explains the verdicts and how to read them.


## Run it yourself
The app is static files, so there is nothing to install to use it.

```
git clone https://github.com/Grace-Wanja/ucu-ai-image-detector
cd ucu-ai-image-detector
python3 -m http.server 8765
```
Open http://localhost:8765/ . The first visit downloads about 94 MB of model files from the same folder and saves them in the browser, after which it works offline. The live version is at https://mazimacheck.dev .

## Tests and benchmark
```
pip install -r requirements.txt
playwright install chromium
python -m pytest            # 13 checks: model files, valid input, bad input, edge cases, stress test
python scripts/benchmark.py # writes docs/benchmark.json (start-up time, time per photo, download sizes)
```
On a phone, read the line "Checked on this device in X s" under any score.

## More documents
- `docs/SCOPE.md`: intended user, objectives, and what the system does not claim.
- `notebooks/`: training, evaluation and export notebooks.
