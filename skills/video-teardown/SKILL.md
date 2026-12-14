---
name: video-teardown
description: "Takes a video or audio file apart on your own machine: cuts, shots, on-screen text, speech, sound effects, loudness and sound timing. Use for any reference video to imitate, a competitor short, or a quality check of your own edit before posting."
---

# Video teardown

Answer "what do we see, what do we hear, and at what instant" from measurements, not guesses. Everything runs locally. Answer in the user's language.

## Run
```
python <skill>/scripts/analyser.py <video.mp4> --sortie <folder>
```
Options: `--langue en`, `--appareil cpu|cuda`, `--modele-whisper <name or folder>`, `--seuil-coupe 0.3`, `--seuil-son 0.12`, `--sans-ocr`, `--sans-separation`, `--refaire <step|tout>`.
Each step is cached in `<folder>/cache/`: if a run is cut off, launch the same command again.

## Install, once per machine
Python 3.10 to 3.12 and ffmpeg, then `python <skill>/scripts/installer.py`. It creates a virtual environment, installs the packages and downloads free models (about 660 MB, about 1 GB with an NVIDIA card, plus the Python packages; no account or key). An NVIDIA card makes it about four times faster.

## Output (the report is written in French)
| File | Content |
|---|---|
| `RAPPORT.md` | Specs, summary, sound effects, shot-by-shot timeline, music, speech, on-screen text, limits |
| `planche_plans_*.jpg` | One frame per shot. **Look at these.** |
| `planche_temps_*.jpg` | One frame per second: transitions, zooms, animated text |
| `timeline.png`, `timeline.csv` | Shots, loudness, voice, text, effects, half a second per row |
| `spectro_*.png` | Spectrograms with cuts and effects |
| `donnees.json`, `pistes/` | Raw data, separated voice and background tracks |

## Read it
1. Read the summary, then `timeline.png`.
2. Look at the shot sheets and name each shot yourself (close-up, wide, insert). The tool does not guess it.
3. Flash or gradual cuts are estimates: confirm them on the time sheets.
4. Sound effects above the threshold are probable, weaker ones are leads. An unnamed strong attack still shows on the spectrogram.
5. Sound timing table: a placement rule exists only when the percentage is clearly above the chance column, over several videos of the same account.
6. Label each conclusion measured or estimated.

## Limits
No song or artist name. Short synthetic sounds can be missed or misnamed. Voice separation leaks. Word timing is within 50 to 100 ms. OCR struggles with stylised text. The data says where a sound falls, not why.
