<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/logo-light.svg">
    <img src="assets/logo-dark.svg" width="240" alt="Video Teardown">
  </picture>
</p>

<h1 align="center">video-teardown</h1>

<p align="center"><strong>Your AI agent can't watch a video. Give it eyes and ears.</strong><br>Cuts, shots, text, speech and sound effects, measured on your machine.</p>

## ✦ What you get

| Eyes | Ears |
|:---|:---|
| Cuts and shot list | Speech with word timestamps |
| One frame per shot and per second | Sound effects, named and timed |
| On-screen text (OCR) | Loudness, voice and music separated |
| Movement and zooms | How each sound lines up with words, cuts and tempo |

Your video is not uploaded anywhere. Free models, no account, no key.

## ✦ Install

```bash
npx skills add restdigital/video-teardown
```

Then ask your agent to run the installer of the skill (`scripts/installer.py`). Needs Python 3.10 to 3.12 and ffmpeg.

## ✦ Ask it

| You say | It does |
|:---|:---|
| "Break down this short" | Full report and frame sheets |
| "Where do they place their sound effects?" | Timing table against words, cuts and tempo |
| "Check my edit before I post" | Cuts, subtitles, levels |

The report is currently written in French; your agent reads it and answers in your language. Tested on Windows with an RTX 3080.

## ✦ License

[MIT](LICENSE). The downloaded models keep their own licences.
