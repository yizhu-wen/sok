# Listening Examples

The project page (`index.html`, section "Audio Demos") plays the 47 curated
MP3 clips in this directory, each with a spectrogram in `spectrograms/`
(0-8 kHz, the 16 kHz evaluation band; dB relative to the clip's peak):

- digital-level: 15 attack settings, each on one LJSpeech speech clip and one
  M4Singer music clip;
- physical-level: 5 re-recording conditions on Timbre-watermarked LJSpeech;
- AI-induced: 5 voice-conversion and 7 TTS settings on Timbre-watermarked
  LJSpeech.

`manifest.json` lists every clip with its source WAV, display label, and the
metrics recorded when the clip was generated. For physical-level and
AI-induced clips, `bit_accuracy` is Timbre's accuracy decoded from that clip
alone; the paper reports means over the full test sets.

How the clips are produced:

```bash
python3 scripts/build_reviewer_audio_demo.py   # one preview per setting (702 clips, seed 2026)
python3 scripts/curate_demo_clips.py --prune   # keep the 47 page clips, draw spectrograms
```
