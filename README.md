# city-sky-title-intro (城市名旅行片头)

In-app hybrid-media Agent skill: 4:3 travel/city title opener (`960×720`, 25 fps, 84 frames / `3.36s` MP4) placing a giant deep-crimson wide heavy sans-serif city title (`#5b0709`, `ArchivoBlack-Regular.ttf`) cleanly IN THE SKY behind foreground trees, bridges, window mullions, and buildings using explicit masks or the bundled offline sky model (`assets/sky_seg_model.npz`), with crisp `f8–12` deceleration entry (`70, 33, 12, 3, 0 px`) + 7-step motion-echo trails, white cursive subtitle (`LaBelleAurore.ttf`) flanked by thin crosshairs, and `f56–75` sequential warm-ivory (`#fffaf5`) per-letter highlight.

- **Effect ID**: `b5-v29`
- **Output**: MP4 `960×720` · 25 fps · 84 frames (`3.360s`) · H.264 `yuv420p` `+faststart`
- **Input**: Single travel/city video clip (`.mp4/.mov/.mkv/.webm`) or still photo (`.jpg/.png/.webp` with smooth Ken Burns motion)
- **In-App Compliant**: 100% offline deterministic rendering (Python stdlib + Pillow + NumPy + bundled `assets/sky_seg_model.npz` + ffmpeg), bundled OFL fonts, zero external APIs or runtime downloads, validated with `creation-skill-creator` 7-gate strict preflight (`0 errors, 0 warnings`).

## Quick Usage

See [SKILL.md](SKILL.md) for the full in-app execution contract and [references/params.md](references/params.md) for all JSON parameters.

```bash
python3 scripts/render.py --out outputs --config-json '{"source": "input.mp4", "city": "NEW YORK", "subtitle": "window skyline"}'
```

## License

MIT (see [LICENSE](LICENSE); bundled fonts licensed under SIL OFL 1.1 in `assets/fonts/OFL.txt`).
