# remove-watermark

Remove **your own** static watermark from a video. The watermark can be see-through or solid, with one or many copies, but it must stay in the same place for the whole video.

There are two modes:

| Mode | Use it for | How to run |
|---|---|---|
| **General** | any static watermark | add `SCRIPT=old` to the command |
| **Preset** | a tiled, see-through white logo that matches the opacity map included in this repo | default, no extra option |

Not sure which one you need? Use the general mode.

Only use on videos you own or have the rights to edit.

## Folders

| Folder | What goes here |
|---|---|
| `input/` | your video(s) |
| `watermark/` | a tight screenshot of one logo copy (PNG/JPG). Makes the general mode more precise. Not needed for the preset mode, except with AI fill |
| `output/` | results: `_clean.mp4`, `_check.jpg`, `_mask.png`, `_log.txt` |
| `models/` | LaMa AI model (downloads automatically the first time LaMa is used, ~200 MB) |

Do not delete the `.png` file in the main folder. It is the opacity map for the preset mode.

## One-time setup

```bash
git clone https://github.com/azulmouad/watermark-remove.git
cd watermark-remove
make setup
```

This creates a Python environment on your Mac's internal disk and installs everything (OpenCV, PyTorch, ffmpeg). Takes a few minutes.

`python3` missing? Run `xcode-select --install` first.

## General mode: any watermark

Put the video in `input/` and, if you can, a logo screenshot in `watermark/`.

```bash
make check VIDEO="my video.mp4" SCRIPT=old     # check the mask (fast)
make test  VIDEO="my video.mp4" SCRIPT=old     # test on first 5 seconds
make video VIDEO="my video.mp4" SCRIPT=old     # full video → output/my video_clean.mp4
```

Open `output/<name>_check.jpg` after `make check`.
If the mask covers every logo copy, run `make video`.

For a solid logo, AI fill can look cleaner, but it is much slower:

```bash
make video VIDEO="my video.mp4" SCRIPT=old ENGINE=lama
```

## Preset mode: tiled see-through logo

Use the same commands without `SCRIPT=old`:

```bash
make check VIDEO="my video.mp4"
make test  VIDEO="my video.mp4"
make video VIDEO="my video.mp4"
```

This mode subtracts the logo, so hands and faces behind it stay intact. If it says the logo was not found, use the general mode or the AI fill below.

### AI fill (fallback)

Put a tight crop of one logo in `watermark/logo.png` and run:

```bash
make video VIDEO="my video.mp4" EXTRA="--method lama"
```

This is much slower, and it redraws everything under the logo, so it can damage hands that pass behind it.

## Export to another folder

This works in both modes:

```bash
make video VIDEO="my video.mp4" SCRIPT=old EXTRA="-o ~/Downloads/my_video_clean.mp4"
```

Use a file name without spaces after `-o`. An existing file with the same name is overwritten.

## Troubleshooting

| Problem | Fix |
|---|---|
| `moov atom not found`, or a video stops playing | The file is corrupt. Copy the original into `input/` again and re-render to Downloads. Automatic repair rarely works for this error |
| `PytorchStreamReader failed reading zip archive` | The LaMa model is corrupt. Delete `models/big-lama.pt` and run again; it downloads a new copy |
| `logo not found` (preset mode) | Use `SCRIPT=old`, or `EXTRA="--method lama"` |
| Voice runs ahead of the mouth | Render again with the current script, then compare with the original in the same player |
| Logo not fully covered | Preset mode with LaMa: `EXTRA="--method lama --dilate 15"`. General mode: `SCRIPT=old EXTRA="--sensitivity 2"`, or add a better screenshot to `watermark/` |
| Mask catches non-logo parts | `SCRIPT=old EXTRA="--sensitivity 4"` (general mode) or crop the screenshot tighter |
| Faint ghost left after cleaning (preset mode with LaMa) | `EXTRA="--method lama --dilate 15"` to widen the mask |
| Smudgy patches (general mode) | Use `SCRIPT=old ENGINE=lama` |
| Want to edit the mask by hand (general mode) | edit `output/<name>_mask.png`, then add `SCRIPT=old EXTRA="--mask output/<name>_mask.png"` |

## Logs

Everything in the terminal is also saved to `output/<name>_log.txt`.

## How it works

**General mode:** the scene changes but the watermark does not, so the script looks for edges that stay still. It then measures a see-through logo's opacity and subtracts it, or fills a solid logo's area with OpenCV or LaMa AI.

**Preset mode:** the script finds every copy of the logo and subtracts it using the included opacity map. With `--method lama`, it masks every copy and redraws those areas with LaMa AI.

Both modes add the audio from the original video.
