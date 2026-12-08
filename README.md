# remove-watermark

Remove **your own** watermark from a video. Two scripts:

- **`remove_heygen.py`** — HeyGen tiled watermark (many copies, semi-transparent). Subtracts the logo, so hands and faces behind it stay intact. LaMa AI fill is available as a fallback.
- **`remove_watermark.py`** — any other static watermark (your old company logo, etc.). See-through or solid, one or many copies.

Only use on videos you own or paid for.

## Folders

| Folder | What goes here |
|---|---|
| `input/` | your video(s) |
| `watermark/` | a tight screenshot of one logo copy (PNG/JPG). Not needed for the default HeyGen method |
| `output/` | results: `_clean.mp4`, `_check.jpg`, `_mask.png`, `_log.txt` |
| `models/` | LaMa AI model (downloads automatically the first time LaMa is used, ~200 MB) |

Do not delete `heygen_alpha.png`. It is the HeyGen logo's opacity map, and the default method needs it.

## One-time setup

```bash
git clone https://github.com/azulmouad/watermark-remove.git
cd watermark-remove
make setup
```

This creates a Python environment on your Mac's internal disk and installs everything (OpenCV, PyTorch, ffmpeg). Takes a few minutes.

`python3` missing? Run `xcode-select --install` first.

## HeyGen watermark

Put the video in `input/`.

```bash
make check VIDEO="my video.mp4"     # check the mask (fast)
make test  VIDEO="my video.mp4"     # test on first 5 seconds
make video VIDEO="my video.mp4"     # full video → output/my video_clean.mp4
```

Open `output/<name>_check.jpg` after `make check`. It shows **original | mask | cleaned**.
If the mask covers every logo copy, run `make video`.

### Export to Downloads (recommended)

Render the finished video straight to the Mac's Downloads folder:

```bash
make video VIDEO="my video.mp4" EXTRA="-o ~/Downloads/my_video_clean.mp4"
```

Use a file name without spaces after `-o`. An existing file with the same name is overwritten.

### AI fill (fallback)

If the logo is not found or cannot be subtracted, put a tight crop of one logo in `watermark/logo.png` and run:

```bash
make video VIDEO="my video.mp4" EXTRA="--method lama"
```

This is much slower, and it redraws everything under the logo, so it can damage hands that pass behind it.

## Other watermark (old company logo, etc.)

Same folders, but use `remove_watermark.py` via the Makefile targets with `SCRIPT=old`:

```bash
make check VIDEO="clip.mp4" SCRIPT=old       # check
make test  VIDEO="clip.mp4" SCRIPT=old        # 5-second test
make video VIDEO="clip.mp4" SCRIPT=old        # full video
make video VIDEO="clip.mp4" SCRIPT=old ENGINE=lama   # AI fill for solid logos
```

## Troubleshooting

| Problem | Fix |
|---|---|
| `moov atom not found`, or a video stops playing | The file is corrupt. Copy the original into `input/` again and re-render to Downloads. Automatic repair rarely works for this error |
| `PytorchStreamReader failed reading zip archive` | The LaMa model is corrupt. Delete `models/big-lama.pt` and run again; it downloads a new copy |
| `HeyGen logo not found` | `EXTRA="--method lama"` |
| Voice runs ahead of the mouth | Render again with the current script, then compare with the original in the same player |
| Logo not fully covered | HeyGen with LaMa: `EXTRA="--method lama --dilate 15"`. Old script: `EXTRA="--sensitivity 2"`, or add a better screenshot to `watermark/` |
| Mask catches non-logo parts | `--sensitivity 4` (old script) or crop the screenshot tighter |
| Faint ghost left after cleaning (LaMa) | `EXTRA="--method lama --dilate 15"` to widen the mask |
| Smudgy patches (old script) | use `ENGINE=lama` |
| Want to edit the mask by hand (old script) | edit `output/<name>_mask.png`, then add `EXTRA="--mask output/<name>_mask.png"` |

## Logs

Everything in the terminal is also saved to `output/<name>_log.txt`.

## How it works

**HeyGen script (default):** the logo is white at about 20% opacity, so the real picture is still underneath. The script finds every copy of the logo, then subtracts it using `heygen_alpha.png`.

**HeyGen script with `--method lama`:** finds the logo from your screenshot, masks every copy and redraws the masked areas with LaMa AI.

**Old script, see-through logo:** measures the opacity and subtracts the logo.

**Old script, solid logo:** fills the area with OpenCV or LaMa AI.

Both scripts add the audio from the original video.
