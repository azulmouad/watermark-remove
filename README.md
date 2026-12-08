# remove-watermark

Remove **your own** watermark from a video. The watermark can repeat many times over the frame, but it must stay in the same place for the whole video.

There are two methods:

| Method | Use it for | Result |
|---|---|---|
| **Subtract** (default) | a see-through white logo that matches the opacity map included in this repo | fast; hands and faces behind the logo stay intact |
| **AI fill** (`--method lama`) | other logos, using your own screenshot of the logo | much slower; redraws everything under the logo |

Only use on videos you own or have the rights to edit.

## Folders

| Folder | What goes here |
|---|---|
| `input/` | your video(s) |
| `watermark/` | `logo.png`, a tight screenshot of one logo copy. Only needed for AI fill |
| `output/` | results: `_clean.mp4`, `_check.jpg`, `_mask.png`, `_log.txt` |
| `models/` | LaMa AI model (downloads automatically the first time AI fill is used, ~200 MB) |

Do not delete the `.png` file in the main folder. It is the opacity map for the default method.

## One-time setup

```bash
git clone https://github.com/azulmouad/watermark-remove.git
cd watermark-remove
make setup
```

This creates a Python environment on your Mac's internal disk and installs everything (OpenCV, PyTorch, ffmpeg). Takes a few minutes.

`python3` missing? Run `xcode-select --install` first.

## Remove a watermark

Put the video in `input/`.

```bash
make check VIDEO="my video.mp4"     # check the mask (fast)
make test  VIDEO="my video.mp4"     # test on first 5 seconds
make video VIDEO="my video.mp4"     # full video → output/my video_clean.mp4
```

Open `output/<name>_check.jpg` after `make check`. It shows **original | mask | cleaned**.
If the mask covers every logo copy, run `make video`.

### AI fill for other logos

If the script says the logo was not found, put a tight crop of one logo in `watermark/logo.png` and run:

```bash
make check VIDEO="my video.mp4" EXTRA="--method lama"
make video VIDEO="my video.mp4" EXTRA="--method lama"
```

AI fill invents the pixels under the logo, so it can damage hands that pass behind it.

### Export to another folder

```bash
make video VIDEO="my video.mp4" EXTRA="-o ~/Downloads/my_video_clean.mp4"
```

Use a file name without spaces after `-o`. An existing file with the same name is overwritten.

## Troubleshooting

| Problem | Fix |
|---|---|
| `moov atom not found`, or a video stops playing | The file is corrupt. Copy the original into `input/` again and re-render to Downloads. Automatic repair rarely works for this error |
| `PytorchStreamReader failed reading zip archive` | The LaMa model is corrupt. Delete `models/big-lama.pt` and run again; it downloads a new copy |
| `logo not found` | The logo does not match the included opacity map. Use AI fill: `EXTRA="--method lama"` |
| Voice runs ahead of the mouth | Render again with the current script, then compare with the original in the same player |
| Logo not fully covered, or a faint ghost is left (AI fill) | Widen the mask: `EXTRA="--method lama --dilate 15"` |
| Mask catches non-logo parts (AI fill) | Crop the screenshot in `watermark/logo.png` tighter |

## Logs

Everything in the terminal is also saved to `output/<name>_log.txt`.

## How it works

**Subtract:** the logo is white at about 20% opacity, so the real picture is still underneath. The script finds every copy of the logo, then subtracts it using the included opacity map.

**AI fill:** the script finds the logo from your screenshot, masks every copy and redraws the masked areas with LaMa AI.

Both methods add the audio from the original video.
