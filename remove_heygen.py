#!/usr/bin/env python3
"""
remove_heygen.py — Remove the HeyGen tiled watermark from a video you paid for.

Default method (unblend): the logo is white at about 20% opacity, so the real
picture is still underneath. The script subtracts the logo using its measured
opacity map (heygen_alpha.png). Hands and faces behind the logo are kept.
Fallback (--method lama): erase the logo area and fill it with LaMa AI. This
invents the pixels, so it can damage hands that pass behind the logo.
The watermark must stay in the same positions the whole video.

Usage:
  python remove_heygen.py "input/my video.mp4"              # full video
  python remove_heygen.py "input/my video.mp4" --seconds 5  # test on first 5s
  python remove_heygen.py "input/my video.mp4" --check      # mask + check image only

Requirements: pip install opencv-python numpy torch imageio-ffmpeg
Only --method lama needs torch and a tight crop of one logo in watermark/logo.png.
"""
import argparse, glob, os, shutil, subprocess, sys, time

try:
    import cv2
    import numpy as np
except ImportError as e:
    sys.exit(f"Cannot load OpenCV/numpy: {e}\nPython: {sys.executable}\n"
             "Fix: pip install opencv-python numpy")

torch = None  # loaded only for --method lama

HERE = os.path.dirname(os.path.abspath(__file__))
LOGF = None


def log(msg):
    line = time.strftime("[%H:%M:%S] ") + msg
    print(line, flush=True)
    if LOGF:
        LOGF.write(line + "\n"); LOGF.flush()


def ffmpeg_exe():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        sys.exit("ffmpeg not found. Run: pip install imageio-ffmpeg")


def ffprobe_exe():
    for name in ("ffprobe",):
        exe = shutil.which(name)
        if exe:
            return exe
    ff = ffmpeg_exe()
    probe = ff.replace("ffmpeg", "ffprobe")
    if os.path.isfile(probe):
        return probe
    return ff  # fallback, some commands still work


def try_repair(path):
    """Auto-repair a corrupted video (moov atom missing, truncated download, etc.)."""
    ff = ffmpeg_exe()
    probe = ffprobe_exe()
    r = subprocess.run([probe, "-v", "error", "-show_entries", "format=duration",
                        "-of", "csv", path], capture_output=True, text=True)
    if r.returncode == 0 and "moov" not in (r.stderr or ""):
        return path  # file is fine

    log("⚠ Video file is damaged. Repairing automatically...")
    outdir = os.path.join(HERE, "output")
    os.makedirs(outdir, exist_ok=True)
    fixed = os.path.join(outdir, os.path.splitext(os.path.basename(path))[0] + "_repaired.mp4")

    # Method 1: re-mux (fast, keeps quality)
    res = subprocess.run([ff, "-v", "error", "-i", path, "-c", "copy",
                          "-movflags", "+faststart", "-y", fixed],
                         capture_output=True, text=True)
    if res.returncode == 0 and os.path.isfile(fixed) and os.path.getsize(fixed) > 1000:
        cap = cv2.VideoCapture(fixed)
        ok = cap.isOpened()
        if ok:
            ok2, _ = cap.read()
            cap.release()
            if ok2:
                log(f"  Repaired (re-mux) -> {os.path.basename(fixed)}")
                return fixed

    # Method 2: re-encode (slower, handles more damage)
    log("  Re-mux didn't work, re-encoding (slower)...")
    res = subprocess.run([ff, "-v", "error", "-err_detect", "ignore_err",
                          "-i", path, "-c:v", "libx264", "-crf", "16",
                          "-c:a", "aac", "-b:a", "192k",
                          "-movflags", "+faststart", "-y", fixed],
                         capture_output=True, text=True)
    if res.returncode == 0 and os.path.isfile(fixed) and os.path.getsize(fixed) > 1000:
        cap = cv2.VideoCapture(fixed)
        ok = cap.isOpened()
        if ok:
            ok2, _ = cap.read()
            cap.release()
            if ok2:
                log(f"  Repaired (re-encode) -> {os.path.basename(fixed)}")
                return fixed

    sys.exit("Could not repair the video. Try re-downloading it from HeyGen.")


def video_info(path):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        path = try_repair(path)
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            sys.exit(f"Cannot open: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    ok, f = cap.read()
    cap.release()
    if not ok:
        path = try_repair(path)
        cap = cv2.VideoCapture(path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        ok, f = cap.read()
        cap.release()
        if not ok:
            sys.exit("Cannot read the first frame.")
    if not 1 <= fps <= 120:
        fps = 30.0
    return f.shape[1], f.shape[0], round(fps, 3), n, path


def read_frames(path, w, h, fps, every=1, seconds=None):
    vf = f"fps={fps}"
    if every > 1:
        vf += f",select='not(mod(n\\,{every}))'"
    cmd = [ffmpeg_exe(), "-v", "error", "-i", path]
    if seconds:
        cmd += ["-t", str(seconds)]
    cmd += ["-vf", vf]
    if every > 1:
        cmd += ["-fps_mode", "passthrough"]
    cmd += ["-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    size = w * h * 3
    while True:
        buf = p.stdout.read(size)
        if len(buf) < size:
            break
        yield np.frombuffer(buf, np.uint8).reshape(h, w, 3)
    p.stdout.close(); p.wait()


# ---- Find the logo from screenshots ----

def find_logo_positions(frame, screenshots, w, h):
    """Find every copy of the logo in the frame using edge template matching."""
    fe = cv2.Canny(frame, 30, 100).astype(np.float32)
    all_boxes = []

    for spath in screenshots:
        shot = cv2.imread(spath)
        if shot is None:
            log(f"  ! cannot read {spath}")
            continue
        se = cv2.Canny(shot, 30, 100).astype(np.float32)

        # Find best scale (screenshots may be retina 2x)
        best_s, best_score = 1.0, -1
        for s in np.geomspace(0.15, 2.0, 50):
            t = cv2.resize(se, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            if t.shape[0] >= h or t.shape[1] >= w or min(t.shape) < 8:
                continue
            r = cv2.matchTemplate(fe, t, cv2.TM_CCOEFF_NORMED)
            mx = r.max()
            if mx > best_score:
                best_score, best_s = mx, s

        if best_score < 0.08:
            log(f"  ! {os.path.basename(spath)}: not found (score {best_score:.2f})")
            continue

        t = cv2.resize(se, None, fx=best_s, fy=best_s, interpolation=cv2.INTER_AREA)
        r = cv2.matchTemplate(fe, t, cv2.TM_CCOEFF_NORMED)
        th, tw = t.shape
        thr = max(0.06, best_score * 0.45)
        boxes = []
        while True:
            _, mx, _, (px, py) = cv2.minMaxLoc(r)
            if mx < thr:
                break
            boxes.append((px, py, tw, th, mx))
            r[max(0, py - th // 2):py + th // 2 + 1, max(0, px - tw // 2):px + tw // 2 + 1] = -1

        log(f"  {os.path.basename(spath)}: scale {best_s:.3f}, best {best_score:.2f}, "
            f"{len(boxes)} copies (thr {thr:.2f})")
        all_boxes.extend([(b[0], b[1], tw, th) for b in boxes])

    return all_boxes


def build_mask_from_screenshot(frame, screenshots, w, h, dilate_px):
    """Build the mask from the screenshot's alpha shape placed at each found position."""
    # Extract alpha shape from the first usable screenshot
    alpha_tpl = None
    best_scale = None

    for spath in screenshots:
        shot = cv2.imread(spath, cv2.IMREAD_GRAYSCALE)
        if shot is None:
            continue
        sg = shot.astype(np.float32)
        border = np.concatenate([sg[:5].flatten(), sg[-5:].flatten(),
                                 sg[:, :5].flatten(), sg[:, -5:].flatten()])
        bg = np.median(border)
        diff = max(abs(sg.max() - bg), abs(sg.min() - bg), 1)
        # Logo could be lighter or darker than background
        if sg.max() - bg > bg - sg.min():
            alpha = np.clip((sg - bg) / diff, 0, 1)
        else:
            alpha = np.clip((bg - sg) / diff, 0, 1)

        # Find scale by edge matching
        se = cv2.Canny(shot, 30, 100).astype(np.float32)
        fe = cv2.Canny(frame, 30, 100).astype(np.float32)
        bs, bsc = 1.0, -1
        for s in np.geomspace(0.15, 2.0, 50):
            t = cv2.resize(se, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            if t.shape[0] >= h or t.shape[1] >= w or min(t.shape) < 8:
                continue
            r = cv2.matchTemplate(fe, t, cv2.TM_CCOEFF_NORMED)
            if r.max() > bsc:
                bsc, bs = r.max(), s
        if bsc >= 0.08:
            alpha_tpl = cv2.resize(alpha, None, fx=bs, fy=bs, interpolation=cv2.INTER_AREA)
            best_scale = bs
            break

    if alpha_tpl is None:
        sys.exit("Could not extract logo shape from screenshots. "
                 "Make sure watermark/ has a tight crop of one logo copy.")

    # Binary mask from the alpha (generous threshold + dilation)
    mask_tpl = (alpha_tpl > 0.03).astype(np.uint8) * 255
    mask_tpl = cv2.dilate(mask_tpl, np.ones((dilate_px, dilate_px), np.uint8))

    boxes = find_logo_positions(frame, screenshots, w, h)
    if not boxes:
        sys.exit("No logo copies found in the video. Check your screenshot in watermark/.")

    mask = np.zeros((h, w), np.uint8)
    lh, lw = mask_tpl.shape
    for bx, by, bw, bh in boxes:
        y1, x1 = min(h, by + lh), min(w, bx + lw)
        mask[by:y1, bx:x1] = np.maximum(mask[by:y1, bx:x1], mask_tpl[:y1 - by, :x1 - bx])

    return mask, boxes


# ---- Unblend: subtract the semi-transparent logo ----

def snap(values, tol=4):
    """Copies sit on a regular grid: give nearly equal coordinates one shared value."""
    out = {}
    for v in values:
        near = [u for u in values if abs(u - v) <= tol]
        out[v] = max(sorted(set(near)), key=near.count)
    return out


def build_alpha_map(path, w, h, fps, n):
    """Find every logo copy and return the full-frame opacity map and the boxes."""
    tpl = cv2.imread(os.path.join(HERE, "heygen_alpha.png"), cv2.IMREAD_UNCHANGED)
    if tpl is None:
        sys.exit("heygen_alpha.png is missing or damaged. See README.md, or use --method lama.")
    tpl = tpl.astype(np.float32) / 65535
    ys, xs = np.where(tpl > 0)
    tpl = tpl[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    tpl = cv2.copyMakeBorder(tpl, 4, 4, 4, 4, cv2.BORDER_CONSTANT)

    # The median over time keeps the static logo and blurs everything that moves.
    frames = list(read_frames(path, w, h, fps, max(1, n // 40)))
    med = np.median(np.stack(frames[:60]), axis=0).astype(np.uint8)
    fe = cv2.Canny(med, 30, 100).astype(np.float32)

    def match(s):
        t = cv2.resize(tpl, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
        if t.shape[0] >= h or t.shape[1] >= w or min(t.shape) < 16:
            return -1, None, None
        te = cv2.Canny(np.clip(t * 255 / 0.2, 0, 255).astype(np.uint8), 60, 180).astype(np.float32)
        r = cv2.matchTemplate(cv2.GaussianBlur(fe, (3, 3), 0), cv2.GaussianBlur(te, (3, 3), 0),
                              cv2.TM_CCOEFF_NORMED)
        return float(r.max()), r, t

    # 1.0 is the 720x1280 size the map was measured at.
    best_s = max([1.0] + list(np.geomspace(0.4, 3.2, 80)), key=lambda s: match(s)[0])
    if match(1.0)[0] >= match(best_s)[0] * 0.95:
        best_s = 1.0
    score, r, t = match(best_s)
    if score < 0.35:
        sys.exit(f"HeyGen logo not found (score {score:.2f}). Try --method lama.")
    th, tw = t.shape
    found = []
    while True:
        _, mx, _, (px, py) = cv2.minMaxLoc(r)
        if mx < max(0.15, score * 0.3):
            break
        found.append((px, py))
        r[max(0, py - th // 2):py + th // 2 + 1, max(0, px - tw // 2):px + tw // 2 + 1] = -1
    sx, sy = snap([p[0] for p in found]), snap([p[1] for p in found])
    boxes = sorted({(sx[x], sy[y], tw, th) for x, y in found}, key=lambda b: (b[1], b[0]))
    log(f"  logo scale {best_s:.3f}, score {score:.2f}, positions {[b[:2] for b in boxes]}")

    alpha = np.zeros((h, w), np.float32)
    for x, y, _, _ in boxes:
        alpha[y:y + th, x:x + tw] = np.maximum(alpha[y:y + th, x:x + tw], t)
    return alpha, boxes


def unblend(frame, alpha):
    """frame = (1 - alpha) * picture + alpha * white  ->  solve for picture."""
    a = alpha[..., None]
    out = (frame.astype(np.float32) - 255 * a) / (1 - a)
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


# ---- LaMa model ----

class Lama:
    URL = "https://github.com/enesmsahin/simple-lama-inpainting/releases/download/v0.1.0/big-lama.pt"

    def __init__(self):
        global torch
        try:
            import torch
        except ImportError:
            sys.exit("PyTorch not found. Run: pip install torch")
        path = os.path.join(HERE, "models", "big-lama.pt")
        if not os.path.isfile(path):
            os.makedirs(os.path.dirname(path), exist_ok=True)
            log("Downloading LaMa model (~200 MB, first time only)...")
            import urllib.request
            def hook(b, bs, total):
                if total > 0 and b % 200 == 0:
                    log(f"  {min(100, b * bs * 100 // total)}%")
            urllib.request.urlretrieve(self.URL, path + ".part", hook)
            os.replace(path + ".part", path)
        self.model = torch.jit.load(path, map_location="cpu").eval()
        self.dev = "cpu"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            try:
                self.model.to("mps")
                self._run(np.zeros((64, 64, 3), np.uint8), np.full((64, 64), 255, np.uint8), "mps")
                self.dev = "mps"
            except Exception:
                self.model.to("cpu")
        log(f"LaMa ready on {self.dev.upper()}.")

    def _run(self, bgr, m, dev):
        ih, iw = m.shape
        ph, pw = (8 - ih % 8) % 8, (8 - iw % 8) % 8
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
        rgb = np.pad(rgb, ((0, ph), (0, pw), (0, 0)), mode="symmetric")
        mf = np.pad((m > 0).astype(np.float32), ((0, ph), (0, pw)), mode="symmetric")
        with torch.inference_mode():
            x = torch.from_numpy(rgb.transpose(2, 0, 1)).unsqueeze(0).to(self.dev)
            y = torch.from_numpy(mf).unsqueeze(0).unsqueeze(0).to(self.dev)
            out = self.model(x, y)[0].permute(1, 2, 0).float().cpu().numpy()
        return cv2.cvtColor(np.clip(out * 255, 0, 255).astype(np.uint8)[:ih, :iw], cv2.COLOR_RGB2BGR)

    def __call__(self, bgr, m):
        return self._run(bgr, m, self.dev)


# ---- Process ----

def build_row_groups(boxes, h, w, pad=50):
    """Group logo positions into horizontal strips for LaMa (runs on crops)."""
    if not boxes:
        return []
    ys = sorted(set(by for _, by, _, _ in boxes))
    groups, cur = [], [ys[0]]
    max_bh = max(bh for _, _, _, bh in boxes)
    for y in ys[1:]:
        if y - cur[-1] < max_bh + pad * 2:
            cur.append(y)
        else:
            groups.append(cur); cur = [y]
    groups.append(cur)
    out = []
    for g in groups:
        y0 = max(0, min(g) - pad)
        y1 = min(h, max(g) + max_bh + pad)
        out.append((0, y0, w, y1))
    return out


def clean_frame(frame, mask, lama, groups, feather):
    cleaned = frame.copy()
    for x0, y0, x1, y1 in groups:
        crop = cleaned[y0:y1, x0:x1].copy()
        m = mask[y0:y1, x0:x1]
        if not m.any():
            continue
        result = lama(crop, m)
        mf = cv2.GaussianBlur(m.astype(np.float32) / 255, (0, 0), feather)[..., None]
        mf = np.maximum(mf, (m > 0).astype(np.float32)[..., None])
        cleaned[y0:y1, x0:x1] = (result * mf + crop * (1 - mf)).astype(np.uint8)
    return cleaned


def main():
    global LOGF
    ap = argparse.ArgumentParser(description="Remove the HeyGen tiled watermark from your paid video.")
    ap.add_argument("input", help="video file, e.g. input/video.mp4")
    ap.add_argument("-o", "--output", help="default: output/<name>_clean.mp4")
    ap.add_argument("--method", choices=["unblend", "lama"], default="unblend",
                    help="unblend = subtract the logo, keeps hands (default); lama = AI fill")
    ap.add_argument("--check", action="store_true", help="mask + check image only (fast)")
    ap.add_argument("--seconds", type=float, help="process only the first N seconds")
    ap.add_argument("--watermark-dir", default=os.path.join(HERE, "watermark"),
                    help="folder with screenshot(s) of one logo copy")
    ap.add_argument("--dilate", type=int, default=11, help="mask dilation (px)")
    ap.add_argument("--feather", type=float, default=3.0, help="soft-edge blend radius")
    ap.add_argument("--crf", type=int, default=16, help="video quality (lower=better, bigger)")
    ap.add_argument("--log-every", type=int, default=30)
    a = ap.parse_args()

    if not os.path.isfile(a.input):
        sys.exit(f"File not found: {a.input}")

    name = os.path.splitext(os.path.basename(a.input))[0]
    outdir = os.path.join(HERE, "output")
    os.makedirs(outdir, exist_ok=True)
    out = a.output or os.path.join(outdir, f"{name}_clean{'_test' if a.seconds else ''}.mp4")
    # Source videos are read-only: never let ffmpeg -y write over them.
    in_real, out_real = os.path.realpath(a.input), os.path.realpath(out)
    input_dir = os.path.realpath(os.path.join(HERE, "input"))
    if out_real == in_real or os.path.dirname(out_real) == input_dir:
        sys.exit(f"Refusing to write to the source video or input/: {out}")
    LOGF = open(os.path.join(outdir, f"{name}_log.txt"), "a")
    t_start = time.time()

    w, h, fps, n, src = video_info(a.input)
    log("=" * 60)
    log(f"Input  {src}  {w}x{h}  {fps} fps  ~{n} frames")

    # Read one frame to find positions
    cap = cv2.VideoCapture(src)
    cap.set(cv2.CAP_PROP_POS_MSEC, 1000)
    ok, frame0 = cap.read()
    cap.release()
    if not ok:
        sys.exit("Cannot read a frame.")

    if a.method == "unblend":
        alpha, boxes = build_alpha_map(src, w, h, fps, n)
        mask = (alpha > 0).astype(np.uint8) * 255
    else:
        shots = sorted(sum([glob.glob(os.path.join(a.watermark_dir, e))
                            for e in ("*.png", "*.jpg", "*.jpeg", "*.PNG", "*.JPG", "*.JPEG")], []))
        # logo.png is the tight crop; other images in the folder are only used without it.
        shots = [p for p in shots if os.path.basename(p).lower() == "logo.png"] or shots
        if not shots:
            sys.exit(f"No screenshot in {a.watermark_dir}/. Put a tight crop of one HeyGen logo there.")
        log(f"Screenshots: {len(shots)} in {a.watermark_dir}/")
        mask, boxes = build_mask_from_screenshot(frame0, shots, w, h, a.dilate)
    cover = (mask > 0).mean() * 100
    log(f"Mask: {len(boxes)} logo copies, covers {cover:.1f}% of frame")

    mask_path = os.path.join(outdir, f"{name}_mask.png")
    cv2.imwrite(mask_path, mask)
    log(f"Saved mask -> {mask_path}")

    if a.method == "unblend":
        def clean(f):
            return unblend(f, alpha)
    else:
        groups = build_row_groups(boxes, h, w)
        log(f"Processing in {len(groups)} row strips")
        lama = Lama()

        def clean(f):
            return clean_frame(f, mask, lama, groups, a.feather)

    # Check image
    cleaned0 = clean(frame0)
    vis = frame0.copy()
    vis[mask > 0] = (0.5 * vis[mask > 0] + [0, 0, 127]).astype(np.uint8)
    row = np.hstack([frame0, vis, cleaned0])
    sc = min(1.0, 2400 / row.shape[1])
    row = cv2.resize(row, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
    for i, t in enumerate(["original", "mask", "cleaned"]):
        x = i * row.shape[1] // 3 + 10
        cv2.putText(row, t, (x, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
        cv2.putText(row, t, (x, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    check_path = os.path.join(outdir, f"{name}_check.jpg")
    cv2.imwrite(check_path, row, [cv2.IMWRITE_JPEG_QUALITY, 92])
    log(f"Saved check -> {check_path}")

    if a.check:
        log("Check only. Look at the check image, then run again without --check.")
        return

    total = int(min(n, a.seconds * fps) if a.seconds else n)
    tmp = out + ".video.mp4"
    ff = ffmpeg_exe()
    wr = subprocess.Popen(
        [ff, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
         "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-c:v", "libx264",
         "-preset", "medium", "-crf", str(a.crf), "-pix_fmt", "yuv420p",
         # No B-frames: they add a start offset that some players ignore,
         # which makes the voice run ahead of the mouth.
         "-bf", "0", tmp],
        stdin=subprocess.PIPE)

    log(f"Cleaning {total} frames -> {out}")
    t0 = time.time()
    i = -1
    for i, f in enumerate(read_frames(src, w, h, fps, 1, a.seconds)):
        cleaned = clean(f)
        wr.stdin.write(np.ascontiguousarray(cleaned).tobytes())
        if i % a.log_every == 0:
            el = time.time() - t0
            sp = (i + 1) / el if el > 0 else 0
            eta = (total - i - 1) / sp if sp else 0
            log(f"  frame {i + 1:6d}/{total}  {100 * (i + 1) / max(total, 1):5.1f}%  "
                f"{sp:5.1f} fps  ETA {eta / 60:5.1f} min")

    wr.stdin.close(); wr.wait()
    if i < 0:
        sys.exit("No frames decoded.")

    log("Adding audio...")
    mux = [ff, "-v", "error", "-y", "-i", tmp]
    if a.seconds:
        mux += ["-t", str(a.seconds)]
    mux += ["-i", src, "-map", "0:v:0", "-map", "1:a:0?", "-c:v", "copy",
            "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", out]
    subprocess.run(mux, check=True)
    os.remove(tmp)
    log(f"DONE  {i + 1} frames in {(time.time() - t_start) / 60:.1f} min -> {out}")


if __name__ == "__main__":
    main()
