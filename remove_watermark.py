#!/usr/bin/env python3
"""
remove_watermark.py - remove YOUR OWN static watermark (one or many copies) from a video.

The watermark must stay in the same place(s) for the whole video. It can be
repeated many times over the frame.

How it works
  1. Find the watermark: the scene changes, the watermark does not. The edges
     that stay still across the video = the watermark. A screenshot of the logo
     in watermark/ makes this more precise.
  2. Remove it:
     - see-through logo -> "unblend": works out the logo's opacity and subtracts
       it, so the real picture underneath comes back sharp.
     - solid logo       -> "fill": paints the area from its surroundings
       (opencv, or LaMa AI with --engine lama).
     --mode auto (default) picks the right one.
  3. Writes the clean video with the original audio.

Quick start (see README.md)
  python remove_watermark.py input/video.mp4 --check        # mask + preview only (fast)
  python remove_watermark.py input/video.mp4 --seconds 5    # test on the first 5 s
  python remove_watermark.py input/video.mp4                # full video

Use only on videos you own or have the rights to edit.
"""
import argparse, glob, os, shutil, subprocess, sys, time

try:
    import cv2
    import numpy as np
except ImportError as e:
    sys.exit(f"Cannot load OpenCV/numpy: {e}\nPython used: {sys.executable}\n"
             "Fix: activate the venv (source .venv/bin/activate) and run: pip install -r requirements.txt")

HERE = os.path.dirname(os.path.abspath(__file__))
LOGF = None


# ------------------------------------------------------------------ basics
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
        sys.exit("ffmpeg not found. Run:  pip install -r requirements.txt")


def video_info(path):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        sys.exit(f"Cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        sys.exit("Cannot read the first frame.")
    if not 1 <= fps <= 120:
        fps = 30.0
    h, w = frame.shape[:2]
    return w, h, round(fps, 3), n


def read_frames(path, w, h, fps, every=1, seconds=None):
    """Constant-frame-rate decode (keeps audio in sync). every=k -> every k-th frame."""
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


def open_writer(path, w, h, fps, crf):
    cmd = [ffmpeg_exe(), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
           "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-c:v", "libx264",
           "-preset", "medium", "-crf", str(crf), "-pix_fmt", "yuv420p", path]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


def add_audio(video_tmp, src, out, seconds):
    cmd = [ffmpeg_exe(), "-v", "error", "-y", "-i", video_tmp]
    if seconds:
        cmd += ["-t", str(seconds)]
    cmd += ["-i", src, "-map", "0:v:0", "-map", "1:a:0?", "-c:v", "copy",
            "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", out]
    subprocess.run(cmd, check=True)


def grad(gray):
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(gx, gy)


# ------------------------------------------------------------------ 1. find the watermark
def sample_frames(a, w, h, fps, n):
    total = n or int(fps * 60)
    if a.seconds:
        total = min(total, int(a.seconds * fps))
    every = max(1, total // a.samples)
    log(f"Reading ~{min(a.samples, total)} sample frames (every {every}th frame)...")
    S = [f.copy() for f in read_frames(a.input, w, h, fps, every, a.seconds)][: a.samples]
    if len(S) < 8:
        sys.exit("Video too short to analyse (need at least 8 sample frames).")
    log(f"Got {len(S)} sample frames.")
    return S


def find_template_boxes(gmed, tpl_path, w, h):
    tpl = cv2.imread(tpl_path, cv2.IMREAD_GRAYSCALE)
    if tpl is None:
        log(f"  ! cannot read {tpl_path}, skipped"); return []
    tg = grad(tpl.astype(np.float32))
    G = gmed / (gmed.max() + 1e-6)
    best = (-1, 1.0)
    for s in np.geomspace(0.25, 2.5, 40):           # screenshots can be 2x (retina)
        t = cv2.resize(tg, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        if t.shape[0] < 8 or t.shape[1] < 8 or t.shape[0] >= h or t.shape[1] >= w:
            continue
        r = cv2.matchTemplate(G, t / (t.max() + 1e-6), cv2.TM_CCOEFF_NORMED)
        mx = r.max()
        if mx > best[0]:
            best = (mx, s)
    score, s = best
    if score < 0.25:
        log(f"  ! screenshot {os.path.basename(tpl_path)} not found in the video (score {score:.2f})")
        return []
    t = cv2.resize(tg, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    r = cv2.matchTemplate(G, t / (t.max() + 1e-6), cv2.TM_CCOEFF_NORMED)
    th, tw = t.shape
    boxes, thr = [], max(0.25, score * 0.6)
    while True:                                       # all copies, non-max suppression
        _, mx, _, (x, y) = cv2.minMaxLoc(r)
        if mx < thr:
            break
        boxes.append((x, y, tw, th, mx))
        r[max(0, y - th // 2):y + th // 2 + 1, max(0, x - tw // 2):x + tw // 2 + 1] = -1
    log(f"  screenshot {os.path.basename(tpl_path)}: scale {s:.2f}, best match {score:.2f}, "
        f"{len(boxes)} copies found")
    return boxes


def stamp_copies(gmed, keep, a):
    """Repeated watermark: use the most complete copy as a stamp, find every other
    copy (even weak ones over bright areas) and give them the same mask shape."""
    h, w = keep.shape
    g = max(15, w // 40)
    groups = cv2.dilate(keep, cv2.getStructuringElement(cv2.MORPH_RECT, (g, g)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(groups, 8)
    if n < 2:
        return keep
    best, best_area = 0, -1
    for i in range(1, n):
        area = int((keep[lab == i] > 0).sum())
        if area > best_area:
            best, best_area = i, area
    x, y, bw, bh = st[best, :4]
    if bw > w * 0.6 or bh > h * 0.6:
        return keep                                   # one huge block: not a repeated logo
    G = gmed / (gmed.max() + 1e-6)
    tpl, tmask = G[y:y + bh, x:x + bw], (keep[y:y + bh, x:x + bw] > 0) & (lab[y:y + bh, x:x + bw] == best)
    r = cv2.matchTemplate(G, tpl, cv2.TM_CCOEFF_NORMED)
    out, found = keep.copy(), 0
    while True:
        _, mx, _, (px, py) = cv2.minMaxLoc(r)
        if mx < a.copy_match:
            break
        out[py:py + bh, px:px + bw][tmask] = 255
        found += 1
        r[max(0, py - bh // 2):py + bh // 2 + 1, max(0, px - bw // 2):px + bw // 2 + 1] = -1
    log(f"Repeated logo: {found} cop{'y' if found == 1 else 'ies'} found with the same shape "
        f"(stamp {bw}x{bh} px).")
    return out


def build_mask(a, S, w, h):
    log("Finding the watermark (edges that never move)...")
    G = np.stack([grad(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32)) for f in S])
    gmed = np.median(G, axis=0)
    del G

    thr = float(gmed.mean() + a.sensitivity * gmed.std())
    edges = (gmed > thr).astype(np.uint8) * 255

    shots = sorted(sum([glob.glob(os.path.join(a.watermark_dir, e))
                        for e in ("*.png", "*.jpg", "*.jpeg", "*.PNG", "*.JPG", "*.JPEG")], []))
    if shots:
        log(f"Using {len(shots)} screenshot(s) from {a.watermark_dir}/")
        region = np.zeros((h, w), np.uint8)
        for sp in shots:
            for x, y, tw, th, _ in find_template_boxes(gmed, sp, w, h):
                p = 6
                region[max(0, y - p):y + th + p, max(0, x - p):x + tw + p] = 255
        if region.any():
            edges = cv2.bitwise_and(edges, region)
        else:
            log("  ! no screenshot matched - using automatic detection only")

    k = max(3, a.grow | 1)
    m = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)       # drop tiny specks
    keep = np.zeros_like(m)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] >= a.min_area:
            keep[lab == i] = 255
    if not shots and keep.any():
        keep = stamp_copies(gmed, keep, a)
    m = cv2.dilate(keep, np.ones((3, 3), np.uint8), iterations=2)
    cover = (m > 0).mean() * 100
    log(f"Mask covers {cover:.1f}% of the frame ({n - 1} raw pieces, kept "
        f"{cv2.connectedComponents(keep)[0] - 1}).")
    if cover > 30:
        log("  ! Mask is very big. If the camera does not move, the background also looks "
            "'static'. Add a watermark screenshot to watermark/, or raise --sensitivity.")
    if cover == 0:
        sys.exit("No watermark found. Lower --sensitivity (e.g. 2) or add a screenshot to watermark/.")
    return m


# ------------------------------------------------------------------ 2a. estimate opacity
def pick_color(a, S, mask):
    if a.color not in ("auto",):
        if a.color == "white": return np.array([255, 255, 255], np.float32)
        if a.color == "black": return np.array([0, 0, 0], np.float32)
        b, g, r = [float(v) for v in a.color.split(",")][::-1]
        return np.array([b, g, r], np.float32)
    md = cv2.dilate(mask, np.ones((5, 5), np.uint8))
    diffs = []
    for f in S[:: max(1, len(S) // 12)]:
        bh = cv2.inpaint(f, md, 7, cv2.INPAINT_TELEA).astype(np.float32)
        diffs.append(float((f.astype(np.float32) - bh)[mask > 0].mean()))
    d = float(np.median(diffs))
    log(f"Watermark makes the picture {'brighter -> white logo' if d > 0 else 'darker -> dark logo'} "
        f"(avg change {d:+.1f}).")
    return np.full(3, 255.0 if d > 0 else 0.0, np.float32)


def estimate_alpha(S, mask, c):
    """Model: frame = (1-a)*scene + a*logo_colour. Two estimates, averaged:
    (1) per-pixel fit over all sample frames, (2) average frame (smooth when the
    camera moves)."""
    log("Measuring the watermark's opacity over the sample frames...")
    md = cv2.dilate(mask, np.ones((5, 5), np.uint8))
    idx = mask > 0
    num = np.zeros(mask.shape, np.float64)
    den = np.zeros(mask.shape, np.float64)
    M = np.zeros(S[0].shape, np.float64)
    for i, f in enumerate(S):
        I = f.astype(np.float32)
        bh = cv2.inpaint(f, md, 7, cv2.INPAINT_TELEA).astype(np.float32)
        num += ((I - c) * (bh - c)).sum(2)
        den += ((bh - c) ** 2).sum(2)
        M += I
        if i % 10 == 0:
            log(f"  opacity sample {i + 1}/{len(S)}")
    a1 = 1 - num / np.maximum(den, 1.0)
    M = (M / len(S)).astype(np.float32)
    Mb = cv2.inpaint(np.clip(M, 0, 255).astype(np.uint8), md, 7, cv2.INPAINT_TELEA).astype(np.float32)
    d = c[None, None, :] - Mb
    with np.errstate(all="ignore"):
        a2 = np.nanmean(np.where(np.abs(d) > 20, (M - Mb) / np.where(d == 0, 1, d), np.nan), axis=2)
    a2 = np.where(np.isnan(a2), a1, a2)
    alpha = np.clip(0.5 * a1 + 0.5 * a2, 0, 0.99).astype(np.float32)
    alpha[~idx] = 0
    return alpha


# ------------------------------------------------------------------ 2b. remove
class Lama:
    """LaMa AI fill (Apache-2.0 model). Downloads big-lama.pt (~200 MB) once into models/."""
    URL = "https://github.com/enesmsahin/simple-lama-inpainting/releases/download/v0.1.0/big-lama.pt"

    def __init__(self):
        try:
            import torch
        except ImportError:
            sys.exit("PyTorch not installed. Run:  pip install torch   (or use --engine opencv)")
        self.torch = torch
        path = os.path.join(HERE, "models", "big-lama.pt")
        if not os.path.isfile(path):
            os.makedirs(os.path.dirname(path), exist_ok=True)
            log("Downloading LaMa model (~200 MB, only the first time)...")
            import urllib.request
            def hook(b, bs, total):
                if total > 0 and b % 200 == 0:
                    log(f"  {min(100, b * bs * 100 // total)}%")
            urllib.request.urlretrieve(self.URL, path + ".part", hook)
            os.replace(path + ".part", path)
        self.model = torch.jit.load(path, map_location="cpu").eval()
        self.dev = "cpu"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            try:                                          # Apple Silicon GPU
                self.model.to("mps")
                self._run(np.zeros((64, 64, 3), np.uint8), np.full((64, 64), 255, np.uint8), "mps")
                self.dev = "mps"
            except Exception:
                self.model.to("cpu")
        log(f"LaMa ready on {self.dev.upper()}.")

    def _run(self, bgr, mask, dev):
        t = self.torch
        h, w = mask.shape
        ph, pw = (8 - h % 8) % 8, (8 - w % 8) % 8
        img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
        img = np.pad(img, ((0, ph), (0, pw), (0, 0)), mode="symmetric")
        m = np.pad((mask > 0).astype(np.float32), ((0, ph), (0, pw)), mode="symmetric")
        with t.inference_mode():
            x = t.from_numpy(img.transpose(2, 0, 1)).unsqueeze(0).to(dev)
            y = t.from_numpy(m).unsqueeze(0).unsqueeze(0).to(dev)
            out = self.model(x, y)[0].permute(1, 2, 0).float().cpu().numpy()
        out = np.clip(out * 255, 0, 255).astype(np.uint8)[:h, :w]
        return cv2.cvtColor(out, cv2.COLOR_RGB2BGR)

    def __call__(self, bgr, mask):
        return self._run(bgr, mask, self.dev)


class Remover:
    def __init__(self, a, mask, alpha, c, mode):
        self.a, self.mask, self.alpha, self.c, self.mode = a, mask, alpha, c, mode
        self.lama = None
        if a.engine == "lama":
            log("Loading LaMa AI fill...")
            self.lama = Lama()
        if mode == "unblend":
            self.hard = (alpha > a.max_alpha).astype(np.uint8) * 255
            self.hard = cv2.dilate(self.hard, np.ones((3, 3), np.uint8)) if self.hard.any() else self.hard
            self.fill_mask = self.hard
        else:
            self.fill_mask = mask
        self.boxes = self._boxes(self.fill_mask)
        # soft edge for the fill patches
        fm = self.fill_mask.astype(np.float32) / 255
        self.soft = np.maximum(fm, cv2.GaussianBlur(fm, (0, 0), 2.0))[..., None] if fm.any() else None

    def _boxes(self, m):
        """Crops around groups of nearby logo pieces (LaMa runs on crops = much faster)."""
        if not m.any():
            return []
        H, W = m.shape
        g = max(15, W // 30)
        grp = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_RECT, (g, g)))
        n, _, st, _ = cv2.connectedComponentsWithStats(grp, 8)
        out = []
        for i in range(1, n):
            x, y, bw, bh = st[i, :4]
            p = max(32, int(max(bw, bh) * 0.25))
            out.append((max(0, x - p), max(0, y - p), min(W, x + bw + p), min(H, y + bh + p)))
        return out

    def _fill(self, frame):
        if self.lama is None:
            return cv2.inpaint(frame, self.fill_mask, self.a.radius, cv2.INPAINT_TELEA)
        out = frame.copy()
        for x0, y0, x1, y1 in self.boxes:
            crop, m = out[y0:y1, x0:x1].copy(), self.fill_mask[y0:y1, x0:x1]
            r = self.lama(crop, m)
            out[y0:y1, x0:x1] = np.where(m[..., None] > 0, r, crop)
        return out

    def __call__(self, frame):
        out = frame
        if self.mode == "unblend":
            I = frame.astype(np.float32)
            al = self.alpha[..., None]
            B = (I - al * self.c[None, None, :]) / np.maximum(1 - al, 0.05)
            out = np.clip(B, 0, 255).astype(np.uint8)
        if self.soft is not None:
            filled = self._fill(out).astype(np.float32)
            out = (filled * self.soft + out.astype(np.float32) * (1 - self.soft)).astype(np.uint8)
        return out


# ------------------------------------------------------------------ check image
def save_check(path, frame, mask, alpha, cleaned):
    ov = frame.copy()
    ov[mask > 0] = (0.5 * ov[mask > 0] + [0, 0, 127]).astype(np.uint8)
    am = cv2.applyColorMap((np.clip(alpha / 0.99, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    row = np.hstack([frame, ov, am, cleaned])
    sc = min(1.0, 2400 / row.shape[1])
    row = cv2.resize(row, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
    lab = ["original", "mask (red)", "opacity", "cleaned"]
    cw = row.shape[1] // 4
    for i, t in enumerate(lab):
        cv2.putText(row, t, (i * cw + 12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 5)
        cv2.putText(row, t, (i * cw + 12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    cv2.imwrite(path, row, [cv2.IMWRITE_JPEG_QUALITY, 90])


# ------------------------------------------------------------------ main
def main():
    global LOGF
    ap = argparse.ArgumentParser(description="Remove your own static watermark (one or many copies) from a video.")
    ap.add_argument("input", help="video file, e.g. input/video.mp4")
    ap.add_argument("-o", "--output", help="default: output/<name>_clean.mp4")
    ap.add_argument("--check", action="store_true", help="only build the mask + check image (fast)")
    ap.add_argument("--seconds", type=float, help="process only the first N seconds (test run)")
    ap.add_argument("--mode", choices=["auto", "unblend", "fill"], default="auto",
                    help="unblend = see-through logo, fill = solid logo")
    ap.add_argument("--engine", choices=["opencv", "lama"], default="opencv",
                    help="fill engine; lama = AI fill, cleaner but slower")
    ap.add_argument("--mask", help="use your own mask PNG (white = watermark)")
    ap.add_argument("--watermark-dir", default=os.path.join(HERE, "watermark"),
                    help="folder with screenshot(s) of the logo")
    ap.add_argument("--color", default="auto", help="logo colour: auto | white | black | R,G,B")
    ap.add_argument("--samples", type=int, default=60, help="frames used to find the watermark")
    ap.add_argument("--sensitivity", type=float, default=3.0, help="lower finds more (2), higher finds less (4)")
    ap.add_argument("--grow", type=int, default=9, help="joins letter edges into solid shapes")
    ap.add_argument("--min-area", type=int, default=40, help="ignore specks smaller than this")
    ap.add_argument("--copy-match", type=float, default=0.45,
                    help="how alike another copy must be to the clearest one (0-1)")
    ap.add_argument("--max-alpha", type=float, default=0.85, help="above this opacity -> fill instead of unblend")
    ap.add_argument("--radius", type=int, default=5, help="opencv fill radius")
    ap.add_argument("--crf", type=int, default=16, help="quality, lower = better and bigger")
    ap.add_argument("--log-every", type=int, default=30, help="log a line every N frames")
    a = ap.parse_args()

    if not os.path.isfile(a.input):
        sys.exit(f"File not found: {a.input}")
    name = os.path.splitext(os.path.basename(a.input))[0]
    outdir = os.path.join(HERE, "output")
    os.makedirs(outdir, exist_ok=True)
    out = a.output or os.path.join(outdir, f"{name}_clean{'_test' if a.seconds else ''}.mp4")
    LOGF = open(os.path.join(outdir, f"{name}_log.txt"), "a")
    t_start = time.time()

    w, h, fps, n = video_info(a.input)
    log("=" * 70)
    log(f"Input   {a.input}")
    log(f"Video   {w}x{h}  {fps} fps  ~{n} frames  ({n / fps:.1f} s)")

    S = sample_frames(a, w, h, fps, n)

    if a.mask:
        mask = cv2.imread(a.mask, cv2.IMREAD_GRAYSCALE)
        if mask is None or mask.shape != (h, w):
            sys.exit(f"Mask must be a {w}x{h} image.")
        mask = (mask > 127).astype(np.uint8) * 255
        log(f"Using your mask {a.mask}")
    else:
        mask = build_mask(a, S, w, h)
    mask_path = os.path.join(outdir, f"{name}_mask.png")
    cv2.imwrite(mask_path, mask)
    log(f"Saved mask  -> {mask_path}  (you can edit it and pass --mask)")

    c = pick_color(a, S, mask)
    alpha = estimate_alpha(S, mask, c)
    inside = alpha[mask > 0]
    inside = inside[inside > 0.05] if (inside > 0.05).any() else inside
    opaque = float((inside > a.max_alpha).mean()) if inside.size else 0
    log(f"Opacity: median {np.median(inside):.2f}, {opaque * 100:.0f}% of the logo is near-solid")
    mode = a.mode
    if mode == "auto":
        mode = "fill" if opaque > 0.5 else "unblend"
    log(f"Mode    {mode}" + (f"  (engine {a.engine})" if mode == "fill" or opaque > 0 else ""))
    if mode == "fill":
        alpha = np.where(mask > 0, 1.0, 0.0).astype(np.float32)

    rm = Remover(a, mask, alpha, c, mode)
    mid = S[len(S) // 2]
    check_path = os.path.join(outdir, f"{name}_check.jpg")
    save_check(check_path, mid, mask, alpha, rm(mid))
    log(f"Saved check -> {check_path}  (original | mask | opacity | cleaned)")
    del S

    if a.check:
        log("Check only. Look at the check image, then run again without --check.")
        return

    total = int(min(n, a.seconds * fps) if a.seconds else n)
    tmp = out + ".video.mp4"
    wr = open_writer(tmp, w, h, fps, a.crf)
    log(f"Cleaning {total} frames -> {out}")
    t0 = time.time()
    i = -1
    for i, f in enumerate(read_frames(a.input, w, h, fps, 1, a.seconds)):
        wr.stdin.write(np.ascontiguousarray(rm(f)).tobytes())
        if i % a.log_every == 0:
            el = time.time() - t0
            sp = (i + 1) / el if el > 0 else 0
            eta = (total - i - 1) / sp if sp else 0
            log(f"  frame {i + 1:6d}/{total}  {100 * (i + 1) / max(total, 1):5.1f}%  "
                f"{sp:5.1f} fps  ETA {eta / 60:5.1f} min")
    wr.stdin.close(); wr.wait()
    if i < 0:
        sys.exit("No frames were decoded.")
    log("Adding the original audio...")
    add_audio(tmp, a.input, out, a.seconds)
    os.remove(tmp)
    log(f"DONE  {i + 1} frames in {(time.time() - t_start) / 60:.1f} min -> {out}")


if __name__ == "__main__":
    main()
