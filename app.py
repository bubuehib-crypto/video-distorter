import math, os, random, shutil, subprocess, sys, tempfile, traceback

# Windowed exes have no console; libraries that print progress would crash.
if sys.stdout is None:
    sys.stdout = open(os.devnull, "w")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w")

import cv2
import numpy as np
from PIL import Image
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (QApplication, QFileDialog, QHBoxLayout, QLabel, QProgressBar,
                               QPushButton, QSlider, QSpinBox, QVBoxLayout, QWidget)

MODEL = "stabilityai/sd-turbo"   # small, fast, runs on ~4 GB GPUs
PROMPT = "a detailed still life painting"
_pipe = None


def get_pipe(say):
    global _pipe
    if _pipe is None:
        import torch
        from diffusers import AutoPipelineForImage2Image
        say("Loading model (first run downloads about 2 GB)...")
        cuda = torch.cuda.is_available()
        kw = dict(torch_dtype=torch.float16, variant="fp16") if cuda else {}
        p = AutoPipelineForImage2Image.from_pretrained(MODEL, **kw)
        p = p.to("cuda" if cuda else "cpu")
        p.set_progress_bar_config(disable=True)
        p.enable_attention_slicing()
        _pipe = p
    return _pipe


def mux(silent, src, out, dur):
    """Re-encode to H.264 and copy the original audio back in (if it has any)."""
    try:
        import imageio_ffmpeg
        ff = imageio_ffmpeg.get_ffmpeg_exe()
        cmd = [ff, "-y", "-i", silent, "-i", src, "-map", "0:v:0", "-map", "1:a:0?",
               "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-c:a", "aac",
               "-t", f"{dur:.3f}", out]
        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        r = subprocess.run(cmd, capture_output=True, stdin=subprocess.DEVNULL, creationflags=flags)
        if r.returncode == 0 and os.path.exists(out):
            return
    except Exception:
        pass
    shutil.copy(silent, out)   # fallback: silent video


class Worker(QThread):
    status = Signal(str)
    progress = Signal(int, int)
    frame = Signal(object)
    done = Signal(str)
    failed = Signal(str)

    def __init__(self, src, weirdness, seconds):
        super().__init__()
        self.src, self.weirdness, self.seconds = src, weirdness, seconds
        self.cancel = False

    def run(self):
        try:
            path = self.distort()
            if path:
                self.done.emit(path)
            else:
                self.failed.emit("Cancelled")
        except Exception:
            self.failed.emit(traceback.format_exc())

    def distort(self):
        import torch
        pipe = get_pipe(self.status.emit)
        cap = cv2.VideoCapture(self.src)
        if not cap.isOpened():
            raise RuntimeError("Could not open the video")
        fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        limit = int(fps * self.seconds)
        n = min(total, limit) if total else limit
        ok, f = cap.read()
        if not ok:
            raise RuntimeError("Could not read the video")
        h0, w0 = f.shape[:2]
        k = 512 / max(w0, h0)
        W, H = max(64, int(w0 * k) // 8 * 8), max(64, int(h0 * k) // 8 * 8)

        s = max(0.02, min(1.0, self.weirdness / 100))
        steps = min(20, math.ceil(1 / s))
        s = min(1.0, max(s, 1 / steps + 1e-3))     # SD-Turbo needs strength * steps >= 1
        seed = random.randint(0, 2**31 - 1)        # same seed every frame = steadier look

        tmp = tempfile.mkdtemp()
        silent = os.path.join(tmp, "silent.mp4")
        writer = cv2.VideoWriter(silent, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
        i = 0
        while ok and i < n:
            if self.cancel:
                break
            rgb = cv2.cvtColor(cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            gen = torch.Generator(device=pipe.device.type).manual_seed(seed)
            out = pipe(prompt=PROMPT, image=Image.fromarray(rgb), strength=s,
                       num_inference_steps=steps, guidance_scale=0.0, generator=gen).images[0]
            out = out.convert("RGB")
            if out.size != (W, H):
                out = out.resize((W, H))
            writer.write(cv2.cvtColor(np.array(out), cv2.COLOR_RGB2BGR))
            i += 1
            self.progress.emit(i, n)
            self.frame.emit(out)
            self.status.emit(f"Distorting frame {i} of {n}...")
            ok, f = cap.read()
        writer.release()
        cap.release()
        if self.cancel or i == 0:
            return None
        self.status.emit("Adding audio and finishing...")
        final = os.path.join(tmp, "distorted.mp4")
        mux(silent, self.src, final, i / fps)
        return final


class Panel(QLabel):
    def __init__(self, placeholder):
        super().__init__(placeholder)
        self.pix = None
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(280, 280)
        self.setStyleSheet("background:#2b2d31;border:6px solid #f2f2f2;color:#9aa0a6;")

    def set_image(self, img):
        rgb = img.convert("RGB")
        q = QImage(rgb.tobytes(), rgb.width, rgb.height, rgb.width * 3, QImage.Format_RGB888).copy()
        self.pix = QPixmap.fromImage(q)
        self._fit()

    def _fit(self):
        if self.pix:
            self.setPixmap(self.pix.scaled(max(1, self.width() - 16), max(1, self.height() - 16),
                                           Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._fit()


class Main(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Video Distorter")
        self.resize(1100, 680)
        self.src = None
        self.result = None
        self.worker = None
        self.setStyleSheet("""
            QWidget{background:#1e1f22;color:#e6e6e6;font-size:13px}
            QPushButton{background:#3a3c41;border:0;padding:8px 16px;border-radius:4px}
            QPushButton:disabled{color:#777}
            QPushButton#gen{background:#f5c518;color:#111;font-weight:bold}
            QSlider::groove:horizontal{height:4px;background:#444}
            QSlider::handle:horizontal{background:#f2f2f2;width:14px;margin:-6px 0;border-radius:7px}
            QSlider::sub-page:horizontal{background:#f5c518}
            QProgressBar{background:#2b2d31;border:0;height:8px;border-radius:4px;text-align:center;color:transparent}
            QProgressBar::chunk{background:#f5c518;border-radius:4px}
            QSpinBox{background:#2b2d31;border:1px solid #444;padding:4px}
        """)
        self.orig = Panel("Open a video to begin")
        self.recon = Panel("Your distorted video will appear here")
        self.open_btn = QPushButton("Open video...")
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(1, 100)
        self.slider.setValue(30)
        self.pct = QLabel("30%")
        self.secs = QSpinBox()
        self.secs.setRange(1, 60)
        self.secs.setValue(5)
        self.secs.setSuffix(" s")
        self.gen = QPushButton("Generate")
        self.gen.setObjectName("gen")
        self.save = QPushButton("Save result")
        self.play = QPushButton("Play")
        self.save.setEnabled(False)
        self.play.setEnabled(False)
        self.bar = QProgressBar()
        self.status = QLabel("Open a video, set the weirdness and press Generate.")

        top = QHBoxLayout()
        top.addStretch()
        top.addWidget(self.open_btn)
        panels = QHBoxLayout()
        for title, p in (("Original", self.orig), ("Distorted", self.recon)):
            col = QVBoxLayout()
            col.addWidget(p, 1)
            lab = QLabel(title)
            lab.setAlignment(Qt.AlignCenter)
            col.addWidget(lab)
            panels.addLayout(col, 1)
        ctl = QHBoxLayout()
        ctl.addWidget(QLabel("Weirdness"))
        ctl.addWidget(self.slider, 1)
        ctl.addWidget(self.pct)
        ctl.addWidget(QLabel("Length"))
        ctl.addWidget(self.secs)
        ctl.addWidget(self.gen)
        ctl.addWidget(self.save)
        ctl.addWidget(self.play)
        root = QVBoxLayout(self)
        root.addLayout(top)
        root.addLayout(panels, 1)
        root.addWidget(self.bar)
        root.addLayout(ctl)
        root.addWidget(self.status)

        self.open_btn.clicked.connect(self.open_video)
        self.slider.valueChanged.connect(lambda v: self.pct.setText(f"{v}%"))
        self.gen.clicked.connect(self.generate)
        self.save.clicked.connect(self.save_result)
        self.play.clicked.connect(self.play_result)

    def open_video(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open video", "", "Videos (*.mp4 *.mov *.avi *.mkv *.webm)")
        if not path:
            return
        cap = cv2.VideoCapture(path)
        ok, f = cap.read()
        fps = cap.get(cv2.CAP_PROP_FPS) or 24
        frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        cap.release()
        if not ok:
            self.status.setText("Could not read that video.")
            return
        self.src = path
        self.orig.set_image(Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)))
        if frames:
            self.secs.setValue(max(1, min(int(frames / fps) or 1, 5)))
        self.status.setText("Video loaded. Set the weirdness and length, then press Generate.")

    def generate(self):
        if self.worker is not None and self.worker.isRunning():
            self.worker.cancel = True
            self.status.setText("Cancelling...")
            return
        if self.src is None:
            self.status.setText("Open a video first.")
            return
        self.save.setEnabled(False)
        self.play.setEnabled(False)
        self.open_btn.setEnabled(False)
        self.slider.setEnabled(False)
        self.secs.setEnabled(False)
        self.gen.setText("Cancel")
        self.bar.setValue(0)
        self.worker = Worker(self.src, self.slider.value(), self.secs.value())
        self.worker.status.connect(self.status.setText)
        self.worker.progress.connect(lambda i, n: (self.bar.setMaximum(max(n, 1)), self.bar.setValue(i)))
        self.worker.frame.connect(self.recon.set_image)
        self.worker.done.connect(self.on_done)
        self.worker.failed.connect(self.on_fail)
        self.worker.start()

    def _unlock(self):
        self.open_btn.setEnabled(True)
        self.slider.setEnabled(True)
        self.secs.setEnabled(True)
        self.gen.setText("Generate")

    def on_done(self, path):
        self.result = path
        self._unlock()
        self.save.setEnabled(True)
        self.play.setEnabled(True)
        self.status.setText("Done. Play it, save it, or Generate again for a new take.")

    def on_fail(self, tb):
        self._unlock()
        if tb.strip() == "Cancelled":
            self.status.setText("Cancelled.")
        else:
            self.status.setText("Error: " + tb.strip().splitlines()[-1])

    def save_result(self):
        if not self.result:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save result", "video_distorted.mp4", "MP4 video (*.mp4)")
        if path:
            shutil.copy(self.result, path)
            self.status.setText(f"Saved to {path}")

    def play_result(self):
        if self.result:
            try:
                os.startfile(self.result)
            except Exception as e:
                self.status.setText(f"Could not open the video: {e}")


if __name__ == "__main__":
    app = QApplication(sys.argv)
    w = Main()
    w.show()
    sys.exit(app.exec())
