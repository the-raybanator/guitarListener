import threading
import tkinter as tk
from collections import deque

import numpy as np
import sounddevice as sd

import detect_note as tuner

# The 5 Open String Notes, with their associated Frequencies
STRINGS = [("E2", 82.41), ("A2", 110.00), ("D3", 146.83),
           ("G3", 196.00), ("B3", 246.94), ("E4", 329.63)]

MATCH_CENTS = 75          # range within which its considered to be a note (sensitivity)
SMOOTHING = 3             # median over last N pitch readings
LEVEL_FULL_SCALE = 0.10   # RMS that fills the whole bar (lower = more sensitive)
LEVEL_CURVE = 0.7         # <1 makes quiet sounds more visible
ATTACK, RELEASE = 0.55, 0.12
FPS = 30
N_SEG, SEG_W, SEG_H, SEG_GAP, BAR_GAP = 20, 56, 12, 4, 26
BG = "#000000"
# ------------------------------------------

lock = threading.Lock() # ensure that note detection and visual display are simultaneous
latest = {"seq": 0, "result": ("quiet",)}

def post(result):
    with lock:
        latest["seq"] += 1
        latest["result"] = result

def get():
    with lock:
        return latest["seq"], latest["result"]

def closest_string(freq):
    cents = [1200 * np.log2(freq / f) for _, f in STRINGS]
    i = int(np.argmin(np.abs(cents)))
    return i, float(cents[i])

def make_callback(sr):
    history = deque(maxlen=SMOOTHING)

    def callback(indata, frames, time_info, status):
        x = indata[:, 0]
        rms = float(np.sqrt(np.mean(x ** 2)))
        if rms < tuner.RMS_THRESHOLD:
            history.clear()
            post(("quiet",))
            return
        freq, conf = tuner.detect_pitch(x, sr)
        if freq is None:
            post(("unsure",))
            return
        history.append(freq)
        smooth = float(np.median(history))
        level = min(1.0, (rms / LEVEL_FULL_SCALE) ** LEVEL_CURVE)
        idx, cents = closest_string(smooth)
        if abs(cents) <= MATCH_CENTS:
            post(("string", idx, level, cents))
        else:
            note, nc = tuner.freq_to_note(smooth)
            post(("other", note, nc))
    return callback

def open_stream():
    for api_name, exclusive in tuner.PRIORITY:
        device = tuner.find_device(api_name)
        if device is None:
            print(f"- {api_name}: mic not found, skipping")
            continue
        info = sd.query_devices(device)
        sr = int(info["default_samplerate"])
        extra = sd.WasapiSettings(exclusive=True) if exclusive else None
        print(f"Trying [{device}] {info['name']} | {api_name} | {sr} Hz")
        try:
            stream = sd.InputStream(device=device,
                                    channels=info["max_input_channels"],
                                    samplerate=sr, blocksize=tuner.BLOCK_SIZE,
                                    callback=make_callback(sr),
                                    extra_settings=extra)
            stream.start()
            return stream, f"{info['name']} | {api_name} | {sr} Hz"
        except Exception as e:
            print(f"Failed: {e}\nFalling back...")
    return None, "No input device could be opened"

def hex_color(r, g, b):
    return f"#{int(r):02x}{int(g):02x}{int(b):02x}"

def segment_colors():
    lit, dim = [], []
    for i in range(N_SEG):
        t = i / (N_SEG - 1)
        if t < 0.6:
            u = t / 0.6
            r, g, b = 40 + 215 * u, 200 + 20 * u, 0
        else:
            u = (t - 0.6) / 0.4
            r, g, b = 255, 220 - 180 * u, 0
        lit.append(hex_color(r, g, b))
        dim.append(hex_color(r * 0.12, g * 0.12, b * 0.12))
    return lit, dim

class StringBars:
    def __init__(self, root, device_info):
        self.root = root
        self.n = len(STRINGS)
        self.levels = [0.0] * self.n
        self.targets = [0.0] * self.n
        self.lit_counts = [0] * self.n
        self.last_seq = -1
        self.lit_cols, self.dim_cols = segment_colors()

        bars_h = N_SEG * (SEG_H + SEG_GAP) - SEG_GAP
        top = 60
        width = self.n * SEG_W + (self.n + 1) * BAR_GAP
        label_y = top + bars_h + 24
        cents_y = label_y + 28
        self.canvas = tk.Canvas(root, width=width, height=cents_y + 28,
                                bg=BG, highlightthickness=0)
        self.canvas.pack()
        self.canvas.create_text(width / 2, 14, text=device_info,
                                fill="#777777", font=("Segoe UI", 8))
        self.status = self.canvas.create_text(width / 2, 38, text="Listening...",
                                              fill="#dddddd", font=("Segoe UI", 11))
        self.rects, self.cents_items = [], []
        for b, (name, _) in enumerate(STRINGS):
            x0 = BAR_GAP + b * (SEG_W + BAR_GAP)
            col = []
            for i in range(N_SEG):
                y1 = top + bars_h - i * (SEG_H + SEG_GAP)
                col.append(self.canvas.create_rectangle(
                    x0, y1 - SEG_H, x0 + SEG_W, y1, fill=self.dim_cols[i], outline=""))
            self.rects.append(col)
            cx = x0 + SEG_W / 2
            self.canvas.create_text(cx, label_y, text=name, fill="white",
                                    font=("Segoe UI", 14, "bold"))
            self.cents_items.append(self.canvas.create_text(
                cx, cents_y, text="", fill="#888888", font=("Segoe UI", 10)))

    def set_cents(self, idx, cents):
        for i, item in enumerate(self.cents_items):
            if i == idx and cents is not None:
                color = "#33dd55" if abs(cents) <= 5 else "#ffcc33"
                self.canvas.itemconfig(item, text=f"{cents:+.0f}c", fill=color)
            else:
                self.canvas.itemconfig(item, text="")

    def apply(self, result):
        kind = result[0]
        if kind == "string":
            _, idx, level, cents = result
            self.targets = [level if i == idx else 0.0 for i in range(self.n)]
            self.set_cents(idx, cents)
            self.canvas.itemconfig(self.status,
                                   text=f"{STRINGS[idx][0]}   {cents:+.0f} cents")
        elif kind == "other":
            _, note, cents = result
            self.targets = [0.0] * self.n
            self.set_cents(None, None)
            self.canvas.itemconfig(self.status,
                                   text=f"Hearing {note} ({cents:+.0f}c) - not an open string")
        elif kind == "unsure":
            self.targets = [t * 0.6 for t in self.targets]
        else:
            self.targets = [0.0] * self.n
            self.set_cents(None, None)
            self.canvas.itemconfig(self.status, text="Listening...")

    def tick(self):
        seq, result = get()
        if seq != self.last_seq:
            self.last_seq = seq
            self.apply(result)
        for b in range(self.n):
            k = ATTACK if self.targets[b] > self.levels[b] else RELEASE
            self.levels[b] += (self.targets[b] - self.levels[b]) * k
            new = int(round(self.levels[b] * N_SEG))
            old = self.lit_counts[b]
            if new != old:
                for seg in range(min(old, new), max(old, new)):
                    self.canvas.itemconfig(
                        self.rects[b][seg],
                        fill=self.lit_cols[seg] if seg < new else self.dim_cols[seg])
                self.lit_counts[b] = new
        self.root.after(int(1000 / FPS), self.tick)

def main():
    stream, info = open_stream()
    root = tk.Tk()
    root.title("Open String Bars")
    root.configure(bg=BG)
    root.resizable(False, False)
    app = StringBars(root, info)

    def on_close():
        if stream is not None:
            stream.stop()
            stream.close()
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", on_close)
    app.tick()
    root.mainloop()

if __name__ == "__main__":
    main()
