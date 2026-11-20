import numpy as np
import sounddevice as sd
from collections import deque

# ---------------- SETTINGS ----------------
MIC_NAME = "USBAudio1.0"
PRIORITY = [("Windows WASAPI", True),    # (host API, exclusive mode?)
            ("Windows WDM-KS", False),
            ("MME", False)]

BLOCK_SIZE = 4096        # ~85 ms at 48 kHz; use 8192 for steadier low E
RMS_THRESHOLD = 0.003    # your pluck tail was ~0.008 peak; idle was ~0.001 peak
MIN_FREQ = 75            # low E = 82.4 Hz
MAX_FREQ = 1000          # narrow (e.g. 400) if you only play low strings
CONFIDENCE = 0.5         # raise if junk appears, lower if you get "unsure"
PEAK_TOLERANCE = 0.9     # accept first peak >= 90% of the best peak
# ------------------------------------------

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
history = deque(maxlen=5)

def find_device(api_name):
    hostapis = sd.query_hostapis()
    for idx, dev in enumerate(sd.query_devices()):
        if (MIC_NAME in dev["name"]
                and dev["max_input_channels"] > 0
                and hostapis[dev["hostapi"]]["name"] == api_name):
            return idx
    return None

def freq_to_note(freq):
    midi_float = 69 + 12 * np.log2(freq / 440.0)
    midi = int(round(midi_float))
    cents = (midi_float - midi) * 100
    return f"{NOTE_NAMES[midi % 12]}{midi // 12 - 1}", cents

def detect_pitch(x, sr):
    x = x - np.mean(x)
    n = len(x)
    spec = np.fft.rfft(x, 2 * n)
    corr = np.fft.irfft(spec * np.conj(spec))[:n]
    if corr[0] <= 0:
        return None, 0.0
    corr = corr / corr[0]

    min_lag = int(sr / MAX_FREQ)
    max_lag = min(int(sr / MIN_FREQ), n - 2)

    peaks = [l for l in range(min_lag, max_lag)
             if corr[l] > corr[l - 1] and corr[l] >= corr[l + 1]]
    if not peaks:
        return None, 0.0

    best = max(corr[l] for l in peaks)
    if best < CONFIDENCE:
        return None, best

    lag = next(l for l in peaks if corr[l] >= PEAK_TOLERANCE * best)

    a, b, c = corr[lag - 1], corr[lag], corr[lag + 1]
    denom = a - 2 * b + c
    lag_f = lag + 0.5 * (a - c) / denom if denom != 0 else lag
    return sr / lag_f, best

def make_callback(sr):
    def callback(indata, frames, time, status):
        if status:
            print("STATUS:", status)
        x = indata[:, 0]
        rms = float(np.sqrt(np.mean(x ** 2)))

        if rms < RMS_THRESHOLD:
            history.clear()
            # print(f"quiet  (RMS {rms:.4f})")
            return

        freq, conf = detect_pitch(x, sr)
        if freq is None:
            # print(f"unsure (RMS {rms:.4f}, conf {conf:.2f})")
            return

        history.append(freq)
        smooth = float(np.median(history))
        note, cents = freq_to_note(smooth)
        print(f"{note:4s} {smooth:7.2f} Hz  {cents:+5.0f} cents  "
              f"(conf {conf:.2f}, RMS {rms:.3f})")
    return callback

def main():
    for api_name, exclusive in PRIORITY:
        device = find_device(api_name)
        if device is None:
            print(f"- {api_name}: mic not found, skipping")
            continue

        info = sd.query_devices(device)
        sr = int(info["default_samplerate"])
        channels = info["max_input_channels"]
        extra = sd.WasapiSettings(exclusive=True) if exclusive else None

        print(f"\nTrying [{device}] {info['name']} | {api_name} | "
              f"{channels} ch @ {sr} Hz | exclusive={exclusive}")
        try:
            with sd.InputStream(device=device, channels=channels,
                                samplerate=sr, blocksize=BLOCK_SIZE,
                                callback=make_callback(sr),
                                extra_settings=extra):
                print("Opened. Play a note (Ctrl+C to stop).\n")
                while True:
                    sd.sleep(1000)
        except KeyboardInterrupt:
            print("\nStopped.")
            return
        except Exception as e:
            print(f"Failed to open: {e}\nFalling back to the next option...")

    print("\nNo option worked. Close apps using the mic and try again.")

main()