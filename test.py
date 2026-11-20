import numpy as np
import sounddevice as sd

MIC_NAME = "USBAudio1.0"
# Order to try: (host API name, use exclusive mode?)
PRIORITY = [("Windows WASAPI", True),
            ("Windows WDM-KS", False),
            ("MME", False)]

def find_device(api_name):
    hostapis = sd.query_hostapis()
    for idx, dev in enumerate(sd.query_devices()):
        if (MIC_NAME in dev["name"]
                and dev["max_input_channels"] > 0
                and hostapis[dev["hostapi"]]["name"] == api_name):
            return idx
    return None

def callback(indata, frames, time, status):
    if status:
        print("STATUS:", status)
    peak = float(np.max(np.abs(indata)))
    bar = "#" * int(min(peak, 1.0) * 100)
    print(f"peak {peak:.4f} {bar}")

def main():
    for api_name, exclusive in PRIORITY:
        DEVICE = find_device(api_name)
        if DEVICE is None:
            print(f"- {api_name}: mic not found, skipping")
            continue

        info = sd.query_devices(DEVICE)
        sr = int(info["default_samplerate"])
        channels = info["max_input_channels"]            # 1 for this mic
        extra = sd.WasapiSettings(exclusive=True) if exclusive else None

        print(f"\nTrying [{DEVICE}] {info['name']} | {api_name} | "
              f"{channels} ch @ {sr} Hz | exclusive={exclusive}")
        try:
            with sd.InputStream(device=DEVICE, channels=channels,
                                samplerate=sr, blocksize=2048,
                                callback=callback, extra_settings=extra):
                print("Opened. Clap, talk, then pluck. Ctrl+C to stop.\n")
                while True:
                    sd.sleep(1000)
        except KeyboardInterrupt:
            print("\nStopped.")
            return
        except Exception as e:
            print(f"Failed to open: {e}")
            print("Falling back to the next option...")

    print("\nNo option worked. Close apps using the mic and try again.")

main()
