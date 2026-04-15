import time
import serial
import numpy as np
import matplotlib.pyplot as plt

PORT = "COM3"
BAUD = 115200

ser = serial.Serial(PORT, BAUD, timeout=2)
time.sleep(1.5)
ser.reset_input_buffer()

def read_exactly(n: int, timeout_s: float = 3.0) -> bytes:
    buf = bytearray()
    deadline = time.time() + timeout_s
    while len(buf) < n and time.time() < deadline:
        chunk = ser.read(n - len(buf))
        if chunk:
            buf.extend(chunk)
    return bytes(buf)

def read_next_frame():
    """
    Reads the next FRAME_RAW / FRAME_PROC frame (header + payload).
    Always consumes payload bytes to keep stream aligned.
    Returns (tag, img) or (None, None) if not found yet.
    """
    while True:
        line = ser.readline().decode("ascii", errors="ignore").strip()
        if not line:
            return None, None

        if not (line.startswith("FRAME_RAW") or line.startswith("FRAME_PROC")):
            # normal logs
            print(line)
            continue

        parts = line.split()
        if len(parts) != 3:
            print("Bad header:", line)
            continue

        tag, w_str, h_str = parts
        try:
            w, h = int(w_str), int(h_str)
        except ValueError:
            print("Bad dims:", line)
            continue

        nbytes = w * h
        buf = read_exactly(nbytes)
        if len(buf) != nbytes:
            print(f"Incomplete {tag}: got {len(buf)} of {nbytes}. Resync…")
            ser.reset_input_buffer()
            return None, None

        img = np.frombuffer(buf, dtype=np.uint8).reshape((h, w))
        return tag, img

# ---- plotting (single persistent figure) ----
plt.ion()
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7, 3))

im1 = ax1.imshow(np.zeros((144, 176), dtype=np.uint8), cmap="gray", vmin=0, vmax=255)
im2 = ax2.imshow(np.zeros((28, 28), dtype=np.uint8), cmap="gray", vmin=0, vmax=255)

ax1.axis("off"); ax2.axis("off")
ax1.set_title("Raw"); ax2.set_title("Processed")
fig.tight_layout()
plt.show(block=False)

print("Waiting for RAW->PROC pairs…")

pending_raw = None

while True:
    tag, img = read_next_frame()
    if tag is None:
        # give GUI time to update
        plt.pause(0.01)
        continue

    if tag == "FRAME_RAW":
        pending_raw = img

    elif tag == "FRAME_PROC":
        proc = img

        # Only display when we have a RAW to pair with this PROC
        if pending_raw is not None:
            raw = pending_raw
            pending_raw = None

            im1.set_data(raw)
            ax1.set_title(f"Raw {raw.shape[1]}×{raw.shape[0]}")

            im2.set_data(proc)
            ax2.set_title(f"Processed {proc.shape[1]}×{proc.shape[0]}")

            fig.canvas.draw_idle()
            fig.canvas.flush_events()
            plt.pause(0.001)  # important for many backends
        else:
            # If PROC arrives without RAW, ignore or show proc alone:
            # im2.set_data(proc); fig.canvas.draw_idle(); plt.pause(0.001)
            pass
