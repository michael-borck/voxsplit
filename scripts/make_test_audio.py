"""Generate a small synthetic test WAV (distinct tones per channel)."""

import math
import struct
import sys
import wave

RATE = 44100
SECONDS = 5

def main(path: str) -> None:
    n = RATE * SECONDS
    frames = bytearray()
    for i in range(n):
        t = i / RATE
        left = int(12000 * math.sin(2 * math.pi * 440 * t))
        right = int(12000 * math.sin(2 * math.pi * 220 * t))
        frames += struct.pack("<hh", left, right)
    with wave.open(path, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(bytes(frames))
    print(f"wrote {path}")

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "test_tone.wav")
