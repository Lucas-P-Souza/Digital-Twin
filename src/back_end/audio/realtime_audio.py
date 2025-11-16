"""Realtime audio playback using sounddevice and a shared RingBuffer.

This module provides RealtimeAudio which opens a sounddevice.OutputStream and
reads blocks from a RingBuffer in the audio callback.
"""
from __future__ import annotations
import numpy as np
from typing import Optional
import threading
import time

try:
    import sounddevice as sd
except Exception as e:
    sd = None  # will raise if user attempts to start stream

from .ring_buffer import RingBuffer


DEFAULT_SAMPLE_RATE = 44100
DEFAULT_BLOCK_SIZE = 256


class RealtimeAudio:
    def __init__(self, ring: RingBuffer, samplerate: int = DEFAULT_SAMPLE_RATE,
                 blocksize: int = DEFAULT_BLOCK_SIZE, channels: int = 1, device: Optional[int] = None):
        self.ring = ring
        self.samplerate = int(samplerate)
        self.blocksize = int(blocksize)
        self.channels = int(channels)
        self.device = device
        self.stream: Optional[sd.OutputStream] = None
        # Pre-allocated temporary mono buffer used inside callback to avoid allocations
        self._tmp = np.zeros(self.blocksize, dtype=np.float32)
        self._lock = threading.Lock()

    def _callback(self, outdata: np.ndarray, frames: int, time_info, status):
        # Minimal work: read exactly `frames` samples into self._tmp (zero-pad on underrun)
        if frames != self._tmp.shape[0]:
            # resize temp if driver requests non-default frames
            self._tmp = np.zeros(frames, dtype=np.float32)

        # Read from ring buffer into tmp (fills and zero-pads)
        read_n = self.ring.read_into(self._tmp)

        # minimal debug: print first few callbacks
        try:
            cnt = getattr(self, '_cb_count', 0) + 1
            self._cb_count = cnt
            if cnt <= 3:
                print(f"RealtimeAudio._callback: frames={frames} read_n={read_n} status={status}")
        except Exception:
            pass

        # Copy into outdata, expanding to channels if needed
        if outdata.ndim == 1 or outdata.shape[1] == 1:
            # mono
            outdata[:, 0] = self._tmp
            # duplicate to extra channels if any
            if outdata.shape[1] > 1:
                for ch in range(1, outdata.shape[1]):
                    outdata[:, ch] = self._tmp
        else:
            # stereo/multi-channel: duplicate mono into all
            for ch in range(outdata.shape[1]):
                outdata[:, ch] = self._tmp

    def start(self):
        if sd is None:
            raise RuntimeError("sounddevice is not available; install it with 'pip install sounddevice'.")

        if self.stream is not None:
            return
        self.stream = sd.OutputStream(
            samplerate=self.samplerate,
            blocksize=self.blocksize,
            dtype='float32',
            channels=self.channels,
            callback=self._callback,
            latency='low',
            device=self.device,
        )
        self.stream.start()
        # debug info: print device and active state
        try:
            dev_idx = self.stream.device
            dev_info = sd.query_devices(dev_idx)
            print(f"RealtimeAudio: stream started on device {dev_idx} -> {dev_info.get('name')} channels={dev_info.get('max_output_channels')}")
        except Exception:
            try:
                print(f"RealtimeAudio: stream started (device={self.device})")
            except Exception:
                pass
        try:
            print(f"RealtimeAudio: stream active={getattr(self.stream, 'active', None)}")
        except Exception:
            pass

    def stop(self):
        if self.stream is not None:
            try:
                self.stream.stop()
                self.stream.close()
            finally:
                self.stream = None


def demo_sine_playback(duration=5.0, freq=440.0, amplitude=0.05):
    """Quick demo that writes a sine into the ring buffer and plays it.

    This is suitable as a simple smoke test. It writes in BLOCK-sized chunks
    to emulate the simulation pushing blocks of velocities.
    """
    ring = RingBuffer(capacity=8192)
    audio = RealtimeAudio(ring, samplerate=DEFAULT_SAMPLE_RATE, blocksize=DEFAULT_BLOCK_SIZE, channels=1)
    from .producer import AudioProducer
    prod = AudioProducer(ring, listen_node=0, k_scale=1.0)

    audio.start()
    try:
        total = int(duration * DEFAULT_SAMPLE_RATE)
        written = 0
        t0 = time.perf_counter()
        while written < total:
            n = min(DEFAULT_BLOCK_SIZE, total - written)
            t = (np.arange(n) + written) / DEFAULT_SAMPLE_RATE
            block = (amplitude * np.sin(2 * np.pi * freq * t)).astype(np.float32)
            # producer expects 1D or 2D; give 1D
            prod.push_velocities(block)
            written += n
            # sleep to emulate real-time producer; in real sim you would not sleep
            time.sleep(n / DEFAULT_SAMPLE_RATE)
    finally:
        audio.stop()


if __name__ == "__main__":
    print("Starting realtime audio demo (sine) for 5s...")
    demo_sine_playback(5.0)
