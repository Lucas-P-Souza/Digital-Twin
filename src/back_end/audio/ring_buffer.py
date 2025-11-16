"""Lock-protected ring buffer for float32 audio samples.

Designed for a single-producer, single-consumer pattern inside one process.
"""
from __future__ import annotations
import threading
import numpy as np
from typing import Tuple


class RingBuffer:
    """A simple circular buffer for float32 audio samples.

    - capacity: number of samples
    - single-producer/single-consumer but protected by a Lock for safety
    """

    def __init__(self, capacity: int = 8192):
        self.capacity = int(capacity)
        if self.capacity < 4:
            raise ValueError("capacity must be >= 4")
        self.buf = np.zeros(self.capacity, dtype=np.float32)
        self.write_pos = 0
        self.read_pos = 0
        self.lock = threading.Lock()
        # statistics
        self.underrun_count = 0
        self.overrun_count = 0

    def _distance(self, a: int, b: int) -> int:
        """Modulo distance b - a in [0, capacity)."""
        return (b - a) % self.capacity

    def available_to_read(self) -> int:
        with self.lock:
            return self._distance(self.read_pos, self.write_pos)

    def available_to_write(self) -> int:
        with self.lock:
            # leave one sample empty to distinguish full/empty
            return self.capacity - self.available_to_read() - 1

    def write(self, samples: np.ndarray) -> int:
        """Write as many samples as provided. If buffer lacks space, oldest data is dropped.

        Returns number of samples written (== samples.size)
        """
        if samples.ndim != 1:
            samples = samples.ravel()
        if samples.dtype != np.float32:
            samples = samples.astype(np.float32, copy=False)

        n = samples.shape[0]
        with self.lock:
            free = self.capacity - self.available_to_read() - 1
            if n > free:
                # Drop oldest to make room
                drop = n - free
                self.read_pos = (self.read_pos + drop) % self.capacity
                self.overrun_count += 1

            wp = self.write_pos
            first = min(self.capacity - wp, n)
            if first > 0:
                self.buf[wp:wp+first] = samples[:first]
            second = n - first
            if second > 0:
                self.buf[0:second] = samples[first:]
            self.write_pos = (wp + n) % self.capacity
        return n

    def read_into(self, out: np.ndarray) -> int:
        """Fill out (1D float32) with up to len(out) samples.

        If not enough available, fills remainder with zeros.
        Returns number of valid samples read (rest are zero-padded).
        """
        if out.ndim != 1:
            raise ValueError("out must be 1D numpy array")
        if out.dtype != np.float32:
            raise ValueError("out must be float32 numpy array")

        n = out.shape[0]
        with self.lock:
            avail = self.available_to_read()
            read_n = min(avail, n)
            rp = self.read_pos
            first = min(self.capacity - rp, read_n)
            if first > 0:
                out[:first] = self.buf[rp:rp+first]
            second = read_n - first
            if second > 0:
                out[first:first+second] = self.buf[0:second]
            if read_n < n:
                out[read_n:] = 0.0
                self.underrun_count += 1
            self.read_pos = (rp + read_n) % self.capacity
        return read_n
