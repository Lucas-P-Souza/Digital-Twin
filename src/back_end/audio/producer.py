"""AudioProducer: convert FEM velocities to audio samples and push to ring buffer.
"""
from __future__ import annotations
import numpy as np
from .ring_buffer import RingBuffer


class AudioProducer:
    """Producer that receives velocities from the FEM integrator and writes
    scaled audio samples into a RingBuffer.

    Usage:
      producer = AudioProducer(ring, listen_node=cfg.OUTPUT_NODE, k_scale=cfg.AC_K)
      # when you get a V_loc_chunk from integrator with shape (n_nodes, n_steps):
      producer.push_velocities(V_loc_chunk)
    """

    def __init__(self, ring: RingBuffer, listen_node: int = 0, k_scale: float = 1.0):
        self.ring = ring
        self.listen_node = int(listen_node)
        self.k = float(k_scale)

    def push_velocities(self, V_loc_chunk: np.ndarray) -> int:
        """Accept either:
          - 2D array (n_nodes, n_steps) -> extracts row listen_node
          - 1D array (n_steps,) -> uses directly

        Scales by k and writes float32 into ring buffer.
        Returns number of samples written.
        """
        if V_loc_chunk.ndim == 2:
            samples = V_loc_chunk[self.listen_node, :]
        elif V_loc_chunk.ndim == 1:
            samples = V_loc_chunk
        else:
            raise ValueError("V_loc_chunk must be 1D or 2D numpy array")

        # scale and convert
        samples_f32 = (self.k * samples).astype(np.float32, copy=False)
        # debug: log write sizes for tracing (lightweight)
        try:
            n = samples_f32.size
            if n > 0:
                print(f"AudioProducer: pushing {n} samples to ring (node={self.listen_node}, k={self.k})")
        except Exception:
            pass
        return self.ring.write(samples_f32)
