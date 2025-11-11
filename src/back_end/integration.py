"""Bridge between front-end GUI and simulation loop.

Provides a small thread-safe SimulationController used by the GUI to
request plucks and to toggle press state. The simulation loop polls
this controller to detect edges and events.

This module is intentionally lightweight so the front-end can import
it and the main simulation can share the same controller instance.
"""
"""Bridge between front-end GUI and simulation loop.

Provides a small thread-safe SimulationController used by the GUI to
request plucks and to toggle press state. The simulation loop polls
this controller to detect edges and events.

This module is intentionally lightweight so the front-end can import
it and the main simulation can share the same controller instance.
"""
from __future__ import annotations

import threading
from typing import List, Dict, Any


class SimulationController:
    """Thread-safe controller for simple realtime commands.

    Methods
    - trigger(...): called by GUI to request a pluck (excited=True) or pass metadata
    - press(active: bool): called by GUI to indicate press key held/released
    - pop_plucks(): return list of pending pluck requests (clears internal list)
    - get_press_state(): current boolean press state
    """

    def __init__(self, settings: Any | None = None) -> None:
        self._lock = threading.Lock()
        # pending pluck requests; each element is a dict (may include cursor positions)
        self._pluck_requests: List[Dict[str, Any]] = []
        # current press state (True while held)
        self._press_state: bool = False
        # optional callbacks for lifecycle (used by GUI)
        self.on_started = None
        self.on_finished = None

    def trigger(self, **kwargs) -> None:
        """Called by GUI to request actions. If kwargs contains 'excited'=True
        we enqueue a pluck request. Other metadata (positions) are preserved.
        """
        with self._lock:
            if kwargs.get("excited"):
                # store the request (GUI may pass cursor positions)
                self._pluck_requests.append(dict(kwargs))

    def pop_plucks(self) -> List[Dict[str, Any]]:
        with self._lock:
            lst = list(self._pluck_requests)
            self._pluck_requests.clear()
            return lst

    def press(self, active: bool) -> None:
        with self._lock:
            self._press_state = bool(active)

    def get_press_state(self) -> bool:
        with self._lock:
            return bool(self._press_state)


__all__ = ["SimulationController"]
