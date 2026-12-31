"""Resource lifetime for one fast viewer connection."""

from __future__ import annotations

import os
from queue import Queue
import threading
from typing import Callable

from sensing_runtime_protocol import ViewerPorts, make_control_dealer


class ViewerSession:
    """Own the queues, connection generations, sockets and workers of one viewer."""

    def __init__(self, endpoint: str, identity_prefix: str, queue_size: int):
        self.endpoint = endpoint
        self.identity_prefix = identity_prefix
        self.ports: ViewerPorts | None = None
        self.control_socket = None
        self.control_socket_lock = threading.Lock()
        self.control_tx_queue = Queue(maxsize=256)
        self.connection_generation = 0
        self.backend_session_generation = 0
        self.aggregate_frame_queue = Queue(maxsize=queue_size)
        self.startup_sync_queue = Queue(maxsize=8)
        self.startup_sync_lock = threading.Lock()
        self.startup_sync_queued_generation = None
        self.radio_params_queue = Queue(maxsize=8)
        self.backend_grid = (0, 0)
        self.md_fft_size = 256
        self.running = False
        self._workers: list[threading.Thread] = []

    def start(self, control: Callable, *workers: Callable) -> None:
        """Open the DEALER before starting its sole I/O worker."""
        if self.control_socket is not None:
            raise RuntimeError("Viewer session already started")
        self.control_socket = make_control_dealer(
            self.endpoint, identity=f"{self.identity_prefix}-{os.getpid()}"
        )
        self.running = True
        try:
            for worker in (control, *workers):
                self.launch(worker)
        except BaseException:
            self.close()
            raise

    def launch(self, target: Callable, *args) -> None:
        """Track a worker launched by the main thread, including startup command replay."""
        if self.running:
            self._workers = [worker for worker in self._workers if worker.is_alive()]
            worker = threading.Thread(target=target, args=args, daemon=True)
            worker.start()
            self._workers.append(worker)

    def close(self) -> None:
        """Join all workers before releasing the control socket. Safe after partial startup."""
        self.running = False
        for worker in self._workers:
            worker.join()
        self._workers.clear()
        if self.control_socket is not None:
            self.control_socket.close(0)
