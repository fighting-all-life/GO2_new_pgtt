"""Optional local DDS timing trace. All t_*_ns except source stamps are monotonic."""
import json
from queue import Full, Queue
from threading import Thread
import time


class Recorder:
    def __init__(self, path):
        self.file = open(path, 'x', encoding='utf-8')
        self.queue = Queue(4096)
        self.dropped = 0
        self.closed = False
        self.thread = Thread(target=self._write, daemon=True)
        self.thread.start()

    def emit(self, kind, **fields):
        if self.closed:
            return
        try:
            self.queue.put_nowait(dict(event=kind, **fields))
        except Full:
            self.dropped += 1

    def _write(self):
        with self.file as stream:
            while (event := self.queue.get()) is not None:
                stream.write(json.dumps(event) + '\n')
            stream.write(json.dumps(dict(event='end', dropped=self.dropped)) + '\n')

    def close(self):
        self.closed = True
        while self.thread.is_alive():
            try:
                self.queue.put(None, timeout=.1)
                break
            except Full:
                continue
        self.thread.join()


class TimedPublisher:
    def __init__(self, publisher, recorder):
        self.publisher = publisher
        self.recorder = recorder

    def Write(self, msg):
        start = time.monotonic_ns()
        result = self.publisher.Write(msg)
        self.recorder.emit('send', t_cmd_send_ns=start, t_write_return_ns=time.monotonic_ns(),
                           q_des=[float(m.q) for m in msg.motor_cmd[:12]])
        return result
