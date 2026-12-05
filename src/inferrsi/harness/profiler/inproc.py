"""In-process capture over a worker-supplied profiler and activity set."""

from .decoders import decode_bytes


class InprocCapture:
    def __init__(self, profiler, activities):
        self.session = profiler.profile(activities=activities)

    def start(self):
        self.trace = self.session.__enter__()

    def stop(self):
        self.session.__exit__(None, None, None)
        return self.trace

    def export(self, path, decoder_version):
        self.trace.export_chrome_trace(str(path))
        from ..records.optimization_log import read_regular
        from ..records.profile_evidence import raw_limit

        return decode_bytes(read_regular(path, raw_limit(decoder_version)), decoder_version)
