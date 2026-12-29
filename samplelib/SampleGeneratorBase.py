from pathlib import Path

'''
You can implement your own SampleGenerator
'''
class SampleGeneratorBase(object):


    def __init__ (self, debug=False, batch_size=1):
        self.debug = debug
        self.batch_size = 1 if self.debug else batch_size
        self.last_generation = None
        self.active = True

    def set_active(self, is_active):
        self.active = is_active

    def close(self):
        # Deterministic shutdown of everything this sample generator
        # owns. Order matters, and it is the reverse of a naive
        # reading: the owned worker processes are closed and reaped
        # FIRST. A worker's batch function asks the index host for
        # indexes and blocks until the answer arrives
        # (IndexHost.Cli.multi_get spins on its own queue), so a host
        # that has already stopped leaves that request unanswered
        # forever: the worker never returns to its sc_queue poll,
        # never sees the shutdown sentinel, and the host waits out the
        # bounded join and calls terminate() for every worker. With
        # the host still alive the in-flight request is answered, the
        # worker drains, sees the sentinel and exits by itself.
        # Only then are the index hosts released: their helper threads
        # and queue feeders must not outlive the processes that read
        # from them (a feeder writing to a reader that is gone can
        # wedge interpreter shutdown). IndexHost.stop() is idempotent
        # and bounded.
        # A failing worker close must not skip the remaining workers,
        # must not skip the hosts, and must not be replaced by a later
        # cleanup error. Every owned generator is attempted even if an
        # earlier one raises: skipping the rest would leave live worker
        # processes and running index hosts behind, which is exactly
        # what this lifecycle exists to prevent. The FIRST exception is
        # kept and re-raised after the teardown - it is the one that
        # explains why a worker may not have been reaped, and a later
        # failure in the same teardown must not replace it. A failed
        # worker is therefore never reported as successfully reaped:
        # close() raises.
        # BaseException is caught on purpose. KeyboardInterrupt and
        # SystemExit raised while closing a worker must not abandon the
        # remaining workers or the index hosts either, so they are
        # deferred rather than swallowed: the same exception object,
        # with its traceback, is raised again once the teardown has
        # completed. The delay this introduces is bounded, because
        # SubprocessGenerator.close() is bounded (5 s wait, then
        # terminate + join(10)) and IndexHost.stop() is bounded.
        # The host loop follows the same rule: an ordinary Exception
        # from a host stop keeps the previously approved swallowing
        # behaviour, but KeyboardInterrupt or SystemExit is retained as
        # the first error instead of unwinding out of the loop - that
        # would skip the second host and would let a host interrupt
        # override an earlier worker failure.
        first_error = None
        for generator in (getattr(self, 'generators', None) or []):
            try:
                generator.close()
            except BaseException as exc:
                if first_error is None:
                    first_error = exc
        try:
            for host in (getattr(self, 'index_host', None),
                         getattr(self, 'ct_index_host', None)):
                if host is not None:
                    try:
                        host.stop()
                    except Exception:
                        pass
                    except (KeyboardInterrupt, SystemExit) as exc:
                        if first_error is None:
                            first_error = exc
        finally:
            self.active = False
        if first_error is not None:
            raise first_error

    def generate_next(self):
        if not self.active and self.last_generation is not None:
            return self.last_generation
        self.last_generation = next(self)
        return self.last_generation

    #overridable
    def __iter__(self):
        #implement your own iterator
        return self

    def __next__(self):
        #implement your own iterator
        return None
    
    #overridable
    def is_initialized(self):
        return True