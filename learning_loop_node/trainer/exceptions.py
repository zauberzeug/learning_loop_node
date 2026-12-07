class CriticalError(Exception):
    """
    CriticalError is raised when the training cannot be continued.
    In this case the trainer jumps to the TrainerState.ReadyForCleanup and tries to upload the latest model.
    """


class InsufficientMemoryError(RuntimeError):
    """Raised when not even the smallest unit of work fits in memory."""


class WorkerExitedError(CriticalError):
    """Raised when a worker process ended itself before its iterator finished, e.g. through `sys.exit`.
    Running it again would end the same way.
    """


class WorkerKilledError(Exception):
    """Raised when a signal ended a worker process before its iterator finished, e.g. the kernel's OOM killer.
    Unlike a WorkerExitedError the work may be tried again.
    """


class NodeNeedsRestartError(Exception):
    """
    NodeNeedsRestartError is raised when the node needs to be restarted.
    This is e.g. the case when the GPU is not available anymore.
    """
