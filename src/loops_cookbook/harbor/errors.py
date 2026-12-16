"""Exceptions that a Harbor environment raises for an agent to handle."""


class SandboxLost(RuntimeError):
    """Raised when the sandbox went away under a command.

    The sandbox may have been deleted, reaped, or kept past its time to live (TTL). A
    cookbook Harbor environment raises it once it proves no command can use the sandbox
    again, so an agent should let the error end the attempt.
    """
