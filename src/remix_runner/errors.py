"""Errors with a message meant for the person running the program."""


class RunnerError(Exception):
    """Something went wrong that the user can read about and act on.

    `code` and `retryable` are what the runner reports to the server for a failed task.
    """

    code = "runner_error"
    retryable = True


class InvalidRequest(RunnerError):
    """The request can never succeed on any runner, so retrying is pointless."""

    code = "invalid_request"
    retryable = False


class ModelNotReady(RunnerError):
    code = "model_not_ready"


class DeployError(RunnerError):
    code = "deploy_failed"


class GenerationFailed(RunnerError):
    code = "generation_failed"


class Stalled(GenerationFailed):
    code = "stalled"


class Cancelled(Exception):
    """The user or the server asked to stop. Not a failure."""
