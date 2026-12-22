"""API key lookup and the errors for calls made without a usable key."""

from __future__ import annotations

import os
import threading

from clawifi import ClawifiError

# One module-level lock guards the lazy creation of the sync REST client. Keeping
# no lock on the instances keeps them copyable and picklable.
CLIENT_LOCK = threading.Lock()

NO_KEY_MESSAGE = (
    "Clawifi needs an API key. Set CLAWIFI_API_KEY or pass api_key. A free account at "
    "https://clawifi.dev/signup has 1,000 credits a month and needs no card."
)


class ClawifiClientConfigError(ClawifiError):
    """There is no API key, and no client was given for the mode (sync or async) called."""


class ClawifiKeylessError(ClawifiClientConfigError):
    """There is no API key and no client at all. Raised before any request is sent."""

    # Version 0.1 set these from the server's reply. They stay, always None, so
    # existing ``except`` blocks that read them keep working.
    status: int | None = None
    code: object = None
    retry_after: float | None = None


def clean_key(value: str | None) -> str | None:
    """A usable API key, or None: a key of only whitespace counts as no key."""
    if value is None:
        return None
    return value.strip() or None


def resolve_key(explicit: str | None) -> str | None:
    """The API key to use: the explicit one, else ``CLAWIFI_API_KEY``; blank means none."""
    return clean_key(explicit) or clean_key(os.getenv("CLAWIFI_API_KEY"))


def no_key_error(missing: str, *, other_given: bool) -> ClawifiClientConfigError:
    """The error for a call with no key and no ``missing`` client.

    ``missing`` is ``"client"`` or ``"async_client"``; ``other_given`` says whether
    the client for the other mode was passed in.
    """
    if not other_given:
        return ClawifiKeylessError(NO_KEY_MESSAGE)
    given, mode = ("client", "async") if missing == "async_client" else ("async_client", "sync")
    return ClawifiClientConfigError(
        f"Only {given} was given and there is no API key, so there is no client for this "
        f"{mode} call. Pass {missing} too, or set an API key."
    )
