"""HTTP helper: retries with backoff, and error messages that never contain keys."""
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


class FetchError(RuntimeError):
    """A request failed. The message never contains an API key."""


def _session():
    session = requests.Session()
    retry = Retry(total=3, backoff_factor=1.0,
                  status_forcelist=(429, 500, 502, 503, 504), allowed_methods=("GET",))
    session.mount("https://", HTTPAdapter(max_retries=retry))
    return session


def get_json(url, params=None, secrets=(), timeout=20):
    try:
        response = _session().get(url, params=params, timeout=timeout)
        response.raise_for_status()
        return response.json()
    except Exception as error:
        message = f"{type(error).__name__}: {error}"
        for value in secrets:
            if value:
                message = message.replace(value, "***")
        raise FetchError(message) from None