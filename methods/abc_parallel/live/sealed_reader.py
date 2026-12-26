"""Run the official fixed reader over a private Unix-domain gateway."""
import os
from pathlib import Path
import runpy

import httpx


original_client = httpx.Client


class PrivateClient(original_client):
    def __init__(self, *args, **kwargs):
        kwargs["transport"] = httpx.HTTPTransport(uds=os.environ["SEALED_GATEWAY_UDS"])
        super().__init__(*args, **kwargs)


httpx.Client = PrivateClient
runpy.run_path(str(Path(os.environ["RAGENG_ROOT"]) / "selfcheck/fixed_reader.py"), run_name="__main__")
