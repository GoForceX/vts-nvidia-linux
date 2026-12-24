"""VTube Studio WebSocket API client."""

import asyncio
import json
import math
import os
import sys
import uuid
from pathlib import Path

from .mapping import NAMES, clamp, custom_name

PLUGIN = "Maxine VTS Bridge"
DEVELOPER = "Maxine VTS Bridge"


class VTS:
    def __init__(self, ws):
        self.ws = ws

    async def request(self, kind, data=None, timeout=5):
        rid = uuid.uuid4().hex
        req = {
            "apiName": "VTubeStudioPublicAPI",
            "apiVersion": "1.0",
            "requestID": rid,
            "messageType": kind,
            "data": data or {},
        }
        await self.ws.send(json.dumps(req, allow_nan=False))

        async def receive():
            while True:
                r = json.loads(await self.ws.recv())
                if r.get("requestID") != rid:
                    continue
                if r.get("messageType") == "APIError":
                    raise RuntimeError(r.get("data", {}))
                return r["data"]

        return await asyncio.wait_for(receive(), timeout)

    async def auth(self, tokenfile):
        tokenfile = Path(tokenfile)
        token = tokenfile.read_text().strip() if tokenfile.exists() else ""
        if not token:
            print("Approve Maxine VTS Bridge in VTube Studio.", file=sys.stderr)
            r = await self.request(
                "AuthenticationTokenRequest",
                {"pluginName": PLUGIN, "pluginDeveloper": DEVELOPER},
                timeout=90,
            )
            token = r["authenticationToken"]
        r = await self.request(
            "AuthenticationRequest",
            {
                "pluginName": PLUGIN,
                "pluginDeveloper": DEVELOPER,
                "authenticationToken": token,
            },
        )
        if not r.get("authenticated"):
            raise RuntimeError(
                "VTS authentication rejected. If token was revoked, delete token file and restart."
            )
        tokenfile.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(tokenfile, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write(token)
        tokenfile.chmod(0o600)

    async def setup_params(self, custom=False):
        if custom:
            for name in NAMES:
                await self.request(
                    "ParameterCreationRequest",
                    {
                        "parameterName": custom_name(name),
                        "explanation": "NVIDIA expression coefficient",
                        "min": 0,
                        "max": 1,
                        "defaultValue": 0,
                    },
                )
        r = await self.request("InputParameterListRequest")
        return {
            p["name"]: (p["min"], p["max"])
            for p in r.get("defaultParameters", []) + r.get("customParameters", [])
        }

    async def inject(self, params, limits, found):
        vals = [
            {"id": k, "value": clamp(v, *limits[k])}
            for k, v in params.items()
            if k in limits and math.isfinite(v)
        ]
        # VTS error 450: an empty parameterValues list is invalid. Stop sending
        # instead; VTS releases each uncontrolled parameter after one second.
        if not vals:
            return None
        return await self.request(
            "InjectParameterDataRequest",
            {"faceFound": found, "mode": "set", "parameterValues": vals},
            timeout=2,
        )
