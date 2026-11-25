"""Media tokens: signed, expiring, read-only; the key never needs to be in a URL."""
import logging
import time

import pytest
from fastapi.testclient import TestClient

from api import main


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(main, "API_KEY", "s3cret-key")
    return TestClient(main.app)          # no context manager: lifespan (DB, jobs) not started


def test_header_key_works_and_wrong_key_fails(client):
    assert client.get("/api/auth/check", headers={"x-api-key": "s3cret-key"}).status_code == 200
    assert client.get("/api/auth/check", headers={"x-api-key": "nope"}).status_code == 401
    assert client.get("/api/auth/check").status_code == 401


def test_media_token_get_only(client):
    tok = client.post("/api/media-token", headers={"x-api-key": "s3cret-key"}).json()["token"]
    assert client.get(f"/api/auth/check?token={tok}").status_code == 200
    # a token can never be used for anything that changes state
    assert client.post(f"/api/media-token?token={tok}").status_code == 401


def test_token_expiry_and_tampering(monkeypatch):
    monkeypatch.setattr(main, "API_KEY", "s3cret-key")
    tok, exp = main.make_media_token(ttl=60)
    assert main.check_media_token(tok)
    assert not main.check_media_token(tok, now=exp + 1)
    e, sig = tok.split(".")
    assert not main.check_media_token(f"{int(e) + 3600}.{sig}"), "extending the expiry breaks the signature"
    assert not main.check_media_token("garbage")
    monkeypatch.setattr(main, "API_KEY", "rotated-key")
    assert not main.check_media_token(tok), "rotating the API key revokes all tokens"


def test_key_in_url_transition_switch(client, monkeypatch):
    assert client.get("/api/auth/check?key=s3cret-key").status_code == 200
    monkeypatch.setattr(main, "ALLOW_KEY_IN_URL", False)
    assert client.get("/api/auth/check?key=s3cret-key").status_code == 401


def test_websocket_requires_auth(client):
    from starlette.websockets import WebSocketDisconnect
    with pytest.raises(WebSocketDisconnect) as exc:
        with client.websocket_connect("/ws/live/x?token=bad"):
            pass
    assert exc.value.code == 4401


def test_access_log_redacts_key_and_token():
    f = main._RedactSecrets()
    rec = logging.LogRecord("uvicorn.access", logging.INFO, "", 0, '%s - "%s %s HTTP/%s" %d',
                            ("1.2.3.4", "GET", "/api/cameras/a/source?key=s3cret-key&x=1&token=123.abc",
                             "1.1", 200), None)
    f.filter(rec)
    msg = rec.getMessage()
    assert "s3cret-key" not in msg and "123.abc" not in msg and "x=1" in msg


def test_no_auth_mode(monkeypatch):
    monkeypatch.setattr(main, "API_KEY", None)
    c = TestClient(main.app)
    assert c.get("/api/auth/check").status_code == 200
    assert c.post("/api/media-token").json()["token"] is None


def test_live_hub_one_subscription_per_camera_and_fanout(monkeypatch):
    import asyncio
    import json as _json

    class FakePubSub:
        subscribed = 0

        def __init__(self, msgs):
            self.msgs = msgs

        async def subscribe(self, ch):
            FakePubSub.subscribed += 1

        async def get_message(self, ignore_subscribe_messages=True, timeout=1.0):
            await asyncio.sleep(0.01)
            return {"type": "message", "data": _json.dumps(self.msgs.pop(0))} if self.msgs else None

        async def unsubscribe(self, ch): pass
        async def aclose(self): pass

    class FakeRedis:
        def pubsub(self):
            return FakePubSub([{"n": i} for i in range(3)])

    monkeypatch.setattr(main, "rds", FakeRedis())

    async def scenario():
        hub = main.LiveHub()
        viewers = [hub.join("cam") for _ in range(5)]
        got = [[_json.loads(await asyncio.wait_for(q.get(), 2))["n"] for _ in range(3)] for q in viewers]
        assert FakePubSub.subscribed == 1, "one Redis subscription however many viewers"
        assert got == [[0, 1, 2]] * 5
        for q in viewers:
            hub.leave("cam", q)
        await asyncio.sleep(0.05)
        assert not hub.tasks and not hub.subs
    asyncio.run(scenario())


def test_websocket_handshake_log_is_redacted():
    # uvicorn logs WebSocket handshakes through uvicorn.error, not uvicorn.access
    assert any(isinstance(f, main._RedactSecrets) for f in logging.getLogger("uvicorn.error").filters)
    rec = logging.LogRecord("uvicorn.error", logging.INFO, "", 0, '%s - "WebSocket %s" [accepted]',
                            ("1.2.3.4", "/ws/live/c?token=999.abcdef"), None)
    main._RedactSecrets().filter(rec)
    assert "abcdef" not in rec.getMessage()


def test_hook_secret_and_push_pass_redacted():
    rec = logging.LogRecord("uvicorn.access", logging.INFO, "", 0, '%s - "%s %s HTTP/%s" %d',
                            ("127.0.0.1", "POST", "/internal/mediamtx-auth?secret=HOOKSECRET", "1.1", 200), None)
    main._RedactSecrets().filter(rec)
    assert "HOOKSECRET" not in rec.getMessage()
