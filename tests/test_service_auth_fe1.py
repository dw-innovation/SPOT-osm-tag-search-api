"""FE1 / TS10: every route but /health needs the service token."""

import time

import pytest
from fastapi.testclient import TestClient

import service_auth
import main

SECRET = "invented-secret-0123456789"


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("SERVICE_AUTH", "on")
    monkeypatch.setenv("SERVICE_TOKEN_SECRET", SECRET)
    return TestClient(main.app)


def bearer(**kw):
    return {"Authorization": f"Bearer {service_auth.mint(SECRET, **kw)}"}


def test_no_token_is_refused(client):
    answer = client.get("/search_osm_tag_v2", params={"word": "cafe"})
    assert answer.status_code == 401 and answer.json()["errorType"] == "unauthenticated"
    assert client.get("/color_mapping", params={"color": "red"}).status_code == 401


@pytest.mark.parametrize("header", ["Bearer nonsense", "Basic abc", "Bearer a.b.c"])
def test_a_bad_token_is_refused(client, header):
    assert client.get("/search_osm_tag_v2", params={"word": "x"}, headers={"Authorization": header}).status_code == 401


def test_wrong_secret_and_expired_are_refused(client):
    other = {"Authorization": "Bearer " + service_auth.mint("another-secret-0123456789", "frontend")}
    assert client.get("/search_osm_tag_v2", params={"word": "x"}, headers=other).status_code == 401
    old = {"Authorization": "Bearer " + service_auth.mint(SECRET, "frontend", ttl=10, now=time.time() - 100)}
    assert client.get("/search_osm_tag_v2", params={"word": "x"}, headers=old).status_code == 401


def test_a_valid_token_gets_through_to_the_route(client):
    # a blank word is answered before the search: [] without Elasticsearch
    for scope in ("service", "monitor"):
        answer = client.get("/search_osm_tag_v2", params={"word": " "}, headers=bearer(scope=scope))
        assert answer.status_code == 200 and answer.json() == []


def test_health_needs_no_token(client):
    assert client.get("/health").status_code in (200, 503)


def test_the_service_does_not_start_without_a_secret(monkeypatch):
    monkeypatch.setenv("SERVICE_AUTH", "on")
    monkeypatch.setenv("SERVICE_TOKEN_SECRET", "short")
    with pytest.raises(RuntimeError):
        main.load_dependencies()
