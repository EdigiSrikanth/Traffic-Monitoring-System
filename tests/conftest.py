"""Shared test setup."""
import os

import pytest

os.environ["GEOLAB_RUNNER"] = "0"          # importing the API must never start Accuracy-lab jobs


@pytest.fixture(autouse=True)
def _no_openstreetmap_requests(monkeypatch):
    """The flight map asks OpenStreetMap for roads (placement correction) and an address; tests
    must never depend on the network."""
    monkeypatch.setenv("FLIGHTMAP_OSM", "0")
    monkeypatch.setenv("FLIGHTMAP_ADDRESS", "0")
