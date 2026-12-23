"""Shared pytest fixtures for unit and integration testing."""

import socket
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from psx_predictor.config.schema import AppConfig, SettingsConfig, StockConfig


@pytest.fixture(autouse=True)
def _no_recorded_corporate_actions(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep tests independent of any corporate actions saved in the local data folder."""
    monkeypatch.setenv("PSX_KNOWN_ACTIONS", "0")


@pytest.fixture(autouse=True)
def _own_data_dir(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Send the default data folder to a temp folder.

    Without this, a test that uses the default settings writes into the real data folder,
    for example a dry run line in data/pipeline.log.
    """
    monkeypatch.setenv("PSX_DATA_DIR", str(tmp_path / "default_data"))


@pytest.fixture(autouse=True)
def _no_notifications(monkeypatch: pytest.MonkeyPatch) -> None:
    """Never show a real Windows notification from a test run."""
    monkeypatch.setenv("PSX_NOTIFY", "0")


_LOCAL_HOSTS = {"127.0.0.1", "::1", "localhost", "testserver", "0.0.0.0"}


@pytest.fixture(autouse=True)
def _no_network(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Refuse every real connection and fail the test that tried to make one.

    Collectors catch connection errors and retry, so a refused connection alone would go
    unnoticed. PSX, Yahoo and the news sites must never be contacted by a test run.
    """
    attempts: list[str] = []

    def refuse(host: object) -> None:
        attempts.append(str(host))
        raise ConnectionRefusedError(f"Tests must not use the network (tried {host})")

    real_connect = socket.socket.connect
    real_getaddrinfo = socket.getaddrinfo

    def connect(self: socket.socket, address: Any) -> Any:
        if isinstance(address, tuple) and str(address[0]) not in _LOCAL_HOSTS:
            refuse(address[0])
        return real_connect(self, address)

    def getaddrinfo(host: Any, *args: Any, **kwargs: Any) -> Any:
        name = host.decode() if isinstance(host, bytes) else host
        if name is not None and str(name) not in _LOCAL_HOSTS:
            refuse(name)
        return real_getaddrinfo(host, *args, **kwargs)

    monkeypatch.setattr(socket.socket, "connect", connect)
    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    # An outbound proxy on this computer would hide the real host behind a local address.
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.lower(), raising=False)

    # yfinance downloads through curl, which does not use Python sockets.
    from curl_cffi import requests as curl_requests

    def curl_request(self: Any, method: str, url: str, *args: Any, **kwargs: Any) -> Any:
        refuse(url)

    monkeypatch.setattr(curl_requests.Session, "request", curl_request)

    yield
    assert not attempts, f"This test tried to use the network: {sorted(set(attempts))}"


@pytest.fixture
def cli_runner() -> CliRunner:
    """Provide a Typer CLI test runner."""
    return CliRunner()


@pytest.fixture
def sample_stock_config() -> StockConfig:
    """Fixture providing a standard valid StockConfig instance."""
    return StockConfig(
        symbol="OGDC",
        name="Oil & Gas Development Company Limited",
        sector="Oil & Gas Exploration",
        yahoo_ticker="OGDC.KA",
        enabled=True,
    )


@pytest.fixture
def sample_settings_config(tmp_path: Path) -> SettingsConfig:
    """Fixture providing a SettingsConfig with isolated temp directories."""
    return SettingsConfig(
        data_dir=tmp_path / "data",
        raw_dir=tmp_path / "data/raw",
        processed_dir=tmp_path / "data/processed",
        features_dir=tmp_path / "data/features",
        predictions_dir=tmp_path / "data/predictions",
        models_dir=tmp_path / "data/models",
        reports_dir=tmp_path / "data/reports",
        log_level="DEBUG",
        timezone="Asia/Karachi",
    )


@pytest.fixture
def sample_app_config(
    sample_settings_config: SettingsConfig, sample_stock_config: StockConfig
) -> AppConfig:
    """Fixture providing an AppConfig with sample settings and stocks."""
    return AppConfig(
        settings=sample_settings_config,
        stocks=[
            sample_stock_config,
            StockConfig(
                symbol="ENGRO",
                name="Engro Corporation Limited",
                sector="Fertilizer / Conglomerate",
                yahoo_ticker="ENGRO.KA",
                enabled=False,
            ),
        ],
    )
