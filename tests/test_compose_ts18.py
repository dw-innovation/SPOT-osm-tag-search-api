"""TS18: the sample compose gives Elasticsearch 1 GB of heap and keeps its disk watermarks."""

from pathlib import Path

COMPOSE = (Path(__file__).resolve().parents[1] / "docker-compose.yml").read_text()


def test_one_gigabyte_of_heap():
    assert "ES_JAVA_OPTS=-Xms1g -Xmx1g" in COMPOSE


def test_the_disk_watermarks_stay_on():
    assert "threshold_enabled=false" not in COMPOSE
