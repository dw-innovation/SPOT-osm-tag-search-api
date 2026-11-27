"""NLP30: the placeholder values of the bundles leave the tag search in lower case.

No Elasticsearch: an invented client answers like the manual-mapping index, with the road
bundle as the index holds it (`area:highway=***ANY***`).
"""

from app.search_engine.search_ops import lowercase_placeholders, search_manual_mapping

ROAD = [{"or": [{"key": "highway", "operator": "=", "value": "primary"},
                {"and": [{"key": "area:highway", "operator": "=", "value": "***ANY***"}]}]}]


class InventedIndex:
    def search(self, index, query, knn, source, request_timeout):
        return {"hits": {"total": {"value": 1}, "hits": [{"_score": 9.0, "_source": {
            "imr": ROAD, "name": "road", "cluster_id": "c1", "descriptors": ["road", "street"]}}]}}


class InventedModel:
    def encode(self, word):
        return [0.0]


def test_the_road_bundle_answers_any_in_lower_case():
    [hit] = search_manual_mapping("road", InventedIndex(), InventedModel(), "index")
    assert hit["imr"][0]["or"][1]["and"][0]["value"] == "***any***"
    assert hit["imr"][0]["or"][0]["value"] == "primary"


def test_every_placeholder_and_nothing_else():
    imr = [{"or": [{"key": "name", "operator": "~", "value": "***Example***"},
                   {"key": "height", "operator": ">", "value": " ***NUMERIC*** "},
                   {"key": "brand", "operator": "=", "value": "LIDL"},
                   {"key": "ref", "operator": "=", "value": 7}]}]
    values = [leaf["value"] for leaf in lowercase_placeholders(imr)[0]["or"]]
    assert values == ["***example***", "***numeric***", "LIDL", 7]


def test_the_input_is_not_changed():
    lowercase_placeholders(ROAD)
    assert ROAD[0]["or"][1]["and"][0]["value"] == "***ANY***"
