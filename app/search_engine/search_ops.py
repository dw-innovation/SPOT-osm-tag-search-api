from loguru import logger


def construct_bm25_query(query):
    """
    Construct a BM25 full-text search query on the 'name' field.

    Args:
        query (str): The input search term.

    Returns:
        dict: A BM25 query compatible with Elasticsearch.
    """
    return {"match": {"name": query}}


DEFAULT_SIZE = 10  # Elasticsearch's own page size, and the k of the vector search


def construct_knn_query(query_vector, k=DEFAULT_SIZE):
    """
    Construct a k-NN (vector similarity) search query.

    Args:
        query_vector (List[float]): The embedding vector for the input query.
        k (int): Nearest neighbours to take (10; more only when more results are asked for).

    Returns:
        dict: A k-NN query compatible with Elasticsearch's approximate vector search.
    """
    return {
        "field": "embeddings",
        "query_vector": query_vector,
        "k": k,
        "num_candidates": max(100, k)
    }


# The placeholder values of the bundles: "any value", "a value the model fills in", "a number".
PLACEHOLDERS = ("***any***", "***example***", "***numeric***")


def lowercase_placeholders(imr):
    """The bundle's filters with each placeholder value in lower case (NLP30).

    Eight road bundles write `***ANY***`; the services that read the filters compared the
    placeholder in lower case, so "a road" lost its `area:highway=***ANY***` part. Applied
    to every answer, so an index filled before this change answers the same way.
    """
    if isinstance(imr, list):
        return [lowercase_placeholders(part) for part in imr]
    if isinstance(imr, dict):
        out = {key: lowercase_placeholders(value) for key, value in imr.items()}
        value = out.get("value")
        if isinstance(value, str) and value.strip().lower() in PLACEHOLDERS:
            out["value"] = value.strip().lower()
        return out
    return imr


def search_manual_mapping(word, client, model, index_name, confidence=0.5, limit=1):
    """
    Search for a manual mapping of an OSM tag using both BM25 and k-NN search.

    Args:
        word (str): The search query.
        client (Elasticsearch): Elasticsearch client instance.
        model: The model used to encode the query into a vector.
        index_name (str): Name of the Elasticsearch index.
        confidence (float): Minimum acceptable score for returned results.
        limit (int): Maximum number of results to return.

    Returns:
        List[dict]: A list of matching OSM tag documents, each containing 'imr', 'name', and 'score'.

    Notes:
        Combines semantic vector search and keyword match using hybrid search.
    """
    query_vector = model.encode(word)
    # Up to 10 results the request is as it always was; more (the endpoint allows 50) ask
    # Elasticsearch for that many, which answered 10 at most whatever the limit (TS12).
    more = {"size": limit} if limit > DEFAULT_SIZE else {}
    resp = client.search(index=index_name,
                         query=construct_bm25_query(query=word),
                         knn=construct_knn_query(query_vector, k=max(DEFAULT_SIZE, limit)),
                         source=["imr", "name", "cluster_id", "descriptors"],
                         request_timeout=30,
                         **more)

    num_docs = resp['hits']['total']['value']
    if num_docs == 0:
        logger.info("search_manual_mapping: no document matched")
        return []

    else:
        results = resp['hits']['hits'][:limit]

        search_results = []

        for result in results:
            if result['_score'] < confidence:
                continue

            search_results.append({
                'imr': lowercase_placeholders(result['_source']['imr']),
                'cluster_id': result['_source']['cluster_id'],
                "name": result['_source']['name'],
                "score": result['_score'],
                'descriptors': result['_source']['descriptors']
            })

        return search_results

# British and other spellings of the colour words the colour sheet writes in US English.
COLOUR_SPELLINGS = {"grey": "gray", "greyish": "grayish", "colour": "color", "aluminium": "aluminum"}


def normalise_colour(word):
    """A colour as the colour index stores its descriptors (TS13).

    The index keeps each descriptor as one exact keyword in lower case ("light gray"), so
    "Red", " dark  grey " or "Dark-Grey" missed. Lower case, hyphens and underscores as
    spaces, single spaces, and "grey" as "gray".
    """
    text = str(word or "").lower().replace("-", " ").replace("_", " ")
    return " ".join(COLOUR_SPELLINGS.get(part, part) for part in text.split())


def colour_candidates(word):
    """The normalised colour, then its last word ("dark blue" → "blue"), without repeats."""
    colour = normalise_colour(word)
    candidates = [colour] if colour else []
    parts = colour.split()
    if len(parts) > 1:
        candidates.append(parts[-1])
    return candidates


def search_color_mapping(word, client, index_name, limit=1):
    """
    Search for color descriptor mappings in the color index using BM25.

    The colour is normalised first (`normalise_colour`); a colour of several words that the
    index does not know is tried by its last word ("dark blue" finds "blue").

    Args:
        word (str): The input color descriptor to search for.
        client (Elasticsearch): Elasticsearch client instance.
        index_name (str): Name of the color mapping index.
        limit (int): Number of results to return (default is 1).

    Returns:
        dict or None: A dictionary with the matched 'name' and its corresponding 'color_values',
                      or None if no match is found (the HTTP answer is then null; callers use
                      the colour as written).
    """
    for candidate in colour_candidates(word):
        resp = client.search(index=index_name,
                             query=construct_bm25_query(query=candidate),
                             source=["name", "color_values"],
                             request_timeout=30)

        if resp['hits']['total']['value'] == 0 or not resp['hits']['hits']:
            continue
        result = resp['hits']['hits'][:limit][0]
        return {
            "name":  result['_source']['name'],
            "color_values": result['_source']["color_values"],
        }
    logger.info("search_color_mapping: no colour matched")
    return None
