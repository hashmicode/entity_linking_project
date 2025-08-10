import requests

entity_cache = {}
def is_valid_entity(entity_name):
    """
    Validate an entity using the Wikidata API.
    """
    if entity_name in entity_cache:
        return entity_cache[entity_name]

    url = "https://www.wikidata.org/w/api.php"
    params = {
        "action": "wbsearchentities",
        "search": entity_name,
        "language": "en",
        "format": "json"
    }

    try:
        response = requests.get(url, params=params)
        response.raise_for_status()
        data = response.json()

        # Check if the entity is present in Wikidata search results
        for result in data.get("search", []):
            if result.get("label", "").lower() == entity_name.lower():
                entity_cache[entity_name] = True
                return True
    except requests.RequestException as e:
        print(f"Error querying Wikidata for entity '{entity_name}': {e}")

    entity_cache[entity_name] = False
    return False
