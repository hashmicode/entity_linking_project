import requests


GCUBE_TOKEN = ""


def call_tagme(text, confidence_threshold=0.1):
    """
    Calls the TagMe API to annotate text and extracts high-confidence entities.

    :param text: Input text to annotate
    :param confidence_threshold: Minimum confidence score to keep an annotation
    :return: List of (mention, entity, confidence) tuples
    """
    url = f"https://tagme.d4science.org/tagme/tag?lang=en&gcube-token={GCUBE_TOKEN}&text={text}"
    response = requests.get(url).json()

    # Extract entity annotations with confidence above threshold
    annotations = [
        (ann["spot"], ann["title"], ann["link_probability"])
        for ann in response.get("annotations", []) if ann["link_probability"] >= confidence_threshold
    ]

    return annotations



