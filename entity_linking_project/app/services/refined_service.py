print('dsasadfafd')
from app.models.refined.ReFinED.src.refined.model_components.refined_model import RefinedModel

from app.models.refined.ReFinED.src.refined.inference.processor import Refined


def load_refined_model():
    """Load and return the Refined model."""
    refined_model = Refined.from_pretrained(
        model_name="aida_model",
        entity_set="wikipedia",
        use_precomputed_descriptions=False,
    )
    return refined_model


def process_refined(input_text, refined_model):
    """Process input text with Refined model."""
    try:
        spans = refined_model.process_text(input_text)
        return spans
    except Exception as e:
        return str(e)
