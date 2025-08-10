import torch
from app.models.spel.SpEL.src.spel.model import SpELAnnotator
from app.models.spel.SpEL.src.spel.utils import chunk_annotate_and_merge_to_phrase
from app.models.spel.SpEL.src.spel.data_loader import dl_sa


def load_spel_model():
    """Load and return the SpEL model."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    spel_model = SpELAnnotator()
    spel_model.init_model_from_scratch()
    spel_model.shrink_classification_head_to_aida(device=device)
    # please provide full path
    spel_model_path = "/Volumes/Mein/p2/12210382-khurram-hashmi/entity_linking_project/app/models/spel/SpEL/.checkpoints/SpEL-base-step-3.pt"
    spel_model.load_checkpoint(spel_model_path, device=device)
    return spel_model


def process_spel(input_text, spel_model):
    """Process input text with SpEL model."""
    try:
        annotations = chunk_annotate_and_merge_to_phrase(
            spel_model, input_text, k_for_top_k_to_keep=5, normalize_for_chinese_characters=True
        )
        return annotations
    except Exception as e:
        return str(e)
