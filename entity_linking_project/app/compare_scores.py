import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from typing import Tuple, Set
import torch
import streamlit as st
from plotly import graph_objects as go

# Refined imports
from app.models.refined.ReFinED.src.refined.inference.processor import Refined
from app.models.refined.ReFinED.src.refined.resource_management.resource_manager import ResourceManager
from app.models.refined.ReFinED.src.refined.resource_management.aws import S3Manager
from app.models.refined.ReFinED.src.refined.evaluation.metrics import Metrics

# SpEL imports
from app.models.spel.SpEL.src.spel.model import SpELAnnotator
from app.models.spel.SpEL.src.spel.utils import chunk_annotate_and_merge_to_phrase
from app.models.spel.SpEL.src.spel.data_loader import dl_sa

# Device setup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load models
@st.cache_resource
def load_refined_model():
    return Refined.from_pretrained(
        model_name="aida_model",
        entity_set="wikipedia",
        use_precomputed_descriptions=False,
    )

@st.cache_resource
def load_spel_model():
    model = SpELAnnotator()
    model.init_model_from_scratch(device=device)
    model.load_checkpoint(None, device=device, load_from_torch_hub=True, finetuned_after_step=4)
    return model


# Normalize ReFinED Gold Spans
def extract_refined_gold_spans(text: str, refined_model) -> Set:
    """
    Extract and normalize ReFinED gold spans to the format:
    (mention_text, start_offset, entity_id)
    """
    spans = refined_model.process_text(text)
    gold_spans = set(
        (span.text, span.start, span.gold_entity.wikidata_entity_id)
        for span in spans
        if span.gold_entity and span.gold_entity.wikidata_entity_id != "Q0"
    )
    return gold_spans


# Normalize SpEL Gold Spans
def extract_spel_gold_spans(text: str, spel_model) -> Set:
    """
    Extract and normalize SpEL gold spans to the format:
    (mention_text, start_offset, entity_id)
    """
    spel_annotations = chunk_annotate_and_merge_to_phrase(spel_model, text, k_for_top_k_to_keep=5)
    gold_spans = set()
    for anno in spel_annotations:
        try:
            if anno.resolved_annotation != 0 and anno.words and anno.words[0].token_offsets:
                mention_text = anno.words_string
                start_index = anno.words[0].token_offsets[0][0]
                entity_id = dl_sa.mentions_itos[anno.resolved_annotation]
                gold_spans.add((mention_text, start_index, entity_id))
        except (IndexError, KeyError, AttributeError):
            continue
    return gold_spans


# Evaluate ReFinED Predictions
def evaluate_refined_predictions(text: str, refined_model, gold_spans: Set) -> Metrics:
    predicted_spans = refined_model.process_text(text)
    pred_spans = set(
        (span.text, span.start, span.predicted_entity.wikidata_entity_id)
        for span in predicted_spans
        if span.predicted_entity and span.predicted_entity.wikidata_entity_id != "Q0"
    )
    tp = len(pred_spans & gold_spans)
    fp = len(pred_spans - gold_spans)
    fn = len(gold_spans - pred_spans)

    metrics = Metrics(el=True)
    metrics.tp = tp
    metrics.fp = fp
    metrics.fn = fn

    return metrics


# Evaluate SpEL Predictions
def evaluate_spel_predictions(text: str, spel_model, gold_spans: Set) -> Metrics:
    spel_annotations = chunk_annotate_and_merge_to_phrase(spel_model, text, k_for_top_k_to_keep=5)
    pred_spans = set()
    for anno in spel_annotations:
        try:
            if anno.resolved_annotation != 0 and anno.words and anno.words[0].token_offsets:
                mention_text = anno.words_string
                start_index = anno.words[0].token_offsets[0][0]
                entity_id = dl_sa.mentions_itos[anno.resolved_annotation]
                pred_spans.add((mention_text, start_index, entity_id))
        except (IndexError, KeyError, AttributeError):
            continue
    tp = len(pred_spans & gold_spans)
    fp = len(pred_spans - gold_spans)
    fn = len(gold_spans - pred_spans)

    metrics = Metrics(el=True)
    metrics.tp = tp
    metrics.fp = fp
    metrics.fn = fn

    return metrics


# Streamlit App
st.title("Dynamic Text Evaluation: SpEL vs ReFinED")
st.caption("Evaluate F1, Precision, and Recall dynamically using SpEL and ReFinED models.")

spel_model = load_spel_model()
refined_model = load_refined_model()

# Input for dynamic evaluation
dynamic_text = st.text_area("Enter text for evaluation:", height=100)
evaluate_button = st.button("Evaluate Text")

if evaluate_button and dynamic_text.strip():
    with st.spinner("Evaluating..."):
        # Generate gold spans
        refined_gold_spans = extract_refined_gold_spans(dynamic_text, refined_model)
        spel_gold_spans = extract_spel_gold_spans(dynamic_text, spel_model)

        # Evaluate ReFinED
        refined_metrics = evaluate_refined_predictions(dynamic_text, refined_model, refined_gold_spans)

        # Evaluate SpEL
        spel_metrics = evaluate_spel_predictions(dynamic_text, spel_model, spel_gold_spans)

        # Display results
        st.header("Evaluation Results for Dynamic Text")

        # SpEL Metrics
        st.subheader("SpEL Metrics")
        st.write(f"Precision: {spel_metrics.get_precision():.2f}")
        st.write(f"Recall: {spel_metrics.get_recall():.2f}")
        st.write(f"F1 Score: {spel_metrics.get_f1():.2f}")

        # Refined Metrics
        st.subheader("ReFinED Metrics")
        st.write(f"Precision: {refined_metrics.get_precision():.2f}")
        st.write(f"Recall: {refined_metrics.get_recall():.2f}")
        st.write(f"F1 Score: {refined_metrics.get_f1():.2f}")

        # Visualization
        fig = go.Figure()
        fig.add_trace(
            go.Bar(
                x=["Precision", "Recall", "F1 Score"],
                y=[refined_metrics.get_precision(), refined_metrics.get_recall(), refined_metrics.get_f1()],
                name="ReFinED",
                marker_color="blue",
            )
        )
        fig.add_trace(
            go.Bar(
                x=["Precision", "Recall", "F1 Score"],
                y=[spel_metrics.get_precision(), spel_metrics.get_recall(), spel_metrics.get_f1()],
                name="SpEL",
                marker_color="orange",
            )
        )
        fig.update_layout(title="Dynamic Text Metric Comparison", barmode="group")
        st.plotly_chart(fig)
