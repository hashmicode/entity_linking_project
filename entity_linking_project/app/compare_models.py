import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import time
import torch
import streamlit as st
from annotated_text import annotated_text
import plotly.graph_objects as go

from app.models.refined.ReFinED.src.refined.inference.processor import Refined
from app.models.spel.SpEL.src.spel.model import SpELAnnotator
from app.models.spel.SpEL.src.spel.data_loader import dl_sa
from app.models.spel.SpEL.src.spel.utils import chunk_annotate_and_merge_to_phrase
from app.api.tagme_api import call_tagme

# Set up device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Set Streamlit style and background color
st.set_page_config(layout="wide")
st.markdown(
    """
    <style>
    /* Set the background color */
    body {
        background-color: #1e1e2f; /* Deep navy blue */
        color: #f0f0f0; /* Light gray text for contrast */
    }

    /* Style the text area */
    .stTextArea textarea {
        background-color: #f9f9f9; /* Light gray */
        color: #333333; /* Dark text color */
        border: 1px solid #bbbbbb;
        border-radius: 8px;
        padding: 10px;
        font-size: 18px;
        font-family: "Arial", sans-serif;
    }

    /* Style buttons */
    .stButton button {
        background-color: #007acc; /* Blue button */
        color: white;
        padding: 8px 16px;
        border: none;
        border-radius: 5px;
        font-size: 16px;
    }

    .stButton button:hover {
        background-color: #005f99; /* Darker blue on hover */
    }

    /* Hide deploy button and Streamlit branding */
    div[data-testid="stDecoration"] {
        display: none !important;
    }

    /* Hide the entire Streamlit header and footer */
    header, footer {
        visibility: hidden;
    }


    .stApp {
        background: linear-gradient(to bottom, #1e1e2f, #2b2b3d);
    }

    </style>
    """,
    unsafe_allow_html=True,
)

# Sidebar Title
st.sidebar.title("SpEL vs ReFinED Entity Linking")
st.sidebar.caption("Compare SpEL and  ReFinED annotations.")

# Load ReFinED Model
@st.cache_resource
def load_refined_model():
    refined = Refined.from_pretrained(
        model_name="aida_model",
        entity_set="wikipedia",
        use_precomputed_descriptions=False
    )
    return refined

# Load SpEL Model
@st.cache_resource
def load_spel_model():
    model = SpELAnnotator()
    model.init_model_from_scratch(device=device)
    model.load_checkpoint(None, device=device, load_from_torch_hub=True, finetuned_after_step=4)
    return model

# Function to measure model latency
def measure_latency(model, text, is_spel=True):
    start_time = time.time()
    if is_spel:
        _ = chunk_annotate_and_merge_to_phrase(model, text, k_for_top_k_to_keep=5, normalize_for_chinese_characters=True)
    else:
        _ = model.process_text(text)
    return time.time() - start_time

# Function to calculate precision, recall, and F1
def calculate_metrics(predicted, ground_truth):
    tp = len(predicted & ground_truth)
    fp = len(predicted - ground_truth)
    fn = len(ground_truth - predicted)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    return precision, recall, f1

# Annotation Functions
def annotate_with_spel(model, text):
    phrase_annotations = chunk_annotate_and_merge_to_phrase(
        model, text, k_for_top_k_to_keep=5, normalize_for_chinese_characters=True
    )
    annotations = [
        (p.words[0].token_offsets[0][1][0], p.words[-1].token_offsets[-1][1][-1],
         dl_sa.mentions_itos[p.resolved_annotation])
        for p in phrase_annotations if p.resolved_annotation != 0
    ]
    return annotations

def annotate_with_refined(model, text):
    spans = model.process_text(text)
    annotations = [(span.start, span.start + len(span.text), span.predicted_entity.wikipedia_entity_title)
                   for span in spans if span.predicted_entity]
    return annotations

# Initialize Session State for Results
if "compare_results" not in st.session_state:
    st.session_state.compare_results = None

if "batch_results" not in st.session_state:
    st.session_state.batch_results = []

# Tabs
tab1, tab2, tab3 = st.tabs(["Compare Models", "Batch Processing", "Evaluation Metrics"])

# Tab 1: Compare Models
with tab1:
    st.subheader("Enter Text to Compare")
    st.markdown("Provide a single text snippet to compare entity linking outputs across models.")
    mention = st.text_area("Input Text:", height=100, key="compare_models_input")

    if st.button("Compare Models", key="compare_models_button"):
        with st.spinner("Processing with SpEL, ReFinED, and TagMe..."):
            spel_model = load_spel_model()
            refined_model = load_refined_model()

            # Measure latencies
            spel_latency = measure_latency(spel_model, mention, is_spel=True)
            refined_latency = measure_latency(refined_model, mention, is_spel=False)
            tagme_start_time = time.time()
            tagme_annotations = call_tagme(mention)
            tagme_latency = time.time() - tagme_start_time

            # Get annotations
            spel_annotations = annotate_with_spel(spel_model, mention)
            refined_annotations = annotate_with_refined(refined_model, mention)

            st.write(
                f"**Latencies:** SpEL: {spel_latency:.3f} sec | ReFinED: {refined_latency:.3f} sec | TagMe: {tagme_latency:.3f} sec"
            )

            # Save Results
            st.session_state.compare_results = {
                "mention": mention,
                "spel_annotations": spel_annotations,
                "refined_annotations": refined_annotations,
                "spel_entities": set([label for _, _, label in spel_annotations]),
                "refined_entities": set([label for _, _, label in refined_annotations]),
                "tagme_entities": set([entity for _, entity, _ in tagme_annotations])
            }

        # Display Results if Available
    if st.session_state.compare_results:
        results = st.session_state.compare_results
        spel_annotations = results["spel_annotations"]
        refined_annotations = results["refined_annotations"]
        spel_entities = results["spel_entities"]
        refined_entities = results["refined_entities"]
        tagme_entities = results["tagme_entities"]

        # Comparison Metrics
        common_all = spel_entities & refined_entities & tagme_entities
        spel_unique = spel_entities - refined_entities - tagme_entities
        refined_unique = refined_entities - spel_entities - tagme_entities
        unique_to_refined = refined_entities - spel_entities
        tagme_unique = tagme_entities - spel_entities - refined_entities

        # Comparison Metrics
        spel_precision, spel_recall, spel_f1 = calculate_metrics(spel_entities, tagme_entities)
        refined_precision, refined_recall, refined_f1 = calculate_metrics(refined_entities, tagme_entities)

        # Visualization
        st.header("Comparison of SpEL and ReFinED")

        st.subheader("SpEL Annotations")
        if spel_annotations:
            anno_text = []
            last_index = 0
            for start, end, label in spel_annotations:
                if start > last_index:
                    anno_text.append(results["mention"][last_index:start])  # Unannotated text
                anno_text.append((results["mention"][start:end], label, "#D2691E"))
                last_index = end
            if last_index < len(results["mention"]):
                anno_text.append(results["mention"][last_index:])
            annotated_text(*anno_text)
        else:
            st.write("No annotations found by SpEL.")

        st.subheader("ReFinED Annotations")
        if refined_annotations:
            anno_text = []
            last_index = 0
            for start, end, label in refined_annotations:
                if start > last_index:
                    anno_text.append(results["mention"][last_index:start])  # Unannotated text
                anno_text.append((results["mention"][start:end], label, "#6A5ACD"))
                last_index = end
            if last_index < len(results["mention"]):
                anno_text.append(results["mention"][last_index:])
            annotated_text(*anno_text)
        else:
            st.write("No annotations found by ReFinED.")

        st.subheader("TagMe Annotations")
        st.write(tagme_entities if tagme_entities else "No annotations found by TagMe.")

        # Summary of Annotations
        st.header("Summary of Annotations")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.subheader("SpEL Entities")
            st.write(spel_entities)
        with col2:
            st.subheader("ReFinED Entities")
            st.write(refined_entities)
        with col3:
            st.subheader("TagMe Entities")
            st.write(tagme_entities)

        # Metrics Visualization
        st.subheader("Entity Overlap")
        fig = go.Figure()
        fig.add_trace(go.Bar(x=["SpEL Unique", "ReFinED Unique", "TagMe Unique", "Common Across All"],
                             y=[len(spel_unique), len(refined_unique), len(tagme_unique), len(common_all)],
                             marker_color=["#D2691E", "#6A5ACD", "#17becf", "#00CC96"]))
        fig.update_layout(title="Entity Comparison", xaxis_title="Category", yaxis_title="Count")
        st.plotly_chart(fig)


# Tab 2: Batch Processing
with tab2:
    st.markdown("### Batch Processing")
    st.markdown("Enter multiple texts (one per line) for batch comparison of SpEL, ReFinED, and TagMe.")

    # Styled text area
    batch_texts = st.text_area("Batch Texts", height=150, key="batch_input")

    if st.button("Process Batch", key="batch_button"):
        with st.spinner("Processing batch texts..."):
            texts = batch_texts.splitlines()
            spel_model = load_spel_model()
            refined_model = load_refined_model()
            st.session_state.batch_results = []

            for text in texts:
                # Get annotations
                spel_ann = annotate_with_spel(spel_model, text)
                refined_ann = annotate_with_refined(refined_model, text)
                tagme_annotations = call_tagme(text)

                # Extract entity sets
                spel_entities = set([label for _, _, label in spel_ann])
                refined_entities = set([label for _, _, label in refined_ann])
                tagme_entities = set([entity for _, entity, _ in tagme_annotations])

                # Measure latencies
                spel_latency = measure_latency(spel_model, text, is_spel=True)
                refined_latency = measure_latency(refined_model, text, is_spel=False)
                tagme_start_time = time.time()
                _ = call_tagme(text)
                tagme_latency = time.time() - tagme_start_time

                st.write(
                    f"**Text:** {text[:30]}... | **SpEL Latency:** {spel_latency:.3f}s | **ReFinED Latency:** {refined_latency:.3f}s | **TagMe Latency:** {tagme_latency:.3f}s"
                )

                # Store batch results
                st.session_state.batch_results.append({
                    "text": text,
                    "spel_entities": spel_entities,
                    "refined_entities": refined_entities,
                    "tagme_entities": tagme_entities,
                })

    # Display Batch Results
    if st.session_state.batch_results:
        st.markdown("### Batch Results")
        for idx, result in enumerate(st.session_state.batch_results, start=1):
            with st.expander(f"Result {idx}: {result['text'][:30]}..."):
                st.markdown(f"**SpEL Entities:** {result['spel_entities']}")
                st.markdown(f"**ReFinED Entities:** {result['refined_entities']}")
                st.markdown(f"**TagMe Entities:** {result['tagme_entities']}")

# Tab 3: Evaluation Metrics
with tab3:
    st.markdown("### Evaluation Metrics")
    st.markdown("Compare the precision, recall, and F1 score of SpEL and ReFinED models using TagMe as the ground truth.")

    if st.session_state.compare_results:
        # Extract entity sets
        spel_entities = st.session_state.compare_results["spel_entities"]
        refined_entities = st.session_state.compare_results["refined_entities"]
        tagme_entities = st.session_state.compare_results["tagme_entities"]

        # Calculate metrics
        spel_precision, spel_recall, spel_f1 = calculate_metrics(spel_entities, tagme_entities)
        refined_precision, refined_recall, refined_f1 = calculate_metrics(refined_entities, tagme_entities)

        # Display metrics
        st.markdown(f"**SpEL Metrics:** Precision = {spel_precision:.2f}, Recall = {spel_recall:.2f}, F1 Score = {spel_f1:.2f}")
        st.markdown(f"**ReFinED Metrics:** Precision = {refined_precision:.2f}, Recall = {refined_recall:.2f}, F1 Score = {refined_f1:.2f}")

        # Plot metrics
        fig = go.Figure()
        fig.add_trace(go.Bar(name="Precision", x=["SpEL", "ReFinED"], y=[spel_precision, refined_precision], marker_color=["#D2691E", "#6A5ACD"]))
        fig.add_trace(go.Bar(name="Recall", x=["SpEL", "ReFinED"], y=[spel_recall, refined_recall], marker_color=["#FF7F0E", "#8A2BE2"]))
        fig.add_trace(go.Bar(name="F1 Score", x=["SpEL", "ReFinED"], y=[spel_f1, refined_f1], marker_color=["#00CC96", "#1F77B4"]))
        fig.update_layout(
            barmode="group",
            title="Model Performance Metrics",
            xaxis_title="Models",
            yaxis_title="Score",
            template="plotly_white",
        )
        st.plotly_chart(fig)

    else:
        st.write("Run comparisons in the first tab to see evaluation metrics.")

