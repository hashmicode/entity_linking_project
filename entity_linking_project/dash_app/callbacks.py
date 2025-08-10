from dash.dependencies import Input, Output
from dash import html, dcc
import plotly.graph_objects as go
from app.services.spel_service import load_spel_model, process_spel
from app.services.refined_service import load_refined_model, process_refined
from app.models.spel.SpEL.src.spel.data_loader import dl_sa
from app.models.spel.SpEL.src.spel.utils import chunk_annotate_and_merge_to_phrase, get_aida_set_phrase_splitted_documents

from app.utils import is_valid_entity
spel_model = load_spel_model()
refined_model = load_refined_model()
from app.api.tagme_api import call_tagme



# Function to calculate precision, recall, and F1-score using TagMe as ground truth
def calculate_metrics(predicted, ground_truth):
    tp = len(predicted & ground_truth)
    fp = len(predicted - ground_truth)
    fn = len(ground_truth - predicted)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    return precision, recall, f1

'''

def extract_ground_truth(dataset_name="testb"):
    gold_documents = get_aida_set_phrase_splitted_documents(dataset_name)
    ground_truth = []
    for doc in gold_documents:
        for token in doc:
            if token.resolved_annotation:
                # Normalize offsets and IDs
                start = token.begin_character
                end = token.end_character
                entity_id = int(token.resolved_annotation)
                ground_truth.append((start, end, entity_id))

    #print(f"Extracted Ground Truth: {len(ground_truth)} annotations")
    return ground_truth

# Pre-extract ground truth
ground_truth = extract_ground_truth("testb")
ground_truth_names = {dl_sa.mentions_itos[gt[2]] for gt in ground_truth}
#ground_truth_names = set(dl_sa.mentions_itos)  # Mock ground truth for metrics calculations
'''

def register_callbacks(app):
    @app.callback(
        [
            Output("spel-results", "children"),
            Output("refined-results", "children"),
            Output("comparison-graph", "figure"),
            Output("scatter-graph", "figure"),
            Output("dynamic-evaluation-graph", "figure")
        ],
        [
            Input("evaluate-button", "n_clicks"),
            Input("input-text", "value"),
            Input("evaluation-metric-dropdown", "value")
        ],
    )
    def evaluate_models(n_clicks, input_text, selected_metric):
        if n_clicks == 0 or not input_text:
            return (
                html.Div("Please enter text and click Evaluate.", style={"color": "gray"}),
                html.Div("Please enter text and click Evaluate.", style={"color": "gray"}),
                go.Figure(),
                go.Figure(),
                go.Figure()
            )

        # --- TagMe Ground Truth ---
        tagme_annotations = call_tagme(input_text)
        tagme_entities = set([entity for _, entity, _ in tagme_annotations])
        # --- SpEL Processing ---
        spel_predictions, spel_output = [], []
        try:
            annotations = process_spel(input_text, spel_model)

            current_index = 0
            sorted_annotations = sorted(
                [(p.words[0].token_offsets[0][1][0],
                  p.words[-1].token_offsets[-1][1][-1],
                  dl_sa.mentions_itos[p.resolved_annotation]
                  if p.resolved_annotation < len(dl_sa.mentions_itos)
                  else "Unknown")
                 for p in annotations if p.resolved_annotation != 0],
                key=lambda x: x[0],
            )



            for start_offset, end_offset, entity_label in sorted_annotations:
                if start_offset > current_index:
                    spel_output.append(input_text[current_index:start_offset])


                entity_display = f"{input_text[start_offset:end_offset]} ({entity_label})"
                spel_predictions.append(entity_label)
                spel_output.append(
                    html.Span(
                        entity_display,
                        style={'backgroundColor': '#D2691E', 'color': '#FFF', 'padding': '2px', 'borderRadius': '8px'}
                    )
                )

                spel_output.append(" ")
                current_index = end_offset

            if current_index < len(input_text):
                spel_output.append(input_text[current_index:])


            spel_output = html.Div(spel_output)
            spel_predictions_set = set(spel_predictions)
            # Calculate SpEL Metrics
            spel_precision, spel_recall, spel_f1 = calculate_metrics(spel_predictions_set, tagme_entities)
            spel_scores = [spel_precision, spel_recall, spel_f1]



        except Exception as e:
            spel_output = html.P(f"Error processing SpEL: {str(e)}", style={'color': 'red'})
            spel_scores = [0, 0, 0]

        # --- ReFinED Processing ---
        refined_predictions, refined_output = [], []
        try:
            spans = process_refined(input_text, refined_model)

            current_index = 0
            for span in spans:
                start_offset = span.start
                end_offset = start_offset + len(span.text)
                entity = getattr(span, "predicted_entity", None)

                if entity:
                    entity_title = getattr(entity, "wikipedia_entity_title", "Unknown")
                    refined_predictions.append(entity_title)
                    entity_display = f"{input_text[start_offset:end_offset]} ({entity_title})"
                else:
                    entity_display = f"{input_text[start_offset:end_offset]} (Unknown)"

                if start_offset > current_index:
                    refined_output.append(input_text[current_index:start_offset])

                refined_output.append(
                    html.Span(
                        entity_display,
                        style={'backgroundColor': '#6A5ACD', 'color': '#FFF', 'padding': '2px', 'borderRadius': '3px'}
                    )
                )
                refined_output.append(" ")
                current_index = end_offset

            if current_index < len(input_text):
                refined_output.append(input_text[current_index:])

            refined_output = html.Div(refined_output)
            refined_predictions_set = set(refined_predictions)

            # Calculate ReFinED Metrics
            refined_precision, refined_recall, refined_f1 = calculate_metrics(refined_predictions_set, tagme_entities)
            refined_scores = [refined_precision, refined_recall, refined_f1]


        except Exception as e:
            refined_output = html.P(f"Error processing ReFinED: {str(e)}", style={'color': 'red'})
            refined_scores = [0, 0, 0]

        # --- Metrics Graphs ---
        metrics = ["Precision", "Recall", "F1 Score"]
        # Entity Linking Scores (Micro)
        spel_el_scores = [0.85711, 0.83699, 0.84693]  # Entity Linking
        spel_md_scores = [0.93740, 0.91539, 0.92627]  # Mention Detection

        # ReFinED Scores (Micro)
        refined_el_scores = [0.8031, 0.9017, 0.8495]  # Entity Linking
        refined_md_scores = [0.9479, 0.9589, 0.9534]  # Mention Detection



        # Create figure for Entity Linking comparison

        comparison_fig = go.Figure()
        # SpEL line
        comparison_fig.add_trace(
            go.Scatter(
                x=metrics,
                y=spel_scores,
                mode="lines+markers",
                name="SpEL",
                line=dict(color="#1f77b4"),  # Blue line for SpEL
                marker=dict(size=8),
            )
        )
        # ReFinED line
        comparison_fig.add_trace(
            go.Scatter(
                x=metrics,
                y=refined_scores,
                mode="lines+markers",
                name="ReFinED",
                line=dict(color="#d62728"),  # Red line for ReFinED
                marker=dict(size=8),
            )
        )

        comparison_fig.update_layout(
            title="Metrics Comparison",
            xaxis_title="Metric",
            yaxis_title="Score",
            template="plotly_white",
            legend=dict(title="Models", x=0.1, y=1.1),  # Adjust legend position
        )
        # Add SpEL scores as scatter points
        scatter_fig = go.Figure()
        scatter_fig.add_trace(
            go.Scatter(
                x=["Precision", "Recall", "F1 Score"],  # Metrics as x-axis
                y=spel_scores,  # SpEL scores as y-axis
                mode="markers",
                name="SpEL",
                marker=dict(
                    size=[20, 20, 20],  # Marker size
                    color="#1f77b4",  # Blue for SpEL
                    line=dict(width=2, color="black"),  # Add a border to markers
                ),
            )
        )

        # Add ReFinED scores as scatter points
        scatter_fig.add_trace(
            go.Scatter(
                x=["Precision", "Recall", "F1 Score"],  # Metrics as x-axis
                y=refined_scores,  # ReFinED scores as y-axis
                mode="markers",
                name="ReFinED",
                marker=dict(
                    size=[20, 20, 20],  # Marker size
                    color="#d62728",  # Red for ReFinED
                    line=dict(width=2, color="black"),  # Add a border to markers
                ),
            )
        )

        scatter_fig.update_layout(
            title="Scatter Graph: SpEL vs ReFinED Metrics",
            xaxis_title="Metrics",
            yaxis_title="Scores",
            template="plotly_white",
            legend=dict(title="Models", x=0.1, y=1.1),  # Position the legend above the graph
        )
        # Create figure for Mention Detection comparison
        # Entity Linking Figure
        entity_linking_fig = go.Figure()
        entity_linking_fig.add_trace(
            go.Scatter(
                x=metrics,
                y=spel_el_scores,
                mode="lines+markers",
                name="SpEL - Entity Linking",
                line=dict(color="#1f77b4"),
                marker=dict(size=8),
            )
        )
        entity_linking_fig.add_trace(
            go.Scatter(
                x=metrics,
                y=refined_el_scores,
                mode="lines+markers",
                name="ReFinED - Entity Linking",
                line=dict(color="#d62728"),
                marker=dict(size=8),
            )
        )
        entity_linking_fig.update_layout(
            title="SpEL vs ReFinED - Entity Linking Comparison",
            xaxis_title="Metric",
            yaxis_title="Score",
            template="plotly_white",
            legend=dict(title="Models", x=0.1, y=1.1),
        )
        mention_detection_fig = go.Figure()
        mention_detection_fig.add_trace(
            go.Scatter(
                x=metrics,
                y=spel_md_scores,
                mode="lines+markers",
                name="SpEL - Mention Detection",
                line=dict(color="#17becf"),
                marker=dict(size=8),
            )
        )
        mention_detection_fig.add_trace(
            go.Scatter(
                x=metrics,
                y=refined_md_scores,
                mode="lines+markers",
                name="ReFinED - Mention Detection",
                line=dict(color="#ff7f0e"),
                marker=dict(size=8),
            )
        )
        mention_detection_fig.update_layout(
            title="SpEL vs ReFinED - Mention Detection Comparison",
            xaxis_title="Metric",
            yaxis_title="Score",
            template="plotly_white",
            legend=dict(title="Models", x=0.1, y=1.1),
        )

        # Select appropriate figure based on dropdown
        dynamic_graph = entity_linking_fig if selected_metric == "comparison-graph" else mention_detection_fig

        return spel_output, refined_output, comparison_fig, scatter_fig,  dynamic_graph
