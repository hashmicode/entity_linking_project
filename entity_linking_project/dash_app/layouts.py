from dash import dcc, html
import dash_bootstrap_components as dbc


from dash import dcc, html

def get_layout():
    return html.Div(
        style={"fontFamily": "Arial, sans-serif", "padding": "20px"},
        children=[
            html.H1("SpEL vs ReFinED Entity Linking", style={"textAlign": "center"}),

            # Input section
            html.Div([
                html.Label("Enter Text:", style={"fontSize": "16px", "marginBottom": "5px"}),
                dcc.Textarea(
                    id="input-text",
                    placeholder="Enter your text here...",
                    style={"width": "100%", "height": "100px", "marginBottom": "10px"},
                ),
                html.Button(
                    "Evaluate", id="evaluate-button", n_clicks=0,
                    style={
                        "backgroundColor": "#007bff",
                        "color": "white",
                        "border": "none",
                        "padding": "10px 20px",
                        "cursor": "pointer",
                        "fontSize": "16px",
                        "borderRadius": "5px",
                    },
                ),
            ], style={"marginBottom": "20px"}),

            # Tabs for displaying results
            dcc.Tabs([
                dcc.Tab(label="SpEL and ReFinED Outputs", children=[
                    html.Div([
                        html.H3("SpEL Output", style={"marginBottom": "10px", "color": "#333"}),
                        html.Div(
                            id="spel-results",
                            style={
                                "padding": "20px",
                                "border": "1px solid #ddd",
                                "borderRadius": "5px",
                                "marginBottom": "20px",
                                "backgroundColor": "#f9f9f9",
                            }
                        ),
                    ], style={"marginBottom": "20px"}),
                    html.Div([
                        html.H3("ReFinED Output", style={"marginBottom": "10px", "color": "#333"}),
                        html.Div(
                            id="refined-results",
                            style={
                                "padding": "20px",
                                "border": "1px solid #ddd",
                                "borderRadius": "5px",
                                "backgroundColor": "#f9f9f9",
                            }
                        ),
                    ]),
                ]),
                dcc.Tab(label="Metrics Comparison Graph", children=[
                    html.Div([
                        html.H2("Metrics Comparison", style={"textAlign": "center"}),
                        dcc.Graph(id="comparison-graph"),
                    ], style={"padding": "20px"}),
                ]),
                dcc.Tab(label="Scatter Graph Visualization", children=[
                    html.Div([
                        html.H2("Alternative Visualization", style={"textAlign": "center"}),
                        dcc.Graph(id="scatter-graph"),
                    ], style={"padding": "20px"}),
                ]),
                dcc.Tab(label="Evaluation Metrics Comparison", children=[
                    html.Div([
                        html.H2("SpEL vs ReFinED Evaluation Results", style={"textAlign": "center"}),
                        html.Label("Select Metric to Compare:"),
                        dcc.Dropdown(
                            id="evaluation-metric-dropdown",
                            options=[
                                {"label": "Mention Detection", "value": "evaluation-graph"},
                                {"label": "Entity Linking", "value": "comparison-graph"}
                            ],
                            value="evaluation-graph",
                            clearable=False,
                        ),
                        dcc.Graph(id="dynamic-evaluation-graph"),
                    ], style={"padding": "20px"}),
                ]),
            ], style={"marginBottom": "20px"}),
        ],
    )
