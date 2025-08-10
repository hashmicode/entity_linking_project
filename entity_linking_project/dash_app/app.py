import dash
import dash_bootstrap_components as dbc
from .layouts import get_layout
from .callbacks import register_callbacks

def create_dash_app():
    # Initialize Dash app
    dash_app = dash.Dash(
        __name__,
        suppress_callback_exceptions=True,
        external_stylesheets=[dbc.themes.BOOTSTRAP],
    )
    dash_app.title = "SpEL vs ReFinED Evaluation"

    # Set layout
    dash_app.layout = get_layout()

    # Register callbacks
    register_callbacks(dash_app)

    return dash_app
