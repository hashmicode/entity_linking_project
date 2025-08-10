import sys
import os

# Add the project root directory to the module search path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


from fastapi import FastAPI
from starlette.middleware.wsgi import WSGIMiddleware
from dash_app.app import create_dash_app

app = FastAPI()

# Mount Dash app
dash_app = create_dash_app()
app.mount("/", WSGIMiddleware(dash_app.server))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
