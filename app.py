"""Dify Auto-Agent — Flask application entry point."""
import os
from flask import Flask
from dotenv import load_dotenv

load_dotenv()

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
YAML_TEMPLATE_DIR = os.path.join(BASE_DIR, "yaml_templates")
GENERATED_DIR = os.path.join(BASE_DIR, "generated")
ARTIFACT_DIR = os.path.join(GENERATED_DIR, "artifacts")

os.makedirs(GENERATED_DIR, exist_ok=True)
os.makedirs(ARTIFACT_DIR, exist_ok=True)

# Wire module-level configs
import utils
utils.ARTIFACT_DIR = ARTIFACT_DIR

import yaml_compiler as yc
yc.YAML_TEMPLATE_DIR = YAML_TEMPLATE_DIR
yc.DIFY_API_URL = os.getenv("DIFY_API_URL", "").rstrip("/")
yc.DIFY_API_KEY = os.getenv("DIFY_API_KEY", "")
yc.DIFY_CONSOLE_URL = os.getenv("DIFY_CONSOLE_URL", "").rstrip("/")

import routes
routes.GENERATED_DIR = GENERATED_DIR
routes.YAML_TEMPLATE_DIR = YAML_TEMPLATE_DIR
routes.register_routes(app)

if __name__ == "__main__":
    app.run(debug=True)
