import sys
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Wire up module-level configs for tests (app.py normally does this at startup)
import yaml_compiler
import utils

YAML_TEMPLATE_DIR = os.path.join(str(ROOT), "yaml_templates")
GENERATED_DIR = os.path.join(str(ROOT), "generated")
ARTIFACT_DIR = os.path.join(GENERATED_DIR, "artifacts")

os.makedirs(GENERATED_DIR, exist_ok=True)
os.makedirs(ARTIFACT_DIR, exist_ok=True)

yaml_compiler.YAML_TEMPLATE_DIR = YAML_TEMPLATE_DIR
utils.ARTIFACT_DIR = ARTIFACT_DIR
