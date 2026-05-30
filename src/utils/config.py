# Global configuration for credit risk platform
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
NOTEBOOKS_DIR = BASE_DIR / "notebooks"
SQL_DIR = BASE_DIR / "sql"

# File paths
SCHEMA_SQL = SQL_DIR / "schema.sql"
DEFAULT_MODEL_PATH = MODELS_DIR / "model.pkl"

# DB config
DATABASE_URL = "sqlite:///" + str(BASE_DIR / "data" / "database.db")

# Other settings
RANDOM_SEED = 42
TEST_SIZE = 0.2
