import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env or root .env.local
BASE_DIR = Path(__file__).resolve().parent
ROOT_DIR = BASE_DIR.parent

# Search for .env in ml/ or .env.local in root project directory
env_path = BASE_DIR / '.env'
root_env_path = ROOT_DIR / '.env.local'

if env_path.exists():
    load_dotenv(dotenv_path=env_path)
elif root_env_path.exists():
    load_dotenv(dotenv_path=root_env_path)

# Database Configuration
MONGODB_URI = os.getenv('MONGODB_URI', '')
DATABASE_NAME = 'OnlineSignatureVerification'
COLLECTION_NAME = 'signatures'

# Preprocessing Configurable Parameters
# Note: Sequence length and feature channels are experimental parameters to be evaluated.
DEFAULT_SEQUENCE_LENGTH = int(os.getenv('DEFAULT_SEQUENCE_LENGTH', '100'))

# Feature Dimension Definitions
# Standard Features: [x_norm, y_norm, t_rel, dx, dy, dt, velocity, acceleration, direction, stroke_state] -> F = 10
# Optional Pressure Feature (+1 if present and supported) -> F = 11
FEATURE_NAMES_10 = [
    'x_norm',
    'y_norm',
    't_rel',
    'dx',
    'dy',
    'dt',
    'velocity',
    'acceleration',
    'direction',
    'stroke_state'
]

FEATURE_NAMES_11 = [
    'x_norm',
    'y_norm',
    't_rel',
    'dx',
    'dy',
    'dt',
    'velocity',
    'acceleration',
    'jerk',
    'direction',
    'stroke_state'
]

FEATURE_NAMES_STANDARD = FEATURE_NAMES_10
FEATURE_NAMES_WITH_PRESSURE = FEATURE_NAMES_STANDARD + ['pressure']

# Epsilon parameter for numerical stability (div-by-zero prevention)
EPSILON = 1e-6

# Directory paths
DATA_DIR = BASE_DIR / 'data'
RAW_DATA_DIR = DATA_DIR / 'raw'
PROCESSED_DATA_DIR = DATA_DIR / 'processed'
CHECKPOINT_DIR = BASE_DIR / 'checkpoints'

# Ensure directories exist
RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

# Phase 5 Siamese Metric Learning Hyperparameters
EMBEDDING_DIM = int(os.getenv('EMBEDDING_DIM', '64'))
DEFAULT_BATCH_SIZE = int(os.getenv('DEFAULT_BATCH_SIZE', '32'))
DEFAULT_LEARNING_RATE = float(os.getenv('DEFAULT_LEARNING_RATE', '0.001'))
DEFAULT_MARGIN = float(os.getenv('DEFAULT_MARGIN', '1.35'))
DEFAULT_EPOCHS = int(os.getenv('DEFAULT_EPOCHS', '15'))
RANDOM_SEED = int(os.getenv('RANDOM_SEED', '42'))

