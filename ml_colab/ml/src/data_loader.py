import json
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

try:
    from pymongo import MongoClient
except ImportError:
    MongoClient = None

try:
    from config import MONGODB_URI, DATABASE_NAME, COLLECTION_NAME, RAW_DATA_DIR
except ImportError:
    from ..config import MONGODB_URI, DATABASE_NAME, COLLECTION_NAME, RAW_DATA_DIR

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

class SignatureDataLoader:
    """
    Data loader utility for retrieving raw dynamic signature trajectory documents
    from MongoDB Atlas or local JSON files.
    """

    def __init__(self, mongodb_uri: Optional[str] = None):
        self.mongodb_uri = mongodb_uri or MONGODB_URI

    def load_from_mongodb(self, user_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        Retrieves raw signature documents directly from MongoDB Atlas.
        """
        if not MongoClient:
            raise ImportError("pymongo is not installed. Please run `pip install pymongo`.")

        if not self.mongodb_uri:
            raise ValueError("MONGODB_URI is not set in environment or config.")

        logger.info("Connecting to MongoDB Atlas...")
        client = MongoClient(self.mongodb_uri)
        db = client[DATABASE_NAME]
        collection = db[COLLECTION_NAME]

        query = {}
        if user_id:
            query['userId'] = user_id

        cursor = collection.find(query, {'_id': 0})
        records = list(cursor)
        client.close()

        logger.info(f"Retrieved {len(records)} raw signature document(s) from MongoDB Atlas.")
        return records

    def load_from_local_json(self, directory: Optional[Path] = None) -> List[Dict[str, Any]]:
        """
        Loads raw signature documents from local JSON files in data/raw/.
        """
        target_dir = directory or RAW_DATA_DIR
        records = []

        if not target_dir.exists():
            logger.warning(f"Local directory {target_dir} does not exist.")
            return records

        json_files = list(target_dir.glob('*.json'))
        for filepath in json_files:
            try:
                with open(filepath, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    if isinstance(data, list):
                        records.extend(data)
                    elif isinstance(data, dict):
                        records.append(data)
            except Exception as e:
                logger.error(f"Failed to parse JSON file {filepath}: {e}")

        logger.info(f"Loaded {len(records)} raw signature document(s) from local JSON files in {target_dir}.")
        return records

    def validate_raw_record(self, record: Dict[str, Any]) -> Tuple[bool, Optional[str]]:
        """
        Validates basic schema structure of a raw signature record.
        """
        if not isinstance(record, dict):
            return False, "Record must be a dictionary object."

        required_keys = ['signatureId', 'userId', 'deviceType', 'strokes', 'totalPoints', 'durationMs']
        for key in required_keys:
            if key not in record:
                return False, f"Missing required root property: '{key}'"

        strokes = record.get('strokes', [])
        if not isinstance(strokes, list) or len(strokes) == 0:
            return False, "Record 'strokes' must be a non-empty list."

        point_count = 0
        for s_idx, stroke in enumerate(strokes):
            if not isinstance(stroke, dict):
                return False, f"Stroke at index {s_idx} is not a dictionary object."
            
            points = stroke.get('points', [])
            if not isinstance(points, list) or len(points) == 0:
                return False, f"Stroke {stroke.get('strokeId', s_idx)} has no points."

            for p_idx, pt in enumerate(points):
                if not isinstance(pt, dict):
                    return False, f"Point at stroke {s_idx}, index {p_idx} is not a dictionary."
                for p_key in ['x', 'y', 'timestamp', 'strokeId']:
                    if p_key not in pt:
                        return False, f"Point at stroke {s_idx}, index {p_idx} missing '{p_key}'"

            point_count += len(points)

        if point_count == 0:
            return False, "Record contains zero point samples."

        return True, None
