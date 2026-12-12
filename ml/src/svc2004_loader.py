import re
import logging
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional

try:
    from config import BASE_DIR
except ImportError:
    from ..config import BASE_DIR

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

DEFAULT_SVC2004_DIR = BASE_DIR / 'data' / 'external' / 'svc2004'


class SVC2004DataLoader:
    """
    Data loader utility for SVC-2004 Task 1 Online Signature Dataset.
    
    Dataset structure:
    - 40 users (U1 to U40)
    - 40 dynamic signature TXT files per user (S1 to S40) -> 1,600 total files
    - S1 to S20: Genuine signatures executed by target user
      - S1..S10: Session 1
      - S11..S20: Session 2
    - S21 to S40: Skilled forgery signatures executed by impostors imitating target user
      - S21..S30: Session 1
      - S31..S40: Session 2
    
    TXT File Format:
    - Line 1: Total number of point samples N
    - Next N lines: X Y Timestamp ButtonState
      - ButtonState == 0: Pen touchdown / start of a new stroke
      - ButtonState == 1: Pen drag continuation
    """

    def __init__(self, dataset_dir: Optional[Path] = None):
        self.dataset_dir = Path(dataset_dir) if dataset_dir else DEFAULT_SVC2004_DIR

    def find_svc2004_files(self) -> List[Path]:
        """
        Locates all U*S*.txt or U*S*.TXT files inside dataset directory or subdirectories (e.g. Task1).
        """
        if not self.dataset_dir.exists():
            logger.warning(f"SVC-2004 directory {self.dataset_dir} does not exist.")
            return []

        # Check directly in dataset_dir or in Task1 / task1 subfolder
        search_dirs = [self.dataset_dir, self.dataset_dir / 'Task1', self.dataset_dir / 'task1']
        found_files = []

        for d in search_dirs:
            if d.exists():
                txt_files = list(d.glob('U*S*.txt')) + list(d.glob('U*S*.TXT'))
                if txt_files:
                    found_files.extend(txt_files)
                    break

        # Remove duplicate paths if any
        unique_files = sorted(list(set(found_files)))
        logger.info(f"Found {len(unique_files)} SVC-2004 signature TXT file(s).")
        return unique_files

    def parse_txt_file(self, filepath: Path) -> Optional[Dict[str, Any]]:
        """
        Parses an individual SVC-2004 TXT signature trajectory file into project RawSignature format.
        """
        filename = filepath.name
        match = re.match(r'U(\d+)S(\d+)\.(txt|TXT)$', filename, re.IGNORECASE)
        if not match:
            logger.warning(f"Filename {filename} does not match expected pattern U{{user}}S{{sample}}.txt.")
            return None

        user_id_num = int(match.group(1))
        sample_id_num = int(match.group(2))

        # Identity and label mapping strictly according to SVC-2004 protocol
        claimed_user_id = f"user_{user_id_num:03d}"

        if sample_id_num <= 20:
            label = "genuine"
            forgery_type = "none"
            signer_user_id = claimed_user_id
            session = "session_1" if sample_id_num <= 10 else "session_2"
        else:
            label = "forged"
            forgery_type = "skilled"
            signer_user_id = f"impostor_s{sample_id_num}_for_{claimed_user_id}"
            session = "session_1" if sample_id_num <= 30 else "session_2"

        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                lines = [line.strip() for line in f if line.strip()]

            if not lines:
                logger.warning(f"File {filepath} is empty.")
                return None

            # Line 1 is point count N
            header_count = int(lines[0])
            point_lines = lines[1:]

            if len(point_lines) != header_count:
                logger.debug(f"File {filename}: header count {header_count} differs from line count {len(point_lines)}.")

            strokes: List[Dict[str, Any]] = []
            current_points: List[Dict[str, Any]] = []
            current_stroke_id = 0

            for line in point_lines:
                parts = line.split()
                if len(parts) < 4:
                    continue

                x = float(parts[0])
                y = float(parts[1])
                t = float(parts[2])
                button_state = int(parts[3])

                # button_state == 0 indicates start of a new pen-down stroke
                if button_state == 0 and current_points:
                    # Finalize previous stroke
                    stroke_start_t = current_points[0]['timestamp']
                    stroke_end_t = current_points[-1]['timestamp']
                    strokes.append({
                        "strokeId": current_stroke_id,
                        "startTime": stroke_start_t,
                        "endTime": stroke_end_t,
                        "points": current_points
                    })
                    current_stroke_id += 1
                    current_points = []

                pt = {
                    "x": x,
                    "y": y,
                    "timestamp": t,
                    "strokeId": current_stroke_id,
                }
                current_points.append(pt)

            # Finalize last stroke
            if current_points:
                stroke_start_t = current_points[0]['timestamp']
                stroke_end_t = current_points[-1]['timestamp']
                strokes.append({
                    "strokeId": current_stroke_id,
                    "startTime": stroke_start_t,
                    "endTime": stroke_end_t,
                    "points": current_points
                })

            if not strokes:
                logger.warning(f"No valid strokes parsed from {filename}.")
                return None

            total_points = sum(len(s['points']) for s in strokes)
            first_point_t = strokes[0]['points'][0]['timestamp']
            last_stroke = strokes[-1]
            last_point_t = last_stroke['points'][-1]['timestamp']
            duration_ms = max(0.0, float(last_point_t - first_point_t))

            signature_id = f"svc2004_U{user_id_num:03d}_S{sample_id_num:03d}"

            raw_record = {
                "signatureId": signature_id,
                "userId": claimed_user_id,
                "claimedUserId": claimed_user_id,
                "signerUserId": signer_user_id,
                "label": label,
                "forgeryType": forgery_type,
                "collectionSession": session,
                "deviceType": "stylus",  # WACOM digitizer pen tablet
                "totalPoints": total_points,
                "durationMs": duration_ms,
                "createdTimestamp": 0,
                "strokes": strokes,
                "metadata": {
                    "dataset": "SVC-2004 Task 1",
                    "sourceFile": filename,
                    "userIdNum": user_id_num,
                    "sampleIdNum": sample_id_num,
                }
            }

            return raw_record

        except Exception as e:
            logger.error(f"Failed parsing file {filepath}: {e}")
            return None

    def load_dataset(self) -> List[Dict[str, Any]]:
        """
        Loads and parses all SVC-2004 TXT signature files into raw signature dictionary records.
        """
        files = self.find_svc2004_files()
        records = []
        failed_count = 0

        for filepath in files:
            rec = self.parse_txt_file(filepath)
            if rec:
                records.append(rec)
            else:
                failed_count += 1

        logger.info(f"Successfully loaded {len(records)} SVC-2004 signature record(s) ({failed_count} failed).")
        return records
