import logging
from dataclasses import dataclass, asdict
from typing import List, Dict, Any, Tuple, Optional, Set

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

VALID_LABELS = {'genuine', 'forged'}
VALID_FORGERY_TYPES = {'none', 'random', 'skilled'}
VALID_DEVICE_TYPES = {'mouse', 'touch', 'stylus', 'unknown'}

@dataclass
class ResearchMetadata:
    """
    Research metadata record representing a signature's collection context
    without mutating the underlying raw trajectory array.
    """
    signatureId: str
    signerUserId: str
    claimedUserId: str
    label: str
    forgeryType: str
    collectionSession: str
    deviceType: str
    createdTimestamp: int

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_raw_record(cls, record: Dict[str, Any]) -> 'ResearchMetadata':
        """
        Extracts research metadata attributes from a raw MongoDB signature record,
        supplying safe research defaults if optional fields are absent.
        """
        signature_id = record.get('signatureId', '')
        raw_user_id = record.get('userId', 'unknown_user')

        # Signer vs. Claimed Identity resolution
        claimed_user_id = record.get('claimedUserId') or raw_user_id
        signer_user_id = record.get('signerUserId') or raw_user_id

        # Research Label resolution
        label = record.get('label', 'genuine').lower()
        if label not in VALID_LABELS:
            logger.warning(f"Unrecognized label '{label}' on signature {signature_id}. Defaulting to 'genuine'.")
            label = 'genuine'

        # Forgery Type resolution
        forgery_type = record.get('forgeryType', 'none' if label == 'genuine' else 'skilled').lower()
        if forgery_type not in VALID_FORGERY_TYPES:
            logger.warning(f"Unrecognized forgeryType '{forgery_type}' on signature {signature_id}. Defaulting to 'none'.")
            forgery_type = 'none' if label == 'genuine' else 'skilled'

        # Device & Session resolution
        device_type = record.get('deviceType', 'unknown').lower()
        if device_type not in VALID_DEVICE_TYPES:
            device_type = 'unknown'

        collection_session = record.get('collectionSession', 'session_1')
        created_timestamp = record.get('createdTimestamp', 0)

        return cls(
            signatureId=signature_id,
            signerUserId=signer_user_id,
            claimedUserId=claimed_user_id,
            label=label,
            forgeryType=forgery_type,
            collectionSession=collection_session,
            deviceType=device_type,
            createdTimestamp=created_timestamp,
        )


class ResearchManifest:
    """
    Research dataset manifest and audit utility.
    """

    def __init__(self, entries: List[ResearchMetadata]):
        self.entries = entries

    @classmethod
    def from_records(cls, records: List[Dict[str, Any]]) -> 'ResearchManifest':
        entries = [ResearchMetadata.from_raw_record(r) for r in records]
        return cls(entries)

    def audit(self) -> Dict[str, Any]:
        """
        Audits dataset integrity, checking for duplicate IDs, label consistency,
        user identity relationships, and data sufficiency.
        """
        total_signatures = len(self.entries)
        signature_ids: Set[str] = set()
        duplicate_ids: List[str] = []
        missing_labels = 0

        unique_signers: Set[str] = set()
        unique_claimed: Set[str] = set()
        
        genuine_count = 0
        forged_count = 0
        random_forgery_count = 0
        skilled_forgery_count = 0

        device_dist: Dict[str, int] = {}
        session_dist: Dict[str, int] = {}
        signatures_per_user: Dict[str, int] = {}
        signatures_per_session: Dict[str, int] = {}

        warnings: List[str] = []

        for entry in self.entries:
            # Duplicate ID check
            if entry.signatureId in signature_ids:
                duplicate_ids.append(entry.signatureId)
            else:
                signature_ids.add(entry.signatureId)

            if not entry.signatureId:
                missing_labels += 1

            unique_signers.add(entry.signerUserId)
            unique_claimed.add(entry.claimedUserId)

            # Label counts
            if entry.label == 'genuine':
                genuine_count += 1
                if entry.signerUserId != entry.claimedUserId:
                    warnings.append(
                        f"Signature {entry.signatureId} marked 'genuine' but signer ({entry.signerUserId}) != claimed ({entry.claimedUserId})."
                    )
                if entry.forgeryType != 'none':
                    warnings.append(
                        f"Signature {entry.signatureId} marked 'genuine' but has forgeryType '{entry.forgeryType}'."
                    )
            elif entry.label == 'forged':
                forged_count += 1
                if entry.forgeryType == 'random':
                    random_forgery_count += 1
                elif entry.forgeryType == 'skilled':
                    skilled_forgery_count += 1
                
                if entry.signerUserId == entry.claimedUserId:
                    warnings.append(
                        f"Signature {entry.signatureId} marked 'forged' but signer ({entry.signerUserId}) == claimed ({entry.claimedUserId})."
                    )

            # Distribution tracking
            device_dist[entry.deviceType] = device_dist.get(entry.deviceType, 0) + 1
            session_dist[entry.collectionSession] = session_dist.get(entry.collectionSession, 0) + 1
            signatures_per_user[entry.claimedUserId] = signatures_per_user.get(entry.claimedUserId, 0) + 1
            signatures_per_session[entry.collectionSession] = signatures_per_session.get(entry.collectionSession, 0) + 1

        # Insufficient data warning check
        if total_signatures < 10 or len(unique_claimed) < 3:
            warnings.append(
                f"CURRENT DATA LIMITATION: Dataset contains only {total_signatures} signature(s) across {len(unique_claimed)} user(s). Treat as development data only."
            )

        if duplicate_ids:
            warnings.append(f"Found {len(duplicate_ids)} duplicate signature ID(s): {duplicate_ids}")

        return {
            "total_signatures": total_signatures,
            "unique_signers": len(unique_signers),
            "unique_claimed_identities": len(unique_claimed),
            "genuine_count": genuine_count,
            "forged_count": forged_count,
            "random_forgery_count": random_forgery_count,
            "skilled_forgery_count": skilled_forgery_count,
            "device_distribution": device_dist,
            "session_distribution": session_dist,
            "signatures_per_user": signatures_per_user,
            "signatures_per_session": signatures_per_session,
            "missing_labels": missing_labels,
            "duplicate_ids": duplicate_ids,
            "leakage_warnings": warnings,
        }
