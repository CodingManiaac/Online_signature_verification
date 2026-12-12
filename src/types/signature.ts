/**
 * Centralized TypeScript Domain Types for Online Signature Verification
 * 
 * DESIGN PRINCIPLE:
 * Represents raw, time-dependent signature trajectory data captured from hardware devices
 * (mouse, touch, stylus). Avoids storing derived ML features (velocity, acceleration, direction)
 * or normalized values to maintain decoupling between the capture layer and future ML pipelines.
 */

/**
 * Supported hardware input device categories for dynamic signature capture.
 */
export type DeviceType = 'mouse' | 'touch' | 'stylus' | 'unknown';

/**
 * Controlled research dataset labels.
 */
export type SignatureLabel = 'genuine' | 'forged';

/**
 * Controlled research forgery category types.
 */
export type ForgeryType = 'none' | 'random' | 'skilled';

/**
 * Single temporal sample point in an online signature trajectory.
 */
export interface SignaturePoint {
  /** Raw X coordinate relative to capture canvas origin */
  x: number;
  
  /** Raw Y coordinate relative to capture canvas origin */
  y: number;
  
  /** High-resolution timestamp (ms relative to stroke start or epoch) */
  timestamp: number;
  
  /** Identifier of the stroke sequence this point belongs to */
  strokeId: number;
  
  /** 
   * Optional normalized pressure value (0.0 to 1.0).
   * ONLY populated when hardware device actively provides pressure events (e.g. active stylus/tablet).
   * NEVER fabricated or defaulted to dummy values.
   */
  pressure?: number;
}

/**
 * A continuous pen-down stroke sequence containing multiple ordered points.
 */
export interface SignatureStroke {
  /** Unique zero-indexed identifier for this stroke sequence */
  strokeId: number;
  
  /** Chronologically ordered array of signature points captured during pen-down */
  points: SignaturePoint[];
  
  /** Timestamp when pen touchdown occurred (ms) */
  startTime: number;
  
  /** Timestamp when pen lift occurred (ms) */
  endTime: number;
}

/**
 * Complete raw online signature payload representing a single signature attempt.
 */
export interface RawSignature {
  /** Unique identifier for the raw signature record */
  signatureId: string;
  
  /** Associated user or subject identifier (Claimed Identity) */
  userId: string;
  
  /** Hardware device category used for input capture */
  deviceType: DeviceType;
  
  /** Ordered collection of stroke sequences forming the complete signature */
  strokes: SignatureStroke[];
  
  /** Total count of coordinate points across all strokes */
  totalPoints: number;
  
  /** Total duration of signature execution from first touchdown to final lift (ms) */
  durationMs: number;
  
  /** UNIX epoch timestamp when signature record was created */
  createdTimestamp: number;

  /** Phase 4 Research Collection Metadata */
  signerUserId?: string;
  claimedUserId?: string;
  label?: SignatureLabel;
  forgeryType?: ForgeryType;
  collectionSession?: string;
  
  /** Optional metadata recording environmental conditions during capture */
  metadata?: {
    canvasWidth?: number;
    canvasHeight?: number;
    userAgent?: string;
    source?: string;
  };
}

/**
 * Enum / Union for project development phases to label route status across application shell.
 */
export type DevelopmentPhase = 
  | 'Phase 0 — Project Foundation'
  | 'Phase 1 — Trajectory Data Schema & Signature Pad'
  | 'Phase 2 — Persistence Layer (MongoDB)'
  | 'Phase 3 — Temporal Feature Preprocessing'
  | 'Phase 4 — Research Dataset & Baseline Setup'
  | 'Phase 5 — Proposed Model & Siamese Architecture'
  | 'Phase 6 — Evaluation & Comparative Analysis';
