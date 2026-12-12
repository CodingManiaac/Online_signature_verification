import { RawSignature, DeviceType } from './signature';

export type RiskLevel = 'LOW' | 'MEDIUM' | 'HIGH' | 'CRITICAL';

export interface VerificationAnalytics {
  /** Raw fused match distance against nearest enrolled reference */
  matchDistance: number;

  /** Reference intra-user handwriting variability */
  intraMean: number;

  /** Calibrated inter-session effective reference variability */
  effectiveIntra: number;

  /** Normalized user-adaptive verification score s(Q) = d_match / effective_intra */
  normalizedScore: number;

  /** Operational decision threshold used (calibrated from validation benchmark) */
  thresholdUsed: number;

  /** Biometric system decision confidence percentage (0.0% to 100.0%) */
  confidence: number;

  /** 64-D DWSCNN Deep Metric Embedding Hyperspherical Euclidean distance */
  embeddingDistance: number;

  /** Sakoe-Chiba DTW multi-channel spatial-kinematic alignment distance */
  dtwDistance: number;

  /** Execution duration comparison (ms) */
  queryDurationMs: number;
  referenceDurationMs: number;
  durationRatio: number;

  /** Stroke sequence count comparison */
  queryStrokeCount: number;
  referenceStrokeCount: number;

  /** Sample point density comparison */
  queryPointCount: number;
  referencePointCount: number;

  /** Writing speed and acceleration fluency consistency score (0 - 100%) */
  fluencyScore: number;

  /** Identifier of the closest matching enrolled reference template */
  closestReferenceId?: string;

  /** Total number of reference templates in user enrollment gallery */
  enrolledTemplateCount: number;
}

export interface VerificationResult {
  /** Binary verification classification decision */
  isGenuine: boolean;

  /** Human-readable verdict string */
  verdict: 'AUTHENTIC' | 'FORGERY';

  /** Decision confidence score percentage */
  confidence: number;

  /** Security risk tier assessment */
  riskLevel: RiskLevel;

  /** Concise explanation of risk indicators */
  riskDescription: string;

  /** Target user identity claimed */
  claimedUserId: string;

  /** Unique identifier of query signature attempt */
  signatureId: string;

  /** Input device category used */
  deviceType: DeviceType;

  /** ISO 8601 timestamp of verification execution */
  verifiedAt: string;

  /** In-depth multi-modal kinematic and trajectory analytics */
  analytics: VerificationAnalytics;

  /** Enrolled reference signature template trajectories for visual comparison */
  closestReferenceSignature?: RawSignature;
}

export interface VerificationRequest {
  claimedUserId: string;
  querySignature: RawSignature;
  referenceSignatures?: RawSignature[];
  operationalThreshold?: number;
}

export interface VerificationResponse {
  success: boolean;
  result?: VerificationResult;
  error?: string;
  message?: string;
  mlEngineStatus?: 'online' | 'offline';
  serviceUrl?: string;
}
