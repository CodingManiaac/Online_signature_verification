import { DevelopmentPhase } from '@/types/signature';

export const PROJECT_METADATA = {
  title: 'Online Signature Verification System',
  shortTitle: 'OSV Research Platform',
  description: 'A dynamic trajectory-based online signature verification research application utilizing behavioral temporal analysis.',
  baselineReference: 'J. Zheng et al., "DWSCNN Online Signature Verification Algorithm Based on CAE-MV Feature Dimensionality Reduction," IEEE Access, 2024.',
  currentPhase: 'Phase 2 — Persistence Layer (MongoDB)' as DevelopmentPhase,
} as const;

export interface NavRoute {
  path: string;
  label: string;
  description: string;
  targetPhase: DevelopmentPhase;
  isImplemented: boolean;
}

export const APP_ROUTES: NavRoute[] = [
  {
    path: '/',
    label: 'Overview',
    description: 'System overview and research objectives',
    targetPhase: 'Phase 0 — Project Foundation',
    isImplemented: true,
  },
  {
    path: '/enroll',
    label: 'Signature Enrollment',
    description: 'Dynamic trajectory capture for user reference enrollment',
    targetPhase: 'Phase 1 — Trajectory Data Schema & Signature Pad',
    isImplemented: true,
  },
  {
    path: '/verify',
    label: 'Signature Verification',
    description: 'Dynamic signature verification against enrolled baseline',
    targetPhase: 'Phase 5 — Proposed Model & Siamese Architecture',
    isImplemented: true,
  },
  {
    path: '/dashboard',
    label: 'User Dashboard',
    description: 'User enrollment status and verification session history',
    targetPhase: 'Phase 2 — Persistence Layer (MongoDB)',
    isImplemented: false,
  },
  {
    path: '/history',
    label: 'Verification History',
    description: 'Log of verification attempts and behavioral data records',
    targetPhase: 'Phase 2 — Persistence Layer (MongoDB)',
    isImplemented: false,
  },
  {
    path: '/login',
    label: 'Authentication',
    description: 'User session and identity management',
    targetPhase: 'Phase 2 — Persistence Layer (MongoDB)',
    isImplemented: false,
  },
  {
    path: '/admin',
    label: 'Research Analytics',
    description: 'Model comparison and evaluation workspace',
    targetPhase: 'Phase 6 — Evaluation & Comparative Analysis',
    isImplemented: false,
  },
];
