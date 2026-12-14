import { NextRequest, NextResponse } from 'next/server';
import { getSignaturesCollection } from '@/lib/mongodb';
import { RawSignature } from '@/types/signature';
import { VerificationRequest, VerificationResponse } from '@/types/verification';

const ML_SERVICE_URL = (process.env.ML_SERVICE_URL || 'http://127.0.0.1:8000').replace(/\/+$/, '');

/**
 * POST /api/verify
 * Orchestrates dynamic signature verification:
 * 1. Validates incoming query trajectory.
 * 2. Fetches enrolled reference signatures from MongoDB if not passed in payload.
 * 3. Calls the Python FastAPI ML Service (PyTorch DWSCNN + DTW).
 * 4. Returns authentic/forgery verdict, risk assessment, and behavioral analytics.
 */
export async function POST(request: NextRequest) {
  try {
    const body: VerificationRequest = await request.json();

    if (!body || typeof body !== 'object') {
      return NextResponse.json<VerificationResponse>(
        { success: false, error: 'INVALID_REQUEST', message: 'Payload must be a valid JSON object.' },
        { status: 400 }
      );
    }

    const { claimedUserId, querySignature, operationalThreshold } = body;
    let { referenceSignatures } = body;

    if (!claimedUserId || typeof claimedUserId !== 'string') {
      return NextResponse.json<VerificationResponse>(
        { success: false, error: 'MISSING_CLAIMED_USER', message: 'Missing or invalid claimedUserId.' },
        { status: 400 }
      );
    }

    if (!querySignature || !Array.isArray(querySignature.strokes) || querySignature.strokes.length === 0) {
      return NextResponse.json<VerificationResponse>(
        { success: false, error: 'INVALID_TRAJECTORY', message: 'Query signature must contain valid stroke trajectory data.' },
        { status: 400 }
      );
    }

    // Attempt to retrieve user's enrolled reference templates from MongoDB if not provided in payload
    if (!referenceSignatures || referenceSignatures.length < 3) {
      try {
        const collection = await getSignaturesCollection();
        const dbDocs = await collection
          .find(
            { userId: claimedUserId, label: { $ne: 'forged' } },
            { projection: { _id: 0 } }
          )
          .sort({ createdTimestamp: 1 })
          .limit(5)
          .toArray();

        if (dbDocs.length >= 3) {
          referenceSignatures = dbDocs as unknown as RawSignature[];
        }
      } catch (dbErr) {
        // MongoDB may be offline or empty; ML service can use its cached benchmark galleries
        console.warn('MongoDB reference template lookup skipped:', dbErr);
      }
    }

    // Call Python FastAPI ML Service
    const mlPayload = {
      claimedUserId,
      querySignature,
      referenceSignatures: referenceSignatures || null,
      operationalThreshold: operationalThreshold || null,
    };

    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), 30000); // 30s timeout (accommodates Render cold starts)

    let mlResponse: Response;
    try {
      mlResponse = await fetch(`${ML_SERVICE_URL}/verify`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(mlPayload),
        signal: controller.signal,
      });
      clearTimeout(timeoutId);
    } catch (fetchErr: any) {
      clearTimeout(timeoutId);
      console.error('Failed to communicate with ML Service:', fetchErr);

      return NextResponse.json<VerificationResponse>(
        {
          success: false,
          error: 'ML_SERVICE_OFFLINE',
          message:
            "The Python ML verification service (FastAPI) is offline. Start the service by running 'python ml/service.py' (or 'uvicorn ml.service:app --port 8000') in your terminal to enable real PyTorch DWSCNN + DTW biometric verification.",
          mlEngineStatus: 'offline',
          serviceUrl: ML_SERVICE_URL,
        },
        { status: 503 }
      );
    }

    if (!mlResponse.ok) {
      const errData = await mlResponse.json().catch(() => ({}));
      return NextResponse.json<VerificationResponse>(
        {
          success: false,
          error: 'VERIFICATION_ERROR',
          message: errData.detail || `ML service returned HTTP ${mlResponse.status}`,
          mlEngineStatus: 'online',
          serviceUrl: ML_SERVICE_URL,
        },
        { status: mlResponse.status }
      );
    }

    const verificationResult = await mlResponse.json();
    return NextResponse.json<VerificationResponse>({
      success: true,
      result: verificationResult.result,
      mlEngineStatus: 'online',
    });
  } catch (err: any) {
    console.error('POST /api/verify handler exception:', err);
    return NextResponse.json<VerificationResponse>(
      {
        success: false,
        error: 'INTERNAL_SERVER_ERROR',
        message: err.message || 'An unexpected error occurred during verification processing.',
      },
      { status: 500 }
    );
  }
}
