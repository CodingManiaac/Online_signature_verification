import { NextRequest, NextResponse } from 'next/server';
import { getSignaturesCollection } from '@/lib/mongodb';
import { RawSignature, DeviceType, SignatureLabel, ForgeryType } from '@/types/signature';

const VALID_DEVICE_TYPES: DeviceType[] = ['mouse', 'touch', 'stylus', 'unknown'];
const VALID_LABELS: SignatureLabel[] = ['genuine', 'forged'];
const VALID_FORGERY_TYPES: ForgeryType[] = ['none', 'random', 'skilled'];

/**
 * Validates incoming RawSignature payload for structural and domain integrity
 */
function validateRawSignature(data: any): { isValid: boolean; errorMessage?: string } {
  if (!data || typeof data !== 'object') {
    return { isValid: false, errorMessage: 'Payload must be a valid JSON object' };
  }

  if (!data.signatureId || typeof data.signatureId !== 'string') {
    return { isValid: false, errorMessage: 'Missing or invalid signatureId' };
  }

  if (!data.userId || typeof data.userId !== 'string') {
    return { isValid: false, errorMessage: 'Missing or invalid userId' };
  }

  if (!data.deviceType || !VALID_DEVICE_TYPES.includes(data.deviceType)) {
    return { isValid: false, errorMessage: `Invalid deviceType. Must be one of: ${VALID_DEVICE_TYPES.join(', ')}` };
  }

  // Phase 4 Controlled Research Metadata Validations (Optional)
  if (data.label && !VALID_LABELS.includes(data.label)) {
    return { isValid: false, errorMessage: `Invalid label. Must be one of: ${VALID_LABELS.join(', ')}` };
  }

  if (data.forgeryType && !VALID_FORGERY_TYPES.includes(data.forgeryType)) {
    return { isValid: false, errorMessage: `Invalid forgeryType. Must be one of: ${VALID_FORGERY_TYPES.join(', ')}` };
  }

  if (!Array.isArray(data.strokes) || data.strokes.length === 0) {
    return { isValid: false, errorMessage: 'Signature must contain at least one stroke sequence' };
  }

  let calculatedPointsCount = 0;

  for (let i = 0; i < data.strokes.length; i++) {
    const stroke = data.strokes[i];
    if (!stroke || typeof stroke !== 'object') {
      return { isValid: false, errorMessage: `Invalid stroke structure at index ${i}` };
    }

    if (typeof stroke.strokeId !== 'number') {
      return { isValid: false, errorMessage: `Missing or invalid strokeId at index ${i}` };
    }

    if (!Array.isArray(stroke.points) || stroke.points.length === 0) {
      return { isValid: false, errorMessage: `Stroke ${stroke.strokeId} must contain at least one point` };
    }

    for (let j = 0; j < stroke.points.length; j++) {
      const pt = stroke.points[j];
      if (
        !pt ||
        typeof pt.x !== 'number' ||
        typeof pt.y !== 'number' ||
        typeof pt.timestamp !== 'number' ||
        typeof pt.strokeId !== 'number'
      ) {
        return { isValid: false, errorMessage: `Invalid point structure at stroke ${stroke.strokeId}, point index ${j}` };
      }

      // Pressure validation: Optional, but if present must be a valid number
      if (pt.pressure !== undefined && (typeof pt.pressure !== 'number' || pt.pressure < 0 || pt.pressure > 1)) {
        return { isValid: false, errorMessage: `Invalid pressure value at stroke ${stroke.strokeId}, point index ${j}` };
      }
    }

    calculatedPointsCount += stroke.points.length;
  }

  if (typeof data.totalPoints !== 'number' || data.totalPoints <= 0) {
    return { isValid: false, errorMessage: 'totalPoints must be a positive integer' };
  }

  if (typeof data.durationMs !== 'number' || data.durationMs < 0) {
    return { isValid: false, errorMessage: 'durationMs must be a non-negative number' };
  }

  return { isValid: true };
}

/**
 * POST /api/signatures — Persists a raw signature trajectory record to MongoDB Atlas
 */
export async function POST(request: NextRequest) {
  try {
    const body = await request.json();

    // 1. Strict Validation
    const validation = validateRawSignature(body);
    if (!validation.isValid) {
      return NextResponse.json(
        { success: false, error: validation.errorMessage },
        { status: 400 }
      );
    }

    const rawSignature: RawSignature = body;

    // Default research metadata fields if unspecified
    if (!rawSignature.claimedUserId) {
      rawSignature.claimedUserId = rawSignature.userId;
    }
    if (!rawSignature.signerUserId) {
      rawSignature.signerUserId = rawSignature.userId;
    }

    // 2. Obtain MongoDB collection with indexed signatureId & userId
    const collection = await getSignaturesCollection();

    // 3. Persist to MongoDB Atlas
    await collection.insertOne(rawSignature);

    return NextResponse.json(
      {
        success: true,
        message: 'Raw signature persisted successfully to MongoDB Atlas',
        signatureId: rawSignature.signatureId,
        userId: rawSignature.userId,
        totalPoints: rawSignature.totalPoints,
        strokesCount: rawSignature.strokes.length,
      },
      { status: 201 }
    );
  } catch (error: any) {
    // Check for MongoDB unique index violation (code 11000)
    if (error.code === 11000) {
      return NextResponse.json(
        { success: false, error: 'Signature record with this signatureId already exists' },
        { status: 409 }
      );
    }

    console.error('MongoDB Atlas Persistence Error:', error);
    return NextResponse.json(
      { success: false, error: 'Failed to persist signature record to database' },
      { status: 500 }
    );
  }
}

/**
 * GET /api/signatures?userId=user_demo_temp — Retrieves persisted signatures for a user
 */
export async function GET(request: NextRequest) {
  try {
    const { searchParams } = new URL(request.url);
    const userId = searchParams.get('userId');
    const query: any = {};
    if (userId) {
      query.userId = userId;
    }

    const collection = await getSignaturesCollection();

    // Query MongoDB Atlas for user's signature records, newest first
    const signatures = await collection
      .find(query, { projection: { _id: 0 } })
      .sort({ createdTimestamp: -1 })
      .toArray();

    return NextResponse.json(
      {
        success: true,
        count: signatures.length,
        signatures,
      },
      { status: 200 }
    );
  } catch (error: any) {
    console.error('MongoDB Atlas Fetch Error:', error);
    return NextResponse.json(
      { success: false, error: 'Failed to retrieve signature records from database' },
      { status: 500 }
    );
  }
}
