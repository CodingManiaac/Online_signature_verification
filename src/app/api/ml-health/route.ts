import { NextResponse } from 'next/server';

export const dynamic = 'force-dynamic';

const ML_SERVICE_URL = (process.env.ML_SERVICE_URL || 'http://127.0.0.1:8000').replace(/\/+$/, '');

/**
 * GET /api/ml-health
 * Diagnostic route that checks whether the Python FastAPI ML service is running.
 */
export async function GET() {
  try {
    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), 15000); // 15s timeout (accommodates Render Free wake-up)

    const res = await fetch(`${ML_SERVICE_URL}/health`, {
      method: 'GET',
      signal: controller.signal,
    });
    clearTimeout(timeoutId);

    if (res.ok) {
      const data = await res.json();
      return NextResponse.json({
        online: true,
        serviceUrl: ML_SERVICE_URL,
        ...data,
      });
    }

    return NextResponse.json({
      online: false,
      serviceUrl: ML_SERVICE_URL,
      status: `HTTP ${res.status}`,
    });
  } catch (err: any) {
    return NextResponse.json({
      online: false,
      serviceUrl: ML_SERVICE_URL,
      error: err.name === 'AbortError' ? 'Connection timed out' : 'Service unreachable',
      help: "Start the Python ML service via: 'python ml/service.py' or 'uvicorn ml.service:app --port 8000'",
    });
  }
}
