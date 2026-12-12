'use client';

import React, { useState, useEffect, useCallback } from 'react';
import { PageContainer } from '@/components/PageContainer';
import { SignaturePad } from '@/components/SignaturePad';
import { RawSignature, SignatureLabel, ForgeryType } from '@/types/signature';
import {
  ChevronDown,
  ChevronUp,
  Code,
  CheckCircle2,
  RefreshCw,
  PenTool,
  Database,
  Loader2,
  AlertCircle,
  HardDriveUpload,
  Layers,
  FlaskConical,
  UserCheck,
  UserX,
  Calendar,
  Settings2,
} from 'lucide-react';

export default function EnrollPage() {
  const [capturedSignature, setCapturedSignature] = useState<RawSignature | null>(null);
  const [showJsonDebug, setShowJsonDebug] = useState<boolean>(false);

  // Phase 4 Research Collection Metadata State
  const [claimedUserId, setClaimedUserId] = useState<string>('user_001');
  const [signerUserId, setSignerUserId] = useState<string>('user_001');
  const [label, setLabel] = useState<SignatureLabel>('genuine');
  const [forgeryType, setForgeryType] = useState<ForgeryType>('none');
  const [collectionSession, setCollectionSession] = useState<string>('session_1');
  const [targetSamples, setTargetSamples] = useState<number>(5);

  // Phase 2 Persistence State
  const [isSaving, setIsSaving] = useState<boolean>(false);
  const [saveSuccess, setSaveSuccess] = useState<boolean>(false);
  const [saveError, setSaveError] = useState<string | null>(null);
  const [persistedSignatures, setPersistedSignatures] = useState<RawSignature[]>([]);
  const [isLoadingHistory, setIsLoadingHistory] = useState<boolean>(false);

  /**
   * Fetches persisted signatures belonging to claimed user from MongoDB Atlas
   */
  const fetchPersistedSignatures = useCallback(async () => {
    setIsLoadingHistory(true);
    try {
      const response = await fetch(`/api/signatures?userId=${encodeURIComponent(claimedUserId)}`);
      const contentType = response.headers.get('content-type');
      if (contentType && contentType.includes('application/json')) {
        const data = await response.json();
        if (response.ok && data.success) {
          setPersistedSignatures(data.signatures || []);
        }
      }
    } catch (err) {
      console.error('Failed to fetch persisted signatures:', err);
    } finally {
      setIsLoadingHistory(false);
    }
  }, [claimedUserId]);

  // Sync signerUserId and forgeryType when label changes
  const handleLabelChange = (newLabel: SignatureLabel) => {
    setLabel(newLabel);
    if (newLabel === 'genuine') {
      setForgeryType('none');
      setSignerUserId(claimedUserId);
    } else {
      if (forgeryType === 'none') {
        setForgeryType('skilled');
      }
      if (signerUserId === claimedUserId) {
        setSignerUserId('user_002');
      }
    }
  };

  // Initial fetch of user's persisted signatures on component mount or target user change
  useEffect(() => {
    fetchPersistedSignatures();
  }, [fetchPersistedSignatures]);

  /**
   * Signature Pad Completion Handler — Sends RawSignature to POST /api/signatures
   */
  const handleSignatureComplete = async (signature: RawSignature) => {
    setCapturedSignature(signature);
    setIsSaving(true);
    setSaveSuccess(false);
    setSaveError(null);

    try {
      const response = await fetch('/api/signatures', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify(signature),
      });

      const contentType = response.headers.get('content-type');
      let data: any = {};

      if (contentType && contentType.includes('application/json')) {
        data = await response.json();
      } else {
        const textResponse = await response.text();
        const cleanText = textResponse.replace(/<[^>]*>?/gm, '').trim();
        data = {
          success: false,
          error: `API returned HTTP ${response.status} (${response.statusText}): ${cleanText.substring(0, 120)}`,
        };
      }

      if (response.ok && data.success) {
        setSaveSuccess(true);
        await fetchPersistedSignatures();
      } else {
        setSaveError(data.error || `Failed to persist signature record (HTTP ${response.status}).`);
      }
    } catch (err: any) {
      setSaveError(err.message || 'Network error occurred while connecting to database API.');
    } finally {
      setIsSaving(false);
    }
  };

  /**
   * Signature Pad Clear Handler — Resets UI states
   */
  const handleClearSignature = () => {
    setCapturedSignature(null);
    setSaveSuccess(false);
    setSaveError(null);
    setShowJsonDebug(false);
  };

  // Inspect if any points in current signature contain hardware pressure values
  const hasHardwarePressure = capturedSignature?.strokes.some((stroke) =>
    stroke.points.some((point) => typeof point.pressure === 'number' && point.pressure > 0)
  );

  return (
    <PageContainer
      title="Research Signature Collection & Protocol Control"
      subtitle="Phase 4 controlled data collection: Captures genuine and forged dynamic signatures with explicit user, session, and device metadata."
    >
      {/* Research Collection Protocol Control Header */}
      <div className="mb-6 rounded-lg border border-slate-200 bg-white p-5 shadow-sm space-y-4">
        <div className="flex items-center justify-between border-b border-slate-100 pb-3">
          <div className="flex items-center space-x-2">
            <FlaskConical className="h-5 w-5 text-indigo-600" />
            <h2 className="text-sm font-bold text-slate-900 uppercase tracking-wide">
              Researcher Protocol & Dataset Collection Settings
            </h2>
          </div>
          <span className="text-xs font-mono bg-indigo-50 border border-indigo-200 text-indigo-700 px-2.5 py-1 rounded-md">
            Phase 4 Collection Active
          </span>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-5 gap-4 text-xs">
          {/* Target / Claimed User ID */}
          <div>
            <label className="block text-slate-700 font-semibold mb-1">
              Target / Claimed User ID
            </label>
            <input
              type="text"
              value={claimedUserId}
              onChange={(e) => {
                setClaimedUserId(e.target.value);
                if (label === 'genuine') setSignerUserId(e.target.value);
              }}
              className="w-full rounded-md border border-slate-300 px-3 py-1.5 font-mono text-slate-900 focus:outline-none focus:ring-2 focus:ring-slate-500"
              placeholder="e.g. user_001"
            />
          </div>

          {/* Actual Signer User ID */}
          <div>
            <label className="block text-slate-700 font-semibold mb-1">
              Actual Signer User ID
            </label>
            <input
              type="text"
              value={signerUserId}
              onChange={(e) => setSignerUserId(e.target.value)}
              className="w-full rounded-md border border-slate-300 px-3 py-1.5 font-mono text-slate-900 focus:outline-none focus:ring-2 focus:ring-slate-500"
              placeholder="e.g. user_001"
            />
          </div>

          {/* Label: Genuine vs Forged */}
          <div>
            <label className="block text-slate-700 font-semibold mb-1">
              Signature Label
            </label>
            <select
              value={label}
              onChange={(e) => handleLabelChange(e.target.value as SignatureLabel)}
              className="w-full rounded-md border border-slate-300 px-3 py-1.5 font-medium text-slate-900 focus:outline-none focus:ring-2 focus:ring-slate-500"
            >
              <option value="genuine">Genuine (Target Signer)</option>
              <option value="forged">Forged (Imitation/Random)</option>
            </select>
          </div>

          {/* Forgery Type */}
          <div>
            <label className="block text-slate-700 font-semibold mb-1">
              Forgery Type
            </label>
            <select
              value={forgeryType}
              disabled={label === 'genuine'}
              onChange={(e) => setForgeryType(e.target.value as ForgeryType)}
              className="w-full rounded-md border border-slate-300 px-3 py-1.5 font-medium text-slate-900 disabled:bg-slate-100 disabled:text-slate-400 focus:outline-none focus:ring-2 focus:ring-slate-500"
            >
              <option value="none">None (Genuine)</option>
              <option value="random">Random Forgery</option>
              <option value="skilled">Skilled Forgery</option>
            </select>
          </div>

          {/* Collection Session */}
          <div>
            <label className="block text-slate-700 font-semibold mb-1 flex items-center space-x-1">
              <Calendar className="h-3.5 w-3.5 text-slate-500" />
              <span>Collection Session</span>
            </label>
            <select
              value={collectionSession}
              onChange={(e) => setCollectionSession(e.target.value)}
              className="w-full rounded-md border border-slate-300 px-3 py-1.5 font-medium text-slate-900 focus:outline-none focus:ring-2 focus:ring-slate-500"
            >
              <option value="session_1">Session 1</option>
              <option value="session_2">Session 2</option>
              <option value="session_3">Session 3</option>
            </select>
          </div>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-8">
        {/* Left Column: Interactive Signature Pad */}
        <div className="lg:col-span-7 space-y-6">
          <div className="rounded-lg border border-slate-200 bg-white p-6 shadow-sm">
            <h2 className="text-base font-semibold text-slate-900 border-b border-slate-100 pb-3 flex items-center justify-between">
              <span className="flex items-center space-x-2">
                <PenTool className="h-4 w-4 text-slate-700" />
                <span>Controlled Signature Capture Engine</span>
              </span>
              <span className={`text-xs px-2.5 py-0.5 rounded-full border font-semibold ${
                label === 'genuine'
                  ? 'bg-emerald-50 text-emerald-700 border-emerald-200'
                  : forgeryType === 'skilled'
                  ? 'bg-amber-50 text-amber-700 border-amber-200'
                  : 'bg-rose-50 text-rose-700 border-rose-200'
              }`}>
                {label === 'genuine' ? 'Genuine Mode' : `${forgeryType.toUpperCase()} FORGERY MODE`}
              </span>
            </h2>

            <div className="mt-4">
              <p className="text-xs text-slate-600 mb-4 leading-relaxed">
                {label === 'genuine' ? (
                  <span>
                    Sign naturally as <strong>{signerUserId}</strong> for target identity <strong>{claimedUserId}</strong>.
                  </span>
                ) : (
                  <span>
                    Signer <strong>{signerUserId}</strong> is producing a <strong>{forgeryType} forgery</strong> against target identity <strong>{claimedUserId}</strong>.
                  </span>
                )}
              </p>

              <SignaturePad
                onComplete={handleSignatureComplete}
                onClear={handleClearSignature}
                width={640}
                height={260}
                userId={claimedUserId}
                claimedUserId={claimedUserId}
                signerUserId={signerUserId}
                label={label}
                forgeryType={forgeryType}
                collectionSession={collectionSession}
              />
            </div>
          </div>

          {/* Database & Data Integrity Info Box */}
          <div className="rounded-lg border border-slate-200 bg-slate-50 p-5 text-xs text-slate-600 space-y-2">
            <h3 className="font-semibold text-slate-900 flex items-center space-x-1.5 text-xs">
              <Database className="h-4 w-4 text-slate-600" />
              <span>Phase 4 Research Dataset Metadata Rules</span>
            </h3>
            <ul className="list-disc list-inside space-y-1 text-slate-600 pl-1">
              <li>Raw point trajectory arrays (x, y, t, strokeId, pressure) remain un-rasterized and untouched.</li>
              <li>Research attributes (<code>signerUserId</code>, <code>claimedUserId</code>, <code>label</code>, <code>forgeryType</code>, <code>collectionSession</code>) are recorded alongside raw signatures.</li>
              <li>Signer vs. Claimed distinction is maintained explicitly without relying on similarity heuristics.</li>
            </ul>
          </div>
        </div>

        {/* Right Column: MongoDB Persistence Status & Round-Trip Inspector */}
        <div className="lg:col-span-5 space-y-6">
          {capturedSignature ? (
            <div className="rounded-lg border border-slate-200 bg-white p-6 shadow-sm space-y-5">
              {/* Persistence Status Banner */}
              <div className="border-b border-slate-100 pb-3">
                {isSaving && (
                  <div className="flex items-center space-x-2 text-blue-700 bg-blue-50 border border-blue-200 rounded-md p-3 text-xs font-medium">
                    <Loader2 className="h-4 w-4 animate-spin shrink-0" />
                    <span>Persisting raw signature payload with research metadata...</span>
                  </div>
                )}

                {saveSuccess && (
                  <div className="flex items-center justify-between bg-emerald-50 border border-emerald-200 rounded-md p-3 text-xs">
                    <div className="flex items-center space-x-2 text-emerald-800 font-medium">
                      <CheckCircle2 className="h-4 w-4 text-emerald-600 shrink-0" />
                      <span>Saved successfully with Phase 4 metadata!</span>
                    </div>
                    <span className="font-mono text-[10px] text-emerald-700 bg-emerald-100 px-2 py-0.5 rounded">
                      Metadata Verified
                    </span>
                  </div>
                )}

                {saveError && (
                  <div className="flex items-center space-x-2 text-red-700 bg-red-50 border border-red-200 rounded-md p-3 text-xs font-medium">
                    <AlertCircle className="h-4 w-4 shrink-0 text-red-600" />
                    <span>Save failed: {saveError}</span>
                  </div>
                )}
              </div>

              {/* Dynamic Summary Cards */}
              <div className="grid grid-cols-2 gap-3 text-xs">
                <div className="rounded-md border border-slate-200 bg-slate-50 p-3">
                  <div className="text-slate-500 text-[10px] font-mono">Label & Type</div>
                  <div className="font-bold text-slate-900 mt-0.5 capitalize">
                    {capturedSignature.label} ({capturedSignature.forgeryType})
                  </div>
                </div>

                <div className="rounded-md border border-slate-200 bg-slate-50 p-3">
                  <div className="text-slate-500 text-[10px] font-mono">Session</div>
                  <div className="font-bold text-slate-900 mt-0.5">
                    {capturedSignature.collectionSession}
                  </div>
                </div>

                <div className="rounded-md border border-slate-200 bg-slate-50 p-3">
                  <div className="text-slate-500 text-[10px] font-mono">Device Input</div>
                  <div className="font-bold text-slate-900 mt-0.5 capitalize">
                    {capturedSignature.deviceType}
                  </div>
                </div>

                <div className="rounded-md border border-slate-200 bg-slate-50 p-3">
                  <div className="text-slate-500 text-[10px] font-mono">Total Points / Duration</div>
                  <div className="font-bold text-slate-900 mt-0.5">
                    {capturedSignature.totalPoints} pts / {(capturedSignature.durationMs / 1000).toFixed(2)}s
                  </div>
                </div>
              </div>

              {/* Technical Property Checklist */}
              <div className="rounded-md border border-slate-200 bg-slate-50/50 p-3 space-y-1.5 text-xs">
                <div className="flex justify-between items-center text-slate-600">
                  <span>Signature ID:</span>
                  <span className="font-mono text-[11px] text-slate-900 font-medium">{capturedSignature.signatureId}</span>
                </div>
                <div className="flex justify-between items-center text-slate-600">
                  <span>Target / Claimed User:</span>
                  <span className="font-mono text-[11px] text-slate-900 font-bold">{capturedSignature.claimedUserId}</span>
                </div>
                <div className="flex justify-between items-center text-slate-600">
                  <span>Actual Signer:</span>
                  <span className="font-mono text-[11px] text-slate-900 font-bold">{capturedSignature.signerUserId}</span>
                </div>
                <div className="flex justify-between items-center text-slate-600">
                  <span>Hardware Pressure:</span>
                  <span className={`font-mono text-[11px] font-bold ${hasHardwarePressure ? 'text-purple-700' : 'text-slate-500'}`}>
                    {hasHardwarePressure ? 'Recorded (Stylus Data)' : 'Omitted (Not Hardware Provided)'}
                  </span>
                </div>
              </div>

              {/* Collapsible JSON Debug Inspector */}
              <div className="border-t border-slate-100 pt-3">
                <button
                  type="button"
                  onClick={() => setShowJsonDebug(!showJsonDebug)}
                  className="w-full flex items-center justify-between text-xs font-semibold text-slate-700 hover:text-slate-900 bg-slate-100 hover:bg-slate-200/70 p-2.5 rounded-md transition-colors"
                >
                  <span className="flex items-center space-x-1.5 font-mono">
                    <Code className="h-3.5 w-3.5" />
                    <span>Raw JSON Trajectory & Metadata</span>
                  </span>
                  {showJsonDebug ? <ChevronUp className="h-4 w-4" /> : <ChevronDown className="h-4 w-4" />}
                </button>

                {showJsonDebug && (
                  <div className="mt-3 rounded-md bg-slate-950 p-3 overflow-x-auto text-[11px] font-mono text-emerald-400 max-h-72 border border-slate-800 shadow-inner">
                    <pre>{JSON.stringify(capturedSignature, null, 2)}</pre>
                  </div>
                )}
              </div>

              {/* Action: Re-enroll */}
              <div className="pt-2">
                <button
                  type="button"
                  onClick={handleClearSignature}
                  className="w-full inline-flex items-center justify-center space-x-2 rounded-md border border-slate-300 bg-white px-4 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50 transition-colors"
                >
                  <RefreshCw className="h-3.5 w-3.5 text-slate-500" />
                  <span>Capture Another Signature</span>
                </button>
              </div>
            </div>
          ) : (
            <div className="rounded-lg border border-dashed border-slate-300 bg-white p-8 text-center text-slate-500 space-y-3">
              <div className="mx-auto flex h-10 w-10 items-center justify-center rounded-full bg-slate-100 text-slate-400">
                <HardDriveUpload className="h-5 w-5" />
              </div>
              <h3 className="font-semibold text-slate-900 text-sm">
                No Active Signature Captured
              </h3>
              <p className="text-xs text-slate-500 leading-relaxed max-w-xs mx-auto">
                Select metadata parameters in the top panel, sign inside the canvas, and click <strong>"Complete Signature"</strong>.
              </p>
            </div>
          )}

          {/* Persisted Signatures History List */}
          <div className="rounded-lg border border-slate-200 bg-white p-6 shadow-sm space-y-4">
            <div className="flex items-center justify-between border-b border-slate-100 pb-3">
              <div className="flex items-center space-x-2">
                <Layers className="h-4 w-4 text-slate-700" />
                <h3 className="font-semibold text-slate-900 text-sm">
                  MongoDB Records for {claimedUserId}
                </h3>
              </div>
              <span className="rounded-full bg-slate-100 text-slate-700 font-mono text-xs px-2.5 py-0.5 border border-slate-200">
                {persistedSignatures.length} Records
              </span>
            </div>

            {isLoadingHistory ? (
              <div className="flex items-center justify-center py-6 text-xs text-slate-500 space-x-2">
                <Loader2 className="h-4 w-4 animate-spin text-slate-400" />
                <span>Querying MongoDB Atlas...</span>
              </div>
            ) : persistedSignatures.length > 0 ? (
              <div className="space-y-2.5 max-h-60 overflow-y-auto pr-1">
                {persistedSignatures.map((sig) => (
                  <div
                    key={sig.signatureId}
                    className="rounded-md border border-slate-200 bg-slate-50/70 p-3 text-xs space-y-1 hover:bg-slate-100/70 transition-colors"
                  >
                    <div className="flex items-center justify-between font-mono font-medium text-slate-900 text-[11px]">
                      <span className="truncate max-w-[180px]">{sig.signatureId}</span>
                      <span className={`capitalize font-bold px-1.5 py-0.5 rounded border text-[10px] ${
                        (sig.label || 'genuine') === 'genuine'
                          ? 'bg-emerald-50 text-emerald-700 border-emerald-200'
                          : 'bg-rose-50 text-rose-700 border-rose-200'
                      }`}>
                        {sig.label || 'genuine'} ({sig.forgeryType || 'none'})
                      </span>
                    </div>
                    <div className="flex items-center justify-between text-slate-500 text-[11px]">
                      <span>Signer: <strong className="text-slate-800">{sig.signerUserId || sig.userId}</strong> | Device: <strong className="text-slate-800">{sig.deviceType}</strong></span>
                      <span>{sig.collectionSession || 'session_1'}</span>
                    </div>
                  </div>
                ))}
              </div>
            ) : (
              <div className="text-center py-6 text-xs text-slate-400">
                No signatures stored in MongoDB Atlas yet for <code>{claimedUserId}</code>.
              </div>
            )}
          </div>
        </div>
      </div>
    </PageContainer>
  );
}

