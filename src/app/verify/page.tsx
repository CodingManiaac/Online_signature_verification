'use client';

import React, { useState, useEffect, useCallback } from 'react';
import { PageContainer } from '@/components/PageContainer';
import { SignaturePad } from '@/components/SignaturePad';
import { SignaturePreviewCanvas } from '@/components/SignaturePreviewCanvas';
import { RawSignature, DeviceType } from '@/types/signature';
import {
  VerificationResult,
  VerificationResponse,
  RiskLevel,
} from '@/types/verification';
import {
  ShieldCheck,
  ShieldAlert,
  AlertTriangle,
  CheckCircle2,
  XCircle,
  Activity,
  Cpu,
  Layers,
  Clock,
  Sparkles,
  RefreshCw,
  Sliders,
  ChevronDown,
  ChevronUp,
  Info,
  ExternalLink,
  Code2,
  Eye,
  FileCheck2,
  Terminal,
} from 'lucide-react';

export default function VerifyPage() {
  // Verification Target & Mode State
  const [claimedUserId, setClaimedUserId] = useState<string>('user_001');
  const [testMode, setTestMode] = useState<'genuine' | 'skilled' | 'random'>('genuine');
  const [operationalThreshold, setOperationalThreshold] = useState<number>(0.7712);

  // Capture & Verification Execution State
  const [querySignature, setQuerySignature] = useState<RawSignature | null>(null);
  const [isVerifying, setIsVerifying] = useState<boolean>(false);
  const [verificationResult, setVerificationResult] = useState<VerificationResult | null>(null);
  const [verificationError, setVerificationError] = useState<string | null>(null);
  const [showJsonDebug, setShowJsonDebug] = useState<boolean>(false);

  // ML Service Health State
  const [mlHealth, setMlHealth] = useState<{
    online: boolean;
    device?: string;
    checkpointLoaded?: boolean;
    checkpointName?: string;
    enrolledUsersCount?: number;
    serviceUrl?: string;
    error?: string;
  } | null>(null);
  const [isCheckingHealth, setIsCheckingHealth] = useState<boolean>(false);

  /**
   * Diagnostic probe to verify whether Python FastAPI ML service is running
   */
  const checkMlHealth = useCallback(async () => {
    setIsCheckingHealth(true);
    try {
      const res = await fetch('/api/ml-health');
      if (res.ok) {
        const data = await res.json();
        setMlHealth(data);
      } else {
        setMlHealth({ online: false, error: `HTTP ${res.status}` });
      }
    } catch (err: any) {
      setMlHealth({ online: false, error: err.message });
    } finally {
      setIsCheckingHealth(false);
    }
  }, []);

  useEffect(() => {
    checkMlHealth();
  }, [checkMlHealth]);

  /**
   * Signature Pad completion callback
   */
  const handleSignatureCapture = (sig: RawSignature) => {
    setQuerySignature(sig);
    setVerificationResult(null);
    setVerificationError(null);
  };

  /**
   * Trigger Dynamic Biometric Verification against PyTorch DWSCNN + DTW Engine
   */
  const handleExecuteVerification = async () => {
    if (!querySignature) return;

    setIsVerifying(true);
    setVerificationError(null);

    try {
      const response = await fetch('/api/verify', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          claimedUserId,
          querySignature,
          operationalThreshold,
        }),
      });

      const data: VerificationResponse = await response.json();

      if (response.ok && data.success && data.result) {
        setVerificationResult(data.result);
      } else {
        setVerificationError(
          data.message || data.error || 'Verification request was not accepted by the ML service.'
        );
      }
    } catch (err: any) {
      setVerificationError(err.message || 'Network communication error contacting verification endpoint.');
    } finally {
      setIsVerifying(false);
    }
  };

  /**
   * Color formatting for risk badges
   */
  const getRiskBadgeDetails = (level: RiskLevel) => {
    switch (level) {
      case 'LOW':
        return {
          bg: 'bg-emerald-50 text-emerald-700 border-emerald-200',
          dot: 'bg-emerald-500',
          label: 'Low Risk — Authentic Concordance',
        };
      case 'MEDIUM':
        return {
          bg: 'bg-amber-50 text-amber-700 border-amber-200',
          dot: 'bg-amber-500',
          label: 'Medium Risk — Acceptable Natural Variance',
        };
      case 'HIGH':
        return {
          bg: 'bg-orange-50 text-orange-700 border-orange-200',
          dot: 'bg-orange-500',
          label: 'High Risk — Probable Skilled Forgery',
        };
      case 'CRITICAL':
        return {
          bg: 'bg-rose-50 text-rose-700 border-rose-200',
          dot: 'bg-rose-500',
          label: 'Critical Risk — Definite Impostor Attack',
        };
      default:
        return {
          bg: 'bg-slate-50 text-slate-700 border-slate-200',
          dot: 'bg-slate-400',
          label: 'Unassessed',
        };
    }
  };

  return (
    <PageContainer
      title="Dynamic Signature Verification & Risk Analytics"
      subtitle="Interactive verification console testing dynamic trajectories against the PyTorch Siamese DWSCNN model and Sakoe-Chiba kinematic DTW alignment."
      targetPhase="Phase 5 — Proposed Model & Siamese Architecture"
      isPlaceholder={false}
    >
      <div className="space-y-6">
        {/* ML Engine Status Bar */}
        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm flex flex-wrap items-center justify-between gap-3 text-sm">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-indigo-50 text-indigo-600">
              <Cpu className="h-5 w-5" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <span className="font-semibold text-slate-900">PyTorch ML Service:</span>
                {mlHealth?.online ? (
                  <span className="inline-flex items-center gap-1.5 rounded-full bg-emerald-50 px-2.5 py-0.5 text-xs font-medium text-emerald-700 border border-emerald-200">
                    <span className="h-1.5 w-1.5 rounded-full bg-emerald-500 animate-pulse" />
                    Online ({mlHealth.device?.toUpperCase() || 'CPU'})
                  </span>
                ) : (
                  <span className="inline-flex items-center gap-1.5 rounded-full bg-rose-50 px-2.5 py-0.5 text-xs font-medium text-rose-700 border border-rose-200">
                    <span className="h-1.5 w-1.5 rounded-full bg-rose-500" />
                    Offline ({mlHealth?.error || 'ML Service Unreachable'})
                  </span>
                )}
              </div>
              <p className="text-xs text-slate-500">
                {mlHealth?.online ? (
                  <>
                    DWSCNN Siamese Backbone • {mlHealth.enrolledUsersCount ?? 0} Pre-cached Users • Sakoe-Chiba DTW Fusion
                  </>
                ) : (
                  <>Target ML URL: <code className="font-mono text-slate-700 bg-slate-100 px-1 py-0.5 rounded">{mlHealth?.serviceUrl || 'http://127.0.0.1:8000'}</code></>
                )}
              </p>
            </div>
          </div>

          <button
            onClick={checkMlHealth}
            disabled={isCheckingHealth}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 px-3 py-1.5 text-xs font-medium text-slate-600 hover:bg-slate-50 transition-colors disabled:opacity-50"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${isCheckingHealth ? 'animate-spin' : ''}`} />
            Check Connection
          </button>
        </div>

        {/* Offline Warning Notice if ML Service is not active */}
        {mlHealth && !mlHealth.online && (
          <div className="rounded-xl border border-amber-200 bg-amber-50/70 p-4 text-sm text-amber-900 flex items-start gap-3">
            <AlertTriangle className="h-5 w-5 text-amber-600 mt-0.5 flex-shrink-0" />
            <div className="space-y-1">
              <p className="font-semibold text-amber-950">FastAPI ML Verification Engine is unreachable</p>
              <p className="text-xs text-amber-800 leading-relaxed">
                Checking <code className="font-mono">{mlHealth.serviceUrl || 'http://127.0.0.1:8000'}</code> failed ({mlHealth.error || 'Connection error'}). If running on Render Free tier, wake the Render service by visiting its <code className="font-mono">/health</code> endpoint, or verify <code className="font-mono">ML_SERVICE_URL</code> in Vercel Environment Variables. For local dev, run:
              </p>
              <div className="mt-2 flex items-center gap-2 font-mono text-xs bg-white/80 border border-amber-300 rounded-md px-3 py-1.5 text-slate-800">
                <Terminal className="h-3.5 w-3.5 text-slate-500" />
                <span>python ml/service.py</span>
              </div>
              <p className="text-[11px] text-amber-700 pt-1">
                Once the ML service is awake and reachable, click <strong>Check Connection</strong> above to activate live inference.
              </p>
            </div>
          </div>
        )}

        {/* Verification Controls Grid */}
        <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
          {/* Identity & Simulation Configuration Panel */}
          <div className="space-y-5 rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
            <div className="border-b border-slate-100 pb-3">
              <h2 className="font-semibold text-slate-900 flex items-center gap-2">
                <ShieldCheck className="h-4 w-4 text-indigo-600" />
                Verification Target
              </h2>
              <p className="text-xs text-slate-500 mt-0.5">
                Select enrolled identity to verify trajectory against
              </p>
            </div>

            {/* Claimed User Selection */}
            <div>
              <label className="block text-xs font-semibold text-slate-700 mb-1.5">
                Claimed Identity (Subject ID)
              </label>
              <div className="flex gap-2">
                <input
                  type="text"
                  value={claimedUserId}
                  onChange={(e) => setClaimedUserId(e.target.value)}
                  placeholder="e.g. user_001"
                  className="w-full rounded-lg border border-slate-200 px-3 py-2 text-sm focus:border-indigo-500 focus:outline-none focus:ring-1 focus:ring-indigo-500"
                />
              </div>
              <p className="text-[11px] text-slate-500 mt-1">
                Pre-enrolled benchmarks: <code className="font-mono text-slate-700">user_001</code> to <code className="font-mono text-slate-700">user_040</code>
              </p>
            </div>

            {/* Simulation Intent Selector */}
            <div>
              <label className="block text-xs font-semibold text-slate-700 mb-1.5">
                Test Simulation Scenario
              </label>
              <div className="grid grid-cols-3 gap-2">
                <button
                  type="button"
                  onClick={() => setTestMode('genuine')}
                  className={`px-2 py-2 rounded-lg text-xs font-medium border text-center transition-all ${
                    testMode === 'genuine'
                      ? 'border-emerald-500 bg-emerald-50 text-emerald-800 font-semibold shadow-xs'
                      : 'border-slate-200 bg-white text-slate-600 hover:bg-slate-50'
                  }`}
                >
                  Authentic Signer
                </button>
                <button
                  type="button"
                  onClick={() => setTestMode('skilled')}
                  className={`px-2 py-2 rounded-lg text-xs font-medium border text-center transition-all ${
                    testMode === 'skilled'
                      ? 'border-orange-500 bg-orange-50 text-orange-800 font-semibold shadow-xs'
                      : 'border-slate-200 bg-white text-slate-600 hover:bg-slate-50'
                  }`}
                >
                  Skilled Forgery
                </button>
                <button
                  type="button"
                  onClick={() => setTestMode('random')}
                  className={`px-2 py-2 rounded-lg text-xs font-medium border text-center transition-all ${
                    testMode === 'random'
                      ? 'border-rose-500 bg-rose-50 text-rose-800 font-semibold shadow-xs'
                      : 'border-slate-200 bg-white text-slate-600 hover:bg-slate-50'
                  }`}
                >
                  Random Impostor
                </button>
              </div>
              <p className="text-[11px] text-slate-500 mt-1.5 leading-relaxed">
                {testMode === 'genuine' && 'Signing as legitimate owner with normal natural speed and stroke flow.'}
                {testMode === 'skilled' && 'Attempting to visually trace or imitate the authentic signature shape.'}
                {testMode === 'random' && 'Signing an unrelated name or arbitrary motor pattern.'}
              </p>
            </div>

            {/* Operational Decision Threshold Slider */}
            <div>
              <div className="flex justify-between items-center text-xs font-semibold text-slate-700 mb-1.5">
                <span>Decision Threshold (τ*)</span>
                <span className="font-mono text-indigo-600">{operationalThreshold.toFixed(4)}</span>
              </div>
              <input
                type="range"
                min="0.50"
                max="1.10"
                step="0.01"
                value={operationalThreshold}
                onChange={(e) => setOperationalThreshold(parseFloat(e.target.value))}
                className="w-full accent-indigo-600"
              />
              <div className="flex justify-between text-[10px] text-slate-400 mt-1">
                <span>Strict (0.50)</span>
                <span className="text-slate-600 font-medium">Calibrated SOTA: 0.7712</span>
                <span>Lenient (1.10)</span>
              </div>
            </div>

            {/* Research Architecture Summary */}
            <div className="rounded-lg bg-slate-50 p-3 text-[11px] text-slate-600 space-y-1.5 border border-slate-200/60">
              <div className="font-semibold text-slate-800 flex items-center gap-1.5">
                <Sparkles className="h-3 w-3 text-indigo-500" />
                Multi-Modal Biometric Verification
              </div>
              <p className="leading-relaxed">
                Computes user-adaptive normalized ratio score:
              </p>
              <div className="font-mono text-[10px] bg-white p-1 rounded border border-slate-200 text-center text-slate-700">
                s(Q) = d_match(Q, R) / (μ_intra × 1.25)
              </div>
              <p className="text-[10px] text-slate-500">
                Fuses 64-D DWSCNN Deep Metric Embeddings (35%) with Sakoe-Chiba multi-channel Trajectory DTW (65%).
              </p>
            </div>
          </div>

          {/* Dynamic Signature Capture Canvas Area */}
          <div className="md:col-span-2 space-y-4">
            <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm space-y-4">
              <div className="flex items-center justify-between border-b border-slate-100 pb-3">
                <div>
                  <h3 className="font-semibold text-slate-900">Dynamic Signature Capture</h3>
                  <p className="text-xs text-slate-500">
                    Sign on the canvas below using mouse, touchscreen, or active stylus
                  </p>
                </div>
                {querySignature && (
                  <span className="inline-flex items-center gap-1 text-xs font-medium text-emerald-700 bg-emerald-50 px-2 py-1 rounded-md border border-emerald-200">
                    <FileCheck2 className="h-3.5 w-3.5" />
                    Trajectory Ready
                  </span>
                )}
              </div>

              {/* SignaturePad Component */}
              <div className="flex justify-center">
                <SignaturePad
                  onComplete={handleSignatureCapture}
                  onClear={() => {
                    setQuerySignature(null);
                    setVerificationResult(null);
                    setVerificationError(null);
                  }}
                  width={640}
                  height={240}
                  userId={claimedUserId}
                  label={testMode === 'genuine' ? 'genuine' : 'forged'}
                  forgeryType={testMode === 'skilled' ? 'skilled' : testMode === 'random' ? 'random' : 'none'}
                />
              </div>

              {/* Action Buttons */}
              <div className="flex items-center justify-between pt-2">
                <div className="text-xs text-slate-500">
                  {querySignature ? (
                    <span className="font-mono">
                      Captured: {querySignature.totalPoints} points • {querySignature.strokes.length} stroke(s) • {(querySignature.durationMs / 1000).toFixed(2)}s
                    </span>
                  ) : (
                    <span>Draw your signature above and release to capture trajectory</span>
                  )}
                </div>

                <button
                  type="button"
                  disabled={!querySignature || isVerifying}
                  onClick={handleExecuteVerification}
                  className="inline-flex items-center gap-2 rounded-lg bg-indigo-600 px-5 py-2.5 text-xs font-semibold text-white shadow-sm hover:bg-indigo-700 transition-colors disabled:opacity-40 disabled:cursor-not-allowed"
                >
                  {isVerifying ? (
                    <>
                      <RefreshCw className="h-4 w-4 animate-spin" />
                      Analyzing Dynamics...
                    </>
                  ) : (
                    <>
                      <ShieldCheck className="h-4 w-4" />
                      Verify Trajectory
                    </>
                  )}
                </button>
              </div>

              {/* Error Alert Display */}
              {verificationError && (
                <div className="rounded-lg border border-rose-200 bg-rose-50 p-3 text-xs text-rose-800 flex items-start gap-2">
                  <XCircle className="h-4 w-4 text-rose-600 mt-0.5 flex-shrink-0" />
                  <div className="space-y-1">
                    <span className="font-semibold">Verification Request Failed:</span>
                    <p>{verificationError}</p>
                  </div>
                </div>
              )}
            </div>
          </div>
        </div>

        {/* VERIFICATION RESULTS & ANALYTICS DASHBOARD */}
        {verificationResult && (
          <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm space-y-6 animate-in fade-in duration-300">
            {/* Header Banner */}
            <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-100 pb-5">
              <div className="flex items-center gap-4">
                <div
                  className={`flex h-14 w-14 items-center justify-center rounded-2xl ${
                    verificationResult.isGenuine
                      ? 'bg-emerald-50 text-emerald-600 ring-8 ring-emerald-50/50'
                      : 'bg-rose-50 text-rose-600 ring-8 ring-rose-50/50'
                  }`}
                >
                  {verificationResult.isGenuine ? (
                    <CheckCircle2 className="h-8 w-8" />
                  ) : (
                    <AlertTriangle className="h-8 w-8" />
                  )}
                </div>
                <div>
                  <div className="flex items-center gap-2.5">
                    <h2 className="text-xl font-bold tracking-tight text-slate-900">
                      {verificationResult.verdict === 'AUTHENTIC'
                        ? 'AUTHENTIC SIGNATURE ACCEPTED'
                        : 'FORGERY DETECTED & REJECTED'}
                    </h2>
                    {(() => {
                      const badge = getRiskBadgeDetails(verificationResult.riskLevel);
                      return (
                        <span
                          className={`inline-flex items-center gap-1.5 rounded-full px-3 py-1 text-xs font-semibold border ${badge.bg}`}
                        >
                          <span className={`h-2 w-2 rounded-full ${badge.dot}`} />
                          {badge.label}
                        </span>
                      );
                    })()}
                  </div>
                  <p className="text-xs text-slate-500 mt-1">
                    Subject Claimed: <strong className="text-slate-800">{verificationResult.claimedUserId}</strong> • Verification Timestamp: {new Date(verificationResult.verifiedAt).toLocaleTimeString()}
                  </p>
                </div>
              </div>

              {/* Confidence Score Pill */}
              <div className="text-right">
                <div className="text-2xl font-black text-slate-900 tracking-tight font-mono">
                  {verificationResult.confidence.toFixed(1)}%
                </div>
                <div className="text-[11px] font-medium text-slate-400 uppercase tracking-wider">
                  Decision Confidence
                </div>
              </div>
            </div>

            {/* Risk Assessment Metric Scorecard */}
            <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
              <div className="rounded-lg bg-slate-50 border border-slate-200/70 p-4 space-y-1">
                <div className="text-xs font-medium text-slate-500">Normalized Score s(Q)</div>
                <div className="text-2xl font-bold font-mono text-slate-900">
                  {verificationResult.analytics.normalizedScore.toFixed(4)}
                </div>
                <div className="text-[11px] text-slate-500">
                  Decision Threshold: <span className="font-mono font-medium text-slate-700">{verificationResult.analytics.thresholdUsed.toFixed(4)}</span>
                </div>
              </div>

              <div className="rounded-lg bg-slate-50 border border-slate-200/70 p-4 space-y-1">
                <div className="text-xs font-medium text-slate-500">DWSCNN Metric Distance</div>
                <div className="text-2xl font-bold font-mono text-slate-900">
                  {verificationResult.analytics.embeddingDistance.toFixed(4)}
                </div>
                <div className="text-[11px] text-slate-500">
                  64-D Hypersphere Euclidean
                </div>
              </div>

              <div className="rounded-lg bg-slate-50 border border-slate-200/70 p-4 space-y-1">
                <div className="text-xs font-medium text-slate-500">Kinematic DTW Distance</div>
                <div className="text-2xl font-bold font-mono text-slate-900">
                  {verificationResult.analytics.dtwDistance.toFixed(4)}
                </div>
                <div className="text-[11px] text-slate-500">
                  Sakoe-Chiba Multi-Channel
                </div>
              </div>

              <div className="rounded-lg bg-slate-50 border border-slate-200/70 p-4 space-y-1">
                <div className="text-xs font-medium text-slate-500">Motor Fluency Score</div>
                <div className="text-2xl font-bold font-mono text-slate-900">
                  {verificationResult.analytics.fluencyScore.toFixed(1)}%
                </div>
                <div className="text-[11px] text-slate-500">
                  Speed & Acceleration Continuity
                </div>
              </div>
            </div>

            {/* Score Distribution Indicator Scale */}
            <div className="space-y-1.5 rounded-lg border border-slate-200/70 p-4 bg-slate-50/50">
              <div className="flex justify-between items-center text-xs font-medium text-slate-700">
                <span>Normalized Distance Meter: s(Q) = {verificationResult.analytics.normalizedScore.toFixed(4)}</span>
                <span className="font-mono text-slate-500">
                  {verificationResult.isGenuine ? 'Accept Range (s ≤ τ*)' : 'Reject Range (s > τ*)'}
                </span>
              </div>
              <div className="relative h-4 w-full bg-slate-200 rounded-full overflow-hidden">
                {/* Accept band */}
                <div
                  className="absolute top-0 bottom-0 left-0 bg-emerald-400"
                  style={{ width: `${Math.min(100, (verificationResult.analytics.thresholdUsed / 1.5) * 100)}%` }}
                />
                {/* Current marker */}
                <div
                  className={`absolute top-0 bottom-0 w-2.5 rounded-full ${
                    verificationResult.isGenuine ? 'bg-emerald-800' : 'bg-rose-600'
                  }`}
                  style={{
                    left: `calc(${Math.min(98, (verificationResult.analytics.normalizedScore / 1.5) * 100)}% - 5px)`,
                  }}
                />
              </div>
              <div className="flex justify-between text-[10px] text-slate-400 font-mono">
                <span>0.0 (Identical)</span>
                <span>τ* = {verificationResult.analytics.thresholdUsed.toFixed(2)}</span>
                <span>1.50+ (Far Impostor)</span>
              </div>
            </div>

            {/* Behavioral Kinematic Comparison Table */}
            <div className="space-y-3">
              <h3 className="font-semibold text-slate-900 text-sm flex items-center gap-2">
                <Activity className="h-4 w-4 text-indigo-600" />
                Kinematic & Trajectory Divergence Analysis
              </h3>

              <div className="overflow-x-auto rounded-lg border border-slate-200">
                <table className="w-full text-left text-xs">
                  <thead className="bg-slate-50 border-b border-slate-200 text-slate-600 font-semibold">
                    <tr>
                      <th className="px-4 py-2.5">Kinematic Feature</th>
                      <th className="px-4 py-2.5">Query Signature</th>
                      <th className="px-4 py-2.5">Enrolled Reference Mean</th>
                      <th className="px-4 py-2.5">Ratio / Variance</th>
                      <th className="px-4 py-2.5">Behavioral Diagnostic</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 text-slate-700 font-mono text-[11px]">
                    <tr>
                      <td className="px-4 py-2.5 font-sans font-medium text-slate-900">Execution Duration</td>
                      <td className="px-4 py-2.5">{verificationResult.analytics.queryDurationMs} ms</td>
                      <td className="px-4 py-2.5">{verificationResult.analytics.referenceDurationMs} ms</td>
                      <td className="px-4 py-2.5">{verificationResult.analytics.durationRatio}x</td>
                      <td className="px-4 py-2.5 font-sans text-xs">
                        {Math.abs(verificationResult.analytics.durationRatio - 1.0) <= 0.25 ? (
                          <span className="text-emerald-700 font-medium">Natural Execution Pace</span>
                        ) : (
                          <span className="text-rose-700 font-medium">Hesitant / Unnatural Timing Drift</span>
                        )}
                      </td>
                    </tr>
                    <tr>
                      <td className="px-4 py-2.5 font-sans font-medium text-slate-900">Stroke Sequence Count</td>
                      <td className="px-4 py-2.5">{verificationResult.analytics.queryStrokeCount}</td>
                      <td className="px-4 py-2.5">{verificationResult.analytics.referenceStrokeCount}</td>
                      <td className="px-4 py-2.5">
                        {verificationResult.analytics.queryStrokeCount === verificationResult.analytics.referenceStrokeCount
                          ? 'Identical (0 diff)'
                          : `${Math.abs(verificationResult.analytics.queryStrokeCount - verificationResult.analytics.referenceStrokeCount)} diff`}
                      </td>
                      <td className="px-4 py-2.5 font-sans text-xs">
                        {verificationResult.analytics.queryStrokeCount === verificationResult.analytics.referenceStrokeCount ? (
                          <span className="text-emerald-700 font-medium">Exact Stroke Segmentation</span>
                        ) : (
                          <span className="text-amber-700 font-medium">Pen Lift Anomaly</span>
                        )}
                      </td>
                    </tr>
                    <tr>
                      <td className="px-4 py-2.5 font-sans font-medium text-slate-900">Sample Point Density</td>
                      <td className="px-4 py-2.5">{verificationResult.analytics.queryPointCount} pts</td>
                      <td className="px-4 py-2.5">{verificationResult.analytics.referencePointCount} pts</td>
                      <td className="px-4 py-2.5">
                        {(verificationResult.analytics.queryPointCount / Math.max(verificationResult.analytics.referencePointCount, 1)).toFixed(2)}x
                      </td>
                      <td className="px-4 py-2.5 font-sans text-xs">
                        Consistent Pointer Sampling Rate
                      </td>
                    </tr>
                  </tbody>
                </table>
              </div>
            </div>

            {/* Side-by-Side Trajectory Comparison */}
            <div className="space-y-3 pt-2">
              <h3 className="font-semibold text-slate-900 text-sm flex items-center gap-2">
                <Layers className="h-4 w-4 text-indigo-600" />
                Side-by-Side Trajectory Visual Comparison
              </h3>
              <p className="text-xs text-slate-500">
                Visualizing reconstructed coordinate paths between query attempt and closest enrolled reference template
              </p>

              <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                <SignaturePreviewCanvas
                  signature={querySignature}
                  width={340}
                  height={180}
                  label="Captured Query Signature Attempt"
                  strokeColor={verificationResult.isGenuine ? '#047857' : '#b91c1c'}
                />

                <SignaturePreviewCanvas
                  signature={verificationResult.closestReferenceSignature || null}
                  width={340}
                  height={180}
                  label={`Closest Enrolled Reference (${verificationResult.analytics.closestReferenceId || 'Template 1'})`}
                  strokeColor="#334155"
                />
              </div>
            </div>

            {/* Collapsible Raw JSON Inspector */}
            <div className="border-t border-slate-100 pt-4">
              <button
                type="button"
                onClick={() => setShowJsonDebug(!showJsonDebug)}
                className="flex items-center gap-1.5 text-xs font-semibold text-slate-500 hover:text-slate-800 transition-colors"
              >
                <Code2 className="h-4 w-4" />
                {showJsonDebug ? 'Hide' : 'Inspect'} Raw Biometric Verification JSON Output
                {showJsonDebug ? <ChevronUp className="h-3.5 w-3.5 ml-1" /> : <ChevronDown className="h-3.5 w-3.5 ml-1" />}
              </button>

              {showJsonDebug && (
                <pre className="mt-3 overflow-x-auto rounded-lg bg-slate-900 p-4 font-mono text-[11px] text-emerald-400 max-h-72">
                  {JSON.stringify(verificationResult, null, 2)}
                </pre>
              )}
            </div>
          </div>
        )}
      </div>
    </PageContainer>
  );
}
