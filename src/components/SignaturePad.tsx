'use client';

import React, { useRef, useState, useEffect, useCallback } from 'react';
import { DeviceType, SignaturePoint, SignatureStroke, RawSignature, SignatureLabel, ForgeryType } from '@/types/signature';
import { RefreshCw, CheckCircle, AlertCircle, PenTool, MousePointer, Touchpad, HelpCircle } from 'lucide-react';

export interface SignaturePadProps {
  /** Callback emitted when user completes a valid signature */
  onComplete: (signature: RawSignature) => void;
  
  /** Optional callback emitted when signature pad is cleared */
  onClear?: () => void;
  
  /** Canvas width in logical pixels (default: 600) */
  width?: number;
  
  /** Canvas height in logical pixels (default: 250) */
  height?: number;
  
  /** Additional container CSS classes */
  className?: string;

  /** Phase 4 Research Collection Attributes */
  userId?: string;
  signerUserId?: string;
  claimedUserId?: string;
  label?: SignatureLabel;
  forgeryType?: ForgeryType;
  collectionSession?: string;
}

/**
 * Maps standard browser PointerEvent.pointerType to project DeviceType
 */
function mapPointerTypeToDevice(pointerType: string): DeviceType {
  switch (pointerType.toLowerCase()) {
    case 'mouse':
      return 'mouse';
    case 'touch':
      return 'touch';
    case 'pen':
      return 'stylus';
    default:
      return 'unknown';
  }
}

export const SignaturePad: React.FC<SignaturePadProps> = ({
  onComplete,
  onClear,
  width = 600,
  height = 250,
  className = '',
  userId = 'user_demo_temp',
  signerUserId,
  claimedUserId,
  label = 'genuine',
  forgeryType = 'none',
  collectionSession = 'session_1',
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  // High-frequency raw data refs (bypasses React re-renders during high-frequency move events)
  const isDrawingRef = useRef<boolean>(false);
  const currentStrokeIdRef = useRef<number>(0);
  const strokesRef = useRef<SignatureStroke[]>([]);
  const currentPointsRef = useRef<SignaturePoint[]>([]);
  const signatureStartTimeRef = useRef<number | null>(null);
  const detectedDeviceTypeRef = useRef<DeviceType | null>(null);

  // UI state for reactive button controls and indicators
  const [strokeCount, setStrokeCount] = useState<number>(0);
  const [totalPointsCount, setTotalPointsCount] = useState<number>(0);
  const [activeDevice, setActiveDevice] = useState<DeviceType | null>(null);
  const [hasPressureSupport, setHasPressureSupport] = useState<boolean>(false);
  const [validationError, setValidationError] = useState<string | null>(null);

  /**
   * Initializes or clears the canvas 2D drawing context surface
   */
  const setupCanvasContext = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    ctx.strokeStyle = '#0f172a'; // slate-900 stroke color
    ctx.lineWidth = 2.5;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
  }, []);

  useEffect(() => {
    setupCanvasContext();
  }, [setupCanvasContext]);

  /**
   * Clears all visual strokes and resets raw trajectory capture state
   */
  const handleClear = useCallback(() => {
    const canvas = canvasRef.current;
    if (canvas) {
      const ctx = canvas.getContext('2d');
      if (ctx) {
        ctx.clearRect(0, 0, canvas.width, canvas.height);
      }
    }

    // Reset raw trajectory refs
    isDrawingRef.current = false;
    currentStrokeIdRef.current = 0;
    strokesRef.current = [];
    currentPointsRef.current = [];
    signatureStartTimeRef.current = null;
    detectedDeviceTypeRef.current = null;

    // Reset UI state
    setStrokeCount(0);
    setTotalPointsCount(0);
    setActiveDevice(null);
    setHasPressureSupport(false);
    setValidationError(null);

    if (onClear) {
      onClear();
    }
  }, [onClear]);

  /**
   * Calculates relative canvas coordinates accounting for responsive scaling
   */
  const getCanvasCoordinates = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current;
    if (!canvas) return { x: 0, y: 0 };

    const rect = canvas.getBoundingClientRect();
    const scaleX = canvas.width / rect.width;
    const scaleY = canvas.height / rect.height;

    const x = Math.round((e.clientX - rect.left) * scaleX * 100) / 100;
    const y = Math.round((e.clientY - rect.top) * scaleY * 100) / 100;

    return { x, y };
  };

  /**
   * Pointer Down Event Handler — Initiates a new pen-down stroke sequence
   */
  const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    setValidationError(null);
    const canvas = canvasRef.current;
    if (!canvas) return;

    // Capture pointer events outside canvas bounds during drag
    try {
      e.currentTarget.setPointerCapture(e.pointerId);
    } catch {
      // Fallback if setPointerCapture is unsupported
    }

    // Initialize relative timing baseline on first touchdown
    if (signatureStartTimeRef.current === null) {
      signatureStartTimeRef.current = performance.now();
    }

    // Identify and lock input device type
    const device = mapPointerTypeToDevice(e.pointerType);
    if (detectedDeviceTypeRef.current === null) {
      detectedDeviceTypeRef.current = device;
      setActiveDevice(device);
    }

    isDrawingRef.current = true;
    const { x, y } = getCanvasCoordinates(e);

    // Monotonic timestamp relative to signature start (ms)
    const timestamp = Math.round((performance.now() - signatureStartTimeRef.current) * 100) / 100;

    const newPoint: SignaturePoint = {
      x,
      y,
      timestamp,
      strokeId: currentStrokeIdRef.current,
    };

    // Hardware Pressure Handling — Strictly optional, never fabricated
    // Only populated when hardware device actively provides pressure events (e.g. active stylus)
    if (e.pointerType === 'pen' && typeof e.pressure === 'number' && e.pressure > 0) {
      newPoint.pressure = Math.round(e.pressure * 1000) / 1000;
      setHasPressureSupport(true);
    }

    currentPointsRef.current = [newPoint];

    // Render initial touchdown point visually on canvas
    const ctx = canvas.getContext('2d');
    if (ctx) {
      ctx.beginPath();
      ctx.arc(x, y, 1.25, 0, Math.PI * 2);
      ctx.fillStyle = '#0f172a';
      ctx.fill();
      ctx.beginPath();
      ctx.moveTo(x, y);
    }
  };

  /**
   * Pointer Move Event Handler — Records points continuously along active stroke
   */
  const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!isDrawingRef.current || signatureStartTimeRef.current === null) return;

    const canvas = canvasRef.current;
    if (!canvas) return;

    const { x, y } = getCanvasCoordinates(e);
    const timestamp = Math.round((performance.now() - signatureStartTimeRef.current) * 100) / 100;

    const newPoint: SignaturePoint = {
      x,
      y,
      timestamp,
      strokeId: currentStrokeIdRef.current,
    };

    if (e.pointerType === 'pen' && typeof e.pressure === 'number' && e.pressure > 0) {
      newPoint.pressure = Math.round(e.pressure * 1000) / 1000;
    }

    currentPointsRef.current.push(newPoint);

    // Render stroke trajectory segment visually
    const ctx = canvas.getContext('2d');
    if (ctx) {
      ctx.lineTo(x, y);
      ctx.stroke();
    }
  };

  /**
   * Pointer Up / Cancel Handler — Finalizes active stroke sequence
   */
  const handlePointerEnd = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!isDrawingRef.current || signatureStartTimeRef.current === null) return;
    isDrawingRef.current = false;

    try {
      if (e.currentTarget.hasPointerCapture(e.pointerId)) {
        e.currentTarget.releasePointerCapture(e.pointerId);
      }
    } catch {
      // Ignore pointer capture release exceptions
    }

    const strokeEndTime = Math.round((performance.now() - signatureStartTimeRef.current) * 100) / 100;

    if (currentPointsRef.current.length > 0) {
      const completedStroke: SignatureStroke = {
        strokeId: currentStrokeIdRef.current,
        points: [...currentPointsRef.current],
        startTime: currentPointsRef.current[0].timestamp,
        endTime: strokeEndTime,
      };

      strokesRef.current.push(completedStroke);
      currentStrokeIdRef.current += 1;
    }

    currentPointsRef.current = [];

    // Sync state for UI indicators
    const newTotalPoints = strokesRef.current.reduce((acc, s) => acc + s.points.length, 0);
    setStrokeCount(strokesRef.current.length);
    setTotalPointsCount(newTotalPoints);
  };

  /**
   * Complete / Submit Handler — Validates non-empty capture and emits RawSignature payload
   */
  const handleComplete = () => {
    const totalPoints = strokesRef.current.reduce((acc, s) => acc + s.points.length, 0);

    // Empty signature validation check
    if (strokesRef.current.length === 0 || totalPoints === 0) {
      setValidationError('Please sign inside the area before completing.');
      return;
    }

    const firstPointTimestamp = strokesRef.current[0].points[0].timestamp; // 0 ms
    const lastStroke = strokesRef.current[strokesRef.current.length - 1];
    const lastPointTimestamp = lastStroke.points[lastStroke.points.length - 1].timestamp;
    const durationMs = Math.round(lastPointTimestamp - firstPointTimestamp);

    const actualClaimedId = claimedUserId || userId;
    const actualSignerId = signerUserId || userId;

    // Construct raw signature data payload conforming strictly to src/types/signature.ts
    const rawSignature: RawSignature = {
      signatureId: `sig_${Date.now()}_${Math.random().toString(36).substring(2, 9)}`,
      userId: actualClaimedId,
      signerUserId: actualSignerId,
      claimedUserId: actualClaimedId,
      label,
      forgeryType,
      collectionSession,
      deviceType: detectedDeviceTypeRef.current || 'unknown',
      strokes: strokesRef.current,
      totalPoints,
      durationMs,
      createdTimestamp: Date.now(),
      metadata: {
        canvasWidth: width,
        canvasHeight: height,
        userAgent: typeof navigator !== 'undefined' ? navigator.userAgent : undefined,
      },
    };

    onComplete(rawSignature);
  };

  /**
   * Helper icon renderer for detected input device
   */
  const renderDeviceBadge = () => {
    if (!activeDevice) return null;

    let icon = <HelpCircle className="h-3.5 w-3.5 text-slate-400" />;
    let label = 'Unknown Device';

    if (activeDevice === 'mouse') {
      icon = <MousePointer className="h-3.5 w-3.5 text-blue-600" />;
      label = 'Mouse Input';
    } else if (activeDevice === 'touch') {
      icon = <Touchpad className="h-3.5 w-3.5 text-emerald-600" />;
      label = 'Touch Input';
    } else if (activeDevice === 'stylus') {
      icon = <PenTool className="h-3.5 w-3.5 text-purple-600" />;
      label = 'Active Stylus Input';
    }

    return (
      <div className="inline-flex items-center space-x-1.5 rounded-full bg-slate-100 border border-slate-200 px-2.5 py-0.5 text-xs text-slate-700 font-medium">
        {icon}
        <span>{label}</span>
        {hasPressureSupport && (
          <span className="ml-1 text-[10px] font-mono text-purple-700 bg-purple-50 border border-purple-200 px-1 py-0.2 rounded">
            Pressure Active
          </span>
        )}
      </div>
    );
  };

  return (
    <div className={`space-y-3 ${className}`}>
      {/* Signature Area Header Controls */}
      <div className="flex items-center justify-between">
        <div className="flex items-center space-x-2">
          <label className="text-xs font-semibold uppercase tracking-wider text-slate-600">
            Dynamic Trajectory Capture Canvas
          </label>
          {renderDeviceBadge()}
        </div>
        <div className="text-xs text-slate-500 font-mono">
          Strokes: <span className="font-bold text-slate-900">{strokeCount}</span> | Points: <span className="font-bold text-slate-900">{totalPointsCount}</span>
        </div>
      </div>

      {/* Interactive Drawing Canvas Container */}
      <div className="relative rounded-lg border-2 border-dashed border-slate-300 bg-white shadow-inner overflow-hidden">
        <canvas
          ref={canvasRef}
          width={width}
          height={height}
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={handlePointerEnd}
          onPointerCancel={handlePointerEnd}
          className="w-full h-auto cursor-crosshair touch-none select-none block"
          style={{ touchAction: 'none' }}
        />

        {/* Guideline baseline for natural signing */}
        <div className="pointer-events-none absolute bottom-8 left-8 right-8 border-b border-slate-200 border-dashed" />
        <div className="pointer-events-none absolute bottom-2 right-4 text-[10px] text-slate-300 font-mono select-none">
          Sign inside box above baseline
        </div>
      </div>

      {/* Validation Message Display */}
      {validationError && (
        <div className="flex items-center space-x-2 text-xs font-medium text-red-600 bg-red-50 border border-red-200 rounded-md p-2.5">
          <AlertCircle className="h-4 w-4 shrink-0" />
          <span>{validationError}</span>
        </div>
      )}

      {/* Signature Control Buttons */}
      <div className="flex items-center justify-between pt-1">
        <button
          type="button"
          onClick={handleClear}
          className="inline-flex items-center space-x-1.5 rounded-md border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 shadow-sm hover:bg-slate-50 hover:text-slate-900 focus:outline-none focus:ring-2 focus:ring-slate-500 transition-colors"
        >
          <RefreshCw className="h-3.5 w-3.5 text-slate-500" />
          <span>Clear Canvas</span>
        </button>

        <button
          type="button"
          onClick={handleComplete}
          className="inline-flex items-center space-x-1.5 rounded-md bg-slate-900 px-4 py-1.5 text-xs font-medium text-white shadow hover:bg-slate-800 focus:outline-none focus:ring-2 focus:ring-slate-500 transition-colors"
        >
          <CheckCircle className="h-3.5 w-3.5 text-emerald-400" />
          <span>Complete Signature</span>
        </button>
      </div>
    </div>
  );
};
