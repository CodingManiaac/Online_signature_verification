'use client';

import React, { useRef, useEffect } from 'react';
import { RawSignature } from '@/types/signature';

interface SignaturePreviewCanvasProps {
  signature: RawSignature | null;
  width?: number;
  height?: number;
  strokeColor?: string;
  lineWidth?: number;
  label?: string;
  className?: string;
}

/**
 * Clean 2D canvas component to visually replay and render trajectory strokes
 * for side-by-side behavioral comparison.
 */
export const SignaturePreviewCanvas: React.FC<SignaturePreviewCanvasProps> = ({
  signature,
  width = 300,
  height = 160,
  strokeColor = '#1e293b',
  lineWidth = 2.0,
  label,
  className = '',
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    // Clear background
    ctx.clearRect(0, 0, width, height);

    if (!signature || !signature.strokes || signature.strokes.length === 0) {
      ctx.fillStyle = '#94a3b8';
      ctx.font = '12px system-ui, sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText('No trajectory data', width / 2, height / 2);
      return;
    }

    // Determine bounding box for automatic scale normalization to fit canvas
    let minX = Infinity, maxX = -Infinity;
    let minY = Infinity, maxY = -Infinity;

    for (const stroke of signature.strokes) {
      for (const pt of stroke.points) {
        if (pt.x < minX) minX = pt.x;
        if (pt.x > maxX) maxX = pt.x;
        if (pt.y < minY) minY = pt.y;
        if (pt.y > maxY) maxY = pt.y;
      }
    }

    const rawW = maxX - minX;
    const rawH = maxY - minY;

    if (rawW <= 0 || rawH <= 0) {
      return;
    }

    const padding = 16;
    const availW = width - padding * 2;
    const availH = height - padding * 2;
    const scale = Math.min(availW / rawW, availH / rawH, 1.5);

    const offsetX = padding + (availW - rawW * scale) / 2 - minX * scale;
    const offsetY = padding + (availH - rawH * scale) / 2 - minY * scale;

    ctx.strokeStyle = strokeColor;
    ctx.lineWidth = lineWidth;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';

    for (const stroke of signature.strokes) {
      const pts = stroke.points;
      if (pts.length === 0) continue;

      ctx.beginPath();
      const startX = pts[0].x * scale + offsetX;
      const startY = pts[0].y * scale + offsetY;
      ctx.moveTo(startX, startY);

      for (let i = 1; i < pts.length; i++) {
        const x = pts[i].x * scale + offsetX;
        const y = pts[i].y * scale + offsetY;
        ctx.lineTo(x, y);
      }
      ctx.stroke();
    }
  }, [signature, width, height, strokeColor, lineWidth]);

  return (
    <div className={`relative flex flex-col items-center bg-slate-50 rounded-lg border border-slate-200 overflow-hidden ${className}`}>
      {label && (
        <div className="w-full bg-slate-100 border-b border-slate-200 px-3 py-1.5 flex justify-between items-center text-xs text-slate-600 font-medium">
          <span>{label}</span>
          {signature && (
            <span className="text-[10px] text-slate-400 font-mono">
              {signature.strokes.length} strokes • {signature.totalPoints} pts
            </span>
          )}
        </div>
      )}
      <canvas
        ref={canvasRef}
        width={width}
        height={height}
        className="w-full block"
      />
    </div>
  );
};
