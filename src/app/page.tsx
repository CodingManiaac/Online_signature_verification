import React from 'react';
import Link from 'next/link';
import { PageContainer } from '@/components/PageContainer';
import { PROJECT_METADATA } from '@/lib/constants';

export default function HomePage() {
  return (
    <PageContainer
      title={PROJECT_METADATA.title}
      subtitle="A research prototype investigating dynamic temporal trajectory features and metric learning for online signature verification."
    >
      {/* Research Objective Banner */}
      <div className="rounded-lg border border-slate-200 bg-white p-6 shadow-sm">
        <h2 className="text-lg font-semibold text-slate-900 border-b border-slate-100 pb-3">
          Research Objectives & Scope
        </h2>
        <div className="mt-4 grid grid-cols-1 md:grid-cols-2 gap-6 text-sm text-slate-600">
          <div>
            <h3 className="font-medium text-slate-900 mb-2 flex items-center space-x-2">
              <span className="h-2 w-2 rounded-full bg-emerald-500"></span>
              <span>Dynamic Trajectory Representation</span>
            </h3>
            <p className="text-xs leading-relaxed">
              Online signature verification treats signatures as time-dependent 2D spatial trajectory point sequences \((x(t), y(t))\) recorded from mouse, touch, or stylus hardware. Trajectories preserve behavioral dynamics such as stroke count, duration, velocity, acceleration, and direction.
            </p>
          </div>
          <div>
            <h3 className="font-medium text-slate-900 mb-2 flex items-center space-x-2">
              <span className="h-2 w-2 rounded-full bg-blue-500"></span>
              <span>IEEE Reference Baseline</span>
            </h3>
            <p className="text-xs leading-relaxed">
              This research evaluates baseline algorithms including <i>J. Zheng et al. (DWSCNN + CAE-MV, IEEE Access 2024)</i> alongside proposed temporal Siamese metric learning architectures under standardized experimental evaluation metrics.
            </p>
          </div>
        </div>
      </div>

      {/* Conceptual Research Pipeline */}
      <div className="rounded-lg border border-slate-200 bg-white p-6 shadow-sm">
        <h2 className="text-lg font-semibold text-slate-900 border-b border-slate-100 pb-3">
          System Architecture Pipeline
        </h2>
        <div className="mt-6">
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3">
            {[
              { step: '01', title: 'Trajectory Capture', desc: 'Pointer events (X, Y, t, strokeId, pressure?)' },
              { step: '02', title: 'Preprocessing', desc: 'Resampling, normalization, feature extraction' },
              { step: '03', title: 'Temporal Representation', desc: 'Time-series sequences & behavioral vectors' },
              { step: '04', title: 'Metric Learning', desc: 'PyTorch Siamese / Distance Embedding' },
              { step: '05', title: 'Verification', desc: 'Calibrated similarity thresholding' },
            ].map((item) => (
              <div key={item.step} className="rounded-md border border-slate-200 bg-slate-50/50 p-3 text-xs">
                <div className="font-mono font-bold text-slate-400 text-[10px]">{item.step}</div>
                <div className="font-semibold text-slate-900 mt-1">{item.title}</div>
                <div className="text-slate-500 mt-1 leading-snug">{item.desc}</div>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Scope Boundaries & Anti-Rework Notice */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
        <div className="rounded-lg border border-slate-200 bg-white p-6 shadow-sm">
          <h3 className="font-semibold text-slate-900 text-sm mb-3">
            Strict Scope Boundaries
          </h3>
          <ul className="space-y-2 text-xs text-slate-600">
            <li className="flex items-start space-x-2">
              <span className="text-emerald-600 font-bold">&check;</span>
              <span>Dynamic temporal trajectory processing \((x, y, t)\).</span>
            </li>
            <li className="flex items-start space-x-2">
              <span className="text-emerald-600 font-bold">&check;</span>
              <span>Support for mouse, touch, and active stylus input.</span>
            </li>
            <li className="flex items-start space-x-2">
              <span className="text-emerald-600 font-bold">&check;</span>
              <span>Optional hardware pressure support (never fabricated).</span>
            </li>
            <li className="flex items-start space-x-2">
              <span className="text-red-500 font-bold">&times;</span>
              <span>NO static offline image rasterization or vision models.</span>
            </li>
            <li className="flex items-start space-x-2">
              <span className="text-red-500 font-bold">&times;</span>
              <span>NO OCR or text-based signature matching.</span>
            </li>
          </ul>
        </div>

        <div className="rounded-lg border border-slate-200 bg-white p-6 shadow-sm">
          <h3 className="font-semibold text-slate-900 text-sm mb-3">
            Experimental Status & Evaluation Notice
          </h3>
          <div className="rounded-md bg-slate-50 border border-slate-200 p-4 text-xs text-slate-600 space-y-2">
            <p>
              <strong className="text-slate-900">No Simulated Results:</strong> In compliance with research integrity standards, performance metrics (EER, FAR, FRR, TAR, accuracy) are omitted until empirical model training and evaluation are conducted.
            </p>
            <p className="font-mono text-[11px] text-slate-500">
              Current Status: {PROJECT_METADATA.currentPhase}
            </p>
          </div>
        </div>
      </div>

      {/* Planned Routes Quick Access */}
      <div className="rounded-lg border border-slate-200 bg-white p-6 shadow-sm">
        <h3 className="font-semibold text-slate-900 text-sm border-b border-slate-100 pb-3">
          Planned Application Modules
        </h3>
        <div className="mt-4 grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4 text-xs">
          {[
            { title: 'Signature Enrollment', href: '/enroll', desc: 'Reference signature capture pad' },
            { title: 'Signature Verification', href: '/verify', desc: 'Query signature comparison interface' },
            { title: 'User Dashboard', href: '/dashboard', desc: 'Enrollment & verification user history' },
            { title: 'Verification History', href: '/history', desc: 'Detailed trajectory log records' },
            { title: 'User Authentication', href: '/login', desc: 'Identity & session management' },
            { title: 'Research Analytics', href: '/admin', desc: 'Model evaluation & metric benchmark' },
          ].map((item) => (
            <Link
              key={item.href}
              href={item.href}
              className="block rounded-md border border-slate-200 p-3 hover:border-slate-300 hover:bg-slate-50 transition-colors"
            >
              <div className="font-medium text-slate-900 flex items-center justify-between">
                <span>{item.title}</span>
                <span className="text-[10px] font-mono text-slate-400">Planned</span>
              </div>
              <div className="text-slate-500 mt-1">{item.desc}</div>
            </Link>
          ))}
        </div>
      </div>
    </PageContainer>
  );
}
