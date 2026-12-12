import React from 'react';
import { PageContainer } from '@/components/PageContainer';

export default function AdminPage() {
  return (
    <PageContainer
      title="Research & Model Evaluation Analytics"
      subtitle="Benchmark comparison workspace for IEEE reference baseline (DWSCNN, Zheng et al. 2024) vs. proposed deep metric learning architectures."
      targetPhase="Phase 6 — Evaluation & Comparative Analysis"
      isPlaceholder={true}
    >
      <div className="rounded-lg border border-slate-200 bg-white p-6 shadow-sm text-sm text-slate-600 space-y-4">
        <h2 className="font-semibold text-slate-900 border-b border-slate-100 pb-2">
          Model Evaluation Workspace Scope
        </h2>
        <p>
          This dashboard will present quantitative comparative metrics (FAR, FRR, EER, ROC curves, confusion matrices) once offline/online evaluation experiments are conducted on standard dynamic signature benchmark datasets.
        </p>
        <div className="rounded border border-slate-200 bg-slate-50 p-4 font-mono text-xs text-slate-500">
          Status: Planned for Phase 6. In accordance with research guidelines, fake metrics (e.g., "98.9% accuracy") are strictly prohibited. Values remain unmeasured until empirical evaluation occurs.
        </div>
      </div>
    </PageContainer>
  );
}
