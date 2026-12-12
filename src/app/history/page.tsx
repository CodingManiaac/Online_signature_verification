import React from 'react';
import { PageContainer } from '@/components/PageContainer';

export default function HistoryPage() {
  return (
    <PageContainer
      title="Verification History"
      subtitle="Audit log of verification attempts, recorded device types, and trajectory sample metrics."
      targetPhase="Phase 2 — Persistence Layer (MongoDB)"
      isPlaceholder={true}
    >
      <div className="rounded-lg border border-slate-200 bg-white p-6 shadow-sm text-sm text-slate-600 space-y-4">
        <h2 className="font-semibold text-slate-900 border-b border-slate-100 pb-2">
          Verification Logs & Future Scope
        </h2>
        <p>
          Historical signature attempts will be persisted in MongoDB to allow trajectory inspection, audit tracking, and dataset aggregation for ongoing research experimentation.
        </p>
        <div className="rounded border border-slate-200 bg-slate-50 p-4 font-mono text-xs text-slate-500">
          Status: Planned for Phase 2 (MongoDB integration). No fake history logs are generated in Phase 0.
        </div>
      </div>
    </PageContainer>
  );
}
