import React from 'react';
import { PageContainer } from '@/components/PageContainer';

export default function DashboardPage() {
  return (
    <PageContainer
      title="User Dashboard"
      subtitle="Overview of user signature enrollment status, verification attempt history, and dynamic stroke statistics."
      targetPhase="Phase 2 — Persistence Layer (MongoDB)"
      isPlaceholder={true}
    >
      <div className="rounded-lg border border-slate-200 bg-white p-6 shadow-sm text-sm text-slate-600 space-y-4">
        <h2 className="font-semibold text-slate-900 border-b border-slate-100 pb-2">
          Dashboard Overview & Future Scope
        </h2>
        <p>
          The user dashboard will present enrollment status, enrolled reference trajectory metadata, and past verification attempt summaries once database persistence is established.
        </p>
        <div className="rounded border border-slate-200 bg-slate-50 p-4 font-mono text-xs text-slate-500">
          Status: Planned for Phase 2. No fake dashboard statistics or mock numbers are rendered in Phase 0.
        </div>
      </div>
    </PageContainer>
  );
}
