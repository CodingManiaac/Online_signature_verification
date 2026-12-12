import React from 'react';
import { PageContainer } from '@/components/PageContainer';

export default function LoginPage() {
  return (
    <PageContainer
      title="User Authentication"
      subtitle="Identity management and secure session handling for signature enrollment and verification access."
      targetPhase="Phase 2 — Persistence Layer (MongoDB)"
      isPlaceholder={true}
    >
      <div className="rounded-lg border border-slate-200 bg-white p-6 shadow-sm text-sm text-slate-600 space-y-4">
        <h2 className="font-semibold text-slate-900 border-b border-slate-100 pb-2">
          Module Overview & Future Scope
        </h2>
        <p>
          Authentication will manage user identity, allowing enrolled reference signatures to be associated with specific user accounts.
        </p>
        <div className="rounded border border-slate-200 bg-slate-50 p-4 font-mono text-xs text-slate-500">
          Status: Planned for Phase 2 (MongoDB + Session Management). No active auth forms or mock logins are active in Phase 0.
        </div>
      </div>
    </PageContainer>
  );
}
