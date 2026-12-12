import React from 'react';
import { DevelopmentPhase } from '@/types/signature';

interface PageContainerProps {
  title: string;
  subtitle?: string;
  targetPhase?: DevelopmentPhase;
  isPlaceholder?: boolean;
  children: React.ReactNode;
}

export const PageContainer: React.FC<PageContainerProps> = ({
  title,
  subtitle,
  targetPhase,
  isPlaceholder = false,
  children,
}) => {
  return (
    <main className="mx-auto max-w-7xl px-4 py-8 sm:px-6 lg:px-8">
      {/* Page Header Section */}
      <div className="mb-6 border-b border-slate-200 pb-4">
        <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2">
          <div>
            <h1 className="text-2xl font-bold tracking-tight text-slate-900 sm:text-3xl">
              {title}
            </h1>
            {subtitle && (
              <p className="mt-1 text-sm text-slate-600 max-w-3xl">
                {subtitle}
              </p>
            )}
          </div>

          {isPlaceholder && targetPhase && (
            <div className="inline-flex items-center space-x-2 rounded-md bg-amber-50 border border-amber-200 px-3 py-1 text-xs text-amber-800 self-start sm:self-auto">
              <span className="h-2 w-2 rounded-full bg-amber-500 animate-pulse"></span>
              <span className="font-medium">Planned for {targetPhase}</span>
            </div>
          )}
        </div>
      </div>

      {/* Placeholder Notice Banner if route is not implemented */}
      {isPlaceholder && (
        <div className="mb-6 rounded-md bg-slate-50 border border-slate-200 p-4 text-sm text-slate-700">
          <div className="flex items-start space-x-3">
            <div className="mt-0.5 rounded bg-slate-200 p-1 font-mono text-xs font-bold text-slate-700">
              NOTE
            </div>
            <div>
              <p className="font-semibold text-slate-900">
                Phase 0 Placeholder Route
              </p>
              <p className="mt-1 text-slate-600 text-xs sm:text-sm">
                This page serves as an architectural placeholder. No user data capture, database query, or ML processing is active on this route in Phase 0.
              </p>
            </div>
          </div>
        </div>
      )}

      {/* Main Page Content */}
      <div className="space-y-6">
        {children}
      </div>
    </main>
  );
};
