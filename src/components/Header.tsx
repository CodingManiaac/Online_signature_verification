import React from 'react';
import Link from 'next/link';
import { Navigation } from './Navigation';
import { PROJECT_METADATA } from '@/lib/constants';

export const Header: React.FC = () => {
  return (
    <header className="border-b border-slate-200 bg-white">
      <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8">
        <div className="flex h-16 items-center justify-between">
          <div className="flex items-center space-x-3">
            <Link href="/" className="flex items-center space-x-2">
              <div className="flex h-8 w-8 items-center justify-center rounded-md bg-slate-900 text-white font-mono text-sm font-bold">
                OSV
              </div>
              <span className="font-semibold text-slate-900 text-base tracking-tight">
                {PROJECT_METADATA.shortTitle}
              </span>
            </Link>
            <span className="hidden sm:inline-block rounded-full bg-slate-100 px-2.5 py-0.5 text-xs font-medium text-slate-700 border border-slate-200">
              {PROJECT_METADATA.currentPhase}
            </span>
          </div>

          <div className="flex items-center space-x-4">
            <span className="text-xs text-slate-500 font-mono hidden md:inline-block">
              IEEE Access 2024 Baseline Reference
            </span>
          </div>
        </div>

        <div className="border-t border-slate-100 py-1">
          <Navigation />
        </div>
      </div>
    </header>
  );
};
