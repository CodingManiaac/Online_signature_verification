'use client';

import React from 'react';
import Link from 'next/link';
import { usePathname } from 'next/navigation';
import { APP_ROUTES } from '@/lib/constants';

export const Navigation: React.FC = () => {
  const pathname = usePathname();

  return (
    <nav className="flex space-x-1 overflow-x-auto py-2 text-sm font-medium">
      {APP_ROUTES.map((route) => {
        const isActive = pathname === route.path;
        return (
          <Link
            key={route.path}
            href={route.path}
            className={`flex items-center space-x-2 rounded-md px-3 py-1.5 transition-colors ${
              isActive
                ? 'bg-slate-900 text-white font-semibold'
                : 'text-slate-600 hover:bg-slate-100 hover:text-slate-900'
            }`}
          >
            <span>{route.label}</span>
            {!route.isImplemented && (
              <span
                className={`text-[10px] px-1.5 py-0.5 rounded font-mono ${
                  isActive
                    ? 'bg-slate-800 text-slate-300'
                    : 'bg-slate-100 text-slate-500 border border-slate-200'
                }`}
              >
                Planned
              </span>
            )}
          </Link>
        );
      })}
    </nav>
  );
};
