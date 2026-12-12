import type { Metadata } from 'next';
import './globals.css';
import { Header } from '@/components/Header';
import { PROJECT_METADATA } from '@/lib/constants';

export const metadata: Metadata = {
  title: PROJECT_METADATA.title,
  description: PROJECT_METADATA.description,
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en" className="h-full bg-white text-slate-900">
      <body className="flex min-h-full flex-col font-sans antialiased">
        <Header />
        <div className="flex-1 bg-slate-50/50">
          {children}
        </div>
        <footer className="border-t border-slate-200 bg-white py-6">
          <div className="mx-auto max-w-7xl px-4 text-center text-xs text-slate-500 sm:px-6 lg:px-8">
            <p>
              {PROJECT_METADATA.title} &mdash; Final-Year Research Project
            </p>
            <p className="mt-1 font-mono text-[11px] text-slate-400">
              Strictly Dynamic Trajectory Verification &bull; No Fake Results &bull; {PROJECT_METADATA.currentPhase}
            </p>
          </div>
        </footer>
      </body>
    </html>
  );
}
