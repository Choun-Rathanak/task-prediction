import { useState, type ReactNode } from 'react';
import { Link, useLocation } from 'react-router-dom';
import { Menu, Moon, Plus, Sun } from 'lucide-react';
import Sidebar from './Sidebar';
import { useAppContext } from '../context/AppContext';

const ROUTE_TITLES: Record<string, string> = {
  '/': 'Dashboard',
  '/predict': 'New Prediction',
  '/history': 'Prediction History',
  '/performance': 'Model Performance',
  '/dataset': 'Dataset Explorer',
  '/about': 'About the Project',
  '/settings': 'Settings',
};

export default function Layout({ children }: { children: ReactNode }) {
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const location = useLocation();
  const { settings, toggleTheme } = useAppContext();

  const isDetailsRoute = location.pathname.startsWith('/history/');
  const currentTitle = isDetailsRoute
    ? 'Prediction Details'
    : ROUTE_TITLES[location.pathname] ?? 'Dashboard';
  const isCompact = settings.density === 'compact';
  const isDark = settings.theme === 'dark';

  return (
    <div className="min-h-screen bg-[#f8f8f7] dark:bg-[#09090b] text-zinc-950 dark:text-zinc-100 flex transition-colors">
      <Sidebar isOpen={sidebarOpen} onClose={() => setSidebarOpen(false)} />

      <div className="flex-1 min-w-0 flex flex-col">
        <header className="sticky top-0 z-20 h-16 bg-white/95 dark:bg-[#111113]/95 backdrop-blur-sm border-b border-zinc-200 dark:border-zinc-800 px-4 sm:px-6 lg:px-8 flex items-center justify-between gap-4 shrink-0">
          <div className="flex items-center gap-3 min-w-0">
            <button
              type="button"
              onClick={() => setSidebarOpen(true)}
              aria-label="Open navigation menu"
              aria-expanded={sidebarOpen}
              className="lg:hidden inline-flex items-center justify-center w-10 h-10 rounded-md border border-zinc-300 dark:border-zinc-700 text-zinc-900 dark:text-zinc-100 hover:bg-zinc-100 dark:hover:bg-zinc-800 focus:outline-none focus-visible:ring-2 focus-visible:ring-zinc-900 dark:focus-visible:ring-white cursor-pointer shrink-0"
            >
              <Menu className="w-5 h-5" aria-hidden="true" />
            </button>
            <span className="font-semibold text-sm text-zinc-950 dark:text-white truncate">
              {currentTitle}
            </span>
          </div>

          <div className="flex items-center gap-2 shrink-0">
            <button
              type="button"
              onClick={toggleTheme}
              aria-label={isDark ? 'Switch to light mode' : 'Switch to dark mode'}
              title={isDark ? 'Switch to light mode' : 'Switch to dark mode'}
              className="inline-flex items-center gap-1.5 px-3 py-2 rounded-md border border-zinc-300 dark:border-zinc-700 bg-white dark:bg-zinc-900 text-zinc-800 dark:text-zinc-100 text-xs font-medium hover:bg-zinc-100 dark:hover:bg-zinc-800 transition-colors whitespace-nowrap shrink-0 cursor-pointer focus:outline-none focus-visible:ring-2 focus-visible:ring-zinc-900 dark:focus-visible:ring-white"
            >
              {isDark ? (
                <>
                  <Sun className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                  <span className="hidden sm:inline">Light</span>
                </>
              ) : (
                <>
                  <Moon className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                  <span className="hidden sm:inline">Dark</span>
                </>
              )}
            </button>

            {location.pathname !== '/predict' && location.pathname !== '/' && (
              <Link
                to="/predict"
                className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-md bg-zinc-950 dark:bg-white text-white dark:text-zinc-950 text-xs sm:text-sm font-medium hover:bg-zinc-800 dark:hover:bg-zinc-200 transition-colors whitespace-nowrap shrink-0 focus:outline-none focus-visible:ring-2 focus-visible:ring-zinc-900 dark:focus-visible:ring-white focus-visible:ring-offset-2 dark:focus-visible:ring-offset-[#111113]"
              >
                <Plus className="w-4 h-4 shrink-0" aria-hidden="true" />
                <span>New Prediction</span>
              </Link>
            )}
          </div>
        </header>

        <main
          className={`flex-1 w-full max-w-6xl mx-auto px-4 sm:px-6 lg:px-8 ${
            isCompact ? 'py-5 space-y-5' : 'py-8 space-y-7'
          }`}
        >
          {children}
        </main>
      </div>
    </div>
  );
}
