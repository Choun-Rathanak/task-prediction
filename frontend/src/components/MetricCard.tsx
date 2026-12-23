import type { ReactNode } from 'react';

interface MetricCardProps {
  label: string;
  value: string | number;
  detail?: string;
  icon?: ReactNode;
  compact?: boolean;
}

export default function MetricCard({
  label,
  value,
  detail,
  icon,
  compact = false,
}: MetricCardProps) {
  return (
    <div
      className={`bg-white dark:bg-[#111113] border border-zinc-200 dark:border-zinc-800 rounded-lg ${
        compact ? 'p-4' : 'p-5'
      } flex flex-col justify-between gap-3 transition-colors`}
    >
      <div className="flex items-center justify-between gap-2">
        <span className="text-xs font-medium text-zinc-600 dark:text-zinc-400">{label}</span>
        {icon && <span className="text-zinc-500 dark:text-zinc-400 shrink-0">{icon}</span>}
      </div>
      <div>
        <p
          className={`font-semibold text-zinc-950 dark:text-zinc-50 font-mono tabular-nums tracking-tight ${
            compact ? 'text-2xl' : 'text-3xl'
          }`}
        >
          {value}
        </p>
        {detail && (
          <p className="mt-1 text-xs text-zinc-500 dark:text-zinc-400 leading-snug">{detail}</p>
        )}
      </div>
    </div>
  );
}
