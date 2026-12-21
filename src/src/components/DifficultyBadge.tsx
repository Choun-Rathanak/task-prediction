import { getDifficultyMeta } from '../utils/predictor';

interface DifficultyBadgeProps {
  difficulty: string;
  showRawKey?: boolean;
  className?: string;
}

const DARK_TONE_MAP: Record<string, string> = {
  easy: 'dark:bg-emerald-950/60 dark:border-emerald-500/40 dark:text-emerald-300',
  medium: 'dark:bg-blue-950/60 dark:border-blue-500/40 dark:text-blue-300',
  hard: 'dark:bg-red-950/60 dark:border-red-500/40 dark:text-red-300',
};

export default function DifficultyBadge({
  difficulty,
  showRawKey = false,
  className = '',
}: DifficultyBadgeProps) {
  const meta = getDifficultyMeta(difficulty);
  const darkClasses =
    DARK_TONE_MAP[meta.key] ?? 'dark:bg-zinc-800 dark:border-zinc-700 dark:text-zinc-200';

  return (
    <span
      className={`inline-flex items-center gap-2 text-xs font-semibold px-2.5 py-1 rounded border ${meta.bgTintClass} ${meta.borderClass} ${meta.textClass} ${darkClasses} whitespace-nowrap ${className}`}
    >
      <span
        className={`w-2 h-2 rounded-[2px] shrink-0 ${meta.swatchClass}`}
        aria-hidden="true"
      />
      <span>{meta.label}</span>
      {showRawKey && (
        <span className="font-mono font-normal opacity-75">({difficulty})</span>
      )}
    </span>
  );
}
