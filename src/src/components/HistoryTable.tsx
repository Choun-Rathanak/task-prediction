import { Link } from 'react-router-dom';
import { ExternalLink, Trash2 } from 'lucide-react';
import {
  formatConfidence,
  formatDateTime,
  type PredictionHistoryItem,
} from '../utils/predictor';
import DifficultyBadge from './DifficultyBadge';

interface HistoryTableProps {
  items: PredictionHistoryItem[];
  compact?: boolean;
  onDelete: (id: string) => void;
}

export default function HistoryTable({
  items,
  compact = false,
  onDelete,
}: HistoryTableProps) {
  return (
    <div className="bg-white dark:bg-[#111113] border border-zinc-200 dark:border-zinc-800 rounded-lg overflow-hidden">
      <div className="overflow-x-auto">
        <table className="w-full text-left border-collapse">
          <thead>
            <tr className="bg-zinc-100 dark:bg-zinc-900 border-b border-zinc-200 dark:border-zinc-800 text-xs font-semibold text-zinc-700 dark:text-zinc-300">
              <th className={compact ? 'px-3.5 py-2.5' : 'px-4 py-3'}>Date / Time</th>
              <th className={compact ? 'px-3.5 py-2.5' : 'px-4 py-3'}>Problem Title</th>
              <th className={compact ? 'px-3.5 py-2.5' : 'px-4 py-3'}>Predicted Class</th>
              <th className={`${compact ? 'px-3.5 py-2.5' : 'px-4 py-3'} text-right`}>Score</th>
              <th className={`${compact ? 'px-3.5 py-2.5' : 'px-4 py-3'} text-right`}>Confidence</th>
              <th className={`${compact ? 'px-3.5 py-2.5' : 'px-4 py-3'} text-right`}>Actions</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-zinc-200 dark:divide-zinc-800 text-sm">
            {items.map((item) => {
              const conf = formatConfidence(item.confidence);
              return (
                <tr key={item.id} className="hover:bg-zinc-50 dark:hover:bg-zinc-900/60 transition-colors">
                  <td
                    className={`${
                      compact ? 'px-3.5 py-2.5' : 'px-4 py-3.5'
                    } text-xs font-mono tabular-nums text-zinc-600 dark:text-zinc-400 whitespace-nowrap`}
                  >
                    {formatDateTime(item.createdAt)}
                  </td>
                  <td
                    className={`${
                      compact ? 'px-3.5 py-2.5' : 'px-4 py-3.5'
                    } font-medium text-zinc-950 dark:text-zinc-100 max-w-xs`}
                  >
                    <Link
                      to={`/history/${item.id}`}
                      className="hover:underline underline-offset-4 block truncate"
                    >
                      {item.title}
                    </Link>
                  </td>
                  <td className={`${compact ? 'px-3.5 py-2.5' : 'px-4 py-3.5'} whitespace-nowrap`}>
                    <DifficultyBadge difficulty={item.predicted_class} />
                  </td>
                  <td
                    className={`${
                      compact ? 'px-3.5 py-2.5' : 'px-4 py-3.5'
                    } text-right font-mono tabular-nums font-semibold text-zinc-900 dark:text-zinc-100 whitespace-nowrap`}
                  >
                    {item.score}
                  </td>
                  <td
                    className={`${
                      compact ? 'px-3.5 py-2.5' : 'px-4 py-3.5'
                    } text-right font-mono tabular-nums text-zinc-600 dark:text-zinc-400 whitespace-nowrap`}
                  >
                    {conf ?? '—'}
                  </td>
                  <td
                    className={`${
                      compact ? 'px-3.5 py-2.5' : 'px-4 py-3.5'
                    } text-right whitespace-nowrap`}
                  >
                    <div className="inline-flex items-center gap-1.5">
                      <Link
                        to={`/history/${item.id}`}
                        aria-label={`View details for ${item.title}`}
                        className="inline-flex items-center justify-center w-8 h-8 rounded border border-zinc-300 dark:border-zinc-700 text-zinc-700 dark:text-zinc-300 hover:bg-zinc-950 hover:text-white hover:border-zinc-950 dark:hover:bg-zinc-100 dark:hover:text-zinc-950 dark:hover:border-zinc-100 transition-colors"
                      >
                        <ExternalLink className="w-3.5 h-3.5" aria-hidden="true" />
                      </Link>
                      <button
                        type="button"
                        onClick={() => onDelete(item.id)}
                        aria-label={`Delete ${item.title}`}
                        className="inline-flex items-center justify-center w-8 h-8 rounded border border-zinc-300 dark:border-zinc-700 text-zinc-700 dark:text-zinc-300 hover:bg-red-700 hover:text-white hover:border-red-700 dark:hover:bg-red-600 dark:hover:border-red-600 transition-colors cursor-pointer"
                      >
                        <Trash2 className="w-3.5 h-3.5" aria-hidden="true" />
                      </button>
                    </div>
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
}
