import { Link, useNavigate, useParams } from 'react-router-dom';
import { ArrowLeft, RotateCw, Trash2 } from 'lucide-react';
import { useAppContext } from '../context/AppContext';
import {
  formatConfidence,
  formatDateTime,
  getDifficultyMeta,
} from '../utils/predictor';
import DifficultyBadge from '../components/DifficultyBadge';

export default function PredictionDetails() {
  const { id } = useParams<{ id: string }>();
  const navigate = useNavigate();
  const { history, deleteHistoryItem } = useAppContext();

  const item = history.find((entry) => entry.id === id);

  if (!item) {
    return (
      <div className="bg-white dark:bg-[#111113] border border-zinc-200 dark:border-zinc-800 rounded-lg py-14 px-6 text-center space-y-3">
        <h1 className="text-xl font-semibold text-zinc-950 dark:text-zinc-50">Prediction not found</h1>
        <p className="text-sm text-zinc-600 dark:text-zinc-400">
          This record may have been deleted from your browser&apos;s local storage.
        </p>
        <div className="pt-2">
          <Link
            to="/history"
            className="inline-flex items-center gap-1.5 px-4 py-2 rounded-md bg-zinc-950 dark:bg-zinc-100 text-white dark:text-zinc-950 text-sm font-medium hover:bg-zinc-800 dark:hover:bg-white"
          >
            <ArrowLeft className="w-4 h-4" aria-hidden="true" />
            <span>Back to Prediction History</span>
          </Link>
        </div>
      </div>
    );
  }

  const currentItem = item;
  const meta = getDifficultyMeta(currentItem.predicted_class);
  const confidenceText = formatConfidence(currentItem.confidence);

  function handlePredictAgain() {
    navigate('/predict', {
      state: {
        prefill: {
          title: currentItem.title,
          description: currentItem.description,
          sample_io: currentItem.sample_io ?? '',
        },
      },
    });
  }

  function handleDelete() {
    deleteHistoryItem(currentItem.id);
    navigate('/history');
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3 pb-4 border-b border-zinc-200 dark:border-zinc-800">
        <Link
          to="/history"
          className="inline-flex items-center gap-1.5 text-sm font-medium text-zinc-700 dark:text-zinc-300 hover:text-zinc-950 dark:hover:text-white"
        >
          <ArrowLeft className="w-4 h-4" aria-hidden="true" />
          <span>Back to History</span>
        </Link>

        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={handlePredictAgain}
            className="inline-flex items-center gap-1.5 px-4 py-2 rounded-md bg-zinc-950 dark:bg-zinc-100 text-white dark:text-zinc-950 text-sm font-semibold hover:bg-zinc-800 dark:hover:bg-white cursor-pointer whitespace-nowrap"
          >
            <RotateCw className="w-4 h-4" aria-hidden="true" />
            <span>Predict Again</span>
          </button>
          <button
            type="button"
            onClick={handleDelete}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-md bg-white dark:bg-zinc-900 border border-red-300 dark:border-red-500/40 text-red-800 dark:text-red-300 text-sm font-medium hover:bg-red-50 dark:hover:bg-red-950/40 cursor-pointer whitespace-nowrap"
          >
            <Trash2 className="w-4 h-4" aria-hidden="true" />
            <span>Delete</span>
          </button>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
        <article className="lg:col-span-8 bg-white dark:bg-[#111113] border border-zinc-200 dark:border-zinc-800 rounded-lg p-6 sm:p-7 space-y-6">
          <div className="space-y-2">
            <p className="text-xs font-mono text-zinc-500 dark:text-zinc-400">
              {formatDateTime(item.createdAt)}
            </p>
            <h1 className="text-2xl font-semibold tracking-tight text-zinc-950 dark:text-zinc-50 leading-snug">
              {item.title}
            </h1>
          </div>

          <div className="space-y-2 pt-4 border-t border-zinc-200 dark:border-zinc-800">
            <h2 className="text-xs font-semibold text-zinc-600 dark:text-zinc-400">Problem description</h2>
            <p className="text-sm text-zinc-800 dark:text-zinc-200 leading-relaxed whitespace-pre-wrap">
              {item.description}
            </p>
          </div>

          {item.sample_io && (
            <div className="space-y-2 pt-4 border-t border-zinc-200 dark:border-zinc-800">
              <h2 className="text-xs font-semibold text-zinc-600 dark:text-zinc-400">Sample input / output</h2>
              <pre className="p-4 rounded-md bg-zinc-100 dark:bg-zinc-950 border border-zinc-200 dark:border-zinc-800 text-xs font-mono text-zinc-900 dark:text-zinc-200 overflow-x-auto whitespace-pre-wrap">
                {item.sample_io}
              </pre>
            </div>
          )}
        </article>

        <aside className="lg:col-span-4 bg-white dark:bg-[#111113] border border-zinc-200 dark:border-zinc-800 rounded-lg p-6 space-y-5">
          <h2 className="text-sm font-semibold text-zinc-900 dark:text-zinc-100 pb-3 border-b border-zinc-200 dark:border-zinc-800">
            Prediction Summary
          </h2>

          <div className="space-y-4">
            <div>
              <p className="text-xs text-zinc-500 dark:text-zinc-400 mb-1.5">Predicted class</p>
              <DifficultyBadge difficulty={item.predicted_class} showRawKey />
              <p className="mt-2 text-xs text-zinc-600 dark:text-zinc-400 leading-relaxed">{meta.summary}</p>
            </div>

            <div className="grid grid-cols-2 gap-3 pt-4 border-t border-zinc-200 dark:border-zinc-800">
              <div>
                <p className="text-xs text-zinc-500 dark:text-zinc-400">Numeric score</p>
                <p className="mt-0.5 text-2xl font-semibold font-mono tabular-nums text-zinc-950 dark:text-zinc-50">
                  {item.score}
                </p>
              </div>
              {confidenceText !== null && (
                <div>
                  <p className="text-xs text-zinc-500 dark:text-zinc-400">Confidence</p>
                  <p className="mt-0.5 text-2xl font-semibold font-mono tabular-nums text-zinc-950 dark:text-zinc-50">
                    {confidenceText}
                  </p>
                </div>
              )}
            </div>

            <div className="pt-4 border-t border-zinc-200 dark:border-zinc-800 space-y-1.5 text-xs">
              <p className="text-zinc-500 dark:text-zinc-400">Model information</p>
              <p className="font-semibold text-zinc-900 dark:text-zinc-100">{item.modelName}</p>
              <p className="text-zinc-600 dark:text-zinc-400 leading-relaxed">
                Text vectorization via TF-IDF n-grams followed by a calibrated Support
                Vector Machine classifier.
              </p>
            </div>
          </div>
        </aside>
      </div>
    </div>
  );
}
