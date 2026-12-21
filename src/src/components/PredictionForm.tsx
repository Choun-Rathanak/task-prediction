import { type FormEvent, type KeyboardEvent } from 'react';
import { AlertCircle, ArrowRight, Loader2, RotateCcw } from 'lucide-react';
import {
  countWords,
  PREDICTION_MODELS,
  type PredictionModelKey,
} from '../utils/predictor';

interface PredictionFormProps {
  title: string;
  description: string;
  selectedModel: PredictionModelKey | '';
  error: string | null;
  isLoading: boolean;
  compact?: boolean;
  onTitleChange: (value: string) => void;
  onDescriptionChange: (value: string) => void;
  onModelChange: (value: PredictionModelKey | '') => void;
  onSubmit: (event: FormEvent<HTMLFormElement>) => void;
  onClear: () => void;
}

export default function PredictionForm({
  title,
  description,
  selectedModel,
  error,
  isLoading,
  compact = false,
  onTitleChange,
  onDescriptionChange,
  onModelChange,
  onSubmit,
  onClear,
}: PredictionFormProps) {
  const descChars = description.length;
  const descWords = countWords(description);
  const isModelMissing = !selectedModel;

  function handleShortcut(event: KeyboardEvent<HTMLTextAreaElement>) {
    if ((event.metaKey || event.ctrlKey) && event.key === 'Enter' && !isLoading && selectedModel) {
      event.preventDefault();
      event.currentTarget.form?.requestSubmit();
    }
  }

  return (
    <form
      onSubmit={onSubmit}
      noValidate
      className={`bg-white dark:bg-[#111113] border border-zinc-200 dark:border-zinc-800 rounded-lg ${
        compact ? 'p-5 space-y-4' : 'p-6 sm:p-7 space-y-5'
      }`}
    >
      <div className="space-y-1.5">
        <label htmlFor="problem-title" className="block text-sm font-semibold text-zinc-900 dark:text-zinc-100">
          Problem title <span className="text-red-700 dark:text-red-400" aria-hidden="true">*</span>
        </label>
        <input
          id="problem-title"
          name="title"
          type="text"
          autoComplete="off"
          required
          placeholder="e.g., Shortest Path with Alternating Colors"
          value={title}
          onChange={(e) => onTitleChange(e.target.value)}
          aria-invalid={Boolean(error && !title.trim())}
          className="w-full rounded-md bg-white dark:bg-zinc-950 border border-zinc-900/25 dark:border-zinc-700 px-3.5 py-2.5 text-sm text-zinc-950 dark:text-zinc-100 placeholder:text-zinc-400 dark:placeholder:text-zinc-500 transition-colors focus:outline-none focus:border-zinc-950 dark:focus:border-zinc-300 focus-visible:ring-2 focus-visible:ring-zinc-900/20 dark:focus-visible:ring-zinc-300/25"
        />
      </div>

      <div className="space-y-1.5">
        <div className="flex items-baseline justify-between gap-3">
          <label
            htmlFor="problem-description"
            className="text-sm font-semibold text-zinc-900 dark:text-zinc-100"
          >
            Problem description <span className="text-red-700 dark:text-red-400" aria-hidden="true">*</span>
          </label>
          <span className="text-xs font-mono tabular-nums text-zinc-500 dark:text-zinc-400">
            {descWords.toLocaleString()} words · {descChars.toLocaleString()} chars
          </span>
        </div>
        <textarea
          id="problem-description"
          name="description"
          rows={compact ? 6 : 8}
          required
          placeholder="Paste the problem statement, constraints, and input/output format..."
          value={description}
          onChange={(e) => onDescriptionChange(e.target.value)}
          onKeyDown={handleShortcut}
          aria-invalid={Boolean(error && !description.trim())}
          className="w-full min-h-[160px] resize-y rounded-md bg-white dark:bg-zinc-950 border border-zinc-900/25 dark:border-zinc-700 px-3.5 py-2.5 text-sm text-zinc-950 dark:text-zinc-100 leading-relaxed placeholder:text-zinc-400 dark:placeholder:text-zinc-500 transition-colors focus:outline-none focus:border-zinc-950 dark:focus:border-zinc-300 focus-visible:ring-2 focus-visible:ring-zinc-900/20 dark:focus-visible:ring-zinc-300/25"
        />
      </div>

      {error && (
        <div
          role="alert"
          className="flex items-start gap-2.5 rounded-md bg-red-50 dark:bg-red-950/40 border border-red-300 dark:border-red-500/40 px-3.5 py-3 text-sm text-red-900 dark:text-red-200 leading-relaxed"
        >
          <AlertCircle className="w-4 h-4 text-red-700 dark:text-red-400 shrink-0 mt-0.5" aria-hidden="true" />
          <span>{error}</span>
        </div>
      )}

      <div className="pt-3 border-t border-zinc-200 dark:border-zinc-800 space-y-3">
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1.5">
          <label
            htmlFor="prediction-model"
            className="text-xs font-semibold text-zinc-900 dark:text-zinc-100 whitespace-nowrap"
          >
            Prediction model
          </label>
          <select
            id="prediction-model"
            name="model"
            value={selectedModel}
            onChange={(e) => onModelChange(e.target.value as PredictionModelKey | '')}
            disabled={isLoading}
            className="w-full sm:w-48 rounded-md bg-zinc-50 dark:bg-zinc-950 border border-zinc-300 dark:border-zinc-700 px-2.5 py-1.5 text-xs font-medium text-zinc-950 dark:text-zinc-100 transition-colors focus:outline-none focus:border-zinc-950 dark:focus:border-zinc-300 disabled:opacity-60 cursor-pointer"
          >
            <option value="">Select a model</option>
            {PREDICTION_MODELS.map((model) => (
              <option key={model.value} value={model.value}>
                {model.label}
              </option>
            ))}
          </select>
          {isModelMissing && (
            <span
              className="text-xs text-zinc-600 dark:text-zinc-400"
              data-testid="model-required-message"
            >
              Please select an available model.
            </span>
          )}
        </div>

        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <div className="flex flex-col sm:flex-row sm:items-center gap-2.5">
            <button
              type="submit"
              disabled={isLoading || isModelMissing}
              className="inline-flex items-center justify-center gap-2 min-h-[44px] px-5 py-2.5 rounded-md bg-zinc-950 dark:bg-zinc-100 text-white dark:text-zinc-950 text-sm font-semibold hover:bg-zinc-800 dark:hover:bg-white transition-colors disabled:opacity-50 disabled:cursor-not-allowed whitespace-nowrap shrink-0 cursor-pointer focus:outline-none focus-visible:ring-2 focus-visible:ring-zinc-950 dark:focus-visible:ring-zinc-300 focus-visible:ring-offset-2 dark:focus-visible:ring-offset-[#111113]"
            >
              {isLoading ? (
                <>
                  <Loader2 className="w-4 h-4 animate-spin shrink-0" aria-hidden="true" />
                  <span>Analyzing problem...</span>
                </>
              ) : (
                <>
                  <span>Predict Difficulty</span>
                  <ArrowRight className="w-4 h-4 shrink-0" aria-hidden="true" />
                </>
              )}
            </button>

            <button
              type="button"
              onClick={onClear}
              className="inline-flex items-center justify-center gap-2 min-h-[44px] px-4 py-2.5 rounded-md bg-white dark:bg-zinc-900 border border-zinc-900 dark:border-zinc-700 text-zinc-900 dark:text-zinc-100 text-sm font-medium hover:bg-zinc-100 dark:hover:bg-zinc-800 transition-colors whitespace-nowrap shrink-0 cursor-pointer focus:outline-none focus-visible:ring-2 focus-visible:ring-zinc-950 dark:focus-visible:ring-zinc-300 focus-visible:ring-offset-2 dark:focus-visible:ring-offset-[#111113]"
            >
              <RotateCcw className="w-4 h-4 shrink-0" aria-hidden="true" />
              <span>Clear</span>
            </button>
          </div>

          <span className="hidden sm:inline text-xs text-zinc-400 dark:text-zinc-500">
            Ctrl/Cmd + Enter to predict
          </span>
        </div>
      </div>
    </form>
  );
}
