import { useEffect, useRef, useState, type FormEvent } from 'react';
import { useLocation } from 'react-router-dom';
import { useAppContext } from '../context/AppContext';
import { ApiError, predictDifficulty } from '../services/api';
import {
  getModelLabel,
  validateProblemInput,
  type PredictionModelKey,
  type PredictionRequest,
  type PredictionResponse,
} from '../utils/predictor';
import PredictionForm from '../components/PredictionForm';
import PredictionResult from '../components/PredictionResult';

interface PrefillState {
  prefill?: PredictionRequest;
}

export default function NewPrediction() {
  const location = useLocation();
  const state = (location.state as PrefillState | null) ?? null;
  const { addPrediction, settings } = useAppContext();

  const [title, setTitle] = useState(state?.prefill?.title ?? '');
  const [description, setDescription] = useState(state?.prefill?.description ?? '');
  const [selectedModel, setSelectedModel] = useState<PredictionModelKey | ''>('');
  const [result, setResult] = useState<PredictionResponse | null>(null);
  const [resultModelName, setResultModelName] = useState<string | undefined>(undefined);
  const [savedHistoryId, setSavedHistoryId] = useState<string | undefined>(undefined);
  const [error, setError] = useState<string | null>(null);
  const [isLoading, setIsLoading] = useState(false);

  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    if (state?.prefill) {
      setTitle(state.prefill.title);
      setDescription(state.prefill.description);
      setError(null);
    }
  }, [state?.prefill]);

  useEffect(() => {
    return () => {
      abortRef.current?.abort();
    };
  }, []);

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();

    if (!selectedModel) {
      setError('Please select an available model.');
      setResult(null);
      setResultModelName(undefined);
      setSavedHistoryId(undefined);
      document.getElementById('prediction-model')?.focus();
      return;
    }

    const validation = validateProblemInput(title, description);
    if (!validation.valid) {
      setError(validation.error);
      setResult(null);
      setResultModelName(undefined);
      setSavedHistoryId(undefined);
      const targetId = !title.trim() ? 'problem-title' : 'problem-description';
      document.getElementById(targetId)?.focus();
      return;
    }

    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;

    const requestPayload: PredictionRequest = {
      ...validation.cleaned,
      model: selectedModel,
    };

    setError(null);
    setIsLoading(true);

    try {
      const prediction = await predictDifficulty(requestPayload, {
        apiUrl: settings.apiUrl,
        signal: controller.signal,
      });
      if (controller.signal.aborted) {
        return;
      }
      setResult(prediction);
      setResultModelName(getModelLabel(selectedModel));
      const saved = addPrediction(requestPayload, prediction);
      setSavedHistoryId(saved.id);
    } catch (err) {
      if (err instanceof DOMException && err.name === 'AbortError') {
        return;
      }
      setResult(null);
      setResultModelName(undefined);
      setSavedHistoryId(undefined);
      if (err instanceof ApiError || err instanceof Error) {
        setError(err.message);
      } else {
        setError('An unexpected error occurred while predicting difficulty.');
      }
    } finally {
      if (abortRef.current === controller) {
        abortRef.current = null;
        setIsLoading(false);
      }
    }
  }

  function handleClear() {
    abortRef.current?.abort();
    abortRef.current = null;
    setTitle('');
    setDescription('');
    setSelectedModel('');
    setResult(null);
    setResultModelName(undefined);
    setSavedHistoryId(undefined);
    setError(null);
    setIsLoading(false);
    document.getElementById('problem-title')?.focus();
  }

  const isCompact = settings.density === 'compact';

  return (
    <div className={isCompact ? 'space-y-4' : 'space-y-6'}>
      <header className="pb-4 border-b border-zinc-200 dark:border-zinc-800 space-y-1">
        <h1 className="text-2xl sm:text-3xl font-semibold tracking-tight text-zinc-950 dark:text-zinc-50">
          New Prediction
        </h1>
        <p className="text-sm text-zinc-600 dark:text-zinc-400">
          Enter a problem title and description to estimate its difficulty.
        </p>
      </header>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
        <div className="lg:col-span-7">
          <PredictionForm
            title={title}
            description={description}
            selectedModel={selectedModel}
            error={error}
            isLoading={isLoading}
            compact={isCompact}
            onTitleChange={(value) => {
              setTitle(value);
              if (error) setError(null);
            }}
            onDescriptionChange={(value) => {
              setDescription(value);
              if (error) setError(null);
            }}
            onModelChange={(value) => {
              setSelectedModel(value);
              if (error) setError(null);
            }}
            onSubmit={handleSubmit}
            onClear={handleClear}
          />
        </div>

        <div className="lg:col-span-5">
          <PredictionResult
            result={result}
            modelName={resultModelName}
            historyId={savedHistoryId}
            isLoading={isLoading}
            compact={isCompact}
          />
        </div>
      </div>
    </div>
  );
}
