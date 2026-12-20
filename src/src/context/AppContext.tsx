import { createContext, useContext, useEffect, useState, type ReactNode } from 'react';
import {
  getModelLabel,
  type AppSettings,
  type PredictionHistoryItem,
  type PredictionRequest,
  type PredictionResponse,
} from '../utils/predictor';
import {
  clearStoredHistory,
  loadHistory,
  loadSettings,
  saveHistory,
  saveSettings,
} from '../utils/storage';

interface AppContextValue {
  history: PredictionHistoryItem[];
  settings: AppSettings;
  addPrediction: (
    request: PredictionRequest,
    response: PredictionResponse
  ) => PredictionHistoryItem;
  deleteHistoryItem: (id: string) => void;
  clearHistory: () => void;
  updateSettings: (partial: Partial<AppSettings>) => void;
  toggleTheme: () => void;
}

const AppContext = createContext<AppContextValue | null>(null);

function createHistoryId(): string {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
    return crypto.randomUUID();
  }
  return `pred-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
}

export function AppProvider({ children }: { children: ReactNode }) {
  const [history, setHistory] = useState<PredictionHistoryItem[]>(() => loadHistory());
  const [settings, setSettings] = useState<AppSettings>(() => loadSettings());

  useEffect(() => {
    document.documentElement.classList.toggle('dark', settings.theme === 'dark');
  }, [settings.theme]);

  function addPrediction(
    request: PredictionRequest,
    response: PredictionResponse
  ): PredictionHistoryItem {
    const entry: PredictionHistoryItem = {
      id: createHistoryId(),
      title: request.title,
      description: request.description,
      ...(request.sample_io ? { sample_io: request.sample_io } : {}),
      predicted_class: response.predicted_class,
      score: response.score,
      ...(response.confidence !== undefined ? { confidence: response.confidence } : {}),
      createdAt: new Date().toISOString(),
      modelName: getModelLabel(request.model ?? response.model),
    };

    setHistory((prev) => {
      const next = [entry, ...prev];
      saveHistory(next);
      return next;
    });

    return entry;
  }

  function deleteHistoryItem(id: string) {
    setHistory((prev) => {
      const next = prev.filter((item) => item.id !== id);
      saveHistory(next);
      return next;
    });
  }

  function clearHistory() {
    setHistory([]);
    clearStoredHistory();
  }

  function updateSettings(partial: Partial<AppSettings>) {
    setSettings((prev) => {
      const next: AppSettings = {
        ...prev,
        ...partial,
      };
      saveSettings(next);
      return next;
    });
  }

  function toggleTheme() {
    setSettings((prev) => {
      const next: AppSettings = {
        ...prev,
        theme: prev.theme === 'dark' ? 'light' : 'dark',
      };
      saveSettings(next);
      return next;
    });
  }

  return (
    <AppContext.Provider
      value={{
        history,
        settings,
        addPrediction,
        deleteHistoryItem,
        clearHistory,
        updateSettings,
        toggleTheme,
      }}
    >
      {children}
    </AppContext.Provider>
  );
}

export function useAppContext(): AppContextValue {
  const ctx = useContext(AppContext);
  if (!ctx) {
    throw new Error('useAppContext must be used inside AppProvider');
  }
  return ctx;
}
