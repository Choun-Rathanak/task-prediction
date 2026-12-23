import {
  DEFAULT_API_URL,
  resolveApiBaseUrl,
  type AppSettings,
  type PredictionHistoryItem,
} from './predictor';

const HISTORY_STORAGE_KEY = 'cp_difficulty_prediction_history_v1';
const SETTINGS_STORAGE_KEY = 'cp_difficulty_predictor_settings_v1';

export function getDefaultSettings(): AppSettings {
  return {
    apiUrl: resolveApiBaseUrl(import.meta.env?.VITE_API_URL ?? DEFAULT_API_URL),
    density: 'comfortable',
    theme: 'light',
  };
}

export function loadHistory(): PredictionHistoryItem[] {
  try {
    const raw = window.localStorage.getItem(HISTORY_STORAGE_KEY);
    if (!raw) {
      return [];
    }
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) {
      return [];
    }
    return parsed.filter(
      (item): item is PredictionHistoryItem =>
        Boolean(item) &&
        typeof item.id === 'string' &&
        typeof item.title === 'string' &&
        typeof item.description === 'string' &&
        typeof item.predicted_class === 'string' &&
        typeof item.score === 'number' &&
        typeof item.createdAt === 'string'
    );
  } catch {
    return [];
  }
}

export function saveHistory(items: PredictionHistoryItem[]): void {
  try {
    window.localStorage.setItem(HISTORY_STORAGE_KEY, JSON.stringify(items));
  } catch {
    // Ignore storage quota errors gracefully
  }
}

export function clearStoredHistory(): void {
  try {
    window.localStorage.removeItem(HISTORY_STORAGE_KEY);
  } catch {
    // Ignore storage errors
  }
}

export function loadSettings(): AppSettings {
  const defaults = getDefaultSettings();
  try {
    const raw = window.localStorage.getItem(SETTINGS_STORAGE_KEY);
    if (!raw) {
      return defaults;
    }
    const parsed = JSON.parse(raw) as Partial<AppSettings>;
    return {
      apiUrl: parsed.apiUrl ? resolveApiBaseUrl(parsed.apiUrl) : defaults.apiUrl,
      density: parsed.density === 'compact' ? 'compact' : 'comfortable',
      theme: parsed.theme === 'dark' ? 'dark' : 'light',
    };
  } catch {
    return defaults;
  }
}

export function saveSettings(settings: AppSettings): void {
  try {
    window.localStorage.setItem(
      SETTINGS_STORAGE_KEY,
      JSON.stringify({
        apiUrl: resolveApiBaseUrl(settings.apiUrl),
        density: settings.density,
        theme: settings.theme === 'dark' ? 'dark' : 'light',
      })
    );
  } catch {
    // Ignore storage errors
  }
}
