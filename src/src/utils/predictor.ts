export const DIFFICULTY_CLASSES = [
  { key: 'easy', label: 'Easy', score: 0, color: '#22c55e' },
  { key: 'medium', label: 'Medium', score: 1, color: '#3b82f6' },
  { key: 'hard', label: 'Hard', score: 2, color: '#ef4444' },
] as const;

export type KnownDifficultyClass = (typeof DIFFICULTY_CLASSES)[number]['key'];

export const PREDICTION_MODELS = [
  { value: 'logistic_regression', label: 'Logistic Regression' },
  { value: 'linear_svm', label: 'Linear SVM' },
] as const;

export type PredictionModelKey = (typeof PREDICTION_MODELS)[number]['value'];

export type LayoutDensity = 'comfortable' | 'compact';
export type ThemeMode = 'light' | 'dark';

export interface PredictionRequest {
  title: string;
  description: string;
  model?: PredictionModelKey;
  sample_io?: string;
}

export interface PredictionResponse {
  predicted_class: string;
  score: number;
  confidence?: number;
  model?: string;
}

export interface PredictionHistoryItem {
  id: string;
  title: string;
  description: string;
  sample_io?: string;
  predicted_class: string;
  score: number;
  confidence?: number;
  createdAt: string;
  modelName: string;
}

export interface AppSettings {
  apiUrl: string;
  density: LayoutDensity;
  theme: ThemeMode;
}

export interface DifficultyMeta {
  key: KnownDifficultyClass | string;
  label: string;
  score: number;
  textClass: string;
  swatchClass: string;
  borderClass: string;
  bgTintClass: string;
  hex: string;
  summary: string;
}

export const DEFAULT_API_URL = 'http://localhost:8000';
export const DEFAULT_MODEL_NAME = 'TF-IDF + Linear SVM';
export const MODEL_UNAVAILABLE_MESSAGE = 'Model unavailable. Please select another model.';

export function getModelLabel(modelKey?: string): string {
  const match = PREDICTION_MODELS.find((m) => m.value === modelKey);
  if (match) {
    return match.label;
  }
  return DEFAULT_MODEL_NAME;
}

export const DIFFICULTY_ORDER: readonly KnownDifficultyClass[] = DIFFICULTY_CLASSES.map(
  (item) => item.key
);

export const DIFFICULTY_META: Record<KnownDifficultyClass, DifficultyMeta> = {
  easy: {
    key: 'easy',
    label: 'Easy',
    score: 0,
    textClass: 'text-emerald-800',
    swatchClass: 'bg-[#22c55e]',
    borderClass: 'border-emerald-600/35',
    bgTintClass: 'bg-emerald-50',
    hex: '#22c55e',
    summary: 'Introductory implementation, basic math, sorting, or direct simulation.',
  },
  medium: {
    key: 'medium',
    label: 'Medium',
    score: 1,
    textClass: 'text-blue-800',
    swatchClass: 'bg-[#3b82f6]',
    borderClass: 'border-blue-600/35',
    bgTintClass: 'bg-blue-50',
    hex: '#3b82f6',
    summary: 'Standard algorithms such as greedy, hash maps, binary search, or BFS/DFS.',
  },
  hard: {
    key: 'hard',
    label: 'Hard',
    score: 2,
    textClass: 'text-red-800',
    swatchClass: 'bg-[#ef4444]',
    borderClass: 'border-red-600/35',
    bgTintClass: 'bg-red-50',
    hex: '#ef4444',
    summary: 'Advanced dynamic programming, segment trees, complex graph theory, or deep math.',
  },
};

export function resolveApiBaseUrl(rawUrl?: string): string {
  const trimmed = rawUrl?.trim();
  if (!trimmed) {
    return DEFAULT_API_URL;
  }
  return trimmed.replace(/\/+$/, '');
}

export function normalizeDifficultyClass(value: string): string {
  return value.trim().toLowerCase().replace(/[\s-]+/g, '_');
}

export function getDifficultyMeta(predictedClass: string): DifficultyMeta {
  const normalized = normalizeDifficultyClass(predictedClass);
  if (normalized in DIFFICULTY_META) {
    return DIFFICULTY_META[normalized as KnownDifficultyClass];
  }
  const readable = normalized
    .split('_')
    .filter(Boolean)
    .map((part) => part.charAt(0).toUpperCase() + part.slice(1))
    .join(' ');
  return {
    key: normalized || 'unknown',
    label: readable || 'Unknown',
    score: -1,
    textClass: 'text-zinc-900',
    swatchClass: 'bg-zinc-600',
    borderClass: 'border-zinc-400',
    bgTintClass: 'bg-zinc-100',
    hex: '#52525b',
    summary: 'Custom difficulty label returned by the prediction backend.',
  };
}

export function countWords(text: string): number {
  const trimmed = text.trim();
  if (!trimmed) {
    return 0;
  }
  return trimmed.split(/\s+/).length;
}

export interface ValidationResult {
  valid: boolean;
  error: string | null;
  cleaned: PredictionRequest;
}

export function validateProblemInput(
  title: string,
  description: string,
  sampleIo = ''
): ValidationResult {
  const cleanedTitle = title.trim();
  const cleanedDescription = description.trim();
  const cleanedSample = sampleIo.trim();

  if (!cleanedTitle && !cleanedDescription) {
    return {
      valid: false,
      error: 'Please enter both a problem title and a problem description.',
      cleaned: {
        title: cleanedTitle,
        description: cleanedDescription,
        ...(cleanedSample ? { sample_io: cleanedSample } : {}),
      },
    };
  }
  if (!cleanedTitle) {
    return {
      valid: false,
      error: 'Please enter a problem title before predicting difficulty.',
      cleaned: {
        title: cleanedTitle,
        description: cleanedDescription,
        ...(cleanedSample ? { sample_io: cleanedSample } : {}),
      },
    };
  }
  if (!cleanedDescription) {
    return {
      valid: false,
      error: 'Please enter a problem description before predicting difficulty.',
      cleaned: {
        title: cleanedTitle,
        description: cleanedDescription,
        ...(cleanedSample ? { sample_io: cleanedSample } : {}),
      },
    };
  }

  return {
    valid: true,
    error: null,
    cleaned: {
      title: cleanedTitle,
      description: cleanedDescription,
      ...(cleanedSample ? { sample_io: cleanedSample } : {}),
    },
  };
}

export function parsePredictionResponse(payload: unknown): PredictionResponse {
  if (!payload || typeof payload !== 'object') {
    throw new Error('The server returned an unexpected response format.');
  }

  const record = payload as Record<string, unknown>;
  const predictedClass = record.predicted_class;
  const score = record.score;
  const rawConfidence = record.confidence;

  if (typeof predictedClass !== 'string' || !predictedClass.trim()) {
    throw new Error('The server response is missing a valid predicted_class.');
  }

  if (typeof score !== 'number' || !Number.isFinite(score)) {
    throw new Error('The server response is missing a valid numeric score.');
  }

  let confidence: number | undefined;
  if (typeof rawConfidence === 'number' && Number.isFinite(rawConfidence)) {
    confidence = rawConfidence >= 0 && rawConfidence <= 1 ? rawConfidence : rawConfidence / 100;
    if (confidence < 0 || confidence > 1) {
      confidence = undefined;
    }
  }

  const rawModel = record.model;
  return {
    predicted_class: predictedClass.trim(),
    score,
    ...(confidence !== undefined ? { confidence } : {}),
    ...(typeof rawModel === 'string' && rawModel.trim() ? { model: rawModel.trim() } : {}),
  };
}

export function formatConfidence(confidence?: number): string | null {
  if (typeof confidence !== 'number' || !Number.isFinite(confidence)) {
    return null;
  }
  return `${(confidence * 100).toFixed(1)}%`;
}

export function formatDateTime(iso: string): string {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) {
    return iso;
  }
  return date.toLocaleString(undefined, {
    year: 'numeric',
    month: 'short',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  });
}

function extractDetailText(body: unknown): string {
  if (typeof body === 'string') {
    return body.trim();
  }
  if (body && typeof body === 'object') {
    const record = body as Record<string, unknown>;
    if (typeof record.detail === 'string') {
      return record.detail.trim();
    }
    if (Array.isArray(record.detail) && record.detail.length > 0) {
      const first = record.detail[0] as Record<string, unknown> | undefined;
      if (first && typeof first.msg === 'string') {
        return first.msg.trim();
      }
    }
    if (typeof record.message === 'string') {
      return record.message.trim();
    }
    if (typeof record.error === 'string') {
      return record.error.trim();
    }
  }
  return '';
}

export function isModelUnavailableError(status: number, body: unknown): boolean {
  const text = extractDetailText(body).toLowerCase();
  if (!text) {
    return false;
  }
  const mentionsModel = /model|logistic_regression|linear_svm|classifier/.test(text);
  const mentionsUnavailable =
    /unavail|not available|not found|not loaded|missing|unsupported|unknown|invalid|disabled|not trained/.test(
      text
    );
  return mentionsModel && (mentionsUnavailable || status === 404 || status === 503 || status === 400);
}

export function extractErrorMessage(status: number, body: unknown): string {
  if (isModelUnavailableError(status, body)) {
    return MODEL_UNAVAILABLE_MESSAGE;
  }

  const detail = extractDetailText(body);
  if (detail) {
    return `Request failed (${status}): ${detail}`;
  }

  return `The prediction API returned an error (HTTP ${status}). Please check the backend logs and try again.`;
}

export function filterAndSortHistory(
  items: PredictionHistoryItem[],
  options: {
    search: string;
    difficulty: string;
    sort: 'newest' | 'oldest';
  }
): PredictionHistoryItem[] {
  const query = options.search.trim().toLowerCase();
  const normalizedFilter = options.difficulty === 'all' ? 'all' : normalizeDifficultyClass(options.difficulty);

  return [...items]
    .filter((item) => {
      if (normalizedFilter !== 'all' && normalizeDifficultyClass(item.predicted_class) !== normalizedFilter) {
        return false;
      }
      if (!query) {
        return true;
      }
      return (
        item.title.toLowerCase().includes(query) ||
        item.description.toLowerCase().includes(query) ||
        item.predicted_class.toLowerCase().includes(query)
      );
    })
    .sort((a, b) => {
      const timeA = new Date(a.createdAt).getTime();
      const timeB = new Date(b.createdAt).getTime();
      return options.sort === 'newest' ? timeB - timeA : timeA - timeB;
    });
}

function escapeCsvCell(value: string | number | undefined): string {
  const str = value === undefined ? '' : String(value);
  if (/[",\n\r]/.test(str)) {
    return `"${str.replace(/"/g, '""')}"`;
  }
  return str;
}

export function buildHistoryCsv(items: PredictionHistoryItem[]): string {
  const header = ['Date', 'Title', 'Predicted Class', 'Score', 'Confidence', 'Model', 'Description', 'Sample I/O'];
  const rows = items.map((item) => [
    escapeCsvCell(item.createdAt),
    escapeCsvCell(item.title),
    escapeCsvCell(item.predicted_class),
    escapeCsvCell(item.score),
    escapeCsvCell(item.confidence !== undefined ? `${(item.confidence * 100).toFixed(1)}%` : ''),
    escapeCsvCell(item.modelName),
    escapeCsvCell(item.description),
    escapeCsvCell(item.sample_io ?? ''),
  ]);
  return [header.join(','), ...rows.map((row) => row.join(','))].join('\n');
}
