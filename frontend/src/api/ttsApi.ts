import type {
  AudioFormat,
  AudioQuality,
  ClonedVoiceProfile,
  EmotionOption,
  HistoryItem,
  JobStatus,
  LanguageCode,
  LanguageInfo,
  VoiceInfo,
} from '../types/tts';

const API_BASE = '/api/tts';

async function jsonFetch<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const err = await res.json();
      detail = err.detail || detail;
    } catch {
      // ignore
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export const ttsApi = {
  health: () => jsonFetch<{ status: string; voices_installed: number; languages_supported: string[]; engines: string[] }>('/api/health'),
  getVoices: (language?: string) =>
    jsonFetch<VoiceInfo[]>(`${API_BASE}/voices${language && language !== 'auto' ? `?language=${encodeURIComponent(language)}` : ''}`),
  toggleFavorite: (voiceId: string) =>
    jsonFetch<{ voice_id: string; is_favorite: boolean }>(`${API_BASE}/voices/${encodeURIComponent(voiceId)}/favorite`, { method: 'POST' }),
  getLanguages: () => jsonFetch<LanguageInfo[]>(`${API_BASE}/languages`),
  getEmotions: () => jsonFetch<EmotionOption[]>(`${API_BASE}/emotions`),
  getHistory: () => jsonFetch<HistoryItem[]>(`${API_BASE}/history`),
  deleteHistory: (id: string) => jsonFetch<{ deleted: boolean }>(`${API_BASE}/history/${encodeURIComponent(id)}`, { method: 'DELETE' }),

  generate: (payload: {
    text: string;
    language: LanguageCode;
    voice_id?: string | null;
    speed: number;
    pitch: number;
    volume: number;
    emotion: string;
    format: AudioFormat;
    quality: AudioQuality;
    normalize_text: boolean;
    natural_pauses: boolean;
    background?: boolean;
  }) =>
    jsonFetch<{ mode: 'sync' | 'async'; item?: HistoryItem; job?: JobStatus }>(`${API_BASE}/generate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  getJobStatus: (jobId: string) => jsonFetch<JobStatus>(`${API_BASE}/jobs/${encodeURIComponent(jobId)}`),
  cancelJob: (jobId: string) => jsonFetch<{ cancelled: boolean }>(`${API_BASE}/jobs/${encodeURIComponent(jobId)}/cancel`, { method: 'POST' }),

  batchGenerate: (payload: {
    items: { title: string; text: string }[];
    language: LanguageCode;
    voice_id?: string | null;
    speed: number;
    pitch: number;
    volume: number;
    emotion: string;
    format: AudioFormat;
    quality: AudioQuality;
    normalize_text: boolean;
    natural_pauses: boolean;
  }) =>
    jsonFetch<HistoryItem[]>(`${API_BASE}/batch`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  previewVoice: async (voiceId: string, language?: string): Promise<string> => {
    const res = await fetch(`${API_BASE}/preview`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ voice_id: voiceId, language: language || null }),
    });
    if (!res.ok) {
      let detail = `Preview failed (${res.status})`;
      try {
        const err = await res.json();
        detail = err.detail || detail;
      } catch {
        // ignore
      }
      throw new Error(detail);
    }
    const blob = await res.blob();
    return URL.createObjectURL(blob);
  },

  getClonedProfiles: () => jsonFetch<ClonedVoiceProfile[]>(`${API_BASE}/clone`),
  createClonedProfile: async (formData: FormData): Promise<ClonedVoiceProfile> => {
    const res = await fetch(`${API_BASE}/clone`, {
      method: 'POST',
      body: formData,
    });
    if (!res.ok) {
      let detail = `Cloning failed (${res.status})`;
      try {
        const err = await res.json();
        detail = err.detail || detail;
      } catch {
        // ignore
      }
      throw new Error(detail);
    }
    return res.json() as Promise<ClonedVoiceProfile>;
  },
  deleteClonedProfile: (id: string) =>
    jsonFetch<{ deleted: boolean }>(`${API_BASE}/clone/${encodeURIComponent(id)}`, { method: 'DELETE' }),
};
