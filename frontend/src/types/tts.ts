export type LanguageCode = 'auto' | 'en' | 'fr' | 'es' | 'de' | 'ar' | 'ary';
export type AudioFormat = 'wav' | 'mp3' | 'ogg' | 'flac';
export type AudioQuality = 'standard' | 'high' | 'ultra';

export interface VoiceInfo {
  id: string;
  name: string;
  engine: 'kokoro' | 'piper' | 'mms' | 'cloned';
  language: string;
  language_name: string;
  accent: string;
  gender: 'male' | 'female' | 'neutral';
  style: string;
  characteristics: string[];
  supported_emotions: string[];
  is_cloned: boolean;
  is_favorite: boolean;
  consent_owner?: string | null;
  sample_rate: number;
  installed: boolean;
}

export interface LanguageInfo {
  code: string;
  name: string;
  native_name: string;
  voice_count: number;
  engines: string[];
  notes: string;
}

export interface EmotionOption {
  id: string;
  label: string;
  speed_factor?: number;
  pitch_semitones?: number;
}

export interface HistoryItem {
  id: string;
  created_at: string;
  text_preview: string;
  full_text: string;
  detected_language: string;
  requested_language: string;
  detected_emotion: string;
  requested_emotion: string;
  voice_id: string;
  voice_name: string;
  engine: string;
  is_cloned: boolean;
  format: string;
  quality: string;
  duration_seconds: number;
  sample_rate: number;
  file_size_bytes: number;
  speed: number;
  pitch: number;
  volume: number;
  audio_url: string;
  waveform: number[];
  chunks_count: number;
  generation_time_ms: number;
}

export interface JobStatus {
  job_id: string;
  status: 'queued' | 'processing' | 'completed' | 'failed' | 'cancelled';
  progress: number;
  message: string;
  current_chunk: number;
  total_chunks: number;
  result?: HistoryItem | null;
  error?: string | null;
}

export interface ClonedVoiceProfile {
  id: string;
  name: string;
  language: string;
  accent: string;
  gender: 'male' | 'female' | 'neutral';
  base_voice_id: string;
  consent_confirmed: boolean;
  consent_owner: string;
  created_at: string;
  reference_duration_s: number;
  estimated_f0_hz: number;
  pitch_shift_semitones: number;
  timbre_brightness: number;
  speaking_rate_factor: number;
  is_cloned: boolean;
}
