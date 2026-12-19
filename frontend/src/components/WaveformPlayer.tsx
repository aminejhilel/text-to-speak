import React, { useEffect, useRef, useState } from 'react';
import { Download, Pause, Play, Volume2, Clock, Cpu, Sparkles, FileAudio } from 'lucide-react';
import type { HistoryItem } from '../types/tts';

interface Props {
  item: HistoryItem | null;
  darkMode: boolean;
}

function formatTime(sec: number): string {
  if (!Number.isFinite(sec) || sec < 0) return '0:00';
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  return `${m}:${s.toString().padStart(2, '0')}`;
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export const WaveformPlayer: React.FC<Props> = ({ item, darkMode }) => {
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const [isPlaying, setIsPlaying] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(0);
  const [playbackRate, setPlaybackRate] = useState(1);

  useEffect(() => {
    setIsPlaying(false);
    setCurrentTime(0);
    setDuration(item?.duration_seconds ?? 0);
    if (audioRef.current && item) {
      audioRef.current.src = `${item.audio_url}?t=${encodeURIComponent(item.created_at)}`;
      audioRef.current.playbackRate = playbackRate;
      audioRef.current.load();
    }
  }, [item?.id]);

  useEffect(() => {
    if (audioRef.current) {
      audioRef.current.playbackRate = playbackRate;
    }
  }, [playbackRate]);

  const togglePlay = () => {
    const el = audioRef.current;
    if (!el || !item) return;
    if (isPlaying) {
      el.pause();
    } else {
      el.play().catch(() => {});
    }
  };

  const handleSeek = (e: React.MouseEvent<HTMLDivElement>) => {
    const el = audioRef.current;
    if (!el || !item) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    const targetDur = el.duration || duration || item.duration_seconds;
    el.currentTime = ratio * targetDur;
    setCurrentTime(el.currentTime);
  };

  const cardBg = darkMode
    ? 'bg-slate-900/90 border-slate-800 text-slate-100'
    : 'bg-white border-slate-200 text-slate-900 shadow-sm';

  if (!item) {
    return (
      <div className={`rounded-2xl border p-6 text-center transition-colors ${cardBg}`}>
        <div className="mx-auto mb-2 flex h-11 w-11 items-center justify-center rounded-full bg-indigo-500/10 text-indigo-400">
          <Volume2 className="h-5 w-5" />
        </div>
        <p className="text-sm font-medium">No audio generated yet</p>
        <p className={`mt-1 text-xs ${darkMode ? 'text-slate-400' : 'text-slate-500'}`}>
          Enter text above and click Generate Speech to synthesize neural audio with waveform playback.
        </p>
      </div>
    );
  }

  const bars = item.waveform?.length ? item.waveform : Array.from({ length: 80 }, () => 0.35);
  const progressRatio = duration > 0 ? Math.min(1, currentTime / duration) : 0;

  return (
    <div className={`rounded-2xl border p-5 transition-colors ${cardBg}`}>
      <audio
        ref={audioRef}
        onPlay={() => setIsPlaying(true)}
        onPause={() => setIsPlaying(false)}
        onEnded={() => setIsPlaying(false)}
        onTimeUpdate={() => setCurrentTime(audioRef.current?.currentTime ?? 0)}
        onLoadedMetadata={() => {
          if (audioRef.current && Number.isFinite(audioRef.current.duration)) {
            setDuration(audioRef.current.duration);
          }
        }}
      />

      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-3">
          <button
            type="button"
            onClick={togglePlay}
            className="flex h-11 w-11 items-center justify-center rounded-full bg-indigo-600 text-white shadow-lg shadow-indigo-600/25 transition hover:bg-indigo-500 active:scale-95"
            title={isPlaying ? 'Pause' : 'Play'}
          >
            {isPlaying ? <Pause className="h-5 w-5" /> : <Play className="ml-0.5 h-5 w-5" />}
          </button>
          <div>
            <div className="flex items-center gap-2">
              <span className="text-sm font-semibold">{item.voice_name}</span>
              {item.is_cloned && (
                <span className="rounded-full bg-amber-500/15 px-2 py-0.5 text-[10px] font-semibold uppercase tracking-wider text-amber-400">
                  Cloned
                </span>
              )}
              <span className="rounded-full bg-indigo-500/15 px-2 py-0.5 text-[10px] font-semibold uppercase text-indigo-400">
                {item.detected_language.toUpperCase()}
              </span>
              <span className="rounded-full bg-emerald-500/15 px-2 py-0.5 text-[10px] font-semibold capitalize text-emerald-400">
                {item.detected_emotion}
              </span>
            </div>
            <p className={`mt-0.5 text-xs ${darkMode ? 'text-slate-400' : 'text-slate-500'}`}>
              {formatTime(currentTime)} / {formatTime(duration)}
            </p>
          </div>
        </div>

        <div className="flex items-center gap-2">
          <div className={`flex items-center rounded-lg border p-0.5 text-xs ${darkMode ? 'border-slate-800 bg-slate-950' : 'border-slate-200 bg-slate-50'}`}>
            {[0.75, 1, 1.25, 1.5, 2].map((rate) => (
              <button
                key={rate}
                type="button"
                onClick={() => setPlaybackRate(rate)}
                className={`rounded-md px-2 py-1 font-medium transition ${
                  playbackRate === rate
                    ? 'bg-indigo-600 text-white'
                    : darkMode
                      ? 'text-slate-400 hover:text-slate-200'
                      : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                {rate}x
              </button>
            ))}
          </div>

          <a
            href={`${item.audio_url}?download=true`}
            download={`voxneural_${item.id}.${item.format}`}
            className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-600 px-3 py-1.5 text-xs font-semibold text-white shadow-sm transition hover:bg-emerald-500"
          >
            <Download className="h-3.5 w-3.5" />
            Download {item.format.toUpperCase()}
          </a>
        </div>
      </div>

      {/* Interactive Waveform Timeline */}
      <div
        onClick={handleSeek}
        role="slider"
        aria-label="Audio timeline"
        aria-valuenow={Math.round(progressRatio * 100)}
        aria-valuemin={0}
        aria-valuemax={100}
        tabIndex={0}
        className="mt-4 flex h-14 cursor-pointer items-center gap-[2px] rounded-xl bg-slate-950/40 px-2 py-2"
      >
        {bars.map((amp, i) => {
          const barRatio = i / bars.length;
          const active = barRatio <= progressRatio;
          return (
            <div
              key={i}
              style={{ height: `${Math.max(10, Math.round(amp * 100))}%` }}
              className={`flex-1 rounded-full transition-colors ${
                active
                  ? 'bg-indigo-400'
                  : darkMode
                    ? 'bg-slate-700/70 hover:bg-slate-600'
                    : 'bg-slate-300 hover:bg-slate-400'
              }`}
            />
          );
        })}
      </div>

      {/* Metadata Pills */}
      <div className={`mt-3 flex flex-wrap items-center gap-4 text-[11px] ${darkMode ? 'text-slate-400' : 'text-slate-500'}`}>
        <span className="inline-flex items-center gap-1">
          <Cpu className="h-3.5 w-3.5 text-indigo-400" />
          Engine: <strong className="font-medium uppercase">{item.engine}</strong>
        </span>
        <span className="inline-flex items-center gap-1">
          <FileAudio className="h-3.5 w-3.5 text-emerald-400" />
          {item.format.toUpperCase()} · {(item.sample_rate / 1000).toFixed(1)} kHz · {formatBytes(item.file_size_bytes)}
        </span>
        <span className="inline-flex items-center gap-1">
          <Sparkles className="h-3.5 w-3.5 text-amber-400" />
          Chunks: {item.chunks_count}
        </span>
        <span className="inline-flex items-center gap-1">
          <Clock className="h-3.5 w-3.5 text-sky-400" />
          Generated in {(item.generation_time_ms / 1000).toFixed(2)}s
        </span>
      </div>
    </div>
  );
};
