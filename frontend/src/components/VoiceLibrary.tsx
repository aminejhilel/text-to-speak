import React, { useMemo, useRef, useState } from 'react';
import { Loader2, Play, Search, Star, CheckCircle2 } from 'lucide-react';
import type { VoiceInfo } from '../types/tts';
import { ttsApi } from '../api/ttsApi';

interface Props {
  voices: VoiceInfo[];
  selectedVoiceId: string;
  onSelectVoice: (voiceId: string) => void;
  onToggleFavorite: (voiceId: string) => void;
  darkMode: boolean;
}

export const VoiceLibrary: React.FC<Props> = ({
  voices,
  selectedVoiceId,
  onSelectVoice,
  onToggleFavorite,
  darkMode,
}) => {
  const [search, setSearch] = useState('');
  const [langFilter, setLangFilter] = useState('all');
  const [genderFilter, setGenderFilter] = useState('all');
  const [favOnly, setFavOnly] = useState(false);
  const [previewingId, setPreviewingId] = useState<string | null>(null);
  const previewAudioRef = useRef<HTMLAudioElement | null>(null);

  const filtered = useMemo(() => {
    return voices.filter((v) => {
      if (favOnly && !v.is_favorite) return false;
      if (langFilter !== 'all') {
        if (langFilter === 'ary' && v.language !== 'ar' && v.language !== 'ary') return false;
        if (langFilter !== 'ary' && v.language !== langFilter) return false;
      }
      if (genderFilter !== 'all' && v.gender !== genderFilter) return false;
      if (search.trim()) {
        const q = search.toLowerCase();
        const hay = `${v.name} ${v.language_name} ${v.accent} ${v.style} ${v.engine}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
  }, [voices, favOnly, langFilter, genderFilter, search]);

  const handlePreview = async (e: React.MouseEvent, voice: VoiceInfo) => {
    e.stopPropagation();
    if (previewingId === voice.id) return;
    setPreviewingId(voice.id);
    try {
      const url = await ttsApi.previewVoice(voice.id, langFilter === 'ary' ? 'ary' : voice.language);
      if (previewAudioRef.current) {
        previewAudioRef.current.pause();
      }
      const audio = new Audio(url);
      previewAudioRef.current = audio;
      audio.onended = () => {
        setPreviewingId(null);
        URL.revokeObjectURL(url);
      };
      audio.onerror = () => {
        setPreviewingId(null);
        URL.revokeObjectURL(url);
      };
      await audio.play();
    } catch {
      setPreviewingId(null);
    }
  };

  const inputCls = darkMode
    ? 'bg-slate-950 border-slate-800 text-slate-100 placeholder-slate-500'
    : 'bg-slate-50 border-slate-200 text-slate-900 placeholder-slate-400';

  return (
    <div className="flex h-full flex-col gap-3">
      <div className="relative">
        <Search className="pointer-events-none absolute left-3 top-2.5 h-4 w-4 text-slate-400" />
        <input
          type="text"
          value={search}
          onChange={(e) => setSearch(e.target.value)}
          placeholder="Search voices, accents, styles..."
          className={`w-full rounded-xl border py-2 pl-9 pr-3 text-xs outline-none focus:border-indigo-500 ${inputCls}`}
        />
      </div>

      <div className="flex flex-wrap items-center gap-1.5">
        <select
          value={langFilter}
          onChange={(e) => setLangFilter(e.target.value)}
          className={`rounded-lg border px-2 py-1 text-xs outline-none ${inputCls}`}
        >
          <option value="all">All Languages</option>
          <option value="en">English</option>
          <option value="fr">French</option>
          <option value="es">Spanish</option>
          <option value="de">German</option>
          <option value="ar">Arabic (MSA)</option>
          <option value="ary">Moroccan Darija</option>
        </select>

        <select
          value={genderFilter}
          onChange={(e) => setGenderFilter(e.target.value)}
          className={`rounded-lg border px-2 py-1 text-xs outline-none ${inputCls}`}
        >
          <option value="all">All Genders</option>
          <option value="female">Female</option>
          <option value="male">Male</option>
        </select>

        <button
          type="button"
          onClick={() => setFavOnly(!favOnly)}
          className={`inline-flex items-center gap-1 rounded-lg border px-2 py-1 text-xs font-medium transition ${
            favOnly
              ? 'border-amber-500/40 bg-amber-500/15 text-amber-400'
              : darkMode
                ? 'border-slate-800 bg-slate-950 text-slate-400 hover:text-slate-200'
                : 'border-slate-200 bg-slate-50 text-slate-600'
          }`}
        >
          <Star className="h-3 w-3" />
          Favorites
        </button>
      </div>

      <div className="flex-1 space-y-2 overflow-y-auto pr-1">
        {filtered.length === 0 ? (
          <p className="py-8 text-center text-xs text-slate-500">No installed voices match your filter.</p>
        ) : (
          filtered.map((voice) => {
            const isSelected = voice.id === selectedVoiceId;
            return (
              <div
                key={voice.id}
                onClick={() => onSelectVoice(voice.id)}
                className={`group cursor-pointer rounded-xl border p-3 transition ${
                  isSelected
                    ? 'border-indigo-500 bg-indigo-500/10'
                    : darkMode
                      ? 'border-slate-800/80 bg-slate-950/60 hover:border-slate-700'
                      : 'border-slate-200 bg-slate-50 hover:border-slate-300'
                }`}
              >
                <div className="flex items-start justify-between gap-2">
                  <div className="min-w-0">
                    <div className="flex items-center gap-1.5">
                      <span className="truncate text-xs font-semibold">{voice.name}</span>
                      {isSelected && <CheckCircle2 className="h-3.5 w-3.5 shrink-0 text-indigo-400" />}
                    </div>
                    <p className={`mt-0.5 text-[11px] ${darkMode ? 'text-slate-400' : 'text-slate-500'}`}>
                      {voice.language_name} · {voice.accent} · {voice.gender}
                    </p>
                  </div>

                  <div className="flex items-center gap-1">
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation();
                        onToggleFavorite(voice.id);
                      }}
                      className={`rounded-lg p-1.5 transition ${
                        voice.is_favorite ? 'text-amber-400' : 'text-slate-500 hover:text-amber-400'
                      }`}
                      title="Toggle favorite"
                    >
                      <Star className={`h-3.5 w-3.5 ${voice.is_favorite ? 'fill-amber-400' : ''}`} />
                    </button>
                    <button
                      type="button"
                      onClick={(e) => handlePreview(e, voice)}
                      className={`rounded-lg p-1.5 transition ${
                        darkMode
                          ? 'bg-slate-800 text-slate-200 hover:bg-indigo-600 hover:text-white'
                          : 'bg-slate-200 text-slate-700 hover:bg-indigo-600 hover:text-white'
                      }`}
                      title="Preview voice"
                    >
                      {previewingId === voice.id ? (
                        <Loader2 className="h-3.5 w-3.5 animate-spin" />
                      ) : (
                        <Play className="h-3.5 w-3.5" />
                      )}
                    </button>
                  </div>
                </div>

                <div className="mt-2 flex flex-wrap items-center gap-1">
                  <span
                    className={`rounded px-1.5 py-0.5 text-[10px] font-medium uppercase ${
                      voice.engine === 'kokoro'
                        ? 'bg-violet-500/15 text-violet-400'
                        : voice.engine === 'cloned'
                          ? 'bg-amber-500/15 text-amber-400'
                          : 'bg-sky-500/15 text-sky-400'
                    }`}
                  >
                    {voice.engine}
                  </span>
                  <span className={`rounded px-1.5 py-0.5 text-[10px] ${darkMode ? 'bg-slate-800 text-slate-300' : 'bg-slate-200 text-slate-700'}`}>
                    {voice.style}
                  </span>
                </div>
              </div>
            );
          })
        )}
      </div>
    </div>
  );
};
