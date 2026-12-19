import { useEffect, useRef, useState } from 'react';
import {
  AudioWaveform,
  Globe,
  History,
  Layers,
  Loader2,
  Mic2,
  Moon,
  Play,
  Plus,
  Settings2,
  Sparkles,
  Sun,
  Trash2,
  Volume2,
  XCircle,
} from 'lucide-react';
import { ttsApi } from './api/ttsApi';
import { HistoryPanel } from './components/HistoryPanel';
import { VoiceClonePanel } from './components/VoiceClonePanel';
import { VoiceLibrary } from './components/VoiceLibrary';
import { WaveformPlayer } from './components/WaveformPlayer';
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
} from './types/tts';

const SAMPLE_TEXTS: { label: string; lang: LanguageCode; text: string }[] = [
  {
    label: 'English',
    lang: 'en',
    text: 'Welcome to VoxNeural AI! This local neural speech engine delivers natural intonation, expressive pacing, and crystal-clear pronunciation across multiple languages.',
  },
  {
    label: 'Français',
    lang: 'fr',
    text: 'Bonjour ! Bienvenue dans notre studio de synthèse vocale neurale. Les nombres comme 2026 ou 14:30 et les abréviations comme Dr. Martin sont prononcés naturellement.',
  },
  {
    label: 'Darija (Arabizi)',
    lang: 'ary',
    text: 'Salam labas 3lik khoya! Kifach dayr lyoum? Wakha bzzaf dyal lkhedma, kulchi mzyan w hanya, choukran bzzaf!',
  },
  {
    label: 'Darija (عربي)',
    lang: 'ary',
    text: 'سلام، لاباس عليك؟ كيفاش داير اليوم؟ واخا بزاف ديال الخدمة، كلشي مزيان وهانية، شكراً بزاف!',
  },
  {
    label: 'العربية الفصحى',
    lang: 'ar',
    text: 'مرحباً بكم في نظام تحويل النص إلى كلام بالذكاء الاصطناعي. يتميز هذا المحرك بنطق عربي سليم وتشكيل واضح.',
  },
  {
    label: 'Español',
    lang: 'es',
    text: '¡Hola! Esta es una demostración de voz neuronal con entonación natural, pausas expresivas y alta calidad de audio.',
  },
  {
    label: 'Deutsch',
    lang: 'de',
    text: 'Hallo! Willkommen in unserem neuronalen Sprachstudio mit natürlicher Aussprache, klarer Betonung und lokaler Verarbeitung.',
  },
];

export function App() {
  const [darkMode, setDarkMode] = useState(true);
  const [activeTab, setActiveTab] = useState<'voices' | 'history' | 'clone'>('voices');
  const [showSettings, setShowSettings] = useState(false);

  const [voices, setVoices] = useState<VoiceInfo[]>([]);
  const [languages, setLanguages] = useState<LanguageInfo[]>([]);
  const [emotions, setEmotions] = useState<EmotionOption[]>([]);
  const [history, setHistory] = useState<HistoryItem[]>([]);
  const [clonedProfiles, setClonedProfiles] = useState<ClonedVoiceProfile[]>([]);
  const [engines, setEngines] = useState<string[]>([]);

  const [text, setText] = useState(SAMPLE_TEXTS[0].text);
  const [language, setLanguage] = useState<LanguageCode>('auto');
  const [selectedVoiceId, setSelectedVoiceId] = useState<string>('');
  const [emotion, setEmotion] = useState<string>('auto');
  const [speed, setSpeed] = useState<number>(1.0);
  const [pitch, setPitch] = useState<number>(0.0);
  const [volume, setVolume] = useState<number>(1.0);
  const [format, setFormat] = useState<AudioFormat>('wav');
  const [quality, setQuality] = useState<AudioQuality>('high');
  const [normalizeText, setNormalizeText] = useState(true);
  const [naturalPauses, setNaturalPauses] = useState(true);

  const [batchMode, setBatchMode] = useState(false);
  const [batchItems, setBatchItems] = useState<{ title: string; text: string }[]>([
    { title: 'Segment 1', text: 'First segment for batch neural synthesis.' },
    { title: 'Segment 2', text: 'Second segment with smooth natural pacing.' },
  ]);

  const [activeItem, setActiveItem] = useState<HistoryItem | null>(null);
  const [generating, setGenerating] = useState(false);
  const [jobStatus, setJobStatus] = useState<JobStatus | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [previewing, setPreviewing] = useState(false);
  const pollRef = useRef<number | null>(null);

  const loadAll = async () => {
    try {
      const [h, v, l, e, hist, cl] = await Promise.all([
        ttsApi.health(),
        ttsApi.getVoices(),
        ttsApi.getLanguages(),
        ttsApi.getEmotions(),
        ttsApi.getHistory(),
        ttsApi.getClonedProfiles(),
      ]);
      setEngines(h.engines);
      setVoices(v);
      setLanguages(l);
      setEmotions(e);
      setHistory(hist);
      setClonedProfiles(cl);
      if (!selectedVoiceId && v.length > 0) {
        setSelectedVoiceId(v[0].id);
      }
      if (!activeItem && hist.length > 0) {
        setActiveItem(hist[0]);
      }
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed to connect to TTS backend');
    }
  };

  useEffect(() => {
    loadAll();
    return () => {
      if (pollRef.current) window.clearInterval(pollRef.current);
    };
  }, []);

  // Auto-select compatible voice when user explicitly picks a language
  useEffect(() => {
    if (language === 'auto' || voices.length === 0) return;
    const current = voices.find((v) => v.id === selectedVoiceId);
    const matchesLang =
      current &&
      (language === 'ary' ? current.language === 'ar' || current.language === 'ary' : current.language === language);
    if (!matchesLang) {
      const targetLang = language === 'ary' ? 'ar' : language;
      const candidate = voices.find((v) => v.language === targetLang);
      if (candidate) setSelectedVoiceId(candidate.id);
    }
  }, [language, voices]);

  const handleToggleFavorite = async (voiceId: string) => {
    await ttsApi.toggleFavorite(voiceId);
    const updated = await ttsApi.getVoices();
    setVoices(updated);
  };

  const handlePreviewSelected = async () => {
    if (!selectedVoiceId || previewing) return;
    setPreviewing(true);
    try {
      const url = await ttsApi.previewVoice(selectedVoiceId, language);
      const audio = new Audio(url);
      audio.onended = () => {
        setPreviewing(false);
        URL.revokeObjectURL(url);
      };
      audio.onerror = () => {
        setPreviewing(false);
        URL.revokeObjectURL(url);
      };
      await audio.play();
    } catch (err) {
      setPreviewing(false);
      setErrorMsg(err instanceof Error ? err.message : 'Preview failed');
    }
  };

  const handleGenerate = async () => {
    setErrorMsg(null);
    if (batchMode) {
      const valid = batchItems.filter((b) => b.text.trim().length > 0);
      if (valid.length === 0) {
        setErrorMsg('Add at least one non-empty batch item.');
        return;
      }
      setGenerating(true);
      try {
        const items = await ttsApi.batchGenerate({
          items: valid,
          language,
          voice_id: selectedVoiceId || null,
          speed,
          pitch,
          volume,
          emotion,
          format,
          quality,
          normalize_text: normalizeText,
          natural_pauses: naturalPauses,
        });
        const hist = await ttsApi.getHistory();
        setHistory(hist);
        if (items.length > 0) setActiveItem(items[items.length - 1]);
      } catch (err) {
        setErrorMsg(err instanceof Error ? err.message : 'Batch generation failed');
      } finally {
        setGenerating(false);
      }
      return;
    }

    if (!text.trim()) {
      setErrorMsg('Please enter text to synthesize.');
      return;
    }

    setGenerating(true);
    setJobStatus(null);
    try {
      const res = await ttsApi.generate({
        text,
        language,
        voice_id: selectedVoiceId || null,
        speed,
        pitch,
        volume,
        emotion,
        format,
        quality,
        normalize_text: normalizeText,
        natural_pauses: naturalPauses,
      });

      if (res.mode === 'sync' && res.item) {
        setActiveItem(res.item);
        setHistory(await ttsApi.getHistory());
        setGenerating(false);
      } else if (res.mode === 'async' && res.job) {
        setJobStatus(res.job);
        const jId = res.job.job_id;
        pollRef.current = window.setInterval(async () => {
          try {
            const st = await ttsApi.getJobStatus(jId);
            setJobStatus(st);
            if (st.status === 'completed') {
              if (pollRef.current) window.clearInterval(pollRef.current);
              if (st.result) setActiveItem(st.result);
              setHistory(await ttsApi.getHistory());
              setGenerating(false);
            } else if (st.status === 'failed' || st.status === 'cancelled') {
              if (pollRef.current) window.clearInterval(pollRef.current);
              if (st.error) setErrorMsg(st.error);
              setGenerating(false);
            }
          } catch {
            if (pollRef.current) window.clearInterval(pollRef.current);
            setGenerating(false);
          }
        }, 450);
      }
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Generation failed');
      setGenerating(false);
    }
  };

  const handleCancel = async () => {
    if (!jobStatus?.job_id) return;
    await ttsApi.cancelJob(jobStatus.job_id);
  };

  const handleDeleteHistory = async (id: string) => {
    await ttsApi.deleteHistory(id);
    const updated = await ttsApi.getHistory();
    setHistory(updated);
    if (activeItem?.id === id) {
      setActiveItem(updated[0] ?? null);
    }
  };

  const wordCount = text.trim() ? text.trim().split(/\s+/).length : 0;
  const estSeconds = Math.max(1, Math.round((wordCount / 2.4) / speed));

  const shellCls = darkMode ? 'bg-slate-950 text-slate-100' : 'bg-slate-100 text-slate-900';
  const cardCls = darkMode ? 'bg-slate-900/90 border-slate-800' : 'bg-white border-slate-200 shadow-sm';
  const inputCls = darkMode
    ? 'bg-slate-950 border-slate-800 text-slate-100 placeholder-slate-500'
    : 'bg-slate-50 border-slate-200 text-slate-900 placeholder-slate-400';

  return (
    <div className={`min-h-screen transition-colors ${shellCls}`}>
      {/* Header */}
      <header
        className={`sticky top-0 z-20 border-b backdrop-blur-md ${
          darkMode ? 'border-slate-800/80 bg-slate-950/85' : 'border-slate-200 bg-white/85'
        }`}
      >
        <div className="mx-auto flex max-w-7xl items-center justify-between px-4 py-3 sm:px-6">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-gradient-to-br from-indigo-500 to-violet-600 text-white shadow-lg shadow-indigo-500/25">
              <AudioWaveform className="h-5 w-5" />
            </div>
            <div>
              <h1 className="text-base font-bold tracking-tight">VoxNeural AI Studio</h1>
              <p className={`text-[11px] ${darkMode ? 'text-slate-400' : 'text-slate-500'}`}>
                Local Neural TTS · {voices.length} Voices · Engines: {engines.join(', ').toUpperCase() || 'Loading...'}
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => setShowSettings(!showSettings)}
              className={`inline-flex items-center gap-1.5 rounded-xl border px-3 py-1.5 text-xs font-medium transition ${
                showSettings
                  ? 'border-indigo-500 bg-indigo-500/15 text-indigo-400'
                  : darkMode
                    ? 'border-slate-800 bg-slate-900 text-slate-300 hover:border-slate-700'
                    : 'border-slate-200 bg-white text-slate-700'
              }`}
            >
              <Settings2 className="h-4 w-4" />
              <span className="hidden sm:inline">Pipeline Settings</span>
            </button>

            <button
              type="button"
              onClick={() => setDarkMode(!darkMode)}
              className={`rounded-xl border p-2 transition ${
                darkMode
                  ? 'border-slate-800 bg-slate-900 text-slate-300 hover:border-slate-700'
                  : 'border-slate-200 bg-white text-slate-700'
              }`}
              title="Toggle theme"
            >
              {darkMode ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
            </button>
          </div>
        </div>
      </header>

      {/* Main Grid */}
      <main className="mx-auto grid max-w-7xl grid-cols-1 gap-5 px-4 py-5 sm:px-6 lg:grid-cols-12">
        {/* Left/Center Studio */}
        <section className="space-y-5 lg:col-span-8">
          {/* Collapsible Pipeline Settings */}
          {showSettings && (
            <div className={`rounded-2xl border p-4 transition-all ${cardCls}`}>
              <h3 className="text-xs font-semibold uppercase tracking-wider text-indigo-400">
                Preprocessing & Audio Pipeline Settings
              </h3>
              <div className="mt-3 grid grid-cols-1 gap-3 sm:grid-cols-2">
                <label className="flex cursor-pointer items-center justify-between rounded-xl border border-slate-800/60 p-3 text-xs">
                  <div>
                    <div className="font-medium">Smart Text Normalization</div>
                    <div className="text-[11px] text-slate-400">
                      Expands numbers, dates, abbreviations & Darija Arabizi
                    </div>
                  </div>
                  <input
                    type="checkbox"
                    checked={normalizeText}
                    onChange={(e) => setNormalizeText(e.target.checked)}
                    className="h-4 w-4 accent-indigo-600"
                  />
                </label>

                <label className="flex cursor-pointer items-center justify-between rounded-xl border border-slate-800/60 p-3 text-xs">
                  <div>
                    <div className="font-medium">Natural Pauses & Breathing</div>
                    <div className="text-[11px] text-slate-400">
                      Inserts organic sentence & paragraph breath transitions
                    </div>
                  </div>
                  <input
                    type="checkbox"
                    checked={naturalPauses}
                    onChange={(e) => setNaturalPauses(e.target.checked)}
                    className="h-4 w-4 accent-indigo-600"
                  />
                </label>
              </div>
            </div>
          )}

          {/* Editor Card */}
          <div className={`rounded-2xl border p-5 ${cardCls}`}>
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <div className="flex flex-wrap items-center gap-1.5">
                {SAMPLE_TEXTS.map((s) => (
                  <button
                    key={s.label}
                    type="button"
                    onClick={() => {
                      setBatchMode(false);
                      setLanguage(s.lang);
                      setText(s.text);
                    }}
                    className={`rounded-lg px-2.5 py-1 text-[11px] font-medium transition ${
                      darkMode
                        ? 'bg-slate-800/90 text-slate-300 hover:bg-indigo-600 hover:text-white'
                        : 'bg-slate-100 text-slate-700 hover:bg-indigo-600 hover:text-white'
                    }`}
                  >
                    {s.label}
                  </button>
                ))}
              </div>

              <button
                type="button"
                onClick={() => setBatchMode(!batchMode)}
                className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1 text-[11px] font-semibold transition ${
                  batchMode
                    ? 'border-indigo-500 bg-indigo-500/15 text-indigo-400'
                    : darkMode
                      ? 'border-slate-800 text-slate-400 hover:text-slate-200'
                      : 'border-slate-200 text-slate-600'
                }`}
              >
                <Layers className="h-3.5 w-3.5" />
                Batch Mode
              </button>
            </div>

            {!batchMode ? (
              <div>
                <textarea
                  value={text}
                  onChange={(e) => setText(e.target.value)}
                  rows={6}
                  dir="auto"
                  placeholder="Enter text in English, French, Spanish, German, Arabic, or Moroccan Darija (Arabic or Arabizi)..."
                  className={`w-full resize-y rounded-xl border p-4 text-sm leading-relaxed outline-none focus:border-indigo-500 ${inputCls}`}
                />
                <div className={`mt-2 flex items-center justify-between text-[11px] ${darkMode ? 'text-slate-400' : 'text-slate-500'}`}>
                  <span>
                    {text.length} chars · {wordCount} words · ~{estSeconds}s estimated
                  </span>
                  <button
                    type="button"
                    onClick={() => setText('')}
                    className="hover:text-rose-400"
                  >
                    Clear text
                  </button>
                </div>
              </div>
            ) : (
              <div className="space-y-2.5">
                {batchItems.map((item, idx) => (
                  <div key={idx} className={`rounded-xl border p-3 ${darkMode ? 'border-slate-800 bg-slate-950/60' : 'border-slate-200 bg-slate-50'}`}>
                    <div className="mb-1.5 flex items-center justify-between gap-2">
                      <input
                        type="text"
                        value={item.title}
                        onChange={(e) => {
                          const copy = [...batchItems];
                          copy[idx].title = e.target.value;
                          setBatchItems(copy);
                        }}
                        className={`rounded-lg border px-2.5 py-1 text-xs font-semibold outline-none ${inputCls}`}
                      />
                      {batchItems.length > 1 && (
                        <button
                          type="button"
                          onClick={() => setBatchItems(batchItems.filter((_, i) => i !== idx))}
                          className="text-rose-400 hover:text-rose-300"
                        >
                          <Trash2 className="h-4 w-4" />
                        </button>
                      )}
                    </div>
                    <textarea
                      rows={2}
                      dir="auto"
                      value={item.text}
                      onChange={(e) => {
                        const copy = [...batchItems];
                        copy[idx].text = e.target.value;
                        setBatchItems(copy);
                      }}
                      className={`w-full rounded-lg border p-2.5 text-xs outline-none ${inputCls}`}
                    />
                  </div>
                ))}
                <button
                  type="button"
                  onClick={() =>
                    setBatchItems([...batchItems, { title: `Segment ${batchItems.length + 1}`, text: '' }])
                  }
                  className="inline-flex items-center gap-1 rounded-lg border border-dashed border-indigo-500/40 px-3 py-1.5 text-xs font-medium text-indigo-400 hover:bg-indigo-500/10"
                >
                  <Plus className="h-3.5 w-3.5" />
                  Add Batch Segment
                </button>
              </div>
            )}

            {/* Primary Controls Grid */}
            <div className="mt-5 grid grid-cols-1 gap-3 sm:grid-cols-3">
              <div>
                <label className="mb-1 flex items-center gap-1 text-[11px] font-medium text-slate-400">
                  <Globe className="h-3.5 w-3.5 text-indigo-400" /> Language
                </label>
                <select
                  value={language}
                  onChange={(e) => setLanguage(e.target.value as LanguageCode)}
                  className={`w-full rounded-xl border px-3 py-2 text-xs outline-none focus:border-indigo-500 ${inputCls}`}
                >
                  <option value="auto">Auto-Detect Language</option>
                  {languages.map((l) => (
                    <option key={l.code} value={l.code}>
                      {l.name} ({l.native_name})
                    </option>
                  ))}
                </select>
              </div>

              <div>
                <label className="mb-1 flex items-center gap-1 text-[11px] font-medium text-slate-400">
                  <Volume2 className="h-3.5 w-3.5 text-violet-400" /> Voice
                </label>
                <div className="flex gap-1.5">
                  <select
                    value={selectedVoiceId}
                    onChange={(e) => setSelectedVoiceId(e.target.value)}
                    className={`w-full rounded-xl border px-3 py-2 text-xs outline-none focus:border-indigo-500 ${inputCls}`}
                  >
                    {voices.map((v) => (
                      <option key={v.id} value={v.id}>
                        {v.name} [{v.language.toUpperCase()}] {v.is_cloned ? '★ Cloned' : ''}
                      </option>
                    ))}
                  </select>
                  <button
                    type="button"
                    onClick={handlePreviewSelected}
                    disabled={!selectedVoiceId || previewing}
                    className={`shrink-0 rounded-xl border px-2.5 text-xs transition ${
                      darkMode
                        ? 'border-slate-800 bg-slate-950 text-slate-300 hover:border-indigo-500'
                        : 'border-slate-200 bg-slate-50 text-slate-700'
                    }`}
                    title="Preview selected voice"
                  >
                    {previewing ? <Loader2 className="h-4 w-4 animate-spin" /> : <Play className="h-4 w-4" />}
                  </button>
                </div>
              </div>

              <div>
                <label className="mb-1 flex items-center gap-1 text-[11px] font-medium text-slate-400">
                  <Sparkles className="h-3.5 w-3.5 text-amber-400" /> Emotion & Style
                </label>
                <select
                  value={emotion}
                  onChange={(e) => setEmotion(e.target.value)}
                  className={`w-full rounded-xl border px-3 py-2 text-xs outline-none focus:border-indigo-500 ${inputCls}`}
                >
                  {emotions.map((em) => (
                    <option key={em.id} value={em.id}>
                      {em.label}
                    </option>
                  ))}
                </select>
              </div>
            </div>

            {/* Sliders & Output Format */}
            <div className="mt-4 grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
              <div>
                <div className="mb-1 flex justify-between text-[11px]">
                  <span className="text-slate-400">Speed</span>
                  <span className="font-semibold text-indigo-400">{speed.toFixed(2)}x</span>
                </div>
                <input
                  type="range"
                  min={0.5}
                  max={2.0}
                  step={0.05}
                  value={speed}
                  onChange={(e) => setSpeed(parseFloat(e.target.value))}
                  className="w-full accent-indigo-600"
                />
              </div>

              <div>
                <div className="mb-1 flex justify-between text-[11px]">
                  <span className="text-slate-400">Pitch</span>
                  <span className="font-semibold text-indigo-400">
                    {pitch > 0 ? `+${pitch.toFixed(1)}` : pitch.toFixed(1)} st
                  </span>
                </div>
                <input
                  type="range"
                  min={-6.0}
                  max={6.0}
                  step={0.5}
                  value={pitch}
                  onChange={(e) => setPitch(parseFloat(e.target.value))}
                  className="w-full accent-indigo-600"
                />
              </div>

              <div>
                <div className="mb-1 flex justify-between text-[11px]">
                  <span className="text-slate-400">Volume</span>
                  <span className="font-semibold text-indigo-400">{Math.round(volume * 100)}%</span>
                </div>
                <input
                  type="range"
                  min={0.3}
                  max={1.8}
                  step={0.05}
                  value={volume}
                  onChange={(e) => setVolume(parseFloat(e.target.value))}
                  className="w-full accent-indigo-600"
                />
              </div>

              <div className="grid grid-cols-2 gap-2">
                <div>
                  <label className="mb-1 block text-[11px] text-slate-400">Format</label>
                  <select
                    value={format}
                    onChange={(e) => setFormat(e.target.value as AudioFormat)}
                    className={`w-full rounded-lg border px-2 py-1.5 text-xs outline-none ${inputCls}`}
                  >
                    <option value="wav">WAV</option>
                    <option value="mp3">MP3</option>
                    <option value="ogg">OGG</option>
                    <option value="flac">FLAC</option>
                  </select>
                </div>
                <div>
                  <label className="mb-1 block text-[11px] text-slate-400">Quality</label>
                  <select
                    value={quality}
                    onChange={(e) => setQuality(e.target.value as AudioQuality)}
                    className={`w-full rounded-lg border px-2 py-1.5 text-xs outline-none ${inputCls}`}
                  >
                    <option value="standard">Standard</option>
                    <option value="high">High</option>
                    <option value="ultra">Ultra</option>
                  </select>
                </div>
              </div>
            </div>

            {errorMsg && (
              <div className="mt-4 rounded-xl border border-rose-500/30 bg-rose-500/10 px-4 py-2.5 text-xs text-rose-400">
                {errorMsg}
              </div>
            )}

            {/* Progress Bar */}
            {generating && jobStatus && (
              <div className="mt-4 space-y-1.5">
                <div className="flex items-center justify-between text-xs">
                  <span className="text-indigo-400">{jobStatus.message}</span>
                  <span className="font-semibold">{Math.round(jobStatus.progress)}%</span>
                </div>
                <div className="h-2 w-full overflow-hidden rounded-full bg-slate-800">
                  <div
                    className="h-full rounded-full bg-gradient-to-r from-indigo-500 to-violet-500 transition-all duration-300"
                    style={{ width: `${Math.max(5, jobStatus.progress)}%` }}
                  />
                </div>
              </div>
            )}

            {/* Generate & Cancel Action */}
            <div className="mt-5 flex items-center gap-3">
              <button
                type="button"
                onClick={handleGenerate}
                disabled={generating}
                className="flex flex-1 items-center justify-center gap-2 rounded-xl bg-gradient-to-r from-indigo-600 to-violet-600 py-3 text-sm font-semibold text-white shadow-lg shadow-indigo-600/25 transition hover:from-indigo-500 hover:to-violet-500 active:scale-[0.99] disabled:opacity-60"
              >
                {generating ? (
                  <>
                    <Loader2 className="h-4 w-4 animate-spin" />
                    {batchMode ? 'Synthesizing Batch...' : 'Generating Neural Speech...'}
                  </>
                ) : (
                  <>
                    <Sparkles className="h-4 w-4" />
                    {batchMode ? `Generate ${batchItems.length} Batch Files` : 'Generate Speech'}
                  </>
                )}
              </button>

              {generating && jobStatus?.job_id && (
                <button
                  type="button"
                  onClick={handleCancel}
                  className="inline-flex items-center gap-1.5 rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-xs font-semibold text-rose-400 hover:bg-rose-500/20"
                >
                  <XCircle className="h-4 w-4" />
                  Cancel
                </button>
              )}
            </div>
          </div>

          {/* Audio Player */}
          <WaveformPlayer item={activeItem} darkMode={darkMode} />
        </section>

        {/* Right Sidebar */}
        <aside className={`flex h-[760px] flex-col rounded-2xl border p-4 lg:col-span-4 ${cardCls}`}>
          <div className={`mb-3 grid grid-cols-3 gap-1 rounded-xl p-1 ${darkMode ? 'bg-slate-950' : 'bg-slate-100'}`}>
            <button
              type="button"
              onClick={() => setActiveTab('voices')}
              className={`flex items-center justify-center gap-1.5 rounded-lg py-2 text-xs font-semibold transition ${
                activeTab === 'voices'
                  ? 'bg-indigo-600 text-white shadow'
                  : darkMode
                    ? 'text-slate-400 hover:text-slate-200'
                    : 'text-slate-600'
              }`}
            >
              <Volume2 className="h-3.5 w-3.5" />
              Voices ({voices.length})
            </button>
            <button
              type="button"
              onClick={() => setActiveTab('history')}
              className={`flex items-center justify-center gap-1.5 rounded-lg py-2 text-xs font-semibold transition ${
                activeTab === 'history'
                  ? 'bg-indigo-600 text-white shadow'
                  : darkMode
                    ? 'text-slate-400 hover:text-slate-200'
                    : 'text-slate-600'
              }`}
            >
              <History className="h-3.5 w-3.5" />
              History ({history.length})
            </button>
            <button
              type="button"
              onClick={() => setActiveTab('clone')}
              className={`flex items-center justify-center gap-1.5 rounded-lg py-2 text-xs font-semibold transition ${
                activeTab === 'clone'
                  ? 'bg-indigo-600 text-white shadow'
                  : darkMode
                    ? 'text-slate-400 hover:text-slate-200'
                    : 'text-slate-600'
              }`}
            >
              <Mic2 className="h-3.5 w-3.5" />
              Clone
            </button>
          </div>

          <div className="min-h-0 flex-1 overflow-hidden">
            {activeTab === 'voices' && (
              <VoiceLibrary
                voices={voices}
                selectedVoiceId={selectedVoiceId}
                onSelectVoice={setSelectedVoiceId}
                onToggleFavorite={handleToggleFavorite}
                darkMode={darkMode}
              />
            )}
            {activeTab === 'history' && (
              <div className="h-full overflow-y-auto">
                <HistoryPanel
                  items={history}
                  activeId={activeItem?.id}
                  onSelect={setActiveItem}
                  onDelete={handleDeleteHistory}
                  darkMode={darkMode}
                />
              </div>
            )}
            {activeTab === 'clone' && (
              <div className="h-full overflow-y-auto">
                <VoiceClonePanel
                  profiles={clonedProfiles}
                  baseVoices={voices}
                  onRefresh={loadAll}
                  onSelectVoice={(vid) => {
                    setSelectedVoiceId(vid);
                    setActiveTab('voices');
                  }}
                  darkMode={darkMode}
                />
              </div>
            )}
          </div>
        </aside>
      </main>
    </div>
  );
}

export default App;
