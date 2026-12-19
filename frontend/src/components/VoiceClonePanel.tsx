import React, { useState } from 'react';
import { ShieldAlert, Trash2, Upload, UserCheck, Loader2 } from 'lucide-react';
import type { ClonedVoiceProfile, VoiceInfo } from '../types/tts';
import { ttsApi } from '../api/ttsApi';

interface Props {
  profiles: ClonedVoiceProfile[];
  baseVoices: VoiceInfo[];
  onRefresh: () => Promise<void>;
  onSelectVoice: (voiceId: string) => void;
  darkMode: boolean;
}

export const VoiceClonePanel: React.FC<Props> = ({
  profiles,
  baseVoices,
  onRefresh,
  onSelectVoice,
  darkMode,
}) => {
  const [name, setName] = useState('');
  const [language, setLanguage] = useState('en');
  const [baseVoiceId, setBaseVoiceId] = useState(baseVoices.find((v) => !v.is_cloned)?.id ?? '');
  const [consentOwner, setConsentOwner] = useState('');
  const [consentConfirmed, setConsentConfirmed] = useState(false);
  const [file, setFile] = useState<File | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const nonClonedVoices = baseVoices.filter((v) => !v.is_cloned);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    if (!file) {
      setError('Please upload a reference audio file (WAV, MP3, OGG, FLAC).');
      return;
    }
    if (!consentConfirmed || !consentOwner.trim()) {
      setError('Explicit consent confirmation and voice owner name are mandatory.');
      return;
    }

    const fd = new FormData();
    fd.append('file', file);
    fd.append('name', name.trim() || 'Authorized Voice');
    fd.append('language', language);
    fd.append('base_voice_id', baseVoiceId || nonClonedVoices[0]?.id || '');
    fd.append('consent_confirmed', String(consentConfirmed));
    fd.append('consent_owner', consentOwner.trim());

    setSubmitting(true);
    try {
      const created = await ttsApi.createClonedProfile(fd);
      setName('');
      setConsentOwner('');
      setConsentConfirmed(false);
      setFile(null);
      await onRefresh();
      onSelectVoice(created.id);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to create voice profile');
    } finally {
      setSubmitting(false);
    }
  };

  const handleDelete = async (id: string) => {
    await ttsApi.deleteClonedProfile(id);
    await onRefresh();
  };

  const inputCls = darkMode
    ? 'bg-slate-950 border-slate-800 text-slate-100 placeholder-slate-500'
    : 'bg-slate-50 border-slate-200 text-slate-900 placeholder-slate-400';

  return (
    <div className="space-y-4 overflow-y-auto pr-1">
      <div className="rounded-xl border border-amber-500/30 bg-amber-500/10 p-3 text-[11px] text-amber-300">
        <div className="flex items-center gap-1.5 font-semibold">
          <ShieldAlert className="h-4 w-4 shrink-0" />
          Consent-Gated Voice Cloning
        </div>
        <p className="mt-1 opacity-90">
          Only clone voices with explicit authorization from the speaker. Cloned voices are permanently badged as{' '}
          <strong>Cloned</strong> and adapt acoustic pitch, timbre, and cadence onto the selected neural base model.
        </p>
      </div>

      <form onSubmit={handleSubmit} className="space-y-2.5 text-xs">
        <div>
          <label className="mb-1 block font-medium text-slate-400">Profile Name</label>
          <input
            type="text"
            required
            value={name}
            onChange={(e) => setName(e.target.value)}
            placeholder="e.g., My Studio Voice"
            className={`w-full rounded-lg border px-3 py-1.5 outline-none focus:border-indigo-500 ${inputCls}`}
          />
        </div>

        <div className="grid grid-cols-2 gap-2">
          <div>
            <label className="mb-1 block font-medium text-slate-400">Language</label>
            <select
              value={language}
              onChange={(e) => setLanguage(e.target.value)}
              className={`w-full rounded-lg border px-2 py-1.5 outline-none ${inputCls}`}
            >
              <option value="en">English</option>
              <option value="fr">French</option>
              <option value="es">Spanish</option>
              <option value="de">German</option>
              <option value="ar">Arabic</option>
              <option value="ary">Moroccan Darija</option>
            </select>
          </div>
          <div>
            <label className="mb-1 block font-medium text-slate-400">Base Neural Model</label>
            <select
              value={baseVoiceId || nonClonedVoices[0]?.id || ''}
              onChange={(e) => setBaseVoiceId(e.target.value)}
              className={`w-full rounded-lg border px-2 py-1.5 outline-none ${inputCls}`}
            >
              {nonClonedVoices.map((v) => (
                <option key={v.id} value={v.id}>
                  {v.name} ({v.language.toUpperCase()})
                </option>
              ))}
            </select>
          </div>
        </div>

        <div>
          <label className="mb-1 block font-medium text-slate-400">Reference Audio (min 1.5s)</label>
          <label
            className={`flex cursor-pointer items-center justify-center gap-2 rounded-xl border border-dashed px-3 py-3 text-xs transition ${
              darkMode
                ? 'border-slate-700 bg-slate-950/60 hover:border-indigo-500'
                : 'border-slate-300 bg-slate-50 hover:border-indigo-500'
            }`}
          >
            <Upload className="h-4 w-4 text-indigo-400" />
            <span className="truncate">{file ? file.name : 'Upload WAV, MP3, OGG, or FLAC'}</span>
            <input
              type="file"
              accept=".wav,.mp3,.ogg,.flac,audio/*"
              className="hidden"
              onChange={(e) => setFile(e.target.files?.[0] ?? null)}
            />
          </label>
        </div>

        <div>
          <label className="mb-1 block font-medium text-slate-400">Voice Owner Full Name (Attestation)</label>
          <input
            type="text"
            required
            value={consentOwner}
            onChange={(e) => setConsentOwner(e.target.value)}
            placeholder="Name of speaker granting consent"
            className={`w-full rounded-lg border px-3 py-1.5 outline-none focus:border-indigo-500 ${inputCls}`}
          />
        </div>

        <label className="flex cursor-pointer items-start gap-2 rounded-lg border border-slate-800/70 p-2 text-[11px]">
          <input
            type="checkbox"
            checked={consentConfirmed}
            onChange={(e) => setConsentConfirmed(e.target.checked)}
            className="mt-0.5 accent-indigo-600"
          />
          <span>
            I confirm that I have explicit permission from the voice owner to create and use this voice profile, and I will
            not use it for impersonation or deception.
          </span>
        </label>

        {error && <p className="rounded-lg bg-rose-500/15 px-3 py-2 text-[11px] text-rose-400">{error}</p>}

        <button
          type="submit"
          disabled={submitting}
          className="flex w-full items-center justify-center gap-2 rounded-xl bg-indigo-600 py-2 text-xs font-semibold text-white transition hover:bg-indigo-500 disabled:opacity-50"
        >
          {submitting ? <Loader2 className="h-4 w-4 animate-spin" /> : <UserCheck className="h-4 w-4" />}
          {submitting ? 'Analyzing Voice...' : 'Analyze & Save Voice Profile'}
        </button>
      </form>

      <div className="space-y-2 pt-2">
        <h4 className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
          Saved Cloned Profiles ({profiles.length})
        </h4>
        {profiles.map((p) => (
          <div
            key={p.id}
            onClick={() => onSelectVoice(p.id)}
            className={`cursor-pointer rounded-xl border p-2.5 text-xs transition ${
              darkMode ? 'border-slate-800 bg-slate-950/60 hover:border-indigo-500/60' : 'border-slate-200 bg-slate-50'
            }`}
          >
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-1.5">
                <span className="font-semibold">{p.name}</span>
                <span className="rounded bg-amber-500/15 px-1.5 py-0.5 text-[10px] font-semibold text-amber-400">
                  Cloned
                </span>
              </div>
              <button
                type="button"
                onClick={(e) => {
                  e.stopPropagation();
                  handleDelete(p.id);
                }}
                className="rounded p-1 text-rose-400 hover:bg-rose-500/15"
                title="Delete profile"
              >
                <Trash2 className="h-3.5 w-3.5" />
              </button>
            </div>
            <p className="mt-1 text-[10px] text-slate-400">
              Owner: {p.consent_owner} · F0: {p.estimated_f0_hz} Hz · Shift: {p.pitch_shift_semitones > 0 ? '+' : ''}
              {p.pitch_shift_semitones} st
            </p>
          </div>
        ))}
      </div>
    </div>
  );
};
