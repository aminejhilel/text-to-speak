import React from 'react';
import { Download, Play, Trash2, Clock } from 'lucide-react';
import type { HistoryItem } from '../types/tts';

interface Props {
  items: HistoryItem[];
  activeId?: string | null;
  onSelect: (item: HistoryItem) => void;
  onDelete: (id: string) => void;
  darkMode: boolean;
}

export const HistoryPanel: React.FC<Props> = ({ items, activeId, onSelect, onDelete, darkMode }) => {
  if (items.length === 0) {
    return (
      <div className="py-10 text-center text-xs text-slate-500">
        No audio generations yet. Generated clips will appear here with full metadata.
      </div>
    );
  }

  return (
    <div className="space-y-2 overflow-y-auto pr-1">
      {items.map((item) => {
        const isActive = item.id === activeId;
        return (
          <div
            key={item.id}
            onClick={() => onSelect(item)}
            className={`cursor-pointer rounded-xl border p-3 transition ${
              isActive
                ? 'border-indigo-500 bg-indigo-500/10'
                : darkMode
                  ? 'border-slate-800/80 bg-slate-950/60 hover:border-slate-700'
                  : 'border-slate-200 bg-slate-50 hover:border-slate-300'
            }`}
          >
            <div className="flex items-start justify-between gap-2">
              <p className="line-clamp-2 text-xs font-medium leading-relaxed">{item.text_preview}</p>
              <div className="flex shrink-0 items-center gap-1">
                <button
                  type="button"
                  onClick={(e) => {
                    e.stopPropagation();
                    onSelect(item);
                  }}
                  className="rounded-lg bg-indigo-600/15 p-1.5 text-indigo-400 hover:bg-indigo-600 hover:text-white"
                  title="Load in player"
                >
                  <Play className="h-3.5 w-3.5" />
                </button>
                <a
                  href={`${item.audio_url}?download=true`}
                  download={`voxneural_${item.id}.${item.format}`}
                  onClick={(e) => e.stopPropagation()}
                  className="rounded-lg bg-emerald-600/15 p-1.5 text-emerald-400 hover:bg-emerald-600 hover:text-white"
                  title="Download"
                >
                  <Download className="h-3.5 w-3.5" />
                </a>
                <button
                  type="button"
                  onClick={(e) => {
                    e.stopPropagation();
                    onDelete(item.id);
                  }}
                  className="rounded-lg bg-rose-600/15 p-1.5 text-rose-400 hover:bg-rose-600 hover:text-white"
                  title="Delete"
                >
                  <Trash2 className="h-3.5 w-3.5" />
                </button>
              </div>
            </div>

            <div className={`mt-2 flex flex-wrap items-center gap-1.5 text-[10px] ${darkMode ? 'text-slate-400' : 'text-slate-500'}`}>
              <span className="font-semibold text-indigo-400">{item.voice_name}</span>
              <span>·</span>
              <span className="uppercase">{item.detected_language}</span>
              <span>·</span>
              <span className="capitalize">{item.detected_emotion}</span>
              <span>·</span>
              <span className="inline-flex items-center gap-0.5">
                <Clock className="h-3 w-3" />
                {item.duration_seconds}s
              </span>
              <span>·</span>
              <span className="uppercase">{item.format}</span>
            </div>
          </div>
        );
      })}
    </div>
  );
};
