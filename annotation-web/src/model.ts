export interface Turn {
  turn_id: string;
  speaker_id: string;
  kind: "speech" | "overlap";
  start_sample: number;
  end_sample: number;
  text: string;
  text_source: string;
  timing_source: string;
}

export interface Word {
  word_id: string;
  turn_id: string | null;
  ordinal: number;
  text: string;
  start_sample: number | null;
  end_sample: number | null;
  needs_review: boolean;
  speaker_slot?: string | null;
}

export interface Draft {
  turns: Turn[];
  words: Word[];
}

export interface Episode extends Draft {
  revision: number;
  finalized: boolean;
  draft_key: string;
  scoring_available: boolean;
  read_only?: boolean;
  episode: { episode_id: string; sample_rate_hz: number; sample_count: number };
  speakers: string[];
}

export interface Viewport {
  start: number;
  end: number;
}

export const timeLabel = (seconds: number) => {
  const ms = Math.round(Math.max(0, seconds) * 1000);
  const minutes = Math.floor(ms / 60000);
  const remainder = ((ms % 60000) / 1000).toFixed(3).padStart(6, "0");
  return `${String(minutes).padStart(2, "0")}:${remainder}`;
};

export function checkWords(words: Word[], turns: Turn[]): Word[] {
  const parents = new Map(turns.map(turn => [turn.turn_id, turn]));
  return words.map(word => {
    const turn = word.turn_id ? parents.get(word.turn_id) : undefined;
    const outside = turn && (word.start_sample !== null && word.end_sample !== null)
      && (word.start_sample < turn.start_sample || word.end_sample > turn.end_sample);
    return !turn || outside ? { ...word, needs_review: true } : word;
  });
}
