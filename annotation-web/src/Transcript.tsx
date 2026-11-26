import { useEffect, useRef, useState } from "react";
import { timeLabel, type Turn } from "./model";

const ROW_HEIGHT = 53;
const OVERSCAN = 4;

interface Props {
  turns: Turn[];
  time: number;
  rate: number;
  speakers: string[];
  selected: string | null;
  select: (turn: Turn) => void;
}

export function Transcript({ turns, time, rate, speakers, selected, select }: Props) {
  const host = useRef<HTMLDivElement>(null);
  const [scroll, setScroll] = useState(0);
  const [height, setHeight] = useState(400);
  const selectedIndex = turns.findIndex(turn => turn.turn_id === selected);
  useEffect(() => {
    const container = host.current;
    if (!container) return;
    const observer = new ResizeObserver(() => setHeight(container.clientHeight));
    observer.observe(container);
    return () => observer.disconnect();
  }, []);
  useEffect(() => {
    const container = host.current;
    if (!container || selectedIndex < 0) return;
    const top = selectedIndex * ROW_HEIGHT;
    if (top < container.scrollTop || top + ROW_HEIGHT > container.scrollTop + container.clientHeight) {
      container.scrollTop = top;
    }
  }, [selectedIndex]);

  const first = Math.max(0, Math.floor(scroll / ROW_HEIGHT) - OVERSCAN);
  const last = Math.ceil((scroll + height) / ROW_HEIGHT) + OVERSCAN;
  return <div ref={host} className="transcript-scroll" onScroll={event => setScroll(event.currentTarget.scrollTop)}>
    <div className="transcript-spacer" style={{ height: turns.length * ROW_HEIGHT }}>
      {turns.slice(first, last).map((turn, offset) => {
        const active = turn.start_sample / rate <= time && time < turn.end_sample / rate;
        return <button key={turn.turn_id}
          className={`transcript-row ${selected === turn.turn_id ? "selected" : ""} ${active ? "active" : ""}`}
          style={{ top: (first + offset) * ROW_HEIGHT }} aria-pressed={selected === turn.turn_id}
          data-active={active} onClick={() => select(turn)}>
          <span className={`speaker tone-${speakers.indexOf(turn.speaker_id)}`}>{turn.speaker_id}</span>
          <time>{timeLabel(turn.start_sample / rate)}</time>
          <span className="transcript-text">{turn.text || "Tanpa teks"}</span>
        </button>;
      })}
    </div>
  </div>;
}
