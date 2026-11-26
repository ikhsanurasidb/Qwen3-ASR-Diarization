import { useRef } from "react";
import type { PointerEvent } from "react";
import type { Turn, Viewport } from "./model";
import { timeLabel } from "./model";

interface Props {
  speakers: string[];
  turns: Turn[];
  viewport: Viewport;
  time: number;
  rate: number;
  sampleCount: number;
  selected: string | null;
  select: (turn: Turn) => void;
  seek: (seconds: number) => void;
  resize: (turn: Turn, side: "start_sample" | "end_sample", sample: number) => void;
  beginEdit: () => void;
  readOnly?: boolean;
}

export function Timeline(props: Props) {
  const { speakers, turns, viewport, time, rate, selected, select, seek } = props;
  const span = viewport.end - viewport.start;
  const left = (seconds: number) => (seconds - viewport.start) * 100 / span;
  const drag = useRef<{ x: number; position: number; samplesPerPixel: number } | null>(null);

  function startDrag(event: PointerEvent<HTMLSpanElement>, turn: Turn, side: "start_sample" | "end_sample") {
    event.stopPropagation();
    event.preventDefault();
    const lane = event.currentTarget.closest(".lane-body");
    if (!lane || span <= 0 || event.button !== 0) return;
    props.beginEdit();
    drag.current = {
      x: event.clientX, position: turn[side], samplesPerPixel: rate * span / lane.clientWidth,
    };
    event.currentTarget.setPointerCapture(event.pointerId);
  }

  return <div className="lanes" aria-label="Lajur pembicara">
    <div className="lane time-axis" aria-hidden="true">
      <span />
      <div>
        <time>{timeLabel(viewport.start)}</time>
        <time>{timeLabel(viewport.start + span / 2)}</time>
        <time>{timeLabel(viewport.end)}</time>
      </div>
    </div>
    {speakers.map((speaker, index) => <div className="lane" key={speaker}>
      <span className={`speaker tone-${index}`}>{speaker}</span>
      <div className="lane-body" onClick={event => {
        const rect = event.currentTarget.getBoundingClientRect();
        seek(Math.min(viewport.end, viewport.start + (event.clientX - rect.left) / rect.width * span));
      }}>
        {turns.filter(turn => turn.speaker_id === speaker &&
          turn.end_sample / rate > viewport.start && turn.start_sample / rate < viewport.end)
          .map(turn => {
            const start = turn.start_sample / rate;
            const end = turn.end_sample / rate;
            const active = start <= time && time < end;
            const startPercent = Math.max(0, left(start));
            const endPercent = Math.min(100, left(end));
            return <div key={turn.turn_id} className={`region tone-${index} ${active ? "active" : ""} ${selected === turn.turn_id ? "selected" : ""}`}
              style={{ left: `${startPercent}%`, width: `${endPercent - startPercent}%` }}>
              <button className="region-select" title={`${timeLabel(start)} – ${timeLabel(end)}  ${turn.text}`}
                aria-pressed={selected === turn.turn_id} data-active={active}
                onClick={event => { event.stopPropagation(); select(turn); }}>
                {turn.text || "Tanpa teks"}
              </button>
              {!props.readOnly && (["start_sample", "end_sample"] as const).map(side => {
                if ((side === "start_sample" && start < viewport.start) ||
                    (side === "end_sample" && end > viewport.end)) return null;
                return <span className={`handle ${side === "start_sample" ? "start" : "end"}`}
                  key={side} aria-hidden="true"
                  onClick={event => event.stopPropagation()}
                  onPointerDown={event => startDrag(event, turn, side)}
                  onPointerMove={event => {
                    if (!drag.current || !event.currentTarget.hasPointerCapture(event.pointerId)) return;
                    const { position, x, samplesPerPixel } = drag.current;
                    const sample = Math.round(position + (event.clientX - x) * samplesPerPixel);
                    const bounded = side === "start_sample"
                      ? Math.max(0, Math.min(turn.end_sample - 1, sample))
                      : Math.min(props.sampleCount, Math.max(turn.start_sample + 1, sample));
                    props.resize(turn, side, bounded);
                  }}
                  onLostPointerCapture={() => { drag.current = null; }} />;
              })}
            </div>;
          })}
        {time >= viewport.start && time <= viewport.end &&
          <span className="playhead" style={{ left: `${left(time)}%` }} />}
      </div>
    </div>)}
  </div>;
}
