"use client";

import { forwardRef, useCallback, useEffect, useImperativeHandle, useRef } from "react";
import type { PitchContour } from "@/lib/types";
import { buildSegments, foldToRange, type ContourSegment } from "@/lib/karaoke";

export interface PitchRollHandle {
    draw: (t: number, userTrail: { t: number; midi: number | null }[]) => void;
}

/**
 * Пиано-ролл мелодии текущей строки: опорные ноты вокала (янтарные блоки)
 * и след голоса пользователя (голубая линия). Показывает, КУДА и КАК петь.
 *
 * wordMask — интервалы слов текущей строки (пословное выравнивание).
 * Опорные ноты рисуем ТОЛЬКО внутри этих интервалов (±0.2 с): иначе на
 * треках с непрерывным бэк-вокалом/подпевкой в вокальной дорожке
 * «фразы пения» затягивают окно строки на проигрыши — и на пиано-ролле
 * появляются янтарные россыпи там, где никто не поёт словами.
 */
const PitchRoll = forwardRef<
    PitchRollHandle,
    {
        contour: PitchContour | null;
        lineStart: number;
        lineEnd: number;
        wordMask?: { start: number; end: number }[] | null;
    }
>(function PitchRoll({ contour, lineStart, lineEnd, wordMask }, ref) {
    const canvasRef = useRef<HTMLCanvasElement>(null);
    const segCacheRef = useRef<{ key: string; segs: ContourSegment[] }>({ key: "", segs: [] });

    // сбрасываем кэш при смене контура
    useEffect(() => {
        if (contour) segCacheRef.current = { key: "", segs: [] };
    }, [contour]);

    const draw = useCallback(
        (t: number, userTrail: { t: number; midi: number | null }[]) => {
            const canvas = canvasRef.current;
            if (!canvas) return;
            const ctx = canvas.getContext("2d");
            if (!ctx) return;

            const dpr = Math.min(2, window.devicePixelRatio || 1);
            const w = canvas.clientWidth;
            const h = canvas.clientHeight;
            if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
                canvas.width = w * dpr;
                canvas.height = h * dpr;
            }
            ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
            ctx.clearRect(0, 0, w, h);

            if (!contour || contour.t.length === 0) {
                ctx.fillStyle = "rgba(169,158,140,0.55)";
                ctx.font = "13px system-ui";
                ctx.textAlign = "center";
                ctx.fillText("опорная мелодия недоступна", w / 2, h / 2 + 4);
                return;
            }

            // окно отображения: строка + хвост слева
            const t0 = lineStart - 0.6;
            const t1 = Math.max(lineEnd + 0.35, t0 + 1.5);
            const span = t1 - t0;
            const pxPerSec = w / span;

            // кэш сегментов по строке
            const key = `${lineStart.toFixed(2)}-${lineEnd.toFixed(2)}`;
            if (segCacheRef.current.key !== key) {
                segCacheRef.current = { key, segs: buildSegments(contour, lineStart - 0.5, lineEnd + 0.5) };
            }
            const segs = segCacheRef.current.segs;

            // Диапазон нот: устойчивые перцентили (по суммарной длительности),
            // чтобы одиночная октавная ошибка YIN не растягивала шкалу.
            // Выбросы по октавам сворачиваем в диапазон.
            let total = 0;
            for (const s of segs) total += s.end - s.start;
            const sorted = [...segs].sort((a, b) => a.midi - b.midi);
            let p10 = sorted[0]?.midi ?? 55;
            let p90 = sorted[sorted.length - 1]?.midi ?? 67;
            if (total > 0) {
                let acc = 0;
                for (const s of sorted) {
                    acc += s.end - s.start;
                    if (acc >= total * 0.1) {
                        p10 = s.midi;
                        break;
                    }
                }
                acc = 0;
                for (const s of sorted) {
                    acc += s.end - s.start;
                    if (acc >= total * 0.9) {
                        p90 = s.midi;
                        break;
                    }
                }
            }
            let lo = p10 - 2;
            let hi = p90 + 2;
            if (hi - lo < 14) {
                const mid = (lo + hi) / 2;
                lo = mid - 7;
                hi = mid + 7;
            }
            for (const s of segs) s.midi = foldToRange(s.midi, lo, hi);
            if (hi - lo > 24) {
                // очень широкий диапазон — сжимаем к центру, чтобы дорожка была крупнее
                const mid = (lo + hi) / 2;
                lo = mid - 12;
                hi = mid + 12;
            }
            const midiToY = (m: number) => h - 8 - ((m - lo) / (hi - lo)) * (h - 16);

            // в этом окне нет опорных нот (пауза вокала) — подсказка, но след голоса рисуем
            if (segs.length === 0) {
                ctx.fillStyle = "rgba(169,158,140,0.55)";
                ctx.font = "13px system-ui";
                ctx.textAlign = "center";
                ctx.fillText("опорная мелодия недоступна", w / 2, h / 2 + 4);
            }

            // фоновые линии полутонов
            ctx.strokeStyle = "rgba(255,255,255,0.05)";
            ctx.lineWidth = 1;
            for (let m = Math.ceil(lo); m <= Math.floor(hi); m++) {
                const y = midiToY(m);
                ctx.beginPath();
                ctx.moveTo(0, y);
                ctx.lineTo(w, y);
                ctx.stroke();
            }

            // опорные ноты (янтарь — мелодия, как и заливка текста).
            // Маленькие паузы между сегментами (<= 0.12 с) сшиваем, чтобы блоки
            // выглядели сплошными нотами, а не пунктиром.
            // Анти-«фантомы»: с wordMask рисуем только ноты в пределах слов
            // текущей строки (±0.2 с) — бэк-вокал вне слов не показываем.
            const PAD = 0.2;
            const inMask = (a: number, b: number) => {
                if (!wordMask || wordMask.length === 0) return true;
                for (const w of wordMask) {
                    if (a <= w.end + PAD && b >= w.start - PAD) return true;
                }
                return false;
            };
            const noteH = Math.max(4, (h - 16) / (hi - lo) - 2);
            ctx.fillStyle = "rgba(240,180,41,0.8)";
            for (let i = 0; i < segs.length; i++) {
                const s = segs[i];
                if (!inMask(s.start, s.end)) continue;
                const next = segs[i + 1];
                const x = (s.start - t0) * pxPerSec;
                const xEnd =
                    next && next.start - s.end <= 0.12
                        ? (next.start - t0) * pxPerSec
                        : (s.end - t0) * pxPerSec + Math.max(3, pxPerSec * contour.hop * 0.85);
                const y = midiToY(s.midi);
                const r = 3;
                const ww = Math.max(3, xEnd - x);
                roundRect(ctx, x, y - noteH / 2, ww, noteH, r);
                ctx.fill();
            }

            // след пользователя (голубой — голос)
            const recent = userTrail.filter((p) => p.midi !== null && p.t >= t0 && p.t <= t1 + 0.2);
            if (recent.length > 0) {
                ctx.strokeStyle = "rgba(111,214,223,0.95)";
                ctx.lineWidth = 3;
                ctx.lineJoin = "round";
                ctx.lineCap = "round";
                ctx.beginPath();
                let started = false;
                for (const p of recent) {
                    const m = foldToRange(p.midi as number, lo, hi);
                    const x = (p.t - t0) * pxPerSec;
                    const y = midiToY(m);
                    if (!started) {
                        ctx.moveTo(x, y);
                        started = true;
                    } else {
                        ctx.lineTo(x, y);
                    }
                }
                ctx.stroke();
                const lastP = recent[recent.length - 1];
                const lx = (lastP.t - t0) * pxPerSec;
                const ly = midiToY(foldToRange(lastP.midi as number, lo, hi));
                ctx.fillStyle = "#6fd6df";
                ctx.beginPath();
                ctx.arc(lx, ly, 4.5, 0, Math.PI * 2);
                ctx.fill();
            }

            // курсор
            const cx = (t - t0) * pxPerSec;
            ctx.strokeStyle = "rgba(255,255,255,0.75)";
            ctx.lineWidth = 1.5;
            ctx.beginPath();
            ctx.moveTo(cx, 2);
            ctx.lineTo(cx, h - 2);
            ctx.stroke();
        },
        [contour, lineStart, lineEnd, wordMask],
    );

    useImperativeHandle(ref, () => ({ draw }), [draw]);

    return (
        <canvas
            ref={canvasRef}
            className="w-full h-full block rounded-xl"
            style={{ background: "rgba(18,14,11,0.65)" }}
        />
    );
});

function roundRect(ctx: CanvasRenderingContext2D, x: number, y: number, w: number, h: number, r: number) {
    const rr = Math.min(r, w / 2, h / 2);
    ctx.beginPath();
    ctx.moveTo(x + rr, y);
    ctx.arcTo(x + w, y, x + w, y + h, rr);
    ctx.arcTo(x + w, y + h, x, y + h, rr);
    ctx.arcTo(x, y + h, x, y, rr);
    ctx.arcTo(x, y, x + w, y, rr);
    ctx.closePath();
}

export default PitchRoll;