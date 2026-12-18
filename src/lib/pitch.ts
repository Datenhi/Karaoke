export interface PitchFrame {
    /** частота, Гц; null — тишина или неопределённый тон */
    freq: number | null;
    /** чёткость (минимум CMNDF): 0 — периодический сигнал, 1 — шум */
    clarity: number;
}

/** Итеративный FFT (radix-2, комплексный, по месту) */
function fft(re: Float32Array, im: Float32Array): void {
    const n = re.length;
    for (let i = 1, j = 0; i < n; i++) {
        let bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            let t = re[i]; re[i] = re[j]; re[j] = t;
            t = im[i]; im[i] = im[j]; im[j] = t;
        }
    }
    for (let len = 2; len <= n; len <<= 1) {
        const ang = (-2 * Math.PI) / len;
        const wRe = Math.cos(ang);
        const wIm = Math.sin(ang);
        const half = len >> 1;
        for (let i = 0; i < n; i += len) {
            let curRe = 1;
            let curIm = 0;
            for (let k = 0; k < half; k++) {
                const a = i + k;
                const b = a + half;
                const vRe = re[b] * curRe - im[b] * curIm;
                const vIm = re[b] * curIm + im[b] * curRe;
                re[b] = re[a] - vRe;
                im[b] = im[a] - vIm;
                re[a] += vRe;
                im[a] += vIm;
                const nRe = curRe * wRe - curIm * wIm;
                curIm = curRe * wIm + curIm * wRe;
                curRe = nRe;
            }
        }
    }
}

export class YinPitchDetector {
    readonly sampleRate: number;
    readonly bufferSize: number;
    private readonly threshold: number;
    private readonly fmin: number;
    private readonly fmax: number;
    private readonly silenceGate: number;
    private prevFreq: number | null = null;

    private readonly re: Float32Array;
    private readonly im: Float32Array;
    private readonly corr: Float32Array; // автокорреляция r(tau)
    private readonly diff: Float32Array;
    private readonly cmndf: Float32Array;
    private readonly prefix: Float32Array; // префиксные суммы x²
    private readonly work: Float32Array; // кадр после DC-фильтра

    constructor(sampleRate: number, bufferSize = 2048, threshold = 0.15, fmin = 70, fmax = 900, silenceGate = 0.004) {
        this.sampleRate = sampleRate;
        this.bufferSize = bufferSize;
        this.threshold = threshold;
        this.fmin = fmin;
        this.fmax = fmax;
        this.silenceGate = silenceGate;

        let fftSize = 1;
        while (fftSize < bufferSize * 2) fftSize <<= 1;
        this.re = new Float32Array(fftSize);
        this.im = new Float32Array(fftSize);
        this.corr = new Float32Array(fftSize);
        this.diff = new Float32Array(bufferSize + 1);
        this.cmndf = new Float32Array(bufferSize + 1);
        this.prefix = new Float32Array(bufferSize + 1);
        this.work = new Float32Array(bufferSize);
    }

    detect(frame: Float32Array): PitchFrame {
        const W = this.bufferSize;
        const N = this.re.length;
        const tauMin = Math.max(2, Math.floor(this.sampleRate / this.fmax));
        const tauMax = Math.min(W - 2, Math.ceil(this.sampleRate / this.fmin));

        // DC-фильтр: вычитаем среднее, чтобы постоянная составляющая не ломала анализ
        let mean = 0;
        for (let i = 0; i < W; i++) mean += frame[i];
        mean /= W;
        const x = this.work;
        for (let i = 0; i < W; i++) x[i] = frame[i] - mean;

        let energy = 0;
        for (let i = 0; i < W; i++) energy += x[i] * x[i];
        const rms = Math.sqrt(energy / W);
        if (rms < this.silenceGate) {
            this.prevFreq = null;
            return { freq: null, clarity: 1 };
        }

        // --- автокорреляция r(τ) = Σ x[i]·x[i+τ] через два БПФ ---
        this.re.fill(0);
        this.im.fill(0);
        for (let i = 0; i < W; i++) this.re[i] = x[i];
        fft(this.re, this.im); // X
        for (let k = 0; k < N; k++) {
            const p = this.re[k] * this.re[k] + this.im[k] * this.im[k]; // |X[k]|²
            this.re[k] = p; // спектр мощности — вещественный и симметричный
            this.im[k] = 0;
        }
        fft(this.re, this.im); // FFT(power) = N · IFFT(power) = N · r
        for (let k = 0; k < N; k++) this.corr[k] = this.re[k] / N;

        // --- префиксные суммы квадратов ---
        this.prefix[0] = 0;
        for (let i = 0; i < W; i++) this.prefix[i + 1] = this.prefix[i] + x[i] * x[i];

        // --- разностная функция d(τ) = e0(τ) + e1(τ) − 2r(τ) ---
        for (let tau = tauMin; tau <= tauMax; tau++) {
            const e0 = this.prefix[W - tau]; // Σ_{i<W-τ} x[i]²
            const e1 = this.prefix[W] - this.prefix[tau]; // Σ_{i≥τ} x[i]²
            this.diff[tau] = e0 + e1 - 2 * this.corr[tau];
        }

        // --- CMNDF ---
        let running = 0;
        for (let tau = tauMin; tau <= tauMax; tau++) {
            running += this.diff[tau];
            this.cmndf[tau] = running > 1e-12 ? (this.diff[tau] * (tau - tauMin + 1)) / running : 1;
        }

        // первый минимум ниже порога
        let tau = -1;
        let cmndfMin = 1;
        for (let t = tauMin; t <= tauMax; t++) {
            if (this.cmndf[t] < this.threshold) {
                let tt = t;
                while (tt + 1 <= tauMax && this.cmndf[tt + 1] < this.cmndf[tt]) tt++;
                tau = tt;
                cmndfMin = this.cmndf[tt];
                break;
            }
        }
        if (tau < 0) {
            // порог не достигнут — берём глобальный минимум
            for (let t = tauMin; t <= tauMax; t++) {
                if (this.cmndf[t] < cmndfMin) {
                    cmndfMin = this.cmndf[t];
                    tau = t;
                }
            }
            if (cmndfMin > 0.45) {
                this.prevFreq = null;
                return { freq: null, clarity: cmndfMin };
            }
        }

        // параболическая интерполяция
        let betterTau = tau;
        if (tau > tauMin && tau < tauMax) {
            const s0 = this.cmndf[tau - 1];
            const s1 = this.cmndf[tau];
            const s2 = this.cmndf[tau + 1];
            const denom = 2 * (2 * s1 - s2 - s0);
            if (Math.abs(denom) > 1e-12) betterTau = tau + (s2 - s0) / denom;
        }

        let freq = this.sampleRate / betterTau;

        // защита от октавных скачков: если вдруг в 2 раза от предыдущего — корректируем
        const prev = this.prevFreq;
        if (prev !== null && prev > 0) {
            const ratio = freq / prev;
            if (ratio > 1.92 && ratio < 2.08 && this.cmndf[Math.round(this.sampleRate / (freq / 2))] < 0.5) {
                freq /= 2;
            } else if (ratio > 0.45 && ratio < 0.55) {
                freq *= 2;
            }
        }
        this.prevFreq = freq;

        if (freq < this.fmin || freq > this.fmax) return { freq: null, clarity: cmndfMin };
        return { freq, clarity: cmndfMin };
    }
}