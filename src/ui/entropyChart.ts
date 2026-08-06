// 熵-时间曲线 (Canvas 2D), 支持反演时刻标记与理论最大熵参考线
interface Sample { t: number; s: number; }
interface Marker { t: number; label: string; }

export class EntropyChart {
    private readonly canvas: HTMLCanvasElement;
    private readonly ctx: CanvasRenderingContext2D;
    private samples: Sample[] = [];
    private markers: Marker[] = [];
    private readonly maxKeep = 4000; // 采样点上限, 超出后抽稀

    constructor(canvas: HTMLCanvasElement) {
        this.canvas = canvas;
        this.ctx = canvas.getContext('2d')!;
    }

    clear(): void { this.samples.length = 0; this.markers.length = 0; }

    add(t: number, s: number): void {
        const arr = this.samples;
        if (arr.length > 0 && t <= arr[arr.length - 1].t) return; // 时间不前进则跳过
        arr.push({ t, s });
        if (arr.length > this.maxKeep) {
            // 每隔一个丢一个, 保留曲线形状
            const half: Sample[] = [];
            for (let i = 0; i < arr.length; i += 2) half.push(arr[i]);
            this.samples = half;
        }
    }

    mark(t: number, label: string): void { this.markers.push({ t, label }); }

    draw(): void {
        const c = this.canvas, ctx = this.ctx;
        const dpr = Math.min(window.devicePixelRatio || 1, 2);
        const w = c.clientWidth, h = c.clientHeight;
        if (c.width !== Math.round(w * dpr)) { c.width = Math.round(w * dpr); c.height = Math.round(h * dpr); }
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        ctx.clearRect(0, 0, w, h);

        const padL = 34, padR = 8, padT = 14, padB = 18;
        const pw = w - padL - padR, ph = h - padT - padB;
        const arr = this.samples;

        // 坐标轴
        ctx.strokeStyle = 'rgba(255,255,255,0.25)';
        ctx.lineWidth = 1;
        ctx.strokeRect(padL, padT, pw, ph);

        // 参考线: 归一化最大熵 = 1
        const yOf = (s: number) => padT + ph - s * ph;
        ctx.strokeStyle = 'rgba(255,200,80,0.5)';
        ctx.setLineDash([4, 4]);
        ctx.beginPath();
        ctx.moveTo(padL, yOf(1));
        ctx.lineTo(padL + pw, yOf(1));
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.fillStyle = 'rgba(255,200,80,0.8)';
        ctx.font = '10px sans-serif';
        ctx.fillText('S_max', padL + 2, yOf(1) - 3);

        ctx.fillStyle = 'rgba(255,255,255,0.6)';
        ctx.fillText('S/S_max', 2, padT + 8);
        ctx.fillText('1.0', padL - 22, yOf(1) + 3);
        ctx.fillText('0', padL - 12, yOf(0) + 3);

        if (arr.length < 2) return;
        const t0 = arr[0].t, t1 = arr[arr.length - 1].t;
        const span = Math.max(t1 - t0, 1e-9);
        const xOf = (t: number) => padL + ((t - t0) / span) * pw;

        // 熵曲线
        ctx.strokeStyle = '#4fd1c5';
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.moveTo(xOf(arr[0].t), yOf(arr[0].s));
        for (let i = 1; i < arr.length; i++) ctx.lineTo(xOf(arr[i].t), yOf(arr[i].s));
        ctx.stroke();

        // 反演标记
        for (const m of this.markers) {
            if (m.t < t0 || m.t > t1) continue;
            const x = xOf(m.t);
            ctx.strokeStyle = 'rgba(240,100,120,0.85)';
            ctx.lineWidth = 1;
            ctx.setLineDash([3, 3]);
            ctx.beginPath();
            ctx.moveTo(x, padT);
            ctx.lineTo(x, padT + ph);
            ctx.stroke();
            ctx.setLineDash([]);
            ctx.fillStyle = 'rgba(240,100,120,0.95)';
            ctx.fillText(m.label, Math.min(x + 3, w - 52), padT + 10);
        }

        // 时间标注
        ctx.fillStyle = 'rgba(255,255,255,0.5)';
        ctx.fillText('t=' + t1.toFixed(1), w - 48, h - 5);
    }
}
