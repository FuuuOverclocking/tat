// 缩放平移相机: 世界坐标 [0,1]², 屏幕像素坐标互转
export class Camera {
    scale = 1;    // 世界 -> [视口相对] 的缩放
    cx = 0.5;     // 视野中心 (世界坐标)
    cy = 0.5;

    private readonly canvas: HTMLCanvasElement;
    private _drag: { px: number; py: number; cx: number; cy: number } | null = null;

    constructor(canvas: HTMLCanvasElement) {
        this.canvas = canvas;
        this._bind();
    }

    // 视口基准边长 (像素): 取 min(w,h), 保证 [0,1]² 完整可见时为正方形
    get base(): number {
        return Math.min(this.canvas.clientWidth, this.canvas.clientHeight) * 0.94;
    }

    worldToScreen(wx: number, wy: number): [number, number] {
        const w = this.canvas.clientWidth, h = this.canvas.clientHeight;
        const s = this.base * this.scale;
        return [
            w / 2 + (wx - this.cx) * s,
            h / 2 - (wy - this.cy) * s, // y 轴翻转: 世界向上, 屏幕向下
        ];
    }

    screenToWorld(px: number, py: number): [number, number] {
        const w = this.canvas.clientWidth, h = this.canvas.clientHeight;
        const s = this.base * this.scale;
        return [
            this.cx + (px - w / 2) / s,
            this.cy - (py - h / 2) / s,
        ];
    }

    private _bind(): void {
        const c = this.canvas;
        c.addEventListener('wheel', (e: WheelEvent) => {
            e.preventDefault();
            const rect = c.getBoundingClientRect();
            const px = e.clientX - rect.left, py = e.clientY - rect.top;
            const [wx, wy] = this.screenToWorld(px, py);
            const f = Math.exp(-e.deltaY * 0.0015);
            this.scale = Math.min(80, Math.max(0.5, this.scale * f));
            // 保持鼠标下的世界点不动
            const [wx2, wy2] = this.screenToWorld(px, py);
            this.cx += wx - wx2;
            this.cy += wy - wy2;
        }, { passive: false });

        c.addEventListener('pointerdown', (e: PointerEvent) => {
            this._drag = { px: e.clientX, py: e.clientY, cx: this.cx, cy: this.cy };
            c.setPointerCapture(e.pointerId);
        });
        c.addEventListener('pointermove', (e: PointerEvent) => {
            if (!this._drag) return;
            const s = this.base * this.scale;
            this.cx = this._drag.cx - (e.clientX - this._drag.px) / s;
            this.cy = this._drag.cy + (e.clientY - this._drag.py) / s;
        });
        c.addEventListener('pointerup', () => { this._drag = null; });
        c.addEventListener('pointercancel', () => { this._drag = null; });
    }

    reset(): void { this.scale = 1; this.cx = 0.5; this.cy = 0.5; }
}
