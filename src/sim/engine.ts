// 事件驱动 (event-driven) 二维硬圆盘弹性碰撞引擎
// 参考 Sedgewick & Wayne 的经典算法: 事件优先队列 + 碰撞计数惰性失效
// 容器为 [0,1] x [0,1], 等质量粒子, 完全弹性碰撞

import { mulberry32, makeGaussian } from '../util/rng.js';
import type { SimParams, InitialConfig, SpeedDist } from './messages.js';

const WALL_V = -1; // 垂直墙 (左右, 反转 vx)
const WALL_H = -2; // 水平墙 (上下, 反转 vy)

interface SimEvent {
    t: number;   // 事件绝对时刻
    a: number;   // 粒子 a
    b: number;   // 粒子 b 或墙常量
    ca: number;  // 入堆时 a 的碰撞计数
    cb: number;
}

type Region =
    | { x0: number; y0: number; w: number; h: number }
    | { cx: number; cy: number; rad: number };

// ---- 二叉小顶堆, 按事件时间排序 ----
class EventHeap {
    private arr: SimEvent[] = [];
    get size(): number { return this.arr.length; }
    clear(): void { this.arr.length = 0; }
    push(e: SimEvent): void {
        const a = this.arr;
        a.push(e);
        let i = a.length - 1;
        while (i > 0) {
            const p = (i - 1) >> 1;
            if (a[p].t <= a[i].t) break;
            const tmp = a[p]; a[p] = a[i]; a[i] = tmp;
            i = p;
        }
    }
    peek(): SimEvent { return this.arr[0]; }
    pop(): SimEvent {
        const a = this.arr;
        const top = a[0];
        const last = a.pop()!;
        if (a.length > 0) {
            a[0] = last;
            let i = 0;
            for (; ;) {
                const l = 2 * i + 1, r = l + 1;
                let m = i;
                if (l < a.length && a[l].t < a[m].t) m = l;
                if (r < a.length && a[r].t < a[m].t) m = r;
                if (m === i) break;
                const tmp = a[m]; a[m] = a[i]; a[i] = tmp;
                i = m;
            }
        }
        return top;
    }
}

export class HardDiskEngine {
    readonly n: number;
    readonly seed: number;
    readonly config: InitialConfig;
    readonly speedDist: SpeedDist;
    readonly x: Float64Array;
    readonly y: Float64Array;
    readonly vx: Float64Array;
    readonly vy: Float64Array;
    readonly ke0: number;
    r = 0;
    time = 0;
    collisions = 0;

    private packing: number;
    private readonly cnt: Uint32Array; // 每个粒子的碰撞计数, 用于事件失效判定
    private readonly heap = new EventHeap();

    constructor(opts: SimParams & { packing?: number }) {
        this.n = opts.n;
        this.seed = opts.seed >>> 0;
        this.config = opts.config;
        this.speedDist = opts.speedDist;
        this.packing = opts.packing ?? 0.22; // 初始区域内的面积占比

        const n = this.n;
        this.x = new Float64Array(n);
        this.y = new Float64Array(n);
        this.vx = new Float64Array(n);
        this.vy = new Float64Array(n);
        this.cnt = new Uint32Array(n);

        this._initState();
        this._rebuildQueue();
        this.ke0 = this.kineticEnergy();
    }

    // ---- 初始条件: 在指定区域内用抖动网格放置, 保证无重叠 ----
    private _initState(): void {
        const rand = mulberry32(this.seed);
        const gauss = makeGaussian(rand);
        const n = this.n;

        // 区域定义 (x0,y0,w,h) 或圆
        let region: Region;
        if (this.config === 'corner') region = { x0: 0.02, y0: 0.02, w: 0.34, h: 0.34 };
        else if (this.config === 'left') region = { x0: 0.02, y0: 0.02, w: 0.46, h: 0.96 };
        else region = { cx: 0.5, cy: 0.5, rad: 0.2 }; // disk

        const area = 'rad' in region
            ? Math.PI * region.rad * region.rad
            : region.w * region.h;
        // 由目标堆积率反解半径
        this.r = Math.sqrt(this.packing * area / (n * Math.PI));

        // 网格放置: 格距 = 2r * margin
        const spacing = this.r * 2.3;
        const jitter = (spacing - 2 * this.r) * 0.45;
        const pts: Array<[number, number]> = [];
        if ('rad' in region) {
            const R = region.rad - this.r;
            for (let gy = region.cy - R; gy <= region.cy + R; gy += spacing)
                for (let gx = region.cx - R; gx <= region.cx + R; gx += spacing) {
                    const dx = gx - region.cx, dy = gy - region.cy;
                    if (dx * dx + dy * dy <= R * R) pts.push([gx, gy]);
                }
        } else {
            for (let gy = region.y0 + this.r; gy + this.r <= region.y0 + region.h; gy += spacing)
                for (let gx = region.x0 + this.r; gx + this.r <= region.x0 + region.w; gx += spacing)
                    pts.push([gx, gy]);
        }
        if (pts.length < n) {
            // 位置不够则收缩半径重来 (最多几次)
            this.packing *= 0.8;
            if (this.packing < 0.02) throw new Error('无法放置粒子: 密度过高');
            return this._initState();
        }
        // Fisher-Yates 打乱取前 n 个
        for (let i = pts.length - 1; i > 0; i--) {
            const j = (rand() * (i + 1)) | 0;
            const t = pts[i]; pts[i] = pts[j]; pts[j] = t;
        }
        let sx = 0, sy = 0;
        for (let i = 0; i < n; i++) {
            this.x[i] = pts[i][0] + (rand() * 2 - 1) * jitter;
            this.y[i] = pts[i][1] + (rand() * 2 - 1) * jitter;
            if (this.speedDist === 'maxwell') {
                this.vx[i] = gauss() * 0.12;
                this.vy[i] = gauss() * 0.12;
            } else {
                const th = rand() * Math.PI * 2;
                this.vx[i] = Math.cos(th) * 0.15;
                this.vy[i] = Math.sin(th) * 0.15;
            }
            sx += this.vx[i]; sy += this.vy[i];
        }
        // 消去净动量, 避免整体漂移
        sx /= n; sy /= n;
        for (let i = 0; i < n; i++) { this.vx[i] -= sx; this.vy[i] -= sy; }
    }

    // ---- 碰撞时间预测 ----
    private _timeToHit(i: number, j: number): number {
        const dx = this.x[j] - this.x[i], dy = this.y[j] - this.y[i];
        const dvx = this.vx[j] - this.vx[i], dvy = this.vy[j] - this.vy[i];
        const dvdr = dx * dvx + dy * dvy;
        if (dvdr >= 0) return Infinity;
        const dvdv = dvx * dvx + dvy * dvy;
        if (dvdv === 0) return Infinity;
        const drdr = dx * dx + dy * dy;
        const sigma = 2 * this.r;
        const d = dvdr * dvdr - dvdv * (drdr - sigma * sigma);
        if (d < 0) return Infinity;
        const t = -(dvdr + Math.sqrt(d)) / dvdv;
        return t > 0 ? t : Infinity;
    }

    private _timeToWallV(i: number): number { // 左右墙
        const vx = this.vx[i];
        if (vx > 0) return (1 - this.r - this.x[i]) / vx;
        if (vx < 0) return (this.r - this.x[i]) / vx;
        return Infinity;
    }

    private _timeToWallH(i: number): number { // 上下墙
        const vy = this.vy[i];
        if (vy > 0) return (1 - this.r - this.y[i]) / vy;
        if (vy < 0) return (this.r - this.y[i]) / vy;
        return Infinity;
    }

    // 为粒子 i 预测所有未来事件并入堆
    private _predict(i: number): void {
        if (i < 0) return;
        const tv = this._timeToWallV(i);
        if (tv < Infinity) this.heap.push({ t: this.time + tv, a: i, b: WALL_V, ca: this.cnt[i], cb: 0 });
        const th = this._timeToWallH(i);
        if (th < Infinity) this.heap.push({ t: this.time + th, a: i, b: WALL_H, ca: this.cnt[i], cb: 0 });
        for (let j = 0; j < this.n; j++) {
            if (j === i) continue;
            const t = this._timeToHit(i, j);
            if (t < Infinity) this.heap.push({ t: this.time + t, a: i, b: j, ca: this.cnt[i], cb: this.cnt[j] });
        }
    }

    private _rebuildQueue(): void {
        this.heap.clear();
        // 初始 O(N^2): 只预测 j > i 的对, 加墙
        for (let i = 0; i < this.n; i++) {
            const tv = this._timeToWallV(i);
            if (tv < Infinity) this.heap.push({ t: this.time + tv, a: i, b: WALL_V, ca: this.cnt[i], cb: 0 });
            const th = this._timeToWallH(i);
            if (th < Infinity) this.heap.push({ t: this.time + th, a: i, b: WALL_H, ca: this.cnt[i], cb: 0 });
            for (let j = i + 1; j < this.n; j++) {
                const t = this._timeToHit(i, j);
                if (t < Infinity) this.heap.push({ t: this.time + t, a: i, b: j, ca: this.cnt[i], cb: this.cnt[j] });
            }
        }
    }

    private _moveAll(dt: number): void {
        if (dt === 0) return;
        for (let i = 0; i < this.n; i++) {
            this.x[i] += this.vx[i] * dt;
            this.y[i] += this.vy[i] * dt;
        }
        this.time += dt;
    }

    private _resolvePair(i: number, j: number): void {
        const dx = this.x[j] - this.x[i], dy = this.y[j] - this.y[i];
        const dvx = this.vx[j] - this.vx[i], dvy = this.vy[j] - this.vy[i];
        const dvdr = dx * dvx + dy * dvy;
        const dist = Math.sqrt(dx * dx + dy * dy);
        // 等质量弹性碰撞冲量
        const J = dvdr / dist;
        const Jx = J * dx / dist, Jy = J * dy / dist;
        this.vx[i] += Jx; this.vy[i] += Jy;
        this.vx[j] -= Jx; this.vy[j] -= Jy;
        this.cnt[i]++; this.cnt[j]++;
        this.collisions++;
    }

    /** 把模拟推进到绝对时刻 targetTime */
    advanceTo(targetTime: number): void {
        const heap = this.heap;
        let guard = 0;
        while (heap.size > 0 && heap.peek().t <= targetTime) {
            const e = heap.pop();
            // 惰性失效: 碰撞计数不匹配说明事件已过期
            if (this.cnt[e.a] !== e.ca) continue;
            if (e.b >= 0 && this.cnt[e.b] !== e.cb) continue;
            this._moveAll(e.t - this.time);
            if (e.b === WALL_V) { this.vx[e.a] = -this.vx[e.a]; this.cnt[e.a]++; }
            else if (e.b === WALL_H) { this.vy[e.a] = -this.vy[e.a]; this.cnt[e.a]++; }
            else this._resolvePair(e.a, e.b);
            this._predict(e.a);
            if (e.b >= 0) this._predict(e.b);
            if (++guard > 200000) { console.warn('事件数异常, 中断本帧'); break; }
        }
        this._moveAll(targetTime - this.time);
    }

    /**
     * 微扰反演: 所有速度取反, 事件队列全部失效重建。
     * 不额外加扰动 —— 事件求解中的浮点舍入误差 (~1e-16) 已足以充当微扰源,
     * 被碰撞混沌指数放大后, 系统无法退回初始态。
     */
    reverse(): void {
        for (let i = 0; i < this.n; i++) { this.vx[i] = -this.vx[i]; this.vy[i] = -this.vy[i]; }
        this._rebuildQueue();
    }

    kineticEnergy(): number {
        let ke = 0;
        for (let i = 0; i < this.n; i++) ke += this.vx[i] * this.vx[i] + this.vy[i] * this.vy[i];
        return 0.5 * ke;
    }

    /** 粗粒化: k x k 网格计数 */
    gridCounts(k: number, out: Float64Array): Float64Array {
        out.fill(0);
        for (let i = 0; i < this.n; i++) {
            let cx = (this.x[i] * k) | 0, cy = (this.y[i] * k) | 0;
            if (cx < 0) cx = 0; else if (cx >= k) cx = k - 1;
            if (cy < 0) cy = 0; else if (cy >= k) cy = k - 1;
            out[cy * k + cx]++;
        }
        return out;
    }

    /** 空间粗粒化熵 S = -Σ p ln p, 返回归一化到 [0,1] 的值 (除以 ln(k²)) */
    entropy(k: number, counts: Float64Array): number {
        let s = 0;
        const n = this.n;
        for (let c = 0; c < counts.length; c++) {
            if (counts[c] > 0) {
                const p = counts[c] / n;
                s -= p * Math.log(p);
            }
        }
        return s / Math.log(k * k);
    }
}
