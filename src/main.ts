// 主线程: Worker 通信 / 渲染循环 / 历史记录 / UI 绑定
//
// 时间轴逻辑 (v2 重写): 显式三态状态机, 任何时刻只处于一种模式, 转换规则唯一:
//
//   forward ──「时间反演」──▶ rewind  ──到达 t=0──▶ forward (暂停, 已回到初始态)
//   forward ──「微扰反演」──▶ perturb ──到达 t=2T──▶ forward (暂停, 未回到初始态)
//
// - rewind (时间反演): 沿历史记录逐帧倒退, 100% 精确退回初始低熵态
// - perturb (微扰反演): 速度全部取反后继续真实模拟; 浮点舍入误差充当微扰,
//   被混沌指数放大, 系统无法退回 —— 展示宏观不可逆性的来源
// - 非 forward 模式下两个反演按钮禁用, 杜绝中途反演产生的混乱状态;
//   播放/暂停/单步/速度在所有模式下语义一致 (作用于当前模式的时间推进)
// - 微扰反演是一次性实验: 一旦启动, 本轮轨迹已被扰动"污染", 两个反演按钮
//   保持禁用 (避免"实验结束后还能时间反演"的困惑), 仅重置可开始新一轮
// - 修改初始条件/随机化/重置 = 无条件全量重置, 回到 forward
import { Camera } from './render/camera.js';
import { Renderer, type RenderState } from './render/renderer.js';
import { EntropyChart } from './ui/entropyChart.js';
import type { SimParams, StateMsg, WorkerRequest } from './sim/messages.js';

const $ = <T extends HTMLElement>(id: string): T => document.getElementById(id) as T;

// v2 默认值: 1.0× 速度 = v1 的 0.5× (每帧模拟时间 1/120), 默认粒子数 500
const BASE_DT = 1 / 120;
const HISTORY_MAX_BYTES = 96e6; // 历史快照内存上限, 超出后全程等比抽稀 (始终保留 t=0)

// ---- 类型 ----
interface HistFrame {
    t: number;
    pos: Float32Array;
    vel: Float32Array;
    entropy: number;
    counts: Float32Array;
}

type Mode =
    | { kind: 'forward' }
    | { kind: 'rewind'; simT: number; cursor: number }
    | { kind: 'perturb'; target: number };

// ---- 全局状态 ----
const canvas = $<HTMLCanvasElement>('view');
const camera = new Camera(canvas);
const renderer = new Renderer(canvas, camera);
const chart = new EntropyChart($<HTMLCanvasElement>('chart'));

let worker: Worker | null = null;
let latest: StateMsg | null = null; // Worker 最新物理状态
let awaiting = false;               // 是否有 tick 在途 (单在途, 防积压)
let mode: Mode = { kind: 'forward' };
let running = true;
let speed = 1;
let stepOnce = false;
let chartTime = 0;                  // 图表用的"演示时间", 始终前进
let history: HistFrame[] = [];      // 正向模式下逐帧记录, 供时间反演回放
let perturbed = false;              // 本轮是否已做过微扰反演 (轨迹被污染, 禁止再反演)

const params: SimParams = {
    n: 500,
    seed: (Math.random() * 1e9) >>> 0,
    config: 'corner',
    speedDist: 'uniform',
};

function post(msg: WorkerRequest): void { worker?.postMessage(msg); }

// ---- 历史记录: 超限时全程隔帧抽稀, 保证 t=0 帧永不丢失 ----
function recordHistory(s: StateMsg): void {
    history.push({ t: s.time, pos: s.pos, vel: s.vel, entropy: s.entropy, counts: s.counts });
    const bytesPerFrame = s.n * 16 + s.counts.length * 4;
    const maxFrames = Math.max(1200, (HISTORY_MAX_BYTES / bytesPerFrame) | 0);
    if (history.length > maxFrames) {
        const thinned: HistFrame[] = [];
        for (let i = 0; i < history.length; i += 2) thinned.push(history[i]);
        const last = history[history.length - 1];
        if (thinned[thinned.length - 1] !== last) thinned.push(last); // 末帧保持连续
        history = thinned;
    }
}

// ---- Worker 管理 ----
function initWorker(): void {
    if (worker) worker.terminate();
    worker = new Worker('./js/sim/worker.js', { type: 'module' });
    worker.onmessage = (ev: MessageEvent<StateMsg>) => {
        const s = ev.data;
        if (s.type !== 'state') return;
        latest = s;
        awaiting = false;
        // 仅正向未扰动时记录; 扰动后轨迹已污染无需回放, rewind 期间的迟到帧也丢弃
        if (mode.kind === 'forward' && !perturbed) recordHistory(s);
    };
    awaiting = true; // init 也会回一帧
    post({ type: 'init', opts: { ...params } });
}

function resetAll(): void {
    history = [];
    latest = null;
    mode = { kind: 'forward' };
    perturbed = false;
    running = true;
    chart.clear();
    chartTime = 0;
    initWorker();
    syncControls();
}

// ---- 时间反演 (精确回放): 沿历史逐帧倒退 ----
function startRewind(): void {
    if (mode.kind !== 'forward' || history.length < 2) return;
    const lastT = history[history.length - 1].t;
    mode = { kind: 'rewind', simT: lastT, cursor: history.length - 1 };
    chart.mark(chartTime, '时间反演');
    running = true;
    syncControls();
    setStatus('时间反演: 沿记录逐帧倒退, 熵曲线镜像下降, 将精确退回初始低熵态…');
}

// 回放到 t=0 后, 用同一 seed 重建引擎 → 状态严格等于初始态
function finishRewind(): void {
    history = [];
    latest = null;
    mode = { kind: 'forward' };
    running = false;
    initWorker();
    syncControls();
    setStatus('已精确退回初始低熵态 —— 微观可逆性演示完成。按「播放」再次正向演化。');
}

// ---- 微扰反演 (真实模拟): 速度取反, 浮点误差即微扰 ----
function startPerturb(): void {
    if (mode.kind !== 'forward' || perturbed || !latest || latest.time <= 0 || awaiting) return;
    post({ type: 'reverse' });
    mode = { kind: 'perturb', target: latest.time * 2 };
    perturbed = true;
    history = []; // 轨迹已被扰动污染, 回放记录作废
    chart.mark(chartTime, '微扰反演');
    running = true;
    syncControls();
    setStatus('微扰反演: 速度已全部取反, 真实反向模拟中。浮点舍入误差 (~10⁻¹⁶) 将被碰撞混沌指数放大…');
}

function finishPerturb(): void {
    mode = { kind: 'forward' };
    running = false;
    syncControls();
    setStatus('已反向演化同等时长 (t=2T), 但系统没有退回初始态: 微小误差被混沌放大 —— 宏观不可逆性由此涌现。本轮实验结束, 点「重置」或「随机化」开始新一轮。');
}

// ---- 回放采样: 在历史中定位 simT 所在帧区间并线性插值 ----
function sampleRewind(m: Extract<Mode, { kind: 'rewind' }>): HistFrame {
    while (m.cursor > 0 && history[m.cursor].t > m.simT) m.cursor--;
    while (m.cursor < history.length - 2 && history[m.cursor + 1].t < m.simT) m.cursor++;
    const a = history[m.cursor];
    const b = history[Math.min(m.cursor + 1, history.length - 1)];
    const span = b.t - a.t;
    const alpha = span > 1e-12 ? Math.min(1, Math.max(0, (m.simT - a.t) / span)) : 0;
    if (alpha === 0) return a;
    const len = a.pos.length;
    const pos = new Float32Array(len);
    for (let i = 0; i < len; i++) pos[i] = a.pos[i] + (b.pos[i] - a.pos[i]) * alpha;
    return {
        t: m.simT,
        pos,
        vel: alpha < 0.5 ? a.vel : b.vel, // 速度仅用于着色, 取邻近帧即可
        entropy: a.entropy + (b.entropy - a.entropy) * alpha,
        counts: alpha < 0.5 ? a.counts : b.counts,
    };
}

// ---- 主循环 ----
let fps = 0, fpsCount = 0, fpsLast = performance.now();

function frame(): void {
    requestAnimationFrame(frame);
    const doStep = running || stepOnce;
    stepOnce = false;

    if (mode.kind === 'rewind') {
        const m = mode;
        if (doStep) {
            m.simT -= BASE_DT * speed;
            chartTime += BASE_DT * speed;
            if (m.simT <= history[0].t) {
                const h = history[0]; // t=0 帧, 抽稀策略保证其存在
                chart.add(chartTime, h.entropy);
                drawFrame(toRenderState(h), h.t, h.entropy, null);
                finishRewind();
                return;
            }
        }
        const h = sampleRewind(m);
        chart.add(chartTime, h.entropy);
        drawFrame(toRenderState(h), h.t, h.entropy, null);
    } else {
        // forward / perturb: 请求 Worker 推进
        if (doStep && worker && !awaiting && latest) {
            let dt = BASE_DT * speed;
            if (mode.kind === 'perturb') {
                const remain = mode.target - latest.time;
                if (remain <= 1e-9) { finishPerturb(); dt = 0; }
                else dt = Math.min(dt, remain); // 钳制步长, 不越过 t=2T
            }
            if (dt > 0) {
                awaiting = true;
                post({ type: 'tick', dt });
                chartTime += dt;
            }
        }
        if (latest) {
            chart.add(chartTime, latest.entropy);
            drawFrame(latest, latest.time, latest.entropy, latest);
        }
    }

    syncControls();

    // FPS
    fpsCount++;
    const now = performance.now();
    if (now - fpsLast > 500) {
        fps = fpsCount * 1000 / (now - fpsLast);
        fpsCount = 0; fpsLast = now;
    }
}

function toRenderState(h: HistFrame): RenderState | null {
    if (!latest) return null; // r/n/gridK 元数据来自 Worker
    return { pos: h.pos, vel: h.vel, counts: h.counts, r: latest.r, n: latest.n, gridK: latest.gridK };
}

function drawFrame(s: RenderState | null, simT: number, entropy: number, full: StateMsg | null): void {
    // 平均速率 (用于着色/矢量长度归一化)
    let meanSpeed = 0.15;
    if (s) {
        let sum = 0;
        for (let i = 0; i < s.n; i++) {
            const vx = s.vel[i * 2], vy = s.vel[i * 2 + 1];
            sum += Math.sqrt(vx * vx + vy * vy);
        }
        meanSpeed = sum / s.n;
    }
    renderer.draw(s, {
        heatmap: $<HTMLInputElement>('tglHeatmap').checked,
        vectors: $<HTMLInputElement>('tglVectors').checked || camera.scale > 6, // 放大到微观自动显示
        meanSpeed,
    });
    if ($<HTMLInputElement>('tglChart').checked) {
        $('chartWrap').style.display = '';
        chart.draw();
    } else {
        $('chartWrap').style.display = 'none';
    }
    // 状态栏
    const keDrift = full && full.ke0 ? Math.abs(full.ke - full.ke0) / full.ke0 : null;
    const modeTag = mode.kind === 'rewind' ? '  [时间反演中]' : mode.kind === 'perturb' ? '  [微扰反演中]' : '';
    $('stats').textContent =
        `t=${simT.toFixed(1)}  S/Smax=${entropy.toFixed(3)}  ` +
        `碰撞=${full?.collisions ?? '-'}  ΔE/E=${keDrift != null ? keDrift.toExponential(1) : '-'}  ` +
        `${fps.toFixed(0)} fps  N=${s?.n ?? params.n}  缩放=${camera.scale.toFixed(1)}×` + modeTag;
}

// ---- UI ----
function setStatus(text: string): void { $('narrative').textContent = text; }

// 按当前模式同步全部控件的可用性与文案, 使"不可能的操作"直接不可点
function syncControls(): void {
    $<HTMLButtonElement>('btnPlay').textContent = running ? '⏸ 暂停' : '▶ 播放';
    $<HTMLButtonElement>('btnRewind').disabled = mode.kind !== 'forward' || perturbed || history.length < 2;
    $<HTMLButtonElement>('btnPerturb').disabled = mode.kind !== 'forward' || perturbed || !latest || latest.time <= 0;
}

function bindUI(): void {
    $<HTMLButtonElement>('btnPlay').onclick = () => { running = !running; syncControls(); };
    $<HTMLButtonElement>('btnStep').onclick = () => { running = false; stepOnce = true; syncControls(); };
    const speedInput = $<HTMLInputElement>('speed');
    speedInput.oninput = () => {
        speed = parseFloat(speedInput.value);
        $('speedVal').textContent = speed.toFixed(2) + '×';
    };
    $<HTMLButtonElement>('btnRewind').onclick = startRewind;
    $<HTMLButtonElement>('btnPerturb').onclick = startPerturb;
    $<HTMLButtonElement>('btnRandom').onclick = () => {
        params.seed = (Math.random() * 1e9) >>> 0;
        $<HTMLInputElement>('seed').value = String(params.seed);
        resetAll();
        setStatus('已随机化初始条件 (seed=' + params.seed + ')。');
    };
    $<HTMLButtonElement>('btnReset').onclick = () => {
        const v = parseInt($<HTMLInputElement>('seed').value, 10);
        if (!Number.isNaN(v)) params.seed = v >>> 0;
        resetAll();
        setStatus('已用 seed=' + params.seed + ' 重置。');
    };
    $<HTMLSelectElement>('selN').onchange = (e) => {
        params.n = parseInt((e.target as HTMLSelectElement).value, 10);
        resetAll();
    };
    $<HTMLSelectElement>('selConfig').onchange = (e) => {
        params.config = (e.target as HTMLSelectElement).value as SimParams['config'];
        resetAll();
    };
    $<HTMLSelectElement>('selDist').onchange = (e) => {
        params.speedDist = (e.target as HTMLSelectElement).value as SimParams['speedDist'];
        resetAll();
    };
    $<HTMLButtonElement>('btnCamReset').onclick = () => camera.reset();
    $<HTMLInputElement>('seed').value = String(params.seed);

    window.addEventListener('keydown', (e: KeyboardEvent) => {
        const tag = (e.target as HTMLElement).tagName;
        if (tag === 'INPUT' || tag === 'SELECT') return;
        if (e.code === 'Space') { e.preventDefault(); running = !running; syncControls(); }
        else if (e.key === 'r') startRewind();
    });
}

// ---- 启动 ----
bindUI();
initWorker();
syncControls();
setStatus('粒子从低熵状态开始扩散, 熵曲线上升。随时点「时间反演」精确回退, 或点「微扰反演」观察混沌发散。');
requestAnimationFrame(frame);
