// 物理 Worker: 持有引擎实例, 按主线程 tick 推进, 回传状态 (Transferable 双缓冲)
import { HardDiskEngine } from './engine.js';
import type { StateMsg, WorkerRequest } from './messages.js';

const GRID_K = 8; // 熵粗粒化网格

// DOM lib 下 self 的 postMessage 签名是 Window 版, 这里换成 Worker 语义的窄类型
const ctx = self as unknown as {
    onmessage: ((ev: MessageEvent<WorkerRequest>) => void) | null;
    postMessage(msg: StateMsg, transfer: Transferable[]): void;
};

let engine: HardDiskEngine | null = null;
const gridCounts = new Float64Array(GRID_K * GRID_K);

function postState(): void {
    if (!engine) return;
    const n = engine.n;
    // 每次分配新 buffer 并 transfer, 避免拷贝开销; 32KB 级别的分配 GC 压力可忽略
    const pos = new Float32Array(n * 2);
    const vel = new Float32Array(n * 2);
    for (let i = 0; i < n; i++) {
        pos[i * 2] = engine.x[i];
        pos[i * 2 + 1] = engine.y[i];
        vel[i * 2] = engine.vx[i];
        vel[i * 2 + 1] = engine.vy[i];
    }
    engine.gridCounts(GRID_K, gridCounts);
    const entropy = engine.entropy(GRID_K, gridCounts);
    const counts = Float32Array.from(gridCounts);
    ctx.postMessage({
        type: 'state',
        pos, vel, counts,
        time: engine.time,
        entropy,
        ke: engine.kineticEnergy(),
        ke0: engine.ke0,
        collisions: engine.collisions,
        r: engine.r,
        n,
        gridK: GRID_K,
    }, [pos.buffer, vel.buffer, counts.buffer]);
}

ctx.onmessage = (ev: MessageEvent<WorkerRequest>) => {
    const msg = ev.data;
    switch (msg.type) {
        case 'init':
            engine = new HardDiskEngine(msg.opts);
            postState();
            break;
        case 'tick':
            // dt 为模拟时间增量 (已含速度倍率)
            if (engine) {
                engine.advanceTo(engine.time + msg.dt);
                postState();
            }
            break;
        case 'reverse':
            if (engine) {
                engine.reverse();
                postState();
            }
            break;
    }
};
