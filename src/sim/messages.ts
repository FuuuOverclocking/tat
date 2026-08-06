// 主线程 <-> 物理 Worker 的消息协议类型

export type InitialConfig = 'corner' | 'disk' | 'left';
export type SpeedDist = 'uniform' | 'maxwell';

export interface SimParams {
    n: number;
    seed: number;
    config: InitialConfig;
    speedDist: SpeedDist;
}

export type WorkerRequest =
    | { type: 'init'; opts: SimParams }
    | { type: 'tick'; dt: number }   // dt 为模拟时间增量 (已含速度倍率)
    | { type: 'reverse' };           // 微扰反演: 速度全部取反 (浮点误差即扰动源)

export interface StateMsg {
    type: 'state';
    pos: Float32Array;     // [x0,y0, x1,y1, ...]
    vel: Float32Array;
    counts: Float32Array;  // k*k 粗粒化网格计数
    time: number;
    entropy: number;       // 归一化熵 S/ln(k²)
    ke: number;
    ke0: number;
    collisions: number;
    r: number;
    n: number;
    gridK: number;
}
