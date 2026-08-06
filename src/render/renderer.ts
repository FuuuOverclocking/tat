// WebGL2 渲染器: instanced 绘制粒子圆盘 (SDF 抗锯齿)、密度热力图、容器边框、速度矢量
import type { Camera } from './camera.js';

/** 渲染一帧所需的最小状态 (可来自 Worker 最新帧, 也可来自历史回放帧) */
export interface RenderState {
    pos: Float32Array;
    vel: Float32Array;
    counts: Float32Array;
    r: number;
    n: number;
    gridK: number;
}

export interface ViewOptions {
    heatmap: boolean;
    vectors: boolean;
    meanSpeed: number;
}

const VS_DISK = `#version 300 es
layout(location=0) in vec2 aCorner;   // 单位四边形角点 [-1,1]²
layout(location=1) in vec2 aPos;      // 实例: 世界位置
layout(location=2) in float aSpeed;   // 实例: 速率 (用于着色)
uniform vec2 uCenter;   // 相机中心 (世界)
uniform float uScale;   // 世界 -> clip 的缩放 (x)
uniform vec2 uAspect;   // (1, w/h) 修正
uniform float uRadius;  // 粒子半径 (世界)
out vec2 vCorner;
out float vSpeed;
void main() {
  vCorner = aCorner;
  vSpeed = aSpeed;
  vec2 world = aPos + aCorner * uRadius * 1.15; // 留出抗锯齿边缘
  vec2 clip = (world - uCenter) * uScale * uAspect * 2.0;
  gl_Position = vec4(clip, 0.0, 1.0);
}`;

const FS_DISK = `#version 300 es
precision highp float;
in vec2 vCorner;
in float vSpeed;
uniform float uPixPerUnit; // 单位 corner 对应的像素数, 用于抗锯齿宽度
out vec4 fragColor;
// 按速率着色: 慢=青蓝 快=橙红
vec3 speedColor(float s) {
  float t = clamp(s, 0.0, 1.0);
  vec3 slow = vec3(0.25, 0.68, 0.90);
  vec3 mid  = vec3(0.55, 0.85, 0.55);
  vec3 fast = vec3(1.00, 0.55, 0.25);
  return t < 0.5 ? mix(slow, mid, t * 2.0) : mix(mid, fast, t * 2.0 - 1.0);
}
void main() {
  float d = length(vCorner) - 0.87; // 0.87*1.15 ≈ 1.0 半径
  float aa = 1.5 / max(uPixPerUnit, 1.0);
  float alpha = 1.0 - smoothstep(0.0, aa, d);
  if (alpha <= 0.003) discard;
  vec3 col = speedColor(vSpeed);
  // 轻微内部明暗提升立体感
  col *= 1.0 - smoothstep(0.3, 0.87, length(vCorner)) * 0.25;
  fragColor = vec4(col, alpha);
}`;

const VS_QUAD = `#version 300 es
layout(location=0) in vec2 aCorner;      // [-0.5,0.5]²
layout(location=1) in vec2 aCellPos;     // 实例: 格子中心 (世界)
layout(location=2) in float aDensity;    // 实例: 密度 0..1
uniform vec2 uCenter;
uniform float uScale;
uniform vec2 uAspect;
uniform float uCellSize;
out float vDensity;
void main() {
  vDensity = aDensity;
  vec2 world = aCellPos + aCorner * uCellSize;
  vec2 clip = (world - uCenter) * uScale * uAspect * 2.0;
  gl_Position = vec4(clip, 0.0, 1.0);
}`;

const FS_QUAD = `#version 300 es
precision highp float;
in float vDensity;
out vec4 fragColor;
void main() {
  // 密度热力: 深蓝 -> 品红, 低密度近乎透明
  float t = clamp(vDensity, 0.0, 1.0);
  vec3 col = mix(vec3(0.05, 0.1, 0.4), vec3(0.9, 0.15, 0.5), t);
  fragColor = vec4(col, t * 0.45);
}`;

const VS_LINE = `#version 300 es
layout(location=0) in vec2 aPos; // 世界坐标
uniform vec2 uCenter;
uniform float uScale;
uniform vec2 uAspect;
void main() {
  vec2 clip = (aPos - uCenter) * uScale * uAspect * 2.0;
  gl_Position = vec4(clip, 0.0, 1.0);
}`;

const FS_LINE = `#version 300 es
precision highp float;
uniform vec4 uColor;
out vec4 fragColor;
void main() { fragColor = uColor; }`;

function compile(gl: WebGL2RenderingContext, type: number, src: string): WebGLShader {
    const s = gl.createShader(type)!;
    gl.shaderSource(s, src);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS))
        throw new Error('shader 编译失败: ' + gl.getShaderInfoLog(s));
    return s;
}

function program(gl: WebGL2RenderingContext, vs: string, fs: string): WebGLProgram {
    const p = gl.createProgram()!;
    gl.attachShader(p, compile(gl, gl.VERTEX_SHADER, vs));
    gl.attachShader(p, compile(gl, gl.FRAGMENT_SHADER, fs));
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS))
        throw new Error('program 链接失败: ' + gl.getProgramInfoLog(p));
    return p;
}

export class Renderer {
    private readonly canvas: HTMLCanvasElement;
    private readonly camera: Camera;
    private readonly gl: WebGL2RenderingContext;

    private readonly progDisk: WebGLProgram;
    private readonly vaoDisk: WebGLVertexArrayObject;
    private readonly bufPos: WebGLBuffer;
    private readonly bufSpeed: WebGLBuffer;

    private readonly progQuad: WebGLProgram;
    private readonly vaoQuad: WebGLVertexArrayObject;
    private readonly bufCell: WebGLBuffer;
    private readonly bufDens: WebGLBuffer;
    private _cellK = 0;

    private readonly progLine: WebGLProgram;
    private readonly vaoLine: WebGLVertexArrayObject;
    private readonly bufLine: WebGLBuffer;
    private readonly _borderVerts = new Float32Array([0, 0, 1, 0, 1, 1, 0, 1, 0, 0]);

    private _speedBuf: Float32Array | null = null; // 复用的速率数组

    constructor(canvas: HTMLCanvasElement, camera: Camera) {
        this.canvas = canvas;
        this.camera = camera;
        const gl = canvas.getContext('webgl2', { antialias: true, alpha: false });
        if (!gl) throw new Error('WebGL2 不可用');
        this.gl = gl;

        gl.enable(gl.BLEND);
        gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);

        // ---- 粒子 ----
        this.progDisk = program(gl, VS_DISK, FS_DISK);
        this.vaoDisk = gl.createVertexArray()!;
        gl.bindVertexArray(this.vaoDisk);
        const corner = new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]);
        const bufCorner = gl.createBuffer()!;
        gl.bindBuffer(gl.ARRAY_BUFFER, bufCorner);
        gl.bufferData(gl.ARRAY_BUFFER, corner, gl.STATIC_DRAW);
        gl.enableVertexAttribArray(0);
        gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
        this.bufPos = gl.createBuffer()!;
        gl.bindBuffer(gl.ARRAY_BUFFER, this.bufPos);
        gl.enableVertexAttribArray(1);
        gl.vertexAttribPointer(1, 2, gl.FLOAT, false, 0, 0);
        gl.vertexAttribDivisor(1, 1);
        this.bufSpeed = gl.createBuffer()!;
        gl.bindBuffer(gl.ARRAY_BUFFER, this.bufSpeed);
        gl.enableVertexAttribArray(2);
        gl.vertexAttribPointer(2, 1, gl.FLOAT, false, 0, 0);
        gl.vertexAttribDivisor(2, 1);
        gl.bindVertexArray(null);

        // ---- 热力图 ----
        this.progQuad = program(gl, VS_QUAD, FS_QUAD);
        this.vaoQuad = gl.createVertexArray()!;
        gl.bindVertexArray(this.vaoQuad);
        const qc = new Float32Array([-0.5, -0.5, 0.5, -0.5, -0.5, 0.5, 0.5, 0.5]);
        const bufQC = gl.createBuffer()!;
        gl.bindBuffer(gl.ARRAY_BUFFER, bufQC);
        gl.bufferData(gl.ARRAY_BUFFER, qc, gl.STATIC_DRAW);
        gl.enableVertexAttribArray(0);
        gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
        this.bufCell = gl.createBuffer()!;
        gl.bindBuffer(gl.ARRAY_BUFFER, this.bufCell);
        gl.enableVertexAttribArray(1);
        gl.vertexAttribPointer(1, 2, gl.FLOAT, false, 0, 0);
        gl.vertexAttribDivisor(1, 1);
        this.bufDens = gl.createBuffer()!;
        gl.bindBuffer(gl.ARRAY_BUFFER, this.bufDens);
        gl.enableVertexAttribArray(2);
        gl.vertexAttribPointer(2, 1, gl.FLOAT, false, 0, 0);
        gl.vertexAttribDivisor(2, 1);
        gl.bindVertexArray(null);

        // ---- 线框 (容器边框 + 速度矢量) ----
        this.progLine = program(gl, VS_LINE, FS_LINE);
        this.vaoLine = gl.createVertexArray()!;
        gl.bindVertexArray(this.vaoLine);
        this.bufLine = gl.createBuffer()!;
        gl.bindBuffer(gl.ARRAY_BUFFER, this.bufLine);
        gl.enableVertexAttribArray(0);
        gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
        gl.bindVertexArray(null);
    }

    private _resize(): void {
        const c = this.canvas;
        const dpr = Math.min(window.devicePixelRatio || 1, 2);
        const w = Math.round(c.clientWidth * dpr), h = Math.round(c.clientHeight * dpr);
        if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
        this.gl.viewport(0, 0, w, h);
    }

    private _setCameraUniforms(prog: WebGLProgram): number {
        const gl = this.gl, cam = this.camera, c = this.canvas;
        const w = c.clientWidth, h = c.clientHeight;
        const scale = cam.base * cam.scale; // 世界 -> 像素
        gl.uniform2f(gl.getUniformLocation(prog, 'uCenter'), cam.cx, cam.cy);
        gl.uniform1f(gl.getUniformLocation(prog, 'uScale'), scale / w);
        gl.uniform2f(gl.getUniformLocation(prog, 'uAspect'), 1, w / h);
        return scale;
    }

    draw(s: RenderState | null, view: ViewOptions): void {
        const gl = this.gl;
        this._resize();
        gl.clearColor(0.055, 0.06, 0.09, 1);
        gl.clear(gl.COLOR_BUFFER_BIT);
        if (!s) return;

        // ---- 热力图 (最底层) ----
        if (view.heatmap && s.counts) {
            const k = s.gridK;
            if (this._cellK !== k) {
                // 格子中心只需生成一次
                const centers = new Float32Array(k * k * 2);
                for (let cy = 0; cy < k; cy++)
                    for (let cx = 0; cx < k; cx++) {
                        centers[(cy * k + cx) * 2] = (cx + 0.5) / k;
                        centers[(cy * k + cx) * 2 + 1] = (cy + 0.5) / k;
                    }
                gl.bindBuffer(gl.ARRAY_BUFFER, this.bufCell);
                gl.bufferData(gl.ARRAY_BUFFER, centers, gl.STATIC_DRAW);
                this._cellK = k;
            }
            // 密度归一化: 以均匀分布 (n/k²) 的 2.5 倍为满刻度
            const dens = new Float32Array(k * k);
            const full = (s.n / (k * k)) * 2.5;
            for (let i = 0; i < dens.length; i++) dens[i] = s.counts[i] / full;
            gl.useProgram(this.progQuad);
            this._setCameraUniforms(this.progQuad);
            gl.uniform1f(gl.getUniformLocation(this.progQuad, 'uCellSize'), 1 / k);
            gl.bindVertexArray(this.vaoQuad);
            gl.bindBuffer(gl.ARRAY_BUFFER, this.bufDens);
            gl.bufferData(gl.ARRAY_BUFFER, dens, gl.DYNAMIC_DRAW);
            gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, k * k);
            gl.bindVertexArray(null);
        }

        // ---- 容器边框 ----
        gl.useProgram(this.progLine);
        this._setCameraUniforms(this.progLine);
        gl.uniform4f(gl.getUniformLocation(this.progLine, 'uColor'), 0.5, 0.55, 0.65, 0.9);
        gl.bindVertexArray(this.vaoLine);
        gl.bindBuffer(gl.ARRAY_BUFFER, this.bufLine);
        gl.bufferData(gl.ARRAY_BUFFER, this._borderVerts, gl.DYNAMIC_DRAW);
        gl.drawArrays(gl.LINE_STRIP, 0, 5);

        // ---- 速度矢量 (放大后) ----
        if (view.vectors && s.vel) {
            const n = s.n;
            const verts = new Float32Array(n * 4);
            const len = s.r * 3.5 / Math.max(view.meanSpeed, 1e-9);
            for (let i = 0; i < n; i++) {
                const x = s.pos[i * 2], y = s.pos[i * 2 + 1];
                verts[i * 4] = x;
                verts[i * 4 + 1] = y;
                verts[i * 4 + 2] = x + s.vel[i * 2] * len;
                verts[i * 4 + 3] = y + s.vel[i * 2 + 1] * len;
            }
            gl.uniform4f(gl.getUniformLocation(this.progLine, 'uColor'), 1, 1, 1, 0.55);
            gl.bufferData(gl.ARRAY_BUFFER, verts, gl.DYNAMIC_DRAW);
            gl.drawArrays(gl.LINES, 0, n * 2);
        }
        gl.bindVertexArray(null);

        // ---- 粒子 ----
        const n = s.n;
        if (!this._speedBuf || this._speedBuf.length !== n) this._speedBuf = new Float32Array(n);
        const sp = this._speedBuf;
        if (s.vel) {
            const norm = 1 / Math.max(view.meanSpeed * 2, 1e-9);
            for (let i = 0; i < n; i++) {
                const vx = s.vel[i * 2], vy = s.vel[i * 2 + 1];
                sp[i] = Math.sqrt(vx * vx + vy * vy) * norm;
            }
        } else {
            sp.fill(0.4); // 无速度数据时用统一色
        }
        gl.useProgram(this.progDisk);
        const pixScale = this._setCameraUniforms(this.progDisk);
        gl.uniform1f(gl.getUniformLocation(this.progDisk, 'uRadius'), s.r);
        gl.uniform1f(gl.getUniformLocation(this.progDisk, 'uPixPerUnit'), pixScale * s.r);
        gl.bindVertexArray(this.vaoDisk);
        gl.bindBuffer(gl.ARRAY_BUFFER, this.bufPos);
        gl.bufferData(gl.ARRAY_BUFFER, s.pos, gl.DYNAMIC_DRAW);
        gl.bindBuffer(gl.ARRAY_BUFFER, this.bufSpeed);
        gl.bufferData(gl.ARRAY_BUFFER, sp, gl.DYNAMIC_DRAW);
        gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, n);
        gl.bindVertexArray(null);
    }
}
