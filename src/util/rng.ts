// 可复现的种子随机数 (mulberry32) + 高斯分布 (Box-Muller)
export function mulberry32(seed: number): () => number {
    let a = seed >>> 0;
    return function () {
        a |= 0; a = (a + 0x6D2B79F5) | 0;
        let t = Math.imul(a ^ (a >>> 15), 1 | a);
        t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
}

export function makeGaussian(rand: () => number): () => number {
    let spare: number | null = null;
    return function () {
        if (spare !== null) { const v = spare; spare = null; return v; }
        let u: number, v: number, s: number;
        do {
            u = rand() * 2 - 1;
            v = rand() * 2 - 1;
            s = u * u + v * v;
        } while (s >= 1 || s === 0);
        const m = Math.sqrt(-2 * Math.log(s) / s);
        spare = v * m;
        return u * m;
    };
}
