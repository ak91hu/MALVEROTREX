// Thins out one mesh for tools/import_vehicles.py: node tools/simplify.mjs in.bin out.bin target error [sloppy]
import { readFileSync, writeFileSync } from 'node:fs'; import { MeshoptSimplifier as S } from 'meshoptimizer';
await S.ready; const [, , src, dst, target, err, mode] = process.argv, b = readFileSync(src), nv = b.readUInt32LE(0), ni = b.readUInt32LE(4), A = b.buffer.slice(b.byteOffset, b.byteOffset + b.length);
const P = new Float32Array(A, 8, nv * 3), N = new Float32Array(A, 8 + nv * 12, nv * 4), I = new Uint32Array(A, 8 + nv * 28, ni), W = new Float32Array(A, 8 + nv * 28 + ni * 4, 1)[0], want = Math.min(+target * 3, ni);
let [r] = mode ? S.simplifySloppy(I, P, 3, null, want, 1) : S.simplifyWithAttributes(I, P, 3, N, 4, [W, W, W, W * .6], null, want, +err, ['ErrorAbsolute', 'Prune']);
writeFileSync(dst, Buffer.from(r.buffer, r.byteOffset, r.byteLength));
