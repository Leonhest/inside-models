// Records Qwen for its saved run, through the real page (see saved_make.html and js/savedqwen.js)
const EYE = 12, TEXT = 24, SEE = 196, EYEN = 3072, NEURONS = 3584, six = (a) => Uint8Array.from(a, (v) => v & 252);
export async function record({ I, shots, timed, keep, put, until, wait, say, halves }) {
  const net = I.net, heard = new Set(), read = async (b, n) => new Uint8Array(await net.read([[b, 0, n]]));
  for (const { name, k, i } of shots) await timed(name, async () => { const was = I.state().answer; await I.use(k, i); await until(() => I.state().answer !== was && I.state().ready, 180000); /* a new photo starts a new answer; until then the old one still stands */ const { answer, prompt, fire, colorsSize } = I.state(), n0 = prompt.length - 1 - prompt.indexOf(248056);
    const see = halves(new Float32Array((await read(net.see, SEE * 1024 * 4)).buffer)), colors = new Uint8Array(EYE * 784 * 16) /* no longer used */, said = []; for (const [k, a] of answer.entries()) said.push({ piece: a.piece, top: a.top, lean: (await net.call(Array.from({ length: TEXT }, (_, l) => [l + 1, n0 + k]), true)).map((w) => I.words.one(w)) });
    const calls = []; for (let p = 0; p < SEE; p++) calls.push((await net.call(I.STEPS.map((l) => [l, p]))).map((w) => I.words.one(w).trim()));
    const all_ = said.map((w) => w.piece).join(''); if (heard.has(all_)) throw new Error('the same answer twice: ' + name); heard.add(all_);
    const looks = I.state().looks, top = new Float32Array(144), q8 = new Uint8Array(144 * 784); for (let h = 0; h < 144; h++) { let m = 1e-9; for (let j = 0; j < 784; j++) m = Math.max(m, looks[h * 784 + j]); top[h] = m; for (let j = 0; j < 784; j++) q8[h * 784 + j] = Math.round(looks[h * 784 + j] / m * 255); }
    let n = await keep(name + '_eyes', [q8, top]); n += await keep(name + '_run', [six(fire), colors, see, ...answer.flatMap((a) => [six(a.data), six(a.heads), a.sheets])]);
    // every patch, asked the way the page asks
    const list = [], most = []; for (let p = 0; p < SEE; p++) { const q = { t: 'patch', p }; I.investigate(q, () => false); const d = await until(() => I.about(q).word && I.about(q)), top = new Float32Array(144), l = new Uint8Array(144 * 784); for (let h = 0; h < 144; h++) { let m = 1e-9; for (let j = 0; j < 784; j++) m = Math.max(m, d.looks[h * 784 + j]); top[h] = m; for (let j = 0; j < 784; j++) l[h * 784 + j] = Math.round(d.looks[h * 784 + j] / m * 63); }
      const u = d.word.u, looks = []; let o = TEXT * NEURONS; for (let t = 0; t < TEXT; t++) if (t % 4 === 3) { looks.push(six(u.subarray(o, o + SEE))); o += SEE; } else o += 4096; list.push(six(d.fire8), six(u.subarray(0, TEXT * NEURONS)), ...looks, six(d.word.heads), l); most.push(top); }
    n += await keep(name + '_patches', [...list, ...most]);
    // every neuron: how hard each patch makes it fire, 16 steps of its own most
    const parts = [], pack = (n, w, at) => { const o = new Uint8Array(n * w / 2); for (let i = 0; i < n; i++) { let m = 1e-9; const v = at(i); for (let j = 0; j < w; j++) m = Math.max(m, v[j]); for (let j = 0; j < w; j++) o[(i * w + j) >> 1] |= Math.round(Math.max(0, v[j]) / m * 15) << (j % 2 * 4); } return o; };
    for (let l = 0; l < EYE; l++) { await net.eye(l, true); const a = new Float32Array((await read(net.big, 784 * EYEN * 4)).buffer), v = new Float32Array(784); parts.push(pack(EYEN, 784, (i) => { for (let t = 0; t < 784; t++) v[t] = a[t * EYEN + i]; return I.unfold(v); })); }
    const all = []; for (let p = 0; p < SEE; p++) all.push(await net.piece(p)); const v = new Float32Array(SEE); parts.push(pack(TEXT * NEURONS, SEE, (i) => { for (let p = 0; p < SEE; p++) v[p] = Math.abs(all[p][i]); return v; })); n += await keep(name + '_neurons', parts);
    I.why(); await until(() => I.state().heat, 180000); const r = (x) => Math.round(x * 1e4) / 1e4, heat = I.state().heat.map((h) => ({ part: h.part.map(r), sure: r(h.sure), left: r(h.left), matters: h.matters }));
    await put(name + '.json', JSON.stringify({ said: said.map((w) => ({ ...w, top: w.top.map(([a, b]) => [a, r(b)]) })), calls, heat })); say('  ' + answer.map((a) => a.piece).join('')); return n; });
}
