// The words half of SigLIP 2: cuts text into pieces the way Gemma does, and fetches the numbers for just those pieces.
export async function createText(base = 'assets/sig/words/') {
  const list = await fetch(base + 'vocab.json').then((r) => r.json()), id = new Map(list.map((w, i) => [w, i])), parts = new Map(), utf = new TextEncoder();
  const cut = (text) => { let p = [...text.replaceAll(' ', '▁')]; for (;;) { let best = Infinity, at = -1; for (let i = 0; i + 1 < p.length; i++) { const r = id.get(p[i] + p[i + 1]); if (r < best) { best = r; at = i; } } if (at < 0) break; p.splice(at, 2, p[at] + p[at + 1]); } return p.flatMap((w) => id.has(w) ? [id.get(w)] : [...utf.encode(w)].map((b) => id.get(`<0x${b.toString(16).toUpperCase().padStart(2, '0')}>`))); };
  return {
    name: (i) => (i === 0 ? '' : i === 1 ? 'end' : list[i].replaceAll('▁', ' ').trim() || '·'),
    // 64 numbers: the pieces, an end sign, then empty places
    ids(text) { const a = cut(text.toLowerCase()).slice(0, 63); a.push(1); while (a.length < 64) a.push(0); return a; },
    async rows(ids, floats) { const need = [...new Set(ids.map((i) => i >> 10))]; await Promise.all(need.map(async (k) => { if (!parts.has(k)) parts.set(k, fetch(`${base}tok/${String(k).padStart(3, '0')}.bin`).then((r) => { if (!r.ok) throw new Error('words'); return r.arrayBuffer(); })); parts.set(k, await parts.get(k)); })); const out = new Float32Array(64 * 768); ids.forEach((i, t) => out.set(floats(parts.get(i >> 10).slice((i & 1023) * 1536, ((i & 1023) + 1) * 1536)), t * 768)); return out; },
  };
}
