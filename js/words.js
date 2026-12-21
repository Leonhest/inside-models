// Qwen's way of cutting text into pieces (byte-level BPE), and back.
export async function createWords(url = 'assets/vlm/words.json') {
  const { vocab, merges } = await fetch(url).then((r) => r.json()), id = new Map(vocab.map((v, i) => [v, i])), rank = new Map(merges.map((m, i) => [m, i])), enc = new Map(), dec = new Map(); let n = 0;
  for (let b = 0; b < 256; b++) { const c = String.fromCharCode((b > 32 && b < 127) || (b > 160 && b < 173) || b > 173 ? b : 256 + n++); enc.set(b, c); dec.set(c, b); }
  const cut = /(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+/gu, bytes = new TextEncoder();
  const raw = (i) => Uint8Array.from(vocab[i] ?? '', (c) => dec.get(c));
  return {
    encode(text) { const out = []; for (const [w] of text.normalize('NFC').matchAll(cut)) { let p = [...bytes.encode(w)].map((b) => enc.get(b)); for (;;) { let best = Infinity, at = -1; for (let i = 0; i + 1 < p.length; i++) { const r = rank.get(`${p[i]} ${p[i + 1]}`); if (r < best) { best = r; at = i; } } if (at < 0) break; const a = p[at], b = p[at + 1], q = []; for (let i = 0; i < p.length; i++) if (p[i] === a && p[i + 1] === b) { q.push(a + b); i++; } else q.push(p[i]); p = q; } out.push(...p.map((s) => id.get(s))); } return out; },
    // pieces can hold half a letter: the decoder keeps the rest for the next piece
    stream() { const d = new TextDecoder(); return (i) => d.decode(raw(i), { stream: true }); },
    one: (i) => new TextDecoder().decode(raw(i)),
    // whole words in our own alphabet, as bits: what a patch may be called
    plain() { const b = new Uint32Array(Math.ceil(248320 / 32)), ok = /^Ġ[A-Za-zÃ][A-Za-zÃ¦¸¥Ĩĺħ]{2,}$/; vocab.forEach((v, i) => { if (ok.test(v)) b[i >> 5] |= 1 << (i & 31); }); return b; },
  };
}
