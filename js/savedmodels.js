// The saved runs, each with the calls its page makes to the real engine (js/embed.js, js/engine.js, js/ijepa.js, js/video.js). See js/saved.js
import { KINDS as KINDS1 } from './engine.js?v=12';
import { KINDS2 } from './embed.js?v=9';
import { KINDS3, N as CLIP, CELLS, MOMENTS } from './video.js?v=7';
import { KINDS4, WIDE, N as ALL } from './ijepa.js?v=5';
import { savedNet, early, take, pour, rowsOf, halves } from './saved.js?v=17';
const json = (f) => fetch(f).then((r) => { if (!r.ok) throw new Error(f); return r.json(); });

export async function savedSearch(device) {
  const DIR = 'assets/emb/saved/', D = 2048, url = (name, kind) => `${DIR}${name}_${kind}.bin`, words = await json(DIR + 'words.json'), [eyes, photo, wordy] = [['eyes', 0], ['photo', D * 4 + 196 * (4 + D)], ['words', D * 4]].map(([k, tail]) => savedNet(device, k, KINDS2[k], { tail })), first = KINDS2.photo.PRE;
  for (const n of [eyes, photo, wordy]) n.get = (name) => n.load(url(name, n.kind));
  // what follows the levels: the point, then for the photo each patch's 2048 numbers
  photo.point = async () => new Float32Array(photo.tail, 0, D); photo.all = async () => { const o = new Float32Array(KINDS2.photo.T * D); o.set(rowsOf(photo.tail, D * 4, 196, D), first * D); return o; };
  wordy.point = async () => new Float32Array(wordy.tail, 0, D); wordy.put = photo.put = () => {};
  return { eyes, photo, words: wordy, early: (name, word, seen) => Promise.all([url(name, 'eyes'), url(name, 'photo'), ...(words.list.includes(word) ? [url('w' + words.list.indexOf(word), 'words')] : [])].map((u, i) => early(u, (v) => seen(i, v)))),
    text: { photo: [], from: words.from, ids: (w) => words.ids[words.list.indexOf(w)], name: (i) => words.names[i], rows: async (ids) => (ids.length ? wordy.get('w' + words.ids.indexOf(ids)) : null) } };
}

export async function savedSiglip(device) {
  const DIR = 'assets/sig/saved/', W = 768, url = (name, kind) => `${DIR}${name}_${kind}.bin`, words = await json(DIR + 'words.json'), eyes = savedNet(device, 'eyes', { ...KINDS1.eyes, HEADS: 12, M: 3072, BLOCKS: 12, W, mean: 1 }, { slot: 'assets/sig/slot.bin', links: 'assets/sig/links.bin', tail: (196 * 2 + 1) * W * 2 }), wordy = savedNet(device, 'words', { ...KINDS1.words, HEADS: 12, M: 3072, BLOCKS: 12, W }, { slot: 'assets/sig/words/slot.bin', links: 'assets/sig/words/links.bin', tail: W * 4 });
  for (const n of [eyes, wordy]) { n.floats = halves; n.get = (name) => n.load(url(name, n.kind)); } wordy.last = 63;
  // what follows the levels: each patch's numbers, each patch as if it were the whole photo, the whole photo
  eyes.rows = async () => halves(eyes.tail, 0, 196 * W); eyes.sum = async () => { const w = halves(eyes.tail, 196 * W * 2, 196 * W); return { where: Array.from({ length: 196 }, (_, j) => w.subarray(j * W, j * W + W)), pool: halves(eyes.tail, 196 * 2 * W * 2, W) }; };
  wordy.meaning = async () => new Float32Array(wordy.tail); wordy.words = () => {};
  return { eyes, words: wordy, early: (name, word, seen) => Promise.all([url(name, 'eyes'), url('w' + words.list.indexOf(word), 'words')].map((u, i) => early(u, (v) => seen(i, v)))), text: { ids: (w) => words.ids[words.list.indexOf(w)], name: (i) => words.names[i], rows: (ids) => wordy.get('w' + words.ids.indexOf(ids)) } };
}

// for graphics cards that cannot run it live
export function savedDino(device) {
  const W = 768, url = (name) => `assets/live/saved/${name}.bin`, E = savedNet(device, 'dino', { ...KINDS1.dino, HEADS: 12, M: 3072, BLOCKS: 12, W, mean: 1 }, { slot: 'assets/live/slot.bin', tail: 196 * W * 2 });
  E.get = (name) => E.load(url(name)); E.rows = () => halves(E.tail); E.early = (name, seen) => early(url(name), seen); return E;
}

export async function savedIJepa(device) {
  const url = (name, kind) => `assets/ijepa/saved/${name}_${kind}.bin`, [eyes, guess] = ['eyes', 'guess'].map((k) => savedNet(device, k, KINDS4[k], { tail: ALL * (4 + WIDE) + (k === 'guess' ? ALL * 4 : 0) })); for (const n of [eyes, guess]) { n.get = (name) => n.load(url(name, n.kind)); n.rows = () => rowsOf(n.tail, 0, ALL, WIDE); }
  // for every hidden patch, the four visible ones most like the guess
  guess.near = (hidden) => { const b = new Uint8Array(guess.tail, ALL * (4 + WIDE)), o = []; hidden.forEach((h, t) => { if (h) o[t] = [...b.subarray(t * 4, t * 4 + 4)]; }); return o; };
  return { eyes, guess, early: (name, seen) => early(url(name, 'eyes'), seen) };
}

export async function savedVideo(device) {
  const DIR = 'assets/vid/saved/', D = 1024, tails = { watch: CLIP * (4 + D), guess: CLIP * 4 * 2, decide: 192 * 4 + CLIP * 4 }, nets = ['watch', 'guess', 'decide'].map((k) => savedNet(device, k, KINDS3[k], { tail: tails[k] })), [watch, guess, decide] = nets; let name = '', want = 0; const kept = new Map();
  for (const n of nets) n.get = (k) => { if (n === watch) name = k; return n.load(`${DIR}${k}_${n.kind}.bin`); };
  return { watch, guess, decide, names: (await json('assets/vid/meta.json')).names, rows: () => rowsOf(watch.tail, 0, CLIP, D), early: (k, seen) => early(`${DIR}${k}_watch.bin`, seen),
    forget() { want++; for (const n of nets) n.forget(); }, async like() { return Uint32Array.from(new Uint16Array(guess.tail)); }, async action() { return { p: new Float32Array(decide.tail, 0, 174), m: new Float32Array(decide.tail, 192 * 4, CLIP) }; },
    // the looks of the patches of moment m, fetched when one of them is pointed at. True when they are in place
    async looks(m, on) { const id = ++want, k = `${name}_m${m}`, old = () => id !== want || !k.startsWith(name + '_'); if (!kept.has(k)) { const p = take(`${DIR}${k}.bin`); kept.set(k, p); p.catch(() => kept.delete(k)); if (kept.size > 16) kept.delete(kept.keys().next().value); } const blob = await kept.get(k); if (old()) return false; const list = nets.filter((n) => on.includes(n.kind)); for (const n of nets) n.forget(); if (!await pour(device, blob, list.flatMap((n) => n.places()), old)) return false; for (const n of list) n.mark(m); return true; } };
}
