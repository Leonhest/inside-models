// A picture from the site. Downloads sometimes freeze halfway, and the browser would wait for minutes: here one that gets nothing for 4 seconds is dropped and asked for again.
import { dated } from './dated.js?v=1';
const QUIET = 4000, TRIES = 5;
async function once(url) {
  const c = new AbortController(); let t; const alive = () => { clearTimeout(t); t = setTimeout(() => c.abort(), QUIET); }; alive();
  try { const r = await fetch(dated(url), { signal: c.signal }); if (!r.ok) throw Object.assign(new Error(`${url} ${r.status}`), { final: r.status < 500 }); const parts = [], from = r.body.getReader(); for (;;) { alive(); const { done, value } = await from.read(); if (done) break; parts.push(value); } return new Blob(parts, { type: r.headers.get('content-type') ?? 'image/jpeg' }); } finally { clearTimeout(t); }
}
export async function picture(url) {
  let blob; for (let n = 1; !blob; n++) try { blob = await once(url); } catch (e) { if (e.final || n === TRIES) throw e; await new Promise((ok) => setTimeout(ok, 300)); }
  const i = new Image(); i.src = URL.createObjectURL(blob); await i.decode(); return i;
}
