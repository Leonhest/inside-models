// Hands out the model files. They lie packed in a few big files in the bucket; index.json says where each one is: [pack, offset, length, hash].
import index from './index.json';
const OPEN = { 'Access-Control-Allow-Origin': '*', 'Access-Control-Expose-Headers': 'Content-Length, Content-Range, ETag' };
export default {
  async fetch(q, env) {
    if (q.method === 'OPTIONS') return new Response(null, { headers: { ...OPEN, 'Access-Control-Allow-Methods': 'GET, HEAD', 'Access-Control-Allow-Headers': 'Range', 'Access-Control-Max-Age': '86400' } });
    if (q.method !== 'GET' && q.method !== 'HEAD') return new Response('GET only', { status: 405, headers: OPEN });
    const path = decodeURIComponent(new URL(q.url).pathname.slice(1)), at = Object.hasOwn(index, path) ? index[path] : null; if (!at) return new Response('Not found', { status: 404, headers: OPEN });
    const [pack, offset, length, hash] = at, headers = { ...OPEN, ETag: `"${hash}"`, 'Cache-Control': 'public, max-age=604800', 'Content-Type': 'application/octet-stream' };
    if (q.headers.get('If-None-Match')?.includes(hash)) return new Response(null, { status: 304, headers });
    // a piece of the file: Range: bytes=a-b
    const span = /^bytes=(\d+)-(\d+)$/.exec(q.headers.get('Range') ?? '');
    if (span && q.method === 'GET') { const a = +span[1], b = Math.min(+span[2], length - 1); if (a > b) return new Response(null, { status: 416, headers: { ...OPEN, 'Content-Range': `bytes */${length}` } });
      const part = await env.FILES.get(pack, { range: { offset: offset + a, length: b - a + 1 } }); if (!part) return new Response('Try again later', { status: 502, headers: OPEN });
      return new Response(await part.arrayBuffer(), { status: 206, headers: { ...headers, 'Content-Range': `bytes ${a}-${b}/${length}`, 'Content-Length': String(b - a + 1) } }); }
    headers['Content-Length'] = String(length); if (q.method === 'HEAD') return new Response(null, { headers });
    const file = await env.FILES.get(pack, { range: { offset, length } }); if (!file) return new Response('Try again later', { status: 502, headers: OPEN });
    const { readable, writable } = new FixedLengthStream(length); file.body.pipeTo(writable).catch(() => {}); return new Response(readable, { headers });
  },
};
