// Hands out the model files. They lie packed in a few big files in the bucket; index.json says where each one is: [pack, offset, length, hash].
import index from './index.json';
const OPEN = { 'Access-Control-Allow-Origin': '*', 'Access-Control-Expose-Headers': 'Content-Length, ETag' };
export default {
  async fetch(q, env) {
    if (q.method === 'OPTIONS') return new Response(null, { headers: { ...OPEN, 'Access-Control-Allow-Methods': 'GET, HEAD', 'Access-Control-Max-Age': '86400' } });
    if (q.method !== 'GET' && q.method !== 'HEAD') return new Response('GET only', { status: 405, headers: OPEN });
    const path = decodeURIComponent(new URL(q.url).pathname.slice(1)), at = Object.hasOwn(index, path) ? index[path] : null; if (!at) return new Response('Not found', { status: 404, headers: OPEN });
    const [pack, offset, length, hash] = at, headers = { ...OPEN, ETag: `"${hash}"`, 'Cache-Control': 'public, max-age=604800', 'Content-Type': 'application/octet-stream' };
    if (q.headers.get('If-None-Match')?.includes(hash)) return new Response(null, { status: 304, headers });
    headers['Content-Length'] = String(length); if (q.method === 'HEAD') return new Response(null, { headers });
    const file = await env.FILES.get(pack, { range: { offset, length } }); if (!file) return new Response('Try again later', { status: 502, headers: OPEN });
    const { readable, writable } = new FixedLengthStream(length); file.body.pipeTo(writable).catch(() => {}); return new Response(readable, { headers });
  },
};
