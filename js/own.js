// A model of your own, on your own computer only: internal/model.js, which git ignores. serve.py answers null when it is not there.
export const own = location.hostname === 'localhost' ? (await import('../internal/model.js')).default : null;
