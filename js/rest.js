// The graphics card rests when nothing moves: pages draw only while something runs or just after the pointer, wheel or keys were used.
let until = 0, touched = performance.now();
export const wake = (ms = 4500) => { until = Math.max(until, performance.now() + ms); };
export const still = () => (performance.now() - touched) / 1000;      // seconds since the last touch
export const resting = (busy) => { if (busy) wake(1500); return document.hidden || performance.now() > until; };
for (const n of ['pointermove', 'pointerdown', 'pointerup', 'wheel', 'keydown', 'keyup', 'input', 'change', 'click', 'resize']) addEventListener(n, () => { touched = performance.now(); wake(); }, { capture: true, passive: true });
wake();
