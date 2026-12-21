// What the network pages share for turning parts off: one section above the blocks, for the block that is shown or for every block.
import { $, button, press } from './stage.js?v=18';
// parts: [name, isOff(), flip()]. shown: the numbers of the blocks shown, none for all of them. any: is something off. reset: everything on again
export function section(parts, { shown, any, reset }) {
  const box = document.createElement('div'); box.className = 'net'; box.id = 'off'; box.innerHTML = '<span class="lab"></span><div class="chips"></div>'; $('#only').before(box); const lab = box.querySelector('.lab'), row = box.querySelector('.chips');
  const els = parts.map(([name, off, flip]) => [button(name, row, () => flip()), off]), back = button('Turn everything on', row, () => reset());
  return { box, row, back, show() { const q = [...shown()].sort((a, b) => a - b).map((l) => l + 1); lab.textContent = `Turn off in ${!q.length ? 'every block' : q.length === 1 ? `block ${q[0]}` : `blocks ${q.slice(0, -1).join(', ')} and ${q.at(-1)}`}`; for (const [b, off] of els) press(b, off()); back.hidden = !any(); } };
}
// the cross in the corner of a panel
export function cross(panel, click) { const b = button('×', panel, click); b.className = 'cross'; b.setAttribute('aria-label', 'Close'); b.title = 'Close (Esc)'; return b; }
