// How a dot looks on every page that draws a network (js/network.js, js/sees.js): its size, glow and colour from its level, and how the pointer finds one.
// A level runs from 0 to 1.6: 0 is quiet, about 1 is well above usual. Every dot faces the camera, so a wall shows from any side.
export const DOT = `struct Dot { at: vec4<f32>, q: vec2<f32>, c: vec3<f32>, s: vec2<f32>, dim: f32 };
// at: the dot's middle on screen (clip space). corner: which corner of its square this is. hue: 0 attention (blue), 1 neuron (gold), 2 memory (green)
// thin: its size, for walls whose dots sit closer or further apart. k: how much it shows (0 to 1). grow: larger, for the one pointed at. scale, px: from the camera and the canvas
fn dotAt(mid: vec4<f32>, corner: vec2<f32>, l: f32, hue: u32, thin: f32, k0: f32, grow: f32, scale: vec2<f32>, px: vec2<f32>) -> Dot { var d: Dot; let k = k0 * smoothstep(.2, 1.2, mid.w);
  if (k < .02) { d.at = vec4(2., 2., 2., 1.); return d; } let e = pow(l, 1.25); let r = (.011 + .017 * min(e, 1.2)) * thin; let halo = 1. + 2.4 * smoothstep(.45, 1.1, l);
  let least = .55 * px * mid.w; let half_ = max(r * scale, least); d.at = mid + vec4(corner * half_ * halo * grow, 0., 0.); d.q = corner * halo; let shrink = min(1., r * scale.y / least.y); d.s = vec2(halo, half_.y * grow / d.at.w / px.y); d.dim = (.35 + .65 * shrink) * k;
  var cold = vec3(.10, .22, .52); var warm = vec3(.30, .62, 1.); var hot = vec3(.80, .93, 1.);
  if (hue == 1u) { cold = vec3(.42, .19, .05); warm = vec3(1., .56, .13); hot = vec3(1., .90, .66); } if (hue == 2u) { cold = vec3(.04, .30, .22); warm = vec3(.16, .86, .66); hot = vec3(.72, 1., .90); }
  d.c = mix(mix(cold * .62, warm, clamp(e * 1.15, 0., 1.)), hot, smoothstep(.7, 1.4, l)) * d.dim; return d; }
// the dot's pixels: a sharp round core, and a soft glow around the bright ones
fn dotColour(q: vec2<f32>, c: vec3<f32>, s: vec2<f32>) -> vec4<f32> { let d = length(q); let edge = 1. / max(s.y, 1.); let core = 1. - smoothstep(1. - edge, 1. + edge * .5, d);
  let glow = select(0., .22 * pow(max(0., 1. - d / s.x), 2.), s.x > 1.01); return vec4(c * (core + glow), 1.); }
// how strongly a dot draws the pointer: brighter and closer wins, nothing beyond 18 pixels
fn dotPull(c: vec4<f32>, l: f32, mouse: vec2<f32>, px: vec2<f32>) -> f32 { if (c.w < .05) { return 0.; } let d = length((c.xy / c.w - mouse) / px); if (d >= 18.) { return 0.; } return (.12 + clamp(l, 0., 1.3)) * (1. - d / 18.); }
`;
