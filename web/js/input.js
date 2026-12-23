// Stick input -> Unitree remote axes (lx, ly, rx in [-1, 1]; ly > 0 = forward, lx > 0 = right,
// rx > 0 = turn right), from keyboard, a gamepad (standard mapping) or on-screen W A S D Q E
// buttons on touch screens, which press the same keys as the keyboard (same +-1 values).

export class Input {
  constructor(root, opts = {}) {
    this.showTurnKeys = opts.turnKeys !== false;
    this.keys = new Set();
    this.touchKeys = new Set();     // keys held on the on-screen buttons
    this.source = 'keyboard';
    addEventListener('keydown', (e) => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLSelectElement) return;
      this.keys.add(e.code);
    });
    addEventListener('keyup', (e) => this.keys.delete(e.code));
    addEventListener('blur', () => this.keys.clear());
    if (root) this.makeTouchKeys(root);
  }

  read() {
    const k = new Set([...this.keys, ...this.touchKeys]);
    let ly = (k.has('KeyW') || k.has('ArrowUp') ? 1 : 0) - (k.has('KeyS') || k.has('ArrowDown') ? 1 : 0);
    let lx = (k.has('KeyD') ? 1 : 0) - (k.has('KeyA') ? 1 : 0);
    let rx = (k.has('KeyE') || k.has('ArrowRight') ? 1 : 0) - (k.has('KeyQ') || k.has('ArrowLeft') ? 1 : 0);
    let src = (lx || ly || rx) ? 'keyboard' : null;

    for (const gp of (navigator.getGamepads ? navigator.getGamepads() : [])) {
      if (!gp || gp.axes.length < 4 || gp.mapping !== 'standard') continue;
      // Ignore a pad until a stick moves away from where it rested when first seen: some pads
      // report a resting axis at -1, which would otherwise read as a full stick command.
      this.gpRest ??= {};
      const rest = (this.gpRest[gp.index] ??= { axes: gp.axes.slice(0, 4), active: false });
      if (!rest.active) {
        if (gp.axes.slice(0, 4).some((v, i) => Math.abs(v - rest.axes[i]) > 0.3)) rest.active = true;
        else continue;
      }
      const dz = (v) => (Math.abs(v) < 0.08 ? 0 : v);
      const glx = dz(gp.axes[0]), gly = -dz(gp.axes[1]), grx = dz(gp.axes[2]);
      if (glx || gly || grx) { lx = glx; ly = gly; rx = grx; src = 'gamepad'; }
      break;
    }
    if (src) this.source = src;
    return { lx, ly, rx };
  }

  // On-screen keys for touch screens: W / A S D on the left, Q E on the right. Each button holds
  // its key while pressed, exactly like the keyboard key with the same letter.
  makeTouchKeys(root) {
    const group = (cls, rows) => {
      const g = document.createElement('div');
      g.className = `tkeys ${cls}`;
      for (const row of rows) {
        const r = document.createElement('div');
        r.className = 'tkey-row';
        for (const letter of row) {
          const b = document.createElement('button');
          b.type = 'button';
          b.className = 'tkey';
          b.textContent = letter;
          b.setAttribute('aria-label', `Hold ${letter}`);
          const code = `Key${letter}`;
          const down = (e) => { e.preventDefault(); b.setPointerCapture?.(e.pointerId); this.touchKeys.add(code); b.dataset.on = '1'; };
          const up = () => { this.touchKeys.delete(code); delete b.dataset.on; };
          b.addEventListener('pointerdown', down);
          b.addEventListener('pointerup', up);
          b.addEventListener('pointercancel', up);
          b.addEventListener('lostpointercapture', up);
          b.addEventListener('contextmenu', (e) => e.preventDefault());
          r.appendChild(b);
        }
        g.appendChild(r);
      }
      root.appendChild(g);
    };
    group('tkeys-left', [['W'], ['A', 'S', 'D']]);
    if (this.showTurnKeys !== false) group('tkeys-right', [['Q', 'E']]);
    addEventListener('blur', () => this.touchKeys.clear());
  }
}
