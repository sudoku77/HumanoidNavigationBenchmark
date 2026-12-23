// Skippable tutorial shown once the page has loaded: one tip per step, each with a short clip
// recorded from this demo (assets/tutorial/). The Tips button in the top bar opens it again.

const STEPS = [
  {
    title: 'Vaulting walls',
    text: 'Face the wall squarely and keep walking forward as you reach it: the robot needs some speed to vault. Do not stop or turn right in front of the wall.',
    video: 'assets/tutorial/vault.mp4',
  },
  {
    title: 'Climbing ladders',
    text: 'Line the robot up facing the ladder before the first rung, then hold forward. On the ladder it cannot go backwards or turn.',
    video: 'assets/tutorial/ladder.mp4',
  },
  {
    title: 'Stepping stones',
    text: 'Keep walking straight forward across the stones: do not turn, stop or go backwards until the robot is on the far side.',
    video: 'assets/tutorial/stones.mp4',
  },
  {
    title: 'Jumping down from boxes',
    text: 'Walk off a box straight over a flat edge, not over a sharp corner.',
    image: 'assets/tutorial/corner.jpg',
  },
];

export class Tutorial {
  // onOpen / onClose: called when the tutorial opens or closes (the page pauses the sim meanwhile)
  constructor({ onOpen, onClose } = {}) {
    const $ = (id) => document.getElementById(id);
    this.el = $('tutorial');
    this.ui = {
      video: $('tut-video'), image: $('tut-image'), step: $('tut-step'), title: $('tut-title'),
      text: $('tut-text'), prev: $('tut-prev'), next: $('tut-next'), skip: $('tut-skip'),
      dots: $('tut-dots'),
    };
    this.onOpen = onOpen; this.onClose = onClose;
    this.i = 0;
    this.dots = STEPS.map((s, i) => {
      const b = document.createElement('button');
      b.type = 'button'; b.className = 'tut-dot'; b.setAttribute('aria-label', `Tip ${i + 1}: ${s.title}`);
      b.addEventListener('click', () => this.show(i));
      this.ui.dots.appendChild(b);
      return b;
    });
    this.ui.prev.addEventListener('click', () => this.show(this.i - 1));
    this.ui.next.addEventListener('click', () => (this.i < STEPS.length - 1 ? this.show(this.i + 1) : this.close()));
    this.ui.skip.addEventListener('click', () => this.close());
    this.el.addEventListener('click', (e) => { if (e.target === this.el) this.close(); });
    addEventListener('keydown', (e) => {
      if (!this.isOpen) return;
      if (e.code === 'Escape') { e.preventDefault(); this.close(); }
      else if (e.code === 'ArrowRight') { e.preventDefault(); if (this.i < STEPS.length - 1) this.show(this.i + 1); }
      else if (e.code === 'ArrowLeft') { e.preventDefault(); if (this.i > 0) this.show(this.i - 1); }
    });
  }

  get isOpen() { return !this.el.hidden; }

  open(i = 0) {
    this.el.hidden = false;
    this.show(i);
    this.ui.next.focus();
    this.onOpen?.();
  }

  close() {
    if (!this.isOpen) return;
    this.ui.video.pause();
    this.ui.video.removeAttribute('src'); this.ui.video.load();
    this.el.hidden = true;
    this.onClose?.();
  }

  show(i) {
    this.i = Math.max(0, Math.min(STEPS.length - 1, i));
    const s = STEPS[this.i], ui = this.ui;
    ui.step.textContent = `Tip ${this.i + 1} of ${STEPS.length}`;
    ui.title.textContent = s.title;
    ui.text.textContent = s.text;
    ui.video.hidden = !s.video; ui.image.hidden = !s.image;
    if (s.video) {
      ui.video.src = s.video;
      ui.video.play().catch(() => { /* autoplay blocked: the controls stay usable */ });
    } else {
      ui.video.pause();
      ui.image.src = s.image; ui.image.alt = s.title;
    }
    ui.prev.disabled = this.i === 0;
    ui.next.textContent = this.i === STEPS.length - 1 ? 'Start' : 'Next';
    this.dots.forEach((d, k) => d.setAttribute('aria-current', String(k === this.i)));
  }
}
