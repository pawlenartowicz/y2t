// The theme of the page: light, auto or dark. Loaded in <head> as a plain script, so the first paint already has it.
(() => {
  const KEY = 'y2t:theme';
  const MODES = ['light', 'auto', 'dark'];
  const system = matchMedia('(prefers-color-scheme: dark)');
  let chosen; // for a browser that blocks localStorage: the choice then lasts until the page closes

  function read() {
    let mode = null;
    try {
      mode = localStorage.getItem(KEY);
    } catch {}
    mode ??= chosen;
    return MODES.includes(mode) ? mode : 'auto';
  }

  function apply() {
    const mode = read();
    const theme = mode === 'auto' ? (system.matches ? 'dark' : 'light') : mode;
    document.documentElement.dataset.theme = theme;
    document.documentElement.style.colorScheme = theme;
    for (const button of document.querySelectorAll('[data-mode]')) {
      button.setAttribute('aria-pressed', button.dataset.mode === mode);
    }
  }

  apply();
  system.addEventListener('change', apply);
  addEventListener('storage', apply); // a choice made in another tab
  document.addEventListener('DOMContentLoaded', apply);
  document.addEventListener('click', (event) => {
    const button = event.target.closest('[data-mode]');
    if (!button) return;
    chosen = button.dataset.mode;
    try {
      localStorage.setItem(KEY, chosen);
    } catch {}
    apply();
  });
})();
