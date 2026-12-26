import texts from './translations.js';

const KEY = 'y2t:language';
// Where most people read one of the languages. Countries with several of them, such as Switzerland, are left out.
const COUNTRIES = {
  pl: 'PL',
  de: 'DE AT LI',
  fr: 'FR MC SN CI ML BF NE TG BJ GN GA CG CD',
  es: 'ES MX AR CO CL PE VE EC GT CU BO DO HN PY SV NI CR PA UY PR GQ',
  it: 'IT SM VA',
  pt: 'PT BR AO MZ CV GW ST',
  nl: 'NL SR',
  el: 'GR CY',
  ko: 'KR KP',
  vi: 'VN',
  ar: 'SA EG AE QA KW BH OM YE JO IQ SY LB PS LY TN DZ MA SD MR',
};
let language = 'en';
let country; // looked up only when the browser's list has none of the languages
let chosen; // for a browser that blocks localStorage: the choice then lasts until the page closes

/** A text of the page in its language. A text without a translation, such as an error of the browser, stays as it is. */
export function t(text, values = {}) {
  return (texts[language][text] ?? texts.en[text] ?? text).replace(/\{(\w+)\}/g, (word, name) => values[name] ?? word);
}

/**
 * The language that the user chose, or else the first one in the browser's list that the page has, or else the one of
 * the country. Undefined if there is none.
 */
export function pickLanguage(saved, preferred, country) {
  const local = Object.keys(COUNTRIES).find((code) => COUNTRIES[code].split(' ').includes(country));
  return [saved, ...preferred.map((tag) => tag.split('-')[0]), local].find((code) => Object.hasOwn(texts, code));
}

/** The country of the visitor's IP address, from an address that Cloudflare adds to every site it serves. */
async function findCountry() {
  const response = await fetch('/cdn-cgi/trace');
  return /^loc=(\w+)$/m.exec(await response.text())?.[1];
}

/** Marks an element, so that its text or its label follows the language of the page. */
export function setText(element, text) {
  element.dataset.t = text;
  element.textContent = t(text);
}
export function setLabel(element, text) {
  element.dataset.tLabel = text;
  element.setAttribute('aria-label', t(text));
  if (element.title) element.title = t(text);
}

/** Puts the page in its language. Returns whether there was a reason for it, or it is only the fallback. */
function apply() {
  let saved = null;
  try {
    saved = localStorage.getItem(KEY);
  } catch {}
  const picked = pickLanguage(saved ?? chosen, navigator.languages, country);
  language = picked ?? 'en';
  document.documentElement.lang = language;
  document.getElementById('machine-translated').hidden = ['en', 'pl'].includes(language);
  document.getElementById('site-language').value = language;
  // In the page's HTML the mark for a text is empty: the text itself is the key.
  for (const element of document.querySelectorAll('[data-t]')) setText(element, element.dataset.t || element.textContent);
  for (const element of document.querySelectorAll('[data-t-label]')) setLabel(element, element.dataset.tLabel);
  const names = new Intl.DisplayNames(language, { type: 'language' });
  for (const option of document.querySelectorAll('#language option[value]:not([value=""])')) {
    const name = names.of(option.value);
    option.textContent = name[0].toLocaleUpperCase(language) + name.slice(1);
  }
  document.dispatchEvent(new Event('translated'));
  return Boolean(picked);
}

// The tests import this file without a page.
if (globalThis.document) {
  if (!apply()) {
    findCountry().then((found) => {
      country = found;
      apply();
    }, console.warn);
  }
  addEventListener('storage', apply); // a choice made in another tab
  document.getElementById('site-language').onchange = ({ target }) => {
    chosen = target.value;
    try {
      localStorage.setItem(KEY, chosen);
    } catch {}
    apply();
  };
}
