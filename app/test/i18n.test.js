import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { pickLanguage, t } from '../i18n.js';
import texts from '../translations.js';

const read = (name) => readFileSync(new URL(`../${name}`, import.meta.url), 'utf8');
const find = (name, pattern) => [...read(name).matchAll(pattern)].map((match) => match[1]);
const { en, ...others } = texts;

test('every language has every text of the page', () => {
  const used = [
    ...find('index.html', / data-t>([^<]+)</g),
    ...find('index.html', / data-t-label="([^"]+)"/g),
    ...['app.js', 'text.js'].flatMap((name) => find(name, /\b(?:t|startPart)\('([^']+)'/g)),
    ...find('app.js', /(?:setText|setLabel|endPart)\(.*'([^']+)'\);/g),
    ...Object.values(others).flatMap(Object.keys),
  ];
  assert.ok(used.length > 100);
  for (const [language, own] of Object.entries(others)) {
    assert.deepEqual([...new Set(used)].filter((text) => !own[text]), [], language);
  }
});
test('translations keep the words in braces', () => {
  const words = (text) => (text.match(/\{\w+\}/g) ?? []).sort();
  for (const own of Object.values(others)) {
    for (const [text, translated] of Object.entries(own)) assert.deepEqual(words(translated), words(text), translated);
  }
});
test('the page offers every language it has', () => {
  assert.deepEqual(find('index.html', /<option value="(\w+)" lang="\1"/g).sort(), Object.keys(texts).sort());
});

test('t fills in values and leaves unknown texts alone', () => {
  assert.equal(t('{loaded} of {total} MB', { loaded: 1, total: 20 }), '1 of 20 MB');
  assert.equal(t('Stop the run'), 'Stop');
  assert.equal(t('NotAllowedError'), 'NotAllowedError');
});
test('pickLanguage prefers the choice, then the order of the browser, then the country', () => {
  assert.equal(pickLanguage('de', ['pl']), 'de');
  assert.equal(pickLanguage(null, ['uk-UA', 'pl-PL', 'en']), 'pl');
  assert.equal(pickLanguage(null, ['en-US'], 'PL'), 'en');
  assert.equal(pickLanguage(null, ['uk'], 'AT'), 'de');
  assert.equal(pickLanguage('xx', ['uk'], 'CH'), undefined);
  assert.equal(pickLanguage('toString', []), undefined);
});
