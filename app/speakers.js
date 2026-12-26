/** Who talks in each class of the segmentation model. Class 0 is silence. */
const TALKING = [[], [1], [2], [3], [1, 2], [1, 3], [2, 3]];
const PAUSE = 0.5; // seconds of silence that end a turn
const LONG_TURN = 4; // seconds of clean audio that make a fingerprint reliable enough for grouping

/**
 * Turns in one window of the segmentation model. A turn lasts until a pause or until somebody else speaks alone.
 * The pause matters because the model sometimes gives two people the same number when there is silence between them.
 * `clean` lists the parts where nobody else talks.
 */
export function findTurns(segments) {
  const turns = [];
  const open = new Map(); // speaker number in this window -> their current turn
  for (const { id, start, end } of segments) {
    const talking = TALKING[id];
    if (!talking.length) {
      if (end - start >= PAUSE) open.clear();
      continue;
    }
    for (const speaker of open.keys()) {
      if (!talking.includes(speaker)) open.delete(speaker);
    }
    for (const speaker of talking) {
      if (!open.has(speaker)) {
        const turn = { start, end, clean: [] };
        open.set(speaker, turn);
        turns.push(turn);
      }
      const turn = open.get(speaker);
      turn.end = end;
      if (talking.length === 1) turn.clean.push([start, end]);
    }
  }
  return turns;
}

export const cleanSeconds = (turn) => turn.clean.reduce((sum, [start, end]) => sum + end - start, 0);

const dot = (a, b) => a.reduce((sum, x, i) => sum + x * b[i], 0);

function normalize(vector) {
  const length = Math.sqrt(dot(vector, vector)) || 1;
  return vector.map((x) => x / length);
}

/** Changes any labels to 1, 2, 3... in the order they first appear. */
function numberInOrder(labels) {
  const seen = [...new Set(labels)];
  return labels.map((label) => seen.indexOf(label) + 1);
}

/** Groups fingerprints into `count` speakers. Joins the two closest groups until `count` are left (Ward's method). */
export function groupSpeakers(fingerprints, count) {
  const vectors = fingerprints.map(normalize);
  const labels = vectors.map((_, i) => i);
  const sizes = vectors.map(() => 1);
  const distances = vectors.map((a) => vectors.map((b) => 1 - dot(a, b)));
  const groups = new Set(labels);

  while (groups.size > count) {
    let best = [];
    let closest = Infinity;
    for (const a of groups) {
      for (const b of groups) {
        if (a < b && distances[a][b] < closest) {
          closest = distances[a][b];
          best = [a, b];
        }
      }
    }
    const [a, b] = best;
    groups.delete(b);
    for (const c of groups) {
      if (c === a) continue;
      const joined =
        ((sizes[a] + sizes[c]) * distances[a][c] + (sizes[b] + sizes[c]) * distances[b][c] - sizes[c] * closest) /
        (sizes[a] + sizes[b] + sizes[c]);
      distances[a][c] = distances[c][a] = joined;
    }
    sizes[a] += sizes[b];
    labels.forEach((label, i) => {
      if (label === b) labels[i] = a;
    });
  }
  return numberInOrder(labels);
}

const gap = (a, b) => Math.max(a.start - b.end, b.start - a.end, 0);

function nearest(turns, span) {
  return turns.reduce((best, turn) => (best && gap(best, span) <= gap(turn, span) ? best : turn), undefined);
}

/** A speaker number for each turn. A turn without clean audio has no fingerprint. */
export function assignSpeakers(turns, count) {
  const heard = turns.filter((turn) => turn.fingerprint);
  let grouped = heard.filter((turn) => cleanSeconds(turn) >= LONG_TURN);
  if (grouped.length < count) {
    const longest = heard.toSorted((a, b) => cleanSeconds(b) - cleanSeconds(a)).slice(0, count);
    grouped = heard.filter((turn) => longest.includes(turn));
  }

  const numbers = groupSpeakers(grouped.map((turn) => turn.fingerprint), count);
  const labels = new Map(grouped.map((turn, i) => [turn, numbers[i]]));
  const centers = [];
  grouped.forEach((turn, i) => {
    const center = (centers[numbers[i] - 1] ??= new Float32Array(turn.fingerprint.length));
    normalize(turn.fingerprint).forEach((x, j) => (center[j] += x));
  });
  const directions = centers.map(normalize);

  for (const turn of heard) {
    if (labels.has(turn)) continue;
    const similar = directions.map((direction) => dot(direction, turn.fingerprint));
    labels.set(turn, similar.indexOf(Math.max(...similar)) + 1);
  }
  return numberInOrder(turns.map((turn) => labels.get(turn) ?? labels.get(nearest(heard, turn))));
}

/**
 * Gives each word the speaker who talks at its middle, or the nearest one. Speakers are numbered by their first word,
 * because the first turn can be a cough that is not in the text.
 */
export function labelWords(words, turns) {
  if (!turns.length) return words;
  const speakers = numberInOrder(
    words.map(({ start, end }) => {
      const middle = (start + end) / 2;
      return nearest(turns, { start: middle, end: middle }).speaker;
    }),
  );
  return words.map((word, i) => ({ ...word, speaker: speakers[i] }));
}
