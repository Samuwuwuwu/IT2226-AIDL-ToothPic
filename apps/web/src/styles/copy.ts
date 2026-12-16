// Normalize display punctuation while keeping letters and the saved source text intact.
export function keyboardPunctuation(text: string) {
  return text.replace(/[\u00a0\u202f]/g, ' ')
    .replace(/[\u00b7\u2010-\u2014\u2022\u2212\u25cf]/g, '-')
    .replace(/[\u2018\u2019]/g, "'")
    .replace(/[\u201c\u201d]/g, '"')
    .replaceAll('\u2026', '...');
}
