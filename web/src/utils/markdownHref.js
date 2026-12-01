export function isSafeMarkdownHref(href) {
  const value = String(href).trim();
  return /^(https?:|mailto:|#|\/|\.\/|\.\.\/)/i.test(value) &&
    !/^(javascript|data|vbscript):/i.test(value);
}
