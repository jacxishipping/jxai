export function calculateEntropyAndConfidence(options) {
  if (options.length <= 1) return { entropy: 0, confidence: 'Very High' };

  let entropy = 0;
  for (const option of options) {
    if (option.probability > 1e-9) {
      entropy -= option.probability * Math.log2(option.probability);
    }
  }

  const maxEntropy = Math.log2(options.length);
  const normalizedEntropy = maxEntropy > 0 ? entropy / maxEntropy : 0;

  let confidence = 'Moderate';
  if (normalizedEntropy < 0.2) confidence = 'Very High';
  else if (normalizedEntropy < 0.45) confidence = 'High';
  else if (normalizedEntropy < 0.7) confidence = 'Moderate';
  else if (normalizedEntropy < 0.9) confidence = 'Low';
  else confidence = 'Ambiguous';

  return { entropy, confidence };
}
