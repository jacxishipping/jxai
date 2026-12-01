export type Confidence = 'Very High' | 'High' | 'Moderate' | 'Low' | 'Ambiguous';

export function calculateEntropyAndConfidence(
  options: { probability: number }[]
): { entropy: number; confidence: Confidence };
