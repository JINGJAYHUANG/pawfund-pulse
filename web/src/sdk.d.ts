declare module '@sdk/pawfundInference.js' {
  export function extractPortableFeatureVector(pet: object): number[];
  export function predictSlowAdoptionProb(
    triageBundle: object,
    featureVec: number[],
  ): number;
  export function predictAdoptionSpeedProbs(
    triageBundle: object,
    featureVec: number[],
  ): number[];
  export function evaluatePhotoCoach(
    coachBundle: object,
    attrMap: object,
  ): {
    predictedPawpularity: number;
    projectedAfterFixes: number;
    potentialUplift: number;
    actionableFixes: Array<{
      attribute: string;
      fixTitle: string;
      expectedUplift: number;
      ci95: [number, number];
      tip: string;
    }>;
  };
}
