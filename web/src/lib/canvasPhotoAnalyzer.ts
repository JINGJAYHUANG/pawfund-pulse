/**
 * 100% Client-Side Canvas Photo Quality & Composition Analyzer ($0.00 Inference).
 *
 * Computes real pixel-level sharpness (Laplacian variance), exposure luminance,
 * center-vs-border subject framing contrast, and top/bottom text-banner edge density
 * directly inside the user's browser without uploading images to any server.
 */

export interface PhotoAttrFlags {
  'Subject Focus': number;
  Eyes: number;
  Face: number;
  Near: number;
  Action: number;
  Accessory: number;
  Group: number;
  Collage: number;
  Human: number;
  Occlusion: number;
  Info: number;
  Blur: number;
}

export interface CanvasAnalysisMetrics {
  width: number;
  height: number;
  laplacianVariance: number;
  meanLuminance: number;
  centerContrastRatio: number;
  bannerEdgeDensity: number;
  elapsedMs: number;
  inferredFlags: PhotoAttrFlags;
}

export const DEFAULT_PHOTO_FLAGS: PhotoAttrFlags = {
  'Subject Focus': 0,
  Eyes: 1,
  Face: 1,
  Near: 1,
  Action: 0,
  Accessory: 0,
  Group: 0,
  Collage: 0,
  Human: 0,
  Occlusion: 0,
  Info: 0,
  Blur: 0,
};

/**
 * Analyzes an HTMLImageElement or HTMLCanvasElement on a downsampled 160x160 working canvas.
 */
export function analyzeImageInBrowser(
  source: HTMLImageElement | HTMLCanvasElement,
): CanvasAnalysisMetrics {
  const t0 = performance.now();
  const S = 160;
  const canvas = document.createElement('canvas');
  canvas.width = S;
  canvas.height = S;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  if (!ctx) {
    return {
      width: S,
      height: S,
      laplacianVariance: 120,
      meanLuminance: 128,
      centerContrastRatio: 1.2,
      bannerEdgeDensity: 0.05,
      elapsedMs: 0,
      inferredFlags: { ...DEFAULT_PHOTO_FLAGS },
    };
  }

  ctx.drawImage(source, 0, 0, S, S);
  const { data } = ctx.getImageData(0, 0, S, S);

  // Grayscale luminance array
  const gray = new Float32Array(S * S);
  let lumSum = 0;
  for (let i = 0, p = 0; i < S * S; i++, p += 4) {
    const l = 0.299 * data[p] + 0.587 * data[p + 1] + 0.114 * data[p + 2];
    gray[i] = l;
    lumSum += l;
  }
  const meanLuminance = lumSum / (S * S);

  // 4-neighbor Laplacian variance (sharpness / blur proxy) + region edge stats
  let lapSum = 0;
  let lapSqSum = 0;
  let lapCnt = 0;
  let centerEnergy = 0;
  let centerCnt = 0;
  let borderEnergy = 0;
  let borderCnt = 0;
  let bannerHighEdges = 0;
  let bannerCnt = 0;

  for (let y = 1; y < S - 1; y++) {
    for (let x = 1; x < S - 1; x++) {
      const idx = y * S + x;
      const lap =
        4 * gray[idx] -
        gray[idx - 1] -
        gray[idx + 1] -
        gray[idx - S] -
        gray[idx + S];
      lapSum += lap;
      lapSqSum += lap * lap;
      lapCnt++;

      const absLap = Math.abs(lap);
      const inCenter = x >= S * 0.25 && x <= S * 0.75 && y >= S * 0.25 && y <= S * 0.75;
      if (inCenter) {
        centerEnergy += absLap;
        centerCnt++;
      } else {
        borderEnergy += absLap;
        borderCnt++;
      }
      if (y < S * 0.16 || y > S * 0.84) {
        if (absLap > 38) bannerHighEdges++;
        bannerCnt++;
      }
    }
  }

  const lapMean = lapSum / Math.max(1, lapCnt);
  const laplacianVariance = Math.max(0, lapSqSum / Math.max(1, lapCnt) - lapMean * lapMean);
  const centerAvg = centerEnergy / Math.max(1, centerCnt);
  const borderAvg = borderEnergy / Math.max(1, borderCnt);
  const centerContrastRatio = centerAvg / Math.max(1.0, borderAvg);
  const bannerEdgeDensity = bannerHighEdges / Math.max(1, bannerCnt);

  const isBlurry = laplacianVariance < 95 ? 1 : 0;
  const isNearFocus = centerContrastRatio >= 1.15 ? 1 : 0;
  const hasBannerInfo = bannerEdgeDensity > 0.19 ? 1 : 0;
  const isDarkOccluded = meanLuminance < 72 || (borderAvg > centerAvg * 1.35) ? 1 : 0;

  const inferredFlags: PhotoAttrFlags = {
    'Subject Focus': !isBlurry && centerContrastRatio >= 1.35 ? 1 : 0,
    Eyes: isBlurry ? 0 : 1,
    Face: isNearFocus || !isBlurry ? 1 : 0,
    Near: isNearFocus,
    Action: 0,
    Accessory: 0,
    Group: 0,
    Collage: hasBannerInfo && borderAvg > 18 ? 1 : 0,
    Human: 0,
    Occlusion: isDarkOccluded,
    Info: hasBannerInfo,
    Blur: isBlurry,
  };

  const w = source instanceof HTMLImageElement ? source.naturalWidth || S : source.width;
  const h = source instanceof HTMLImageElement ? source.naturalHeight || S : source.height;

  return {
    width: w,
    height: h,
    laplacianVariance: Math.round(laplacianVariance * 10) / 10,
    meanLuminance: Math.round(meanLuminance * 10) / 10,
    centerContrastRatio: Math.round(centerContrastRatio * 100) / 100,
    bannerEdgeDensity: Math.round(bannerEdgeDensity * 1000) / 1000,
    elapsedMs: Math.round((performance.now() - t0) * 10) / 10,
    inferredFlags,
  };
}

export type SyntheticSampleKey = 'kennel_blur' | 'studio_portrait' | 'text_collage';

/**
 * Renders 100% synthetic shelter photo test cases onto an offscreen canvas (ZERO real Kaggle photos!).
 */
export function renderSyntheticPhotoSample(sample: SyntheticSampleKey): HTMLCanvasElement {
  const c = document.createElement('canvas');
  c.width = 480;
  c.height = 360;
  const ctx = c.getContext('2d')!;

  if (sample === 'studio_portrait') {
    // Soft warm studio background + crisp centered pet portrait with sharp eye catchlights
    const bg = ctx.createRadialGradient(240, 180, 40, 240, 180, 280);
    bg.addColorStop(0, '#efe8dc');
    bg.addColorStop(1, '#cfc2ae');
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, 480, 360);

    // Sharp ears & head
    ctx.fillStyle = '#8b5732';
    ctx.beginPath();
    ctx.moveTo(145, 140);
    ctx.lineTo(175, 58);
    ctx.lineTo(222, 118);
    ctx.closePath();
    ctx.fill();
    ctx.beginPath();
    ctx.moveTo(335, 140);
    ctx.lineTo(305, 58);
    ctx.lineTo(258, 118);
    ctx.closePath();
    ctx.fill();

    ctx.fillStyle = '#b47442';
    ctx.beginPath();
    ctx.ellipse(240, 195, 92, 86, 0, 0, Math.PI * 2);
    ctx.fill();

    // Crisp muzzle
    ctx.fillStyle = '#f2dec5';
    ctx.beginPath();
    ctx.ellipse(240, 222, 46, 36, 0, 0, Math.PI * 2);
    ctx.fill();

    // High-contrast crisp eyes + specular catchlights + whiskers
    for (const ex of [205, 275]) {
      ctx.fillStyle = '#181412';
      ctx.beginPath();
      ctx.arc(ex, 178, 14, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = '#ffffff';
      ctx.beginPath();
      ctx.arc(ex - 4, 174, 4.5, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.fillStyle = '#251a17';
    ctx.beginPath();
    ctx.ellipse(240, 212, 14, 10, 0, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = '#3b281e';
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.arc(240, 224, 16, 0.15 * Math.PI, 0.85 * Math.PI);
    ctx.stroke();

    // Crisp fur strokes inside center for clear sharpness signal
    ctx.strokeStyle = '#5c371c';
    ctx.lineWidth = 2;
    for (let i = -36; i <= 36; i += 8) {
      ctx.beginPath();
      ctx.moveTo(240 + i, 128);
      ctx.lineTo(240 + i * 1.1, 148);
      ctx.stroke();
    }
  } else if (sample === 'kennel_blur') {
    // Dim soft-focus background + dim blurred pet behind dark bars
    ctx.fillStyle = '#2a2f33';
    ctx.fillRect(0, 0, 480, 360);
    ctx.filter = 'blur(9px)';
    ctx.fillStyle = '#5d554d';
    ctx.beginPath();
    ctx.ellipse(255, 220, 62, 54, 0, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = '#3c3631';
    ctx.beginPath();
    ctx.arc(236, 208, 7, 0, Math.PI * 2);
    ctx.arc(274, 208, 7, 0, Math.PI * 2);
    ctx.fill();
    ctx.filter = 'none';

    // Dark vertical cage bars occluding scene
    ctx.fillStyle = 'rgba(20, 24, 28, 0.72)';
    for (let x = 40; x < 460; x += 68) {
      ctx.fillRect(x, 0, 12, 360);
    }
  } else {
    // Text-heavy cluttered multi-panel collage
    ctx.fillStyle = '#d9dce0';
    ctx.fillRect(0, 0, 480, 360);
    // 4 collage panels
    const colors = ['#98a6b0', '#b5a898', '#8d9b8c', '#a8949a'];
    const rects = [
      [8, 56, 226, 120],
      [246, 56, 226, 120],
      [8, 186, 226, 116],
      [246, 186, 226, 116],
    ];
    rects.forEach(([x, y, w, h], idx) => {
      ctx.fillStyle = colors[idx];
      ctx.fillRect(x, y, w, h);
      ctx.fillStyle = '#55463b';
      ctx.beginPath();
      ctx.arc(x + w / 2, y + h / 2, 24, 0, Math.PI * 2);
      ctx.fill();
    });
    // Loud top & bottom text overlay banners (high edge density -> triggers Info & Collage)
    ctx.fillStyle = '#111111';
    ctx.fillRect(0, 0, 480, 50);
    ctx.fillRect(0, 308, 480, 52);
    ctx.fillStyle = '#ffeb3b';
    ctx.font = 'bold 20px monospace';
    ctx.fillText('URGENT ADOPTION CALL NOW 012-XXX-XXXX', 14, 32);
    ctx.fillStyle = '#ffffff';
    ctx.font = 'bold 17px monospace';
    ctx.fillText('FREE VACCINE | SHARE | SELANGOR | 4 PHOTOS', 14, 340);
  }

  return c;
}
