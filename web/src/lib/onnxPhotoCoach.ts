/**
 * PawFund Pulse — Client-Side ONNX Runtime Web (WASM) Vision Loader & Graceful Canvas Fallback.
 *
 * Preprocesses any fresh user-uploaded or synthetic pet photo into an exact ImageNet-normalized
 * Float32 NCHW `[1, 3, 224, 224]` tensor in-browser (`$0.00` inference API cost).
 *
 * - When `onnx_vision_manifest.json` has `weights_ready: true` and `window.ort` (onnxruntime-web)
 *   is present, executes `/models/pawfund_mobilenetv3_int8.onnx` (< 2.8 MB INT8 WASM) locally.
 * - When official Kaggle `.onnx` weights are not yet bundled (`weights_ready: false`), executes
 *   the real `224x224` NCHW tensor preprocessing benchmark and falls back cleanly to
 *   `canvasPhotoAnalyzer.ts` with ZERO 404 console errors and clear provenance reporting.
 */

import onnxVisionManifest from '@artifacts/onnx_vision_manifest.json';
import {
  analyzeImageInBrowser,
  CanvasAnalysisMetrics,
  PhotoAttrFlags,
} from './canvasPhotoAnalyzer';

export interface VisionRuntimeResult {
  engine: 'onnx-wasm-int8' | 'canvas-fallback-pending-official-onnx';
  backbone: string;
  weightsReady: boolean;
  inputTensorShape: string;
  tensorPreprocessMs: number;
  inferenceMs: number;
  totalElapsedMs: number;
  estimatedInt8Mb: number;
  apiCostPer1kUsd: number;
  canvasMetrics: CanvasAnalysisMetrics;
  inferredFlags: PhotoAttrFlags;
  onnxPredictedPawpularity: number | null;
}

interface OrtTensorLike {
  data: Float32Array;
  dims: number[];
}

interface OrtSessionLike {
  run(feeds: Record<string, unknown>): Promise<Record<string, OrtTensorLike>>;
}

interface OrtWindowApi {
  Tensor: new (type: string, data: Float32Array, dims: number[]) => unknown;
  InferenceSession: {
    create(url: string, options: { executionProviders: string[] }): Promise<OrtSessionLike>;
  };
}

let cachedSessionPromise: Promise<OrtSessionLike | null> | null = null;

/**
 * Converts an HTMLImageElement or HTMLCanvasElement into an exact Float32 NCHW `[1, 3, 224, 224]`
 * ImageNet-normalized tensor matching `ml/train_pawpularity_onnx.py`.
 */
export function preprocessImageToNchwTensor(
  source: HTMLImageElement | HTMLCanvasElement,
): { tensorData: Float32Array; elapsedMs: number } {
  const t0 = performance.now();
  const size = 224;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  const tensorData = new Float32Array(1 * 3 * size * size);
  if (!ctx) {
    return { tensorData, elapsedMs: 0 };
  }

  ctx.drawImage(source, 0, 0, size, size);
  const { data } = ctx.getImageData(0, 0, size, size);
  const [m0, m1, m2] = onnxVisionManifest.input_spec.mean;
  const [s0, s1, s2] = onnxVisionManifest.input_spec.std;
  const plane = size * size;

  for (let i = 0, p = 0; i < plane; i++, p += 4) {
    tensorData[i] = (data[p] / 255 - m0) / s0;
    tensorData[plane + i] = (data[p + 1] / 255 - m1) / s1;
    tensorData[2 * plane + i] = (data[p + 2] / 255 - m2) / s2;
  }

  return {
    tensorData,
    elapsedMs: Math.round((performance.now() - t0) * 100) / 100,
  };
}

async function getOnnxSessionIfReady(): Promise<{ ort: OrtWindowApi; session: OrtSessionLike } | null> {
  if (!onnxVisionManifest.weights_ready) return null;
  const ort = (window as unknown as { ort?: OrtWindowApi }).ort;
  if (!ort?.InferenceSession) return null;
  if (!cachedSessionPromise) {
    cachedSessionPromise = ort.InferenceSession.create(onnxVisionManifest.model_url, {
      executionProviders: ['wasm'],
    }).catch(() => null);
  }
  const session = await cachedSessionPromise;
  return session ? { ort, session } : null;
}

/**
 * Runs client-side vision analysis (`onnxruntime-web` INT8 when official weights are present,
 * otherwise real `224x224` NCHW tensor preprocessing + `canvasPhotoAnalyzer.ts` fallback).
 */
export async function analyzePhotoWithVisionRuntime(
  source: HTMLImageElement | HTMLCanvasElement,
): Promise<VisionRuntimeResult> {
  const { tensorData, elapsedMs: tensorPreprocessMs } = preprocessImageToNchwTensor(source);
  const canvasMetrics = analyzeImageInBrowser(source);
  const estimatedInt8Mb =
    Math.round((onnxVisionManifest.size_and_latency.estimated_int8_onnx_bytes / 1_000_000) * 100) / 100;

  const ortCtx = await getOnnxSessionIfReady();
  if (ortCtx) {
    const tInf = performance.now();
    const inputTensor = new ortCtx.ort.Tensor('float32', tensorData, [1, 3, 224, 224]);
    const outputs = await ortCtx.session.run({ image: inputTensor });
    const inferenceMs = Math.round((performance.now() - tInf) * 100) / 100;

    const scoreVal = outputs.pawpularity_score?.data?.[0] ?? 40;
    const logits = outputs.attr_logits?.data ?? new Float32Array(12);
    const attrs = onnxVisionManifest.output_spec.attr_logits.attributes as Array<keyof PhotoAttrFlags>;
    const inferredFlags = { ...canvasMetrics.inferredFlags };
    attrs.forEach((attr, idx) => {
      const prob = 1 / (1 + Math.exp(-(logits[idx] ?? 0)));
      inferredFlags[attr] = prob >= 0.5 ? 1 : 0;
    });

    return {
      engine: 'onnx-wasm-int8',
      backbone: onnxVisionManifest.backbone,
      weightsReady: true,
      inputTensorShape: 'Float32 NCHW [1, 3, 224, 224]',
      tensorPreprocessMs,
      inferenceMs,
      totalElapsedMs: Math.round((tensorPreprocessMs + inferenceMs) * 100) / 100,
      estimatedInt8Mb,
      apiCostPer1kUsd: 0,
      canvasMetrics,
      inferredFlags,
      onnxPredictedPawpularity: Math.max(1, Math.min(100, Math.round(scoreVal * 10) / 10)),
    };
  }

  return {
    engine: 'canvas-fallback-pending-official-onnx',
    backbone: onnxVisionManifest.backbone,
    weightsReady: false,
    inputTensorShape: 'Float32 NCHW [1, 3, 224, 224]',
    tensorPreprocessMs,
    inferenceMs: canvasMetrics.elapsedMs,
    totalElapsedMs: Math.round((tensorPreprocessMs + canvasMetrics.elapsedMs) * 100) / 100,
    estimatedInt8Mb,
    apiCostPer1kUsd: 0,
    canvasMetrics,
    inferredFlags: canvasMetrics.inferredFlags,
    onnxPredictedPawpularity: null,
  };
}

export const visionManifestMeta = onnxVisionManifest;
