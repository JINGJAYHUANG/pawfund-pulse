import React, { useEffect, useMemo, useState } from 'react';
import {
  DEFAULT_PHOTO_FLAGS,
  PhotoAttrFlags,
  renderSyntheticPhotoSample,
  SyntheticSampleKey,
} from './lib/canvasPhotoAnalyzer';
import {
  analyzePhotoWithVisionRuntime,
  visionManifestMeta,
  VisionRuntimeResult,
} from './lib/onnxPhotoCoach';
import {
  AbuseRiskInput,
  calculateUnitEconomics,
  CareMilestone,
  evaluatePetTriage,
  evaluatePhotoFlags,
  MALAYSIA_STATES,
  MYR_PER_USD,
  PetIntakeInput,
  photoCoachReport,
  scorePledgeAbuseRisk,
  SYNTHETIC_DEMO_PETS,
  triageModelMeta,
  triageReport,
} from './lib/pawfundEngine';

interface LedgerEntry {
  id: string;
  timestamp: string;
  petName: string;
  milestone: string;
  donorUsd: number;
  brandMatchUsd: number;
  totalMyr: number;
  status: 'ESCROW_FUNDED_SANDBOX' | 'HELD_REVIEW' | 'BLOCKED';
}

const SPEED_LABELS = [
  'Same Day (0)',
  '1–7 Days (1)',
  '8–30 Days (2)',
  '31–90 Days (3)',
  '>100d Slow (4)',
];

const NEGATIVE_PHOTO_ATTRS = new Set(['Blur', 'Occlusion', 'Info', 'Collage']);

function escapeHtmlAttr(raw: string): string {
  return raw
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

export function App() {
  // 1. Live Client-Side Adoption-Urgency Triage state
  const [pet, setPet] = useState<PetIntakeInput>(() => ({ ...SYNTHETIC_DEMO_PETS[0] }));
  const triage = useMemo(() => evaluatePetTriage(pet), [pet]);

  // 2. Interactive Counterfactual Photo Coach state
  const [photoFlags, setPhotoFlags] = useState<PhotoAttrFlags>({ ...DEFAULT_PHOTO_FLAGS });
  const [photoPreviewUrl, setPhotoPreviewUrl] = useState<string>('');
  const [photoSampleLabel, setPhotoSampleLabel] = useState<string>('Synthetic: Blurry Kennel Shot');
  const [visionRuntime, setVisionRuntime] = useState<VisionRuntimeResult | null>(null);
  const photoCoach = useMemo(() => evaluatePhotoFlags(photoFlags), [photoFlags]);

  // Run real client-side 224x224 NCHW tensor preprocess + ONNX/Canvas analysis
  const runSyntheticSample = (key: SyntheticSampleKey, label: string) => {
    const canvas = renderSyntheticPhotoSample(key);
    setPhotoPreviewUrl(canvas.toDataURL('image/png'));
    setPhotoSampleLabel(label);
    void analyzePhotoWithVisionRuntime(canvas).then((res) => {
      setVisionRuntime(res);
      setPhotoFlags(res.inferredFlags);
    });
  };

  useEffect(() => {
    runSyntheticSample('kennel_blur', 'Synthetic: Blurry Kennel Shot');
  }, []);

  const handlePhotoUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      const dataUrl = typeof reader.result === 'string' ? reader.result : '';
      if (!dataUrl) return;
      const img = new Image();
      img.onload = () => {
        setPhotoPreviewUrl(dataUrl);
        setPhotoSampleLabel(`Fresh Upload: ${file.name}`);
        void analyzePhotoWithVisionRuntime(img).then((res) => {
          setVisionRuntime(res);
          setPhotoFlags(res.inferredFlags);
        });
      };
      img.src = dataUrl;
    };
    reader.readAsDataURL(file);
  };

  // 3. Embeddable Widget, Sandbox Checkout & Anti-Abuse state
  const [selectedMilestoneCode, setSelectedMilestoneCode] = useState<string>(
    triage.milestones[0]?.code ?? 'vaccine',
  );
  const [includeBrandMatch, setIncludeBrandMatch] = useState(true);
  const [embedCopied, setEmbedCopied] = useState(false);
  const [abuseInput, setAbuseInput] = useState<AbuseRiskInput>({
    pledgesLastHour: 1,
    uniquePetsSponsored: 1,
    sessionAgeSeconds: 42,
    amountUsd: 15,
    rescuerVerified: true,
    duplicatePhotoHamming: 18,
  });
  const [ledger, setLedger] = useState<LedgerEntry[]>([
    {
      id: 'SBX-9012',
      timestamp: 'Demo Seed',
      petName: 'Uncle Kopi (Senior Mixed Dog)',
      milestone: 'Deworming & Parasite Shield',
      donorUsd: 5,
      brandMatchUsd: 1.25,
      totalMyr: Math.round(6.25 * MYR_PER_USD),
      status: 'ESCROW_FUNDED_SANDBOX',
    },
  ]);
  const [lastReceipt, setLastReceipt] = useState<LedgerEntry | null>(null);

  const activeMilestone: CareMilestone = useMemo(() => {
    return (
      triage.milestones.find((m) => m.code === selectedMilestoneCode) ?? triage.milestones[0]
    );
  }, [triage.milestones, selectedMilestoneCode]);

  const liveAbuse = useMemo(() => scorePledgeAbuseRisk(abuseInput), [abuseInput]);

  // 4. Unit Economics Interactive Calculator state
  const [mau, setMau] = useState(10_000);
  const [convPct, setConvPct] = useState(3.2);
  const [avgAskUsd, setAvgAskUsd] = useState(14);
  const econ = useMemo(
    () => calculateUnitEconomics(mau, convPct, avgAskUsd),
    [mau, convPct, avgAskUsd],
  );

  const embedSnippet = useMemo(() => {
    const safeId = escapeHtmlAttr(pet.id);
    const safeName = escapeHtmlAttr(pet.displayName);
    const safeUrgency = escapeHtmlAttr(triage.urgencyTier);
    const safeMs = escapeHtmlAttr(activeMilestone.title);
    return `<script src="https://pawfund-pulse.pages.dev/widget.js"\n  data-pet-id="${safeId}"\n  data-pet-name="${safeName}"\n  data-urgency="${safeUrgency}"\n  data-milestone="${safeMs}"\n  data-amount-usd="${activeMilestone.amountUsd}"\n  data-amount-myr="${activeMilestone.amountMyr}"\n  data-mode="sandbox"></script>`;
  }, [pet.id, pet.displayName, triage.urgencyTier, activeMilestone]);

  const handleCopyEmbed = async () => {
    let ok = false;
    if (navigator.clipboard?.writeText) {
      try {
        await navigator.clipboard.writeText(embedSnippet);
        ok = true;
      } catch {
        ok = false;
      }
    }
    if (!ok) {
      const ta = document.createElement('textarea');
      ta.value = embedSnippet;
      ta.setAttribute('readonly', '');
      ta.style.position = 'fixed';
      ta.style.opacity = '0';
      document.body.appendChild(ta);
      ta.select();
      try {
        ok = document.execCommand('copy');
      } catch {
        ok = false;
      } finally {
        document.body.removeChild(ta);
      }
    }
    if (ok) {
      setEmbedCopied(true);
      window.setTimeout(() => setEmbedCopied(false), 1800);
    }
  };

  const handleSandboxSponsor = (ms: CareMilestone) => {
    setSelectedMilestoneCode(ms.code);
    const nextAbuseInput: AbuseRiskInput = { ...abuseInput, amountUsd: ms.amountUsd };
    setAbuseInput(nextAbuseInput);
    const check = scorePledgeAbuseRisk(nextAbuseInput);
    const match = includeBrandMatch && check.action === 'ALLOW' ? Math.round(ms.amountUsd * 25) / 100 : 0;
    const totalUsd = ms.amountUsd + match;
    const entry: LedgerEntry = {
      id: `SBX-${Math.floor(1000 + Math.random() * 9000)}`,
      timestamp: new Date().toLocaleTimeString('en-US', { hour12: false }),
      petName: pet.displayName,
      milestone: ms.title,
      donorUsd: ms.amountUsd,
      brandMatchUsd: match,
      totalMyr: Math.round(totalUsd * MYR_PER_USD),
      status:
        check.action === 'ALLOW'
          ? 'ESCROW_FUNDED_SANDBOX'
          : check.action === 'HOLD_FOR_ESCROW_REVIEW'
            ? 'HELD_REVIEW'
            : 'BLOCKED',
    };
    setLedger((prev) => [entry, ...prev].slice(0, 6));
    setLastReceipt(entry);
  };

  const isOfficialWeights = triageModelMeta.dataSource === 'official_kaggle';

  return (
    <>
      <div className={`provenance-bar ${isOfficialWeights ? 'official' : ''}`}>
        <span className="provenance-pill">
          {isOfficialWeights ? 'Official Kaggle Trained Weights' : 'Synthetic Schema Calibration Preview'}
        </span>
        <span>
          {isOfficialWeights
            ? 'Trained directly on official PetFinder.my Kaggle starter datasets · 0 live scraping · 0 raw data redistributed.'
            : 'Synthetic Schema Calibration Preview — Official Kaggle Weights Pending Rules Acceptance · 0 live PetFinder.my scraping · 0 raw competition data redistributed.'}
        </span>
      </div>

      <div className="shell">
        <header className="hero">
          <div className="brand-row">
            <div className="brand-mark">PF</div>
            <div>
              <h1>PawFund Pulse — PetFinder.my AI Fur Good</h1>
              <p>
                100% Client-Side Adoption-Urgency Triage, Counterfactual Photo Coach &amp; 1-Line Care-Milestone Micro-Sponsor Widget
              </p>
            </div>
          </div>
          <div className="hero-badges">
            <span className="hero-badge">$0.00 Inference API Cost</span>
            <span className="hero-badge">
              {(triageModelMeta.gzipBytes / 1024).toFixed(1)} KB gz LightGBM ({triageModelMeta.numTrees} Trees)
            </span>
            <span className="hero-badge">$0.18 / 1,000 MAU</span>
            <span className="hero-badge">Purely Digital · Sandbox Checkout</span>
          </div>
        </header>

        <section className="kpi-grid">
          <div className="kpi">
            <div className="kpi-label">Calibrated Slow-Adoption Risk</div>
            <div
              className="kpi-value"
              style={{ color: triage.slowAdoptionProb >= 0.42 ? 'var(--terracotta)' : 'var(--emerald)' }}
            >
              {(triage.slowAdoptionProb * 100).toFixed(1)}%
            </div>
            <div className="kpi-sub">
              P(AdoptionSpeed = 4, &gt;100d) · Client latency{' '}
              <span className="mono">
                {triage.inferenceMs < 0.1 ? '< 0.1 ms' : `${triage.inferenceMs.toFixed(2)} ms`}
              </span>
            </div>
          </div>
          <div className="kpi">
            <div className="kpi-label">Shelter Triage Priority</div>
            <div className="kpi-value">{triage.urgencyScore} / 100</div>
            <div className="kpi-sub">
              <span
                className={`tag ${
                  triage.urgencyTier === 'Critical Priority'
                    ? 'urgent'
                    : triage.urgencyTier === 'Elevated Priority'
                      ? 'warn'
                      : ''
                }`}
              >
                {triage.urgencyTier} ({triage.feedVisibilityMultiplier.toFixed(1)}× feed boost)
              </span>
            </div>
          </div>
          <div className="kpi">
            <div className="kpi-label">Photo Coach Score</div>
            <div className="kpi-value">
              {photoCoach.predictedPawpularity.toFixed(1)}{' '}
              <span style={{ fontSize: 14, color: 'var(--emerald)' }}>
                → {photoCoach.projectedAfterFixes.toFixed(1)}
              </span>
            </div>
            <div className="kpi-sub">
              +{photoCoach.potentialUplift.toFixed(1)} Pawpularity potential ({photoCoach.actionableFixes.length}{' '}
              actionable fixes)
            </div>
          </div>
          <div className="kpi">
            <div className="kpi-label">Budget Margin @ {(mau / 1000).toFixed(0)}k MAU</div>
            <div className="kpi-value" style={{ color: 'var(--emerald)' }}>
              ${econ.netToSheltersUsd.toLocaleString('en-US')}
            </div>
            <div className="kpi-sub">
              Infra/AI: <span className="mono">${econ.totalInfraUsd.toFixed(2)}/mo</span> ({econ.overheadPct}%
              overhead)
            </div>
          </div>
        </section>

        {/* SECTION 1: LIVE CLIENT-SIDE TRIAGE & CARE MILESTONES */}
        <section className="grid-2">
          <div className="card">
            <div className="card-head">
              <h2>1. Live Client-Side Adoption-Urgency Triage</h2>
              <span className="tag">Bit-Exact JS Tree-Walker · $0.00</span>
            </div>
            <div className="btn-row">
              {SYNTHETIC_DEMO_PETS.map((dp) => (
                <button
                  key={dp.id}
                  className={`btn ${pet.id === dp.id ? 'active' : ''}`}
                  onClick={() => setPet({ ...dp })}
                >
                  {dp.displayName}
                </button>
              ))}
            </div>
            <div className="form-grid">
              <div className="field">
                <label htmlFor="species">Species</label>
                <select
                  id="species"
                  value={pet.Type}
                  onChange={(e) => setPet((p) => ({ ...p, Type: Number(e.target.value) }))}
                >
                  <option value={1}>Dog</option>
                  <option value={2}>Cat</option>
                </select>
              </div>
              <div className="field">
                <label htmlFor="age">Age (Months)</label>
                <input
                  id="age"
                  type="number"
                  min={0}
                  max={240}
                  value={pet.Age}
                  onChange={(e) => setPet((p) => ({ ...p, Age: Math.max(0, Number(e.target.value)) }))}
                />
              </div>
              <div className="field">
                <label htmlFor="health">Health Status</label>
                <select
                  id="health"
                  value={pet.Health}
                  onChange={(e) => setPet((p) => ({ ...p, Health: Number(e.target.value) }))}
                >
                  <option value={1}>Healthy</option>
                  <option value={2}>Minor Injury</option>
                  <option value={3}>Serious Injury</option>
                </select>
              </div>
              <div className="field">
                <label htmlFor="vaccinated">Vaccinated</label>
                <select
                  id="vaccinated"
                  value={pet.Vaccinated}
                  onChange={(e) => setPet((p) => ({ ...p, Vaccinated: Number(e.target.value) }))}
                >
                  <option value={1}>Yes</option>
                  <option value={2}>No</option>
                  <option value={3}>Not Sure</option>
                </select>
              </div>
              <div className="field">
                <label htmlFor="dewormed">Dewormed</label>
                <select
                  id="dewormed"
                  value={pet.Dewormed}
                  onChange={(e) => setPet((p) => ({ ...p, Dewormed: Number(e.target.value) }))}
                >
                  <option value={1}>Yes</option>
                  <option value={2}>No</option>
                  <option value={3}>Not Sure</option>
                </select>
              </div>
              <div className="field">
                <label htmlFor="sterilized">Sterilized</label>
                <select
                  id="sterilized"
                  value={pet.Sterilized}
                  onChange={(e) => setPet((p) => ({ ...p, Sterilized: Number(e.target.value) }))}
                >
                  <option value={1}>Yes</option>
                  <option value={2}>No</option>
                  <option value={3}>Not Sure</option>
                </select>
              </div>
              <div className="field">
                <label htmlFor="fee">Adoption Fee (RM)</label>
                <input
                  id="fee"
                  type="number"
                  min={0}
                  max={2000}
                  value={pet.Fee}
                  onChange={(e) => setPet((p) => ({ ...p, Fee: Math.max(0, Number(e.target.value)) }))}
                />
              </div>
              <div className="field">
                <label htmlFor="photos">Photo Count</label>
                <input
                  id="photos"
                  type="number"
                  min={0}
                  max={30}
                  value={pet.PhotoAmt}
                  onChange={(e) =>
                    setPet((p) => ({ ...p, PhotoAmt: Math.max(0, Number(e.target.value)) }))
                  }
                />
              </div>
              <div className="field">
                <label htmlFor="state">Malaysian State</label>
                <select
                  id="state"
                  value={pet.State}
                  onChange={(e) => setPet((p) => ({ ...p, State: Number(e.target.value) }))}
                >
                  {MALAYSIA_STATES.map((s) => (
                    <option key={s.id} value={s.id}>
                      {s.name}
                    </option>
                  ))}
                </select>
              </div>
            </div>
            <div className="field" style={{ marginTop: 10 }}>
              <label htmlFor="desc">Profile Description (Live Clinical &amp; Urgency Keyword Extraction)</label>
              <textarea
                id="desc"
                value={pet.Description}
                onChange={(e) => setPet((p) => ({ ...p, Description: e.target.value }))}
              />
            </div>

            <div className="meter-box" style={{ marginTop: 12, marginBottom: 0 }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 12.5, fontWeight: 700 }}>
                <span>Trained 5-Class AdoptionSpeed Probabilities (Portable Softmax Head)</span>
                <span className="mono">{triage.careGaps} care gap(s)</span>
              </div>
              <div className="speed-bars">
                {triage.adoptionSpeedProbs.map((prob, idx) => (
                  <div className="speed-row" key={SPEED_LABELS[idx]}>
                    <span>{SPEED_LABELS[idx]}</span>
                    <div className="bar-track">
                      <div
                        className={`bar-fill ${idx === 4 ? 'urgent' : ''}`}
                        style={{ width: `${Math.min(100, Math.round(prob * 100))}%` }}
                      />
                    </div>
                    <span className="mono" style={{ textAlign: 'right' }}>
                      {(prob * 100).toFixed(1)}%
                    </span>
                  </div>
                ))}
              </div>
            </div>
          </div>

          <div className="card">
            <div className="card-head">
              <h2>Recommended Shelter Care Milestones</h2>
              <span className="tag urgent">RM / USD · Purely Digital</span>
            </div>
            <p style={{ margin: '0 0 12px', fontSize: 13, color: 'var(--ink-muted)' }}>
              Instead of vague general donations, PawFund Pulse converts ML urgency + intake care gaps into
              specific, capped Malaysian veterinary milestones (SPCA Selangor / MY clinic benchmarks) and boosts
              forgotten senior/injured animals in discovery feeds.
            </p>
            <div className="milestone-list">
              {triage.milestones.map((ms) => (
                <div className="milestone-item" key={ms.code}>
                  <div className="milestone-meta">
                    <div className="milestone-title">
                      {ms.title}{' '}
                      <span className="mono" style={{ color: 'var(--emerald)' }}>
                        · RM {ms.amountMyr} (${ms.amountUsd})
                      </span>
                    </div>
                    <div className="milestone-desc">{ms.rationale}</div>
                  </div>
                  <button
                    className="btn terracotta"
                    onClick={() => handleSandboxSponsor(ms)}
                  >
                    Sponsor ${ms.amountUsd} (Sandbox)
                  </button>
                </div>
              ))}
            </div>
          </div>
        </section>

        {/* SECTION 2: COUNTERFACTUAL PHOTO COACH + BROWSER CANVAS ANALYZER */}
        <section className="card" style={{ marginBottom: 18 }}>
          <div className="card-head">
            <h2>2. Counterfactual Photo Coach — Client-Side Canvas Sharpness &amp; Framing Analyzer</h2>
            <span className="tag">0 Server Uploads · Local Pixel Math + Bootstrap 95% CIs</span>
          </div>
          <div className="btn-row">
            <button
              className={`btn ${photoSampleLabel.includes('Blurry') ? 'active' : ''}`}
              onClick={() => runSyntheticSample('kennel_blur', 'Synthetic: Blurry Kennel Shot')}
            >
              Test Blurry Kennel Shot
            </button>
            <button
              className={`btn ${photoSampleLabel.includes('Portrait') ? 'active' : ''}`}
              onClick={() => runSyntheticSample('studio_portrait', 'Synthetic: Crisp Studio Portrait')}
            >
              Test Crisp Daylight Portrait
            </button>
            <button
              className={`btn ${photoSampleLabel.includes('Collage') ? 'active' : ''}`}
              onClick={() => runSyntheticSample('text_collage', 'Synthetic: Cluttered Text Collage')}
            >
              Test Cluttered Text Collage
            </button>
            <label className="btn primary" style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
              Upload Fresh Pet Photo
              <input
                type="file"
                accept="image/*"
                onChange={handlePhotoUpload}
                style={{ display: 'none' }}
              />
            </label>
          </div>

          <div className="photo-stage">
            <div>
              {photoPreviewUrl ? (
                <img className="photo-preview" src={photoPreviewUrl} alt={photoSampleLabel} />
              ) : null}
              <div style={{ fontSize: 11.5, color: 'var(--ink-muted)', marginTop: 6 }}>
                <strong>{photoSampleLabel}</strong>
              </div>
              {visionRuntime ? (
                <div className="meter-box" style={{ marginTop: 8, marginBottom: 0, padding: '8px 10px' }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 6, flexWrap: 'wrap', marginBottom: 4 }}>
                    <strong style={{ fontSize: 11.5 }}>Client Vision Telemetry</strong>
                    <span className={`tag ${visionRuntime.weightsReady ? '' : 'warn'}`} style={{ fontSize: 10 }}>
                      {visionRuntime.weightsReady ? 'ONNX WASM INT8' : 'Canvas Fallback · ONNX Ready'}
                    </span>
                  </div>
                  <div className="mono" style={{ fontSize: 10.5, color: 'var(--ink-muted)', lineHeight: 1.45 }}>
                    Backbone: {visionRuntime.backbone} (~{visionRuntime.estimatedInt8Mb} MB INT8)
                    <br />
                    Tensor: {visionRuntime.inputTensorShape} ({visionRuntime.tensorPreprocessMs.toFixed(1)} ms) ·
                    Total: {visionRuntime.totalElapsedMs.toFixed(1)} ms · $0.00 / 1k API
                    <br />
                    LapVar: {visionRuntime.canvasMetrics.laplacianVariance} · Lum:{' '}
                    {visionRuntime.canvasMetrics.meanLuminance} · Center:{' '}
                    {visionRuntime.canvasMetrics.centerContrastRatio}×
                  </div>
                </div>
              ) : (
                <div className="mono" style={{ fontSize: 11, color: 'var(--ink-muted)', marginTop: 6 }}>
                  Target: {visionManifestMeta.backbone} (&lt;2.8 MB INT8 ONNX)
                </div>
              )}
            </div>

            <div>
              <div style={{ fontSize: 12.5, color: 'var(--ink-muted)', marginBottom: 6 }}>
                Toggle any of the <strong>12 official Pawpularity composition flags</strong> (auto-populated from
                client-side Canvas pixel analysis; pairs with INT8 MobileNetV3-Small ONNX on Kaggle GPU):
              </div>
              <div className="flag-grid">
                {(Object.keys(photoFlags) as Array<keyof PhotoAttrFlags>).map((attr) => {
                  const val = photoFlags[attr];
                  const isNeg = NEGATIVE_PHOTO_ATTRS.has(attr);
                  const cls = val ? (isNeg ? 'flag-chip bad' : 'flag-chip on') : 'flag-chip';
                  return (
                    <button
                      key={attr}
                      className={cls}
                      onClick={() =>
                        setPhotoFlags((prev) => ({ ...prev, [attr]: prev[attr] ? 0 : 1 }))
                      }
                    >
                      <span>{attr}</span>
                      <span>{val ? 'ON' : 'OFF'}</span>
                    </button>
                  );
                })}
              </div>

              <div className="coach-list">
                {photoCoach.actionableFixes.length > 0 ? (
                  photoCoach.actionableFixes.slice(0, 4).map((fix) => (
                    <div className="coach-card" key={fix.attribute}>
                      <div style={{ display: 'flex', justifyContent: 'space-between', gap: 8, flexWrap: 'wrap' }}>
                        <strong>{fix.fixTitle}</strong>
                        <span className="mono" style={{ color: 'var(--emerald)', fontWeight: 700 }}>
                          +{fix.expectedUplift.toFixed(2)} Pawpularity (95% CI [{fix.ci95[0]}, {fix.ci95[1]}])
                        </span>
                      </div>
                      <div style={{ color: 'var(--ink-muted)', marginTop: 3 }}>{fix.tip}</div>
                    </div>
                  ))
                ) : (
                  <div className="meter-box" style={{ marginBottom: 0 }}>
                    <strong>Portrait Ready!</strong> Zero high-impact composition penalties detected — predicted
                    Pawpularity <strong>{photoCoach.predictedPawpularity.toFixed(1)}</strong>.
                  </div>
                )}
              </div>
            </div>
          </div>
        </section>

        {/* SECTION 3: 1-LINE WIDGET EMBED + SANDBOX CHECKOUT + ANTI-ABUSE RISK METER */}
        <section className="grid-2">
          <div className="card">
            <div className="card-head">
              <h2>3. 1-Line Embeddable PetFinder.my Widget &amp; Sandbox Checkout</h2>
              <span className="tag">Simulated Payments Only ($0 Real Charge)</span>
            </div>

            <div className="widget-frame">
              <div style={{ fontSize: 11, fontFamily: 'var(--font-mono)', color: 'var(--ink-muted)', marginBottom: 8 }}>
                LIVE EMBED PREVIEW — PETFINDER.MY TEST LISTING CONTAINER (SYNTHETIC DATA)
              </div>
              <div
                style={{
                  background: '#ffffff',
                  border: '1px solid var(--border)',
                  borderRadius: 12,
                  padding: 14,
                }}
              >
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                  <strong>{pet.displayName}</strong>
                  <span className="tag urgent">{triage.urgencyTier}</span>
                </div>
                <p style={{ margin: '6px 0 10px', fontSize: 12.5, color: 'var(--ink-muted)' }}>
                  Active Milestone: <strong>{activeMilestone.title}</strong> — RM {activeMilestone.amountMyr} ($
                  {activeMilestone.amountUsd} USD)
                  {includeBrandMatch
                    ? ` + $${(activeMilestone.amountUsd * 0.25).toFixed(2)} local pet-brand match`
                    : ''}
                </p>
                <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 10, flexWrap: 'wrap' }}>
                  <label style={{ fontSize: 12, display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                    <input
                      type="checkbox"
                      checked={includeBrandMatch}
                      onChange={(e) => setIncludeBrandMatch(e.target.checked)}
                    />
                    Apply 25% Pet-Brand Sponsor Match
                  </label>
                  <button
                    className="btn primary"
                    onClick={() => handleSandboxSponsor(activeMilestone)}
                  >
                    Complete Sandbox Pledge (${activeMilestone.amountUsd})
                  </button>
                </div>
              </div>
            </div>

            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
              <strong style={{ fontSize: 12.5 }}>1-Line Add-On Script Tag (Zero Dependencies)</strong>
              <button className="btn" onClick={() => void handleCopyEmbed()}>
                {embedCopied ? 'Copied Embed ✓' : 'Copy Embed Code'}
              </button>
            </div>
            <pre className="code-box">
              <code>{embedSnippet}</code>
            </pre>

            {lastReceipt ? (
              <div className="guardian-card">
                <div style={{ display: 'flex', justifyContent: 'space-between', gap: 8, flexWrap: 'wrap' }}>
                  <span className="mono" style={{ fontSize: 11, color: '#9de5ce' }}>
                    SHAREABLE DIGITAL GUARDIAN CARD · {lastReceipt.id}
                  </span>
                  <span className="mono" style={{ fontSize: 11, color: '#ffd480' }}>
                    {lastReceipt.status}
                  </span>
                </div>
                <div style={{ fontSize: 15, fontWeight: 700, marginTop: 4 }}>
                  Sponsored {lastReceipt.milestone} for {lastReceipt.petName}
                </div>
                <div style={{ fontSize: 12.5, color: '#cbe6dc', marginTop: 3 }}>
                  Donor: ${lastReceipt.donorUsd.toFixed(2)} + Brand Match: ${lastReceipt.brandMatchUsd.toFixed(2)} ={' '}
                  <strong>RM {lastReceipt.totalMyr}</strong> routed to verified clinic voucher escrow (simulated).
                </div>
              </div>
            ) : null}
          </div>

          <div className="card">
            <div className="card-head">
              <h2>Deterministic Anti-Bot &amp; Wash-Farming Risk Meter</h2>
              <span
                className={`tag ${
                  liveAbuse.action === 'ALLOW'
                    ? ''
                    : liveAbuse.action === 'HOLD_FOR_ESCROW_REVIEW'
                      ? 'warn'
                      : 'danger'
                }`}
              >
                {liveAbuse.action} (Risk {liveAbuse.abuseRiskScore}/100)
              </span>
            </div>
            <p style={{ margin: '0 0 10px', fontSize: 12.5, color: 'var(--ink-muted)' }}>
              Protects shelters and 25% brand-matching sponsor pools from click farms, unverified listing abuse,
              and duplicate-photo wash-farming with zero paid fraud APIs.
            </p>
            <div className="btn-row">
              <button
                className="btn"
                onClick={() =>
                  setAbuseInput({
                    pledgesLastHour: 1,
                    uniquePetsSponsored: 1,
                    sessionAgeSeconds: 45,
                    amountUsd: 15,
                    rescuerVerified: true,
                    duplicatePhotoHamming: 18,
                  })
                }
              >
                Preset: Normal Donor
              </button>
              <button
                className="btn"
                onClick={() =>
                  setAbuseInput({
                    pledgesLastHour: 5,
                    uniquePetsSponsored: 3,
                    sessionAgeSeconds: 15,
                    amountUsd: 55,
                    rescuerVerified: false,
                    duplicatePhotoHamming: 12,
                  })
                }
              >
                Preset: Unverified &gt;$40 Cap
              </button>
              <button
                className="btn terracotta"
                onClick={() =>
                  setAbuseInput({
                    pledgesLastHour: 14,
                    uniquePetsSponsored: 14,
                    sessionAgeSeconds: 1.2,
                    amountUsd: 120,
                    rescuerVerified: false,
                    duplicatePhotoHamming: 1,
                  })
                }
              >
                Preset: Bot &amp; Wash Attack
              </button>
            </div>

            <div className="meter-box">
              <div className="kv-row">
                <span>Evaluated Pledge Amount · Pledges / Hr · Session Age</span>
                <span className="mono">
                  ${abuseInput.amountUsd.toFixed(0)} USD · {abuseInput.pledgesLastHour}/hr ·{' '}
                  {abuseInput.sessionAgeSeconds}s
                </span>
              </div>
              <div className="kv-row">
                <span>Rescuer Verified · Photo Hamming Dist</span>
                <span className="mono">
                  {abuseInput.rescuerVerified ? 'VERIFIED' : 'UNVERIFIED'} · d={abuseInput.duplicatePhotoHamming}
                </span>
              </div>
              <div className="kv-row">
                <span>Triggered Guardrail Rules</span>
                <span className="mono">
                  {liveAbuse.triggeredRules.length > 0 ? liveAbuse.triggeredRules.join(', ') : 'None (Clean)'}
                </span>
              </div>
            </div>

            <strong style={{ fontSize: 12.5 }}>Session Sandbox Escrow Ledger (Purely Digital)</strong>
            <div className="table-scroll" style={{ marginTop: 6 }}>
              <table>
                <thead>
                  <tr>
                    <th>ID</th>
                    <th>Milestone</th>
                    <th>Gross (RM)</th>
                    <th>Status</th>
                  </tr>
                </thead>
                <tbody>
                  {ledger.map((row) => (
                    <tr key={row.id}>
                      <td className="mono">{row.id}</td>
                      <td>{row.milestone}</td>
                      <td className="mono">RM {row.totalMyr}</td>
                      <td>
                        <span
                          className={`tag ${
                            row.status === 'ESCROW_FUNDED_SANDBOX'
                              ? ''
                              : row.status === 'HELD_REVIEW'
                                ? 'warn'
                                : 'danger'
                          }`}
                        >
                          {row.status}
                        </span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </section>

        {/* SECTION 4: UNIT ECONOMICS CALCULATOR + 5-FOLD CV & SUBGROUP AUDIT */}
        <section className="grid-2">
          <div className="card">
            <div className="card-head">
              <h2>4. Operating Cost &amp; Margin Calculator (Budget Award)</h2>
              <span className="tag">$0.18 / 1,000 MAU</span>
            </div>
            <div className="form-grid" style={{ marginBottom: 12 }}>
              <div className="field">
                <span>Monthly Active Users: {mau.toLocaleString('en-US')}</span>
                <input
                  type="range"
                  min={1000}
                  max={100000}
                  step={1000}
                  value={mau}
                  onChange={(e) => setMau(Number(e.target.value))}
                />
              </div>
              <div className="field">
                <span>Donor Conversion: {convPct.toFixed(1)}%</span>
                <input
                  type="range"
                  min={1.0}
                  max={6.0}
                  step={0.2}
                  value={convPct}
                  onChange={(e) => setConvPct(Number(e.target.value))}
                />
              </div>
              <div className="field">
                <span>Avg Milestone: ${avgAskUsd}</span>
                <input
                  type="range"
                  min={5}
                  max={40}
                  step={1}
                  value={avgAskUsd}
                  onChange={(e) => setAvgAskUsd(Number(e.target.value))}
                />
              </div>
            </div>
            <div className="meter-box" style={{ marginBottom: 0 }}>
              <div className="kv-row">
                <span>Static Hosting (Cloudflare Pages)</span>
                <span className="mono">$0.00 / mo</span>
              </div>
              <div className="kv-row">
                <span>ML Inference (100% Client-Side Browser JS/WASM)</span>
                <span className="mono">$0.00 / mo</span>
              </div>
              <div className="kv-row">
                <span>Edge Workers + D1 Webhook Ledger ($0.18 / 1k MAU)</span>
                <span className="mono">${econ.edgeD1Usd.toFixed(2)} / mo</span>
              </div>
              <div className="kv-row">
                <span>Expected Gross Raised ({econ.donors.toLocaleString('en-US')} donors + 25% Match)</span>
                <span className="mono">${econ.totalGrossUsd.toLocaleString('en-US')} / mo</span>
              </div>
              <div className="kv-row">
                <span>Payment Gateway Fees (2.9% + $0.30/tx)</span>
                <span className="mono">-${econ.gatewayFeesUsd.toLocaleString('en-US')} / mo</span>
              </div>
              <div className="kv-row">
                <strong>Net Funds Reaching Shelters</strong>
                <strong className="mono" style={{ color: 'var(--emerald)' }}>
                  ${econ.netToSheltersUsd.toLocaleString('en-US')} / mo ({econ.overheadPct}% infra/AI cost)
                </strong>
              </div>
            </div>
          </div>

          <div className="card">
            <div className="card-head">
              <h2>5-Fold StratifiedGroupKFold(RescuerID) Validation Audit</h2>
              <span className={`tag ${isOfficialWeights ? '' : 'warn'}`}>
                {triageReport.data_source}
              </span>
            </div>
            <div className="table-scroll">
              <table>
                <thead>
                  <tr>
                    <th>Model</th>
                    <th>QWK</th>
                    <th>LogLoss</th>
                    <th>SlowAUC</th>
                    <th>BrierCal</th>
                  </tr>
                </thead>
                <tbody>
                  {triageReport.baseline_ladder.map((m) => (
                    <tr key={m.model}>
                      <td className="mono">{m.model}</td>
                      <td className="mono">{m.qwk_nested_oof.toFixed(4)}</td>
                      <td className="mono">{m.multiclass_logloss.toFixed(4)}</td>
                      <td className="mono">{m.slow_adoption_roc_auc.toFixed(4)}</td>
                      <td className="mono">{m.slow_adoption_brier_calibrated.toFixed(4)}</td>
                    </tr>
                  ))}
                  <tr>
                    <td className="mono" style={{ fontWeight: 700, color: 'var(--emerald)' }}>
                      M5_BrowserLGBM ({(triageModelMeta.gzipBytes / 1024).toFixed(1)}KB gz)
                    </td>
                    <td className="mono">—</td>
                    <td className="mono">—</td>
                    <td className="mono" style={{ fontWeight: 700, color: 'var(--emerald)' }}>
                      {triageReport.browser_pareto_model.slow_adoption_roc_auc.toFixed(4)} (
                      {triageModelMeta.aucRetentionPct}%)
                    </td>
                    <td className="mono">
                      {triageReport.browser_pareto_model.slow_adoption_brier_calibrated.toFixed(4)}
                    </td>
                  </tr>
                </tbody>
              </table>
            </div>
            <div style={{ fontSize: 12, color: 'var(--ink-muted)', marginTop: 10 }}>
              Photo-Coach 5-Fold RMSE: <span className="mono">{photoCoachReport.baseline_ladder[0].rmse}</span>{' '}
              (Dummy) → <span className="mono">{photoCoachReport.baseline_ladder[1].rmse}</span> (Ridge) ·
              Python↔JS Browser Parity: <span className="mono">max diff &lt; 1e-12</span> · Subgroup error slices
              recorded across Species, Age, Health, Fee, Description length, &amp; Rescuer volume.
            </div>
          </div>
        </section>

        <footer className="footer">
          <span>
            PawFund Pulse · MIT License · PetFinder.my — AI Fur Good · Zero Scraping · Zero Raw Competition Data
            Redistributed
          </span>
          <span className="mono">
            Artifacts: {(triageModelMeta.gzipBytes / 1024).toFixed(1)} KB gz triage + photo-coach · $0.00 API Spend
          </span>
        </footer>
      </div>
    </>
  );
}
