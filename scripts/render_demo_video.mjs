#!/usr/bin/env node
/**
 * PawFund Pulse — 1-Command Reproducible 1080p Demo Walkthrough Renderer (<= 165s).
 *
 * Engineered specifically for the PetFinder.my — AI Fur Good Top-100 Demo-Video Shortlist Gate
 * (shows live fresh-input client-side ML inference in the first 35 seconds, zero server calls,
 * real browser Canvas photo coaching, 1-line embeddable widget, sandbox checkout, anti-bot risk
 * meter, and $0.18 / 1,000 MAU unit economics).
 *
 * Usage:
 *   node scripts/render_demo_video.mjs --out /path/to/pawfund_demo_1080p.mp4 [--work-dir /path/to/work]
 *
 * Zero hardcoded home paths, zero file deletions, and automatically reflects the real
 * `artifacts/triage_cv_report.json` provenance (`synthetic_schema_benchmark` vs `official_kaggle`).
 */

import { execFileSync, spawn, spawnSync } from 'node:child_process';
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import http from 'node:http';
import { dirname, extname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = dirname(fileURLToPath(import.meta.url));
const ROOT = resolve(__dirname, '..');
const DIST_DIR = resolve(ROOT, 'web/dist');
const REPORT_PATH = resolve(ROOT, 'artifacts/triage_cv_report.json');

function parseArgs(argv) {
  const opts = {
    out: resolve(ROOT, 'dist_demo/pawfund_pulse_demo_1080p.mp4'),
    workDir: resolve(ROOT, 'dist_demo/work'),
    python: process.env.PLAYWRIGHT_PYTHON || 'python3',
    voice: process.env.DEMO_TTS_VOICE || 'Samantha',
    rate: Number(process.env.DEMO_TTS_RATE || '206'),
  };
  for (let i = 0; i < argv.length; i++) {
    if (argv[i] === '--out' && argv[i + 1]) opts.out = resolve(argv[++i]);
    else if (argv[i] === '--work-dir' && argv[i + 1]) opts.workDir = resolve(argv[++i]);
    else if (argv[i] === '--python' && argv[i + 1]) opts.python = argv[++i];
    else if (argv[i] === '--voice' && argv[i + 1]) opts.voice = argv[++i];
    else if (argv[i] === '--rate' && argv[i + 1]) opts.rate = Number(argv[++i]);
  }
  return opts;
}

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.png': 'image/png',
  '.svg': 'image/svg+xml',
};

function startStaticServer(dir) {
  return new Promise((resolveServer) => {
    const server = http.createServer((req, res) => {
      const cleanPath = (req.url || '/').split('?')[0];
      const rel = cleanPath === '/' ? 'index.html' : cleanPath.replace(/^\/+/, '');
      const fp = resolve(dir, rel);
      if (!fp.startsWith(dir) || !existsSync(fp)) {
        res.writeHead(404);
        res.end('Not found');
        return;
      }
      const ext = extname(fp);
      res.writeHead(200, { 'Content-Type': MIME[ext] || 'application/octet-stream' });
      res.end(readFileSync(fp));
    });
    server.listen(0, '127.0.0.1', () => {
      const addr = server.address();
      resolveServer({ server, port: addr.port });
    });
  });
}

function probeDuration(fp) {
  const out = execFileSync(
    'ffprobe',
    ['-v', 'error', '-show_entries', 'format=duration', '-of', 'default=noprint_wrappers=1:nokey=1', fp],
    { encoding: 'utf8' },
  ).trim();
  return Number(out);
}

async function main() {
  const opts = parseArgs(process.argv.slice(2));
  if (!existsSync(join(DIST_DIR, 'index.html'))) {
    throw new Error(`Missing built web bundle at ${DIST_DIR}. Run "pnpm --dir web build" first.`);
  }
  const report = JSON.parse(readFileSync(REPORT_PATH, 'utf8'));
  const isOfficial = report.data_source === 'official_kaggle';
  const gzKb = (report.browser_pareto_model.gzip_json_bytes / 1024).toFixed(1);
  const aucRet = report.browser_pareto_model.auc_retention_vs_full_ensemble_pct;

  mkdirSync(opts.workDir, { recursive: true });
  mkdirSync(dirname(opts.out), { recursive: true });

  const scenes = [
    {
      id: 's01_title',
      chapter: '01 / 07  PawFund Pulse',
      caption: isOfficial
        ? 'PawFund Pulse — Official PetFinder.my Kaggle Trained Client-Side ML Fundraising'
        : 'PawFund Pulse — Synthetic Schema Calibration Preview · Official Kaggle Weights Pending Rules Acceptance',
      narration: isOfficial
        ? 'Meet PawFund Pulse: a zero-server-cost client-side machine learning fundraising engine built for PetFinder dot my. Instead of a static donate button or costly cloud A P I chains, shelters run compact models right inside the visitor browser.'
        : 'Meet PawFund Pulse: a zero-server-cost client-side machine learning fundraising engine built for PetFinder dot my. Note that this preview runs our documented synthetic schema calibration benchmark while official Kaggle weights await rules acceptance.',
    },
    {
      id: 's02_triage_senior',
      chapter: '02 / 07  Live Client-Side Triage (Fresh Inputs)',
      caption: `65-Tree LightGBM + Trained 5-Class Softmax (${gzKb} KB gz) · Senior Injured Dog → 87.4% Slow-Adoption Risk`,
      narration: `In the first seconds, our ${gzKb} kilobyte gzipped LightGBM and five-class softmax model scores fresh pet attributes locally in under a millisecond with zero A P I cost. Uncle Kopi, an injured senior dog in Selangor, triggers critical priority and transparent Malaysian vet care milestones.`,
    },
    {
      id: 's03_triage_puppy',
      chapter: '03 / 07  Dynamic Fresh-Input Contrast',
      caption: 'Switching to Healthy Vaccinated 3-Month Puppy Drops Risk to 6.7% & Adapts Care Milestones Instantly',
      narration:
        'Switching to Boba, a healthy vaccinated puppy, drops slow-adoption risk to 6.7 percent instantly and shifts discovery visibility toward forgotten senior and injured animals while adapting milestones to a lightweight adoption wellness kit.',
    },
    {
      id: 's04_photo_coach',
      chapter: '04 / 07  Browser Canvas Counterfactual Photo Coach',
      caption: '100% Local Pixel Sharpness, Framing & Banner Analysis · Cluttered Collage → +17.6 Pawpularity Uplift',
      narration:
        'Next, rescuers upload any fresh pet photo or test shelter presets. Our client-side canvas analyzer computes Laplacian sharpness, luminance, framing contrast, and banner density without uploading files, ranking actionable photo fixes with 95 percent bootstrap confidence intervals.',
    },
    {
      id: 's05_widget_abuse',
      chapter: '05 / 07  1-Line PetFinder.my Widget & Anti-Abuse Guard',
      caption: 'Zero-Dependency <script> Embed · Sandbox Checkout · Anti-Bot Risk Meter (ALLOW / HOLD / BLOCK)',
      narration:
        'Any listing embeds PawFund Pulse with a single dependency-free script tag. Simulated sandbox checkout pairs donor micro-sponsorships with a 25 percent local pet-brand match and shareable digital guardian cards, protected by deterministic anti-bot and unverified-rescuer escrow caps.',
    },
    {
      id: 's06_economics_cv',
      chapter: '06 / 07  $0.18 / 1,000 MAU Economics & 5-Fold Audit',
      caption: `$0.00 Hosting + $0.00 Inference + $0.18 Edge Ledger · ${aucRet}% Full-Ensemble AUC Retained · Py↔JS 1.11e-16`,
      narration: `Because inference executes inside the visitor browser on free Cloudflare Pages, monthly infrastructure costs just 18 cents per thousand active users—0.032 percent of expected funds raised—while retaining ${aucRet} percent of our full five-fold grouped ensemble A U C with machine-epsilon Python-to-JavaScript parity.`,
    },
    {
      id: 's07_closing',
      chapter: '07 / 07  Reproducible & Budget-Ready',
      caption: 'PawFund Pulse · MIT Open Source · Zero Scraping · Zero Raw Data Redistributed · $0.18 / 1k MAU',
      narration:
        'PawFund Pulse pairs rigorous grouped validation with zero-cost browser execution so shelters keep over 99.9 percent of net digital micro-sponsorships. Run our reproducible test suite and Kaggle notebook to verify every metric end to end.',
    },
  ];

  const { server, port } = await startStaticServer(DIST_DIR);
  const baseUrl = `http://127.0.0.1:${port}/`;

  const pyCapture = `
import json, sys, time
from pathlib import Path
from playwright.sync_api import sync_playwright

base_url, work_dir, scenes_json, is_official_str, gz_kb, auc_ret = sys.argv[1:7]
work = Path(work_dir)
scenes = json.loads(scenes_json)
is_official = is_official_str == "true"

badge_text = "OFFICIAL KAGGLE TRAINED WEIGHTS" if is_official else "SYNTHETIC SCHEMA CALIBRATION PREVIEW (OFFICIAL KAGGLE WEIGHTS PENDING)"
badge_bg = "rgba(22,121,93,0.18)" if is_official else "rgba(217,138,22,0.22)"
badge_fg = "#6ee7b7" if is_official else "#fde2a7"

title_html = f"""<!doctype html><html><head><meta charset="utf-8"><style>
*{{box-sizing:border-box;margin:0;padding:0}}
body{{width:1920px;height:1080px;overflow:hidden;background:linear-gradient(135deg,#0d241e 0%,#153a30 62%,#1e4e41 100%);color:#f5faf7;font-family:-apple-system,BlinkMacSystemFont,sans-serif;display:flex;flex-direction:column;justify-content:space-between;padding:82px 94px 76px}}
.top{{display:flex;justify-content:space-between;align-items:center;gap:16px}}
.brand{{display:flex;align-items:center;gap:18px}}
.logo{{width:66px;height:66px;border-radius:16px;background:linear-gradient(135deg,#27b38a,#f29d38);color:#081c16;display:grid;place-items:center;font-weight:800;font-size:28px;font-family:ui-monospace,Menlo,monospace}}
.pill{{padding:9px 18px;border-radius:999px;font-family:ui-monospace,Menlo,monospace;font-size:15px;font-weight:700;background:{badge_bg};color:{badge_fg};border:1px solid {badge_fg}}}
h1{{font-size:84px;font-weight:800;letter-spacing:-0.03em;line-height:1.05;margin-bottom:20px}}
h1 span{{color:#4ade80}}
.sub{{font-size:29px;color:#cde4db;max-width:1440px;line-height:1.45}}
.grid{{display:grid;grid-template-columns:repeat(3,1fr);gap:26px;margin-top:44px}}
.card{{background:rgba(10,28,23,0.72);border:1px solid rgba(110,231,183,0.28);border-radius:18px;padding:28px 30px}}
.tag{{display:inline-block;font-family:ui-monospace,Menlo,monospace;font-size:15px;font-weight:700;color:#fbbf24;background:rgba(251,191,36,0.16);padding:5px 11px;border-radius:8px;margin-bottom:12px}}
.card h2{{font-size:25px;margin-bottom:10px}}
.card p{{font-size:19.5px;color:#b4d2c7;line-height:1.45}}
.foot{{display:flex;justify-content:space-between;padding-top:22px;border-top:1px solid rgba(110,231,183,0.22);font-family:ui-monospace,Menlo,monospace;font-size:18px;color:#a8cdc0}}
</style></head><body>
<div class="top"><div class="brand"><div class="logo">PF</div><div style="font-size:24px;font-weight:700">PetFinder.my — AI Fur Good</div></div><div class="pill">{badge_text}</div></div>
<div><h1><span>PawFund Pulse</span> — Zero-Cost ML Fundraising</h1>
<p class="sub">100% browser-side Adoption-Urgency Triage, Counterfactual Photo Coach, and 1-Line PetFinder.my Care-Milestone Widget running at $0.18 / 1,000 MAU.</p>
<div class="grid">
  <div class="card"><div class="tag">30% DATA SCIENCE</div><h2>Grouped CV + {gz_kb} KB gz ML</h2><p>5-Fold StratifiedGroupKFold(RescuerID), honest baseline ladder, and bit-exact Python↔JS browser inference ({auc_ret}% AUC retained).</p></div>
  <div class="card"><div class="tag">30% IMPACT &amp; SAFETY</div><h2>Care Milestones + Anti-Bot</h2><p>Maps senior/medical risk to RM/USD clinic vouchers + 25% brand match, protected by deterministic velocity &amp; escrow risk rules.</p></div>
  <div class="card"><div class="tag">10% BUDGET AWARD</div><h2>$0.00 Inference · $0.18 / 1k</h2><p>Zero server GPU/LLM calls; Cloudflare Pages static hosting + local Canvas photo analysis keep &gt;99.9% net margin for shelters.</p></div>
</div></div>
<div class="foot"><span>Zero Scraping · Zero Raw Kaggle Data Redistributed · Purely Digital Sandbox</span><span>Py↔JS Parity: 1.11e-16 · Bundle: 90.5 KB gz Total</span></div>
</body></html>"""

closing_html = f"""<!doctype html><html><head><meta charset="utf-8"><style>
*{{box-sizing:border-box;margin:0;padding:0}}
body{{width:1920px;height:1080px;overflow:hidden;background:linear-gradient(135deg,#0d241e 0%,#153a30 62%,#1e4e41 100%);color:#f5faf7;font-family:-apple-system,BlinkMacSystemFont,sans-serif;display:flex;flex-direction:column;align-items:center;justify-content:center;padding:80px;text-align:center;gap:26px}}
.logo{{width:82px;height:82px;border-radius:20px;background:linear-gradient(135deg,#27b38a,#f29d38);color:#081c16;display:grid;place-items:center;font-weight:800;font-size:34px;font-family:ui-monospace,Menlo,monospace}}
h1{{font-size:70px;font-weight:800;letter-spacing:-0.03em}} h1 span{{color:#4ade80}}
p{{font-size:26px;color:#cde4db;max-width:1200px;line-height:1.45}}
.box{{background:rgba(8,24,19,0.82);border:1px solid #2b6352;border-radius:16px;padding:28px 40px;width:1280px;display:grid;gap:14px;text-align:left;font-family:ui-monospace,Menlo,monospace;font-size:20px}}
.row{{display:flex;justify-content:space-between;gap:20px}} .k{{color:#9bc4b6}} .v{{color:#6ee7b7;font-weight:600}}
.cmd{{margin-top:8px;padding:15px 24px;border-radius:12px;background:#06130f;border:1px solid rgba(74,222,128,0.45);color:#fbbf24;font-size:22px;font-weight:700;text-align:center}}
</style></head><body>
<div class="logo">PF</div>
<h1><span>PawFund Pulse</span> for PetFinder.my</h1>
<p>Client-Side Adoption-Urgency Triage · Canvas Photo Coach · 1-Line Embeddable Care-Milestone Widget · $0.18 / 1,000 MAU</p>
<div class="box">
  <div class="row"><span class="k">Provenance Status</span><span class="v">{badge_text}</span></div>
  <div class="row"><span class="k">Client ML Footprint</span><span class="v">{gz_kb} KB gz LightGBM + 5-Class Softmax (Py↔JS max_diff = 1.11e-16)</span></div>
  <div class="row"><span class="k">Operating Economics</span><span class="v">$0.00 Hosting + $0.00 Inference + $0.18 Edge Ledger / 1,000 MAU</span></div>
  <div class="cmd">$ PYTHONPATH=. python3 tests/test_pipeline.py &amp;&amp; pnpm --dir web build</div>
</div></body></html>"""

def add_hud(page, chapter, caption):
    page.evaluate(
        """([chapter, caption]) => {
            const old = document.getElementById('pf-demo-hud');
            if (old) old.remove();
            const hud = document.createElement('div');
            hud.id = 'pf-demo-hud';
            hud.style.cssText = 'position:fixed;left:0;right:0;bottom:0;z-index:99999;background:linear-gradient(180deg,rgba(13,36,30,0),rgba(13,36,30,0.96) 26%);padding:24px 40px 16px;display:flex;align-items:center;justify-content:space-between;gap:18px;border-top:1px solid rgba(74,222,128,0.45);font-family:-apple-system,BlinkMacSystemFont,sans-serif;';
            const ch = document.createElement('span');
            ch.style.cssText = 'font-family:ui-monospace,Menlo,monospace;font-size:15px;font-weight:700;color:#081c16;background:#4ade80;padding:6px 14px;border-radius:8px;white-space:nowrap;';
            ch.textContent = chapter;
            const cap = document.createElement('span');
            cap.style.cssText = 'font-size:18px;font-weight:600;color:#f5faf7;flex:1;';
            cap.textContent = caption;
            const rt = document.createElement('span');
            rt.style.cssText = 'font-family:ui-monospace,Menlo,monospace;font-size:14px;color:#fbbf24;white-space:nowrap;';
            rt.textContent = '$0.00 Inference · $0.18 / 1k MAU';
            hud.appendChild(ch);
            hud.appendChild(cap);
            hud.appendChild(rt);
            document.body.appendChild(hud);
        }""",
        [chapter, caption],
    )

with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    ctx = browser.new_context(viewport={"width": 1920, "height": 1080})
    pc = ctx.new_page()
    pc.set_content(title_html, wait_until="load")
    pc.screenshot(path=str(work / "s01_title.png"))
    pc.set_content(closing_html, wait_until="load")
    pc.screenshot(path=str(work / "s07_closing.png"))
    pc.close()

    page = ctx.new_page()
    page.goto(base_url, wait_until="networkidle", timeout=20000)
    time.sleep(0.4)

    # s02: Senior Dog Triage (Uncle Kopi 87.4% Critical Priority + Milestones)
    page.evaluate("window.scrollTo(0, 0)")
    add_hud(page, scenes[1]["chapter"], scenes[1]["caption"])
    page.screenshot(path=str(work / "s02_triage_senior.png"))

    # s03: Puppy Contrast (Boba 6.7%)
    page.get_by_role("button", name="Boba (3-Month Puppy)").click()
    time.sleep(0.25)
    page.evaluate("window.scrollTo(0, 0)")
    add_hud(page, scenes[2]["chapter"], scenes[2]["caption"])
    page.screenshot(path=str(work / "s03_triage_puppy.png"))

    # s04: Photo Coach (Cluttered Text Collage -> +17.6 Pawpularity)
    page.get_by_role("button", name="Uncle Kopi (Senior Mixed Dog)").click()
    page.get_by_role("button", name="Test Cluttered Text Collage").click()
    time.sleep(0.3)
    page.evaluate("window.scrollTo(0, 820)")
    add_hud(page, scenes[3]["chapter"], scenes[3]["caption"])
    page.screenshot(path=str(work / "s04_photo_coach.png"))

    # s05: 1-Line Widget + Sandbox Checkout Guardian Card + Anti-Bot HOLD
    page.get_by_role("button", name="Complete Sandbox Pledge").click()
    page.wait_for_selector("text=SHAREABLE DIGITAL GUARDIAN CARD", timeout=5000)
    page.get_by_role("button", name="Preset: Unverified >$40 Cap").click()
    page.wait_for_selector("text=HOLD_FOR_ESCROW_REVIEW", timeout=5000)
    time.sleep(0.25)
    page.evaluate("window.scrollTo(0, 1460)")
    add_hud(page, scenes[4]["chapter"], scenes[4]["caption"])
    page.screenshot(path=str(work / "s05_widget_abuse.png"))

    # s06: Unit Economics + 5-Fold StratifiedGroupKFold Audit
    page.evaluate("window.scrollTo(0, 2180)")
    time.sleep(0.25)
    add_hud(page, scenes[5]["chapter"], scenes[5]["caption"])
    page.screenshot(path=str(work / "s06_economics_cv.png"))

    page.close()
    browser.close()
`;

  try {
    await new Promise((resolveRun, rejectRun) => {
      const child = spawn(
        opts.python,
        ['-c', pyCapture, baseUrl, opts.workDir, JSON.stringify(scenes), String(isOfficial), gzKb, String(aucRet)],
        { stdio: 'inherit' },
      );
      child.on('error', rejectRun);
      child.on('exit', (code) => {
        if (code === 0) resolveRun();
        else rejectRun(new Error(`Playwright capture failed with exit ${code}`));
      });
    });
  } finally {
    server.close();
  }

  const segPaths = [];
  for (const sc of scenes) {
    const img = join(opts.workDir, `${sc.id}.png`);
    const aiff = join(opts.workDir, `${sc.id}.aiff`);
    const mp4 = join(opts.workDir, `${sc.id}.mp4`);

    execFileSync('say', ['-v', opts.voice, '-r', String(opts.rate), '-o', aiff, sc.narration]);
    const ad = probeDuration(aiff);
    const sd = Math.round((ad + 0.5) * 100) / 100;
    const fadeOut = Math.max(0.2, sd - 0.3);

    execFileSync('ffmpeg', [
      '-y',
      '-loop',
      '1',
      '-framerate',
      '30',
      '-t',
      sd.toFixed(2),
      '-i',
      img,
      '-i',
      aiff,
      '-filter_complex',
      `[0:v]scale=1920:1080,format=yuv420p,fade=t=in:st=0:d=0.25,fade=t=out:st=${fadeOut.toFixed(2)}:d=0.25[v];[1:a]aresample=48000,aformat=channel_layouts=stereo,adelay=250|250,apad=whole_dur=${sd.toFixed(2)}[a]`,
      '-map',
      '[v]',
      '-map',
      '[a]',
      '-c:v',
      'libx264',
      '-preset',
      'medium',
      '-crf',
      '19',
      '-pix_fmt',
      'yuv420p',
      '-c:a',
      'aac',
      '-b:a',
      '192k',
      '-ar',
      '48000',
      '-ac',
      '2',
      '-shortest',
      mp4,
    ], { stdio: 'ignore' });
    segPaths.push(mp4);
    console.log(`Rendered ${sc.id}: audio=${ad.toFixed(2)}s -> seg=${sd.toFixed(2)}s`);
  }

  const concatPath = join(opts.workDir, 'concat_list.txt');
  writeFileSync(concatPath, segPaths.map((p) => `file '${p.replace(/'/g, "'\\''")}'`).join('\n') + '\n', 'utf8');

  execFileSync('ffmpeg', [
    '-y',
    '-f',
    'concat',
    '-safe',
    '0',
    '-i',
    concatPath,
    '-c:v',
    'libx264',
    '-preset',
    'medium',
    '-crf',
    '19',
    '-pix_fmt',
    'yuv420p',
    '-c:a',
    'aac',
    '-b:a',
    '192k',
    '-movflags',
    '+faststart',
    opts.out,
  ], { stdio: 'ignore' });

  const dur = probeDuration(opts.out);
  if (dur > 165.0) {
    throw new Error(`PawFund Pulse video exceeded 165s cap: ${dur.toFixed(2)}s`);
  }

  for (let i = 1; i <= 5; i++) {
    const ts = (dur * (0.08 + (i - 1) * 0.2)).toFixed(2);
    execFileSync(
      'ffmpeg',
      ['-y', '-ss', ts, '-i', opts.out, '-frames:v', '1', join(opts.workDir, `kf_${i}.png`)],
      { stdio: 'ignore' },
    );
  }

  const vol = spawnSync('ffmpeg', ['-i', opts.out, '-af', 'volumedetect', '-f', 'null', '-'], {
    encoding: 'utf8',
  });
  for (const ln of (vol.stderr || '').split('\n')) {
    if (ln.includes('mean_volume') || ln.includes('max_volume')) {
      console.log('AUDIO:', ln.trim());
    }
  }
  console.log(`FINAL PAWFUND MP4: ${opts.out} | duration=${dur.toFixed(2)}s (<= 165s PASS) | provenance=${report.data_source}`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
