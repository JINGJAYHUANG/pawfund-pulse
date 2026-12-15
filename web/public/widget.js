/**
 * PawFund Pulse — 1-Line Embeddable PetFinder.my Care-Milestone Widget (Sandbox Preview)
 * Zero external dependencies, <3 KB, purely digital micro-sponsorships, $0.00 inference cost.
 */
(function () {
  const script = document.currentScript;
  if (!script) return;
  const petName = script.getAttribute('data-pet-name') || 'Rescue Pet';
  const urgency = script.getAttribute('data-urgency') || 'Critical Priority';
  const milestone = script.getAttribute('data-milestone') || 'Core Vaccination Course';
  const amountUsd = script.getAttribute('data-amount-usd') || '15';
  const amountMyr = script.getAttribute('data-amount-myr') || '67';

  const host = document.createElement('div');
  host.style.cssText =
    'font-family:-apple-system,BlinkMacSystemFont,sans-serif;border:1px solid #d7d2c6;border-radius:12px;padding:14px 16px;background:#fffdf9;max-width:420px;box-shadow:0 4px 14px rgba(15,27,24,0.06);color:#12201c;';
  host.innerHTML =
    '<div style="display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:8px;">' +
    '<strong style="font-size:14px;">PawFund Pulse · ' +
    petName.replace(/</g, '&lt;') +
    '</strong>' +
    '<span style="font-size:11px;font-weight:700;padding:3px 8px;border-radius:999px;background:#fdebe5;color:#b83d1b;">' +
    urgency.replace(/</g, '&lt;') +
    '</span></div>' +
    '<div style="font-size:13px;color:#475953;margin-bottom:10px;">Verified Care Milestone: <b>' +
    milestone.replace(/</g, '&lt;') +
    '</b> — RM ' +
    amountMyr.replace(/</g, '&lt;') +
    ' ($' +
    amountUsd.replace(/</g, '&lt;') +
    ' USD) · 25% local brand match eligible</div>' +
    '<button type="button" style="width:100%;padding:9px 12px;border:none;border-radius:8px;background:#16795d;color:#fff;font-weight:700;cursor:pointer;">Sponsor Care Milestone (Sandbox · $0 Real Charge)</button>';
  script.parentNode && script.parentNode.insertBefore(host, script.nextSibling);
})();
