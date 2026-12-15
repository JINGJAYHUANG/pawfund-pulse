/**
 * PawFund Pulse — 1-Line Embeddable PetFinder.my Care-Milestone Widget (Sandbox Mode)
 * Zero external dependencies, zero innerHTML (strict createElement + textContent), $0.00 inference.
 */
(function () {
  var script = document.currentScript;
  if (!script || !script.parentNode) return;

  var MYR_PER_USD = 4.45;
  var petName = script.getAttribute('data-pet-name') || 'Rescue Pet';
  var urgency = script.getAttribute('data-urgency') || 'Critical Priority';
  var milestone = script.getAttribute('data-milestone') || 'Core Vaccination Course';
  var rawUsd = Number(script.getAttribute('data-amount-usd') || '15');
  var amountUsd = isFinite(rawUsd) && rawUsd > 0 ? rawUsd : 15;
  var rawMyr = Number(script.getAttribute('data-amount-myr') || String(Math.round(amountUsd * MYR_PER_USD)));
  var amountMyr = isFinite(rawMyr) && rawMyr > 0 ? rawMyr : Math.round(amountUsd * MYR_PER_USD);
  var matchUsd = Math.round(amountUsd * 25) / 100;
  var totalMyr = Math.round((amountUsd + matchUsd) * MYR_PER_USD);

  var host = document.createElement('div');
  host.setAttribute('data-pawfund-widget', 'true');
  host.style.cssText =
    'font-family:-apple-system,BlinkMacSystemFont,sans-serif;border:1px solid #d7d2c6;border-radius:12px;' +
    'padding:14px 16px;background:#fffdf9;max-width:440px;box-shadow:0 4px 14px rgba(15,27,24,0.06);color:#12201c;';

  var header = document.createElement('div');
  header.style.cssText = 'display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:8px;flex-wrap:wrap;';

  var title = document.createElement('strong');
  title.style.fontSize = '14px';
  title.textContent = 'PawFund Pulse \u00b7 ' + petName;

  var badge = document.createElement('span');
  badge.style.cssText =
    'font-size:11px;font-weight:700;padding:3px 8px;border-radius:999px;background:#fdebe5;color:#b83d1b;';
  badge.textContent = urgency;

  header.appendChild(title);
  header.appendChild(badge);
  host.appendChild(header);

  var summary = document.createElement('div');
  summary.style.cssText = 'font-size:13px;color:#475953;margin-bottom:10px;line-height:1.45;';
  summary.textContent =
    'Verified Care Milestone: ' +
    milestone +
    ' \u2014 RM ' +
    amountMyr +
    ' ($' +
    amountUsd.toFixed(2) +
    ' USD) + 25% brand match ($' +
    matchUsd.toFixed(2) +
    ')';
  host.appendChild(summary);

  var btn = document.createElement('button');
  btn.type = 'button';
  btn.style.cssText =
    'width:100%;padding:9px 12px;border:none;border-radius:8px;background:#16795d;color:#ffffff;' +
    'font-weight:700;font-size:13px;cursor:pointer;';
  btn.textContent = 'Sponsor Care Milestone (Sandbox \u00b7 $0 Real Charge)';
  host.appendChild(btn);

  var receiptBox = document.createElement('div');
  receiptBox.style.cssText =
    'display:none;margin-top:10px;padding:10px 12px;border-radius:9px;background:#102a22;color:#eef7f3;font-size:12px;line-height:1.45;';
  host.appendChild(receiptBox);

  var sponsorCount = 0;
  btn.addEventListener('click', function () {
    sponsorCount += 1;
    var receiptId = 'SBX-' + String(1000 + ((sponsorCount * 7919) % 9000));
    receiptBox.textContent = '';

    var topLine = document.createElement('div');
    topLine.style.cssText = 'font-family:ui-monospace,Menlo,monospace;font-size:11px;color:#9de5ce;margin-bottom:4px;';
    topLine.textContent = 'SANDBOX RECEIPT ' + receiptId + ' \u00b7 ESCROW_FUNDED_SANDBOX ($0 REAL CHARGE)';

    var detail = document.createElement('div');
    detail.textContent =
      'Sponsored "' +
      milestone +
      '" for ' +
      petName +
      ' \u2014 Donor $' +
      amountUsd.toFixed(2) +
      ' + Brand Match $' +
      matchUsd.toFixed(2) +
      ' = RM ' +
      totalMyr +
      ' clinic voucher.';

    receiptBox.appendChild(topLine);
    receiptBox.appendChild(detail);
    receiptBox.style.display = 'block';
    btn.textContent = 'Sponsor Another Milestone (Sandbox \u00b7 ' + sponsorCount + ' Funded)';
  });

  script.parentNode.insertBefore(host, script.nextSibling);
})();
