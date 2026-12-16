let overviewState = {
  status: 'loading', error: '', data: null, days: 7, donationCurrency: 'USD', inboxTab: 'feedback', updatedAt: null
};
let overviewRequest;
const overviewFormatter = new Intl.NumberFormat();
const overviewNumber = value => overviewFormatter.format(value);
const translationSeries = [
  ['sign_to_text', 'Sign to Text'],
  ['text_to_sign', 'Text to Sign'],
  ['media_upload', 'Media upload']
];
const donationSeries = [
  { key: 'stripe_usd_minor', name: 'Stripe', currency: 'USD' },
  { key: 'mmk_minor', name: 'MM Payment', currency: 'MMK' }
];
const donationFormatters = Object.fromEntries(donationSeries.map(({ currency }) => [currency,
  new Intl.NumberFormat(undefined, { style: 'currency', currency, currencyDisplay: 'code', maximumFractionDigits: 2 })
]));
const donationAxis = new Intl.NumberFormat(undefined, { notation: 'compact', maximumFractionDigits: 2 });

function overviewDate(value, options = { month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit' }) {
  if (!value) return 'Not available';
  // The API's daily buckets are calendar dates, independent of browser time zone.
  const isCalendarDate = /^\d{4}-\d{2}-\d{2}$/.test(value);
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? 'Not available' :
    date.toLocaleString(undefined, isCalendarDate ? { ...options, timeZone: 'UTC' } : options);
}

async function loadOverview(restoreFocus = false) {
  overviewRequest?.abort();
  const request = new AbortController();
  overviewRequest = request;
  overviewState = { ...overviewState, status: 'loading', error: '' };

  const renderOverview = () => {
    const focus = restoreFocus && (
      document.activeElement === document.body || document.activeElement?.id === 'overview-period'
    );
    renderContent();
    updateConnection();
    if (focus) {
      (document.getElementById('overview-period') || document.getElementById('overview-retry'))
        ?.focus({ preventScroll: true });
    }
  };

  renderOverview();
  try {
    const data = await SignrestAPI.overview({ days: overviewState.days }, request.signal);
    if (request.signal.aborted) return;
    overviewState = { ...overviewState, status: 'ready', data, updatedAt: new Date() };
    if (data.admin_name) {
      state.profile.name = data.admin_name;
      updateProfile();
    }
  } catch (error) {
    if (request.signal.aborted || error.name === 'AbortError') return;
    overviewState = { ...overviewState, status: 'error', error: error.message || 'The overview could not be loaded.' };
  }
  renderOverview();
}

function changeOverviewDays(value) {
  overviewState.days = value === '30' ? 30 : 7;
  loadOverview(true);
}

function changeDonationCurrency(currency) {
  if (currency === overviewState.donationCurrency || !Object.hasOwn(donationFormatters, currency)) return;
  const card = document.getElementById('overview-donation-chart');
  if (!card || !overviewState.data) return;
  overviewState.donationCurrency = currency;
  card.outerHTML = overviewDonationChart(overviewState.data.donation_income, overviewState.status === 'loading');
  document.getElementById(`overview-donation-${currency}`)?.focus({ preventScroll: true });
}

function moveDonationFocus(event, point) {
  if (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight') return;
  event.preventDefault();
  const points = [...point.parentElement.querySelectorAll('.overview-income-day')];
  const next = points[points.indexOf(point) + (event.key === 'ArrowRight' ? 1 : -1)];
  if (!next) return;
  point.setAttribute('tabindex', '-1');
  next.setAttribute('tabindex', '0');
  next.focus({ preventScroll: true });
}

function overviewMetric(label, value, note, symbol, accent = '') {
  return `<article class="card overview-metric">
    <div class="overview-metric-heading">
      <h3>${esc(label)}</h3>
      <span class="overview-icon ${accent}">${icon(symbol)}</span>
    </div>
    <p class="overview-value">${esc(value)}</p>
    <p class="overview-muted">${esc(note)}</p>
  </article>`;
}

function overviewPanelHeading(title, description = '') {
  return `<div class="overview-panel-heading">
    <div><h3>${title}</h3>${description ? `<p>${description}</p>` : ''}</div>
  </div>`;
}

function overviewView() {
  const name = (state.profile.name || 'Administrator').trim().split(/\s+/)[0] || 'Administrator';
  const today = new Date();
  const hour = today.getHours();
  const greeting = hour < 12 ? 'Good morning' : hour < 18 ? 'Good afternoon' : 'Good evening';
  const dateLabel = today.toLocaleDateString(undefined, {
    weekday: 'long', month: 'long', day: 'numeric', year: 'numeric'
  });
  const hero = `<section class="overview-hero" aria-labelledby="overview-title">
    <div class="overview-hero-copy">
      <h1 id="overview-title">${greeting}, ${esc(name)}.</h1>
      <p>Every gesture brings us closer. Here’s how your community is growing.</p>
    </div>
    <div class="overview-hero-date">${icon('calendar')}${esc(dateLabel)}</div>
  </section>`;

  const { data, status, error, updatedAt } = overviewState;
  let content;
  if (status === 'error') {
    content = `<div class="card overview-state" role="alert">
      <p>${esc(error)}</p>
      <button class="btn outline" id="overview-retry" type="button" onclick="loadOverview()">Retry</button>
    </div>`;
  } else if (!data) {
    content = '<div class="card overview-state" role="status">Loading overview…</div>';
  } else {
    const { totals, activity, donation_income, recent_feedback, recent_messages } = data;
    const updating = status === 'loading';
    const confirmed = donation_income.reduce((sum, day) => sum + day.confirmed, 0);
    content = `<section class="overview-summary" aria-labelledby="overview-summary-title">
      <div class="overview-section-heading">
        <h2 id="overview-summary-title">Your platform, at a glance</h2>
        <div class="overview-summary-controls">
          <span class="overview-muted">Updated <time datetime="${updatedAt.toISOString()}">${esc(overviewDate(updatedAt, { hour: 'numeric', minute: '2-digit' }))}</time></span>
          ${overviewPeriodSelect()}
        </div>
      </div>
      <div class="overview-metrics">
        ${overviewMetric('Total Users', overviewNumber(totals.users), 'Registered accounts · ' + overviewNumber(totals.active_sessions) + ' active sessions', 'users')}
        ${overviewMetric('Total Translations', overviewNumber(totals.translations), 'Saved translations · All time', 'translate', 'warm')}
        ${overviewMetric('Confirmed Donations', updating ? '—' : overviewNumber(confirmed),
          'Last ' + overviewState.days + ' days', 'check')}
        ${overviewMetric('Feedbacks', overviewNumber(totals.total_feedback),
          'All feedback received · All time', 'message', 'warm')}
      </div>
      <div class="overview-insights">
        ${overviewBarChart(activity, updating)}
        ${overviewDonationChart(donation_income, updating)}
      </div>
    </section>
    <section class="overview-activity" aria-labelledby="overview-activity-title">
      <div class="overview-section-heading"><h2 id="overview-activity-title">Activity &amp; notes</h2></div>
      <div class="overview-activity-grid">
        ${overviewModeSplit(activity, updating)}
        ${overviewInbox(recent_feedback, recent_messages)}
      </div>
    </section>`;
  }

  return `<div class="overview-page">${hero}${content}</div>`;
}

function overviewPeriodSelect() {
  return `<select class="period overview-period" id="overview-period" aria-label="Activity period" onchange="changeOverviewDays(this.value)">
    <option value="7"${overviewState.days === 7 ? ' selected' : ''}>Last 7 days</option>
    <option value="30"${overviewState.days === 30 ? ' selected' : ''}>Last 30 days</option>
  </select>`;
}

function overviewBarChart(activity, updating) {
  const total = activity.reduce((sum, day) => sum + day.sign_to_text + day.text_to_sign, 0);
  const chartActivity = activity.map(day => ({
    ...day,
    sign_to_text: Math.max(0, day.sign_to_text - day.media_upload)
  }));
  const heading = overviewPanelHeading('Translation activity', 'Daily translations by direction');
  let chart;
  if (updating) {
    chart = '<p class="overview-empty" role="status">Loading translation activity…</p>';
  } else if (!total) {
    chart = '<p class="overview-empty">No translations in this period yet.</p>';
  } else {
    chart = overviewChartLegend(translationSeries) +
      overviewChartSvg(chartActivity, translationSeries, 'translation', 'Daily translation counts');
  }
  return `<section class="card overview-panel overview-chart">
    ${heading}${chart}
    ${updating ? '' : `<div class="overview-panel-footer">
      <strong>${overviewNumber(total)}</strong> translations in the last ${overviewState.days} days
    </div>`}
  </section>`;
}

function overviewDonationChart(income, updating) {
  const { key, name, currency } = donationSeries.find(method => method.currency === overviewState.donationCurrency);
  const total = income.reduce((sum, day) => sum + day[key], 0);
  const amount = donationFormatters[currency].format(total / 100);
  const chart = updating ? '<p class="overview-empty" role="status">Loading donation income…</p>' :
    total ? overviewChartSvg(income, [[key, name]], 'donations', `Daily ${name} donations in ${currency}`, currency) :
      `<p class="overview-empty">No confirmed ${name} donations in this period.</p>`;
  return `<section class="card overview-panel overview-donation-card" id="overview-donation-chart" aria-labelledby="overview-donation-title">
    <div class="overview-panel-heading">
      <div><h3 id="overview-donation-title">Donation income</h3><p>Daily confirmed donations</p></div>
      ${updating ? '' : `<div class="overview-donation-total"><strong>${esc(amount)}</strong><span>Period total</span></div>`}
    </div>
    <div class="overview-donation-methods" role="group" aria-label="Payment method">
      ${donationSeries.map(method => `<button type="button" id="overview-donation-${method.currency}"
        aria-pressed="${method.currency === currency}" aria-controls="overview-donation-plot"
        onclick="changeDonationCurrency('${method.currency}')">${method.name}<span>${method.currency}</span></button>`).join('')}
    </div>
    <div class="overview-donation-content" id="overview-donation-plot">${chart}</div>
  </section>`;
}

function overviewChartLegend(series) {
  return `<div class="overview-legend">${series.map(([, name], index) =>
    `<span><i class="${['', 'warm', 'media'][index]}"></i>${name}</span>`
  ).join('')}</div>`;
}

function overviewChartSvg(activity, series, id, label, currency) {
  const width = 640, height = currency ? 238 : 196, left = 56, right = 12, top = currency ? 40 : 12;
  const base = height - 27;
  const plotHeight = base - top;
  const max = Math.max(currency ? 100 : 1, ...activity.flatMap(day => series.map(([key]) => day[key])));
  const magnitude = 10 ** Math.floor(Math.log10(Math.max(1, max / 4)));
  const rawStep = max / 4 / magnitude;
  const tick = magnitude * [1, 2, 2.5, 5, 10].find(step => step >= rawStep);
  const scale = Math.max(1, Math.ceil(tick)) * 4;
  const slot = (width - left - right) / activity.length;
  const barWidth = Math.min(18, (slot - 4) / series.length);
  const labelStep = activity.length > 7 ? Math.ceil(activity.length / 7) : 1;
  const points = series.map(([key]) => activity.map((day, index) => ({
    x: left + slot * (index + 0.5),
    y: base - day[key] / scale * plotHeight
  })));
  const peak = currency ? points[0].findIndex(point => point.y === Math.min(...points[0].map(p => p.y))) : -1;
  let svg = '';

  for (let line = 0; line <= 4; line++) {
    const y = base - plotHeight * line / 4;
    const tickValue = scale * line / 4;
    const tickLabel = currency ? donationAxis.format(tickValue / 100) : overviewNumber(tickValue);
    svg += `<line class="overview-chart-line" x1="${left}" x2="${width - right}" y1="${y}" y2="${y}"/>
      <text x="${left - 10}" y="${y + 4}" text-anchor="end">${esc(tickLabel)}</text>`;
  }

  if (currency) {
    const line = points[0];
    const path = line.map(({ x, y }, i) => {
      if (!i) return `M ${x} ${y}`;
      const previous = line[i - 1];
      const middle = (previous.x + x) / 2;
      return `C ${middle} ${previous.y} ${middle} ${y} ${x} ${y}`;
    }).join(' ');
    svg += `<defs><linearGradient id="overview-income-fill" x2="0%" y2="100%">
        <stop class="overview-income-fill-start" offset="0%"/>
        <stop class="overview-income-fill-end" offset="100%"/>
      </linearGradient></defs>
      <path class="overview-income-area" fill="url(#overview-income-fill)" d="${path} L ${line.at(-1).x} ${base} H ${line[0].x} Z"/>
      <path class="overview-income-line" d="${path}"/>`;
  }

  const dailyValues = [];
  activity.forEach((day, index) => {
    const { x } = points[0][index];
    const dateLabel = overviewDate(day.date, activity.length > 7 ? { month: 'short', day: 'numeric' } : { weekday: 'short' });
    const fullDate = overviewDate(day.date, { month: 'long', day: 'numeric', year: 'numeric' });
    const values = series.map(([key, name]) => currency ?
      donationFormatters[currency].format(day[key] / 100) : `${overviewNumber(day[key])} ${name}`);
    const counts = `${fullDate}: ${values.join(', ')}`;
    dailyValues.push(counts);
    const marks = points.map((line, seriesIndex) => {
      const { y } = line[index];
      const style = ['', ' warm', ' media'][seriesIndex] || '';
      if (currency) return `<circle class="overview-income-point" cx="${x}" cy="${y}" r="${activity.length > 7 ? 2.6 : 4}"/>`;
      const barX = x + (seriesIndex - (series.length - 1) / 2) * (barWidth + 2) - barWidth / 2;
      return `<rect class="overview-bar${style}" rx="2" x="${barX}" y="${y}" width="${barWidth}" height="${base - y}"/>`;
    }).join('');
    if (currency) {
      const { y } = points[0][index];
      const tooltipWidth = Math.max(82, values[0].length * 9 + 22);
      const tooltipX = Math.min(width - tooltipWidth / 2, Math.max(tooltipWidth / 2, x));
      svg += `<g class="overview-income-day${index === peak ? ' is-peak' : ''}" tabindex="${index === peak ? 0 : -1}"
        aria-label="${esc(counts)}" onkeydown="moveDonationFocus(event, this)">
        <rect class="overview-income-hit" x="${x - slot / 2}" y="${top}" width="${slot}" height="${plotHeight + 12}"/>
        <g class="overview-income-tooltip" aria-hidden="true">
          <line class="overview-income-guide" x1="${x}" x2="${x}" y1="${y}" y2="${base}"/>
          ${marks}
          <rect x="${tooltipX - tooltipWidth / 2}" y="${y - 37}" width="${tooltipWidth}" height="28" rx="6"/>
          <text x="${tooltipX}" y="${y - 18}" text-anchor="middle">${esc(values[0])}</text>
        </g>
      </g>`;
    } else {
      svg += `<g><title>${esc(counts)}</title>${marks}</g>`;
    }
    if (index % labelStep === 0) svg += `<text x="${x}" y="${height - 8}" text-anchor="middle">${esc(dateLabel)}</text>`;
  });

  return `<div class="overview-chart-plot"><svg viewBox="0 0 ${width} ${height}" role="img" aria-label="${label}" aria-describedby="overview-${id}-data">${svg}</svg></div>
    <p class="overview-visually-hidden" id="overview-${id}-data">${esc(dailyValues.join('. '))}</p>`;
}

function overviewModeSplit(activity, updating) {
  const upload = activity.reduce((sum, day) => sum + day.media_upload, 0);
  const sign = activity.reduce((sum, day) => sum + day.sign_to_text - day.media_upload, 0);
  const text = activity.reduce((sum, day) => sum + day.text_to_sign, 0);
  const total = sign + text + upload;
  const share = value => (value / total * 100).toFixed(1) + '%';
  let split = '<p class="overview-empty">No translations to compare yet.</p>';
  if (updating) {
    split = '<p class="overview-empty" role="status">Loading translation split…</p>';
  } else if (total) {
    const signShare = sign / total * 100;
    const textShare = (sign + text) / total * 100;
    split = `<div class="overview-mode">
      <div class="overview-mode-pie" style="--overview-sign-share:${signShare}%;--overview-text-share:${textShare}%" aria-hidden="true"></div>
      <ul class="overview-list overview-mode-list">
        <li><span><i class="overview-mode-swatch" aria-hidden="true"></i>Sign to Text</span><strong>${overviewNumber(sign)} · ${share(sign)}</strong></li>
        <li><span><i class="overview-mode-swatch warm" aria-hidden="true"></i>Text to Sign</span><strong>${overviewNumber(text)} · ${share(text)}</strong></li>
        <li><span><i class="overview-mode-swatch media" aria-hidden="true"></i>Media upload</span><strong>${overviewNumber(upload)} · ${share(upload)}</strong></li>
      </ul>
    </div>`;
  }
  return `<section class="card overview-panel">${overviewPanelHeading('Mode split', 'Share of translations by direction')}${split}</section>`;
}

function selectOverviewInboxTab(tab) {
  overviewState.inboxTab = tab.dataset.kind;
  for (const option of tab.parentElement.querySelectorAll('[role="tab"]')) {
    const selected = option === tab;
    option.setAttribute('aria-selected', String(selected));
    option.tabIndex = selected ? 0 : -1;
    document.getElementById(option.getAttribute('aria-controls')).hidden = !selected;
  }
}

function moveOverviewInboxTab(event) {
  const tabs = [...event.currentTarget.querySelectorAll('[role="tab"]')];
  const current = tabs.indexOf(event.target);
  let next;
  switch (event.key) {
    case 'ArrowLeft': next = (current + tabs.length - 1) % tabs.length; break;
    case 'ArrowRight': next = (current + 1) % tabs.length; break;
    case 'Home': next = 0; break;
    case 'End': next = tabs.length - 1; break;
    default: return;
  }
  event.preventDefault();
  selectOverviewInboxTab(tabs[next]);
  tabs[next].focus();
}

function overviewInbox(feedback, messages) {
  const groups = [
    { kind: 'feedback', title: 'Feedback', items: feedback, empty: 'No feedback yet.' },
    { kind: 'contact', title: 'Messages', items: messages, empty: 'No contact messages yet.' }
  ];
  return `<section class="card overview-panel overview-inbox" aria-label="Feedback and messages">
    <div class="overview-inbox-tabs" role="tablist" aria-label="Feedback and messages" onkeydown="moveOverviewInboxTab(event)">
      ${groups.map(({ kind, title }) => `<button type="button" id="overview-tab-${kind}" role="tab" data-kind="${kind}"
        aria-controls="overview-inbox-${kind}" aria-selected="${overviewState.inboxTab === kind}"
        tabindex="${overviewState.inboxTab === kind ? 0 : -1}" onclick="selectOverviewInboxTab(this)">${title}</button>`).join('')}
    </div>
    ${groups.map(overviewInboxPanel).join('')}
  </section>`;
}

function overviewInboxPanel({ kind, items, empty }) {
  const isFeedback = kind === 'feedback';
  const rows = items.map(row => {
    const pending = row.status === 'pending' || row.status === 'new';
    const label = pending ? 'Pending' : row.status === 'answered' ? 'View reply' : 'Open';
    const item = isFeedback ? 'feedback' : 'message';
    const action = Number.isSafeInteger(row.id) && row.id > 0
      ? `<a class="overview-inbox-action${pending ? ' overview-pending' : ''}"
          href="/admin-dashboard/feedback.html?kind=${kind}&amp;feedback=${row.id}"
          aria-label="${label}: ${item} from ${esc(row.user)}">${label}${icon('arrow')}</a>`
      : `<span class="badge neutral">${esc(pending ? 'Pending' : row.status)}</span>`;
    return `<li>
      <div>
        <strong>${esc(row.user)}${isFeedback && row.rating > 0 ? ` <span class="overview-muted">· ${esc(row.rating)}/5</span>` : ''}</strong>
        <small>${esc(row.subject || row.message || 'No message')}</small>
      </div>
      ${action}
    </li>`;
  });
  return `<div class="overview-inbox-panel" id="overview-inbox-${kind}" role="tabpanel"
    aria-labelledby="overview-tab-${kind}"${rows.length ? '' : ' tabindex="0"'}${overviewState.inboxTab === kind ? '' : ' hidden'}>
    ${rows.length ? `<ul class="overview-list overview-notes">${rows.join('')}</ul>` :
      `<p class="overview-empty">${empty}</p>`}
  </div>`;
}
