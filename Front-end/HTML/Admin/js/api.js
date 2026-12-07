/* Public settings only: never put passwords, API secrets, or tokens in this file. */
window.SignrestAPI = (() => {
  const baseUrl = (window.SIGNREST_API_CONFIG?.baseUrl || '/api/admin').replace(/\/$/, '');
  async function get(path, params, signal) {
    if (!['http:', 'https:'].includes(location.protocol)) throw new Error('Open this page through an HTTP or HTTPS server.');
    const url = new URL(baseUrl + path, location.origin);
    Object.entries(params || {}).forEach(([key, value]) => { if (value !== undefined && value !== null && value !== '') url.searchParams.set(key, String(value)); });
    const response = await fetch(url, { credentials: 'include', headers: { Accept: 'application/json' }, signal, cache: 'no-store' });
    if (response.status === 401) throw new Error('Please sign in through your application, then retry.');
    if (response.status === 403) throw new Error('An administrator account is required to view these records.');
    if (!response.ok) throw new Error('The server could not load these records. Please retry.');
    if (!(response.headers.get('content-type') || '').includes('application/json')) throw new Error('The backend endpoint is not connected yet.');
    return response.json();
  }
  async function send(path, method, body) {
    if (!['http:', 'https:'].includes(location.protocol)) throw new Error('Open this page through an HTTP or HTTPS server.');
    const headers = { Accept: 'application/json', 'Content-Type': 'application/json', 'X-Signrest-Request': 'admin' };
    if (window.SIGNREST_API_CONFIG?.csrfToken) headers['X-CSRF-Token'] = window.SIGNREST_API_CONFIG.csrfToken;
    const response = await fetch(new URL(baseUrl + path, location.origin), { method, credentials: 'include', headers, body: body ? JSON.stringify(body) : undefined });
    if (response.status === 401) throw new Error('Please sign in through your application, then retry.');
    if (response.status === 403) throw new Error('Your application did not authorize this change. Please check your administrator session.');
    if (!response.ok) {
      let message = '';
      try { const data = await response.json(); message = data.detail || data.message || ''; } catch (_) {}
      throw new Error(message || 'The server could not complete this request. Please retry.');
    }
    if (response.status === 204) return null;
    if (!(response.headers.get('content-type') || '').includes('application/json')) throw new Error('The backend endpoint is not connected yet.');
    return response.json();
  }
  function percentage(value) {
    if (value === null || value === undefined) return null;
    const number = Number(value);
    if (!Number.isFinite(number) || number < 0 || number > 100) throw new Error('The server returned an invalid percentage.');
    return number;
  }
  function integerCount(value) {
    if (typeof value !== 'number' && typeof value !== 'string') return null;
    if (typeof value === 'string' && !value.trim()) return null;
    const number = Number(value);
    return Number.isSafeInteger(number) && number >= 0 ? number : null;
  }
  function normalizeLog(row) {
    if (row.translation_id === undefined || typeof row.model !== 'string') throw new Error('The server returned an invalid translation record.');
    return {
      id: String(row.translation_id), user: row.user_name || 'Unknown user', modelKey: row.model_key || null,
      mode: row.model, source: row.source || '—', output: row.predicted_text ?? '—',
      confidence: percentage(row.confidence_score), low: Boolean(row.is_low_confidence), createdAt: row.created_at
    };
  }
  function normalizeModel(row) {
    if (typeof row.model_key !== 'string' || typeof row.display_name !== 'string') throw new Error('The server returned an invalid model registry.');
    return { key: row.model_key, name: row.display_name, inputType: row.input_type, version: row.version_tag };
  }
  function normalizeMaterial(row) {
    if (!Number.isInteger(row.material_id) || typeof row.sign_label !== 'string' || typeof row.category !== 'string') throw new Error('The server returned an invalid material record.');
    return { id: row.material_id, label: row.sign_label, category: row.category, image: row.image_url || null, explanation: row.explanation || '', createdAt: row.created_at };
  }
  async function mutateMaterial(method, id, body) {
    if (!['http:', 'https:'].includes(location.protocol)) throw new Error('Open this page through an HTTP or HTTPS server.');
    const headers = { Accept: 'application/json', 'Content-Type': 'application/json', 'X-Signrest-Request': 'admin' };
    if (window.SIGNREST_API_CONFIG?.csrfToken) headers['X-CSRF-Token'] = window.SIGNREST_API_CONFIG.csrfToken;
    const response = await fetch(new URL(baseUrl + '/materials' + (id == null ? '' : '/' + encodeURIComponent(id)), location.origin), { method, credentials: 'include', headers, body: body ? JSON.stringify(body) : undefined });
    if (response.status === 401) throw new Error('Please sign in through your application, then retry.');
    if (response.status === 403) throw new Error('Your application did not authorize this change. Please check your administrator session.');
    if (response.status === 409) throw new Error('This material is in use or has changed. Refresh the library and try again.');
    if (!response.ok) throw new Error('The material could not be saved. Check the fields and try again.');
    if (response.status === 204) return;
    if (!(response.headers.get('content-type') || '').includes('application/json')) throw new Error('The backend endpoint is not connected yet.');
    const data = await response.json();
    return normalizeMaterial(data.item);
  }
  function count(value) { if (!Number.isInteger(value) || value < 0) throw new Error('The server returned an invalid overview response.'); return value; }
  function normalizeOverviewMessage(row) {
    return {
      id: row.feedback_id, user: row.user_name || 'Unknown user', rating: Number(row.rating_score) || 0,
      subject: row.subject, message: row.message, status: row.status || 'pending'
    };
  }
  return {
    normalizeLog,
    async overview(params, signal) {
      const d = await get('/overview', params, signal);
      if (!d || !d.totals || !Array.isArray(d.activity) || !Array.isArray(d.donation_income) ||
          !Array.isArray(d.recent_feedback) || !Array.isArray(d.recent_messages)) {
        throw new Error('The server returned an invalid overview response.');
      }
      return {
        admin_name: typeof d.admin_name === 'string' ? d.admin_name : '',
        totals: { users: count(d.totals.users), translations: count(d.totals.translations), active_sessions: count(d.totals.active_sessions), pending_feedback: count(d.totals.pending_feedback) },
        activity: d.activity.map(a => ({ date: a.date, sign_to_text: count(a.sign_to_text), text_to_sign: count(a.text_to_sign) })),
        donation_income: d.donation_income.map(day => ({
          date: day.date, stripe_usd_minor: count(day.stripe_usd_minor),
          mmk_minor: count(day.mmk_minor), confirmed: count(day.confirmed)
        })),
        recent_feedback: d.recent_feedback.map(normalizeOverviewMessage),
        recent_messages: d.recent_messages.map(normalizeOverviewMessage)
      };
    },
    async materials(params, signal) {
      const data = await get('/materials', params, signal);
      if (!Array.isArray(data.items) || !Number.isInteger(data.total) || data.total < 0 || !Array.isArray(data.categories) || data.categories.some(c => typeof c !== 'string' || !c)) throw new Error('The server returned an invalid materials response.');
      return { items: data.items.map(normalizeMaterial), total: data.total, categories: data.categories };
    },
    createMaterial: body => mutateMaterial('POST', null, body),
    updateMaterial: (id, body) => mutateMaterial('PATCH', id, body),
    deleteMaterial: id => mutateMaterial('DELETE', id),
    async models(signal) {
      const data = await get('/ai/models', {}, signal);
      if (!Array.isArray(data.items)) throw new Error('The server returned an invalid model registry.');
      return data.items.map(normalizeModel);
    },
    async evaluations(signal) {
      const data = await get('/ai/evaluations', {}, signal);
      if (!Array.isArray(data.items)) throw new Error('The server returned an invalid evaluation response.');
      return data.items.map(row => ({
        key: row.model_key, name: row.display_name, version: row.model_version || row.version_tag,
        protocol: row.eval_protocol || '', samples: row.total_samples, correct: row.correct_predictions,
        accuracy: percentage(row.accuracy_percentage), evaluatedAt: row.evaluated_at, evaluated: Boolean(row.evaluated)
      }));
    },
    async predictionLogs(params, signal) {
      const data = await get('/ai/prediction-logs', params, signal);
      const total = integerCount(data.total);
      const lowConfidenceTotal = integerCount(data.low_confidence_count);
      if (!Array.isArray(data.items) || total === null || lowConfidenceTotal === null) throw new Error('The server returned an invalid prediction log response.');
      return { items: data.items.map(normalizeLog), total, lowConfidenceTotal };
    },
    async predictionLog(id, signal) {
      const data = await get('/ai/prediction-logs/' + encodeURIComponent(id), {}, signal);
      if (!data.item || data.item.translation_id === undefined) throw new Error('The server returned an invalid prediction detail.');
      return data.item;
    },
    flagPrediction: (id, body) => send('/ai/prediction-logs/' + encodeURIComponent(id) + '/feedback', 'POST', body)
  };
})();
