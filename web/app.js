const state = { metrics: null, users: [], categories: [], selectedInterests: new Set(['Audio', 'Computing']), currentRecommendations: [] };
const $ = selector => document.querySelector(selector);
const $$ = selector => [...document.querySelectorAll(selector)];
const pct = value => `${(Number(value) * 100).toFixed(1)}%`;
const num = value => Number(value).toLocaleString();

function toast(message, error = false) {
  const node = $('#toast'); node.textContent = message; node.className = error ? 'show error' : 'show';
  clearTimeout(node.timer); node.timer = setTimeout(() => node.className = '', 2800);
}
function openTab(id) {
  $$('.tab-panel').forEach(panel => panel.classList.toggle('active', panel.id === id));
  $$('.nav-button').forEach(button => button.classList.toggle('active', button.dataset.tab === id));
  window.scrollTo({ top: 0, behavior: 'smooth' });
}
$$('.nav-button').forEach(button => button.addEventListener('click', () => openTab(button.dataset.tab)));
$$('[data-jump]').forEach(button => button.addEventListener('click', () => openTab(button.dataset.jump)));

function renderMetrics(data) {
  state.metrics = data; const primary = data.primary;
  $('#metric-hit').textContent = pct(primary.hit_rate_at_10);
  $('#metric-ndcg').textContent = Number(primary.ndcg_at_10).toFixed(3);
  $('#metric-coverage').textContent = pct(primary.catalog_coverage_at_10);
  $('#metric-events').textContent = num(data.dataset.interactions);
  $('#metric-users').textContent = num(data.dataset.users);
  $('#dataset-label').textContent = data.dataset.is_simulated
    ? `SIMULATED SOFTWARE VALIDATION · ${num(data.dataset.interactions)} EVENTS · NO BUSINESS-PERFORMANCE CLAIM`
    : `${data.dataset.name} · MEASURED BEHAVIOURAL EVIDENCE`;
  $('#leaderboard-body').innerHTML = data.leaderboard.map((row, index) => `<tr><td>0${index + 1}</td><td><strong>${row.strategy}</strong></td><td>${pct(row.hit_rate_at_10)}</td><td>${Number(row.ndcg_at_10).toFixed(3)}</td><td>${pct(row.catalog_coverage_at_10)}</td><td>${Number(row.novelty_at_10).toFixed(2)} bits</td></tr>`).join('');
  const totalEvents = Math.max(...data.event_mix.map(row => row.count));
  $('#event-mix').innerHTML = data.event_mix.map(row => `<div class="bar-row"><label>${row.event_type}</label><div><i style="width:${row.count / totalEvents * 100}%"></i></div><output>${num(row.count)}</output></div>`).join('');
  $('#catalog-count').textContent = `${num(data.dataset.items)} ITEMS`;
  $('#category-cloud').innerHTML = data.category_mix.map(row => `<span>${row.category}<b>${row.items}</b></span>`).join('');
}

function renderUsers(payload) {
  state.users = payload.users;
  $('#user-select').innerHTML = `<option value="">Anonymous visitor</option>` + payload.users.map(user => `<option value="${user.user_id}" ${user.user_id === 'USR-0001' ? 'selected' : ''}>${user.user_id} · ${user.top_categories.slice(0, 2).join(' + ')}</option>`).join('');
}
function renderCatalog(payload) {
  state.categories = payload.categories;
  $('#interest-chips').innerHTML = payload.categories.map(row => `<button type="button" class="interest ${state.selectedInterests.has(row.category) ? 'active' : ''}" data-interest="${row.category}">${row.category}</button>`).join('');
  $$('.interest').forEach(button => button.addEventListener('click', () => { const value = button.dataset.interest; state.selectedInterests.has(value) ? state.selectedInterests.delete(value) : state.selectedInterests.add(value); button.classList.toggle('active'); }));
}

function cardTemplate(item, compact = false) {
  return `<article class="product-card ${compact ? 'compact' : ''}" data-item="${item.item_id}"><div class="product-visual category-${item.category.toLowerCase()}"><span>${item.category.slice(0, 2).toUpperCase()}</span><b>#${String(item.rank).padStart(2, '0')}</b></div><div class="product-copy"><div class="product-top"><small>${item.category} · ${item.item_id}</small><strong>${Math.round(item.score * 100)}<sup>rank</sup></strong></div><h3>${item.title}</h3><p>${item.explanation}</p>${compact ? '' : `<div class="signal-row"><span>CF <b>${Math.round(item.signals.collaborative * 100)}</b></span><span>SEM <b>${Math.round(item.signals.content * 100)}</b></span><span>TREND <b>${Math.round(item.signals.popularity * 100)}</b></span></div><div class="card-actions"><button data-similar="${item.item_id}">Find similar</button><button data-feedback="like" data-item="${item.item_id}">Like ♡</button><button data-feedback="not_interested" data-item="${item.item_id}">Not for me ×</button></div>`}</div></article>`;
}

async function fetchRecommendations({ hero = false } = {}) {
  const userSelector = $('#user-select');
  const userId = userSelector ? userSelector.value : 'USR-0001';
  const strategy = $('#strategy-select')?.value || 'hybrid';
  const interests = [...state.selectedInterests].join(',');
  const query = new URLSearchParams({ strategy, limit: hero ? 4 : 9 });
  if (userId) query.set('user_id', userId); else query.set('interests', interests);
  const response = await fetch(`/api/recommendations?${query}`); const data = await response.json();
  if (!response.ok) throw new Error(data.detail || 'Recommendation request failed');
  state.currentRecommendations = data.recommendations;
  if (hero) {
    $('#hero-user').textContent = data.user_id || 'NEW VISITOR';
    $('#hero-rankings').innerHTML = data.recommendations.map(item => `<div><span>${String(item.rank).padStart(2, '0')}</span><i>${item.category.slice(0, 2).toUpperCase()}</i><p><strong>${item.title}</strong><small>${item.explanation}</small></p><b>${Math.round(item.score * 100)}</b></div>`).join('');
  } else {
    $('#serving-mode').textContent = data.mode.replace('_', ' ').toUpperCase();
    const profile = state.users.find(user => user.user_id === data.user_id);
    $('#profile-summary').textContent = profile ? `${profile.interactions} events · preference core: ${profile.top_categories.join(', ')}` : `Anonymous interests: ${data.interests.join(', ') || 'popular discovery'}`;
    $('#export-link').href = `/api/export/recommendations?user_id=${data.user_id || 'USR-0001'}`;
    $('#recommendation-grid').innerHTML = data.recommendations.map(item => cardTemplate(item)).join('');
    wireCardActions();
  }
}

function wireCardActions() {
  $$('[data-feedback]').forEach(button => button.addEventListener('click', async () => {
    const userId = $('#user-select').value || 'anonymous';
    const response = await fetch('/api/feedback', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ user_id: userId, item_id: button.dataset.item, event_type: button.dataset.feedback }) });
    if (!response.ok) return toast('Feedback could not be applied', true);
    toast('Feedback accepted · session reranked'); await fetchRecommendations();
  }));
  $$('[data-similar]').forEach(button => button.addEventListener('click', () => showSimilar(button.dataset.similar)));
}
async function showSimilar(itemId) {
  const response = await fetch(`/api/similar/${itemId}`); const data = await response.json();
  const source = state.currentRecommendations.find(item => item.item_id === itemId);
  $('#similar-title').textContent = `Items semantically close to ${source?.title || itemId}`;
  $('#similar-grid').innerHTML = data.similar_items.map(item => `<div><span>${item.category.slice(0, 2).toUpperCase()}</span><p><strong>${item.title}</strong><small>${item.category} · similarity ${(item.similarity * 100).toFixed(0)}%</small></p></div>`).join('');
  $('#similar-panel').classList.add('visible'); $('#similar-panel').scrollIntoView({ behavior: 'smooth', block: 'center' });
}
$('#close-similar').addEventListener('click', () => $('#similar-panel').classList.remove('visible'));
$('#generate-button').addEventListener('click', async () => { $('#generate-button').disabled = true; $('#generate-button').textContent = 'Ranking…'; try { await fetchRecommendations(); toast('Fresh recommendation slate generated'); } catch (error) { toast(error.message, true); } finally { $('#generate-button').disabled = false; $('#generate-button').innerHTML = 'Generate slate <b>→</b>'; } });
$('#user-select').addEventListener('change', fetchRecommendations);
$('#strategy-select').addEventListener('change', fetchRecommendations);

async function loadActivity() {
  const response = await fetch('/api/activity?limit=6'); const data = await response.json();
  const verbs = { view: 'viewed', favorite: 'saved', cart: 'added', purchase: 'purchased', dismiss: 'dismissed' };
  $('#activity-feed').innerHTML = data.events.map(event => `<div><i>${event.event_type.slice(0, 1).toUpperCase()}</i><p><strong>${event.user_id}</strong> ${verbs[event.event_type] || event.event_type} <b>${event.title}</b><small>${event.category}</small></p></div>`).join('');
}
async function boot() {
  try {
    const [health, metrics, users, catalog] = await Promise.all(['/api/health', '/api/metrics', '/api/users?limit=80', '/api/catalog'].map(url => fetch(url).then(response => response.json())));
    $('#model-state').textContent = health.status.toUpperCase(); renderMetrics(metrics); renderUsers(users); renderCatalog(catalog);
    await Promise.all([fetchRecommendations({ hero: true }), fetchRecommendations(), loadActivity()]);
  } catch (error) { $('#model-state').textContent = 'SETUP REQUIRED'; toast(`${error.message}. Run ./scripts/reproduce.sh`, true); }
}
boot();
