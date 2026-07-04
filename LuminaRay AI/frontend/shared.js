/* ── LuminaRay AI — Shared Utilities ─────────────────────────────────── */

const API = window.LR_API ?? 'http://localhost:8000';

/* ── Theme ── */
function initTheme() {
  const saved = localStorage.getItem('lr_theme');
  if (saved === 'dark') {
    document.documentElement.setAttribute('data-theme', 'dark');
  } else {
    document.documentElement.removeAttribute('data-theme');
  }
}

/* Single definition — no wrapper; _syncThemeToggle() is a no-op until sidebar inits */
function toggleTheme() {
  const isDark = document.documentElement.getAttribute('data-theme') === 'dark';
  if (isDark) {
    document.documentElement.removeAttribute('data-theme');
    localStorage.setItem('lr_theme', 'light');
  } else {
    document.documentElement.setAttribute('data-theme', 'dark');
    localStorage.setItem('lr_theme', 'dark');
  }
  _syncThemeToggle();   /* keeps sidebar icon in sync; safe before sidebar exists */
}

/* Run immediately so pages never flash the wrong theme */
initTheme();

/* ── Language / RTL ── */
function applyLanguage(lang) {
  const html = document.documentElement;
  if (lang === 'ar') {
    html.setAttribute('lang', 'ar');
    html.setAttribute('dir', 'rtl');
  } else {
    html.setAttribute('lang', 'en');
    html.removeAttribute('dir');
  }
}

function initLanguage() {
  try {
    const prefs = JSON.parse(localStorage.getItem('lr_prefs') || '{}');
    applyLanguage(prefs.language || 'en');
  } catch { /* ignore parse errors */ }
}

/* Run immediately so pages never flash the wrong direction */
initLanguage();

/* ── Auth ── */
function getToken() { return localStorage.getItem('lr_token'); }
function getUser()  { try { return JSON.parse(localStorage.getItem('lr_user') || '{}'); } catch { return {}; } }

function logout() {
  const token = getToken();
  localStorage.removeItem('lr_token');
  localStorage.removeItem('lr_user');
  // Invalidate server-side token (fire-and-forget — don't wait)
  if (token) {
    fetch(`${API}/auth/logout`, {
      method: 'POST',
      headers: { Authorization: `Bearer ${token}` }
    }).catch(() => {});
  }
  window.location.href = 'login.html';
}

function requireAuth() {
  if (!getToken()) { window.location.href = 'login.html'; return false; }
  return true;
}

/* ── Toast ── */
let _toastTimer = null;

function showToast(msg, type = 'info') {
  let el = document.getElementById('lr-toast');
  if (!el) {
    el = document.createElement('div');
    el.id = 'lr-toast';
    el.className = 'lr-toast';
    document.body.appendChild(el);
  }
  el.dataset.type = type;
  el.textContent = msg;

  clearTimeout(_toastTimer);
  el.classList.remove('show');
  requestAnimationFrame(() => {
    requestAnimationFrame(() => {
      el.classList.add('show');
      _toastTimer = setTimeout(() => el.classList.remove('show'), 3400);
    });
  });
}

/* ── Sidebar HTML template ── */
const NAV_ITEMS = [
  { page: 'dashboard', href: 'dashboard.html', label: 'Dashboard',
    icon: '<path stroke-linecap="round" stroke-linejoin="round" stroke-width="1.75" d="M3 12l2-2m0 0l7-7 7 7M5 10v10a1 1 0 001 1h3m10-11l2 2m-2-2v10a1 1 0 01-1 1h-3m-6 0a1 1 0 001-1v-4a1 1 0 011-1h2a1 1 0 011 1v4a1 1 0 001 1m-6 0h6"/>' },
  { page: 'analysis',  href: 'analysis.html',  label: 'New Analysis',
    icon: '<path stroke-linecap="round" stroke-linejoin="round" stroke-width="1.75" d="M12 9v3m0 0v3m0-3h3m-3 0H9m12 0a9 9 0 11-18 0 9 9 0 0118 0z"/>' },
  { page: 'history',   href: 'history.html',   label: 'History',
    icon: '<path stroke-linecap="round" stroke-linejoin="round" stroke-width="1.75" d="M12 8v4l3 3m6-3a9 9 0 11-18 0 9 9 0 0118 0z"/>' },
  { page: 'settings',  href: 'settings.html',  label: 'Settings',
    icon: '<path stroke-linecap="round" stroke-linejoin="round" stroke-width="1.75" d="M10.325 4.317c.426-1.756 2.924-1.756 3.35 0a1.724 1.724 0 002.573 1.066c1.543-.94 3.31.826 2.37 2.37a1.724 1.724 0 001.065 2.572c1.756.426 1.756 2.924 0 3.35a1.724 1.724 0 00-1.066 2.573c.94 1.543-.826 3.31-2.37 2.37a1.724 1.724 0 00-2.572 1.065c-.426 1.756-2.924 1.756-3.35 0a1.724 1.724 0 00-2.573-1.066c-1.543.94-3.31-.826-2.37-2.37a1.724 1.724 0 00-1.065-2.572c-1.756-.426-1.756-2.924 0-3.35a1.724 1.724 0 001.066-2.573c-.94-1.543.826-3.31 2.37-2.37.996.608 2.296.07 2.572-1.065z"/><path stroke-linecap="round" stroke-linejoin="round" stroke-width="1.75" d="M15 12a3 3 0 11-6 0 3 3 0 016 0z"/>' },
];

function _svgIcon(paths, size = '1rem') {
  return `<svg style="width:${size};height:${size};flex-shrink:0" fill="none" stroke="currentColor" viewBox="0 0 24 24">${paths}</svg>`;
}

function buildSidebar(activePage) {
  const user = getUser();
  const initial = (user.username || 'U')[0].toUpperCase();
  const navLinks = NAV_ITEMS.map(n =>
    `<a href="${n.href}" class="lr-nav-link${n.page === activePage ? ' active' : ''}" data-page="${n.page}">
      ${_svgIcon(n.icon)}
      <span>${n.label}</span>
    </a>`
  ).join('');

  const sunIcon  = `<path stroke-linecap="round" stroke-linejoin="round" stroke-width="1.75" d="M12 3v1m0 16v1m9-9h-1M4 12H3m3.343-5.657L5.636 5.636m12.728 12.728l-.707.707M5.636 18.364l.707-.707m12.021-12.021l.707-.707M12 7a5 5 0 110 10A5 5 0 0112 7z"/>`;
  const moonIcon = `<path stroke-linecap="round" stroke-linejoin="round" stroke-width="1.75" d="M20.354 15.354A9 9 0 018.646 3.646 9.003 9.003 0 0012 21a9.003 9.003 0 008.354-5.646z"/>`;
  const logoutIcon = `<path stroke-linecap="round" stroke-linejoin="round" stroke-width="1.75" d="M17 16l4-4m0 0l-4-4m4 4H7m6 4v1a3 3 0 01-3 3H6a3 3 0 01-3-3V7a3 3 0 013-3h4a3 3 0 013 3v1"/>`;

  return `
<aside id="lr-sidebar" class="lr-sidebar" role="navigation" aria-label="Main navigation">
  <div class="lr-sidebar-logo">
    <div class="lr-logo-mark">
      <svg style="width:1.05rem;height:1.05rem" viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-linecap="round">
        <circle cx="11" cy="13" r="6" stroke-width="1.9"/>
        <circle cx="11" cy="13" r="2" fill="#fff" stroke="none"/>
        <path d="M15.6 8.4 L 19.6 4.4" stroke-width="2"/>
        <path d="M17.4 11.3 L 21.4 10.2" stroke-width="1.7" opacity="0.6"/>
        <path d="M13.7 6.6 L 14.8 2.6" stroke-width="1.7" opacity="0.6"/>
      </svg>
    </div>
    <span class="lr-logo-text">LuminaRay <span class="lr-ai">AI</span></span>
  </div>

  <nav class="lr-nav">${navLinks}</nav>

  <div class="lr-sidebar-footer">
    <div class="lr-theme-row">
      <div style="display:flex;align-items:center;gap:0.5rem">
        <span id="sb-theme-icon" style="color:var(--text-tertiary);display:flex">
          ${_svgIcon(sunIcon, '0.875rem')}
        </span>
        <span style="font-size:0.75rem;color:var(--text-tertiary);font-weight:500">Theme</span>
      </div>
      <button class="lr-theme-toggle" id="sb-theme-toggle" onclick="toggleTheme()" aria-label="Toggle dark mode">
        <div class="lr-theme-toggle-track">
          <div class="lr-theme-toggle-thumb"></div>
        </div>
      </button>
    </div>

    <div class="lr-user-row">
      <div class="lr-avatar">
        <span class="lr-avatar-initial" id="sb-initial">${initial}</span>
      </div>
      <div style="flex:1;min-width:0">
        <p id="sb-name" style="font-size:0.875rem;font-weight:500;color:var(--text-primary);white-space:nowrap;overflow:hidden;text-overflow:ellipsis">${user.username || 'User'}</p>
        <p style="font-size:0.75rem;color:var(--text-tertiary)">Radiology</p>
      </div>
    </div>

    <button onclick="logout()" class="lr-nav-link" style="width:100%">
      ${_svgIcon(logoutIcon)}
      <span>Sign Out</span>
    </button>
  </div>
</aside>

<div id="lr-overlay" class="lr-overlay" onclick="closeSidebar()" aria-hidden="true"></div>`;
}

function initSidebar(activePage) {
  document.body.insertAdjacentHTML('afterbegin', buildSidebar(activePage));
  _syncThemeToggle();
}

function _syncThemeToggle() {
  const btn  = document.getElementById('sb-theme-toggle');
  const icon = document.getElementById('sb-theme-icon');
  if (!btn) return;
  const isDark = document.documentElement.getAttribute('data-theme') === 'dark';
  btn.setAttribute('aria-pressed', isDark ? 'true' : 'false');
  const moonIcon = `<path stroke-linecap="round" stroke-linejoin="round" stroke-width="1.75" d="M20.354 15.354A9 9 0 018.646 3.646 9.003 9.003 0 0012 21a9.003 9.003 0 008.354-5.646z"/>`;
  const sunIcon  = `<path stroke-linecap="round" stroke-linejoin="round" stroke-width="1.75" d="M12 3v1m0 16v1m9-9h-1M4 12H3m3.343-5.657L5.636 5.636m12.728 12.728l-.707.707M5.636 18.364l.707-.707m12.021-12.021l.707-.707M12 7a5 5 0 110 10A5 5 0 0112 7z"/>`;
  if (icon) icon.innerHTML = _svgIcon(isDark ? moonIcon : sunIcon, '0.875rem');
}

/* _syncThemeToggle() is already called inside toggleTheme() above — no patch needed */

function openSidebar() {
  document.getElementById('lr-sidebar')?.classList.add('open');
  document.getElementById('lr-overlay')?.classList.add('show');
  document.body.style.overflow = 'hidden';
}

function closeSidebar() {
  document.getElementById('lr-sidebar')?.classList.remove('open');
  document.getElementById('lr-overlay')?.classList.remove('show');
  document.body.style.overflow = '';
}

function toggleSidebar() {
  const open = document.getElementById('lr-sidebar')?.classList.contains('open');
  open ? closeSidebar() : openSidebar();
}

const _sidebarOpenStyle = document.createElement('style');
_sidebarOpenStyle.textContent = `
  @media (max-width: 1023px) {
    .lr-sidebar.open { transform: translateX(0) !important; }
  }
`;
document.head.appendChild(_sidebarOpenStyle);

/* ── Scroll reveal (IntersectionObserver) ── */
function initReveal() {
  if (!('IntersectionObserver' in window)) {
    document.querySelectorAll('.reveal').forEach(el => el.classList.add('visible'));
    return;
  }
  const io = new IntersectionObserver((entries) => {
    entries.forEach(e => { if (e.isIntersecting) { e.target.classList.add('visible'); io.unobserve(e.target); } });
  }, { threshold: 0.1, rootMargin: '0px 0px -40px 0px' });
  document.querySelectorAll('.reveal').forEach(el => io.observe(el));
}

/* ── Risk badge mapping ── */
const RISK_MAP = {
  'Routine':          { cls: 'badge-routine',  color: 'var(--risk-routine)'  },
  'Low':              { cls: 'badge-low',      color: 'var(--risk-low)'      },
  'Moderate':         { cls: 'badge-moderate', color: 'var(--risk-moderate)' },
  'Moderate to High': { cls: 'badge-modhigh',  color: 'var(--risk-modhigh)'  },
  'High':             { cls: 'badge-high',     color: 'var(--risk-high)'     },
  'Critical':         { cls: 'badge-critical', color: 'var(--risk-critical)' },
};

function riskBadge(level) {
  const r = RISK_MAP[level] ?? RISK_MAP['Routine'];
  return `<span class="badge ${r.cls}">${level}</span>`;
}

function riskColor(level) {
  const r = RISK_MAP[level] ?? RISK_MAP['Routine'];
  /* resolve CSS variable at call time so it respects active theme */
  return getComputedStyle(document.documentElement).getPropertyValue(r.color.slice(4, -1).trim()) || r.color;
}

/* ── Format date ── */
function fmtDate(ts) {
  const d = new Date(ts || Date.now());
  return d.toLocaleDateString('en-US', { month: 'short', day: 'numeric', year: 'numeric' });
}

function fmtDateShort(ts) {
  const d = new Date(ts || Date.now());
  return d.toLocaleDateString('en-US', { month: 'short', day: 'numeric' });
}

/* ── Escape HTML ── */
function escapeHtml(s) {
  return String(s)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

/* Canonical "No Finding" check — case-insensitive and whitespace-safe.
   Use this everywhere instead of `disease_en === 'No Finding'`. */
function isNoFinding(diseaseEn) {
  return (diseaseEn ?? '').trim().toLowerCase() === 'no finding';
}

/* DOMContentLoaded helper */
function onReady(fn) {
  if (document.readyState !== 'loading') fn();
  else document.addEventListener('DOMContentLoaded', fn);
}