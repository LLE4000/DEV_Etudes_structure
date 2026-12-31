// LE JUGE DES DESSINS DE L'ÉCRAN (lot DH, étape 5, E2b) : ce que l'œil voit des TEXTES de chaque dessin SVG d'une page, mesuré
// sur ses PIXELS. Il ne sait rien de la façon dont un dessin place ses textes (rdm/placement.py, les listes locales) : la
// règle et la mesure sont deux sources (docs/site/DESSINS_ECRAN.md), comme pour les notes (tests/outils_notes/juge_dessins.py).
//
// LES FAUTES d'un dessin, tel qu'il s'affiche au format joué :
//   « touchent »  deux textes qui partagent de l'encre, ou côte à côte à moins de COTE_A_COTE (1/6 de la plus petite taille :
//                 ils se lisent comme un seul mot, « 6,00 mL2 »), ou l'un sur l'autre à moins de DESSUS (0,5 px) ;
//   « caché »     un texte dont plus de 1 − VISIBLE (15 %) de l'encre est peinte PAR-DESSUS : le fond d'une autre étiquette, un
//                 trait, un encart, un bouton de la page posé sur le dessin ;
//   « hors »      un texte dont l'encre sort du dessin (le SVG la coupe) ou de la fenêtre, sans défilement pour l'atteindre ;
//   « noyé »      un texte dont plus de NOYE (30 %) de l'encre est posée sur sa propre couleur, ou presque (un contraste sous
//                 CONTRASTE) : un nom gris sur la pointe rouge d'une flèche — rien ne le cache, et il ne se lit pas ;
//   « petit »     un texte de moins de PETIT (9 px) à l'écran — la taille du corps du texte ; ses indices suivent.
// Un DOUBLÉ (le même texte peint deux fois au même point : un halo puis le texte ; un reflet, à moins de 10 % de sa taille) est UN texte.
//
// LA MÉTHODE, en deux temps. 1) Les BOÎTES des lettres (getExtentOfChar → l'écran, getScreenCTM) disent quels textes sont
// VOISINS (à moins d'une demi-taille). 2) Les PIXELS décident : D, la scène telle quelle ; V, la même, tous ses textes teints
// en vert (là où D et V diffèrent, le texte SE VOIT) ; F, la même encore, ses textes transparents (ce qu'il y a dessous) ; S₀, S₁…, les textes SEULS (tout le reste caché, sans halo, fond
// transparent), les voisins jamais dans la même photo — l'encre réelle de chaque texte, telle que le navigateur la peint.
// Une photo se fait là où le texte est à l'écran : un dessin plus grand que sa fenêtre est lu en plusieurs fois, et un texte
// qu'une barre collante de la page couvre, ou que pâlit le bord estompé d'une boîte qui défile de côté, est relu au milieu de l'écran
// avant d'être dit caché ou noyé.
// La photo des textes seuls et celle de la scène se superposent à UN pixel près (un texte tourné, peint seul, tombe à une fraction de
// pixel de lui-même) : le cœur d'un texte se cherche à la superposition où il se voit le mieux.
//
// Une SCÈNE : les SVG d'une même feuille (.draw) — un encart posé sur le dessin principal compte avec lui —, sinon le SVG
// seul. Un SVG sans texte (une icône, un pictogramme) n'est pas une scène.
//
// Les constantes COTE_A_COTE, DESSUS et VISIBLE sont celles du juge des notes (copies NOMMÉES : tests/test_dessins_ecran.py
// les lie). Un outil : jamais chargé par une page.

const COTE_A_COTE = 1 / 6;   // (copie nommée : tests/outils_notes/juge_dessins.COTE_A_COTE)
const DESSUS = 0.5;          // px de l'écran (copie nommée : tests/outils_notes/juge_dessins.DESSUS, en points sur le papier)
const VISIBLE = 0.85;        // (copie nommée : tests/outils_notes/juge_dessins.VISIBLE)
const PETIT = 9;             // px : la plus petite taille d'un texte de dessin à l'écran
const VOISIN = 0.5;          // deux textes à moins de cette fraction de leur taille sont VOISINS (photographiés à part)
const CONTRASTE = 2;         // (rapport de luminance, WCAG) : au-dessous, la lettre se perd dans ce qu'elle recouvre
const ECHELLE = 2;           // pixels d'une photo par px de l'écran
const NOYE = 0.3;            // la part de l'encre d'un texte qui peut se perdre ainsi (un trait fin qui passe dessous)

// ------------------------------------------------------------------------------------------ dans la page : les boîtes
// chaque scène de la page (ou de ``racine``, un sélecteur) : ses textes (repère, texte, taille à l'écran, la case de chaque
// lettre), leurs voisins, et la photo (la « classe ») où chacun se photographie seul
function relever({ racine = '', voisin = 0.5 } = {}) {
  const VIS = { visibilityProperty: true, opacityProperty: true };
  // (``checkVisibility`` dit « visible » un <text> dont un <g> parent est « display: none » : l'explication qu'un éditeur garde cachée)
  const affiche = (t) => { if (!t.checkVisibility(VIS)) return false; for (let e = t; e && e !== document.body; e = e.parentElement) if (getComputedStyle(e).display === 'none') return false; return true; };
  document.querySelectorAll('[data-jd]').forEach((e) => { e.removeAttribute('data-jd'); e.removeAttribute('data-jd-k'); });
  document.querySelectorAll('[data-jd-s]').forEach((e) => e.removeAttribute('data-jd-s'));
  const hote = racine ? document.querySelector(racine) : document;
  if (!hote) return [];
  const lisible = (t) => !!t.textContent.replace(/[\s\u200b\u200c\u200d\u2060]/g, '');
  const svgs = [...hote.querySelectorAll('svg')].filter((s) => !(s.parentElement && s.parentElement.closest('svg'))
    && s.checkVisibility(VIS) && [...s.querySelectorAll('text')].some((t) => lisible(t) && affiche(t)));
  const parScene = new Map();
  for (const s of svgs) {
    const f = s.closest('.draw') || s;
    if (!parScene.has(f)) parScene.set(f, []);
    parScene.get(f).push(s);
  }
  const scenes = [];
  let n = 0;
  [...parScene.entries()].forEach(([feuille, liste], ks) => {
    feuille.setAttribute('data-jd-s', String(ks));
    const textes = [];
    for (const svg of liste) {
      for (const t of svg.querySelectorAll('text')) {
        if (!lisible(t) || !affiche(t)) continue;
        const cs = getComputedStyle(t);
        if (cs.fill === 'none' || cs.fill === 'transparent' || parseFloat(cs.fillOpacity) === 0) continue;
        const m = t.getScreenCTM();
        if (!m) continue;
        const nc = t.getNumberOfChars(), brut = t.textContent, cases = [];
        for (let i = 0; i < nc; i++) {
          const ch = brut[i];
          if (!ch || !ch.trim() || /[\u200b\u200c\u200d\u2060\u0304]/.test(ch) || (ch >= '\uDC00' && ch <= '\uDFFF')) continue;
          let e;
          try { e = t.getExtentOfChar(i); } catch (err) { continue; }
          if (!(e.width > 0 && e.height > 0)) continue;
          const pts = [[e.x, e.y], [e.x + e.width, e.y], [e.x, e.y + e.height], [e.x + e.width, e.y + e.height]]
            .map(([x, y]) => [m.a * x + m.c * y + m.e, m.b * x + m.d * y + m.f]);
          const xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]);
          cases.push([Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)]);
        }
        if (!cases.length) continue;
        // la taille du CORPS : la plus grande de l'élément et de ses tspan (un indice est plus petit, il suit)
        const corps = Math.max(parseFloat(cs.fontSize), ...[...t.querySelectorAll('tspan')].filter((x) => lisible(x)).map((x) => parseFloat(getComputedStyle(x).fontSize)));
        const id = n++;
        t.setAttribute('data-jd', String(id));
        textes.push({ id, t: brut.replace(/[\u200b\u2060]/g, '').replace(/\s+/g, ' ').trim(), em: corps * Math.hypot(m.a, m.b), incline: Math.abs(m.b) > 1e-6 && Math.abs(m.a) > 1e-6,
          cases, b: [Math.min(...cases.map((c) => c[0])), Math.min(...cases.map((c) => c[1])), Math.max(...cases.map((c) => c[2])), Math.max(...cases.map((c) => c[3]))] });
      }
    }
    // (27/12/2026, réunion de l'étape 5 — ni « suit » ni « a trouvé » : le JUGE se trompait. Le REFLET clair d'une lettre en relief (la
    //  tête d'un boulon : « M12 », « 4.6 ») est un décor, déclaré tel par son dessin (aria-hidden sur le <text> lui-même), décalé de
    //  6 % sous la lettre : blanc sur une tête claire, il comptait pour un tiers de l'encre de la lettre, dite « noyée » à 31-33 %,
    //  alors qu'elle se lit. La copie DÉCOR d'un doublé n'est pas un texte à lire : elle reste peinte, elle n'est pas jugée.)
    const decor = (x) => hote.querySelector(`[data-jd="${x.id}"]`).getAttribute('aria-hidden') === 'true';
    for (const a of [...textes]) {
      if (!decor(a)) continue;
      const lu = textes.find((z) => z !== a && !decor(z) && z.t === a.t && Math.abs(z.em - a.em) < 0.1 && Math.hypot(z.b[0] - a.b[0], z.b[1] - a.b[1]) < Math.max(0.3, 0.1 * a.em));
      if (lu) { hote.querySelector(`[data-jd="${a.id}"]`).removeAttribute('data-jd'); textes.splice(textes.indexOf(a), 1); }
    }
    if (!textes.length) return;
    // un DOUBLÉ : le même texte, à la même taille, au même point — ou décalé d'un reflet (moins de 10 % de sa taille : les lettres en
    // relief d'une tête de boulon) — UN texte (ses copies se photographient avec lui)
    const tete = new Map();
    textes.forEach((a, i) => {
      const j = textes.findIndex((z, q) => q < i && z.t === a.t && Math.abs(z.em - a.em) < 0.1 && Math.hypot(z.b[0] - a.b[0], z.b[1] - a.b[1]) < Math.max(0.3, 0.1 * a.em));
      if (j >= 0) tete.set(a.id, tete.has(textes[j].id) ? tete.get(textes[j].id) : textes[j].id);
    });
    const uns = textes.filter((x) => !tete.has(x.id));
    const paires = [];
    uns.forEach((a, i) => uns.slice(i + 1).forEach((z) => {
      const m = voisin * Math.min(a.em, z.em) + 1;
      if (Math.max(z.b[0] - a.b[2], a.b[0] - z.b[2]) > m || Math.max(z.b[1] - a.b[3], a.b[1] - z.b[3]) > m) return;
      paires.push([a.id, z.id]);
    }));
    // la photo de chacun : deux voisins jamais ensemble (coloriage glouton)
    const voisins = new Map(uns.map((x) => [x.id, new Set()]));
    paires.forEach(([a, z]) => { voisins.get(a).add(z); voisins.get(z).add(a); });
    const classe = new Map();
    uns.forEach((x) => { let k = 0; while ([...voisins.get(x.id)].some((v) => classe.get(v) === k)) k += 1; classe.set(x.id, k); });
    textes.forEach((x) => { const k = classe.get(tete.has(x.id) ? tete.get(x.id) : x.id); hote.querySelector(`[data-jd="${x.id}"]`).setAttribute('data-jd-k', String(k)); });
    const vue = feuille.closest('.view[data-vue]');
    scenes.push({ s: ks, vue: vue ? vue.dataset.vue : (liste[0].getAttribute('aria-label') || liste[0].id || liste[0].getAttribute('class') || 'svg').slice(0, 60),
      textes: uns.map((x) => ({ ...x, k: classe.get(x.id), cases: x.cases.map((c) => c.map((v) => Math.round(v * 100) / 100)) })),
      paires, classes: Math.max(...classe.values()) + 1 });
  });
  return scenes;
}

// la place de chaque texte MAINTENANT (la page a pu défiler) : sa boîte, la fenêtre où il se voit — la fenêtre du navigateur
// et chaque ancêtre qui coupe —, et ce qui le coupe sans qu'on puisse défiler jusqu'à lui (le SVG lui-même, une boîte qui
// ne défile pas) : ``coupe`` = le rectangle au-delà duquel son encre est perdue
function placer(ids) {
  const W = innerWidth, H = innerHeight;
  const inter = (a, r) => [Math.max(a[0], r.left), Math.max(a[1], r.top), Math.min(a[2], r.right), Math.min(a[3], r.bottom)];
  return ids.map((id) => {
    const t = document.querySelector(`[data-jd="${id}"]`);
    if (!t) return null;
    const m = t.getScreenCTM(), nc = t.getNumberOfChars(), brut = t.textContent, cases = [];
    for (let i = 0; i < nc; i++) {
      const ch = brut[i];
      if (!ch || !ch.trim() || /[\u200b\u200c\u200d\u2060\u0304]/.test(ch) || (ch >= '\uDC00' && ch <= '\uDFFF')) continue;
      let e;
      try { e = t.getExtentOfChar(i); } catch (err) { continue; }
      if (!(e.width > 0 && e.height > 0)) continue;
      const pts = [[e.x, e.y], [e.x + e.width, e.y], [e.x, e.y + e.height], [e.x + e.width, e.y + e.height]].map(([x, y]) => [m.a * x + m.c * y + m.e, m.b * x + m.d * y + m.f]);
      const xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]);
      cases.push([Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)]);
    }
    let vu = [0, 0, W, H], coupe = [-1e6, -1e6, 1e6, 1e6];
    const svg = t.closest('svg') && [...(function* () { let s = t.closest('svg'); while (s) { yield s; s = s.parentElement && s.parentElement.closest('svg'); } })()];
    for (const s of svg) {
      const cs = getComputedStyle(s);
      if (cs.overflowX === 'visible' && cs.overflowY === 'visible') continue;
      const r = s.getBoundingClientRect();
      vu = inter(vu, r); coupe = inter(coupe, r);
    }
    // (une boîte FIXE — la toile en plein écran — n'est coupée par aucune de celles qui la portent)
    let passeX = false, passeY = false;                         // une boîte qui défile pour de bon dans ce sens a été passée
    for (let e = svg[svg.length - 1].parentElement, fixe = false; e && !fixe && e !== document.body && e !== document.documentElement; e = e.parentElement) {
      const cs = getComputedStyle(e);
      fixe = cs.position === 'fixed';
      if (cs.overflowX === 'visible' && cs.overflowY === 'visible') continue;
      const r = e.getBoundingClientRect();
      vu = inter(vu, r);
      // (une boîte qui DÉFILE ne perd rien dans ce sens ; « hidden » et « clip » perdent)
      // (27/12/2026, réunion de l'étape 5 — ni « suit » ni « a trouvé » : le JUGE se trompait. AU-DELÀ d'une boîte qui défile pour de
      //  bon, une boîte « hidden » ne coupe que la fenêtre de celle-ci : le texte y revient quand on la fait défiler. La fenêtre de
      //  calcul du téléphone — « .ck-body » défile dans « .flyout », overflow: hidden — portait le diagramme d'une bande SOUS son pli :
      //  ses textes, lus sans défiler, étaient dits « hors du dessin » — et sur PC « treillis 47,5 », à cheval sur le pli, à 0,6 px.)
      const perdX = !passeX && /hidden|clip/.test(cs.overflowX), perdY = !passeY && /hidden|clip/.test(cs.overflowY);
      passeX = passeX || (/auto|scroll/.test(cs.overflowX) && e.scrollWidth > e.clientWidth + 1);
      passeY = passeY || (/auto|scroll/.test(cs.overflowY) && e.scrollHeight > e.clientHeight + 1);
      coupe = [perdX ? Math.max(coupe[0], r.left) : coupe[0], perdY ? Math.max(coupe[1], r.top) : coupe[1], perdX ? Math.min(coupe[2], r.right) : coupe[2], perdY ? Math.min(coupe[3], r.bottom) : coupe[3]];
    }
    return { id, cases, o: [m.e, m.f], b: [Math.min(...cases.map((c) => c[0])), Math.min(...cases.map((c) => c[1])), Math.max(...cases.map((c) => c[2])), Math.max(...cases.map((c) => c[3]))], vu, coupe };
  });
}

// le style de chaque photo ; ``classe`` : la photo des textes seuls de cette classe ; « ouvert » : rien ne les coupe
const STYLES = {
  D: () => '',
  V: () => '[data-jd], [data-jd] * { fill: #00ff00 !important; }',
  F: () => '[data-jd], [data-jd] * { fill: transparent !important; }',
  S: (k, s) => `html, body, body * { visibility: hidden !important; background: transparent !important; box-shadow: none !important; }
    clipPath *, mask * { visibility: visible !important; }
    [data-jd-s="${s}"], [data-jd-s="${s}"] *, svg:has([data-jd-k]) { opacity: 1 !important; }
    [data-jd-k="${k}"], [data-jd-k="${k}"] * { visibility: visible !important; stroke: none !important; fill: #000 !important; fill-opacity: 1 !important; }`,
  O: (k, s) => `${STYLES.S(k, s)} [data-jd-s="${s}"], [data-jd-s="${s}"] svg, svg[data-jd-s="${s}"], *:has([data-jd-s="${s}"]) { overflow: visible !important; }`,
};

// ECHELLE pixels par px de l'écran, à tous les formats : la densité d'un écran d'aujourd'hui (2 à la tablette et au PC, 3 au téléphone), celle
// que Playwright pose ne vaut que pour ses propres photos.
// La photo se demande au navigateur lui-même (« Page.captureScreenshot », encodage rapide, fond transparent) : celle de Playwright
// refait à chaque fois la mise en place de la page, et une vue en demande six à huit (mesuré le 24/12/2026 : 2,0 s par vue → 0,8 s).
const SESSIONS = new WeakMap();
async function session(pg) {
  if (!SESSIONS.has(pg)) {
    const c = await pg.context().newCDPSession(pg);
    await c.send('Emulation.setDefaultBackgroundColorOverride', { color: { r: 0, g: 0, b: 0, a: 0 } });
    SESSIONS.set(pg, c);
  }
  return SESSIONS.get(pg);
}
// ``repere`` : [id, x, y] un texte et sa place quand la fenêtre a été choisie — une page qui a bougé depuis (une fiche dont la
// hauteur change pendant qu'elle défile) est photographiée où elle est : les photos d'un tour se superposent au pixel
async function photo(pg, clip, style, repere) {
  const [x, y] = await pg.evaluate(([css, [id, x, y]]) => {
    let st = document.getElementById('jd-style');
    if (!st) { st = document.createElement('style'); st.id = 'jd-style'; document.head.appendChild(st); }
    st.textContent = `*, *::before, *::after { transition: none !important; animation: none !important; caret-color: transparent !important; } ${css}`;
    const t = document.querySelector(`[data-jd="${id}"]`), m = t && t.getScreenCTM(), v = window.visualViewport;
    return [v.pageLeft + (m ? m.e - x : 0), v.pageTop + (m ? m.f - y : 0)];
  }, [style, repere]);
  const { data } = await (await session(pg)).send('Page.captureScreenshot', { format: 'png', optimizeForSpeed: true, captureBeyondViewport: false,
    clip: { ...clip, x: clip.x + x, y: clip.y + y, scale: ECHELLE } });
  return data;
}
const rendre = (pg) => pg.evaluate(() => { const st = document.getElementById('jd-style'); if (st) st.remove(); });

// ------------------------------------------------------------------------------------------ dans la page du juge : les pixels
async function compter({ photos, clip, textes, paires, COTE, DESSUS, CONTRASTE, ouvertes }) {
  const lire = async (b64) => {
    const bin = atob(b64), u = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) u[i] = bin.charCodeAt(i);
    const im = await createImageBitmap(new Blob([u], { type: 'image/png' }));
    const c = new OffscreenCanvas(im.width, im.height), x = c.getContext('2d', { willReadFrequently: true });
    x.drawImage(im, 0, 0);
    return x.getImageData(0, 0, im.width, im.height);
  };
  const D = await lire(photos.D), V = await lire(photos.V), F = await lire(photos.F), S = {}, O = {};
  const lin = (v) => { const u = v / 255; return u <= 0.03928 ? u / 12.92 : ((u + 0.055) / 1.055) ** 2.4; };
  const lum = (P, i) => 0.05 + 0.2126 * lin(P.data[i]) + 0.7152 * lin(P.data[i + 1]) + 0.0722 * lin(P.data[i + 2]);
  for (const k of Object.keys(photos.S)) S[k] = await lire(photos.S[k]);
  for (const k of Object.keys(photos.O || {})) O[k] = await lire(photos.O[k]);
  const L = D.width, H = D.height, ex = L / clip.width, ey = H / clip.height;
  const px = (v) => (v - clip.x) * ex, py = (v) => (v - clip.y) * ey;
  const out = { textes: [], paires: [] };
  const lus = new Map();
  for (const T of textes) {
    const I = S[T.k];
    const lettres = [];
    const encre = new Map();           // indice de pixel → alpha (l'encre du texte, sans double compte entre deux lettres)
    const coeurs = [];                 // [x, y] des pixels du cœur
    for (const c of T.cases) {
      const x0 = Math.max(0, Math.floor(px(c[0]) - 1.5 * ex)), x1 = Math.min(L - 1, Math.ceil(px(c[2]) + 1.5 * ex)), y0 = Math.max(0, Math.floor(py(c[1]) - 1)), y1 = Math.min(H - 1, Math.ceil(py(c[3]) + 1));
      let bx0 = 1e9, by0 = 1e9, bx1 = -1, by1 = -1;
      const xc0 = px(c[0]) - 0.5, xc1 = px(c[2]) + 0.5;
      for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) {
        const i = (y * L + x) * 4, a = I.data[i + 3];
        if (a < 77) continue;          // (30 % : l'encre)
        if (x >= xc0 && x <= xc1) { bx0 = Math.min(bx0, x); bx1 = Math.max(bx1, x); by0 = Math.min(by0, y); by1 = Math.max(by1, y); }
        const p = y * L + x;
        if (encre.has(p)) continue;
        encre.set(p, a);
        if (a >= 178) coeurs.push([x, y]);   // (70 % : le cœur d'un trait de lettre)
      }
      if (bx1 >= 0) lettres.push([bx0 / ex, by0 / ey, (bx1 + 1) / ex, (by1 + 1) / ey]);
    }
    // le cœur SE VOIT là où la scène change quand le texte est teint (D ≠ V) ; il est NOYÉ là où ce qu'on voit n'a pas de contraste.
    // (27/12/2026, réunion de l'étape 5 — ni « suit » ni « a trouvé » : le JUGE se trompait. La photo du texte SEUL, sur un fond
    //  transparent, et celle de la scène ne se superposent pas toujours au pixel : la cote « h = 320 » d'un UPN, tournée d'un quart de
    //  tour et fine — 11,5 px en plein écran au téléphone —, tombait 0,66 pixel à côté d'elle-même, et un trait de lettre de deux
    //  pixels perdait ainsi 22 % de son cœur : « caché », alors que rien ne la couvre. Le cœur se cherche donc à UN pixel près : la
    //  superposition, parmi les neuf, où il se voit le mieux. Ce qui couvre vraiment un texte — un fond, un trait — le couvre encore
    //  après un pas d'un pixel : le témoin « caché » en fait la preuve à chaque passage.)
    const coeur = coeurs.length;
    let vu = -1, perdu = 0;
    for (const [dx, dy] of [[0, 0], [-1, 0], [1, 0], [0, -1], [0, 1], [-1, -1], [1, -1], [-1, 1], [1, 1]]) {
      let v = 0, p = 0;
      for (const [x0, y0] of coeurs) {
        const x = x0 + dx, y = y0 + dy;
        if (x < 0 || x >= L || y < 0 || y >= H) continue;
        const i = (y * L + x) * 4;
        if (Math.max(Math.abs(D.data[i] - V.data[i]), Math.abs(D.data[i + 1] - V.data[i + 1]), Math.abs(D.data[i + 2] - V.data[i + 2])) < 40) continue;
        v += 1;
        const d = lum(D, i), f = lum(F, i);
        if (Math.max(d, f) / Math.min(d, f) < CONTRASTE) p += 1;
      }
      if (v > vu) { vu = v; perdu = p; }
    }
    vu = Math.max(vu, 0);
    lus.set(T.id, { lettres, encre, em: T.em });
    // hors : l'encre du texte photographié sans aucune coupe, au-delà de ce qui le coupe
    let hors = 0, depasse = 0;
    if (ouvertes && ouvertes.includes(T.id) && O[T.k]) {
      const G = O[T.k];
      for (const c of T.cases) {
        const x0 = Math.max(0, Math.floor(px(c[0]) - 1)), x1 = Math.min(L - 1, Math.ceil(px(c[2]) + 1)), y0 = Math.max(0, Math.floor(py(c[1]) - 1)), y1 = Math.min(H - 1, Math.ceil(py(c[3]) + 1));
        for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) {
          if (G.data[(y * L + x) * 4 + 3] < 77) continue;
          const X = clip.x + (x + 0.5) / ex, Y = clip.y + (y + 0.5) / ey;
          const d = Math.max(T.coupe[0] - X, X - T.coupe[2], T.coupe[1] - Y, Y - T.coupe[3]);
          if (d > 0) { hors += 1; depasse = Math.max(depasse, d); }
        }
      }
    }
    out.textes.push({ id: T.id, coeur, cache: coeur ? 1 - vu / coeur : null, noye: vu ? perdu / vu : null, encre: encre.size, hors, depasse: Math.round(depasse * 10) / 10 });
  }
  for (const [a, z] of paires) {
    const A = lus.get(a), Z = lus.get(z);
    if (!A || !Z || !A.encre.size || !Z.encre.size) continue;
    let commun = 0;
    for (const p of A.encre.keys()) if (Z.encre.has(p)) commun += 1;
    let cote = Infinity, dessus = Infinity;
    for (const u of A.lettres) for (const v of Z.lettres) {
      const gx = Math.max(u[0], v[0]) - Math.min(u[2], v[2]), gy = Math.max(u[1], v[1]) - Math.min(u[3], v[3]);
      const h = Math.min(u[3] - u[1], v[3] - v[1]), l = Math.min(u[2] - u[0], v[2] - v[0]);
      if (gy < 0 && -gy >= 0.25 * h) cote = Math.min(cote, gx);
      if (gx < 0 && -gx >= 0.05 * l) dessus = Math.min(dessus, gy);
    }
    const em = Math.min(A.em, Z.em);
    let motif = null;
    if (commun > 2) motif = 'encre commune';
    else if (cote < COTE * em) motif = 'côte à côte';
    else if (dessus < DESSUS) motif = 'l\'un sur l\'autre';
    out.paires.push({ a, z, commun, cote: cote === Infinity ? null : Math.round(cote * 100) / 100, dessus: dessus === Infinity ? null : Math.round(dessus * 100) / 100, motif });
  }
  return out;
}

// ------------------------------------------------------------------------------------------ juger la page
// les fautes de chaque scène visible : [{ vue, textes (compte), fautes: [{ motif, t, … }] }]. ``juge`` : une page vide du même
// navigateur (elle décode les photos). ``garder(scène, png, i)`` : reçoit la photo de chaque scène fautive ; avec ``tout``, celles de
// chaque scène, une par lecture (un dessin plus haut que l'écran en demande plusieurs) — pour les regarder. Un écran qui se redessine
// pendant qu'on le lit (une soudure, dont le dessin est refait à la taille de sa toile) est relu depuis le début.
async function jugerPage(pg, juge, options = {}) {
  for (let essai = 0; ; essai++) {
    const { out, repere, photos } = await lire(pg, juge, options);
    if (essai < 5 && !await pg.evaluate((n) => document.querySelectorAll('[data-jd]').length === n, repere)) { await pg.waitForTimeout(300); continue; }
    if (options.garder) for (const [sc, png, i] of photos) await options.garder(sc, png, i);
    return out;
  }
}
async function lire(pg, juge, { racine = '', details = false, tout = false } = {}) {
  await rendre(pg);
  const scenes = await pg.evaluate(relever, { racine, voisin: VOISIN }), photos_ = [];
  // (tous les textes relevés, encore là : le compte qu'on doit retrouver à la fin)
  const la = await pg.evaluate(() => document.querySelectorAll('[data-jd]').length), repere = la < scenes.reduce((s, x) => s + x.textes.length, 0) ? -1 : la;
  const out = [];
  for (const sc of scenes) {
    const par = new Map(sc.textes.map((x) => [x.id, x]));
    const fautes = [], mesures = new Map(), vues = new Map(), relus = new Map();   // id → sa mesure, ses relectures ; la paire « a-z » → son motif
    for (const x of sc.textes) if (x.em < PETIT - 0.05) fautes.push({ motif: 'petit', t: x.t, em: Math.round(x.em * 10) / 10 });
    let reste = sc.textes.map((x) => x.id), tour = 0, photoScene = null;
    const pairesReste = new Set(sc.paires.map(([a, z]) => `${a}-${z}`));
    while (reste.length && tour < 80) {
      const cible = tour ? reste[0] : null;                    // le texte ramené au milieu de l'écran à ce tour
      // au premier tour, la page telle qu'elle est ; ensuite, un texte pas encore lu au milieu de l'écran (sa paire avec lui)
      if (tour) {
        await pg.evaluate((id) => { const t = document.querySelector(`[data-jd="${id}"]`); if (t) t.scrollIntoView({ block: 'center', inline: 'center', behavior: 'instant' }); }, reste[0]);
        await pg.waitForTimeout(30);
      }
      tour += 1;
      const pl = (await pg.evaluate(placer, sc.textes.map((x) => x.id))).filter(Boolean);
      const m = 2;
      const dans = (x) => x.b[0] >= x.vu[0] - m && x.b[1] >= x.vu[1] - m && x.b[2] <= x.vu[2] + m && x.b[3] <= x.vu[3] + m;
      // un texte coupé pour de bon (le SVG, une boîte qui ne défile pas) se lit tel quel : son encre dehors est la faute
      const coupe = (x) => x.b[0] < x.coupe[0] - 0.01 || x.b[1] < x.coupe[1] - 0.01 || x.b[2] > x.coupe[2] + 0.01 || x.b[3] > x.coupe[3] + 0.01;
      const la = new Map(pl.map((x) => [x.id, x]));
      let lisibles = pl.filter((x) => reste.includes(x.id) && (dans(x) || (tour > 1 && x.id === reste[0]) || (coupe(x) && x.b[2] > x.vu[0] && x.b[0] < x.vu[2] && x.b[3] > x.vu[1] && x.b[1] < x.vu[3])));
      if (!lisibles.length) { if (tour > 1) { fautes.push({ motif: 'hors', t: par.get(reste[0]).t, depasse: null }); reste = reste.slice(1); } continue; }
      const ids = new Set(lisibles.map((x) => x.id));
      // leurs voisins (dans la fenêtre) entrent dans la photo : la paire se juge ici
      const aux = pl.filter((x) => !ids.has(x.id) && dans(x) && sc.paires.some(([a, z]) => (a === x.id && ids.has(z)) || (z === x.id && ids.has(a))));
      const tous = [...lisibles, ...aux];
      const bx = [Math.min(...tous.map((x) => x.b[0])), Math.min(...tous.map((x) => x.b[1])), Math.max(...tous.map((x) => x.b[2])), Math.max(...tous.map((x) => x.b[3]))];
      const W = await pg.evaluate(() => [innerWidth, innerHeight]);
      const X0 = Math.max(0, Math.floor(bx[0] - 4)), Y0 = Math.max(0, Math.floor(bx[1] - 4)), X1 = Math.min(W[0], Math.ceil(bx[2] + 4)), Y1 = Math.min(W[1], Math.ceil(bx[3] + 4));
      if (X1 - X0 < 2 || Y1 - Y0 < 2) { fautes.push({ motif: 'hors', t: par.get(reste[0]).t, depasse: null }); reste = reste.filter((i) => !ids.has(i)); continue; }
      const clip = { x: X0, y: Y0, width: X1 - X0, height: Y1 - Y0 };
      const ks = [...new Set(tous.map((x) => par.get(x.id).k))].sort((a, b) => a - b);
      const ouverts = lisibles.filter(coupe).map((x) => x.id), kso = [...new Set(ouverts.map((i) => par.get(i).k))];
      const repere = [tous[0].id, ...tous[0].o];
      const photos = { D: await photo(pg, clip, STYLES.D(), repere), V: await photo(pg, clip, STYLES.V(), repere), F: await photo(pg, clip, STYLES.F(), repere), S: {}, O: {} };
      if (!photoScene) photoScene = photos.D;
      if (tout) photos_.push([sc, photos.D, tour - 1]);
      for (const k of ks) photos.S[k] = await photo(pg, clip, STYLES.S(k, sc.s), repere);
      for (const k of kso) photos.O[k] = await photo(pg, clip, STYLES.O(k, sc.s), repere);
      await rendre(pg);
      const pa = sc.paires.filter(([a, z]) => tous.some((x) => x.id === a) && tous.some((x) => x.id === z) && pairesReste.has(`${a}-${z}`));
      const r = await juge.evaluate(compter, { photos, clip, COTE: COTE_A_COTE, DESSUS, CONTRASTE, ouvertes: ouverts, paires: pa,
        textes: tous.map((x) => ({ id: x.id, em: par.get(x.id).em, k: par.get(x.id).k, cases: x.cases, coupe: x.coupe })) });
      for (const x of r.textes) {
        if (!ids.has(x.id)) continue;
        // caché, ou noyé : relu, LUI au milieu de l'écran, avant d'être dit — une barre collante de la page a pu passer dessus, ou le
        // BORD ESTOMPÉ d'une boîte qui défile de côté (css/site.css, [data-bords] : le signal qu'il y a une suite).
        // (27/12/2026, réunion de l'étape 5 — ni « suit » ni « a trouvé » : le JUGE se trompait. La coupe d'un hourdis garde 560 px au
        //  téléphone et défile dans son cadre ; ses cotes de droite, « 47 », passaient sous les 28 px estompés du bord : PÂLIES, pas
        //  couvertes — « noyé à 37 % », et seul un texte « caché » était relu. Un texte noyé pour de bon, sur une tache de sa couleur,
        //  le reste au milieu de l'écran : le témoin « noyé » en fait la preuve à chaque passage.)
        const mal = (q) => (q.cache !== null && q.cache > 1 - VISIBLE) || (q.noye !== null && q.noye > NOYE);
        // sans AUCUNE encre, ni dedans ni dehors : relu, lui au milieu de l'écran, jusqu'à trois fois avant d'être dit « hors ».
        // (30/12/2026, audit A6 — ni « suit » ni « a trouvé » : le JUGE se trompait. Quatre morceaux à la fois, la photo pouvait partir
        //  avant que le navigateur ait repeint : « M30 », fiche des boulons à la tablette, rouge une fois sur quatre passages. Un texte
        //  vraiment absent le reste : le témoin « hors du dessin » en fait la preuve à chaque passage.)
        const relu = relus.get(x.id) || 0;
        if (!x.encre && !x.hors && relu < 3) { relus.set(x.id, relu + 1); reste = [...reste.filter((i) => i !== x.id), x.id]; await pg.waitForTimeout(100); continue; }
        if (mal(x) && x.id !== cible) { if (!vues.has(x.id)) vues.set(x.id, x); reste = [...reste.filter((i) => i !== x.id), x.id]; continue; }
        // (des deux lectures, celle où il se voit le mieux : sans faute, puis noyé, puis caché — et, à faute égale, la moindre)
        const note = (q) => (q.cache === null ? Infinity : q.cache > 1 - VISIBLE ? 2 + q.cache : q.noye !== null && q.noye > NOYE ? 1 + q.noye : q.cache);
        const av = vues.get(x.id);
        const y = av && note(av) < note(x) ? av : x;
        mesures.set(x.id, y);
        reste = reste.filter((i) => i !== x.id);
        const T = par.get(x.id);
        if (y.cache !== null && y.cache > 1 - VISIBLE) fautes.push({ motif: 'caché', t: T.t, part: Math.round(y.cache * 100) });
        else if (y.noye !== null && y.noye > NOYE) fautes.push({ motif: 'noyé', t: T.t, part: Math.round(y.noye * 100) });
        if (y.hors > 2) fautes.push({ motif: 'hors', t: T.t, depasse: y.depasse });
        if (!y.encre && !y.hors) fautes.push({ motif: 'hors', t: T.t, depasse: null });
      }
      for (const q of r.paires) {
        pairesReste.delete(`${q.a}-${q.z}`);
        if (q.motif) fautes.push({ motif: 'touchent', t: par.get(q.a).t, avec: par.get(q.z).t, comment: q.motif, commun: q.commun, cote: q.cote, dessus: q.dessus });
      }
    }
    for (const i of reste) fautes.push({ motif: 'non lu', t: par.get(i).t });
    if (!tout && fautes.length && photoScene) photos_.push([sc, photoScene, 0]);
    out.push({ vue: sc.vue, textes: sc.textes.length, fautes, ...(details ? { mesures: sc.textes.map((x) => ({ t: x.t, em: x.em, ...(mesures.get(x.id) || {}) })) } : {}) });
  }
  await rendre(pg);
  return { out, repere, photos: photos_ };
}

// une ligne lisible d'une faute
function dire(f) {
  if (f.motif === 'touchent') return `« ${f.t} » / « ${f.avec} » se touchent (${f.comment}${f.comment === 'encre commune' ? '' : ` : ${f.comment === 'côte à côte' ? f.cote : f.dessus} px`})`;
  if (f.motif === 'caché') return `« ${f.t} » caché à ${f.part} %`;
  if (f.motif === 'noyé') return `« ${f.t} » noyé à ${f.part} % dans ce qu'il recouvre`;
  if (f.motif === 'hors') return `« ${f.t} » hors du dessin${f.depasse ? ` (${f.depasse} px)` : ''}`;
  if (f.motif === 'petit') return `« ${f.t} » à ${f.em} px`;
  return `« ${f.t} » non lu`;
}

module.exports = { relever, placer, jugerPage, dire, COTE_A_COTE, DESSUS, VISIBLE, PETIT, VOISIN, CONTRASTE, NOYE };
