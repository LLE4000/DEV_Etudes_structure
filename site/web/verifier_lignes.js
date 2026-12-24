// LES LIGNES DE L'ÉCRAN, comme l'œil les lit (lot DH, étape 5, E1 — le défaut (3) du bureau, « une valeur coupée de son
// “ = ” en fin de ligne », à l'écran). Bloc « lignes » du harnais : verifier_site.js le joue, seul (« lignes »), par module
// (« lignes:<clé> » ; les pages communes : « lignes:pages » ; les bibliothèques : « lignes:biblio_<k> » ; l'observateur
// éprouvé sur des phrases et des largeurs choisies, sans moteur : « lignes:observateur »).
//
//   node site/web/verifier_site.js http://127.0.0.1:8770 <captures> lignes:poutre
//   LIGNES=tout …             chaque cas de référence du module (sinon les cas qui, ensemble, montrent presque tout)
//   LIGNES_PART=0.7 …         un choix plus court des cas de référence (0,93 de ce qu'ils montrent par défaut)
//   LIGNES_FORMATS=tel,pc …   ces formats seulement
//   LIGNES_RELEVE=<dossier> … écrit <dossier>/lignes_<clé>.json : chaque faute, et le compte des écrans et des lignes lues
//   LIGNES_TEXTES=<dossier> … écrit <dossier>/textes_<clé>.json : ce que chaque écran dit, blancs normalisés (à comparer entre deux sites)
//
// IL LIT LES BOÎTES PAR LUI-MÊME (Range.getClientRects, checkVisibility) : jamais ce que js/lignes.js dit avoir fait — il
// tourne aussi, tel quel, sur un site qui n'a pas ce fichier (l'avant de la mesure). La règle « où une ligne peut finir »
// est celle des notes (ndc_pdf/coupures.py) par sa copie nommée js/coupures.js, chargée DU DÉPÔT et non du site servi.
//
// Ce qu'il visite : chaque état (la note neuve, les cas de référence de tests/reference_refonte), chaque onglet au
// téléphone, chaque rubrique des données, chaque vue, chaque fenêtre de calcul, chaque sélecteur, chaque repli, chaque
// aide ⓘ, les messages ; l'accueil, les projets, l'équipe, les paramètres ; chaque rubrique de chaque bibliothèque.
//
// Ce qu'il juge, sur les lignes telles qu'elles sont PEINTES :
//   - une FIN DE LIGNE interdite : la coupure entre deux mots que la règle refuse (« = » ⏎ « 40,85 kN·m », « 5 » ⏎
//     « montants », « § » ⏎ « 4.3.3.5.3 », « · » en tête de ligne…) — sauf le REPLI DE SECOURS de la règle, admis quand le
//     groupe est vraiment plus large que sa boîte, et à la place que la règle choisit (devant « = » d'abord) ;
//   - dans une ligne qui se replie par morceaux (boîte flexible : la ligne de formule), aucun « = » ni relation en fin ;
//   - une ligne plus large que sa boîte, quand une espace pouvait la couper (le repli de secours oublié) ;
//   - un MOT ou un NOMBRE coupé en deux (« 5, » ⏎ « 5 », « RÉSULT » ⏎ « AT »), sauf au trait d'union d'un mot composé
//     (« garde- » ⏎ « corps » ; pas « y- » ⏎ « y »), dans une formule plus large que sa boîte à un signe de produit ou de division (R3), et
//     devant un bloc posé dans la ligne, qui passe d'un seul tenant (« = max(16 ; 10 ; 10) » sous sa formule, dans une bibliothèque).
'use strict';
const fs = require('fs');
const path = require('path');
const { pathToFileURL } = require('url');

const RACINE = path.join(__dirname, '..', '..');
const REFERENCES = path.join(RACINE, 'tests', 'reference_refonte');

// les formats du contrôle : PC, tablette en portrait, petite tablette en paysage, téléphone ; 320 px : mesuré, non bloquant
const FORMATS = [
  { cle: 'pc', nom: 'PC 1440', w: 1440, h: 900, tel: false, doigt: false },
  { cle: 'portrait', nom: 'tablette 820', w: 820, h: 1180, tel: false, doigt: true },
  { cle: 'paysage', nom: 'tablette 1024', w: 1024, h: 768, tel: false, doigt: true },
  { cle: 'tel', nom: 'téléphone 390', w: 390, h: 844, tel: true, doigt: true },
  { cle: 'etroit', nom: 'téléphone 320', w: 320, h: 693, tel: true, doigt: true, mesure: true },
];

// ================================================================ dans la page : lire, visiter
// (posé par addInitScript : il survit aux échanges de page de l'application ; aucune dépendance)
const outilsDePage = () => {
  const VIS = { visibilityProperty: true, opacityProperty: true };
  const SAUTES = new Set(['SCRIPT', 'STYLE', 'TEMPLATE', 'NOSCRIPT', 'TEXTAREA', 'SELECT', 'OPTION', 'DATALIST', 'INPUT', 'IFRAME', 'CANVAS', 'OBJECT', 'VIDEO', 'IMG', 'svg']);
  const BLANC = /[ \t\n\r\f]/;
  // une nouvelle ligne : le morceau suivant REPART à gauche de la fin du précédent, et plus bas (un indice ou un exposant
  // de la même ligne descend ou monte, mais il suit) ; ou il est tout entier dessous (un « = » seul au bout d'un retrait :
  // la ligne de suite, en retrait, commence plus à droite que lui)
  const nouvelle = (p, r) => (r.left < p.right - 1 && r.top + r.bottom > p.top + p.bottom + 4) || r.top > p.bottom - 3;
  const net = (t) => t.replace(/[ \t\n\r\f]+/g, ' ').trim();
  const lieu = (e) => {
    const r = [];
    for (let x = e; x && x !== document.body && r.length < 4; x = x.parentElement) {
      const c = (typeof x.className === 'string' ? x.className : '').split(/\s+/).filter((y) => y && !/^(on|open|gov|sel|ouvert)$/.test(y)).slice(0, 2).join('.');
      r.unshift(`${x.tagName.toLowerCase()}${x.id ? `#${x.id}` : ''}${c ? `.${c}` : ''}`);
      if (x.id) break;
    }
    return r.join(' > ');
  };

  // Les FLUX en ligne de ``racine`` : pour chaque suite de textes qu'une même boîte replie, ses mots et la ligne de chacun ;
  // seuls ceux qui ont au moins deux lignes (ou une boîte flexible repliée) sont rendus. compte : { flux, lignes }.
  function lire(racine, compte) {
    const styles = new Map(), clips = new Map(), sortie = [], g = document.createRange();
    const st = (e) => {
      let s = styles.get(e);
      if (!s) { const c = getComputedStyle(e); s = { d: c.display, pos: c.position, fl: c.cssFloat, wrap: c.flexWrap, ox: c.overflowX, oy: c.overflowY, pg: parseFloat(c.paddingLeft) || 0, pd: parseFloat(c.paddingRight) || 0 }; styles.set(e, s); }
      return s;
    };
    // ce que les ancêtres laissent VOIR (overflow caché ; ce qui défile se lit en défilant : il compte)
    const vue = (e) => {
      if (!e || e === document.documentElement) return null;
      if (clips.has(e)) return clips.get(e);
      let c = vue(e.parentElement);
      const s = st(e);
      if (s.oy === 'hidden' || s.oy === 'clip') { const r = e.getBoundingClientRect(); c = c ? { h: Math.max(c.h, r.top), b: Math.min(c.b, r.bottom) } : { h: r.top, b: r.bottom }; }
      clips.set(e, c);
      return c;
    };
    const rects = (n, i, j) => { g.setStart(n, i); g.setEnd(n, j); return [...g.getClientRects()].filter((r) => r.width > 0 && r.height > 0); };

    const lireFlux = (e, f, anonyme) => {
      const R = [];
      for (const p of f) { if (p.a) { const r = p.a.getBoundingClientRect(); if (r.width) R.push(r); } else R.push(...rects(p.n, 0, p.n.data.length)); }
      if (!R.length) return;
      compte.flux++;
      let n = 1;
      for (let k = 1; k < R.length; k++) if (nouvelle(R[k - 1], R[k])) n++;
      compte.lignes += n;
      if (n === 1) return;
      const mots = [];
      let m = null;
      for (const p of f) {
        // (un dessin, un champ posé dans la ligne est un mot à lui seul ; une pastille tient au texte qui la touche)
        if (p.a && (SAUTES.has(p.a.tagName) || SAUTES.has(p.a.localName))) { if (m) { m.libre = true; mots.push(m); m = null; } mots.push({ t: '\u25a3', fr: [{ a: p.a, k: 0 }], libre: true }); continue; }
        if (p.a) { m = m || { t: '', fr: [] }; m.fr.push({ a: p.a, k: m.t.length }); m.t += net(p.a.textContent) || '\u25a3'; continue; }
        const d = p.n.data;
        for (let i = 0; i < d.length;) {
          // (un mot s'arrête aussi à une insécable : « = 177,8 » tenu d'un bloc se juge « = » puis « 177,8 »)
          if (BLANC.test(d[i]) || d[i] === '\u00a0') { if (m) { mots.push(m); m = null; } if (mots.length) mots[mots.length - 1].libre = mots[mots.length - 1].libre || d[i] !== '\u00a0'; i++; continue; }
          let j = i;
          while (j < d.length && !BLANC.test(d[j]) && d[j] !== '\u00a0') j++;
          m = m || { t: '', fr: [] };
          m.fr.push({ n: p.n, i, j, k: m.t.length });
          m.t += d.slice(i, j);
          i = j;
        }
      }
      if (m) mots.push(m);
      const s = st(e), c = vue(e);
      let prec = null, ligne = 0, large = 0;
      const lus = [];
      for (const w of mots) {
        const x = { t: w.t, l: 0, n1: -1, n2: 0, g: 0, d: 0, coupes: [], hors: false };
        for (const fr of w.fr) {
          const rs = fr.a ? [fr.a.getBoundingClientRect()].filter((r) => r.width) : rects(fr.n, fr.i, fr.j);
          rs.forEach((r, k) => {
            if (prec && nouvelle(prec, r)) {
              ligne++;
              if (x.n1 >= 0) {
                let ou = fr.k;
                if (k) for (let q = fr.i + 1, vues = 0, avant = null; q <= fr.j; q++) {
                  const rq = rects(fr.n, q - 1, q)[0];
                  if (rq && avant && nouvelle(avant, rq) && ++vues === k) { ou = fr.k + q - 1 - fr.i; break; }
                  avant = rq || avant;
                }
                x.coupes.push(ou);
                if (fr.a) (x.poses = x.poses || []).push(ou);
              }
            }
            if (x.n1 < 0) { x.n1 = ligne; x.g = r.left; }
            prec = r;
            x.n2 = ligne; x.d = r.right; x.l += r.width;
            large = Math.max(large, r.right - R[0].left);
            if (c && (r.bottom > c.b + 1 || r.top < c.h - 1)) x.hors = true;
          });
        }
        x.colle = !w.libre;
        if (x.n1 >= 0) lus.push(x);
      }
      const W = anonyme ? Math.max(...R.map((r) => r.right)) - Math.min(...R.map((r) => r.left)) : e.clientWidth - s.pg - s.pd;
      if (W < 8) return;                       // (un texte pour lecteur d'écran, dans une boîte d'un pixel)
      const r1 = (v) => Math.round(v * 10) / 10;
      const bord = anonyme ? Infinity : e.getBoundingClientRect().left + e.clientLeft + s.pg + W;
      sortie.push({ lieu: lieu(e), W: r1(W), ...(bord < 1e6 ? { bord: r1(bord) } : {}), mots: lus.map((x) => ({ t: x.t, l: r1(x.l), n1: x.n1, n2: x.n2, g: r1(x.g), d: r1(x.d), ...(x.colle ? { colle: true } : {}), ...(x.coupes.length ? { coupes: x.coupes } : {}), ...(x.poses ? { poses: x.poses } : {}), ...(x.hors ? { hors: true } : {}) })) });
    };

    const ecrit = (n, ou) => { const c = getComputedStyle(n, ou).content; return !!c && c !== 'none' && c !== 'normal' && c !== '""'; };
    const traiter = (e) => {
      const flexible = /flex|grid/.test(st(e).d), suite = [], aFaire = [], pieces = [];
      let f = null;
      const clore = () => { if (f) { if (f.some((p) => p.a || /[^ \t\n\r\f]/.test(p.n.data))) suite.push(f); f = null; } };
      const enfants = (p) => {
        for (const n of p.childNodes) {
          if (n.nodeType === 3) { if (n.data) { f = f || []; f.push({ n }); } continue; }
          if (n.nodeType !== 1) continue;
          if (n.tagName === 'BR' || n.tagName === 'HR') { clore(); continue; }
          const s = st(n);
          if (s.d === 'none') continue;
          if (SAUTES.has(n.tagName) || SAUTES.has(n.localName)) { if (s.pos === 'absolute' || s.pos === 'fixed') continue; if (flexible && p === e) clore(); else { f = f || []; f.push({ a: n }); } continue; }
          if (s.pos === 'absolute' || s.pos === 'fixed' || s.fl !== 'none') { aFaire.push(n); continue; }
          // (un texte que la feuille de style écrit — « li + li::before { content: " · " } » — sépare ce qui l'entoure)
          if (s.d === 'contents' || s.d === 'inline') { if (ecrit(n, '::before')) clore(); enfants(n); if (ecrit(n, '::after')) clore(); continue; }
          if (s.d.startsWith('inline-')) { f = f || []; f.push({ a: n }); aFaire.push(n); continue; }
          clore();
          aFaire.push(n);
          if (flexible) pieces.push(n);
        }
      };
      enfants(e);
      clore();
      if (suite.length && e.checkVisibility(VIS)) for (const x of suite) lireFlux(e, x, flexible);
      // une boîte flexible qui se replie : la dernière ligne d'un morceau, la première du suivant
      if (flexible && st(e).wrap === 'wrap' && pieces.length > 1 && e.checkVisibility(VIS)) {
        const vus = pieces.filter((x) => x.checkVisibility(VIS)).map((x) => ({ r: x.getBoundingClientRect(), t: net(x.textContent) })).filter((x) => x.t && x.r.width);
        for (let i = 0; i + 1 < vus.length; i++) {
          if (vus[i + 1].r.top < vus[i].r.bottom - 1) continue;
          compte.lignes++;
          const a = vus[i].t.split(' ').pop(), b = vus[i + 1].t.split(' ')[0];
          sortie.push({ lieu: lieu(e), flexible: true, a, b });
        }
      }
      for (const n of aFaire) traiter(n);
    };
    if (racine && st(racine).d !== 'none') traiter(racine);
    return sortie;
  }

  // ---------------------------------------------------------------- visiter : ouvrir chaque chose, la lire telle que peinte
  // (l'œil lit une image PEINTE : on attend trois images après chaque geste — un écran qui se corrige une image plus tard
  //  est jugé corrigé ; un écran qui ne se corrige jamais est jugé fautif)
  const image = (n = 3) => new Promise((ok) => { const pas = () => (n-- > 0 ? requestAnimationFrame(pas) : ok()); pas(); });
  // un écran qui vient d'arriver : ses cadres prennent leur largeur (une barre qui défile, une police), puis il se pose
  const pose = async () => { await image(); await new Promise((ok) => setTimeout(ok, 150)); await image(2); };
  const vu = (e) => !!e && e.isConnected && e.checkVisibility(VIS);
  const $$ = (s, r = document) => [...r.querySelectorAll(s)];
  const jusqua = async (f, ms) => { const t0 = performance.now(); while (performance.now() - t0 < ms) { const x = f(); if (x) return x; await new Promise((ok) => setTimeout(ok, 30)); } return null; };
  // le même texte à la même largeur ne se relit pas d'un état à l'autre (une bulle d'aide, une rubrique, une fenêtre de calcul) :
  // les écrans se succèdent dans la même page, qui garde ce qui a déjà été lu. Une fenêtre qui ne change que par ses NOMBRES est la
  // même (« forme ») — sauf avec LIGNES=tout, qui les lit toutes
  const lus = new Set();
  const forme = (t) => (window.__lignesTout ? t : t.replace(/\d+(?:[.,\u202f\u00a0 ]\d+)*/g, '#'));
  // ce que chaque écran DIT (blancs ramenés à une espace), gardé quand on le demande : le texte ne change pas, seules ses lignes changent
  let textes = [];
  const dire = (ou, r) => { if (window.__lignesTextes) textes.push([ou, r.textContent.replace(/[\u2060\u200b]/g, '').replace(/[\s\u00a0\u202f]+/g, ' ').trim()]); };
  const rendu = (compte, fautes) => { const x = { compte, fautes, textes }; textes = []; return x; };
  const dejaLu = (sorte, t) => { const k = `${sorte}|${innerWidth}|${t}`; if (lus.has(k)) return true; lus.add(k); return false; };
  const calme = () => jusqua(() => !document.querySelector('.calcule.on') && document.querySelector('#bib-corps[aria-busy="true"]') === null, 60000);
  const nom = (e) => net((e && e.textContent) || '').slice(0, 40);

  async function etabli(tel) {
    const compte = { flux: 0, lignes: 0, ecrans: 0 }, fautes = [];
    const lireA = (ou, r) => { if (!vu(r)) return; compte.ecrans++; dire(ou, r); for (const x of lire(r, compte)) fautes.push({ ou, ...x }); };
    const deplier = async (ou, r) => {       // chaque repli d'un cadre (details), un à un ; il reste ouvert
      for (let k = 0; k < 40; k++) {
        const d = $$('details:not([open])', r).find((x) => vu(x) && !x.dataset.lignesVu && x.querySelector(':scope > summary'));
        if (!d) return;
        d.dataset.lignesVu = '1';
        if (dejaLu('repli', forme(d.textContent))) continue;
        d.querySelector(':scope > summary').click();
        await image();
        if (vu(d)) lireA(`${ou} · repli « ${nom(d.querySelector(':scope > summary'))} »`, d);
      }
    };
    const fermer = async () => { const x = document.querySelector('.flyout.on [data-fermer]'); if (x) { x.click(); await image(1); } };
    const onglet = async (o) => { if (!tel) return; const b = document.querySelector(`.mtabs [data-onglet="${o}"]`); if (b) { b.click(); await image(); } };
    const phrase = document.body.dataset.disposition === 'phrase';
    await pose();
    lireA('la page', document.body);
    // ---- les données : chaque rubrique (une seule est ouverte à la fois), ses replis, ses menus
    await onglet('donnees');
    const secs = $$('#donnees .sec > .sechd');
    for (let i = 0; i < secs.length; i++) {
      const h = $$('#donnees .sec > .sechd')[i];
      if (!h || !vu(h) || dejaLu('rubrique', forme(h.parentElement.textContent))) continue;
      if (!h.parentElement.classList.contains('open')) { h.click(); await image(); }
      const s = $$('#donnees .sec')[i];
      lireA(`données · ${nom(h)}`, s);
      await deplier(`données · ${nom(h)}`, s);
    }
    if (!secs.length) { lireA('données', document.querySelector('#donnees')); await deplier('données', document.querySelector('#donnees')); }
    // les aides ⓘ des données et du résultat : leur bulle
    for (const a of $$('#donnees .aide[title], #resultat .aide[title]').filter(vu).slice(0, 40)) {
      if (dejaLu('aide', a.title)) continue;
      a.click();
      await image(2);
      const b = $$('.aide-bulle').find((x) => !x.hidden && vu(x));
      if (b) lireA(`aide « ${nom(a.closest('label') || a.parentElement)} »`, b);
      a.click();
    }
    if (phrase) {
      for (const k of $$('#donnees .sdr-mot[data-sd-mot]').map((x) => x.dataset.sdMot)) {
        const m = document.querySelector(`#donnees .sdr-mot[data-sd-mot="${CSS.escape(k)}"]`);
        if (!m) continue;
        m.click();
        await image();
        lireA(`phrase · ${k}`, document.querySelector(`#sdr-editeur .sdr-ed[data-sd-ed="${CSS.escape(k)}"]`));
        document.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true }));
        await image(1);
      }
    }
    // ---- les vues : le dessin (son en-tête, sa légende) ou le tableau
    await onglet('dessin');
    const vues = $$('#vues [data-vue]').map((b) => b.dataset.vue);
    for (const k of vues) {
      const b = document.querySelector(`#vues [data-vue="${CSS.escape(k)}"]`);
      if (b && vues.length > 1) { b.click(); await image(); }
      const v = document.querySelector('#stage .view.on') || document.querySelector('#stage');
      lireA(`vue · ${k}`, v);
      await deplier(`vue · ${k}`, v);
    }
    if (!vues.length) lireA('vue', document.querySelector('#stage'));
    if (vues.length > 1) { const b = document.querySelector(`#vues [data-vue="${CSS.escape(vues[0])}"]`); if (b) { b.click(); await image(1); } }
    if (phrase) {
      for (const k of $$('#resultat template[data-sd-fiche]').map((x) => x.dataset.sdFiche)) {
        const o = $$(`#stage [data-sd-fiche="${CSS.escape(k)}"]`).find(vu);
        if (!o) continue;
        o.dispatchEvent(new MouseEvent('click', { bubbles: true }));
        await image();
        lireA(`bulle · ${k}`, $$('.sdr-bulle').find(vu));
        document.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true }));
        await image(1);
      }
    }
    // ---- le résultat : le cadre, ses replis, ses listes de contrôle, ses menus, chaque fenêtre de calcul, chaque sélecteur
    await onglet('resultat');
    const R = () => document.querySelector('#resultat');
    if (phrase && tel) { const p = document.querySelector('[data-sd-carte="basculer"]'); if (p) { p.click(); await image(); } }
    lireA('résultat', R());
    for (const d of $$('#resultat .et-dispo[data-dispo]').filter(vu)) {
      d.click();
      await image();
      lireA(`résultat · liste « ${nom(d)} »`, $$(`#resultat .et-obs-l[data-dispo-l="${CSS.escape(d.dataset.dispo)}"]`).find(vu));
    }
    await deplier('résultat', R());
    for (const b of $$('#resultat [data-menu], #donnees [data-menu], .panel.left .phead [data-menu], #menu-m').filter(vu)) {
      const l = b.id === 'menu-m' ? document.querySelector('#mmenu') : b.parentElement.querySelector('.et-mn-l');
      if (l && dejaLu('menu', l.textContent)) continue;
      b.click();
      await image(2);
      if (vu(l)) lireA(`menu « ${nom(b) || b.title} »`, l);
      b.click();
      await image(1);
    }
    const cles = [...new Set($$('#resultat [data-calcul], #stage [data-calcul], #donnees [data-calcul]').map((x) => x.dataset.calcul))];
    for (const k of cles) {
      const o = $$(`[data-calcul="${CSS.escape(k)}"]`).find(vu) || document.querySelector(`#resultat [data-calcul="${CSS.escape(k)}"]`);
      const f = document.getElementById(`ck-${k}`);
      if (!o || (f && dejaLu('fenêtre', forme(f.textContent)))) continue;
      o.click();
      await image();
      const v = document.getElementById(`ck-${k}`);
      if (vu(v)) { lireA(`fenêtre · ${k}`, v); await deplier(`fenêtre · ${k}`, v); }
      await fermer();
    }
    const pks = [...new Set($$('#resultat [data-pk], #donnees [data-pk]').filter((x) => !x.disabled).map((x) => x.dataset.pk))].slice(0, 6);
    for (const k of pks) {
      const o = $$(`[data-pk="${CSS.escape(k)}"]:not(.flyout)`).find((x) => !x.closest('.flyout'));
      if (!o || dejaLu('sélecteur', k.replace(/\d+/g, '#') + (window.__lignesTout ? net(o.textContent) : ''))) continue;
      o.click();
      const v = await jusqua(() => { const x = document.getElementById(`pk-${k}`); return vu(x) ? x : null; }, 30000);
      await image();
      if (v) lireA(`sélecteur · ${k}`, v);
      await fermer();
    }
    return rendu(compte, fautes);
  }

  // les messages (toasts) : les refus que le moteur sait rendre, dits par la page elle-même
  async function messages(textes) {
    const compte = { flux: 0, lignes: 0, ecrans: 0 }, fautes = [];
    const { toast } = await import(new URL('js/commun.js', document.baseURI).href);
    for (const t of textes) {
      toast(t, true);
      await image(2);
      const e = document.getElementById('toast');
      if (vu(e)) { compte.ecrans++; dire('message', e); for (const x of lire(e, compte)) fautes.push({ ou: 'message', ...x }); }
    }
    const e = document.getElementById('toast');
    if (e) e.hidden = true;
    return rendu(compte, fautes);
  }

  // une bibliothèque : chaque rubrique, puis chacun de ses choix (segments, vues, onglets, cas, premières cases), « Pourquoi ? »
  async function bibliotheque(max) {
    const compte = { flux: 0, lignes: 0, ecrans: 0 }, fautes = [];
    const lireA = (ou, r) => { if (!vu(r)) return; compte.ecrans++; dire(ou, r); for (const x of lire(r, compte)) fautes.push({ ou, ...x }); };
    const corps = () => document.querySelector('#bib-corps');
    const cle = (e) => [e.dataset.sel || '', e.dataset.valeur || '', e.dataset.param || (e.closest('[data-param]') || { dataset: {} }).dataset.param || '', e.dataset.onglet || ''].join('|');
    await pose();
    lireA('la page', document.body);
    for (const rub of $$('.bib-m[data-rubrique]').map((b) => b.dataset.rubrique)) {
      const b = $$(`.bib-m[data-rubrique="${CSS.escape(rub)}"]`).find(vu);
      if (!b) continue;
      b.click();
      await image(1); await calme(); await image();
      lireA(rub, corps());
      const faits = new Set();
      for (let k = 0; k < max; k++) {
        // un choix par SORTE d'abord (une case d'un tableau n'est pas essayée mille fois) : les boutons, puis trois cases
        const choix = [...$$('#bib-barre button[data-valeur], #bib-tableau button[data-valeur], #bib-tableau button[data-sel], #bib-bande button[data-sel], #bib-tableau [data-replier]'),
          ...$$('#bib-tableau table.bib-tab tbody [data-sel]').filter((x, i) => i % 37 === 5).slice(0, 4)]
          .find((x) => vu(x) && !x.disabled && !x.classList.contains('on') && !faits.has(cle(x) + (x.matches('[data-replier]') ? nom(x) : '')));
        if (!choix) break;
        const quoi = nom(choix) || cle(choix);
        faits.add(cle(choix) + (choix.matches('[data-replier]') ? nom(choix) : ''));
        choix.click();
        await image(1); await calme(); await image();
        lireA(`${rub} · ${quoi}`, corps());
      }
      const pq = $$('[data-pourquoi]').find(vu);
      if (pq) { pq.click(); await image(); lireA(`${rub} · Pourquoi ?`, document.querySelector('#bib-pourquoi')); const x = $$('[data-fermer-pourquoi]').find(vu); if (x) { x.click(); await image(1); } }
    }
    return rendu(compte, fautes);
  }

  // une page du bureau (accueil, projets, équipe, paramètres) : la page, ses fenêtres, ses onglets
  async function page() {
    const compte = { flux: 0, lignes: 0, ecrans: 0 }, fautes = [];
    const lireA = (ou, r) => { if (!vu(r)) return; compte.ecrans++; dire(ou, r); for (const x of lire(r, compte)) fautes.push({ ou, ...x }); };
    await pose();
    lireA('la page', document.body);
    for (const [s, ouvert] of [['#ouvrir-nouvelle', '#nouvelle']]) {
      const b = $$(s).find(vu);
      if (!b) continue;
      b.click();
      await image();
      lireA(`fenêtre ${ouvert}`, document.querySelector(ouvert));
      document.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true }));
      await image(1);
    }
    for (const b of $$('main .seg button, main .ptabs button, main .ptabs .navitem, main [role=tab], main .node, main [data-rubrique], main .mfam button').filter(vu).slice(0, 40)) {
      if (!b.isConnected || !vu(b)) continue;
      b.click();
      await image(1); await calme(); await image();
      lireA(`onglet « ${nom(b)} »`, document.body);
    }
    for (let k = 0; k < 30; k++) {
      const d = $$('main details:not([open])').find((x) => vu(x) && !x.dataset.lignesVu);
      if (!d) break;
      d.dataset.lignesVu = '1';
      d.open = true;
      await image();
      lireA(`repli « ${nom(d.querySelector('summary'))} »`, d);
    }
    return rendu(compte, fautes);
  }

  // L'OBSERVATEUR ÉPROUVÉ (js/lignes.js), sur des textes écrits ICI, sans moteur : chacun dans des boîtes de toutes les largeurs.
  // Rend ce que l'œil lit (jugé dehors) et ce que l'observateur ne doit pas faire.
  async function observateur(textes, largeurs, tableaux) {
    const compte = { flux: 0, lignes: 0, ecrans: 0 }, main = document.querySelector('main') || document.body, attendre = (ms) => new Promise((ok) => setTimeout(ok, ms));
    const L = await import(new URL('js/lignes.js', document.baseURI).href).catch(() => null), passes = () => (L && L.bilan() ? L.bilan().passes : -1);
    // l'observateur a fini : une tournée d'images et de minuterie sans qu'il repasse (une machine chargée met ses images où elle peut)
    const calmer = async () => { for (let p = null, k = 0; k < 12 && passes() !== p; k++) { p = passes(); await image(3); await attendre(110); await image(1); } };
    const plat = (t) => t.replace(/[\u2060\u200b]/g, '').replace(/[ \u00a0]+/g, ' ').trim();
    const hote = document.createElement('div');
    hote.style.cssText = 'position:absolute;left:0;top:0;width:900px;background:#fff;font-size:13px;line-height:1.45;color:#111';
    const boites = [];
    for (const [i, t] of textes.entries()) for (const w of largeurs) {
      const e = document.createElement(i % 2 ? 'p' : 'div');
      e.id = `ol-${i}-${w}`;
      e.style.cssText = `margin:0 0 6px;width:${w}px`;
      e.innerHTML = t;
      boites.push({ e, w, ecrit: e.textContent, elements: e.getElementsByTagName('*').length });
      hote.append(e);
    }
    // des tableaux de toutes les largeurs : la correction d'une case élargit sa colonne, donc rétrécit les autres, déjà lues
    for (let w = 210; w <= 520; w += 5) {
      const t = document.createElement('div');
      t.id = `ot-${w}`;
      t.style.cssText = `width:${w}px;margin:0 0 6px`;
      t.innerHTML = `<table style="width:100%;border-collapse:collapse">${tableaux.map((l) => `<tr>${l.map((c) => `<td style="padding:2px 4px">${c}</td>`).join('')}</tr>`).join('')}</table>`;
      hote.append(t);
    }
    const cache = document.createElement('div');           // un onglet, une fenêtre : caché, puis montré
    cache.hidden = true;
    cache.innerHTML = `<p style="margin:0;width:118px">${textes[0]}</p>`;
    hote.append(cache);
    main.append(hote);
    await image(4);
    const etat = (b) => ({ id: b.e.id, w: b.w, change: b.e.textContent !== b.ecrit, texte: plat(b.e.textContent) === plat(b.ecrit), large: b.e.offsetWidth === b.w, seule: b.e.offsetHeight < 28, elements: b.e.getElementsByTagName('*').length === b.elements });
    const r = { flux: lire(hote, compte), boites: boites.map(etat), compte };
    const corrigee = boites.filter((b) => b.e.textContent !== b.ecrit);
    r.corrigees = corrigee.length;
    // --- au repos : aucune passe ne se relance (ni sur ses propres écritures, ni sur une largeur qui oscille)
    const p0 = passes();
    await attendre(900);
    r.repos = passes() - p0;
    // --- caché puis montré
    cache.hidden = false;
    await image(4);
    r.montre = { flux: lire(cache, compte), change: cache.textContent !== `${boites[0].ecrit}` };
    if (!corrigee.length) { hote.remove(); return r; }
    const [a, b, c, d] = [0, 1, 2, 3].map((k) => corrigee[Math.floor((k + 0.5) * corrigee.length / 4)]);
    // --- élargie : le texte revient à l'octet près ; rendue à sa largeur : corrigée comme avant
    const corrige = a.e.textContent;
    a.e.style.width = '890px';
    await calmer();
    r.elargie = a.e.textContent === a.ecrit;
    a.e.style.width = `${a.w}px`;
    await calmer();
    r.resserree = a.e.textContent === corrige;
    // --- sous une sélection, rien ne bouge ; à la copie, le texte est celui qui a été écrit ; lâchée, la boîte est reprise
    const sel = document.getSelection(), avant = b.e.textContent;
    sel.selectAllChildren(b.e);
    b.e.style.width = '890px';
    await calmer();
    r.sousSelection = b.e.textContent === avant && sel.toString().length > 10;
    // (l'événement de la copie, posé par le contrôle : « execCommand » exige un geste de moins de cinq secondes, une machine chargée le perd)
    b.e.dispatchEvent(new ClipboardEvent('copy', { bubbles: true, cancelable: true }));
    const copie = sel.toString();
    r.copie = plat(copie) === plat(b.ecrit) && !/[\u2060\u200b]/.test(copie) && (copie.match(/\u00a0/g) || []).length === (b.ecrit.match(/\u00a0/g) || []).length;
    sel.removeAllRanges();
    await calmer();
    r.lachee = b.e.textContent === b.ecrit;                 // (large : ses lignes finissent bien)
    // --- un texte que l'écran réécrit : le sien, jamais l'ancien
    c.e.textContent = 'Moment repris M = 12,34 kN·m et V = 56,78 kN sur 4 appuis';
    await image(4);
    r.reecrit = plat(c.e.textContent) === 'Moment repris M = 12,34 kN·m et V = 56,78 kN sur 4 appuis';
    r.reecritFlux = lire(c.e, compte);
    c.e.style.width = '890px';
    await calmer();
    r.reecritLarge = c.e.textContent === 'Moment repris M = 12,34 kN·m et V = 56,78 kN sur 4 appuis';
    // --- retirée de la page : son texte lui est rendu ; remise : corrigée comme avant
    const tenue = d.e.textContent;
    d.e.remove(); await image(2);
    const rendue = d.e.textContent === d.ecrit;
    hote.append(d.e); await image(3);
    r.remise = rendue && d.e.textContent === tenue;
    // --- une fenêtre fermée, la page tournée, puis rouverte : corrigée à sa nouvelle largeur ; revenue à la première, comme avant
    // (les minuteries éteintes le temps de l'essai : la reprise vient des images qui suivent l'ouverture, pas d'une attente)
    const p = cache.firstElementChild, premiere = p.textContent, etats = [], minuterie = window.setTimeout;
    await calmer();
    window.setTimeout = () => 0;
    try {
      for (const w of ['96px', '890px', '118px']) { cache.hidden = true; await image(2); p.style.width = w; await image(2); cache.hidden = false; await image(3); etats.push({ t: p.textContent, flux: lire(cache, compte) }); }
    } finally { window.setTimeout = minuterie; }
    r.rouverte = { large: etats[1].t === boites[0].ecrit, pareille: etats[2].t === premiere, flux: etats.flatMap((x) => x.flux) };
    // --- la police du site arrive après le texte : les mots s'élargissent, la boîte garde sa largeur ; rien d'autre ne le dit
    hote.style.letterSpacing = '.4px';
    await image(4);
    r.police = { avant: lire(hote, compte) };
    document.fonts.dispatchEvent(new Event('loadingdone'));
    await image(4);
    r.police.apres = lire(hote, compte);
    hote.remove();
    await image(2);
    r.bilan = L ? L.bilan() : null;
    return r;
  }
  // au repos, l'observateur ne se relance pas (deux boîtes qui se renvoient leur largeur tourneraient sans fin) : ses passes en une
  // demi-seconde, l'écran laissé tel que la visite l'a mis ; 0 sur un site qui n'a pas ce fichier
  async function repos() {
    const L = await import(new URL('js/lignes.js', document.baseURI).href).catch(() => null), passes = () => ((L && L.bilan && L.bilan()) || { passes: 0 }).passes;
    const attendre = (ms) => new Promise((ok) => setTimeout(ok, ms));
    await attendre(250);
    const a = passes();
    await attendre(500);
    return passes() - a;
  }
  window.__lignes = { lire, etabli, messages, bibliotheque, page, observateur, repos, image };
};

// Les textes de l'épreuve de l'observateur : une phrase par famille de la règle, avec ses gras, ses indices, sa pastille
const EPREUVE = [
  'La poutre tient : M<sub>Ed</sub> = 40,85 kN·m, soit 74 % de M<sub>Rd</sub> = 55,20 kN·m (EN 1993-1-1, § 6.2.5).',
  '<b>Choix du bureau</b> : 5 montants de 1\u202f100 mm, 7 combinaisons, tableau 3.3 et annexe A de l\'EN 1991-1-1 § 4.3.3.5.3.',
  'h<sub>min</sub> = 0,0 + 5,5 = 5,5 cm ≤ h = 20 cm ; A<sub>s,néc</sub> = 120 mm² ≤ A<sub>s</sub> = 785 mm²',
  'V⁰<sub>Rk,c</sub> = k<sub>9</sub> · d<sup>α</sup> · l<sub>f</sub><sup>β</sup> · √f<sub>ck</sub> · c₁<sup>1,5</sup> = 2,4 × 16<sup>0,1</sup> × 80<sup>0,07</sup> × √30 × 60<sup>1,5</sup> = 8\u202f210 N',
  'Rupture du cône : N<sub>Rk,c</sub> = N⁰Rk,c·(Ac,N/A⁰c,N)·ψs,N·ψre,N·ψec,N·ψM,N / γ<sub>Mc</sub> = 41,30 kN',
  'EN 1993-1-8:2005, § 6.2.4.1(6), tableau 6.2, figure 6.11 : boulons de classe 10.9, 2 rangées de 4 boulons M20.',
  'état du classeur : « PAS OK » (le classeur dirait « OK ») · Ø12 e 150 mm · garde-corps de 3,60 m en 4 travées de 0,90 m',
  'Contrainte <b>σ<sub>éq</sub> = 177,8 N/mm²</b> ≤ 235 N/mm², de 40,85 / 55,20 &lt; 1 : l\'assemblage tient <span class="chip p">74 %</span>',
  'Flambement par flexion autour de l\'axe y-y du profilé et autour de l\'axe z-z',
  'Charges réparties en kN/m sur la travée et moments repris en kN·m aux appuis et/ou au droit des charges',
  'c<sub>min,b</sub> = max(Ø ; d<sub>g</sub> + 5 ; 10)<span style="display:inline-block">= max(16 ; 20 ; 10)</span>',
];
// (un tableau de calcul : une vérification et son sous-titre, une valeur, une limite)
const TABLEAU = [
  ['<b>Cadre C1</b><span style="display:block">5,00 Ø10 par mètre · 0,617 kg/m</span>', 'σ<sub>éq</sub> = 177,8 N/mm²', 'σ<sub>adm</sub> = 235,0 N/mm²'],
  ['<b>Lit 1 inf.</b><span style="display:block">3 Ø20 · 2,466 kg/m</span>', 'M<sub>Ed</sub> = 40,85 kN·m', 'M<sub>Rd</sub> = 1\u202f110,6 kN·m'],
  ['<b>Flambement</b><span style="display:block">courbe b · λ = 0,514 · χ = 0,878 · 2 appuis</span>', 'N<sub>Ed</sub> = 500 kN', 'N<sub>b,y,Rd</sub> = 794,0 kN'],
];
const LARGEURS = [...Array.from({ length: 30 }, (_, i) => 62 + 13 * i), 890];          // de 62 à 439 px, puis une ligne

// ================================================================ hors de la page : juger
// Les fautes d'un flux lu (la règle : C, js/coupures.js du dépôt). Rend [{ sorte, motif, a, b }] — a, b : ce que l'œil lit
// au bout de la ligne et au début de la suivante.
const TOLERANCE = 1.5;                                    // (px : la largeur d'une ligne se mesure mot par mot)
const FAMILLES = [
  ['« = » ou relation, puis sa valeur', /« = » devant|après une relation|dans une formule repliée/],
  ['un nombre et son unité ou sa chose', /nombre et son mot|milliers|signe et son nombre/],
  ['une désignation et son numéro', /désignation|référence/],
  ['« = », « · », ponctuation ou signe en tête', /avant/],
  ['après une ouvrante', /ouvrante/],
  ['un mot ou un nombre coupé en deux', /coupé en deux/],
  ['une ligne plus large que sa boîte', /plus large/],
];
const familleDe = (motif) => (FAMILLES.find(([, r]) => r.test(motif)) || ['autre'])[0];

function jugerFlux(C, f) {
  if (f.flexible) {
    const fin = [...f.a].pop();
    return f.a.endsWith('=') || C.RELATIONS.has(fin) ? [{ motif: 'dans une formule repliée : la ligne finit par « = » ou une relation', a: f.a, b: f.b }] : [];
  }
  const M = f.mots, ts = M.map((m) => m.t), fautes = [];
  // l'espace de cette boîte : la médiane des écarts entre deux mots d'une même ligne
  const ecarts = [];
  for (let i = 0; i + 1 < M.length; i++) if (M[i + 1].n1 === M[i].n2 && M[i + 1].g > M[i].d) ecarts.push(M[i + 1].g - M[i].d);
  ecarts.sort((a, b) => a - b);
  const esp = ecarts.length ? ecarts[Math.floor(ecarts.length / 2)] : 3.5;
  const at = (i, j) => M.slice(i, j).map((m, k) => ({ t: m.t, l: m.l, k: i + k }));
  // les mêmes, tenus par leurs insécables (« 177,8 N/mm² » d'un bloc), comme la règle des notes les reçoit : { t, l, de, a }
  const blocs = (i, j) => {
    const out = [];
    const bloc = (de, a) => { let l = 0; for (let k = de; k < a; k++) l += M[k].l + (k + 1 < a ? esp : 0); return { t: ts.slice(de, a).join('\u00a0'), l, de, a }; };
    for (let de = i, k = i; k < j; k++) if (!M[k].colle || k === j - 1) { out.push(bloc(de, k + 1)); de = k + 1; }
    return { out, scinder: (x, p) => { const n = x.t.slice(0, p).split('\u00a0').length; return [bloc(x.de, x.de + n), bloc(x.de + n, x.a)]; } };
  };
  const tient = (W) => (as) => as.reduce((s, a) => s + a.l, 0) + esp * (as.length - 1) <= W;
  // le groupe (aucune coupure permise dedans) qui contient la coupure i | i + 1, et ses coupures de secours à la largeur W
  const secoursAdmis = (i) => {
    let d = i, e = i + 1;
    while (d > 0 && (M[d - 1].colle || C.motif(ts, d - 1, C.FIN) !== null)) d--;
    while (e + 1 < M.length && (M[e].colle || C.motif(ts, e, C.FIN) !== null)) e++;
    const g = at(d, e + 1);
    if (tient(f.W - TOLERANCE)(g)) return false;           // le groupe tient dans sa boîte : rien à couper
    return [-TOLERANCE, 0, TOLERANCE].some((t) => {
      let k = d;
      for (const m of C.secours(g, tient(f.W + t), { convention: C.FIN, texte: (a) => a.t })) { k += m.length; if (k === i + 1) return true; }
      const b = blocs(d, e + 1);
      return C.secours(b.out, tient(f.W + t), { convention: C.FIN, texte: (a) => a.t, insecables: (a) => C.positionsInsecables(a.t), scinder: b.scinder })
        .some((l) => l[l.length - 1].a === i + 1);
    });
  };
  const bout = (i) => ts.slice(Math.max(0, i - 3), i + 1).join(' ').slice(-46), tete = (i) => ts.slice(i, i + 4).join(' ').slice(0, 46);
  for (let i = 0; i + 1 < M.length; i++) {
    if (M[i + 1].n1 === M[i].n2 || M[i].hors || M[i + 1].hors) continue;
    const m = C.motif(ts, i, C.FIN);
    if (m === null || secoursAdmis(i)) continue;
    fautes.push({ motif: m, a: bout(i), b: tete(i + 1) });
  }
  // une ligne plus large que sa boîte, alors qu'une espace pouvait la couper (un groupe tenu qui n'a pas eu son repli de secours)
  if (f.bord) {
    const lignes = new Map();
    for (const m of M) if (!m.hors && m.n1 === m.n2) lignes.set(m.n1, [...(lignes.get(m.n1) || []), m]);
    for (const l of lignes.values()) if (l.length > 1 && l[l.length - 1].d > f.bord + 2.5) fautes.push({ motif: 'une ligne plus large que sa boîte', a: l.map((m) => m.t).join(' ').slice(-46), b: '' });
  }
  for (const m of M) {
    if (!m.coupes || m.hors) continue;
    for (const k of m.coupes) {
      const a = (m.t[k - 1] === '\u200b' ? m.t[k - 2] : m.t[k - 1]) || '';      // (la césure sans largeur que l'écran a pu poser après un signe)
      // un mot composé (« garde- » ⏎ « corps ») : deux lettres au moins de chaque côté du trait — pas un axe (« y-y »)
      if (/[-\u2010–—]/.test(a) && [k - 3, k - 2, k, k + 1].every((q) => C.estLettre(m.t[q]))) continue;
      // un BLOC posé dans la ligne sans espace devant lui (« = max(16 ; 10 ; 10) » d'une bibliothèque) passe à la ligne d'un seul tenant :
      // comme dans une ligne de calcul, seule la fin de la ligne qu'il quitte se juge
      if (m.poses && m.poses.includes(k) && a !== '=' && !C.RELATIONS.has(a)) continue;
      if (m.l > f.W - TOLERANCE && (C.PRODUITS.includes(a) || a === C.DIVISION)) continue;        // R3 : la formule est plus large que sa boîte
      fautes.push({ motif: 'un mot ou un nombre coupé en deux', a: m.t.slice(0, k).slice(-40), b: m.t.slice(k).slice(0, 40) });
    }
  }
  return fautes;
}

// ================================================================ les états joués
const lireJson = (f) => JSON.parse(fs.readFileSync(f, 'utf8'));
// Les cas de référence d'un module dont l'état s'ouvre ; ``tout`` faux : ceux qui, ensemble, montrent ``part`` de tout ce que
// les cas montrent (les libellés du résultat et des fenêtres de calcul, les gestes offerts) — le plus riche d'abord.
function etats(cle, tout, part = Number(process.env.LIGNES_PART) || 0.93) {
  const f = path.join(REFERENCES, `${cle}.json`);
  if (!fs.existsSync(f)) return { cas: [], messages: [], sur: 0 };
  const cas = lireJson(f).cas.filter((c) => c.photo && c.photo.etat && typeof c.photo.etat === 'object');
  const messages = [...new Set(cas.flatMap((c) => c.photo.messages || []).filter((m) => typeof m === 'string' && m.includes(' ')))];
  const traits = cas.map((c) => {
    const s = new Set();
    const lire = (o, k) => {
      if (typeof o === 'string') { const t = o.replace(/\d+([.,\u202f ]\d+)*/g, '#').trim(); if (/\p{L}/u.test(t)) s.add(k + t); } else if (o && typeof o === 'object') Object.values(o).forEach((x) => lire(x, k));
    };
    for (const k of ['resultat', 'calculs', 'elements']) lire(c.photo[k], k);
    for (const a of c.photo.actions || []) s.add(`a${String(a).replace(/\d+/g, '#')}`);
    return s;
  });
  if (tout) return { cas, messages, sur: cas.length };
  const total = new Set(traits.flatMap((s) => [...s])), vus = new Set(), pris = [];
  while (vus.size < part * total.size) {
    let m = -1, g = 0;
    traits.forEach((s, i) => { if (pris.includes(i)) return; let n = 0; for (const x of s) if (!vus.has(x)) n++; if (n > g) { g = n; m = i; } });
    if (m < 0) break;
    pris.push(m);
    for (const x of traits[m]) vus.add(x);
  }
  return { cas: pris.map((i) => cas[i]), messages, sur: cas.length };
}

// ================================================================ jouer
// { navigateur, BASE, OUT, verif, cle (« poutre », « pages », « biblio_acier ») ou null (tout), pretEcran, echecEcran, montage, semerBasePrix }
async function jouer({ navigateur, BASE, verif, cle, pretEcran, echecEcran, montage, semerBasePrix }) {
  const C = await import(pathToFileURL(path.join(__dirname, 'js', 'coupures.js')).href);
  const TOUT = process.env.LIGNES === 'tout';
  const voulus = (process.env.LIGNES_FORMATS || '').split(',').filter(Boolean);
  const formats = FORMATS.filter((f) => !voulus.length || voulus.includes(f.cle));
  const releve = {}, textes = [];
  // UNE page pour tous les formats : le moteur met des dizaines de secondes à démarrer. On change la taille de la page, le doigt et
  // le mode mobile, puis chaque écran est rouvert à ce format (les mêmes fautes qu'une page neuve par format : vérifié le 23/12/2026)
  const ctx = await navigateur.newContext({ viewport: null });
  await ctx.addInitScript(outilsDePage);
  if (process.env.LIGNES_TEXTES) await ctx.addInitScript(() => { window.__lignesTextes = true; });
  if (TOUT) await ctx.addInitScript(() => { window.__lignesTout = true; });
  if (semerBasePrix) await semerBasePrix(ctx);
  const pg = await ctx.newPage(), cdp = await ctx.newCDPSession(pg);
  let erreurs = [];
  pg.on('pageerror', (e) => erreurs.push(e.message));
  pg.on('dialog', (d) => d.dismiss().catch(() => {}));
  const mettre = async (F) => {
    await cdp.send('Emulation.setDeviceMetricsOverride', { width: F.w, height: F.h, deviceScaleFactor: 1, mobile: F.tel });
    await cdp.send('Emulation.setTouchEmulationEnabled', { enabled: F.doigt, maxTouchPoints: F.doigt ? 5 : 1 });
  };
  await mettre(formats[0]);
  const accueil = async () => { await pg.goto(`${BASE}/`); await pretEcran(pg); };
  await accueil();
  const { MODULES, BIBLIOTHEQUES } = await pg.evaluate(async () => { const m = await import('./js/modules.js'); return { MODULES: m.MODULES, BIBLIOTHEQUES: m.BIBLIOTHEQUES }; });
  const toutes = ['observateur', ...Object.keys(MODULES).filter((k) => !MODULES[k].vers), 'pages', ...Object.keys(BIBLIOTHEQUES).map((k) => `biblio_${k}`)];
  const cles = cle === 'pages' ? ['observateur', 'pages'] : cle ? [cle] : toutes;      // (l'observateur seul : quelques secondes, avec les pages)
  // aller à une page du site PAR l'application (un clic : le moteur reste démarré), puis attendre l'écran prêt
  const aller = async (href) => {
    const m0 = await montage(pg);
    await pg.evaluate((h) => { const a = document.createElement('a'); a.href = h; a.id = 'passage-lignes'; a.textContent = '.'; a.style.cssText = 'position:fixed;left:0;top:0;z-index:2147483647'; document.body.append(a); a.click(); a.remove(); }, href);
    await pretEcran(pg, { apres: m0 });
    return echecEcran(pg);
  };
  for (const F of formats) {
    erreurs = [];
    await mettre(F);
    for (const k of cles) {
      const r = { ecrans: 0, flux: 0, lignes: 0, etats: 0, fautes: [] };
      const verser = (etat, x) => {
        for (const c of ['ecrans', 'flux', 'lignes']) r[c] += x.compte[c];
        r.etats++;
        if (process.env.LIGNES_TEXTES) textes.push(...x.textes.map(([ou, t]) => [k, F.cle, etat, ou, t]));
        for (const f of x.fautes) for (const q of jugerFlux(C, f)) r.fautes.push({ etat, ou: f.ou, lieu: f.lieu, ...q });
      };
      let plantage = '';
      try {
        if (k === 'observateur') {
          if (F !== formats[0]) continue;                   // (des boîtes de largeur donnée : le format n'y change rien)
          const o = await pg.evaluate(([t, l, b]) => window.__lignes.observateur(t, l, b), [EPREUVE, LARGEURS, TABLEAU]);
          const juger = (l) => l.flatMap((f) => jugerFlux(C, f).map((q) => ({ ...q, lieu: f.lieu })));
          const mal = juger(o.flux), n = EPREUVE.length * LARGEURS.length, autres = (c) => o.boites.filter((b) => !b[c]).map((b) => b.id);
          verif(`lignes · observateur : ${n} boîtes (${EPREUVE.length} phrases, une par famille de la règle, de ${LARGEURS[0]} à ${LARGEURS[LARGEURS.length - 2]} px) et un tableau de calcul à 63 largeurs : aucune ligne ne finit mal, aucun nombre coupé ; ${o.corrigees} boîtes corrigées`,
            !mal.length && o.corrigees > n / 4 && !((o.bilan || {}).abandons), `${mal.length} faute(s), ${(o.bilan || {}).abandons || 0} boîte(s) reprise(s) pour rien ·${mal.slice(0, 5).map((x) => `[${x.lieu}] « ${x.a} » ⏎ « ${x.b} » (${x.motif})`).join(' ; ')}`);
          verif('lignes · observateur : chaque boîte garde ses mots, ses éléments et sa largeur ; une phrase qui tient sur une ligne garde son texte à l\'octet près',
            !autres('texte').length && !autres('elements').length && !autres('large').length && o.boites.some((b) => b.seule) && !o.boites.some((b) => b.seule && b.change),
            JSON.stringify({ seules: o.boites.filter((b) => b.seule).length, texte: autres('texte').slice(0, 4), elements: autres('elements').slice(0, 4), large: autres('large').slice(0, 4) }));
          verif('lignes · observateur : élargie, une boîte retrouve son texte à l\'octet près ; resserrée, la même correction ; un texte caché se corrige quand il paraît',
            o.elargie === true && o.resserree === true && o.montre.change && !juger(o.montre.flux).length, JSON.stringify({ elargie: o.elargie, resserree: o.resserree, montre: o.montre.change }));
          verif('lignes · observateur : au repos, aucune passe (pas de boucle) ; une sélection en cours ne bouge pas ; la copie rend le texte écrit par le site ; lâchée, la boîte est reprise',
            o.repos === 0 && o.sousSelection && o.copie && o.lachee, JSON.stringify({ repos: o.repos, sousSelection: o.sousSelection, copie: o.copie, lachee: o.lachee }));
          verif('lignes · observateur : un texte que l\'écran réécrit reste le sien (corrigé à son tour), une boîte retirée puis remise aussi',
            o.reecrit && o.reecritLarge && o.remise && !juger(o.reecritFlux || []).length, JSON.stringify({ reecrit: o.reecrit, reecritLarge: o.reecritLarge, remise: o.remise, bilan: o.bilan }));
          verif('lignes · observateur : une fenêtre fermée, resserrée ou élargie, puis rouverte : ses lignes finissent bien à sa nouvelle largeur, son texte d\'origine revient quand il tient',
            !!o.rouverte && o.rouverte.large && o.rouverte.pareille && !juger(o.rouverte.flux).length, JSON.stringify(o.rouverte && { large: o.rouverte.large, pareille: o.rouverte.pareille }));
          const police = o.police ? [juger(o.police.avant).length, juger(o.police.apres).length] : [0, -1];
          verif(`lignes · observateur : une police arrivée après le texte (des mots plus larges dans la même boîte : ${police[0]} lignes finissent mal) : tout est repris`, police[0] > 10 && police[1] === 0, JSON.stringify(police));
          continue;
        }
        if (k === 'pages') {
          for (const p of ['', 'projets', 'equipe', 'parametres']) { const e = await aller(`${BASE}/${p}`); if (e) throw new Error(`${p || 'accueil'} : ${e}`); await pg.waitForTimeout(p === 'parametres' ? 1500 : 200); verser(p || 'accueil', await pg.evaluate(() => window.__lignes.page())); }
        } else if (k.startsWith('biblio_')) {
          const e = await aller(`${BASE}/${BIBLIOTHEQUES[k.slice(7)].page}`);
          if (e) throw new Error(e);
          verser(k, await pg.evaluate((n) => window.__lignes.bibliotheque(n), TOUT ? 120 : 30));
        } else {
          const E = etats(k, TOUT), page = MODULES[k].page;
          const suite = [{ nom: 'note neuve', id: null }, ...E.cas.map((c, i) => ({ nom: c.nom, id: `lignes-${k}-${i}`, etat: c.photo.etat }))];
          for (const s of suite) {
            if (s.id) await pg.evaluate(({ s, k }) => { const t = Date.now(); localStorage.setItem('stab.notes.v1', JSON.stringify({ [s.id]: { id: s.id, module: k, nom: 'Lignes', chantier: 'Résidence Les Tilleuls', dossier: '', indice: 'A', cree: t, modifie: t, etat: s.etat, resume: null, vignette: '' } })); }, { s, k });
            const e = await aller(s.id ? `${BASE}/${page}?note=${s.id}` : `${BASE}/${page}`);
            if (e) throw new Error(`${s.nom} : ${e}`);
            verser(s.nom, await pg.evaluate((tel) => window.__lignes.etabli(tel), F.tel));
          }
          if (E.messages.length) verser('messages', await pg.evaluate((t) => window.__lignes.messages(t), E.messages));
          await pg.evaluate(() => localStorage.removeItem('stab.notes.v1'));
        }
        r.repos = await pg.evaluate(() => window.__lignes.repos());
      } catch (e) { plantage = String((e && e.message) || e).split('\n')[0]; await accueil().catch(() => {}); }
      const coupes = r.fautes.filter((x) => familleDe(x.motif) === 'un mot ou un nombre coupé en deux'), fins = r.fautes.filter((x) => !coupes.includes(x));
      const dire = (l) => l.slice(0, 4).map((x) => `[${x.etat.slice(0, 30)} · ${x.ou}] « ${x.a} » ⏎ « ${x.b} » (${x.motif}, ${x.lieu})`).join(' ; ');
      const lus = `${r.etats} état(s), ${r.ecrans} écrans, ${r.lignes} lignes lues`;
      if (F.mesure) console.log(`MESURE  lignes · ${k} · ${F.nom} (non bloquant) : ${fins.length} fin(s) de ligne interdite(s), ${coupes.length} mot(s) coupé(s) — ${lus}${plantage ? ` · ${plantage}` : ''}`);
      else {
        verif(`lignes · ${k} · ${F.nom} : aucune ligne ne finit par « = », un nombre sans son unité ou une désignation sans son numéro`, !plantage && !fins.length && r.lignes > 0, `${plantage || `${fins.length} faute(s)`} — ${lus} ${dire(fins)}`);
        verif(`lignes · ${k} · ${F.nom} : aucun mot, aucun nombre coupé en deux`, !plantage && !coupes.length, `${plantage || `${coupes.length} faute(s)`} ${dire(coupes)}`);
        verif(`lignes · ${k} · ${F.nom} : au repos, l'observateur ne se relance pas`, !plantage && r.repos <= 2, `${plantage || `${r.repos} passes en une demi-seconde`}`);
      }
      (releve[k] = releve[k] || {})[F.cle] = { ...r, plantage };
    }
    if (!F.mesure) verif(`lignes · ${cle || 'tout'} · ${F.nom} : aucune erreur JavaScript`, !erreurs.length, erreurs.join(' | ').slice(0, 300));
  }
  await ctx.close();
  if (process.env.LIGNES_TEXTES) {
    fs.mkdirSync(process.env.LIGNES_TEXTES, { recursive: true });
    fs.writeFileSync(path.join(process.env.LIGNES_TEXTES, `textes_${cle || 'tout'}.json`), JSON.stringify(textes));
  }
  if (process.env.LIGNES_RELEVE) {
    fs.mkdirSync(process.env.LIGNES_RELEVE, { recursive: true });
    for (const [k, x] of Object.entries(releve)) fs.writeFileSync(path.join(process.env.LIGNES_RELEVE, `lignes_${k}.json`), JSON.stringify(x, null, 1));
  }
  return releve;
}

module.exports = { jouer, jugerFlux, outilsDePage, etats, familleDe, FAMILLES, FORMATS };
