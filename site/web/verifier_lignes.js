// LES LIGNES DE L'ÉCRAN, comme l'œil les lit (lot DH, étape 5, E1 — le défaut (3) du bureau, « une valeur coupée de son
// “ = ” en fin de ligne », à l'écran). Bloc « lignes » du harnais : verifier_site.js le joue, seul (« lignes »), par module
// (« lignes:<clé> » ; les pages communes : « lignes:pages » ; les bibliothèques : « lignes:biblio_<k> »).
//
//   node site/web/verifier_site.js http://127.0.0.1:8770 <captures> lignes:poutre
//   LIGNES=tout …             chaque cas de référence du module (sinon les cas qui, ensemble, montrent presque tout)
//   LIGNES_PART=0.7 …         un choix plus court des cas de référence (0,93 de ce qu'ils montrent par défaut)
//   LIGNES_FORMATS=tel,pc …   ces formats seulement
//   LIGNES_RELEVE=<dossier> … écrit <dossier>/lignes_<clé>.json : chaque faute, et le compte des écrans et des lignes lues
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
//   - un MOT ou un NOMBRE coupé en deux (« 5, » ⏎ « 5 », « RÉSULT » ⏎ « AT »), sauf au trait d'union d'un mot composé
//     (« garde- » ⏎ « corps » ; pas « y- » ⏎ « y ») et, dans une formule plus large que sa boîte, à un signe de produit ou de division (R3).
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
  // de la même ligne descend ou monte, mais il suit)
  const nouvelle = (p, r) => r.left < p.right - 1 && r.top + r.bottom > p.top + p.bottom + 4;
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
        if (p.a) { m = m || { t: '', fr: [] }; m.fr.push({ a: p.a, k: m.t.length }); m.t += net(p.a.textContent) || '\u25a3'; continue; }
        const d = p.n.data;
        for (let i = 0; i < d.length;) {
          if (BLANC.test(d[i])) { if (m) { mots.push(m); m = null; } i++; continue; }
          let j = i;
          while (j < d.length && !BLANC.test(d[j])) j++;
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
              }
            }
            if (x.n1 < 0) { x.n1 = ligne; x.g = r.left; }
            prec = r;
            x.n2 = ligne; x.d = r.right; x.l += r.width;
            large = Math.max(large, r.right - R[0].left);
            if (c && (r.bottom > c.b + 1 || r.top < c.h - 1)) x.hors = true;
          });
        }
        if (x.n1 >= 0) lus.push(x);
      }
      const W = anonyme ? Math.max(...R.map((r) => r.right)) - Math.min(...R.map((r) => r.left)) : e.clientWidth - s.pg - s.pd;
      if (W < 8) return;                       // (un texte pour lecteur d'écran, dans une boîte d'un pixel)
      const r1 = (v) => Math.round(v * 10) / 10;
      sortie.push({ lieu: lieu(e), W: r1(W), mots: lus.map((x) => ({ t: x.t, l: r1(x.l), n1: x.n1, n2: x.n2, g: r1(x.g), d: r1(x.d), ...(x.coupes.length ? { coupes: x.coupes } : {}), ...(x.hors ? { hors: true } : {}) })) });
    };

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
          if (s.d === 'contents' || s.d === 'inline') { enfants(n); continue; }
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
  const vu = (e) => !!e && e.isConnected && e.checkVisibility(VIS);
  const $$ = (s, r = document) => [...r.querySelectorAll(s)];
  const jusqua = async (f, ms) => { const t0 = performance.now(); while (performance.now() - t0 < ms) { const x = f(); if (x) return x; await new Promise((ok) => setTimeout(ok, 30)); } return null; };
  // le même texte à la même largeur ne se relit pas d'un état à l'autre (une bulle d'aide, une rubrique, une fenêtre inchangée) :
  // les écrans se succèdent dans la même page, qui garde ce qui a déjà été lu
  const lus = new Set();
  const dejaLu = (sorte, t) => { const k = `${sorte}|${innerWidth}|${t}`; if (lus.has(k)) return true; lus.add(k); return false; };
  const calme = () => jusqua(() => !document.querySelector('.calcule.on') && document.querySelector('#bib-corps[aria-busy="true"]') === null, 60000);
  const nom = (e) => net((e && e.textContent) || '').slice(0, 40);

  async function etabli(tel) {
    const compte = { flux: 0, lignes: 0, ecrans: 0 }, fautes = [];
    const lireA = (ou, r) => { if (!vu(r)) return; compte.ecrans++; for (const x of lire(r, compte)) fautes.push({ ou, ...x }); };
    const deplier = async (ou, r) => {       // chaque repli d'un cadre (details), un à un ; il reste ouvert
      for (let k = 0; k < 40; k++) {
        const d = $$('details:not([open])', r).find((x) => vu(x) && !x.dataset.lignesVu && x.querySelector(':scope > summary'));
        if (!d) return;
        d.dataset.lignesVu = '1';
        if (dejaLu('repli', d.textContent)) continue;
        d.querySelector(':scope > summary').click();
        await image();
        if (vu(d)) lireA(`${ou} · repli « ${nom(d.querySelector(':scope > summary'))} »`, d);
      }
    };
    const fermer = async () => { const x = document.querySelector('.flyout.on [data-fermer]'); if (x) { x.click(); await image(1); } };
    const onglet = async (o) => { if (!tel) return; const b = document.querySelector(`.mtabs [data-onglet="${o}"]`); if (b) { b.click(); await image(); } };
    const phrase = document.body.dataset.disposition === 'phrase';
    lireA('la page', document.body);
    // ---- les données : chaque rubrique (une seule est ouverte à la fois), ses replis, ses menus
    await onglet('donnees');
    const secs = $$('#donnees .sec > .sechd');
    for (let i = 0; i < secs.length; i++) {
      const h = $$('#donnees .sec > .sechd')[i];
      if (!h || !vu(h) || dejaLu('rubrique', h.parentElement.textContent)) continue;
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
      if (!o || (f && dejaLu('fenêtre', f.textContent))) continue;
      o.click();
      await image();
      const v = document.getElementById(`ck-${k}`);
      if (vu(v)) { lireA(`fenêtre · ${k}`, v); await deplier(`fenêtre · ${k}`, v); }
      await fermer();
    }
    const pks = [...new Set($$('#resultat [data-pk], #donnees [data-pk]').filter((x) => !x.disabled).map((x) => x.dataset.pk))].slice(0, 6);
    for (const k of pks) {
      const o = $$(`[data-pk="${CSS.escape(k)}"]:not(.flyout)`).find((x) => !x.closest('.flyout'));
      if (!o || dejaLu('sélecteur', k.replace(/\d+/g, '#') + net(o.textContent))) continue;
      o.click();
      const v = await jusqua(() => { const x = document.getElementById(`pk-${k}`); return vu(x) ? x : null; }, 30000);
      await image();
      if (v) lireA(`sélecteur · ${k}`, v);
      await fermer();
    }
    return { compte, fautes };
  }

  // les messages (toasts) : les refus que le moteur sait rendre, dits par la page elle-même
  async function messages(textes) {
    const compte = { flux: 0, lignes: 0, ecrans: 0 }, fautes = [];
    const { toast } = await import(new URL('js/commun.js', document.baseURI).href);
    for (const t of textes) {
      toast(t, true);
      await image(2);
      const e = document.getElementById('toast');
      if (vu(e)) { compte.ecrans++; for (const x of lire(e, compte)) fautes.push({ ou: 'message', ...x }); }
    }
    const e = document.getElementById('toast');
    if (e) e.hidden = true;
    return { compte, fautes };
  }

  // une bibliothèque : chaque rubrique, puis chacun de ses choix (segments, vues, onglets, cas, premières cases), « Pourquoi ? »
  async function bibliotheque(max) {
    const compte = { flux: 0, lignes: 0, ecrans: 0 }, fautes = [];
    const lireA = (ou, r) => { if (!vu(r)) return; compte.ecrans++; for (const x of lire(r, compte)) fautes.push({ ou, ...x }); };
    const corps = () => document.querySelector('#bib-corps');
    const cle = (e) => [e.dataset.sel || '', e.dataset.valeur || '', e.dataset.param || (e.closest('[data-param]') || { dataset: {} }).dataset.param || '', e.dataset.onglet || ''].join('|');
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
    return { compte, fautes };
  }

  // une page du bureau (accueil, projets, équipe, paramètres) : la page, ses fenêtres, ses onglets
  async function page() {
    const compte = { flux: 0, lignes: 0, ecrans: 0 }, fautes = [];
    const lireA = (ou, r) => { if (!vu(r)) return; compte.ecrans++; for (const x of lire(r, compte)) fautes.push({ ou, ...x }); };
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
    return { compte, fautes };
  }
  window.__lignes = { lire, etabli, messages, bibliotheque, page, image };
};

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
  const tient = (W) => (as) => as.reduce((s, a) => s + a.l, 0) + esp * (as.length - 1) <= W;
  // le groupe (aucune coupure permise dedans) qui contient la coupure i | i + 1, et ses coupures de secours à la largeur W
  const secoursAdmis = (i) => {
    let d = i, e = i + 1;
    while (d > 0 && C.motif(ts, d - 1, C.FIN) !== null) d--;
    while (e + 1 < M.length && C.motif(ts, e, C.FIN) !== null) e++;
    const g = at(d, e + 1);
    if (tient(f.W - TOLERANCE)(g)) return false;           // le groupe tient dans sa boîte : rien à couper
    return [-TOLERANCE, 0, TOLERANCE].some((t) => {
      let k = d;
      for (const m of C.secours(g, tient(f.W + t), { convention: C.FIN, texte: (a) => a.t })) { k += m.length; if (k === i + 1) return true; }
      return false;
    });
  };
  const bout = (i) => ts.slice(Math.max(0, i - 3), i + 1).join(' ').slice(-46), tete = (i) => ts.slice(i, i + 4).join(' ').slice(0, 46);
  for (let i = 0; i + 1 < M.length; i++) {
    if (M[i + 1].n1 === M[i].n2 || M[i].hors || M[i + 1].hors) continue;
    const m = C.motif(ts, i, C.FIN);
    if (m === null || secoursAdmis(i)) continue;
    fautes.push({ motif: m, a: bout(i), b: tete(i + 1) });
  }
  for (const m of M) {
    if (!m.coupes || m.hors) continue;
    for (const k of m.coupes) {
      const a = (m.t[k - 1] === '\u200b' ? m.t[k - 2] : m.t[k - 1]) || '';      // (la césure sans largeur que l'écran a pu poser après un signe)
      // un mot composé (« garde- » ⏎ « corps ») : deux lettres au moins de chaque côté du trait — pas un axe (« y-y »)
      if (/[-\u2010–—]/.test(a) && [k - 3, k - 2, k, k + 1].every((q) => C.estLettre(m.t[q]))) continue;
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
  const releve = {};
  // UNE page pour tous les formats : le moteur met des dizaines de secondes à démarrer. On change la taille de la page, le doigt et
  // le mode mobile, puis chaque écran est rouvert à ce format (les mêmes fautes qu'une page neuve par format : vérifié le 23/12/2026)
  const ctx = await navigateur.newContext({ viewport: null });
  await ctx.addInitScript(outilsDePage);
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
  const toutes = [...Object.keys(MODULES).filter((k) => !MODULES[k].vers), 'pages', ...Object.keys(BIBLIOTHEQUES).map((k) => `biblio_${k}`)];
  const cles = cle ? [cle] : toutes;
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
        for (const f of x.fautes) for (const q of jugerFlux(C, f)) r.fautes.push({ etat, ou: f.ou, lieu: f.lieu, ...q });
      };
      let plantage = '';
      try {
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
      } catch (e) { plantage = String((e && e.message) || e).split('\n')[0]; await accueil().catch(() => {}); }
      const coupes = r.fautes.filter((x) => familleDe(x.motif) === 'un mot ou un nombre coupé en deux'), fins = r.fautes.filter((x) => !coupes.includes(x));
      const dire = (l) => l.slice(0, 4).map((x) => `[${x.etat.slice(0, 30)} · ${x.ou}] « ${x.a} » ⏎ « ${x.b} » (${x.motif}, ${x.lieu})`).join(' ; ');
      const lus = `${r.etats} état(s), ${r.ecrans} écrans, ${r.lignes} lignes lues`;
      if (F.mesure) console.log(`MESURE  lignes · ${k} · ${F.nom} (non bloquant) : ${fins.length} fin(s) de ligne interdite(s), ${coupes.length} mot(s) coupé(s) — ${lus}${plantage ? ` · ${plantage}` : ''}`);
      else {
        verif(`lignes · ${k} · ${F.nom} : aucune ligne ne finit par « = », un nombre sans son unité ou une désignation sans son numéro`, !plantage && !fins.length && r.lignes > 0, `${plantage || `${fins.length} faute(s)`} — ${lus} ${dire(fins)}`);
        verif(`lignes · ${k} · ${F.nom} : aucun mot, aucun nombre coupé en deux`, !plantage && !coupes.length, `${plantage || `${coupes.length} faute(s)`} ${dire(coupes)}`);
      }
      (releve[k] = releve[k] || {})[F.cle] = { ...r, plantage };
    }
    if (!F.mesure) verif(`lignes · ${cle || 'tout'} · ${F.nom} : aucune erreur JavaScript`, !erreurs.length, erreurs.join(' | ').slice(0, 300));
  }
  await ctx.close();
  if (process.env.LIGNES_RELEVE) {
    fs.mkdirSync(process.env.LIGNES_RELEVE, { recursive: true });
    for (const [k, x] of Object.entries(releve)) fs.writeFileSync(path.join(process.env.LIGNES_RELEVE, `lignes_${k}.json`), JSON.stringify(x, null, 1));
  }
  return releve;
}

module.exports = { jouer, jugerFlux, outilsDePage, etats, familleDe, FAMILLES, FORMATS };
