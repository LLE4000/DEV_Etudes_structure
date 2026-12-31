// LES BOÎTES DE L'ÉCRAN, comme l'œil les voit (lot DH, étape 5, E1b) : rien ne sort de sa boîte ni de la fenêtre. Bloc
// « boites » du harnais : verifier_site.js le joue, seul (« boites »), par module (« boites:<clé> » ; les pages communes :
// « boites:pages » ; les bibliothèques : « boites:biblio_<k> »).
//
//   node site/web/verifier_site.js http://127.0.0.1:8770 <captures> boites:dalle
//   BOITES=tout …                 chaque cas de référence du module, à chaque format
//   BOITES=noms …                 seulement l'état « nom d'un seul mot » (NOM_DUR)
//   BOITES_FORMATS=1440,390 …     ces largeurs seulement
//   BOITES_RELEVE=<dossier> …     écrit <dossier>/boites_<clé>.json : chaque faute, et le compte de ce qui a été lu
//   BOITES_PHOTOS=<dossier> …     une capture de chaque écran lu de la note neuve (à regarder)
//
// IL LIT L'ÉCRAN PAR LUI-MÊME (Range.getClientRects, scrollWidth, getComputedStyle, checkVisibility) : jamais ce que
// js/commun.js dit avoir fait — il tourne tel quel sur un site qui n'a pas ces règles (l'avant de la mesure).
//
// Ce qu'il visite : la note neuve, des cas de référence (tests/reference_refonte ; nom et chantier LONGS), et le plus riche
// d'entre eux avec, dans chaque champ de nom, un nom d'UN SEUL MOT (aucune espace où passer à la ligne) ; chaque onglet
// au téléphone, chaque rubrique des données et ses pièces, chaque vue, le résultat replié et déplié, chaque fenêtre de
// calcul, chaque sélecteur, chaque menu, les bulles d'aide, les plus longs messages ; l'accueil, les projets, l'équipe, les
// paramètres ; chaque rubrique de chaque bibliothèque, ses vues, ses menus, « Pourquoi ? ».
//
// Ce qu'il compte (une ligne du harnais par sorte ; docs/site/CHARTE_ERGONOMIE.md, « Rien ne sort de sa boîte ») :
//   colonnes   une COLONNE de tableau hors de son cadre ou de la fenêtre — sauf un tableau qui défile parce qu'il le FAUT (ses
//              colonnes de texte se sont repliées), le MONTRE (un bord ombré) et garde sa première et sa dernière colonne (un
//              tableau de bibliothèque, la première seulement : la charte d'ergonomie, § 4, point 2) ;
//   etiquettes une étiquette du site TRONQUÉE (« … » ou coupée net) ; seuls les noms TAPÉS (NOMS_TAPES) finissent par « … » ;
//   champs     la VALEUR d'un champ (ou son texte indicatif) plus large que sa place ;
//   boites     un texte plus large que sa boîte ou sa pastille, hors de la fenêtre, ou écrit sur un autre ;
//   bords      un texte à moins de 8 px du bord de l'écran, ou collé (moins de 4 px) au bord de sa carte ;
//   capitales  une UNITÉ ou un symbole de grandeur mis en capitales par la feuille de style ;
//   muets      un cadre qui défile de côté sans rien qui le montre.
'use strict';
const fs = require('fs');
const path = require('path');

const RACINE = path.join(__dirname, '..', '..');
const REFERENCES = path.join(RACINE, 'tests', 'reference_refonte');

// les formats du contrôle ; 320 px : mesuré, non bloquant. « cas » : les cas de référence y sont joués aussi (la largeur la plus
// étroite de chaque mise en page) ; la note neuve se lit à tous.
const FORMATS = [
  { nom: '1440', w: 1440, h: 900 },
  { nom: '1280', w: 1280, h: 800, cas: true },
  { nom: '1180', w: 1180, h: 820, doigt: true },
  { nom: '1024', w: 1024, h: 768, doigt: true, cas: true },
  { nom: '820', w: 820, h: 1180, doigt: true, cas: true },
  { nom: '390', w: 390, h: 844, doigt: true, tel: true, cas: true },
  { nom: '320', w: 320, h: 640, doigt: true, tel: true, mesure: true },
];
const SORTES = {
  colonnes: 'aucune colonne de tableau hors de son cadre ni de la fenêtre',
  etiquettes: "aucune étiquette du site tronquée (« … » : seuls les noms tapés)",
  champs: 'aucune valeur de champ plus large que sa place',
  boites: "aucun texte hors de sa boîte ni l'un sur l'autre",
  bords: "aucun texte à moins de 8 px du bord de l'écran ni collé au bord de sa carte",
  capitales: 'aucune unité ni symbole de grandeur en capitales',
  muets: 'aucun défilement de côté que rien ne montre',
};
// LA LISTE FERMÉE des noms TAPÉS par l'utilisateur que l'écran d'un module montre (en plus du nom de la note, du chantier et du
// dossier, que le parcours tape lui-même) : le nom d'un élément, d'un membre d'équipe… Elle seule excuse un « … ».
const NOMS_TAPES = '.et-elt-nom, .ni .t > .nom, .age-fichier > span, .sf-grue-b, .sol-carte .sh2 .nm';
// ce que le parcours tape (longs : c'est là qu'une mise en page cède)
const CHANTIER = 'Résidence Les Tilleuls, bâtiment B — phase 2 (logements)', DOSSIER = 'Étude de la dalle de transfert';
const NOM_DUR = 'POUTRE_B12_NIVEAU_PLUS_1_ZONE_NORD_PHASE_2';

// ================================================================ dans la page : la mesure, puis l'exploration d'un écran
const outilsDePage = (NOMS_TAPES) => {
  if (window.__boites) return;
  const VIS = { visibilityProperty: true, opacityProperty: true };
  const net = (t) => String(t || '').replace(/\s+/g, ' ').trim();
  const bref = (t, n = 60) => { const s = net(t); return s.length > n ? `${s.slice(0, n)}…` : s; };
  const nom1 = (e) => `${e.id ? `#${e.id}` : e.tagName.toLowerCase()}${[...e.classList].slice(0, 3).map((c) => `.${c}`).join('')}`;
  const chemin = (e, n = 3) => { const o = []; for (let x = e; x && x !== document.body && o.length < n; x = x.parentElement) o.unshift(nom1(x)); return o.join(' > '); };
  const alpha = (c) => { const m = /rgba?\(([^)]*)\)/.exec(c); if (m) { const q = m[1].split(/[\s,/]+/).filter(Boolean); return q.length < 4 ? 1 : parseFloat(q[3]); } const k = /\/\s*([\d.]+)\s*\)/.exec(c); return k ? parseFloat(k[1]) : (c === 'transparent' ? 0 : 1); };
  const enLigne = (d) => d === 'inline' || d === 'contents' || d === 'ruby';
  const px1 = (x) => Math.round(x * 10) / 10;

  // LA MESURE d'un cadre (une fenêtre, un panneau, la page) : ce que l'œil en voit. ``tapes`` : les noms tapés par le parcours
  function mesurer(R0, tapes = []) {
    const W = document.documentElement.clientWidth;
    const _cs = new Map(), _br = new Map(), _vu = new Map();
    const cs = (e) => { let s = _cs.get(e); if (!s) _cs.set(e, s = getComputedStyle(e)); return s; };
    const br = (e) => { let r = _br.get(e); if (!r) _br.set(e, r = e.getBoundingClientRect()); return r; };
    const vu = (e) => { let v = _vu.get(e); if (v === undefined) _vu.set(e, v = e.checkVisibility(VIS)); return v; };
    const F = { colonnes: [], etiquettes: [], champs: [], boites: [], bords: [], capitales: [], muets: [] };
    const defilent = [];                                                 // (les tableaux qui défilent de côté en le montrant : admis, relevés)
    const compte = { textes: 0, tableaux: 0, champs: 0, defilants: 0, petits: 0 };
    // une faute par ÉLÉMENT : celle qui dépasse le plus
    const _deja = new Map();
    const ajouter = (l, e, f) => { let m = _deja.get(l); if (!m) _deja.set(l, m = new Map()); const a = m.get(e); if (!a) { m.set(e, f); l.push(f); } else if (f.px > a.px) Object.assign(a, f); };

    const rg = document.createRange();
    // ---- un nom TAPÉ : ce que le parcours a tapé, et les noms que la liste fermée désigne. Les mots du SITE d'un texte : les autres
    const noms = [...new Set([...tapes, ...[...document.querySelectorAll(NOMS_TAPES)].map((e) => net(e.value || e.textContent))])].filter((n) => n.length > 1).sort((a, b) => b.length - a.length);
    const motsDuSite = (d) => {
      const s = d.replace(/\s/g, ' '), pris = new Uint8Array(s.length);
      for (const n of noms) for (let i = s.indexOf(n); i >= 0; i = s.indexOf(n, i + 1)) pris.fill(1, i, i + n.length);
      return [...s.matchAll(/[\p{L}\d]+/gu)].map((m) => [m.index, m.index + m[0].length]).filter(([a, b]) => pris.subarray(a, b).includes(0));
    };
    const estNom = (t) => !!net(t) && !motsDuSite(t).length;
    // un nom tapé trop long finit par « … » (il ne se coupe pas net) ; ce que le site écrit à côté de lui reste devant la coupure
    const enPoints = (e, cadre) => { for (let x = e; x; x = x.parentElement) { const s = cs(x); if (s.textOverflow === 'ellipsis' || (s.webkitLineClamp && s.webkitLineClamp !== 'none')) return true; if (x === cadre) return false; } return false; };
    const coupee = (c, t, d, haut) => {
      const dire = (texte, quoi) => ajouter(F.etiquettes, c.e, { t: bref(texte, 90), ou: chemin(c.e), px: d, ...(quoi ? { quoi } : {}) });
      if (haut) { if (!estNom(t.t)) dire(c.e.textContent, 'coupée en hauteur'); return; }
      if (!enPoints(t.p, c.e)) { dire(estNom(t.t) ? t.t : c.e.textContent, estNom(t.t) ? 'nom coupé net' : 'coupée net'); return; }
      const cache = motsDuSite(t.n.data).filter(([a, b]) => { rg.setStart(t.n, a); rg.setEnd(t.n, b); return [...rg.getClientRects()].some((r) => r.right > c.d - 12 || r.left < c.g - 1); });
      if (cache.length) dire(t.t, `« ${bref(t.n.data.slice(cache[0][0], cache[cache.length - 1][1]), 40)} » sous les points`);
    };

    // ---- le signe d'un défilement de côté : un bord estompé (mask-image), ou un bord OMBRÉ — un pseudo-élément visible (contenu,
    //  opacité, dégradé ou ombre portée lus), une ombre peinte dans le fond du cadre, ou celle que porte la première ou la
    //  dernière colonne d'un tableau, gardée à l'écran (sticky)
    const montre = (a) => {
      const s = cs(a);
      if ((s.maskImage || s.webkitMaskImage || 'none') !== 'none') return true;
      if (/gradient/.test(s.backgroundImage) && /local|scroll/.test(s.backgroundAttachment) && s.backgroundImage.split('gradient').length > 2) return true;
      for (const p of ['::before', '::after']) {
        const q = getComputedStyle(a, p);
        if (q.content !== 'none' && q.content !== 'normal' && parseFloat(q.opacity) > 0.05 && q.display !== 'none' && (/gradient/.test(q.backgroundImage) || q.boxShadow !== 'none')) return true;
      }
      for (const c of [...a.querySelectorAll('tr > :first-child, tr > :last-child')].slice(0, 12)) {
        if (cs(c).position !== 'sticky') continue;
        const q = getComputedStyle(c, '::after');
        if (q.content !== 'none' && q.content !== 'normal' && /gradient/.test(q.backgroundImage) && parseFloat(q.width) >= 6) return true;
      }
      return false;
    };
    // ---- la chaîne des boîtes qui coupent (ou font défiler) un élément, de la plus proche à la fenêtre
    const _ch = new Map();
    const coupeurs = (e) => {
      if (_ch.has(e)) return _ch.get(e);
      const out = [];
      for (let x = e; ;) {
        const s = cs(x);
        if (!enLigne(s.display) && (s.overflowX !== 'visible' || s.overflowY !== 'visible')) {
          const r = br(x), g = r.left + x.clientLeft, h = r.top + x.clientTop;
          out.push({ e: x, g, d: g + x.clientWidth, h, b: h + x.clientHeight, x: s.overflowX, y: s.overflowY });
        }
        if (s.position === 'fixed') break;
        let p = x.parentElement;
        if (!p || p === document.documentElement || p === document.body) break;
        // (un élément « absolute » n'est coupé que par les ancêtres qui le contiennent : jusqu'à son premier ancêtre placé)
        if (s.position === 'absolute') { while (p && p !== document.body && cs(p).position === 'static' && cs(p).transform === 'none') p = p.parentElement; if (!p || p === document.body) break; }
        x = p;
      }
      _ch.set(e, out);
      return out;
    };
    // ---- la boîte DESSINÉE la plus proche d'un texte (un fond, un contour)
    const trait = (e, k) => { const s = cs(e); return parseFloat(s[`border${k}Width`]) >= 0.5 && s[`border${k}Style`] !== 'none' && alpha(s[`border${k}Color`]) > 0.02; };
    const dessinee = (e) => { const fond = alpha(cs(e).backgroundColor) > 0.02; return fond || (!enLigne(cs(e).display) && ['Left', 'Right', 'Top', 'Bottom'].some((k) => trait(e, k))); };
    // une PASTILLE : un bouton, un champ, ou une petite boîte à fond et coins ronds — l'œil voit SON bord, pas celui du texte
    const pastille = (e) => dessinee(e) && !/^(TD|TH|TR)$/.test(e.tagName) && (e.matches('button, .btn, .field, .seg, .chip, .tag, input, select') || (alpha(cs(e).backgroundColor) > 0.02 && parseFloat(cs(e).borderTopLeftRadius) >= 3));

    // ---- les textes visibles (hors dessins, scripts, menus déroulants et zones de saisie) et leurs lignes
    const textes = [];
    const w = document.createTreeWalker(R0, NodeFilter.SHOW_ELEMENT | NodeFilter.SHOW_TEXT, { acceptNode(n) {
      if (n.nodeType === 3) return n.data.trim() ? NodeFilter.FILTER_ACCEPT : NodeFilter.FILTER_SKIP;
      if (/^(svg|SCRIPT|STYLE|NOSCRIPT|TEMPLATE|TEXTAREA|SELECT|OPTION|IFRAME|CANVAS)$/i.test(n.tagName) || n.classList.contains('sr-only') || cs(n).display === 'none') return NodeFilter.FILTER_REJECT;
      return NodeFilter.FILTER_SKIP;
    } });
    const lisible = W <= 700 ? 12 : 11;
    for (let n = w.nextNode(); n; n = w.nextNode()) {
      const p = n.parentElement;
      if (!p || !vu(p)) continue;
      const d = n.data, a = d.search(/\S/), z = d.length - (d.match(/\s*$/) || [''])[0].length;
      rg.setStart(n, a); rg.setEnd(n, z);
      const rs = [...rg.getClientRects()].filter((r) => r.width > 0.3 && r.height > 0.3);
      if (!rs.length) continue;
      compte.textes++;
      if (!/^(SUB|SUP)$/.test(p.tagName) && parseFloat(cs(p).fontSize) < lisible - 0.01) compte.petits++;
      textes.push({ n, p, rs, t: net(d), etat: '' });
    }

    // ---- ce qui a le droit de défiler de côté : un tableau, une bande (tous ses enfants sur UNE rangée), des cartes rangées en colonnes
    //  (« Reprendre », à l'accueil du téléphone : chacune tient entière dans le cadre, et c'est ELLE qui est à côté). Un texte, une pastille
    //  qui ne se replie pas fait défiler son panneau tout entier : c'est lui, la faute
    const estCarte = (e, cadre) => {
      let x = cadre; while (x.children.length === 1 && x.firstElementChild !== e) x = x.firstElementChild;
      const y = [...x.children].find((c) => c.contains(e)), g = br(cadre).left + cadre.clientLeft;
      return !!y && x.children.length > 1 && br(y).width <= cadre.clientWidth + 1 && (br(y).right > g + cadre.clientWidth + 1 || br(y).left < g - 1);
    };
    const _bande = new Map();
    const estBande = (e) => {
      if (_bande.has(e)) return _bande.get(e);
      let x = e; while (x.children.length === 1) x = x.firstElementChild;
      const q = [...x.children].filter((y) => vu(y) && br(y).height > 1).map(br);
      const b = q.length > 1 && q.every((y) => Math.min(y.bottom, q[0].bottom) - Math.max(y.top, q[0].top) > 0.5 * Math.min(y.height, q[0].height));
      _bande.set(e, b);
      return b;
    };
    const peutDefiler = (e, cadre) => { const tb = e.closest('table'); return (tb && cadre !== tb && cadre.contains(tb)) || estBande(cadre) || estCarte(e, cadre); };

    // ---- 1. chaque ligne de texte contre les boîtes qui la coupent ou la font défiler, puis contre la fenêtre
    const defilants = new Set(), restes = [];
    for (const t of textes) {
      for (const r of t.rs) {
        const haut = Math.max(2, r.height * 0.17);      // (le jambage d'un « g », la barre d'un « É » : plus haut, la coupe se voit)
        let defileY = false;
        for (const c of coupeurs(t.p)) {
          const dx = Math.max(r.right - c.d, c.g - r.left);
          if (dx > 1) {
            if (c.x === 'hidden' || c.x === 'clip') { coupee(c, t, Math.round(dx), false); t.etat = 'coupe'; break; }
            if (c.x === 'auto' || c.x === 'scroll') {
              defilants.add(c.e);
              if (!montre(c.e)) ajouter(F.muets, c.e, { t: bref(t.t), ou: chemin(c.e), px: Math.round(dx) });
              if (!peutDefiler(t.p, c.e)) ajouter(F.boites, t.p, { t: bref(t.t), ou: chemin(t.p), px: Math.round(dx), quoi: `fait défiler de côté tout ${nom1(c.e)}` });
              t.etat = 'defile';
              break;
            }
          }
          if (!defileY && (c.y === 'hidden' || c.y === 'clip') && (r.bottom > c.b + haut || r.top < c.h - haut)) { coupee(c, t, Math.round(Math.max(r.bottom - c.b, c.h - r.top)), true); t.etat = 'coupe'; break; }
          if (c.y === 'auto' || c.y === 'scroll') defileY = true;
        }
        if (t.etat) break;
        if (r.right > W + 1 || r.left < -1) { F.boites.push({ t: bref(t.t), ou: chemin(t.p), px: Math.round(Math.max(r.right - W, -r.left)), quoi: 'hors de la fenêtre' }); t.etat = 'dehors'; break; }
        restes.push({ t, r });
      }
    }
    compte.defilants = defilants.size;
    // (dans une bande qui défile, le choix allumé se voit entier : sinon elle ne dit plus où l'on est)
    for (const e of defilants) {
      const on = [...e.children].find((x) => x.matches('.on, [aria-pressed="true"], [aria-selected="true"]') && vu(x));
      if (!on) continue;
      const b = br(e), o = br(on), px = Math.max(o.right - b.right, b.left - o.left);
      if (px > 2) ajouter(F.etiquettes, e, { t: bref(on.textContent), ou: chemin(e), px: Math.round(px), quoi: 'le choix allumé est hors de sa bande' });
    }

    // ---- 1 bis. un cadre DESSINÉ (un menu, une carte, une fenêtre) qui sort de la fenêtre : son bord ne se voit plus, même si ses textes y
    //  sont encore. Il n'est à personne d'autre : aucun ancêtre ne le coupe ni ne le fait défiler
    for (const e of R0.querySelectorAll('*')) {
      const r = br(e), px = Math.max(r.right - W, -r.left);
      if (px <= 1 || r.width < 24 || r.height < 12 || !vu(e) || e.closest('svg') || !dessinee(e) || r.left >= W || r.right <= 0) continue;
      if (coupeurs(e).some((c) => c.e !== e && (c.d <= W + 1 || c.x === 'auto' || c.x === 'scroll') && c.g >= -1)) continue;
      ajouter(F.boites, e, { t: bref(e.textContent, 40) || nom1(e), ou: chemin(e), px: px1(px), quoi: 'son cadre sort de la fenêtre' });
    }

    // ---- 2. chaque ligne contre sa boîte : la boîte dessinée la plus proche, puis son bloc (une faute s'il touche un autre texte)
    const couche = (e) => { for (let x = e; x && x !== document.body; x = x.parentElement) { const s = cs(x); if (s.position === 'fixed' || s.position === 'sticky' || s.position === 'absolute' || /auto|scroll/.test(s.overflowY + s.overflowX)) return x; } return document.body; };
    for (const { t, r } of restes) {
      const p = t.p;
      let boite = p; while (boite && boite !== document.body && !dessinee(boite)) boite = boite.parentElement;
      if (boite && boite !== document.body) {
        const rd = br(boite), hors = Math.max(r.right - rd.right, rd.left - r.left);
        const defileH = coupeurs(p).some((c) => (c.y === 'auto' || c.y === 'scroll') && boite.contains(c.e));
        const horsH = defileH ? 0 : Math.max(r.bottom - rd.bottom, rd.top - r.top);
        if (hors > 1 || horsH > Math.max(2.5, r.height * 0.22)) { ajouter(F.boites, boite, { t: bref(t.t), ou: chemin(boite), px: px1(Math.max(hors, horsH)), quoi: horsH > hors ? 'plus haut que sa boîte' : 'plus large que sa boîte' }); t.etat = 'boite'; continue; }
      }
      let bloc = p; while (bloc.parentElement && enLigne(cs(bloc).display)) bloc = bloc.parentElement;
      const rb = br(bloc), horsBloc = Math.max(r.right - rb.right, rb.left - r.left);
      if (horsBloc > 1) {
        const c0 = couche(p);
        const touche = restes.find((o) => o.t !== t && !bloc.contains(o.t.p) && Math.min(o.r.right, r.right) - Math.max(o.r.left, r.left) > 0.5 && Math.min(o.r.bottom, r.bottom) - Math.max(o.r.top, r.top) > r.height * 0.35 && couche(o.t.p) === c0);
        if (touche) { ajouter(F.boites, bloc, { t: bref(t.t), ou: chemin(bloc), px: px1(horsBloc), quoi: `sur « ${bref(touche.t.t, 24)} »` }); t.etat = 'place'; }
      }
    }
    // ---- 3. deux textes l'un sur l'autre, dans la même couche
    const tri = restes.slice().sort((a, b) => a.r.top - b.r.top);
    for (let i = 0; i < tri.length; i++) for (let j = i + 1; j < tri.length && tri[j].r.top < tri[i].r.bottom; j++) {
      const a = tri[i], b = tri[j];
      const ix = Math.min(a.r.right, b.r.right) - Math.max(a.r.left, b.r.left), iy = Math.min(a.r.bottom, b.r.bottom) - Math.max(a.r.top, b.r.top);
      if (ix <= 1.5 || iy <= 0.4 * Math.min(a.r.height, b.r.height) || a.t === b.t || a.t.p.contains(b.t.p) || b.t.p.contains(a.t.p) || couche(a.t.p) !== couche(b.t.p)) continue;
      ajouter(F.boites, a.t.p, { t: `${bref(a.t.t, 26)} × ${bref(b.t.t, 26)}`, ou: chemin(a.t.p), px: Math.round(ix), quoi: "l'un sur l'autre" });
    }

    // ---- 4. un texte au bord de l'écran, ou collé au bord de sa carte (la barre de couleur d'une ligne choisie est un bord)
    const accent = (e, cote) => { const m = /inset\s+(-?[\d.]+)px\s+0px\s+0px/.exec(cs(e).boxShadow) || /(-?[\d.]+)px\s+0px\s+0px\s+(?:[\d.]+px\s+)?inset/.exec(cs(e).boxShadow); if (!m) return 0; const v = parseFloat(m[1]); return cote === 'g' ? Math.max(0, v) : Math.max(0, -v); };
    for (const { t, r } of restes) {
      if (t.etat) continue;
      const g = r.left, d = W - r.right;
      // (dans un cadre qui défile de côté, le bord droit coupe naturellement la suite ; le gauche, au repos, non)
      const def = coupeurs(t.p).find((c) => (c.x === 'auto' || c.x === 'scroll') && c.e.scrollWidth > c.e.clientWidth + 1);
      if (g < 8 && !(def && def.e.scrollLeft > 0)) { ajouter(F.bords, t.p, { t: bref(t.t), ou: chemin(t.p), px: px1(g), quoi: "gauche de l'écran" }); continue; }
      if (d < 8 && !def) { ajouter(F.bords, t.p, { t: bref(t.t), ou: chemin(t.p), px: px1(d), quoi: "droite de l'écran" }); continue; }
      // la carte : la première boîte dessinée d'au moins 140 px qui n'est ni un bouton, ni un champ, ni une pastille ; un texte
      // écrit DANS une pastille compte pour elle (son bord est celui que l'œil voit), sauf une rangée aussi large que la carte
      let q = r;
      for (let x = t.p; x && x !== document.body; x = x.parentElement) { const rx = br(x); if (rx.width >= 140 && !x.matches('button, .btn, .field, .seg')) break; if (pastille(x) && cs(x).position !== 'fixed') q = rx; }
      const fait = { g: false, d: false };
      for (let c = t.p; c && c !== document.body && !(fait.g && fait.d); c = c.parentElement) {
        const cell = /^(TD|TH)$/.test(c.tagName) ? c.parentElement : null;
        const boite = cell ? br(cell) : br(c);
        if (boite.width < 140 || enLigne(cs(c).display) || c.closest('button, .btn, .field, .seg, .chip, .tag, input')) continue;
        const fond = alpha(cs(c).backgroundColor) > 0.02;
        if (q !== r && q.left - boite.left < 4 && boite.right - q.right < 4) q = r;
        if (def && c === def.e) fait.d = true;                          // (un cadre qui défile coupe la suite à son bord : ce n'est pas une marge)
        for (const [k, K, e] of [['g', 'Left', q.left - boite.left - (!cell || c === cell.cells[0] ? accent(c, 'g') : 0)], ['d', 'Right', boite.right - (cell ? 0 : accent(c, 'd')) - q.right]]) {
          if (fait[k] || !(fond || trait(c, K))) continue;
          fait[k] = true;
          if (e < 4 && e > -1) ajouter(F.bords, t.p, { t: bref(t.t), ou: chemin(c), px: px1(e), quoi: k === 'g' ? 'gauche de sa carte' : 'droite de sa carte' });
        }
      }
    }
    // ---- 4 bis. un bouton, un champ, une pastille coupé par le cadre qui le contient (son bord n'est plus à l'écran)
    for (const e of R0.querySelectorAll('button, .btn, input, select, .field, .chip, .tag, .seg, .avatar')) {
      if (e.type === 'hidden' || !vu(e) || e.closest('svg') || !e.getClientRects().length) continue;
      const r = br(e);
      if (r.width < 6 || r.height < 6) continue;
      for (const c of coupeurs(e)) {
        if (c.e === e) continue;
        if (c.x === 'auto' || c.x === 'scroll') break;
        if ((c.y === 'hidden' || c.y === 'clip') && r.height < 60 && (r.bottom > c.b + 1.5 || r.top < c.h - 1.5) && r.top < c.b && r.bottom > c.h) { ajouter(F.etiquettes, c.e, { t: bref(e.value || e.textContent || e.title, 90), ou: `${chemin(c.e)} ⟩ ${nom1(e)}`, px: Math.round(Math.max(r.bottom - c.b, c.h - r.top)), quoi: 'coupé en hauteur' }); break; }
        if ((c.x === 'hidden' || c.x === 'clip') && (r.right > c.d + 1.5 || r.left < c.g - 1.5)) { ajouter(F.etiquettes, c.e, { t: bref(e.value || e.textContent || e.title, 90), ou: `${chemin(c.e)} ⟩ ${nom1(e)}`, px: Math.round(Math.max(r.right - c.d, c.g - r.left)) }); break; }
      }
    }

    // ---- 5. les colonnes d'un tableau : pour chacune, la case de l'en-tête la plus basse qui la couvre (un en-tête de deux
    //  rangées : « classe » descend sur les deux, « < 3 » n'est que dans la seconde)
    const colonnesDe = (tb) => {
      const rangs = tb.tHead && tb.tHead.rows.length ? [...tb.tHead.rows] : [tb.rows[0]], g = rangs.map(() => []);
      rangs.forEach((tr, i) => { let j = 0; for (const c of tr.cells) { while (g[i][j]) j++; for (let a = i; a < Math.min(rangs.length, i + c.rowSpan); a++) for (let b = 0; b < c.colSpan; b++) g[a][j + b] = c; j += c.colSpan; } });
      const out = [];
      for (let j = 0; j < Math.max(...g.map((l) => l.length)); j++) { const c = g.map((l) => l[j]).filter(Boolean).pop(); if (c && !out.includes(c)) out.push(c); }
      return out;
    };
    for (const tb of R0.matches('table') ? [R0] : R0.querySelectorAll('table')) {
      if (!vu(tb) || !tb.rows.length) continue;
      compte.tableaux++;
      const cel = colonnesDe(tb).filter((c) => vu(c) && br(c).width > 0.5);
      if (!cel.length) continue;
      let g = 0, d = W, def = null;
      for (const c of coupeurs(tb)) { if (c.x === 'visible') continue; if (!def && (c.x === 'auto' || c.x === 'scroll') && c.e.scrollWidth > c.e.clientWidth + 1) def = c.e; g = Math.max(g, c.g); d = Math.min(d, c.d); }
      const sort = (c) => Math.max(br(c).right - d, g - br(c).left), dehors = cel.filter((c) => sort(c) > 1);
      // (les colonnes qui restent : leur titre ET leurs cases — un titre peut tenir seul, posé en haut du tableau, sans elles)
      const rang = def && [...tb.tBodies].flatMap((x) => [...x.rows]).find((r) => vu(r) && r.cells.length === cel.length && [...r.cells].every((c) => c.colSpan === 1 && vu(c)));
      const bout = (i) => [cel[i], ...(rang ? [rang.cells[i]] : [])], fin = cel.length - 1;
      const restent = tb.matches('.bib-tab, .fo-tab') ? [0] : [0, fin];
      if (def && montre(def) && restent.flatMap(bout).every((c) => sort(c) <= 1)) {
        // (à côté des colonnes qui restent en place, la plus large des autres doit tenir : sinon le défilement ne la montre jamais
        //  entière — la grille des fondations de grue y perdait « Dalle sur sol » au téléphone)
        const mil = cel.filter((_, i) => !restent.includes(i)).sort((a, b) => br(b).width - br(a).width)[0], fen = d - g - restent.reduce((s, i) => s + br(cel[i]).width, 0);
        defilent.push({ t: bref(tb.rows[0].textContent, 60), ou: chemin(tb), cadre: nom1(def), px: def.scrollWidth - def.clientWidth, fen: Math.round(fen), mil: mil ? Math.round(br(mil).width) : 0 });
        if (mil && fen < br(mil).width - 1) F.colonnes.push({ t: bref(mil.textContent), ou: chemin(tb), px: Math.round(br(mil).width - fen), quoi: `il défile, mais cette colonne (${Math.round(br(mil).width)} px) ne tient pas à côté de ce qui reste (${Math.round(fen)} px)` });
        // (une colonne gardée à l'écran cache ce qui passe dessous : son fond est plein, une rangée sur deux comprise)
        const voile = [...tb.rows].slice(0, 60).flatMap((r) => [r.cells[0], r.cells[r.cells.length - 1]]).find((c) => c && vu(c) && cs(c).position === 'sticky' && alpha(cs(c).backgroundColor) < 0.99);
        if (voile) F.colonnes.push({ t: bref(voile.textContent, 40), ou: chemin(voile), px: Math.round(br(voile).width), quoi: "gardée à l'écran, elle laisse voir ce qui passe dessous" });
        // (admis s'il le FAUT : une colonne de texte qui tient sa phrase sur une ligne pouvait se replier d'abord)
        const raide = [...tb.querySelectorAll('td, th')].find((c) => c.colSpan === 1 && net(c.textContent).length > 24 && /\p{L}{3,} .*\p{L}{3,}/u.test(net(c.textContent)) && cs(c).whiteSpace.includes('nowrap') && vu(c) && br(c).height < 40);
        if (raide) F.colonnes.push({ t: bref(raide.textContent), ou: chemin(raide), px: def.scrollWidth - def.clientWidth, quoi: 'il défile, et cette colonne de texte ne se replie pas' });
        continue;
      }
      if (!dehors.length) {
        const c = [0, fin].flatMap(bout).find((x) => sort(x) > 1);
        if (c) F.colonnes.push({ t: bref(c.textContent, 40), ou: chemin(c), px: Math.round(sort(c)), quoi: 'son titre reste, pas ses cases' });
        continue;
      }
      F.colonnes.push({ t: dehors.map((c) => `${bref(c.textContent, 26) || '(sans titre)'} (+${Math.round(sort(c))} px)`).join(', '), ou: chemin(tb), px: Math.round(Math.max(...dehors.map(sort))), quoi: `dernière colonne : ${bref(cel[cel.length - 1].textContent, 24)}` });
    }

    // ---- 6. la valeur (ou le texte indicatif) d'un champ plus large que sa place
    const sonde = document.createElement('span');
    sonde.style.cssText = 'position:fixed;left:-9999px;top:0;visibility:hidden;white-space:pre;display:inline-block';
    document.body.appendChild(sonde);
    const large = (txt, s) => { for (const k of ['fontFamily', 'fontSize', 'fontWeight', 'fontStyle', 'fontStretch', 'fontVariantNumeric', 'fontFeatureSettings', 'letterSpacing', 'textTransform', 'wordSpacing']) sonde.style[k] = s[k]; sonde.textContent = txt; return sonde.getBoundingClientRect().width; };
    for (const e of R0.querySelectorAll('input, select')) {
      if (/^(checkbox|radio|file|hidden|range|color|submit|button)$/.test(e.type) || !vu(e) || !e.getClientRects().length) continue;
      compte.champs++;
      const s = cs(e), place = br(e).width - ['paddingLeft', 'paddingRight', 'borderLeftWidth', 'borderRightWidth'].reduce((x, k) => x + (parseFloat(s[k]) || 0), 0);
      const faute = (t, quoi, px) => F.champs.push({ t: bref(t, 70), ou: `${chemin(e)}${e.dataset.chemin ? ` [${e.dataset.chemin}]` : ''}`, px: px1(px), quoi });
      // (un menu dont le texte est transparent : c'est le texte écrit par-dessus lui, sur plusieurs lignes, que l'œil lit)
      if (e.tagName === 'SELECT' && alpha(s.color) < 0.05) {
        const f = e.parentElement, lu = net(getComputedStyle(f, '::before').content.replace(/^"|"$/g, '').replace(/\\"/g, '"'));
        const choisi = e.selectedOptions[0] ? net(e.selectedOptions[0].textContent) : '';
        if (lu !== choisi) faute(choisi, `le texte lu n'est pas le choix : « ${bref(lu, 40)} »`, 0);
        else if (f.scrollHeight > f.clientHeight + 1 || f.scrollWidth > f.clientWidth + 1) faute(choisi, 'choix', Math.max(f.scrollHeight - f.clientHeight, f.scrollWidth - f.clientWidth));
        continue;
      }
      // (la date et l'heure ont leur propre dessin : leur texte à l'écran n'est pas « value »)
      if (/^(date|time|datetime-local|month)$/.test(e.type)) { if (e.scrollWidth > e.clientWidth + 1) faute(e.value, 'date', e.scrollWidth - e.clientWidth); continue; }
      let txt = '', quoi = 'valeur', st = s;
      if (e.tagName === 'SELECT') { txt = e.selectedOptions[0] ? net(e.selectedOptions[0].textContent) : ''; quoi = 'choix'; }
      else if (e.value !== '') txt = e.value;
      else if (e.placeholder) { txt = e.placeholder; quoi = 'texte indicatif'; st = getComputedStyle(e, '::placeholder'); }
      if (!txt) continue;
      const trop = large(txt, st) - place;
      if (trop <= 0.6) continue;
      // (27/12/2026, réunion de l'étape 5 — le harnais a TROUVÉ, et c'est DIT : le nom de la note, dans l'en-tête du téléphone, est la
      //  place d'un nom TAPÉ ; tant que rien n'y est tapé il porte le nom du module, et « Assemblages métalliques » (201 px) n'y tient
      //  pas à côté de la pastille du verdict depuis qu'elle est un MOT (« Conforme », 25/12/2026) : il finit par « … », comme un nom
      //  tapé, jamais coupé net. À reprendre avec la décision sur la pastille du téléphone — docs/site/SUITE_DU_CHANTIER.md.)
      const nomDeNote = e.id === 'nom-note-m';
      if (e.tagName === 'INPUT' && quoi === 'valeur' && (estNom(txt) || nomDeNote)) { if (s.textOverflow !== 'ellipsis') faute(txt, 'nom coupé net', trop); continue; }
      faute(txt, quoi, trop);
    }
    // ---- 6 bis. une pastille, une icône avalée par les points de suspension d'un nom : dès que la ligne déborde, elle disparaît ENTIÈRE, même
    //  si elle-même tenait dans la boîte (« Luc Lemoine … » cachait « vous » et l'écusson de l'administrateur)
    for (const e of R0.querySelectorAll('*')) {
      if (e.scrollWidth <= e.clientWidth || e.closest('svg') || cs(e).textOverflow !== 'ellipsis' || cs(e).overflowX === 'visible' || /flex|grid/.test(cs(e).display) || !vu(e)) continue;
      const fin = br(e).left + e.clientLeft + e.clientWidth - large('…', cs(e));
      const x = [...e.querySelectorAll('*')].find((x) => (x.tagName === 'svg' || /^inline-/.test(cs(x).display)) && !x.parentElement.closest('svg') && vu(x) && br(x).width > 1 && br(x).right > fin + 0.5 && !estNom(x.textContent));
      if (x) ajouter(F.etiquettes, e, { t: bref(e.textContent, 90), ou: chemin(e), px: Math.round(br(x).right - fin), quoi: `« ${bref(x.textContent, 24) || nom1(x)} » sous les points` });
    }
    sonde.remove();

    // ---- 7. une unité ou un symbole de grandeur mis en CAPITALES par la feuille de style
    const UNITES = /(^|[\s\d([{/·×,;:≤≥=–—-])(kN·m\/m|kN·m²|kN·m|kNm|kN\/m²|kN\/m³|kN\/m|kN|MN\/m³|MN·m|MN|N\/mm²|N\/mm|N·mm|kg\/cm²|kg\/m³|kg\/m²|kg\/m|kg|t\/m³|t\/m|MPa|kPa|GPa|Pa|mm²\/m|mm²|mm³|mm⁴|mm|cm²\/m|cm²|cm³|cm⁴|cm⁶|cm|km|m²\/m|m²|m³|m⁴|m|mrad|rad|°C|h|j|s|km\/h|dm³)(?=$|[\s)\]},;:.·×≤≥=–—\/])/gu;
    for (const t of textes) {
      const s = cs(t.p), d = t.n.data;
      if ((s.textTransform !== 'uppercase' && s.textTransform !== 'capitalize') || (s.textTransform === 'uppercase' && d.toUpperCase() === d)) continue;
      const fautes = new Set();
      // une unité : après un nombre, entre crochets ou parenthèses, ou seule dans son élément
      for (const m of d.matchAll(UNITES)) {
        const u = m[2], i = m.index + m[1].length, avant = d.slice(0, i), apres = d.slice(i + u.length);
        const long = /[·/²³⁴⁶]|^(kN|kNm|MPa|kPa|GPa|mm|cm|km|kg|MN|mrad|rad|°C|dm³)$/.test(u);
        const apresNombre = /\d[\s\u00a0\u202f]*$/.test(avant), entre = /[([]\s*$/.test(avant) && /^\s*[)\]]/.test(apres), seule = net(d) === u;
        if (u.toUpperCase() !== u && (long || apresNombre || entre || (seule && t.p.childElementCount === 0 && !/^(s|h|j|m)$/.test(u)))) fautes.add(u);
      }
      // un symbole : une lettre (et son indice) devant « = », « ≤ »…, « y-y », « c/t », « b × h », une lettre grecque, un indice
      for (const m of d.matchAll(/(^|[\s([·,;])([\p{Ll}][\p{L}\d]{0,3}['′]?)(?=[\s\u00a0\u202f]*[=≤≥<>≈])/gu)) if (m[2].toUpperCase() !== m[2]) fautes.add(`${m[2]} =`);
      for (const m of d.matchAll(/(^|[\s(·])([a-z][-–][a-z])(?=$|[\s),;·])/gu)) fautes.add(m[2]);
      for (const m of d.matchAll(/(^|[\s(·])([a-z]\/[a-z])(?=$|[\s),;·=≤])/gu)) fautes.add(m[2]);
      for (const m of d.matchAll(/(^|[\s(·])([a-z]\s*×\s*[a-z])(?=$|[\s),;·=≤])/gu)) fautes.add(m[2]);
      for (const m of d.matchAll(/[α-ωϐϑϕϖϰϱϵ]/gu)) fautes.add(m[0]);
      if (/^(SUB|SUP)$/.test(t.p.tagName)) { if (/\p{Ll}/u.test(d)) fautes.add(`indice « ${net(d)} »`); }
      else { const suiv = t.n.nextSibling; if (suiv && suiv.nodeType === 1 && /^(SUB|SUP)$/.test(suiv.tagName)) { const m = /([\p{Ll}])$/u.exec(d); if (m) fautes.add(`${m[1]}<${net(suiv.textContent)}>`); } }
      for (const m of d.matchAll(/(^|[\s(·])(\p{Ll})(?=[\s\u00a0]*\[)/gu)) fautes.add(`${m[2]} [`);
      if (fautes.size) F.capitales.push({ t: bref(d), ou: chemin(t.p), px: 0, quoi: [...fautes].join(', ') });
    }
    return { F, compte, defilent };
  }

  // ================================================================ l'exploration : chaque cadre qu'un écran sait ouvrir
  const $$ = (s, r = document) => [...r.querySelectorAll(s)];
  const voit = (e) => !!e && e.isConnected && e.checkVisibility(VIS);
  const image = (n = 3) => new Promise((ok) => { const pas = () => (n-- > 0 ? requestAnimationFrame(pas) : ok()); pas(); });
  const jusqua = async (f, ms) => { const t0 = performance.now(); while (performance.now() - t0 < ms) { const x = f(); if (x) return x; await new Promise((ok) => setTimeout(ok, 30)); } return null; };
  const calme = async () => { await image(1); await jusqua(() => !document.querySelector('.calcule.on') && !document.querySelector('#bib-corps[aria-busy="true"]'), 180000); await image(); };
  const dit = (e) => bref(e && (e.title || e.textContent), 28);
  // (un cadre inchangé ne se relit pas d'un état à l'autre, à la même largeur : une fenêtre, une rubrique, un menu)
  const lus = new Set();
  const empreinte = (e) => { const s = e.outerHTML; let h = 5381; for (let i = 0; i < s.length; i++) h = ((h * 33) ^ s.charCodeAt(i)) >>> 0; return `${innerWidth}|${nom1(e)}|${s.length}|${h}`; };

  const visite = (o) => {
    const R = { etats: 0, compte: {}, F: {}, defilent: [] }, parFaute = new Map();
    const lire = async (etat, racine) => {
      const e = typeof racine === 'string' ? document.querySelector(racine) : racine;
      if (!voit(e)) return;
      if (o.photo) await window.__photoBoites(etat);
      const k = empreinte(e);
      if (lus.has(k)) return;
      lus.add(k);
      const m = mesurer(e, o.tapes);
      R.etats++;
      for (const c of Object.keys(m.compte)) R.compte[c] = (R.compte[c] || 0) + m.compte[c];
      for (const x of m.defilent) if (!R.defilent.some((y) => y.ou === x.ou && y.t === x.t)) R.defilent.push({ ...x, etat });
      for (const s of Object.keys(m.F)) for (const f of m.F[s]) {
        const q = `${s}|${f.ou}|${f.t}|${f.quoi || ''}`;
        if (!parFaute.has(q)) { const x = { ...f, etat }; parFaute.set(q, x); (R.F[s] = R.F[s] || []).push(x); } else if (f.px > parFaute.get(q).px) parFaute.get(q).px = f.px;
      }
    };
    return { R, lire };
  };
  const replis = async (r) => { const d = $$('details:not([open])', r).filter(voit); d.forEach((x) => { x.open = true; }); if (d.length) await image(); return d.length; };
  const fermer = async () => { const x = $$('.flyout.on [data-fermer]').filter(voit); x.forEach((b) => b.click()); if (x.length) await image(1); };

  // un module : ses données, ses vues, son résultat, ses fenêtres
  async function module_(o) {
    const V = visite(o), { lire } = V, tel = o.tel;
    const onglet = async (k) => { const b = tel && document.querySelector(`.mtabs [data-onglet="${k}"]`); if (b) { b.click(); await image(); } };
    const phrase = document.body.dataset.disposition === 'phrase';
    const lireEcran = async (p) => {
      await fermer();
      scrollTo(0, 0);
      await onglet('donnees');
      await lire(`${p}la page`, document.body);
      // ---- les données : chaque rubrique ouverte à son tour, ses replis, chacune de ses pièces
      const secs = $$('#donnees .sec > .sechd').length;
      for (let i = 0; i < secs; i++) {
        const sec = () => $$('#donnees .sec')[i];
        if (!sec()) break;
        if (!sec().classList.contains('open')) { sec().querySelector('.sechd').click(); await image(); }
        if (!sec()) break;
        await replis(sec());
        const nomS = `${p}données · ${bref(sec().querySelector('.sechd').textContent, 24)}`;
        await lire(nomS, '#donnees');
        const pieces = () => $$('.et-piece .et-dep', sec()).filter(voit);
        for (let j = 0; j < Math.min(pieces().length, 8); j++) {
          const d = pieces()[j], pc = d && d.closest('.et-piece');
          if (pc && (!pc.classList.contains('et-cible') || pc.classList.contains('et-replie'))) { d.click(); await image(); await lire(`${nomS} · pièce ${j + 1}`, '#donnees'); }
        }
      }
      if (!secs) { await replis(document.querySelector('#donnees') || document.body); await lire(`${p}données`, '#donnees'); }
      for (const a of $$('#donnees .aide[title]').filter(voit).slice(0, 12)) {          // les bulles d'aide ⓘ (on n'appuie que sur ce qu'on voit)
        a.scrollIntoView({ block: 'center' });
        await image(2);
        a.click();
        await image(1);
        const b = $$('.aide-bulle').find((x) => !x.hidden && voit(x));
        if (b) await lire(`${p}aide · ${dit(a.closest('label') || a.parentElement)}`, b);
        a.click();
      }
      // ---- les vues
      await onglet('dessin');
      const vues = $$('#vues [data-vue]').map((b) => b.dataset.vue);
      for (const k of vues.length ? vues : [null]) {
        const b = k !== null && document.querySelector(`#vues [data-vue="${CSS.escape(k)}"]`);
        if (b && vues.length > 1) { b.click(); await image(); }
        await lire(`${p}vue${k !== null ? ` · ${k}` : ''}`, '.canvas');
      }
      if (vues.length > 1) { document.querySelector('#vues [data-vue]').click(); await image(1); }
      // ---- le résultat : tel quel, puis tout déplié
      await onglet('resultat');
      if (phrase && tel) { const c = document.querySelector('[data-sd-carte="basculer"]'); if (c) { c.click(); await image(); } }
      await lire(`${p}résultat`, '#resultat');
      $$('#resultat .et-bloc.replie .et-bloc-t, #resultat .et-dispo:not(.ouvert)').filter(voit).forEach((x) => x.click());
      await fermer();
      await image();
      await replis(document.querySelector('#resultat') || document.body);
      await lire(`${p}résultat déplié`, '#resultat');
      // ---- chaque fenêtre de calcul, chaque sélecteur, chaque menu
      for (const f of $$('#volets .flyout.calcul').map((x) => x.id)) {
        const k = f.replace(/^ck-/, ''), b = $$(`[data-calcul="${CSS.escape(k)}"]`).filter((x) => !x.closest('.flyout')), g = b.find(voit) || b[0];
        if (g) g.click(); else { document.getElementById(f).classList.add('on'); }
        await image();
        const v = document.getElementById(f);
        if (voit(v)) { await replis(v); await lire(`${p}calcul · ${k}`, v); }
        if (g) await fermer();
        if (v) v.classList.remove('on');
      }
      for (const k of [...new Set($$('#resultat [data-pk], #donnees [data-pk]').filter((x) => !x.disabled).map((x) => x.dataset.pk))].slice(0, 4)) {
        const b = $$(`[data-pk="${CSS.escape(k)}"]:not(.flyout)`).find((x) => !x.closest('.flyout'));
        if (!b) continue;
        b.click();
        const v = await jusqua(() => { const x = document.getElementById(`pk-${k}`); return voit(x) ? x : null; }, 30000);
        await image();
        if (v) await lire(`${p}sélecteur · ${k}`, v);
        await fermer();
      }
      for (const z of ['donnees', 'resultat']) {
        await onglet(z);
        for (const b of $$(z === 'donnees' ? '.panel.left [data-menu]' : '#resultat [data-menu]').filter(voit).slice(0, 4)) {
          b.click();
          await image(2);
          const l = $$('.et-mn-l:not([hidden])').find(voit);
          if (l) await lire(`${p}menu · ${dit(b)}`, l);
          b.click();
          await image(1);
        }
      }
      const mm = tel && document.getElementById('menu-m');
      if (mm && voit(mm)) { mm.click(); await image(2); await lire(`${p}menu du téléphone`, '#mmenu'); mm.click(); await image(1); const m = document.getElementById('mmenu'); if (m) m.hidden = true; }
    };
    if (phrase) {                                                        // (les soudures : une phrase, ses éditeurs, la carte)
      await lire('la page', document.body);
      for (const k of [...new Set($$('#sdr-phrase [data-sd-mot]').map((x) => x.dataset.sdMot))]) {
        const m = document.querySelector(`#sdr-phrase [data-sd-mot="${CSS.escape(k)}"]`);
        if (!m) continue;
        m.click();
        await image();
        await replis(document.querySelector('#sdr-editeur') || document.body);
        await lire(`phrase · ${k}`, document.body);
        document.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true }));
        await image(1);
      }
    }
    // (un module à plusieurs PAGES — Prix des grues : Calcul, Fondations, Base des prix — se lit page par page)
    const pages = $$('.pg-onglets [data-chemin="page"]').map((b) => b.dataset.valeur);
    if (pages.length) for (const k of pages) {
      await onglet('donnees');
      const b = $$(`.pg-onglets [data-chemin="page"][data-valeur="${CSS.escape(k)}"]`).find(voit);
      if (b && !b.classList.contains('on')) { b.click(); await calme(); }
      await lireEcran(`${k} · `);
    } else await lireEcran('');
    return V.R;
  }
  // un nom d'un seul mot, écrit dans chaque champ de nom de l'écran comme l'utilisateur l'écrit (le moteur le redit partout où il le dit)
  async function nommer(nom) {
    const faits = new Set();
    for (let i = 0; i < 14; i++) {
      const e = $$('input[data-sorte="texte"], textarea[data-sorte="texte"]').find((x) => /(^|\/)nom$/.test(x.dataset.chemin || '') && !x.disabled && !faits.has(x.dataset.chemin));
      if (!e) break;
      faits.add(e.dataset.chemin);
      e.focus();
      e.value = nom;
      for (const t of ['input', 'change']) e.dispatchEvent(new Event(t, { bubbles: true }));
      e.blur();
      await jusqua(() => document.querySelector('.calcule.on'), 500);
      await calme();
    }
    return faits.size;
  }
  // les plus longs messages que le moteur sait rendre, dits par la page elle-même
  async function messages(o, textes) {
    const V = visite(o);
    const { toast } = await import(new URL('js/commun.js', document.baseURI).href);
    for (const t of textes) { toast(t, true); await image(2); await V.lire(`message « ${bref(t, 24)} »`, '#toast'); }
    const e = document.getElementById('toast');
    if (e) e.hidden = true;
    return V.R;
  }
  // une bibliothèque : chaque rubrique, chacune de ses vues, ses replis, les menus de sa barre, « Pourquoi ? »
  async function bibliotheque(o) {
    const V = visite(o), { lire } = V;
    for (const rub of $$('.bib-m[data-rubrique]').map((b) => b.dataset.rubrique)) {
      const m = $$(`.bib-m[data-rubrique="${CSS.escape(rub)}"]`).find(voit);
      if (!m) continue;
      m.click();
      await calme();
      const vues = $$('.rdm-vues button[data-valeur]').map((b) => b.dataset.valeur);
      for (const v of vues.length ? vues : [null]) {
        const b = v !== null && $$(`.rdm-vues button[data-valeur="${CSS.escape(v)}"]`).find(voit);
        if (b && !b.classList.contains('on')) { b.click(); await calme(); }
        const e = `${rub}${v !== null ? ` · ${v}` : ''}`;
        await lire(e, document.body);
        const plis = $$('#bib-tableau [data-replier][aria-expanded="false"]').filter(voit);
        plis.forEach((x) => x.click());
        if ((await replis(document.querySelector('.bib-corps') || document.body)) + plis.length) { await image(); await lire(`${e} · replis`, document.body); }
        for (const [i, d] of $$('#bib-barre details').entries()) { $$('#bib-barre details').forEach((x) => { x.open = x === d; }); await image(); await lire(`${e} · menu ${i + 1}`, '#bib-barre'); }
        $$('#bib-barre details[open]').forEach((x) => { x.open = false; });
        const pq = $$('[data-pourquoi]').find((x) => voit(x) && !x.disabled);
        if (pq) { pq.click(); await image(); await lire(`${e} · Pourquoi ?`, '#bib-pourquoi'); const x = $$('[data-fermer-pourquoi]').find(voit); if (x) { x.click(); await image(1); } }
      }
    }
    return V.R;
  }
  // une page du bureau : la page, « Nouvelle note », les modules, ses onglets, ses replis
  async function bureau(o, p) {
    const V = visite(o), { lire } = V;
    await lire(p, document.body);
    const nv = $$('#ouvrir-nouvelle').find(voit);
    if (nv) { nv.click(); await image(); await lire(`${p} · nouvelle note`, '#nouvelle'); document.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true })); const n = document.getElementById('nouvelle'); if (n) n.hidden = true; await image(1); }
    if (document.querySelector('.modpanel')) { document.body.classList.add('show-modules'); await image(); await lire(`${p} · les modules`, '.modpanel'); document.body.classList.remove('show-modules'); await image(1); }
    for (const b of $$('.mfam button, main .ptabs .navitem').filter(voit)) { if (!b.isConnected) continue; b.click(); await calme(); await replis(document.querySelector('main') || document.body); await lire(`${p} · ${dit(b)}`, document.body); }
    return V.R;
  }
  window.__boites = { mesurer, module_, nommer, messages, bibliotheque, bureau };
};

// ================================================================ hors de la page : les états d'un module, le jeu
const lireJson = (f) => JSON.parse(fs.readFileSync(f, 'utf8'));
// Les cas de référence d'un module dont l'état s'ouvre ; ``tout`` faux : ceux qui, ensemble, montrent ``part`` de tout ce que
// les cas montrent (les libellés du résultat et des fenêtres de calcul, les gestes offerts) — le plus riche d'abord.
function etats(cle, tout, part = Number(process.env.BOITES_PART) || 0.85) {
  const f = path.join(REFERENCES, `${cle}.json`);
  if (!fs.existsSync(f)) return { cas: [], messages: [], sur: 0 };
  const cas = lireJson(f).cas.filter((c) => c.photo && c.photo.etat && typeof c.photo.etat === 'object');
  const messages = [...new Set(cas.flatMap((c) => c.photo.messages || []).filter((m) => typeof m === 'string' && m.includes(' ')))].sort((a, b) => b.length - a.length).slice(0, 2);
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

// ce que le bureau montre quand il est rempli : une note par module, des noms longs, trois membres (noms inventés)
const NOMS_BUREAU = [CHANTIER, DOSSIER, 'Réalex', 'Charpente', 'Luc Lemoine', 'Marie Dubois', 'Paul Membre', 'luc@bureau.example', 'marie@bureau.example'];
const semerBureau = ([modules, chantier, dossier]) => {
  const t = Date.now(), notes = {}, qui = (x) => ({ id: x, ini: x === 'm1' ? 'LLE' : 'MDU', nom: x === 'm1' ? 'Luc Lemoine' : 'Marie Dubois', couleur: x === 'm1' ? 0 : 3 });
  modules.forEach((m, i) => { const id = `n${i}`, long = i % 4 !== 3; notes[id] = { id, module: m, nom: i % 3 ? `Note ${i + 1}` : `Note ${i + 1}, un nom assez long pour devoir finir par des points`, chantier: long ? (i % 2 ? 'Réalex' : chantier) : '', dossier: long ? (i % 2 ? 'Charpente' : dossier) : '',
    indice: i % 3 ? 'A' : '', cree: t - i * 36e5, modifie: t - i * 36e5, etat: null, resume: { taux: 63.7 + 7 * i, niveau: i % 5 === 4 ? 'r' : 'ok' }, vignette: '<svg viewBox="0 0 100 60" xmlns="http://www.w3.org/2000/svg"><rect x="6" y="22" width="88" height="16" fill="none" stroke="#7a8699"/></svg>', auteur: qui(i % 2 ? 'm1' : 'm2'), par: qui(i % 2 ? 'm2' : 'm1') }; });
  localStorage.setItem('stab.notes.v1', JSON.stringify(notes));
  localStorage.setItem('stab.equipe.v1', JSON.stringify({ moi: 'm1', membres: {
    m1: { id: 'm1', nom: 'Luc Lemoine', email: 'luc@bureau.example', initiales: 'LLE', couleur: 0, cree: t - 9e8, role: 'admin' },
    m2: { id: 'm2', nom: 'Marie Dubois', email: 'marie@bureau.example', initiales: 'MDU', couleur: 3, cree: t - 8e8, role: 'membre' },
    m3: { id: 'm3', nom: 'Paul Membre', email: '', initiales: 'PME', couleur: 4, cree: t - 7e8, role: 'membre' } } }));
};
const PAGES = [['accueil', ''], ['accueil', '', true], ['projets', 'projets'], ['projets', 'projets', true], ['projets', 'projets?p=R%C3%A9alex', true], ['equipe', 'equipe'], ['equipe', 'equipe', true], ['parametres', 'parametres', true]];

// { navigateur, BASE, verif, cle (« poutre », « pages », « biblio_acier ») ou null (tout), pretEcran, echecEcran, montage, semerBasePrix }
async function jouer({ navigateur, BASE, verif, cle, pretEcran, echecEcran, montage, semerBasePrix }) {
  const TOUT = process.env.BOITES === 'tout', NOMS = process.env.BOITES === 'noms', PHOTOS = process.env.BOITES_PHOTOS;
  const voulus = (process.env.BOITES_FORMATS || '').split(',').filter(Boolean);
  const formats = FORMATS.filter((f) => !voulus.length || voulus.includes(f.nom));
  const releve = {};
  // UNE page pour tous les formats : le moteur met des dizaines de secondes à démarrer. On change la taille de la page, le doigt et
  // le mode mobile, puis chaque écran est rouvert à ce format
  const ctx = await navigateur.newContext({ viewport: null, locale: 'fr-BE' });
  await ctx.addInitScript(outilsDePage, NOMS_TAPES);
  if (semerBasePrix) await semerBasePrix(ctx);
  const pg = await ctx.newPage(), cdp = await ctx.newCDPSession(pg);
  let ouPhoto = '', nPhotos = 0;
  if (PHOTOS) {
    fs.mkdirSync(PHOTOS, { recursive: true });
    await pg.exposeFunction('__photoBoites', async (etat) => { await pg.screenshot({ path: path.join(PHOTOS, `${ouPhoto}_${String(nPhotos++).padStart(2, '0')}_${etat.normalize('NFD').replace(/[^\w]+/g, '-').slice(0, 48)}.png`) }).catch(() => {}); });
  }
  let erreurs = [];
  pg.on('pageerror', (e) => erreurs.push(e.message));
  pg.on('dialog', (d) => d.dismiss().catch(() => {}));
  const mettre = async (F) => {
    await cdp.send('Emulation.setDeviceMetricsOverride', { width: F.w, height: F.h, deviceScaleFactor: 1, mobile: !!F.tel });
    await cdp.send('Emulation.setTouchEmulationEnabled', { enabled: !!F.doigt, maxTouchPoints: F.doigt ? 5 : 1 });
  };
  await mettre(formats[0]);
  const accueil = async () => { await pg.goto(`${BASE}/`); await pretEcran(pg); };
  await accueil();
  const { MODULES, BIBLIOTHEQUES } = await pg.evaluate(async () => { const m = await import('./js/modules.js'); return { MODULES: m.MODULES, BIBLIOTHEQUES: m.BIBLIOTHEQUES }; });
  const servis = Object.keys(MODULES).filter((k) => !MODULES[k].vers);
  const cles = cle ? [cle] : [...servis, 'pages', ...Object.keys(BIBLIOTHEQUES).map((k) => `biblio_${k}`)];
  // aller à une page du site PAR l'application (un clic : le moteur reste démarré), puis attendre l'écran prêt
  const aller = async (href) => {
    const m0 = await montage(pg);
    await pg.evaluate((h) => { const a = document.createElement('a'); a.href = h; a.textContent = '.'; a.style.cssText = 'position:fixed;left:0;top:0;z-index:2147483647'; document.body.append(a); a.click(); a.remove(); }, href);
    await pretEcran(pg, { apres: m0 });
    const e = await echecEcran(pg);
    if (e) throw new Error(e);
    await pg.waitForFunction(() => !document.querySelector('.calcule.on'), null, { timeout: 180000 });
  };
  for (const k of cles) {
    releve[k] = {};
    erreurs = [];
    for (const F of formats) {
      await mettre(F);
      const r = { etats: 0, compte: { textes: 0, tableaux: 0, champs: 0, defilants: 0, petits: 0 }, F: Object.fromEntries(Object.keys(SORTES).map((s) => [s, []])), defilent: [], plantage: '' };
      const verser = (etat, x) => { r.etats += x.etats; r.defilent.push(...x.defilent.map((f) => ({ ...f, etat: `${etat} · ${f.etat}` }))); for (const c of Object.keys(x.compte)) r.compte[c] += x.compte[c]; for (const s of Object.keys(x.F)) r.F[s].push(...x.F[s].map((f) => ({ ...f, etat: `${etat} · ${f.etat}` }))); };
      const o = { tel: !!F.tel, tapes: [CHANTIER, DOSSIER], photo: !!PHOTOS };
      ouPhoto = `${k}_${F.nom}`; nPhotos = 0;
      try {
        if (k === 'pages') {
          for (const [nom, adresse, rempli] of PAGES) {
            await pg.goto(`${BASE}/`);
            await pg.evaluate(() => localStorage.clear());
            if (rempli) await pg.evaluate(semerBureau, [servis, CHANTIER, DOSSIER]);
            await pg.goto(`${BASE}/${adresse}`);
            await pretEcran(pg);
            await pg.waitForTimeout(300);
            const noms = [...NOMS_BUREAU, ...servis.map((_, i) => (i % 3 ? `Note ${i + 1}` : `Note ${i + 1}, un nom assez long pour devoir finir par des points`))];
            verser(rempli ? 'rempli' : 'vide', await pg.evaluate(([o, p]) => window.__boites.bureau(o, p), [{ ...o, tapes: noms }, nom]));
          }
          await pg.evaluate(() => localStorage.clear());
        } else if (k.startsWith('biblio_')) {
          await aller(`${BASE}/${BIBLIOTHEQUES[k.slice(7)].page}`);
          verser(k.slice(7), await pg.evaluate((o) => window.__boites.bibliotheque(o), { ...o, tapes: [] }));
        } else {
          const E = etats(k, TOUT), page = MODULES[k].page, nom = `${MODULES[k].nom} · bâtiment B, niveau +1`;
          // (le nom d'un seul mot : à la plus petite largeur de chaque mise en page, le PC et le téléphone)
          const dur = NOMS || F.nom === '1280' || F.nom === '390' ? [{ ...(E.cas[0] || { nom: 'note neuve' }), dur: true }] : [];
          const suite = [...(NOMS ? [] : [null, ...(F.cas || TOUT ? E.cas : [])]), ...dur];
          for (const c of suite) {
            if (c && c.photo) await pg.evaluate(({ k, nom, chantier, dossier, etat }) => { const t = Date.now(); localStorage.setItem('stab.notes.v1', JSON.stringify({ boites: { id: 'boites', module: k, nom, chantier, dossier, indice: 'A', cree: t, modifie: t, etat, resume: null, vignette: '' } })); }, { k, nom, chantier: CHANTIER, dossier: DOSSIER, etat: c.photo.etat });
            // (la note neuve s'ouvre comme depuis sa carte : ni nom ni projet — « Sans projet », le nom du module ; les cas portent
            //  les noms longs. Le paramètre inconnu ne sert qu'à changer d'adresse d'un format à l'autre)
            await aller(`${BASE}/${page}?${c && c.photo ? 'note=boites' : `boites=${F.nom}`}`);
            if (c && c.dur) await pg.evaluate((n) => window.__boites.nommer(n), NOM_DUR);
            verser(c ? `${c.nom}${c.dur ? " (nom d'un seul mot)" : ''}` : 'note neuve', await pg.evaluate((o) => window.__boites.module_(o),
              { ...o, photo: o.photo && (!c || (NOMS && c.dur)), tapes: [...o.tapes, nom, ...(c && c.dur ? [NOM_DUR] : [])] }));
          }
          if (E.messages.length) verser('messages', await pg.evaluate(([o, t]) => window.__boites.messages(o, t), [{ ...o, photo: false }, E.messages]));
          await pg.evaluate(() => localStorage.removeItem('stab.notes.v1'));
        }
      } catch (e) { r.plantage = String((e && e.message) || e).split('\n')[0]; await accueil().catch(() => {}); }
      releve[k][F.nom] = r;
    }
    const fermes = formats.filter((F) => !F.mesure).map((F) => [F.nom, releve[k][F.nom]]), R320 = releve[k]['320'];
    if (fermes.length) {
      for (const [s, dit] of Object.entries(SORTES)) {
        const l = fermes.flatMap(([f, r]) => r.F[s].map((x) => ({ f, ...x })));
        verif(`boites · ${k} · ${dit}`, !l.length, `${fermes.map(([f, r]) => `${f} : ${r.F[s].length}`).join(', ')} — ${l.slice(0, 5).map((x) => `[${x.f} · ${x.etat}] « ${x.t} » (${x.quoi ? `${x.quoi}, ` : ''}${x.px} px, ${x.ou})`).join(' ; ')}`);
      }
      const lu = fermes.map(([f, r]) => `${f} : ${r.etats} écrans, ${r.compte.textes} textes, ${r.compte.tableaux} tableaux, ${r.compte.champs} champs, ${r.defilent.length} tableaux qui défilent${r.plantage ? ` · ${r.plantage}` : ''}`).join(' ; ');
      verif(`boites · ${k} · chaque écran a été lu, sans erreur JavaScript`, fermes.every(([, r]) => !r.plantage && r.etats > 0 && r.compte.textes > 30) && !erreurs.length, `${lu} ${erreurs.slice(0, 2).join(' | ')}`);
    }
    if (R320) console.log(`MESURE  boites · ${k} · 320 (non bloquant) : ${Object.keys(SORTES).map((s) => `${s} ${R320.F[s].length}`).join(', ')} — ${R320.etats} écrans${R320.plantage ? ` · ${R320.plantage}` : ''}`);
    if (process.env.BOITES_RELEVE) { fs.mkdirSync(process.env.BOITES_RELEVE, { recursive: true }); fs.writeFileSync(path.join(process.env.BOITES_RELEVE, `boites_${k}.json`), JSON.stringify(releve[k], null, 1)); }
  }
  await ctx.close();
  return releve;
}

module.exports = { jouer, outilsDePage, etats, FORMATS, SORTES, NOMS_TAPES };
