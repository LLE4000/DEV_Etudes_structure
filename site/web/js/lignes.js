// L'OBSERVATEUR DES LIGNES (lot DH, étape 5, K3.2) : UN SEUL, chargé une fois par js/app.js, pour toutes les pages et tous les
// formats. Une valeur ne se sépare pas de son « = », un nombre de son unité, une désignation de son numéro ; aucun mot, aucun
// nombre ne se coupe en deux — la règle des notes de calcul (js/coupures.js, copie nommée de ndc_pdf/coupures.py).
//
// IL MESURE D'ABORD (règle retenue le 23/12/2026) : il ne touche QUE les boîtes dont une ligne finit mal à l'écran. Un texte qui
// tient sur une ligne, ou qui se replie bien, garde ses caractères à l'octet près. Il ne crée, ne retire et ne déplace AUCUN
// élément : il n'écrit que des CARACTÈRES, dans les textes déjà là. Envelopper chaque groupe dans un élément sans coupure a été
// écarté : le groupe traverse souvent un gras ou un indice (« <b>M<sub>Ed</sub></b> = 40,85 kN·m »), les feuilles de style visent
// les éléments par leur rang, et les autres observateurs du site (js/plan.js, js/soudures*.js), qui suivent les éléments, se
// seraient relancés. Lui ne se relance pas sur ses propres écritures.
//
// Pour une boîte fautive, à la largeur qu'elle A :
//   1. chaque mot est mesuré (Range.getClientRects) ; la règle replie le texte à cette largeur (coupures.motif, .secours), repli de
//      secours compris : un groupe plus large que sa boîte se coupe devant un « = » d'abord, puis à une espace ordinaire, puis
//      à une insécable ; en dernier, une formule d'un seul tenant, à un signe de produit ou de division ;
//   2. chaque espace que la règle interdit devient insécable (U+00A0) — jamais celle où le repli de secours coupe ; une
//      formule coupée à son signe reçoit une césure sans largeur (U+200B) après lui ; un mot que le navigateur coupait
//      (« 1993- » ⏎ « 1-8 ») reçoit un gluon sans largeur (U+2060) après son trait ;
//   3. il re-mesure : si le navigateur n'a pas fait les lignes voulues, il recommence un peu plus étroit (trois fois au plus) ;
//      s'il n'y gagne rien, il rend le texte d'origine ;
//   4. une case corrigée peut élargir sa colonne et rétrécir les autres (le navigateur répartit) : les boîtes que ses écritures ont
//      changées de largeur sont relues à leur tour, dans la même image.
// Aucune ligne ainsi faite n'est plus large que la boîte ne l'était : un tableau, une fenêtre ne s'élargissent pas.
//
// À un changement de largeur (rotation, panneau replié, poignée) ou de police (celles du site arrivent parfois après le texte), il rend
// d'abord le texte d'origine, puis recommence. Un texte caché (un onglet, une fenêtre de calcul, un repli) n'est lu que lorsqu'il
// paraît. Jamais un attribut, un champ, un menu, un dessin (<svg>), un <script> ; jamais un texte en cours de SÉLECTION (il attend
// qu'elle se lâche) ; à la COPIE, le texte choisi retrouve ses caractères d'origine : ce qu'on colle ailleurs est ce que le site a écrit.
import * as C from "./coupures.js";

const NBSP = "\u00a0", GLUON = "\u2060", CESURE = "\u200b";
const ESSAIS = 3;                      // une boîte fautive est reprise trois fois au plus
const TOURS = 8;                       // une passe reprend les boîtes que ses propres écritures ont changées de largeur (un tableau redistribue ses
                                       // colonnes : cinq tours au plus vus), dans la même image
const REPRISES = 5;                    // une boîte dont le texte n'a pas changé : cinq évaluations au plus à la même largeur, tant que rien ne se
                                       // pose une seconde (deux boîtes qui se renvoient leur largeur ne tournent pas sans fin)
const CALME_MS = 80;                   // une largeur qui s'anime (un panneau qui se replie) : on attend qu'elle se pose
const SAUTES = new Set(["SCRIPT", "STYLE", "TEMPLATE", "NOSCRIPT", "TEXTAREA", "SELECT", "OPTION", "DATALIST", "INPUT", "IFRAME", "CANVAS", "OBJECT",
  "VIDEO", "IMG", "svg", "HEAD"]);
const RANGEES = new Set(["TR", "TBODY", "THEAD", "TFOOT"]);
// ce qui fait paraître un cadre caché, dans les feuilles du site : la passe a lieu dans la même image. Un autre moyen : la largeur du cadre
// le dit (ResizeObserver), une image plus tard
const PARAITRE = ["class", "hidden", "open", "data-tab", "data-fam"];
const BLANC = /[ \t\n\r\f]/, SANS_LARGEUR = /[\u2060\u200b]/g;
// un texte qu'aucune règle ne concerne n'est jamais mesuré : il lui faut une place où couper (une espace, un trait) ET un signe, un trait
// (« y-y », « kN/m »), un chiffre, une ponctuation haute ou un mot qui désigne un numéro. Aucune condition sur les voisins d'un signe : le
// texte d'un cadre est celui de ses boîtes bout à bout, il doit dire « à risque » dès que l'une d'elles l'est
const PLACE = /[ \t\n\r\f][^ \t\n\r\f]|[-\u2010–—/?][^ \t\n\r\f]/;
const RISQUE = /[\p{N}=≤≥<>≈≠→×+−±§«»:;?!()[\]·°–—/\u2010-]|annexe|tableau|tab\.|figure|fig\.|classe|art\.|eurocode/iu;

let veilleur = null;
// (pour les contrôles) ce que l'observateur a fait depuis son départ
export const bilan = () => (veilleur ? { ...veilleur.compte, boites: veilleur.boites.size, dormeurs: veilleur.dormeurs.size } : null);

// ``racine`` : le corps de la page (il survit aux écrans qui se succèdent : js/app.js n'échange que ses enfants)
export function veillerLignes(racine) {
  if (veilleur || typeof MutationObserver !== "function" || typeof ResizeObserver !== "function") return;
  const boites = new Map();            // un élément qui replie un texte à risque → { flux, flexible, largeur : celle où il a été lu, ops, t0, vues, cachee }
  const dormeurs = new Set();          // des éléments cachés (display: none) : leur texte se lit quand ils paraissent
  const neufs = new Set();             // des éléments arrivés : eux et tout ce qu'ils contiennent
  const repris = new Set();            // des éléments dont le texte propre a changé (leurs boîtes intérieures, non)
  const alargir = new Set();           // des boîtes dont la largeur a changé
  const reportees = new Set();         // des boîtes sous la sélection en cours
  const compte = { passes: 0, ms: 0, max: 0, lues: 0, reprises: 0, abandons: 0 };
  const plage = document.createRange();
  let image = 0, minuterie = 0, parties = false;

  // ---------------------------------------------------------------- les flux d'une boîte, leurs mots, leurs lignes
  const saute = (e) => SAUTES.has(e.tagName) || SAUTES.has(e.localName) || e.hasAttribute("contenteditable");
  const visible = (e) => (e.checkVisibility ? e.checkVisibility() : e.getClientRects().length > 0);       // (le premier n'exige pas la mise en page)
  function endormir(e) { if (!dormeurs.has(e)) { dormeurs.add(e); veille.observe(e); } }
  // une boîte partie de la page (ou cachée, ou sans rien à couper) retrouve son texte : remise plus tard, elle ne garde rien d'une autre largeur
  function oublier(e) {
    const b = boites.get(e);
    if (b) { if (b.ops.length) rendre(b); boites.delete(e); veille.unobserve(e); }
    alargir.delete(e);
    reportees.delete(e);
  }

  // Les flux à risque de ``e`` (ses suites de textes en ligne : [{ n: texte } | { a: élément atomique }]) ; ``dedans`` reçoit ses
  // boîtes intérieures ([élément, son style]). Dans une boîte flexible, chaque suite de textes est sa propre boîte (anonyme).
  // Un cadre dont rien ne peut mal se couper (« Hauteur », un champ, « mm ») ne s'ouvre pas : son texte entier le dit déjà.
  const risque = (t) => PLACE.test(t) && RISQUE.test(t);
  function fluxDe(e, style, dedans) {
    const suite = [], replie = !/nowrap|pre|break-spaces/.test(style.whiteSpace);
    let f = null;
    const clore = () => {
      if (f && replie) { let t = ""; for (const p of f) t += p.n ? p.n.data : "\u25a3"; if (risque(t)) suite.push(f); }
      f = null;
    };
    const enfants = (p) => {
      for (let n = p.firstChild; n; n = n.nextSibling) {
        if (n.nodeType === 3) { if (n.data) { f = f || []; f.push({ n }); } continue; }
        if (n.nodeType !== 1) continue;
        if (n.tagName === "BR") { clore(); continue; }
        // (les tableaux d'une bibliothèque ont des milliers de cases : une rangée n'a pas de texte à elle, on va droit à ses cases ; une case
        //  est toujours sa propre boîte, sans rien à couper elle ne se regarde pas)
        if (RANGEES.has(n.tagName) && !n.hidden) { clore(); enfants(n); continue; }
        if (n.tagName === "TD" && !risque(n.textContent)) { clore(); continue; }
        const s = getComputedStyle(n), d = s.display;
        if (d === "none") { if (!saute(n) && risque(n.textContent)) endormir(n); continue; }
        const hors = s.position === "absolute" || s.position === "fixed" || s.cssFloat !== "none";
        if (saute(n)) { if (!hors) { f = f || []; f.push({ a: n }); } continue; }
        if (hors) { if (risque(n.textContent)) dedans.push([n, s]); continue; }
        if (d === "inline" || d === "contents") {
          const liste = n.tagName === "LI";       // (un point de liste posé en ligne est son propre texte : la feuille de style écrit ce qui les sépare)
          if (liste) clore();
          enfants(n);
          if (liste) clore();
          continue;
        }
        if (risque(n.textContent)) dedans.push([n, s]);
        if (d.startsWith("inline-")) { f = f || []; f.push({ a: n }); } else clore();
      }
    };
    enfants(e);
    clore();
    return suite;
  }

  const rects = (n, i, j) => {
    plage.setStart(n, i);
    plage.setEnd(n, j);
    const l = plage.getClientRects(), r = [];
    for (let k = 0; k < l.length; k++) if (l[k].width > 0 && l[k].height > 0) r.push(l[k]);
    return r;
  };
  const rectsDe = (p) => (p.a ? [p.a.getBoundingClientRect()].filter((r) => r.width) : rects(p.n, 0, p.n.data.length));
  // une nouvelle ligne : le morceau suivant repart à GAUCHE de la fin du précédent, et plus bas (un indice, un exposant suit) ; ou
  // il est tout entier dessous (un « = » seul sur la ligne, la suite en retrait)
  const nouvelle = (p, r) => (r.left < p.right - 1 && r.top + r.bottom > p.top + p.bottom + 4) || r.top > p.bottom - 3;
  function uneLigne(f) {
    const a = f[0], z = f[f.length - 1];
    if (a.n) plage.setStart(a.n, 0); else plage.setStartBefore(a.a);
    if (z.n) plage.setEnd(z.n, z.n.data.length); else plage.setEndAfter(z.a);
    let prec = null;
    for (const r of plage.getClientRects()) if (r.width > 0 && r.height > 0) { if (prec && nouvelle(prec, r)) return false; prec = r; }
    return true;
  }
  // les mots d'un flux, mesurés : t (son texte), fr (ses fragments : { n, i, j, k : son rang dans le mot } ou { a, k }), l (sa
  // largeur), l1 et l2 (ses lignes), g et d (ses bords), coupes (les rangs où le navigateur l'a coupé), blanc (l'espace qui le
  // suit : [{ n, i, j }], plusieurs textes parfois)
  function motsDe(f) {
    const mots = [];
    let m = null, blanc = null;
    const ouvrir = () => { if (!m) { m = { t: "", fr: [], blanc: null }; mots.push(m); blanc = null; } };
    for (const p of f) {
      if (p.a) {
        const seul = saute(p.a);                  // (un dessin, un champ : un mot à lui seul ; une pastille tient au texte qui la touche)
        if (seul) m = null;
        ouvrir();
        m.fr.push({ a: p.a, k: m.t.length });
        m.t += (seul ? "" : (p.a.textContent || "").replace(/[ \t\n\r\f]+/g, " ").trim()) || "\u25a3";
        if (seul) m = null;
        continue;
      }
      const d = p.n.data;
      for (let i = 0; i < d.length;) {
        let j = i;
        if (BLANC.test(d[i])) {
          while (j < d.length && BLANC.test(d[j])) j++;
          if (m) { blanc = m.blanc = []; m = null; }
          if (blanc) blanc.push({ n: p.n, i, j });
        } else {
          while (j < d.length && !BLANC.test(d[j])) j++;
          ouvrir();
          m.fr.push({ n: p.n, i, j, k: m.t.length });
          m.t += d.slice(i, j);
        }
        i = j;
      }
    }
    let prec = null, ligne = 0;
    for (const w of mots) {
      w.l = 0; w.l1 = -1; w.coupes = []; w.poses = new Set();
      for (const fr of w.fr) {
        const rs = fr.a ? rectsDe(fr) : rects(fr.n, fr.i, fr.j);
        for (let k = 0; k < rs.length; k++) {
          const r = rs[k];
          if (prec && nouvelle(prec, r)) { ligne++; if (w.l1 >= 0) { w.coupes.push(k ? fr.k + rangCoupe(fr, k) : fr.k); if (fr.a) w.poses.add(fr.k); } }
          // (la largeur d'un mot va du bord de son premier signe à celui du dernier : la marge d'un gras, d'un indice en est)
          w.l += w.l2 === ligne ? Math.max(0, r.right - w.d) : r.width;
          if (w.l1 < 0) { w.l1 = ligne; w.g = r.left; }
          w.l2 = ligne; w.d = r.right;
          prec = r;
        }
      }
    }
    return mots.filter((w) => w.l1 >= 0);
  }
  // le rang, dans le fragment, du premier caractère de sa ``k``-ième ligne
  function rangCoupe(fr, k) {
    let avant = null, vues = 0;
    for (let q = fr.i; q < fr.j; q++) {
      const r = rects(fr.n, q, q + 1)[0];
      if (!r) continue;
      if (avant && nouvelle(avant, r) && ++vues === k) return q - fr.i;
      avant = r;
    }
    return 0;
  }
  // la largeur offerte au texte de ``e`` (celle du texte lu, dans la boîte anonyme d'une boîte flexible)
  function largeurDe(e, b, f) {
    if (b.flexible) {
      let g = Infinity, d = -Infinity;
      for (const p of f) for (const r of rectsDe(p)) { g = Math.min(g, r.left); d = Math.max(d, r.right); }
      return d - g;
    }
    const s = getComputedStyle(e), x = e.offsetWidth ? e.getBoundingClientRect().width / e.offsetWidth : 1;
    return (e.clientWidth - (parseFloat(s.paddingLeft) || 0) - (parseFloat(s.paddingRight) || 0)) * (Math.abs(x - 1) > 0.01 ? x : 1);
  }
  function espaceDe(mots) {
    const e = [];
    for (let i = 0; i + 1 < mots.length; i++) if (mots[i + 1].l1 === mots[i].l2 && mots[i + 1].g > mots[i].d) e.push(mots[i + 1].g - mots[i].d);
    return e.length ? e.sort((a, b) => a - b)[e.length >> 1] : 3.6;
  }

  // ---------------------------------------------------------------- juger
  // « garde- » ⏎ « corps » : un mot composé se coupe à son trait d'union, comme en typographie ; pas un axe (« y-y »), ni une
  // référence (« 1993-1-8 ») : deux lettres au moins de chaque côté
  const compose = (t, k) => /[-\u2010–—]/.test(t[k - 1] || "") && [k - 3, k - 2, k, k + 1].every((q) => C.estLettre(t[q]));
  const auSigne = (t, k) => (C.PRODUITS + C.DIVISION).includes(t[t[k - 1] === CESURE ? k - 2 : k - 1] || " ");
  // un bloc posé dans la ligne (« = 26 + 10 + 8 », une bibliothèque) passe à la ligne d'un seul tenant : la mise en page le veut, et le
  // navigateur coupe là quoi qu'on écrive ; seule la fin de la ligne qu'il quitte compte
  const bloc = (m, k) => m.poses.has(k) && m.t[k - 1] !== "=" && !C.RELATIONS.has(m.t[k - 1]);
  const atomes = (mots, i, j) => mots.slice(i, j).map((m, q) => ({ t: m.t, l: m.l, m: i + q, de: 0, a: m.t.length }));
  const tenir = (W, esp) => (as) => { let s = 0; as.forEach((a, k) => { s += a.l + (k < as.length - 1 && !a.colle ? esp : 0); }); return s <= W; };
  const parMots = (mots) => ({
    texte: (a) => a.t, espace: (a) => !a.colle, insecables: (a) => C.positionsInsecables(a.t), signes: (a) => C.positionsSignes(a.t),
    scinder: (a, k) => [morceau(mots, a, a.de, a.de + k), morceau(mots, a, a.de + k + 1, a.a)],
    couper: (a, k) => [Object.assign(morceau(mots, a, a.de, a.de + k + 1), { colle: true }), morceau(mots, a, a.de + k + 1, a.a)],
  });
  // les mots tels que la règle les LIT, coupés aussi à leurs insécables : « = 177,8 » tenu d'un bloc reste « = » puis un nombre
  function lus(mots) {
    const P = [];
    mots.forEach((m, i) => { let de = 0; for (const t of m.t.split(NBSP)) { if (t) P.push({ t: t.replace(SANS_LARGEUR, ""), m: i, de, a: de + t.length }); de += t.length + 1; } });
    return P;
  }
  // le nombre de lignes qui finissent mal (la coupure de secours d'un groupe plus large que sa boîte n'en est pas une)
  function fautes(mots, W) {
    let n = 0, P = null, ts, esp, dernier = 0;
    mots.forEach((m, i) => {
      for (const k of m.coupes) if (!compose(m.t, k) && !(m.l > W - 1 && auSigne(m.t, k)) && !bloc(m, k)) n++;
      if (i + 1 >= mots.length || mots[i + 1].l1 === m.l2) return;
      if (!P) { P = lus(mots); ts = P.map((x) => x.t); esp = espaceDe(mots); }
      while (dernier + 1 < P.length && P[dernier + 1].m <= i) dernier++;
      if (C.motif(ts, dernier) === null) return;
      let d = dernier, e = dernier + 1;
      while (d > 0 && (P[d - 1].m === P[d].m || C.motif(ts, d - 1) !== null)) d--;
      while (e + 1 < P.length && (P[e + 1].m === P[e].m || C.motif(ts, e) !== null)) e++;
      const g = P.slice(d, e + 1).map((x) => Object.assign(morceau(mots, x, x.de, x.a), { t: x.t }));
      const finit = (l) => { const x = l[l.length - 1]; return x.m === i && x.a >= P[dernier].a; };
      if (tenir(W - 1, esp)(g) || ![-1, 0, 1].some((t) => C.secours(g, tenir(W + t, esp), { texte: (x) => x.t }).some(finit)
        || C.secours(atomes(mots, P[d].m, P[e].m + 1), tenir(W + t, esp), parMots(mots)).some(finit))) n++;
    });
    return n;
  }

  // ---------------------------------------------------------------- écrire, rendre
  // Une écriture remplace, retire ou ajoute UN caractère (ou une suite d'espaces) : une sélection voisine y survit. Elle se
  // défait dans l'ordre inverse — sauf dans un texte que quelqu'un d'autre a réécrit depuis : il est à lui.
  function ecrire(b, n, i, long, texte) {
    const avant = n.data.slice(i, i + long);
    n.replaceData(i, long, texte);
    b.ops.push({ n, i, avant, texte, apres: n.data });
  }
  function rendre(b) {
    const finis = new Map();
    for (const o of b.ops) finis.set(o.n, o.apres);
    for (const [n, t] of finis) if (n.data !== t) finis.set(n, null);
    for (let k = b.ops.length - 1; k >= 0; k--) { const o = b.ops[k]; if (finis.get(o.n) !== null) o.n.replaceData(o.i, o.texte.length, o.avant); }
    b.ops = [];
  }

  // Le repli d'un flux fautif à la largeur W : ses lignes voulues (sans leurs blancs), les caractères écrits pour les obtenir
  // (le repli de coupures.replier, groupe par groupe : la règle, elle, est lue à travers les insécables — « γ_s = 1,15 » tenu d'un
  // bloc par le site finit par un nombre, que son mot suit)
  function replier(b, mots, W) {
    const P = lus(mots), tp = P.map((x) => x.t), tenu = mots.map(() => false), tient = tenir(W, espaceDe(mots)), lignes = [];
    for (let j = 0; j + 1 < P.length; j++) if (P[j + 1].m !== P[j].m) tenu[P[j].m] = C.motif(tp, j) !== null;
    let cur = [], debut = 0;
    mots.forEach((_, i) => {
      if (tenu[i]) return;
      const g = atomes(mots, debut, i + 1), morceaux = tient(g) ? [g] : C.secours(g, tient, parMots(mots));
      debut = i + 1;
      morceaux.forEach((m, k) => {
        if (cur.length && !tient(cur.concat(m))) { lignes.push(cur); cur = []; }
        cur = cur.concat(m);
        if (k < morceaux.length - 1 && m[m.length - 1].colle) { lignes.push(cur); cur = []; }
      });
    });
    if (cur.length) lignes.push(cur);
    const fins = new Set(), dans = [], ts = mots.map((m) => m.t), gestes = [];
    for (const l of lignes.slice(0, -1)) {
      const a = l[l.length - 1];
      if (a.a === ts[a.m].length) fins.add(a.m); else dans.push([a.colle ? "signe" : "insecable", a.m, a.a]);
    }
    // Ce que la règle interdit est lié dans TOUT le texte : le navigateur remplit ses lignes comme la règle. Pas à côté d'un
    // élément posé en ligne (une pastille) : le navigateur coupe là quoi qu'on écrive, l'insécable ne ferait qu'un retrait
    const pose = (i, k) => mots[i].fr[k < 0 ? mots[i].fr.length - 1 : k].a;
    tenu.forEach((oui, i) => { if (oui && mots[i].blanc && !fins.has(i) && !pose(i, -1) && !pose(i + 1, 0)) gestes.push(["lier", i, ts[i].length + 1]); });
    gestes.push(...dans);
    // (un trait dans un mot : le navigateur peut couper après lui, aussi dans un mot qu'il n'avait pas encore coupé)
    mots.forEach((m, i) => {
      const ks = new Set(m.coupes);
      for (let k = 1; k < m.t.length; k++) if (/[-\u2010–—]/.test(m.t[k - 1]) || (m.t[k - 1] === "/" && !/[\w(]/.test(m.t[k]))) ks.add(k);
      for (const k of ks) if (!compose(m.t, k) && !m.poses.has(k) && !dans.some((x) => x[1] === i && x[2] === k)) gestes.push(["coller", i, k]);
    });
    gestes.sort((x, y) => y[1] - x[1] || y[2] - x[2]);          // (de la fin vers le début : une écriture ne déplace pas les suivantes)
    for (const [quoi, i, k] of gestes) {
      if (quoi === "lier") { const bl = mots[i].blanc; for (let q = bl.length - 1; q >= 0; q--) ecrire(b, bl[q].n, bl[q].i, bl[q].j - bl[q].i, q ? "" : NBSP); continue; }
      let fr = null;
      for (const x of mots[i].fr) if (x.n && x.k < k) fr = x;
      if (!fr) continue;
      if (quoi === "insecable") ecrire(b, fr.n, fr.i + k - fr.k, 1, " "); else ecrire(b, fr.n, fr.i + k - fr.k, 0, quoi === "signe" ? CESURE : GLUON);
    }
    return { fait: gestes.length > 0, voulues: lignes.map((l) => nu(l.map((a) => a.t).join(""))) };
  }
  // un morceau d'un mot que le repli de secours a scindé : son texte et sa largeur mesurée
  function morceau(mots, a, de, fin) {
    const m = mots[a.m];
    let l = 0, prec = null;
    const compter = (r) => { l += prec && !nouvelle(prec, r) ? Math.max(0, r.right - prec.right) : r.width; prec = r; };
    for (const fr of m.fr) {
      if (fr.a) { if (fr.k >= de && fr.k < fin) compter(fr.a.getBoundingClientRect()); continue; }
      const i = Math.max(de, fr.k), j = Math.min(fin, fr.k + fr.j - fr.i);
      if (i < j) rects(fr.n, fr.i + i - fr.k, fr.i + j - fr.k).forEach(compter);
    }
    return { t: m.t.slice(de, fin), l, m: a.m, de, a: fin };
  }
  const nu = (t) => t.replace(SANS_LARGEUR, "").replace(/[ \t\n\r\f\u00a0\u202f]/g, "");
  // les coupures d'un mot vues après l'écriture (là où il n'en avait pas) : rendues à ses mots d'origine, elles seront collées
  function retenir(mots, vus) {
    const places = [];
    mots.forEach((m, i) => { for (let k = 0; k < m.t.length; k++) if (nu(m.t[k])) places.push([i, k]); });
    let n = 0;
    for (const v of vus) {
      const long = nu(v.t).length;
      for (const k of v.coupes) {
        const q = places[n + nu(v.t.slice(0, k)).length];
        if (q && q[1] > 0 && !v.poses.has(k) && !mots[q[0]].coupes.includes(q[1])) mots[q[0]].coupes.push(q[1]);
      }
      n += long;
    }
  }
  function lignesVues(mots) {
    const l = [];
    for (const m of mots) {
      let de = 0, n = m.l1;
      for (const k of [...m.coupes, m.t.length]) { l[n] = (l[n] || "") + m.t.slice(de, k); de = k; n++; }
    }
    return l.map(nu);
  }

  // ---------------------------------------------------------------- une passe
  const choisie = () => { const s = document.getSelection(); return s && !s.isCollapsed && s.rangeCount ? s : null; };
  function lireNeufs(s) {
    for (const d of dormeurs) if (!d.isConnected || visible(d)) { dormeurs.delete(d); veille.unobserve(d); if (d.isConnected) neufs.add(d); }
    const vues = new Set(), aFaire = [], pile = [];
    const entrer = (e) => { if (e.isConnected && racine.contains(e) && !saute(e) && !e.closest("svg")) return [e, getComputedStyle(e)]; return null; };
    const regarder = ([e, style], dedans) => {
      if (vues.has(e)) return;
      vues.add(e);
      if (style.display === "none") { oublier(e); endormir(e); return; }
      let b = boites.get(e);
      // (déjà corrigée — une fenêtre rouverte : son texte se lit tel que le site l'a écrit, pas avec les insécables qui le tiennent)
      if (b && b.ops.length) { if (s && s.containsNode(e, true)) { reportees.add(e); return; } rendre(b); }
      const flux = fluxDe(e, style, dedans);
      if (/^(inline|contents)$/.test(style.display)) return;           // (un élément en ligne : son texte est celui de sa boîte, relue avec « repris »)
      if (!flux.length) { oublier(e); return; }
      if (!b) { b = { flux, flexible: false, largeur: 0, ops: [], t0: 0, vues: new Map() }; boites.set(e, b); veille.observe(e); }
      b.flux = flux;
      b.vues.clear();
      b.flexible = /flex|grid/.test(style.display);
      aFaire.push(e);
    };
    for (const e of neufs) { const x = entrer(e); if (x) pile.push(x); }
    neufs.clear();
    while (pile.length) regarder(pile.pop(), pile);
    for (const e of repris) { const x = entrer(e); if (x) regarder(x, []); }
    repris.clear();
    return aFaire;
  }
  // rendre, mesurer, replier, re-mesurer ces boîtes — par vagues : toutes les lectures, puis toutes les écritures
  function traiter(l) {
    for (const [, b] of l) if (b.ops.length) rendre(b);
    compte.lues += l.length;
    let suite = [];
    for (const [e, b] of l) b.largeur = e.clientWidth;             // (la largeur où elle est LUE : les écritures des autres peuvent la changer)
    for (const [e, b] of l) for (const f of b.flux) {
      if (uneLigne(f)) continue;
      const mots = motsDe(f), W = largeurDe(e, b, f), n = W > 8 ? fautes(mots, W) : 0;      // (un texte pour lecteur d'écran tient dans un pixel)
      if (n) suite.push({ e, b, f, mots, W, avant: n, ops: null });
    }
    const ecrites = new Set(suite.map((x) => x.e));
    for (let essai = 0; suite.length && essai < ESSAIS; essai++) {
      for (const x of suite) { const k = x.b.ops.length; x.plan = replier(x.b, x.mots, x.W - essai * 1.5); x.ops = x.b.ops.slice(k); compte.reprises++; }
      const encore = [];
      for (const x of suite) {
        const mots = motsDe(x.f), vues = lignesVues(mots);
        if (vues.length === x.plan.voulues.length && vues.every((t, k) => t === x.plan.voulues[k])) continue;
        const n = fautes(mots, x.W);
        if (!n) continue;
        if (essai === ESSAIS - 1) { if (n < x.avant) continue; compte.abandons++; }
        retenir(x.mots, mots);
        encore.push(x);
      }
      for (const x of encore) { const autres = x.b.ops.filter((o) => !x.ops.includes(o)); x.b.ops = x.ops; rendre(x.b); x.b.ops = autres; }
      suite = encore;
      for (const x of suite) x.W = largeurDe(x.e, x.b, x.f);       // (dans un tableau, les autres cases, elles, sont déjà écrites)
    }
    for (const e of ecrites) boites.get(e).largeur = e.clientWidth;
    return ecrites;
  }
  function passe() {
    image = 0;
    const t0 = performance.now(), s = choisie();
    if (parties) { parties = false; for (const e of boites.keys()) if (!e.isConnected) oublier(e); }
    let aFaire = lireNeufs(s);
    for (const e of [...alargir, ...reportees]) aFaire.push(e);
    alargir.clear();
    reportees.clear();
    for (let tour = 0; aFaire.length && tour < TOURS; tour++) {
      const l = [];
      for (const e of new Set(aFaire)) {
        const b = boites.get(e);
        if (!b) continue;
        if (!e.isConnected) { oublier(e); continue; }
        if (!e.clientWidth) { b.largeur = 0; continue; }
        if (s && s.containsNode(e, true)) { reportees.add(e); continue; }
        if (t0 - b.t0 > 1000) b.vues.clear();
        b.t0 = t0;
        const n = (b.vues.get(e.clientWidth) || 0) + 1;
        b.vues.set(e.clientWidth, n);
        if (n <= REPRISES) l.push([e, b]); else b.largeur = e.clientWidth;
      }
      const ecrites = traiter(l);
      aFaire = [];
      if (ecrites.size) for (const [e, b] of boites) if (b.largeur && e.clientWidth && e.clientWidth !== b.largeur) aFaire.push(e);
    }
    mutations.takeRecords();                   // (ses propres écritures ne le relancent pas)
    const ms = performance.now() - t0;
    compte.passes++; compte.ms += ms; compte.max = Math.max(compte.max, ms);
  }
  const demander = () => { if (!image) image = requestAnimationFrame(passe); };

  // ---------------------------------------------------------------- ce qui le réveille
  // un texte arrivé ou changé ; une classe, « hidden », « open » : quelque chose a pu paraître (la passe regarde ses dormeurs)
  const boiteDe = (e) => { let x = e; while (x !== racine && x.parentElement && /^(inline|contents)$/.test(getComputedStyle(x).display)) x = x.parentElement; return x; };
  const cache = (e) => { for (const d of dormeurs) if (e.contains(d)) return true; return false; };      // (un cadre caché, dedans ou lui-même)
  const mutations = new MutationObserver((l) => {
    let utile = false;
    for (const m of l) {
      if (m.type === "attributes") { utile = utile || cache(m.target); continue; }
      const e = m.target.nodeType === 1 ? m.target : m.target.parentElement;
      if (!e || !e.isConnected || e.closest("svg, select, textarea")) continue;
      utile = true;
      if (m.removedNodes && m.removedNodes.length) parties = true;
      repris.add(boiteDe(e));
      for (const n of m.addedNodes || []) if (n.nodeType === 1) neufs.add(n);
    }
    if (utile) demander();
  });
  // une largeur qui a changé : tout de suite si la boîte vient de paraître, sinon quand elle s'est posée
  const veille = new ResizeObserver((l) => {
    let tout = false, bouge = false;
    for (const { target: e } of l) {
      const b = boites.get(e);
      if (!b) { if (dormeurs.has(e) && visible(e)) tout = true; continue; }
      if (!e.clientWidth) { b.cachee = true; continue; }
      const parue = b.cachee || !b.largeur;               // (un onglet rouvert après une rotation : tout de suite ; à la même largeur, rien à refaire)
      b.cachee = false;
      if (e.clientWidth === b.largeur) continue;
      if (parue) tout = true; else bouge = true;
      alargir.add(e);
    }
    if (tout) demander();
    if (bouge) { clearTimeout(minuterie); minuterie = setTimeout(demander, CALME_MS); }
  });
  document.addEventListener("selectionchange", () => { if (reportees.size && !choisie()) demander(); });
  document.addEventListener("copy", () => {
    const s = choisie();
    if (!s) return;
    let rendu = false;
    for (const [e, b] of boites) if (b.ops.length && s.containsNode(e, true)) { rendre(b); reportees.add(e); rendu = true; }
    if (rendu) mutations.takeRecords();
  });
  // les polices du site arrivent parfois après le texte (première visite, réseau lent : « font-display: swap ») : la boîte garde sa
  // largeur, ses mots en changent — tout se remesure
  const police = () => { for (const [e, b] of boites) { b.vues.clear(); alargir.add(e); } demander(); };
  if (document.fonts) { document.fonts.ready.then(police); document.fonts.addEventListener("loadingdone", police); }

  veilleur = { compte, boites, dormeurs };
  neufs.add(racine);
  mutations.observe(racine, { subtree: true, childList: true, characterData: true, attributes: true, attributeFilter: PARAITRE });
  demander();
}
